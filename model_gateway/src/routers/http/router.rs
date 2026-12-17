use std::{
    borrow::{Borrow, Cow},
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
    common::GenerationRequest,
    completion::CompletionRequest,
    decisions::DecisionsRequest,
    embedding::EmbeddingRequest,
    generate::GenerateRequest,
    messages::{CountMessageTokensRequest, CreateMessageRequest},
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
use tracing::{error, warn};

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
        metrics::{bool_to_static_str, error_reason_from_status, metrics_labels, Metrics},
        otel_trace::{inject_trace_context_http, with_trace_context_http},
    },
    policies::{CacheNamespace, PolicyRegistry},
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
                REASON_CONTENT_ENCODING, REASON_MODEL_AMBIGUOUS, REASON_MODEL_SELECTION,
                REASON_NO_AVAILABLE_WORKER, REASON_POLICY_NEEDS_TEXT, REASON_WORKER_MUTATES_BODY,
            },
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
            responses_compat::{
                lower_responses_request_for_local_backend, model_binding_changed_response,
                reject_unsupported_responses_effort,
            },
            retry::{
                is_request_timeout, is_retryable_response, is_retryable_status, mark_non_retryable,
                request_timeout_response, RetryExecutor,
            },
            snapshot::{BodyFacts, RoutingPool, WorkerRegistry, WorkerRegistryExt},
            sse_rechunk::{NoopObserver, RechunkPolicy, SseRechunker},
            stream::GuardedStream,
            worker_selection::{SelectWorkerRequest, WorkerSelector},
        },
        error::{self, extract_error_code_from_response},
        external::GatewayWorker,
        gateway::Gateway,
        grpc::{
            utils::{
                error_reason_for_response, error_type_for_response, error_type_from_status,
                route_to_endpoint,
            },
            wire::Wire,
        },
        http::{
            request_body::{
                ask_usage_frame, serialize_request_body, serialize_request_body_preserving_fields,
                RequestBodyError,
            },
            request_stream::{CappedBodyStream, StreamProgress},
            stream_failure::{cause, head_success_recorded, RelaySource},
            stream_relay::{relay_streaming_body, ChunkMode, Relay},
            tenant_rate_limit::{self, TenantCharge, TenantEstimate, TenantReservation},
            usage::{self, InterruptedUsage, StreamUsageObserver, TenantUsageTarget},
        },
        inference_pool::{
            pool_route_unsupported, pool_unavailable, scope_of_extensions, scope_of_meta,
            with_pool_filter, InferencePoolScope, Outbound,
        },
        BodyPolicy, RouterTrait,
    },
    wasm::module::{MiddlewareAttachPoint, WasmModuleAttachPoint},
};

/// Max body size for a WebRTC `/v1/realtime/calls` SDP offer (10 MiB).
const WEBRTC_REQUEST_BODY_LIMIT: usize = 10 * 1024 * 1024;

/// Error code of a streamed body that broke off before it was forwarded.
/// With the middleware's `REQUEST_BODY_STALLED` and `REQUEST_BODY_TOO_LARGE`
/// it names an abort the client caused; the three carry no worker verdict:
/// recording a circuit-breaker sample for one would let slow or oversized
/// uploaders open a healthy worker's breaker.
const STREAMED_BODY_ABORTED: &str = "request_body_aborted";

/// SGLang's per-request override of the routed DP rank, read by its native
/// routes (`/generate`) when the engine enables request header overrides
/// (SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES); its OpenAI routes read
/// `X-Data-Parallel-Rank`.
const ROUTED_DP_RANK_OVERRIDE_HEADER: &str = "x-override-routed-dp-rank";

/// How a worker response body is relayed to the client. Re-chunking exists
/// on this regular HTTP relay only; the PD and gRPC relays do not apply it.
#[derive(Clone)]
struct StreamRelayMode {
    is_stream: bool,
    /// The numbers the stream is re-sliced by, when its wire asks for it.
    rechunk: Option<RechunkPolicy>,
    /// Optional per-tenant usage observer target for selected SSE responses.
    usage: Option<TenantUsageTarget>,
    /// How many answers each prompt of the request gets, where the route
    /// read its request: a whole `/generate` answer is counted by it for
    /// its request's end ([`usage::read_whole`]).
    samples: Option<u32>,
    /// Whether the route asked the stream's worker for its usage frame
    /// ([`ask_usage_frame`]): the relay then keeps that frame from the
    /// client, which did not ask for it.
    keeps_frame: bool,
}

/// One dispatch attempt of a typed request: the inputs every stage of
/// `Router::route_typed_request_once` reads. The route builds it once and
/// every retry attempt reads the same one; the lease, the ledger and the
/// tried list are the state the attempts share.
struct TypedAttempt<'a, T> {
    headers: Option<&'a HeaderMap>,
    /// The request's caller, where its route holds one: stated to Grand
    /// Central under a spec that reads a caller
    /// ([`placement::stating`]), and read by no classic selection.
    caller: Option<&'a TenantRequestMeta>,
    /// The parsed request and its routing derivatives, held until the
    /// lease's release point.
    lease: &'a RequestLease<T>,
    route: &'static str,
    /// The canonical model id every registry, policy and metrics lookup is
    /// keyed by.
    model_id: &'a str,
    /// The alias the client named, resolved, for the upstream body.
    canonical_model: Option<&'a str>,
    is_stream: bool,
    /// The request's bookkeeping across attempts: breaker charges and the
    /// workers whose answer was definitive.
    ledger: &'a AttemptLedger,
    /// The engines a failed attempt of this request dispatched to; a retry
    /// re-selects away from them while another available worker is left.
    tried: &'a parking_lot::Mutex<Vec<String>>,
    /// Per-tenant usage metric target when `--tenant-token-metrics-enabled`
    /// is set for an authenticated tenant on a covered route.
    usage_target: Option<&'a TenantUsageTarget>,
    /// The body's own size in tokens, where the route hands the tenant rate
    /// limiter a tenant to charge: what each placement of the request
    /// states under a limit of tokens, a retry's and the placing of a
    /// controller's answer too ([`Self::stated_of`]). None on a route that
    /// charges no tenant: such a request states no size.
    body_tokens: Option<BodyTokens>,
    /// How many answers each of the request's prompts gets
    /// ([`TenantCharge::samples_per_prompt`]), read before the lease took
    /// the request.
    samples: u32,
    /// Optional Gateway API `InferencePool` scope attached to this request.
    scope: Option<&'a InferencePoolScope>,
}

impl<T: TenantCharge> TypedAttempt<'_, T> {
    /// What the route states of `request`'s body for Grand Central alone
    /// ([`stated_of_body`]), off this attempt's caller. Under
    /// a limit of tokens the body is sized at most once a request,
    /// whichever placement asks first.
    fn stated_of(&self, callers: &Callers, request: &T) -> placement::Stated {
        let sized = self.body_tokens.as_ref();
        stated_of_body(callers, request, sized, self.caller)
    }
}

/// One transcription across its attempts: the inputs every attempt of
/// `Router::route_multipart_transcription` reads, and the ledger and the
/// tried list the attempts share.
struct TranscriptionAttempt<'a> {
    headers: Option<&'a HeaderMap>,
    /// The request's caller, as in [`TypedAttempt`].
    caller: Option<&'a TenantRequestMeta>,
    body: &'a TranscriptionRequest,
    route: &'static str,
    /// The canonical model id, as in [`TypedAttempt`].
    model_id: &'a str,
    canonical_model: Option<&'a str>,
    routing: &'a RoutingDerivatives,
    is_stream: bool,
    /// The finalizers of the request's router metrics.
    outcome: &'a RouteOutcome<'a>,
    start: Instant,
    /// The request's bookkeeping across attempts, as in [`TypedAttempt`].
    ledger: &'a AttemptLedger,
    /// The engines a failed attempt was sent to; the next attempt selects
    /// away from them while another available worker is left.
    tried: &'a parking_lot::Mutex<Vec<String>>,
    /// Optional Gateway API `InferencePool` scope attached to this request.
    scope: Option<&'a InferencePoolScope>,
}

/// Regular router that uses injected load balancing policies
pub struct Router {
    worker_registry: Arc<WorkerRegistry>,
    policy_registry: Arc<PolicyRegistry>,
    retry_config: RetryConfig,
    /// Cap on buffered worker response bodies, mirroring the ingress limit.
    max_payload_size: usize,
    /// Streamed-body stall watchdog: abort a dispatch once a single client
    /// wait lasts this long. `None` disables.
    stream_stall_timeout: Option<Duration>,
    /// Cap on buffering a request only to keep it retryable; larger eligible
    /// requests stream and forfeit router retries. It also bounds the
    /// transcription audio held for one resend after a pre-response connection
    /// failure and for the retries that take a failed transcription to another
    /// worker. `0` disables both kinds of buffering.
    max_buffered_request_bytes: u64,
    realtime_registry: Arc<RealtimeRegistry>,
    webrtc_bind_addr: Option<std::net::IpAddr>,
    webrtc_stun_server: Option<String>,
    /// The tenant rate limiter, `None` when it is off. The typed routes that
    /// take a tenant reservation reserve through it in
    /// [`Router::route_typed_request`].
    rate_limit_manager: Option<Arc<RateLimitManager>>,
    /// Report worker-reported token usage by authenticated tenant on HTTP
    /// workers (`smg_tenant_tokens_total` / `smg_tenant_token_usage_outcomes_total`).
    tenant_token_metrics_enabled: bool,
    /// Shared worker HTTP client cache for Gateway API per-pool `BackendTLSPolicy`.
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
    /// Create a new router with injected policy and client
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
            #[cfg(feature = "gateway-api")]
            worker_client_cache: ctx.worker_client_cache.clone(),
        })
    }

    /// Resolves the outbound HTTP client and target URL for `worker`, enforcing
    /// `InferencePool` membership and any attached `BackendTLSPolicy`.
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
        // proxy_get_request sends a plain HTTP GET to the returned worker, so
        // only HTTP-transport workers are eligible: a gRPC or ZMQ worker's
        // URL cannot serve it.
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
                // A public route outside the auth middleware: the allow-listed
                // caller headers go as they are and nothing is added (a
                // configured worker key here would authenticate an anonymous
                // caller as the worker).
                for (name, value) in headers {
                    if header_utils::should_forward_request_header(&name) {
                        request_builder = request_builder.header(name, value);
                    }
                }

                match send_with_stale_conn_retry(request_builder).await {
                    Ok(res) => {
                        let status = res.status();

                        // Preserve headers from backend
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

    /// Select worker considering circuit breaker state.
    /// Filters to workers serving the specified model. When model is "unknown"
    /// (generate endpoint without model), considers all HTTP workers.
    /// `inputs` are the request's routing inputs, with the engines its
    /// failed attempts dispatched to (see `PlacementInputs::tried`).
    /// `stated` states what Grand Central alone reads of the request
    /// ([`placement::Stated`]): the placement calls it where the engine
    /// decides and nowhere else, so a body is read for it under the engine
    /// alone. Always inlined, as the placement's front is: a classic
    /// placement's way builds nothing for the call.
    ///
    /// `own` is the gateway's own placer, as the route was handed it where
    /// it learned that no controller decides the request: with no engine,
    /// or by the placer's own read ([`placement::OwnPlacer::decider`]). A
    /// gateway under a controller asks it instead ([`Self::ask_worker`]).
    #[inline(always)]
    fn select_worker_for_model(
        &self,
        own: placement::OwnPlacer,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        scope: Option<&InferencePoolScope>,
        stated: impl FnOnce() -> placement::Stated,
    ) -> Result<placement::Placed, placement::SingleMiss> {
        // This router proxies plain HTTP to the worker's URL, so only HTTP
        // workers are candidates; nothing pins a wire on this path.
        let pool = RoutingPool::HttpRegular;
        let (workers, policies) = (&self.worker_registry, &self.policy_registry);
        with_pool_filter(inputs, scope, |inputs| {
            own.select_single(workers, policies, model_id, pool, None, inputs, stated)
        })
    }

    /// Asks the controller this gateway is under for the worker of one
    /// request, over the pool [`Self::select_worker_for_model`] places
    /// over, and answers the wait. The route waits on it in its own frame
    /// and hands the answer to its selection
    /// ([`Self::select_asked_worker_for_model`]).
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

    /// [`Self::select_worker_for_model`] by `asked`, the answer of the
    /// gateway's controller, behind the route's wait for it
    /// ([`Self::ask_worker`]). The same pool is read anew: the answer names
    /// the registry's objects of now. The placer's selection states the
    /// request again and places it by the answer
    /// ([`placement::OwnPlacer::select_single_of`]). The placer is the
    /// asking's own ([`placement::Asking::placer`]): the engine that places
    /// is the one that asked.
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

    /// Select a local, realtime-capable worker for the given model, as the
    /// handle a realtime session keeps to its end.
    ///
    /// Where the gateway started Grand Central the engine places the
    /// session's set-up, and a gateway under a controller asks its
    /// controller first ([`Self::place_realtime_session`]). With no engine
    /// it uses the shared [`WorkerSelector`] (least-loaded) filtered to
    /// regular HTTP workers advertising the `realtime` label, so realtime
    /// traffic never lands on a worker that can't serve it. Such a set-up
    /// reads the registry's engine once and nothing more of the engine's:
    /// who decides is read under an engine alone
    /// ([`placement::OwnPlacer::decider`]).
    ///
    /// `caller` looks up the record of the set-up's caller, which the
    /// tenant's layer left on the request. It is called under a spec that
    /// reads a caller or limits tokens, and under no other
    /// ([`Callers::states_by`]): once where the gateway's own engine
    /// decides, and twice for a set-up asked of a controller, at the ask
    /// and where the answer is placed. With no engine it is never called.
    /// A set-up that waited for a turn makes it again at each ask.
    async fn select_realtime_worker<'m>(
        &self,
        model_id: &str,
        headers: Option<&HeaderMap>,
        caller: impl Fn() -> Option<&'m TenantRequestMeta>,
    ) -> Result<Arc<dyn ExternalWorker>, Response> {
        // A set-up an admission holds waits for its turn here, ahead of
        // the upgrade's answer, and is asked again with its ticket. Each
        // ask states the set-up's caller.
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
                headers,
                worker_type: Some(WorkerType::Regular),
                connection_mode: Some(ConnectionMode::Http),
                require_realtime_capable: true,
                ..Default::default()
            })
            .await
            .map(GatewayWorker::handle)
    }

    /// [`Self::select_realtime_worker`] where the gateway started Grand
    /// Central, and nothing with no engine. A realtime session's set-up is
    /// a single request of its model: the engine places it by the model's
    /// single binding over the regular HTTP pool, among the workers
    /// advertising the `realtime` label, which is the route's rule
    /// ([`PlacementInputs::candidate_filter`]). It states its headers and
    /// its caller, and no text. The caller's record is looked up where the
    /// spec in force reads a caller or limits tokens, and nowhere else.
    ///
    /// A gateway under a controller asks it for the set-up's worker, as it
    /// does for any single request of the model ([`Self::ask_worker`]),
    /// and places the answer behind the wait. The set-up is stated in one
    /// place, for the ask and for the placing of its answer: one pool, one
    /// rule and one caller, whoever decides. Its caller is stated at the
    /// ask, and again behind the wait under the spec in force then, as a
    /// typed request's is ([`Self::ask_worker_for_attempt`]). Who decides
    /// is read under an engine alone, and the wait stands in the asked arm
    /// alone. This future lies inside the selection's own, which every
    /// set-up polls, with no engine too.
    ///
    /// The ask states the route's rule as the set-up's one hard demand, a
    /// worker that takes a realtime session
    /// ([`placement::Asking::ask_realtime`]). A controller that reads the
    /// demand picks among such workers alone, and sheds a model that has
    /// none under `realtime`. One built before the demand reads none of
    /// it, and picks among every single worker of the model it knows. So
    /// the rule holds the answer too. Where the answer is
    /// placed, the first of its targets that advertises the `realtime`
    /// label is taken: the pick, or one of its alternates. An answer none
    /// of whose targets advertises it is given up: the controller hears
    /// one release, and the gateway's own engine decides among the workers
    /// that advertise the label. That engine decides a set-up whose answer
    /// came behind the wait too. A queued request keeps its controller's
    /// ticket or takes a local one. A controller's shed is the set-up's
    /// answer: the gateway's own engine is not asked. Its queue holds the
    /// set-up: the route waits on the ticket and asks again.
    ///
    /// The placement writes no row of the selection metric, whoever
    /// decides it, as the set-up writes none with no engine
    /// ([`placement::OwnPlacer::select_single_uncounted`]).
    ///
    /// A set-up the engine places nowhere is answered as a typed request's
    /// is ([`Self::selected_or_refusal`]). The handle of a placed one keeps
    /// the session's load guard to the session's end
    /// ([`GatewayWorker::placed`]). Under a controller's answer that guard
    /// holds the answer's lease: the controller hears the dispatch at the
    /// set-up, and the session's end at the handle's, with no outcome. The
    /// lease stands dispatched on the controller's file for the session's
    /// time.
    ///
    /// The set-up is placed under the model's own name, as a typed request
    /// is. A REST route resolved an alias already. A WebSocket upgrade and
    /// a WebRTC call name the model as the client wrote it, and with no
    /// engine a worker's card takes such a name.
    async fn place_realtime_session<'m>(
        &self,
        model_id: &str,
        headers: Option<&HeaderMap>,
        caller: impl Fn() -> Option<&'m TenantRequestMeta>,
        hold: &placement::RequestHold,
    ) -> Option<Result<Arc<dyn ExternalWorker>, Response>> {
        let own = placement::OwnPlacer(self.policy_registry.engine());
        // With no engine nothing more is read.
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
        // The set-up's caller, for whoever decides: the meta is looked up
        // inside this call, under a spec that reads a caller or limits
        // tokens.
        let callers = policies.callers();
        let stated = || callers.states_by(placement::Stated::nothing(), &caller);
        let selected = match own.decider(policies) {
            placement::Decider::Here(own) => {
                own.select_single_uncounted(workers, policies, model_id, pool, inputs, stated, None)
            }
            placement::Decider::Controller(asking) => {
                // The ask alone states the set-up's demand: the gateway's
                // own engine is handed the rule itself, and no demand.
                let ask = asking.ask_realtime(workers, model_id, pool, &inputs, stated());
                let answer = Some(ask.await);
                // Stated again behind the wait, under the spec in force
                // then, as a typed request is. The placer is the asking's
                // own: the engine that places is the one that asked.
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
        Some(placed.map(|placed| GatewayWorker::placed(&placed, headers)))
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

    /// The line and marker of a refusal this router answers on its own (a
    /// `no_available_workers` 503, a `model_not_found` 404, the
    /// `no_policy_plan_for_model` 501 of a request no plan binds): one WARN per
    /// refusal, rate-limited, with the regular pool's state, through
    /// [`placement::report_refusal`]; the access log then keeps quiet about
    /// it. Every other response passes through unchanged.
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
            },
            // The line is written inside the request's span, which carries
            // the id.
            None,
            model_id,
            refusal,
        )
    }

    /// [`Self::route_typed_request_of`] for a route whose caller is the
    /// tenant it charges, or that holds neither.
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

    /// Route a typed request to a worker serving `model_id`, retried as the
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
        // Resolve once, here, so every registry, policy and metrics lookup
        // below is keyed by the canonical model ID. Only `get_by_model`
        // understands aliases; retry configs, hash rings and policies do not,
        // and an alias would silently fall back to router defaults.
        let canonical_model = self.worker_registry.resolve_model_alias(model_id);
        self.route_typed_request_resolved(
            headers,
            tenant_meta,
            caller,
            typed_req,
            route,
            model_id,
            canonical_model,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper sharing a pre-resolved canonical model ID with route_typed_request_of"
    )]
    fn route_typed_request_resolved<'a, T>(
        &'a self,
        headers: Option<&'a HeaderMap>,
        tenant_meta: Option<&'a TenantRequestMeta>,
        caller: Option<&'a TenantRequestMeta>,
        typed_req: T,
        route: &'static str,
        model_id: &'a str,
        canonical_model: Option<Arc<str>>,
    ) -> impl Future<Output = Response> + Send + 'a
    where
        T: TenantCharge + serde::Serialize + Send + 'a,
    {
        let start = Instant::now();
        let is_stream = typed_req.is_stream();
        let samples = typed_req.samples_per_prompt();
        let routing = self.routing_derivatives(headers, &typed_req);
        let estimate = tenant_rate_limit::estimate(
            self.rate_limit_manager.as_deref(),
            tenant_meta,
            &typed_req,
            routing.text.as_deref(),
        );
        // Use per-model retry config if set by a worker, otherwise fall back to router default.
        let per_model_retry_config = self
            .worker_registry
            .get_retry_config(canonical_model.as_deref().unwrap_or(model_id));
        // The lease owns the parsed request and its routing derivatives for
        // the dispatch phase; its release point encodes the retry policy.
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
            // The limiter's estimate sizes the body for the placements too:
            // a request under the limiter is walked once.
            let body_tokens = tenant_meta.map(|_| BodyTokens::of(estimate.as_ref()));
            let (reservation, denial) = tenant_rate_limit::reserve(estimate, model_id).await;
            // The state the attempts share; `TypedAttempt` names each piece.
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

    /// The routing inputs of a request, derived once (for a typed request,
    /// before the lease takes it): the token ids when the request or a valid
    /// hint carries them (the text rendering only when neither does, and
    /// only where a policy reads it or the request names a cache
    /// partition), the request-id key and the cache namespace.
    fn routing_derivatives<T: GenerationRequest>(
        &self,
        headers: Option<&HeaderMap>,
        typed_req: &T,
    ) -> RoutingDerivatives {
        // Pre-tokenized requests route on the token tree; the decimal-string
        // rendering is only materialized when there are no tokens. A valid
        // x-smg-routing-tokens hint wins over body-derived tokens/text.
        let tokens: Option<Vec<u32>> =
            header_utils::parse_routing_tokens_hint(headers).or_else(|| {
                typed_req
                    .routing_tokens()
                    // the generate route's validator refuses a negative `input_ids`
                    // entry before routing: the cast of a validated id cannot wrap
                    .map(|ids| ids.iter().map(|&id| id as u32).collect())
            });
        let cache_namespace = CacheNamespace::derive(&typed_req.cache_partition());
        // The text is rendered where a policy reads it (a classic policy
        // that routes on text, or a stage of a Grand Central document), or
        // where the request names a cache partition, whose seed the engine
        // states with a prompt. The hint was read above and a document's
        // answer follows no routing key, so the registry is asked without
        // the headers.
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

    /// The start of a route (the typed route and the multipart transcription
    /// route): the request counted under the metric label of its canonical
    /// model and the route's endpoint label, which the returned finalizers of
    /// its router metrics carry to every exit.
    fn begin_route<'a>(
        &self,
        route: &'static str,
        model_id: &'a str,
        is_stream: bool,
    ) -> RouteOutcome<'a> {
        let model_label = self.worker_registry.metric_model_label(model_id);
        let endpoint = route_to_endpoint(route);

        // Record request start (Layer 2)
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

    /// The one dispatch of a request with retries disabled: the lease frees
    /// the parsed request the moment the upstream bytes are serialized, and a
    /// retryable answer that gets no retry is counted as an exhaustion, as
    /// the retry executor would count it.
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
        // Mirror the retry executor's exhaustion accounting for a
        // retryable response that gets no retry.
        if is_retryable_response(&res) {
            Metrics::record_worker_retries_exhausted(metrics_labels::WORKER_REGULAR, endpoint);
        }
        res
    }

    /// The attempts of a request under the retry executor: the lease keeps
    /// the request alive for replay until the retry window closes (the first
    /// non-retryable answer); every attempt's upstream response, every
    /// back-off and the exhaustion are counted.
    async fn dispatch_with_retries<T: TenantCharge + serde::Serialize>(
        &self,
        attempt: &TypedAttempt<'_, T>,
        retry_config: &RetryConfig,
        endpoint: &'static str,
    ) -> Response {
        RetryExecutor::execute_response_with_retry(
            retry_config,
            // operation per attempt; the lease keeps the request alive
            // for replay until the retry window closes (first
            // non-retryable response).
            |_: u32| async {
                let res = self.route_typed_request_once(attempt).await;

                // Need to be outside `route_typed_request_once` because that function has multiple return paths
                Metrics::record_router_upstream_response(
                    metrics_labels::ROUTER_HTTP,
                    res.status().as_u16(),
                    extract_error_code_from_response(&res),
                );

                res
            },
            // should_retry predicate
            |res, _attempt| is_retryable_response(res),
            // on_backoff hook
            |delay, attempt| {
                // Layer 3 worker metrics
                Metrics::record_worker_retry(metrics_labels::WORKER_REGULAR, endpoint);
                Metrics::record_worker_retry_backoff(attempt, delay);
            },
            // on_exhausted hook
            || {
                Metrics::record_worker_retries_exhausted(metrics_labels::WORKER_REGULAR, endpoint);
            },
        )
        .await
    }

    /// Resolve the reservation, once, on the one answer both dispatch paths
    /// converge on: settled, handed to the streamed body, or closed at the
    /// estimate. An answer outside the limiter passes through.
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

    /// One attempt of a typed request as a sequence of named stages: the
    /// worker, the dispatch-time overload re-check, the adapter, the
    /// dispatch, the adapter's verdict, the accounting. Every stage reads the
    /// same `TypedAttempt`; its lease, ledger and tried list carry what the
    /// next attempt must know.
    async fn route_typed_request_once<T: TenantCharge + serde::Serialize>(
        &self,
        attempt: &TypedAttempt<'_, T>,
    ) -> Response {
        // Who decides is read under an engine alone: a classic gateway has
        // no controller, and its request reads nothing for one.
        let own = placement::OwnPlacer(self.policy_registry.engine());
        // The model the placement is asked under: the route's own id.
        let route_id = attempt.model_id;
        if attempt.route == "/v1/responses" && self.worker_registry.has_binding_redirected(route_id)
        {
            return model_binding_changed_response(route_id);
        }
        let mut served = route_id;
        let named_by;
        let selected = if own.0.is_none() {
            self.select_worker_for_attempt(attempt, own, served, None)
        } else {
            // The engine finds a request's binding by its model. A request
            // that names none is asked under the one model this fleet
            // serves, as a body streamed through unread is.
            if route_id == UNKNOWN_MODEL_ID {
                named_by = self.worker_of_the_served_model();
                let named = named_by.as_deref();
                served = named.map_or(route_id, |worker| worker.model_id());
            }
            if let Some(answer) = self.carried_answer(attempt, served) {
                return answer;
            }
            let decider = own.decider(&self.policy_registry);
            // A request an admission holds waits for its turn here,
            // whoever decides, and is asked again with its ticket.
            let mut hold = placement::RequestHold::default();
            loop {
                let selected = match &decider {
                    placement::Decider::Here(own) => {
                        self.select_worker_for_attempt(attempt, *own, served, Some(&hold))
                    }
                    // A gateway under a controller asks it, and waits for
                    // its answer here and nowhere else.
                    placement::Decider::Controller(asking) => {
                        let asked = self.ask_worker_for_attempt(attempt, asking, served, &hold);
                        asked.await
                    }
                };
                let Some(turn) = placement::turn(hold, &self.policy_registry) else {
                    break selected;
                };
                // Nothing of the ask waits with the request.
                drop(selected);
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
        if attempt.route == "/v1/responses"
            && !self.worker_registry.is_canonical_member(route_id, worker)
        {
            return model_binding_changed_response(route_id);
        }

        // Dispatch-time re-check of the one chosen worker: O(1), and the only
        // thing that closes the window between selection and dispatch in which
        // a load report can flip the veto.
        if let Some(shed) = overload::shed_if_worker_overloaded(
            worker.as_ref(),
            attempt.model_id,
            self.worker_registry.overload_shed_enabled(),
        ) {
            return shed;
        }

        let mut decision_adapter =
            match Self::decision_adapter_for_attempt(attempt, worker.as_ref()) {
                Ok(adapter) => adapter,
                Err(response) => return response,
            };

        let response = self
            .dispatch_attempt(attempt, &placed, &mut decision_adapter)
            .await;

        // A streamed head's breaker sample is its relay's to take, at the
        // head or at the stream's end (see `forward_worker_response`); the
        // adapter's verdict below may still turn the answer into a failure,
        // which is recorded.
        let head_success_recorded = head_success_recorded(&response);

        // Judge the converted result so malformed successes become backend
        // failures and follow the same outcome accounting and retry policy.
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

    /// The worker of one attempt, as the gateway's own placer answers it
    /// ([`Self::select_worker_for_model`]): selected away from the engines
    /// the request already tried and from those whose answer was
    /// definitive. `asked_under` is the model the placement is asked
    /// under: the attempt's own id, or under an engine the one model the
    /// fleet serves where the request names none
    /// ([`Self::worker_of_the_served_model`]). `hold` is the route's hold
    /// for an admission of the spec ([`placement::RequestHold`]), lent
    /// under an engine.
    ///
    /// The call the placement is handed states the body's limit with the
    /// caller's facts, and under a limit of tokens the body's own size,
    /// estimated once a request ([`TypedAttempt::stated_of`]). The engine's
    /// arm alone makes it. A classic placement pays the three references
    /// that ride with it: the attempt, the registry and the request.
    fn select_worker_for_attempt<T: TenantCharge>(
        &self,
        attempt: &TypedAttempt<'_, T>,
        own: placement::OwnPlacer,
        asked_under: &str,
        hold: Option<&placement::RequestHold>,
    ) -> Result<placement::Placed, placement::SingleMiss> {
        Self::with_attempt_inputs(attempt, |inputs, request| {
            let policies = &self.policy_registry;
            let stated = move || attempt.stated_of(policies.callers(), request);
            let inputs = PlacementInputs { hold, ..inputs };
            self.select_worker_for_model(own, asked_under, inputs, attempt.scope, stated)
        })
    }

    /// The worker of one attempt of a gateway under a controller: the
    /// controller is asked, its answer waited for, and the request placed
    /// by it, by the route's own selection
    /// ([`Self::select_asked_worker_for_model`]).
    ///
    /// The placement stands in two halves around the wait, each over the
    /// attempt's inputs as the lease lends them
    /// ([`Self::with_attempt_inputs`]): the route waits with the lease's
    /// lock let go and nothing of the request held, and the inputs are lent
    /// again where the answer is placed. Both halves use `model_id` and
    /// borrow `hold`, which keeps the queue ticket even if no reply arrives.
    async fn ask_worker_for_attempt<T: TenantCharge>(
        &self,
        attempt: &TypedAttempt<'_, T>,
        asking: &placement::Asking,
        model_id: &str,
        hold: &placement::RequestHold,
    ) -> Result<placement::Placed, placement::SingleMiss> {
        let hold = Some(hold);
        let ask = Self::with_attempt_inputs(attempt, |inputs, request| {
            // The ask states what the gateway's own placer is stated: the
            // controller and the engine behind it match by one request.
            let stated = attempt.stated_of(self.policy_registry.callers(), request);
            let inputs = PlacementInputs { hold, ..inputs };
            self.ask_worker(asking, model_id, &inputs, attempt.scope, stated)
        });
        let asked = ask.await;
        Self::with_attempt_inputs(attempt, |inputs, request| {
            // Stated again as the gateway's own placer states it, the
            // caller with it and under a limit of tokens the body's own
            // size, which the ask estimated: the engine places the answer
            // by one request.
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

    /// Counts the refusal of a streamed request, its body unread, as the
    /// typed route counts one, but for an upstream response: no worker was called.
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

    /// The first placement may have charged the request. Only another served model needs a new one.
    fn carried_answer<T>(&self, attempt: &TypedAttempt<'_, T>, served: &str) -> Option<Response> {
        let carried = attempt.caller?.extension::<HandedBackRefusal>()?;
        let refusal = carried.refusal.lock().take()?;
        let mut answer = if carried.model.as_ref() == served {
            self.selection_answer(STREAMED_SITE, served, refusal)
        } else {
            let pool = self.selection_candidates(served, attempt.scope);
            if !pool.as_slice().is_empty() {
                return None;
            }
            let model = attempt.model_id;
            let response = placement_response(model, attempt.scope, PlacementFailure::NoCandidates);
            self.report_refusal("Router::route_typed_request", model, response)
        };
        mark_non_retryable(&mut answer);
        Some(answer)
    }

    /// The pool a refusal for `model_id` is judged by, narrowed to `scope`.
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

    /// The pool and any missing binding use the engine's model. Logs keep the route's id.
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

    /// A policy can shed for overload before checking health or the request's pool.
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
        let shed = matches!(miss, placement::SingleMiss::Shed(_));
        let shedding = self.worker_registry.overload_shed_enabled();
        let failure = match placement::classify_miss(miss, pool.as_slice(), named, shedding) {
            MissVerdict::AllOverloaded => return SelectionRefusal::AllOverloaded,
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
            SelectionRefusal::AllOverloaded => overload::selection_shed(model),
        }
    }

    /// One attempt's inputs for the placement, lent to `place` with the
    /// request: the lease's view, the engines the request tried, and the
    /// ledger's filter. They are borrows under the lease's lock, so they
    /// stand for the call and no longer.
    fn with_attempt_inputs<T: GenerationRequest, R>(
        attempt: &TypedAttempt<'_, T>,
        place: impl FnOnce(PlacementInputs<'_>, &T) -> R,
    ) -> R {
        attempt.lease.with_view(|view| {
            // A retry re-selects away from the engines this request already
            // tried, while another available worker is left to take it.
            let tried = attempt.tried.lock();
            // A retry never goes back to a worker whose answer was
            // definitive. Until a worker gave one the ledger hands no
            // filter, and a first attempt asks nothing of each candidate.
            attempt.ledger.with_candidate_filter(|candidate_filter| {
                let inputs = PlacementInputs {
                    text: view.text,
                    tokens: view.tokens,
                    headers: attempt.headers,
                    rid_key: view.rid_key,
                    rid: view.request.rid(),
                    cache_namespace: view.cache_namespace,
                    candidate_filter,
                    tried: &tried,
                    hold: None,
                    asked_again: false,
                    missed: None,
                };
                place(inputs, view.request)
            })
        })
    }

    /// The adapter of a `/v1/decisions` request bound for a worker that does
    /// not speak the Decisions protocol itself; a worker that does keeps the
    /// typed serialization path, extensions included.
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

    /// The attempt's dispatch: the request's load guard, made from the
    /// placement's answer ([`placement::Placed::guard_keeping_end`]), the
    /// request-sent event, the trace headers, the relay mode, the serialized
    /// body and the send through the relay. Once the bytes exist the lease
    /// frees the parsed request when retries are disabled.
    async fn dispatch_attempt<T: GenerationRequest + serde::Serialize>(
        &self,
        attempt: &TypedAttempt<'_, T>,
        placed: &placement::Placed,
        decision_adapter: &mut Option<SglangDecisionAdapter>,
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

        // The attempt's account tells the outcome through the answer, which
        // keeps a handle on the request's end from here.
        let load_guard = lease.with_view(|view| {
            placed.guard_keeping_end(self.policy_registry.sticky_key(headers, view.rid_key))
        });

        // Note: Using borrowed reference avoids heap allocation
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
                // Past this point dispatch needs only the serialized bytes;
                // the lease frees the parsed request and its routing
                // derivatives now when retries are disabled.
                lease.release_dispatch();
                if let Some(adapter) = decision_adapter.as_mut() {
                    adapter.release_request();
                }
                self.send_serialized_request(
                    headers,
                    body,
                    upstream_route,
                    mode,
                    RelaySource::new(attempt.model_id, route, Arc::clone(worker)),
                    (load_guard, placed.take_count()),
                    attempt.scope,
                )
                .await
            }
            Err(response) => response,
        }
    }

    /// How the attempt's answer is relayed: streamed or buffered, and
    /// re-chunked when the wire of the model the client asked for re-slices
    /// its stream ([`Wire::rechunk_policy`]; the wire follows the requested
    /// model, as request validation selects it, not the alias-resolved id).
    fn relay_mode_for_attempt<T: GenerationRequest>(
        attempt: &TypedAttempt<'_, T>,
    ) -> StreamRelayMode {
        let is_stream = attempt.is_stream;
        let rechunk = (is_stream && attempt.route == "/v1/chat/completions")
            .then(|| {
                attempt.lease.with_view(|view| {
                    view.request
                        .get_model()
                        .and_then(|model| Wire::for_model(model).rechunk_policy())
                })
            })
            .flatten();
        StreamRelayMode {
            is_stream,
            rechunk,
            usage: attempt.usage_target.cloned(),
            samples: Some(attempt.samples),
            keeps_frame: false,
        }
    }

    /// The upstream body of one attempt: the adapter's request when the
    /// worker takes one, the typed request with its backend fields kept on the
    /// routes whose extensions have no shared defaults, the typed request
    /// otherwise; a serialization or preparation failure is the 400 it was.
    ///
    /// Under a spec that limits tokens, a chat or completions stream's body
    /// asks its worker for the usage frame ([`usage::asks_frame`]): its end
    /// states the stream's tokens by it. `keeps_frame` is set where the
    /// route wrote the ask, for a request that did not ask itself.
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

    /// The attempt's answer on the request's ledger: the worker's breaker
    /// outcome, unless a streamed head left its sample to its relay and the
    /// verdict kept it; the retry window settled on a definitive answer; the
    /// engine on the tried list after a replayable failure; the worker error
    /// metric on a server error. Where the breaker's outcome is recorded,
    /// the same status is reported through `placed`, the answer the
    /// attempt keeps ([`placement::Placed::ended`]): a streamed answer's
    /// good head is its relay's to report, at the stream's end.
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
        // The session id the request was issued, where the spec issues one.
        placement::insert_issued_session(response.headers_mut(), placed);
        if !head_success_recorded || !status.is_success() {
            ledger.record_outcome(worker.as_ref(), status.as_u16());
            placed.ended(status.as_u16(), || worker_answered(&response));
        }
        // A definitive answer closes the retry window on this worker: the next
        // attempt goes to another available worker, or the answer stands. Any
        // other answer passes `settle` untouched, so the pool is read for an
        // answer that closes the window alone: the test is `settle`'s own.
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
        // A replayable failure: the retry re-selects away from this engine
        // while another available worker is left to take the request.
        if is_retryable_response(&response) {
            placement::note_tried(&mut attempt.tried.lock(), worker.base_url());
        }

        // Record worker errors for server errors (5xx)
        if status.is_server_error() {
            Metrics::record_worker_error(
                metrics_labels::WORKER_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                error_type_from_status(status),
            );
        }

        response
    }

    // Generic simple routing for GET/POST without JSON body
    async fn route_simple_request(
        &self,
        headers: Option<&HeaderMap>,
        scope: Option<&InferencePoolScope>,
        endpoint: &str,
        method: Method,
    ) -> Response {
        // TODO: currently the sglang worker is using in-memory state management, so this implementation has to fan out to all workers.
        // Eventually, we need to have router to manage the chat history with a proper database, will update this implementation accordingly.
        // A background response lives on the HTTP worker that answered it: a
        // regular or provider worker, or the decode worker of a PD pair. The
        // provider and PD routers have no cancel, so this one asks theirs.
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

        // Caller Authorization takes precedence over each worker's API key;
        // forward all other allow-listed headers without duplicating auth.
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
                let client_auth = client_auth.clone();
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

                    // Caller header wins; fall back to the worker's API key.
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

        // Now execute the collected futures concurrently
        let mut stream = stream::iter(futures).buffer_unordered(32);
        let mut last_response: Option<Response> = None;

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
                        Err(refusal) => refusal,
                    };
                    // A 2xx is the worker that holds the call: its answer ends
                    // the fan-out, a body over the limit, cut short or timed
                    // out too.
                    if status.is_success() {
                        return answer;
                    }
                    last_response = Some(answer);
                }
                Err(e) => {
                    last_response = Some(e);
                }
            }
        }

        last_response
            .unwrap_or_else(|| error::bad_gateway("no_worker_response", "No worker response"))
    }

    /// Forward an audio transcription request to an audio-capable worker as
    /// `multipart/form-data`, as the sequence of its stages: the prologue it
    /// shares with `route_typed_request` (the routing derivatives, the
    /// canonical model, the request counted under its labels), the worker and
    /// its dispatch-time overload re-check, the form's send and the relay of
    /// the worker's answer. Separate from `route_typed_request` because the
    /// endpoint is not JSON-bodied: its stream cannot be replayed (a resend
    /// builds the form again), and the form never passes through
    /// `prepare_request`. So the form names no data-parallel rank: a rank's
    /// worker is sent the request with none, at its engine's own address, and
    /// the engine places it among its ranks.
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
        // Resolve once, here, for the same reason as `route_typed_request`:
        // only `get_by_model` understands aliases, so the policy and hash ring
        // lookups below would silently fall back to router defaults on an
        // alias.
        let canonical_model = self.worker_registry.resolve_model_alias(model_id);
        let model_id = canonical_model.as_deref().unwrap_or(model_id);
        // The finalizers of the request's router metrics: one runs at every
        // exit below.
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
            // Audio outside the bound is given to its one form, which cannot
            // be built again: one attempt, and its answer stands.
            return self
                .transcription_attempt(&attempt, audio, false, false)
                .await;
        }
        // Held audio builds the form again, so a failed attempt goes to
        // another worker under the retry config the typed route reads: the
        // model's where a worker set one, else the router's.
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

    /// One attempt of a transcription: the worker and its dispatch-time
    /// overload re-check, the form's send and the relay of the worker's
    /// answer. Where `moves` holds (held audio and an attempt left), a send
    /// that fails before any answer and a worker's head under a retryable
    /// status end the attempt with the worker's breaker sample alone, as a
    /// retryable answer the retry layer takes to another worker; every other
    /// end is the request's answer, finalized as a lone attempt's. The
    /// request's ledger keeps the typed route's two rules: a worker is
    /// charged one breaker failure a request, and a worker's own 500 is
    /// definitive, so it moves to another available worker alone and is
    /// relayed with its body where none is left.
    ///
    /// Each attempt tells Grand Central its end where the breaker takes
    /// its sample, with the same status: a failed send and a head left to
    /// another worker through the placement's answer
    /// ([`placement::Placed::ended`]), a collected answer through it too,
    /// and a streamed one through its relay's handle on the request's end.
    async fn transcription_attempt<A: Borrow<AudioFile>>(
        &self,
        attempt: &TranscriptionAttempt<'_>,
        audio: A,
        resend: bool,
        moves: bool,
    ) -> Response {
        let outcome = attempt.outcome;
        // Who decides is read under an engine alone, as a typed request's.
        let own = placement::OwnPlacer(self.policy_registry.engine());
        let selected = if own.0.is_none() {
            self.select_transcription_worker_for_attempt(attempt, own, None)
        } else {
            let decider = own.decider(&self.policy_registry);
            // A transcription an admission holds waits for its turn here,
            // as a typed request does.
            let mut hold = placement::RequestHold::default();
            loop {
                let selected = match &decider {
                    placement::Decider::Here(own) => {
                        self.select_transcription_worker_for_attempt(attempt, *own, Some(&hold))
                    }
                    // A gateway under a controller asks it, and waits for
                    // its answer here and nowhere else.
                    placement::Decider::Controller(asking) => {
                        let asked = self.ask_transcription_worker(attempt, asking, &hold);
                        asked.await
                    }
                };
                let Some(turn) = placement::turn(hold, &self.policy_registry) else {
                    break selected;
                };
                drop(selected);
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

        // Same dispatch-time re-check the regular path takes. A transcription
        // occupies its worker for far longer than a chat completion, so a
        // report landing in the selection→dispatch window is the one case where
        // dispatching anyway is measurably worse.
        if let Some(resp) = overload::shed_if_worker_overloaded(
            worker.as_ref(),
            attempt.model_id,
            self.worker_registry.overload_shed_enabled(),
        ) {
            outcome.pre_send_error(&resp);
            return resp;
        }

        // Streamed requests have no rid; the header is the whole sticky key.
        // The attempt tells its outcome through the answer, which keeps a
        // handle on the request's end from here.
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

        // A definitive answer no other worker is left to take: it stands.
        let mut stands = false;
        if resend && is_retryable_status(status) {
            // The worker's own word, before a byte of its answer is relayed.
            // Its 500 is its answer for this payload and settles on the
            // request's ledger as a typed answer does: the worker takes no
            // later attempt, and the window closes where no other is left.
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
                // Another worker may serve the request: the breaker takes
                // its sample, the engine hears the same status of this
                // attempt, and the answer is left unread for the next one's.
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
                load_guard,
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
        // A definitive answer that stands is the request's answer, and an
        // answer whose read began does not move: the gateway's own failure
        // of that read is the request's answer too.
        if stands
            || (resend && !is_retryable_status(status) && is_retryable_status(response.status()))
        {
            mark_non_retryable(&mut response);
        }
        placement::insert_issued_session(response.headers_mut(), &placed);
        response
    }

    /// The worker of one attempt of a transcription, as the gateway's own
    /// placer answers it ([`Self::select_transcription_worker`]): selected
    /// away from the workers the request already tried and from those whose
    /// answer was definitive. `hold` is the route's hold, as a typed
    /// request's is ([`Self::select_worker_for_attempt`]).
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

    /// The worker of a transcription as the gateway's own placer answers
    /// it, or the refusal this router answers.
    /// The route reads the model's snapshot once and places the request
    /// over its HTTP pool whole, by the selection every other single
    /// request takes ([`placement::OwnPlacer::select_single_of`]): a worker that
    /// registered a data-parallel rank takes a transcription like a plain
    /// one. Multipart transcription can't route through
    /// `worker.prepare_request`, the hook that injects `data_parallel_rank`
    /// for a DP-aware worker, so no worker is sent a rank and the two are
    /// the same send. An empty pool is answered model_not_found, and the
    /// verdict on a placement that returns no worker is judged from the
    /// same pool: the one read serves the refusals and the placement.
    fn select_transcription_worker(
        &self,
        own: placement::OwnPlacer,
        caller: Option<&TenantRequestMeta>,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        scope: Option<&InferencePoolScope>,
    ) -> Result<placement::Placed, Response> {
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
        // A transcription an admission holds is judged by nobody here: its
        // route reads the hold, and sends no word of this answer.
        if inputs.hold.is_some_and(placement::RequestHold::waits) {
            return Err(placement::decision_failed(model_id));
        }
        placed.map_err(|miss| self.transcription_refusal(model_id, all_workers, scope, miss))
    }

    /// The worker of a transcription's attempt of a gateway under a
    /// controller, or the refusal this router answers. The controller is
    /// asked over the model's HTTP pool as a read of its snapshot gives it,
    /// and an empty pool is refused there, unasked. Behind the wait the
    /// route reads the snapshot anew, as a typed request's placement does
    /// ([`Self::select_asked_worker_for_model`]): the route's selection
    /// places the answer over that read
    /// ([`placement::OwnPlacer::select_single_of`]), which judges the
    /// refusal too ([`Self::select_transcription_worker`]). The placer is
    /// the asking's own ([`placement::Asking::placer`]).
    ///
    /// The placement stands in two halves around the wait, each over the
    /// attempt's inputs as [`Self::with_transcription_inputs`] lends them:
    /// the route waits with the attempt's locks let go and no list held.
    /// Both halves are lent `hold`, the route's hold, as a typed request's
    /// are ([`Self::ask_worker_for_attempt`]).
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
            } else if pool_workers.is_empty() {
                return Err(self.no_transcription_pool(model_id));
            }
            Self::with_transcription_inputs(attempt, |inputs| {
                let stated = placement::Stated::nothing();
                // The ask states the caller, as the gateway's own placer does.
                let callers = self.policy_registry.callers();
                let stated = callers.states(stated, attempt.caller);
                let inputs = PlacementInputs { hold, ..inputs };
                with_pool_filter(inputs, attempt.scope, |inputs| {
                    asking.ask_of(model_id, &snapshot, pool, None, &inputs, stated)
                })
            })
        };
        let asked = ask.await;
        // The list as it stands now: the answer names the registry's objects
        // of now, and a list read ahead of the wait may still hold the
        // object of a worker the registry has since laid again, under the
        // address it left.
        let snapshot = self.worker_registry.get_routing_snapshot(model_id);
        let (workers, policies) = (&self.worker_registry, &self.policy_registry);
        let placed = Self::with_transcription_inputs(attempt, |inputs| {
            // Stated again with its caller, as the gateway's own placer
            // states a transcription.
            let (stated, answer) = (placement::Stated::nothing, Some(asked));
            let stated = placement::stating(policies, attempt.caller, stated);
            let inputs = PlacementInputs { hold, ..inputs };
            with_pool_filter(inputs, attempt.scope, |inputs| {
                asking.placer().select_single_of(
                    workers, policies, model_id, &snapshot, pool, None, inputs, stated, answer,
                )
            })
        });
        // A transcription the gateway's own engine holds here is judged
        // by nobody: its route waits for the turn and asks again.
        if hold.is_some_and(placement::RequestHold::waits) {
            return Err(placement::decision_failed(model_id));
        }
        placed.map_err(|miss| {
            self.transcription_refusal(model_id, snapshot.pool(pool), attempt.scope, miss)
        })
    }

    /// One attempt's inputs for the placement of a transcription, lent to
    /// `place`: what the request's routing derives, the workers the request
    /// tried and the ledger's filter. They are borrows under the attempt's
    /// locks, so they stand for the call and no longer, as a typed
    /// request's do ([`Self::with_attempt_inputs`]).
    fn with_transcription_inputs<R>(
        attempt: &TranscriptionAttempt<'_>,
        place: impl FnOnce(PlacementInputs<'_>) -> R,
    ) -> R {
        let routing = attempt.routing;
        let tried = attempt.tried.lock();
        // No attempt goes back to a worker whose answer was definitive.
        attempt.ledger.with_candidate_filter(|candidate_filter| {
            place(PlacementInputs {
                text: routing.text.as_deref(),
                tokens: routing.tokens.as_deref(),
                headers: attempt.headers,
                rid_key: routing.rid_key.as_deref(),
                rid: attempt.body.rid(),
                cache_namespace: routing.cache_namespace,
                candidate_filter,
                tried: &tried,
                hold: None,
                asked_again: false,
                missed: None,
            })
        })
    }

    /// The refusal of a transcription whose model has no worker in its HTTP
    /// pool.
    fn no_transcription_pool(&self, model_id: &str) -> Response {
        self.report_refusal(
            "Router::route_multipart_transcription",
            model_id,
            error::model_not_found(model_id),
        )
    }

    /// The refusal of a transcription whose placement over `all_workers`,
    /// its model's HTTP pool, answered no worker.
    fn transcription_refusal(
        &self,
        model_id: &str,
        all_workers: &[Arc<dyn Worker>],
        scope: Option<&InferencePoolScope>,
        miss: placement::SingleMiss,
    ) -> Response {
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
        // The verdict cannot tell a policy miss from a drained pool; the
        // pool can.
        let unavailable = || {
            if candidates.iter().any(|w| w.is_available()) {
                "Policy returned no eligible worker"
            } else {
                "All workers are unavailable (circuit breaker open or unhealthy)"
            }
        };
        // Judged from what the placement said of the miss, and from the same
        // candidates whether the pre-filter emptied or a self-filtering
        // policy missed on an all-overloaded pool, so a shed keeps its
        // Retry-After, retryability and metric.
        let resp = match placement::miss_failure(
            miss,
            candidates,
            model_id,
            self.worker_registry.overload_shed_enabled(),
        ) {
            PlacementFailure::AllOverloaded(refusal)
            | PlacementFailure::NoPlanBound(refusal)
            | PlacementFailure::DecisionFailed(refusal)
            | PlacementFailure::Refused(refusal) => refusal,
            // The client's words stay, and the line names the engine's word.
            PlacementFailure::ShedUnder(name) => placement::no_available_workers_because(
                unavailable(),
                placement::shed_under(name, None),
            ),
            // A pool nobody is in keeps the answer of the empty pool read
            // ahead of a placement: under a controller it may empty inside
            // the wait.
            PlacementFailure::NoCandidates => error::model_not_found(model_id),
            PlacementFailure::Unavailable
            | PlacementFailure::PolicyDeclined(_)
            | PlacementFailure::NoCompatiblePair { .. }
            | PlacementFailure::PrefillAtCapacity => placement::no_available_workers(unavailable()),
        };
        self.report_refusal("Router::route_multipart_transcription", model_id, resp)
    }

    /// The send of a transcription to its worker: the trace headers, the
    /// request-sent event, the multipart form, the forwarded headers and the
    /// send. The form's streamed body cannot be cloned, so one resend after a
    /// pre-response transport failure builds the request again from held
    /// audio. Audio outside the configured bound is given to its one form and
    /// sent once. A form the request cannot build or a send that fails is the
    /// finalized error answer; where `moves` holds, a send failure the retry
    /// layer replays is left for it with the worker's breaker sample alone.
    /// A send that fails is told through `placed`, the attempt's answer,
    /// with the status the breaker takes. A form that cannot be built
    /// reached no worker, and tells nothing.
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
            // reqwest sets the multipart Content-Type (with boundary) itself; the
            // forward allow-list already excludes Content-Type/Content-Length.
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
        // The first form owns its body from here on. Only audio eligible for a
        // resend remains held until that send produces a response head.
        let held = resend.then_some(audio);

        WorkerMetrics::record_worker_request(worker);
        placed.take_count().count();
        let sent = match send_with_stale_conn_retry(first).await {
            // The form's streamed body cannot be cloned, so the helper's own
            // resend never fires for it: build the request again (the inputs
            // that built the first form build the second).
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
                error!(
                    "Failed to send multipart transcription request worker_url={} route={} error={}",
                    Endpoint::redacted_str(worker.url()),
                    route,
                    cause(&e)
                );
                let err_resp = convert_reqwest_error(e);
                placed.ended(err_resp.status().as_u16(), || worker_answered(&err_resp));
                if moves && is_retryable_response(&err_resp) {
                    // The retry layer takes it to another worker: the
                    // breaker's sample and the upstream-response counter of
                    // a send failure; the router's terminal metric waits for
                    // the answer the request ends on.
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

    /// Buffer a worker response body, capped at `limit` bytes; a larger body
    /// is a misbehaving worker and yields a 502 before memory balloons, and so
    /// does a body the worker's connection cuts short (a close before the
    /// announced length, a reset mid-body): the worker's transport failing
    /// under the call, answered under its own code, never a fault of the
    /// gateway's. The request's own timeout running out mid-body ends the
    /// request as it does before the head (see [`convert_reqwest_error`]).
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

    // Send an already-serialized request body. The stale-connection resend
    // guard inside `send_with_stale_conn_retry` shares the body allocation by
    // refcount, so the bytes live exactly until the response head arrives.
    // The send makes the count the request owes.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal HTTP dispatch helper threading route, relay mode, and optional InferencePool scope"
    )]
    async fn send_serialized_request(
        &self,
        headers: Option<&HeaderMap>,
        body: Bytes,
        route: &'static str,
        mode: StreamRelayMode,
        source: RelaySource,
        (load_guard, count): (WorkerLoadGuard, CountAtSend),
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
        // SGLang >= 1.0 dropped the `data_parallel_rank` body alias. Its OpenAI routes
        // read the rank from `X-Data-Parallel-Rank` (as vLLM does). Its native routes
        // (`/generate`) read `x-override-routed-dp-rank`, but only on an engine started
        // with SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES=1. The body field stays for older
        // engines. Clients cannot set either header: neither is on the forwarded list.
        if let Some(rank) = worker.dp_rank() {
            let rank = rank.to_string();
            request_builder = request_builder
                .header(DATA_PARALLEL_RANK_HEADER, &rank)
                .header(ROUTED_DP_RANK_OVERRIDE_HEADER, rank);
        }

        WorkerMetrics::record_worker_request(worker);
        count.count();
        let res = match send_with_stale_conn_retry(request_builder).await {
            Ok(res) => res,
            Err(e) => {
                error!(
                    "Failed to send typed request worker_url={} route={} error={}",
                    Endpoint::redacted_str(worker.url()),
                    route,
                    cause(&e)
                );

                return convert_reqwest_error(e);
            }
        };

        self.forward_worker_response(res, mode, source, load_guard)
            .await
    }

    /// Relay a worker response to the client. A streaming response flows
    /// through a bounded channel with the load guard attached to the body; a
    /// buffered response is read capped at the ingress payload limit. With
    /// `rechunk`, SSE delta payloads are re-sliced to the bounds of the wire
    /// of the model the client asked for ([`Wire::rechunk_policy`]). A streamed
    /// body the worker ends with an error after a successful head is
    /// accounted to `source` and, when it is SSE, ended with the typed error
    /// event.
    async fn forward_worker_response(
        &self,
        res: reqwest::Response,
        mode: StreamRelayMode,
        source: RelaySource,
        load_guard: WorkerLoadGuard,
    ) -> Response {
        let StreamRelayMode {
            is_stream,
            rechunk,
            usage,
            samples,
            keeps_frame,
        } = mode;
        let status = res.status();

        if is_stream {
            // Preserve headers for streaming response
            let mut response_headers = header_utils::preserve_response_headers(res.headers());
            header_utils::insert_routed_worker_id(
                &mut response_headers,
                source.worker().redacted_url(),
            );
            if status.is_success() && !response_headers.contains_key(CONTENT_TYPE) {
                response_headers
                    .insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
            }

            // The same rule as the header synthesis above: a successful
            // stream with no content-type is relayed as SSE.
            let upstream_sse = match res
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
            {
                Some(ct) => names_event_stream(ct),
                None => status.is_success(),
            };
            let rechunker = rechunk
                .filter(|_| upstream_sse)
                .map(|policy| SseRechunker::with_observer(policy, NoopObserver));
            // This router's routes tell Grand Central their requests' ends:
            // the relay reports through the handle of the request's guard.
            let end = placement::RequestEnd::of(&load_guard);
            // One scan of the stream for whoever reads its usage: the
            // tenant's metrics, and the request's end under a spec that
            // limits tokens. The route makes the two readers' tests first,
            // on the handle it just made: a stream nobody reads builds no
            // observer. A stream whose usage frame the route asked for is
            // scanned whoever reads: its observer keeps that frame from the
            // client.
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
                .flatten();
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
            // For non-streaming requests, preserve headers
            let response_headers = header_utils::preserve_response_headers(res.headers());

            // Cap the buffered read at the ingress payload limit; this is the
            // point where an upstream body is first pulled into memory.
            let mut response = match Self::read_worker_body_capped(
                res.bytes_stream(),
                self.max_payload_size,
                source.worker().url(),
            )
            .await
            {
                Ok(body) => {
                    if status.is_success() {
                        // One reading for the tenant's metrics and for the
                        // request's end. Under a spec that limits tokens
                        // the end takes the answer's tokens, ahead of the
                        // report its route makes. The guard is asked for
                        // its handle behind the two readers' tests: an
                        // answer nobody reads asks it nothing.
                        let callers = self.policy_registry.callers();
                        if usage.is_some() || callers.limits_tokens() {
                            let end = placement::RequestEnd::of(&load_guard);
                            let (route, cached) = (source.route(), usage::CachedPart::Stated);
                            let usage = usage.as_ref();
                            usage::read_whole(route, &body, usage, &end, callers, samples, cached);
                        }
                    }
                    let mut response = Response::new(Body::from(body));
                    *response.status_mut() = status;
                    *response.headers_mut() = response_headers;
                    mark_upstream_answer(&mut response);
                    response
                }
                Err(mut error_response) => {
                    // The worker's head promised a body the read did not
                    // finish: the outcome stays with the answer until it
                    // stands as the request's final one.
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

            // load_guard dropped here automatically after response body is read
            response
        }
    }

    /// Forward a raw request body to `worker` as a chunked stream.
    ///
    /// The body is never buffered: a counting wrapper caps it at the ingress
    /// payload limit (over-limit → 413, upstream send aborted) and a watchdog
    /// aborts the dispatch once the sender waits on the client for
    /// `stream_stall_timeout` (→ 408; the clock pauses under worker
    /// backpressure). The response relay is the buffered path's, with SSE
    /// detected from the worker's Content-Type because the request's `stream`
    /// flag is unread.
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
        (load_guard, count): (WorkerLoadGuard, CountAtSend),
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
                rechunk: None,
                usage,
                // The request went unread: nobody knows its samples, and
                // nobody asked its worker for a usage frame.
                samples: None,
                keeps_frame: false,
            },
            source,
            load_guard,
        )
        .await
    }

    /// Build the public rerank response.
    ///
    /// Rerank is the one HTTP route whose response the gateway constructs
    /// itself instead of passing the worker's through, so the model it reports
    /// has to be canonicalized here. `canonical_model` is set only when the
    /// client addressed the model by an alias; reporting the alias would make
    /// this route disagree with every other one about which model ran.
    ///
    /// The worker's body is read as a [`RerankWorkerResponse`]: the bare
    /// result list or the Cohere-style `results` object, in either's spelling
    /// of the score and the document, so a worker of any of the rerank
    /// contracts answers in the gateway's one shape. The results are sorted
    /// highest score first whatever order the worker used, and `top_k` and
    /// `return_documents` are applied to that order, whatever the worker
    /// made of them; the worker's `usage` and `id` are carried, the request's
    /// `rid` naming the answer when given.
    ///
    /// The worker body read is capped at `max_body_bytes`; a larger body is a
    /// misbehaving worker and yields a 502 `upstream_response_too_large`; a
    /// body cut short in transit a 502 `read_response_body_failed` and one in
    /// no rerank shape a 502 `call_upstream_decode_error`, the relay's own codes
    /// for a worker body it could not read and one it could not decode.
    pub(super) async fn build_rerank_response(
        req: RerankResponseSpec,
        canonical_model: Option<&str>,
        response: Response,
        max_body_bytes: usize,
    ) -> Response {
        let (parts, response_body) = response.into_parts();
        // Each answer built here replaces the dispatch's one and keeps the
        // worker named on it, for the client and the access log.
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
                warn!(%status, content_type, "Rerank worker response is in no rerank shape: {e}");
                return keep_worker(error::bad_gateway(
                    "call_upstream_decode_error",
                    format!(
                        "Rerank response from worker ({status}, {content_type}) is not a rerank answer: {e}"
                    ),
                ));
            }
        };
        let model = canonical_model.map_or(req.model, ToOwned::to_owned);
        // The client's `rid` names the answer when given, the worker's id
        // otherwise; the response sorts the results highest score first,
        // whatever order the worker used, and `top_k` cuts that order.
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

/// What a route that holds `request`'s body states of it for Grand Central
/// alone, where the placement makes the route's call: the body's output
/// limit, its caller's tenant where the spec in force reads it, read off
/// `caller`, and under a limit of tokens the body's own size
/// ([`Callers::states_sized`]). Both HTTP routers make this one call.
///
/// The size is the tenant rate limiter's own estimate of the body
/// ([`TenantCharge::estimated_input_tokens`]): every token id it states,
/// else 1.3 tokens a word of its text. The gateway walks a body one way,
/// so a spec's limit and the limiter count one number. Under a spec with
/// no such limit the body is not walked.
///
/// `sized` is the request's own size, which its attempts share
/// ([`BodyTokens`]): a request is walked once however often it is placed,
/// and a request under the limiter is not walked again here. A route that
/// hands the limiter no tenant holds none and states no size: the limiter
/// charges such a route nothing, and its requests take the estimate's
/// defaults, which nothing asks for.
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

/// A request's own size in tokens for its placements under a limit of
/// tokens ([`stated_of_body`]), on a route that hands the tenant rate
/// limiter a tenant to charge.
pub(super) enum BodyTokens {
    /// The limiter's own estimate of the body, made before any dispatch: a
    /// request under the limiter is walked once for the two.
    Charged(u32),
    /// No limiter estimated the body. The request's first placement under
    /// the limit walks it and fills the cell, and each later one reads it.
    /// No routing text is handed on: the estimate reads the body, which a
    /// caller's tokens header does not stand for.
    Walked(OnceLock<u32>),
}

impl BodyTokens {
    /// The size of a request the limiter made `estimate` of, or of one
    /// outside the limiter.
    pub(super) fn of(estimate: Option<&TenantEstimate<'_>>) -> Self {
        match estimate {
            Some(estimate) => Self::Charged(estimate.estimated_input_tokens),
            None => Self::Walked(OnceLock::new()),
        }
    }

    /// The size of `request`'s body, walked here at most once.
    fn of_body<T: TenantCharge>(&self, request: &T) -> u32 {
        match self {
            Self::Charged(tokens) => *tokens,
            Self::Walked(cell) => *cell.get_or_init(|| request.estimated_input_tokens(None)),
        }
    }
}

/// Why a capped read of a worker body ended before the body was whole.
pub(super) enum BodyReadError {
    /// The body passed the limit.
    TooLarge,
    /// The transport failed under the read, or the request's timeout ran out.
    Transport(reqwest::Error),
}

/// The most chunks of a worker body a capped read holds as they came. Each
/// costs a handle beside its payload and holds the transport buffer it was
/// read into, so past this count the body is joined as each chunk comes.
const HELD_CHUNKS_MAX: usize = 16;

/// Buffer a worker response body, capped at `limit` bytes: the body, or why
/// the read ended. Each caller answers the two ends in its own words.
pub(super) async fn read_body_capped<S>(mut stream: S, limit: usize) -> Result<Bytes, BodyReadError>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Unpin,
{
    let mut first = Bytes::new();
    let second = loop {
        let Some(chunk) = stream.next().await else {
            // A body of one chunk is handed back as it came, without a copy.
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
    // From the second chunk on, the chunks are held as they came and copied
    // once, at the end, into one buffer of the body's length: no buffer grows
    // on the way, and none ends with room left over. Past `HELD_CHUNKS_MAX`
    // chunks the body is joined as each chunk comes instead.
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
            // The buffer a join from the first chunk on holds by now, made
            // at once by the growth rule of the standard buffer, which the
            // standard library does not promise: the length of the first two
            // (at least 8 bytes), then at each later chunk that did not fit
            // the larger of the filled length and twice the room. So the held
            // chunks are copied once and each later chunk grows it as it
            // would have grown.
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

/// The 502 for a body of `worker` above `limit` bytes, under its own code.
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

/// Whether the worker itself answered the request `response` ends, for
/// Grand Central's hearing ([`placement::Placed::ended`]): the answer
/// carries the worker's mark, or it is the router's refusal of a body the
/// worker gave over the limit, known by its own code. That refusal carries
/// no mark: the mark's other readers take it as before.
pub(super) fn worker_answered(response: &Response) -> bool {
    is_upstream_answer(response)
        || extract_error_code_from_response(response) == WORKER_BODY_TOO_LARGE
}

/// Post-dispatch inputs for the rerank response builder; the request itself
/// (documents included) is released at dispatch.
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

/// Build the multipart body forwarded to the worker.
///
/// `canonical_model` is set only when the client addressed the model by an
/// alias. The worker was registered under the canonical ID and has never heard
/// of the alias, so that is the name the form carries.
///
/// The audio is borrowed so a second form can be built from it. Its bytes are
/// shared, and each form takes a copy of its file name.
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

    // Wrap the already-buffered Bytes in a reqwest Body (Arc refcount, no
    // additional copy) instead of Part::bytes, which would force a Vec copy.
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
    // The form's other text parts, in order, under the names they came with.
    for (name, value) in &body.other {
        form = form.text(name.clone(), value.clone());
    }

    Ok(form)
}

/// The response for a classified placement failure of `model_id`, not yet reported.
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
    // Building the 503 counts a shed. The body may still name another model.
    AllOverloaded,
    // Before any wait, the streamed route needs the body's model for this shed.
    OfModel(Response),
}

/// The typed route reuses the refusal only if the body names the same model.
#[derive(Clone)]
struct HandedBackRefusal {
    model: Arc<str>,
    refusal: Arc<parking_lot::Mutex<Option<SelectionRefusal>>>,
}

impl HandedBackRefusal {
    fn carry(req: &mut Request<Body>, model: &str, refusal: SelectionRefusal) {
        if let Some(caller) = req.extensions_mut().get_mut::<TenantRequestMeta>() {
            let refusal = Arc::new(parking_lot::Mutex::new(Some(refusal)));
            caller.insert_extension(Self {
                model: model.into(),
                refusal,
            });
        }
    }
}

/// The terminal accounting of one HTTP route: the labels its router
/// metrics carry and the finalizers that write them, one per way the
/// request ends. `Router::begin_route` builds it for the typed route,
/// which ends through `answered_typed`, and for the multipart
/// transcription route, which ends through `answered` and `answered_as`.
#[derive(Clone)]
struct RouteOutcome<'a> {
    model_label: Cow<'a, str>,
    endpoint: &'static str,
}

impl RouteOutcome<'_> {
    /// Finalize router metrics for an early error that never reached an
    /// upstream worker (model_not_found, no available workers, build
    /// failure). Without this, pre-send failures
    /// silently disappear from router_upstream_responses / router_error.
    fn pre_send_error(&self, response: &Response) {
        let rstatus = response.status();
        Metrics::record_router_upstream_response(
            metrics_labels::ROUTER_HTTP,
            rstatus.as_u16(),
            extract_error_code_from_response(response),
        );
        // Response-aware: a terminal shed carries a retryable status but
        // must still count as a router error.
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

    /// A request the worker never answered. Its synthetic status feeds the
    /// worker circuit breaker, by the request's `ledger`, and the
    /// worker-error metric (transport failures, timeouts and connect errors
    /// must be visible to health tracking so the same bad worker isn't picked
    /// repeatedly), then the upstream-response counter and, as on
    /// `route_typed_request`, the terminal router_error counter.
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

    /// The router's terminal metric of an answered request: its duration on
    /// a success, else the error class of its status.
    fn answered(&self, status: StatusCode, start: Instant) {
        self.answered_as(status, error_reason_from_status(status), start);
    }

    /// [`Self::answered`] with the error counter's reason given: the
    /// buffered transcription answer names the gateway's own read failure
    /// by its code, not by the worker-style reason of its status.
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

    /// [`Self::answered`] for the typed route, whose answer may be replayed:
    /// the duration on a success, else the response's own error class and
    /// reason. The response is the request's answer whether it was
    /// definitive at once or the last retryable one before the retries ran
    /// out, so it counts once either way; the retry executor's exhaustion
    /// counter records the spent retries beside it.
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

    /// The same labels, owned: what the stream relay's task carries.
    fn into_owned(self) -> RouteOutcome<'static> {
        RouteOutcome {
            model_label: Cow::Owned(self.model_label.into_owned()),
            endpoint: self.endpoint,
        }
    }
}

/// The worker's side of a request's outcome: the status feeds its circuit
/// breaker by the request's `ledger`, one failure a request however many
/// of its attempts met the worker, and a server error the worker-error
/// metric.
fn worker_outcome(ledger: &AttemptLedger, worker: &dyn Worker, status: StatusCode) {
    ledger.record_outcome(worker, status.as_u16());
    worker_error(status);
}

/// The worker-error metric of a server error.
fn worker_error(status: StatusCode) {
    if status.is_server_error() {
        Metrics::record_worker_error(
            metrics_labels::WORKER_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            error_type_from_status(status),
        );
    }
}

/// Relays a streamed transcription body to the client; the worker's and the
/// router's outcome is attributed when the stream ends, by the relay task,
/// which holds the request's `charges` for the breaker's sample.
///
/// The task tells Grand Central the same status through `end`, its
/// handle on the request's end. A client that left a good answer is told
/// by nobody, as on the typed route's relay.
#[expect(
    clippy::too_many_arguments,
    reason = "the answer, its accounting and the request's end are passed separately"
)]
fn relay_transcription_stream(
    res: reqwest::Response,
    status: StatusCode,
    worker: &Arc<dyn Worker>,
    end: placement::RequestEnd,
    load_guard: WorkerLoadGuard,
    outcome: RouteOutcome<'_>,
    charges: Charges,
    start: Instant,
) -> Response {
    // Preserve the upstream content-type verbatim. A `stream=true`
    // hint from the client doesn't guarantee the worker actually
    // streams — whisper backends may ignore it and return a normal
    // JSON body (success or 4xx error). Don't relabel non-SSE
    // responses as SSE; leave that judgment to whatever the worker
    // set.
    let mut response_headers = header_utils::preserve_response_headers(res.headers());
    header_utils::insert_routed_worker_id(&mut response_headers, worker.redacted_url());
    let stream = res.bytes_stream();
    // Bounded channel applies backpressure: if the downstream client
    // is slow, the upstream relay awaits on `send` rather than piling
    // chunks in memory.
    const STREAM_RELAY_BUFFER: usize = 32;
    let (tx, rx) = mpsc::channel::<Result<Bytes, String>>(STREAM_RELAY_BUFFER);
    // Attribute worker-level and router-level outcomes to the actual
    // stream completion from inside the relay task: a mid-stream error
    // after a 2xx header, or a non-streaming 5xx header returned under
    // `stream=true`, must be visible to circuit-breaker + worker-error
    // + router-error metrics. Recording only at header time would mis-
    // classify those.
    let worker_for_stream = worker.clone();
    let stream_header_status = status;
    let outcome = outcome.into_owned();
    #[expect(
        clippy::disallowed_methods,
        reason = "fire-and-forget stream relay; gateway shutdown need not wait for individual stream forwarding"
    )]
    tokio::spawn(async move {
        let mut stream = stream;
        let mut stream_failed = false;
        let mut client_disconnected = false;
        // One wait for the client's leaving, kept across the chunks (a
        // `closed()` per `select!` round registers and drops a waiter on
        // every chunk; kept, it registers once).
        let client_gone = tx.closed();
        tokio::pin!(client_gone);
        loop {
            tokio::select! {
                chunk = stream.next() => match chunk {
                    // An upstream body can yield a zero-length chunk (the
                    // chunked-encoding terminator surfaces as one). Forwarded,
                    // hyper's h2 server sends it as an empty non-END_STREAM
                    // DATA frame, and h2 >= 0.4.16 clients count those per
                    // connection (never reset) and close the connection with
                    // ENHANCE_YOUR_CALM after 100 — i.e. after ~100 streamed
                    // responses on one client connection. Carry no bytes, send
                    // no frame.
                    Some(Ok(bytes)) if bytes.is_empty() => {}
                    Some(Ok(bytes)) => {
                        if tx.send(Ok(bytes)).await.is_err() {
                            client_disconnected = true;
                            break;
                        }
                    }
                    Some(Err(e)) => {
                        stream_failed = true;
                        let _ = tx.send(Err(format!("Stream error: {}", cause(&e)))).await;
                        break;
                    }
                    None => break,
                },
                // Client gone with no chunk in flight (long prefill,
                // stalled upstream): break so the reqwest stream drops,
                // closing the upstream connection and letting the
                // engine abort generation.
                () = &mut client_gone => {
                    client_disconnected = true;
                    break;
                }
            }
        }
        // Effective status = BAD_GATEWAY if the relay failed, else the
        // worker's header status. Covers both "5xx header returned
        // while stream=true" and "200 header then mid-stream break".
        let effective_status = if stream_failed {
            StatusCode::BAD_GATEWAY
        } else {
            stream_header_status
        };
        charges.record_outcome(worker_for_stream.as_ref(), effective_status.as_u16());
        worker_error(effective_status);
        // The engine hears the status the breaker took. A relay that failed
        // is the gateway's word, not the worker's answer.
        if !(client_disconnected && stream_header_status.is_success()) {
            end.report(effective_status.as_u16(), || !stream_failed);
        }
        // A client disconnect gets no terminal router metric: it is
        // neither a completed request (duration) nor a router or
        // worker failure (error). Worker-level attribution above
        // still applies — the header status is a worker fact.
        if client_disconnected {
            return;
        }
        outcome.answered(effective_status, start);
    });
    // The load guard rides in the body's own stream: released when
    // the body is dropped, at its end or when the client leaves.
    let body = Body::from_stream(GuardedStream::new(ReceiverStream::new(rx), load_guard));
    let mut response = Response::new(body);
    *response.status_mut() = status;
    *response.headers_mut() = response_headers;
    response
}

/// Buffers a transcription body, read under the ingress payload cap; the
/// worker's and the router's outcome is attributed from the response the
/// client sees. Grand Central hears that response's status through
/// `placed`, the attempt's answer: the worker answered where its body was
/// read whole, or was refused for its size.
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
    // The same capped read as every typed route's buffered answer: a
    // body above the ingress payload limit is a misbehaving worker
    // and ends as a 502 before memory grows, and the request's own
    // timeout ends the request as it does before the head.
    let (mut response, reason, read) =
        match Router::read_worker_body_capped(res.bytes_stream(), max_payload_size, worker.url())
            .await
        {
            Ok(body) => {
                let mut response = Response::new(Body::from(body));
                *response.status_mut() = status;
                *response.headers_mut() = response_headers;
                // The worker's own answer: its status names the reason.
                (response, error_reason_from_status(status), true)
            }
            // The gateway's own answer for a read that failed (a body cut
            // short, one over the limit, the request's timeout): its code
            // names the reason, not the worker-style reason of its status.
            Err(error_response) => {
                let reason = error_reason_for_response(&error_response);
                (error_response, reason, false)
            }
        };
    // The routed worker's id on the error answers too, as the typed
    // routes' buffered arm sets it.
    header_utils::insert_routed_worker_id(response.headers_mut(), worker.redacted_url());

    // Non-streaming: classify metrics off the final response the client
    // will actually see. A body-read failure can rewrite a 2xx upstream
    // into a local 5xx, and we want the circuit breaker + metrics to see
    // that. Streaming outcomes are owned by `relay_transcription_stream`.
    let final_status = response.status();
    worker_outcome(ledger, worker, final_status);
    placed.ended(final_status.as_u16(), || read || worker_answered(&response));
    outcome.answered_as(final_status, reason, start);

    response
}

/// True for transport failures surfaced without any response: no upstream
/// status, not a timeout, and not a response-phase (body/decode) or local
/// (builder/redirect) error. The dominant producer is a pooled connection
/// the backend closed while idle; the backend never processed the request,
/// so one resend is safe for any route.
fn is_pre_response_transport_error(e: &reqwest::Error) -> bool {
    e.status().is_none()
        && !e.is_timeout()
        && !e.is_body()
        && !e.is_decode()
        && !e.is_builder()
        && !e.is_redirect()
}

/// Await `future` with no tracing dispatcher in scope.
///
/// hyper's client executor spawns every new pooled connection with
/// `in_current_span()`. A connection created while a request span is current
/// would enter that span on each of its polls, for every later request it
/// serves, and keep the span alive for the connection's life. The upstream
/// send is polled under the no-op dispatcher instead, so a connection it
/// creates runs under no span.
async fn untraced<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    std::future::poll_fn(|cx| {
        tracing::dispatcher::with_default(&tracing::Dispatch::none(), || future.as_mut().poll(cx))
    })
    .await
}

/// Send with a single retry on pre-response transport failures. Requests
/// whose body cannot be cloned (multipart streams) fail through unchanged;
/// the transcription route builds such a request again itself.
pub(crate) async fn send_with_stale_conn_retry(
    builder: reqwest::RequestBuilder,
) -> Result<reqwest::Response, reqwest::Error> {
    let retry = builder.try_clone();
    match untraced(builder.send()).await {
        Err(e) if is_pre_response_transport_error(&e) => match retry {
            Some(retry) => {
                Metrics::record_upstream_send_retry(metrics_labels::ROUTER_HTTP);
                untraced(retry.send()).await
            }
            None => Err(e),
        },
        other => other,
    }
}

pub(super) fn convert_reqwest_error(e: reqwest::Error) -> Response {
    // The error's words and its causes, without the URL reqwest puts in them:
    // the worker's address is logged by the caller and is not the client's.
    let message = cause(&e);

    // The request's own timeout (the client's budget: `--request-timeout-secs`
    // or the worker's `timeout_secs`), before the head or while the body is
    // read, is the end of the request: the 504 goes to the client once, with
    // no replay on another worker (see `retry::request_timeout_response`).
    if is_request_timeout(&e) {
        return request_timeout_response(message);
    }

    // reqwest files a request timeout under `Kind::Request` (with a `TimedOut`
    // source), so `is_request()` is true for it as well: the timeout and
    // connect arms have to be consulted before the generic request arm, or a
    // timed-out upstream reads as a plain 500 and the 504 path is unreachable.
    // The timeouts left here are not the request's own (the connect timeout,
    // a timeout below the client): the worker's failure, answered as before
    // and replayed.
    // The worker's side failing under the call is the upstream's failure
    // (502), as the disaggregated routers answer their start failures and
    // the capped body read answers a body over its limit: the connect
    // refused, the connection reset or closed before the head (the client
    // files it as a request fault), the answer that did not decode or ended
    // before it was whole (its decode fault; no route hands this conversion
    // a body-read fault today, the relay's own reads answer those under
    // their codes). The gateway's own side keeps the 500: a builder fault,
    // a redirect it did not follow. A body the gateway forwards does not
    // fail the send on its own: the one route that streams one answers its
    // inbound fault and its cap (400, 413) before this conversion, and
    // every other route sends a buffered body; were such a fault to arrive,
    // the client files it as a request fault too (its body kind is the
    // response body's read), not as the gateway's. Every code stays what
    // it was, and the retry layer replays a 502 as it replayed the 500.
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

/// Whether a card of `worker` names an alias.
fn names_an_alias(worker: &Arc<dyn Worker>) -> bool {
    let models = &worker.metadata().spec.models;
    models.iter().any(|card| !card.aliases.is_empty())
}

/// What `workers` say together to the decision of a request's body path,
/// for their generation to keep; `None` at the first one that is not the
/// built-in type, as nothing a worker of another type says is kept.
fn kept_body_facts(workers: &[Arc<dyn Worker>]) -> Option<BodyFacts> {
    let mut facts = BodyFacts {
        aliased: false,
        mutates: false,
    };
    for worker in workers {
        // The type of the object itself: `Worker::as_any` is a worker's own
        // answer, and one that wraps a built-in worker may give that one.
        let object: &dyn std::any::Any = &**worker;
        if !object.is::<BasicWorker>() {
            return None;
        }
        facts.aliased |= names_an_alias(worker);
        facts.mutates |= worker.mutates_request();
    }
    Some(facts)
}

impl Router {
    /// Gather this router's per-request state for the shared decision matrix
    /// in [`crate::routers::common::body_policy`].
    fn request_body_path(&self, headers: &HeaderMap, wasm_request_hooks: bool) -> BodyPath {
        // What built-in workers say together is kept by their membership
        // generation: the first decision behind a membership change reads
        // them, every later one reads the kept answers and walks no worker.
        // A worker of another type may change an answer on the handle the
        // generation holds, so with one among them nothing is kept, and
        // each question below walks the generation's pool to its first yes
        // at every decision.
        let (generation, held_back_edit) = self.worker_registry.fleet_and_held_back_body_edit();
        let kept = generation.body_facts(kept_body_facts);
        let live = || generation.pool(RoutingPool::HttpRegular);
        decide_body_path(&BodyPathInputs {
            routing_key_override: self.policy_registry.routing_key_override_enabled(),
            // The body question: a document keyed by a request's own id
            // keeps the body as one that reads the text does.
            policy_needs_text: self
                .policy_registry
                .any_policy_needs_request_body(Some(headers)),
            // A worker knows a model's canonical id alone, and only a body
            // read here has an alias in it rewritten to that id.
            model_ambiguous: self.worker_registry.model_count() > 1
                || match kept {
                    Some(facts) => facts.aliased,
                    None => live().iter().any(names_an_alias),
                },
            worker_mutates_body: held_back_edit
                || match kept {
                    Some(facts) => facts.mutates,
                    None => live().iter().any(|worker| worker.mutates_request()),
                },
            wasm_request_hooks,
            content_length: header_utils::content_length(Some(headers)).map(|len| len as u64),
            // The model sits inside the unread body, so any per-model retry
            // override that still allows retries must count as
            // retries-enabled.
            retries_enabled: self.retry_config.max_retries > 1
                || self
                    .worker_registry
                    .any_model_retry_override_enables_retries(),
            max_buffered_request_bytes: self.max_buffered_request_bytes,
            tenant_rate_limited: self.rate_limit_manager.is_some(),
            message_thread: header_utils::anthropic_beta_named(headers, "message-threads"),
        })
    }

    /// The worker whose model a request that states none is placed under
    /// where an engine decides: the first HTTP worker of a fleet that
    /// serves one model alone. Every worker of such a fleet names that
    /// model. Stated to the engine, the model finds the binding that names
    /// it, as for a request that names it. Two roads ask: a body streamed
    /// through unread, whatever it names ([`Self::route_streaming_request`]),
    /// and a typed request that names no model
    /// ([`Self::route_typed_request_once`]). So one body is decided alike
    /// whether it streams or buffers. The classic road asks the model-less
    /// id's policy and reads no worker for a name.
    ///
    /// `Err` is why the fleet it reads names nobody: several models, which
    /// untagged workers beside a model make, or no HTTP worker. A typed
    /// request is then placed under the model-less id, which a fleet of
    /// untagged workers names itself, and a streamed body is read first.
    fn worker_of_the_served_model(&self) -> Result<Arc<dyn Worker>, &'static str> {
        let fleet = self.worker_registry.global_generation();
        if fleet.routing().several_models() {
            return Err(REASON_MODEL_AMBIGUOUS);
        }
        let first = fleet.pool(RoutingPool::HttpRegular).first().cloned();
        first.ok_or(REASON_NO_AVAILABLE_WORKER)
    }

    /// What a streamed request states where the engine decides or a
    /// controller is asked: its caller alone, off the meta its tenant
    /// resolution left on it. The meta is looked up under a spec that
    /// reads a caller, and nowhere else. `None` under a spec with a
    /// limit of tokens, whose requests are not streamed: such a limit
    /// charges the size of a body this road does not read.
    #[inline]
    fn streamed_caller(&self, req: &Request<Body>) -> Option<placement::Stated> {
        let caller = || req.extensions().get::<TenantRequestMeta>();
        let callers = self.policy_registry.callers();
        callers.states_unread(placement::Stated::nothing(), caller)
    }

    /// Streamed pass-through: select a worker from headers alone and
    /// forward the raw body verbatim (JSON validation and normalization
    /// defer to the worker). `Err` hands the request back, body
    /// unconsumed, for the buffered typed path, with a refusal it decided
    /// ([`HandedBackRefusal`]).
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
        // A streamed request reaches no extractor, and the extractor alone
        // decodes a body under `gzip`. A request whose body it decodes is
        // handed back for the buffered path; a body under any other coding
        // streams as a plain body does, its bytes as they came. Asked here,
        // where the body would stream, a request that buffers anyway is not
        // asked.
        if openai_protocol::validated::under_gzip_alone(&req) {
            Metrics::record_request_body_path(BODY_PATH_BUFFERED, REASON_CONTENT_ENCODING);
            return Err(req);
        }
        // A streamed request reaches no handler and none of its extractors:
        // the Messages route's version check is made here, with the route's
        // own answer, before a worker is selected. A refused request takes
        // no turn of the routing policy and is not counted as streamed.
        if route == "/v1/messages" {
            if let Err(refused) = MessagesHeaders::check_version(req.headers()) {
                return Ok(refused);
            }
        }
        // The body is not read, so the route knows no model of the request:
        // it counts and relays under the model-less id. Where an engine
        // decides, the placement alone is asked under the model the fleet
        // serves (below).
        let model_id = UNKNOWN_MODEL_ID;
        // Buffered-path parity: a valid tokens hint is exactly what selection
        // would have received there (text is never extracted alongside it).
        // Streamed requests have no readable body, hence no rid key and no
        // cache namespace: selection keys unpartitioned here, so a request
        // that needs partitioned affinity must take the buffered path.
        // Routing-key override is excluded by the body-path gate above.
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
        let named_by;
        let selected = if own.0.is_none() {
            let selected = self.select_worker_for_model(own, model_id, inputs, scope, stated);
            selected.map_err(|_| None)
        } else {
            // A token limit needs the body's size even with a routing hint.
            let Some(stated) = self.streamed_caller(&req) else {
                Metrics::record_request_body_path(BODY_PATH_BUFFERED, REASON_POLICY_NEEDS_TEXT);
                return Err(req);
            };
            // The engine finds a request's binding by its model. The route
            // states the one this fleet serves, as a typed request names it.
            // A fleet that names none says nothing of the body's model, and
            // a fleet published next may serve it: the body is read first.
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
            // Wait without reading the body, then ask again with the ticket.
            let mut hold = placement::RequestHold::default();
            let mut stated = stated;
            loop {
                let inputs = PlacementInputs {
                    hold: Some(&hold),
                    ..inputs
                };
                let selected = match &decider {
                    placement::Decider::Here(own) => {
                        self.select_worker_for_model(*own, served, inputs, scope, move || stated)
                    }
                    // The spec that reads the caller may change during the wait.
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
                        let shed = matches!(miss, placement::SingleMiss::Shed(_));
                        (waited || shed || miss.is_typed())
                            .then(|| self.selection_refusal(served, served, scope, miss))
                    });
                };
                drop(selected);
                hold = match turn.await {
                    Ok(hold) => hold,
                    Err(refusal) => break Err(Some(SelectionRefusal::Ready(refusal))),
                };
                waited = true;
                // Keep the earlier statement if a new token limit would require a body read.
                stated = self.streamed_caller(&req).unwrap_or(stated);
            }
        };
        // A second model makes even a refusal ambiguous. A new worker may need
        // a body edit. We do not recheck aliases added after the body path was chosen.
        let of_model = !waited && matches!(selected, Err(Some(SelectionRefusal::OfModel(_))));
        if of_model || self.worker_registry.model_count() > 1 {
            let reason = if of_model {
                REASON_NO_AVAILABLE_WORKER
            } else {
                REASON_MODEL_AMBIGUOUS
            };
            Metrics::record_request_body_path(BODY_PATH_BUFFERED, reason);
            if let Err(Some(refusal)) = selected {
                HandedBackRefusal::carry(&mut req, served, refusal);
            }
            return Err(req);
        }
        let placed = match selected {
            Ok(placed) => placed,
            Err(Some(refusal)) => {
                let refusal = self.selection_answer(STREAMED_SITE, served, refusal);
                return Ok(self.refused_unread(route, stream_reason, refusal));
            }
            // Any other miss is answered on the buffered path, which asks
            // the placement again and judges what it says of it.
            Err(None) => {
                Metrics::record_request_body_path(BODY_PATH_BUFFERED, REASON_NO_AVAILABLE_WORKER);
                return Err(req);
            }
        };
        let worker = placed.worker();
        if worker.mutates_request() {
            Metrics::record_request_body_path(BODY_PATH_BUFFERED, REASON_WORKER_MUTATES_BODY);
            return Err(req);
        }
        // The typed route's check at dispatch, asked of a request this path
        // sends, before its body is read.
        let shedding = self.worker_registry.overload_shed_enabled();
        if let Some(shed) = overload::shed_if_worker_overloaded(worker.as_ref(), served, shedding) {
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

        // The outcome is told through the answer where the status is
        // recorded below, so the answer keeps a handle on the request's end.
        let load_guard =
            placed.guard_keeping_end(self.policy_registry.sticky_header_key(Some(req.headers())));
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

        let mut response = self
            .send_streamed_request(
                &headers_with_trace,
                body,
                route,
                usage_target,
                RelaySource::new(model_id, route, Arc::clone(worker)),
                (load_guard, placed.take_count()),
                scope,
            )
            .await;
        InterruptedUsage::record_final(&mut response);
        placement::insert_issued_session(response.headers_mut(), &placed);

        events::RequestReceivedEvent {}.emit();
        let status = response.status();
        let error_code = extract_error_code_from_response(&response);
        // The three streamed-body codes are the client's own faults (an
        // upload that stalled, grew past the limit or broke off before it was
        // forwarded): no worker answered, so they are neither the worker's
        // outcome nor the router's error. The edge family counts them by
        // status and code.
        let client_body_fault = matches!(
            error_code,
            REQUEST_BODY_STALLED | REQUEST_BODY_TOO_LARGE | STREAMED_BODY_ABORTED
        );
        if !client_body_fault {
            // A streamed head's breaker sample is its relay's to take (see
            // `forward_worker_response`), and its end is that relay's to
            // report.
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
        // The duration on a success, else the error class and reason of the
        // answer. This path sends once and never retries, so a worker's
        // retryable status is the request's final answer too and counts like
        // any other; the client's own body faults above do not.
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

/// State of [`StreamBodyLayer`]: the app-level router handle (the manager in
/// production, a concrete router in tests) and the app context carrying the
/// WASM manager.
#[derive(Clone)]
pub struct StreamBodyState {
    router: Arc<dyn RouterTrait>,
    context: Arc<AppContext>,
}

impl StreamBodyState {
    pub fn new(router: Arc<dyn RouterTrait>, context: Arc<AppContext>) -> Self {
        Self { router, context }
    }

    /// The per-request buffer-vs-stream decision as a lean route layer: a
    /// request on a route outside the typed set, or on a family that
    /// buffers, is handed to the route as the route's own future; the route
    /// service is cloned, the preemption token read and a future boxed only
    /// for a request a forward-capable router may stream.
    pub fn layer(self) -> StreamBodyLayer {
        StreamBodyLayer { state: self }
    }

    /// WASM OnRequest hooks read (and may rewrite) the buffered body, so
    /// their presence forces the buffered path. A manager error counts as
    /// present: never stream past a hook we could not enumerate.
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

    /// The regular HTTP router a request may be streamed through, or the
    /// reason it is buffered instead: the family's own [`BodyPolicy`], or a
    /// registration race that turned dispatch model-addressed again (either
    /// arm of the manager lookup).
    fn forward_capable_router(&self) -> Result<Arc<dyn RouterTrait>, &'static str> {
        if let BodyPolicy::MustBuffer(reason) = self.router.request_body_policy() {
            return Err(reason);
        }
        let resolved = match self.router.as_any().downcast_ref::<Gateway>() {
            Some(manager) => manager
                .select_router_for_request(None)
                .ok_or(REASON_MODEL_SELECTION)?,
            None => Arc::clone(&self.router),
        };
        if resolved.as_any().downcast_ref::<Router>().is_none() {
            return Err(REASON_MODEL_SELECTION);
        }
        Ok(resolved)
    }
}

/// The typed routes whose bodies may be streamed, by path; `None` for any
/// other route.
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

/// [`StreamBodyState::layer`].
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

/// The service [`StreamBodyLayer`] wraps a route in. Every typed-JSON
/// request on an eligible route is classified by the router family's
/// [`BodyPolicy`]. A `MustBuffer` family is accounted and passed to the
/// untouched route; a `ForwardCapable` router then decides per request
/// between the streamed pass-through and the route's buffered
/// `Json`/`ValidatedJson` path, always with the body unconsumed on decline.
/// Sits inside the admission layer, so streamed requests hold an admission
/// permit and race the preemption token.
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
        let resolved = match self.state.forward_capable_router() {
            Ok(resolved) => resolved,
            Err(reason) => {
                Metrics::record_request_body_path(BODY_PATH_BUFFERED, reason);
                return Either::Left(self.inner.call(req));
            }
        };
        let wasm_request_hooks = self.state.wasm_request_hooks();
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
                    match http
                        .route_streaming_request(req, route, wasm_request_hooks)
                        .await
                    {
                        Ok(response) => response,
                        Err(req) => route_request(inner, req).await,
                    }
                })
                .await;
            Ok(response)
        }))
    }
}

/// The route's own answer to a request the layer does not stream.
async fn route_request<S>(mut route: S, req: Request<Body>) -> Response
where
    S: Service<Request<Body>, Response = Response, Error = Infallible>,
{
    let Ok(response) = route.call(req).await;
    response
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
        self.route_typed_request(
            headers,
            Some(tenant_meta),
            super::chat_for_upstream(Arc::unwrap_or_clone(body)),
            "/v1/chat/completions",
            model_id,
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
        self.route_typed_request(
            headers,
            Some(tenant_meta),
            Arc::unwrap_or_clone(body),
            "/v1/messages",
            model_id,
        )
        .await
    }

    async fn route_messages_count_tokens(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: CountMessageTokensRequest,
        model_id: &str,
    ) -> Response {
        let route = "/v1/messages/count_tokens";
        self.route_typed_request_of(headers, None, Some(tenant_meta), body, route, model_id)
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
        let resolved_model = self.worker_registry.resolve_model_alias(model_id);
        let canonical_model = resolved_model.as_deref().unwrap_or(model_id);
        if let Some(response) =
            reject_unsupported_responses_effort(canonical_model, model_id, &body)
        {
            return response;
        }
        if let Err(response) = lower_responses_request_for_local_backend(&mut body) {
            return response;
        }
        super::responses_for_upstream(&mut body, canonical_model, model_id);
        self.route_typed_request_resolved(
            headers,
            Some(tenant_meta),
            Some(tenant_meta),
            body,
            "/v1/responses",
            model_id,
            resolved_model,
        )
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
        // The id is the client's text and goes out as one path segment. The
        // form encoder writes a space as `+`, which a path reads as a plus.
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
        // Direct HTTP routers must enforce the same explicit-model contract
        // as Gateway before shared routing can interpret its wildcard.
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
        // The caller's record stays on the request's parts: the selection
        // looks it up where the engine decides.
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
    use openai_protocol::{model_card::ModelCard, profile::ProviderProfile, rerank::RerankResult};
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
        config::types::{PolicyConfig, RoutingKeyOverrideConfig},
        middleware::ReportedRefusal,
        observability::logging::test_support::{test_subscriber, RefusalLineCounter},
        policies::as_cache_aware,
        routers::{
            common::{
                body_policy::{
                    REASON_MESSAGE_THREAD, REASON_NO_CONTENT_LENGTH, REASON_POLICY_NEEDS_TEXT,
                    REASON_RETRYABLE, REASON_RETRY_FORFEITED, REASON_ROUTING_KEY_OVERRIDE,
                    REASON_WASM_REQUEST_HOOK,
                },
                place_request::callers::limiting_tokens_on,
                placement::tests::{engine_on, hearing_engine_on, Refusing},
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

    /// Accepts `kill_first` connections and closes them before any response
    /// bytes, then serves a minimal 200 on every later connection. Returns
    /// (addr, accepted-connection counter).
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

    /// A transcription whose connection the worker closes before any answer
    /// is sent once more, as a typed request is: the client gets the
    /// worker's answer and the worker's breaker is not charged.
    #[tokio::test]
    async fn a_transcription_is_sent_once_more_when_its_connection_closes_unanswered() {
        let (addr, accepted) = flaky_upstream(1).await;
        // One attempt, and a breaker that one failure opens: the answer can
        // only be the resend's, and a charge would show.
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

    /// A held clip sent to the transcription route of `router`.
    async fn transcribe_clip(router: &Router) -> Response {
        transcribe_clip_as(router, false).await
    }

    /// [`transcribe_clip`], asked as a stream where `stream` holds.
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

    /// A transcription whose worker answers a retryable status at its head
    /// goes to another worker of the model, as a typed request does: the
    /// caller reads the answer of the worker that serves it.
    #[tokio::test]
    async fn a_transcription_moves_to_another_worker_behind_a_retryable_answer() {
        let route = ["/v1/audio/transcriptions"];
        let (failing, failed) =
            fixed_status_upstream(&route, StatusCode::SERVICE_UNAVAILABLE).await;
        let (serving, served) = fixed_status_upstream(&route, StatusCode::OK).await;
        let mut router = breaker_router(&[&failing, &serving], fast_retry_config(3), 5);
        router.max_buffered_request_bytes = b"RIFF-clip".len() as u64;

        // Two requests: the rotation names each worker first once.
        for _ in 0..2 {
            assert_eq!(transcribe_clip(&router).await.status(), StatusCode::OK);
        }

        assert_eq!(served.load(AtomicOrdering::SeqCst), 2);
        assert!(
            failed.load(AtomicOrdering::SeqCst) >= 1,
            "the failing worker was asked first at least once"
        );
    }

    /// A transcription whose worker closes every connection unanswered goes
    /// to another worker of the model once its one resend failed too.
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

    /// When every worker answers a retryable status the caller reads the
    /// last worker's answer whole, behind as many attempts as the retry
    /// config allows, each to a worker not yet tried.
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

    /// Audio over the retry buffer cannot be built again: the answer of its
    /// one attempt stands although another worker serves the model.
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

    /// Three attempts of one transcription on a worker that cannot serve it
    /// now are one failure for its breaker, the moved attempts and the relay
    /// of the last answer together: the threshold counts failed requests.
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

    /// The last answer of a streamed transcription is relayed by a task that
    /// outlives its attempt: its breaker sample is the request's too.
    #[tokio::test]
    async fn a_streamed_transcription_charges_its_worker_one_failure_a_request() {
        let route = ["/v1/audio/transcriptions"];
        let (url, hits) = fixed_status_upstream(&route, StatusCode::SERVICE_UNAVAILABLE).await;
        let mut router = breaker_router(&[&url], fast_retry_config(3), 2);
        router.max_buffered_request_bytes = b"RIFF-clip".len() as u64;
        let worker = router.worker_registry.get_all().remove(0);

        let response = transcribe_clip_as(&router, true).await;

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        // The relay's task samples the breaker before it ends the body.
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains("upstream failed"));
        assert_eq!(hits.load(AtomicOrdering::SeqCst), 3);
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
    }

    /// A transcription whose every send fails is one failure for its worker
    /// as well: the sends of the moved attempts and of the last one.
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

    /// The tried list behind two attempts of one transcription that each
    /// move on from `url`, the lone worker of its router. The attempts share
    /// the list as `route_multipart_transcription` hands it to them.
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

    /// A worker that answers a retryable status to two attempts of one
    /// transcription is one engine on the tried list, as on the typed route:
    /// the list's length is the retry number a placement reads.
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

    /// A worker whose sends fail in two attempts of one transcription is one
    /// engine on the tried list as well.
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

    /// A 500 the worker itself answered is its verdict on the audio: a lone
    /// worker is sent the transcription once and its answer is returned with
    /// its body, as a typed request's is.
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

    /// With two workers the transcription moves to the other one once; the
    /// second definitive answer stands, and neither worker is asked again.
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

    /// Audio over the retry buffer is sent once, and its failure stands.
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
        // Create registries
        let worker_registry = Arc::new(WorkerRegistry::new());
        let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));

        // Register test workers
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

    /// The complete text of every event written on this thread's subscriber:
    /// the message and the fields, as a reader of the log sees them.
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

    /// A failed call to a worker is logged log-safe as a whole: a worker
    /// registered with userinfo at a port nobody listens on fails the proxied
    /// GET, and the complete event (the message and every field) carries the
    /// mask, never the user or the secret. The error's own text goes through
    /// `cause`, so the line names no address of its own either, whatever the
    /// HTTP client puts in its `Display`.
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

    /// One of the public GET pass-throughs, on a worker registered with a
    /// trailing slash: the stub is asked for `/get_server_info`, not
    /// `//get_server_info`.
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

    /// The id of a cancel call is the client's text. The worker reads it as
    /// one segment of the cancel route; `.` and `..`, which a URL reads as
    /// steps of the path, are an unknown id and reach no worker.
    #[tokio::test]
    async fn a_cancel_id_reaches_the_worker_as_one_path_segment() {
        use axum::http::Uri;

        // The stub answers every request with the target it read.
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

    /// The cancel call ends on the answer of the worker that holds the call:
    /// its `2xx` above the payload limit is the `502`, and no later answer
    /// replaces it. An error answer above the limit stands only until
    /// another worker answers.
    #[tokio::test]
    async fn a_cancel_answer_above_the_payload_limit_follows_the_fan_out_rule() {
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let mut read = Vec::new();
        // The first worker answers above the limit at once, the second
        // under it a moment later.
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

    /// A `2xx` whose body is cut short is the `502` of the worker that holds
    /// the call: a later worker's `404` does not replace it.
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
        // The other worker answers `404` once the holder has answered.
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

    /// smg-lab #288: the `model` label of the request families is bounded by
    /// the served models. A request for a model no worker serves is counted
    /// under `other` (the value the bounded interner and the `path` label
    /// already use), never under the client's string, so a client cannot
    /// mint series; a served model keeps its own id.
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
        // A healthy gRPC-pipeline worker must never receive the plain HTTP
        // GET that proxy_get_request sends to the selected URL.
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

        // With every HTTP worker unhealthy the proxy has no eligible target,
        // even though the gRPC worker is still healthy.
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

    /// The own placer of `router`, as its routes are handed it: no
    /// controller stands behind a router of these cases.
    fn own_placer(router: &Router) -> placement::OwnPlacer {
        let own = placement::OwnPlacer(router.policy_registry.engine());
        match own.decider(&router.policy_registry) {
            placement::Decider::Here(own) => own,
            placement::Decider::Controller(_) => panic!("no controller is asked"),
        }
    }

    /// The selection of `router` for a request of `model_id` that states
    /// nothing but `rid`.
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

    /// The gateway's stage table supports labels. The first binding limits `model-a` to gold.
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

    /// A worker of `model` at `url` that carries each of `labels`.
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

    /// The gateway takes a spec that lists labels, and holds a labelled
    /// binding's request to the workers that carry them: every typed
    /// request of the model reaches the labelled worker, and the other
    /// worker of the model takes none. A body streamed through unread is
    /// asked under the one model its fleet serves, and so is a typed
    /// request that names no model: the same binding holds each.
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

    /// What the typed route answers a single request by the engine's
    /// word, on a pool whose two workers are open. A model that the policy
    /// spec in force binds no single-request plan for is refused with a
    /// 501 under the cause's own code. A decision the engine refuses is a
    /// 500 under its own code. Neither carries a retry hint, and the route
    /// replays neither. Judged from the pool, each read as every worker
    /// unavailable, with a retry hint. A filter of the spec that keeps
    /// nobody still reads so, and the refusal's line names the filter. A
    /// model nobody serves keeps its 404 under each spec. For the 501 and
    /// the 500 the gateway's own selection has no like case: it reads no
    /// spec, and it has no engine to refuse. Its own miss on a pool that
    /// is down reads as before, and its line keeps the route's own
    /// sentence, with no word of an engine (`single_failure`, in
    /// `model_gateway/src/routers/common/placement.rs`).
    #[tokio::test]
    async fn the_typed_route_answers_a_single_request_by_the_engines_word() {
        let answered = |refusing: Option<Refusing>, model: &'static str| async move {
            let router = create_test_regular_router();
            match refusing {
                Some(refusing) => refusing.single_on(&router.policy_registry),
                // The gateway's own selection, on a pool that is down.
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
            Some("All workers are unavailable (circuit breaker open or unhealthy)")
        );

        for refusing in [Refusing::Unbound, Refusing::Faulted, Refusing::Nobody] {
            let unserved = answered(Some(refusing), "nobody-serves-this").await;
            assert_eq!(unserved.status(), StatusCode::NOT_FOUND, "{refusing:?}");
        }
    }

    /// Loopback POST stub answering `status` with a JSON body on the given
    /// paths, counting the requests it saw.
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

    /// A round-robin router over `worker_urls`, each worker's breaker opening
    /// at `failure_threshold` failures.
    fn breaker_router(worker_urls: &[&str], retry: RetryConfig, failure_threshold: u32) -> Router {
        breaker_router_with_client(worker_urls, retry, failure_threshold, None)
    }

    /// [`breaker_router`] whose workers send through `client` when one is
    /// given (one with a short total timeout, for the request-timeout cases).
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
            policy_registry: Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
            retry_config: retry,
            max_payload_size: 536_870_912,
            stream_stall_timeout: Some(Duration::from_secs(60)),
            max_buffered_request_bytes: 0,
            realtime_registry: Arc::new(RealtimeRegistry::new()),
            webrtc_bind_addr: None,
            webrtc_stun_server: None,
            rate_limit_manager: None,
            tenant_token_metrics_enabled: false,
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

    /// Three attempts of one request on a worker that cannot serve it now are
    /// one failure for its breaker: the threshold counts failed requests, not
    /// attempts.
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

    /// A 500 the worker itself answered is its verdict on the payload: it is
    /// returned at once rather than replayed, and the worker is charged once.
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

    /// With two workers the request moves to the other one once; a second
    /// definitive answer stands.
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

    /// One attempt's selection as the retry loop runs it: a first attempt
    /// places over the whole pool, and once a worker answered the request
    /// definitively no later attempt selects it, tried or not.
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
            let selected = router.select_worker_for_attempt(&attempt, own, UNKNOWN_MODEL_ID, None);
            let worker = router
                .selected_or_refusal(site, UNKNOWN_MODEL_ID, UNKNOWN_MODEL_ID, None, selected)
                .expect("the pool has a worker to give");
            worker.url().to_string()
        };

        // Round robin walks the pool it is handed.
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

    /// Once every breaker is open the verdict clears at the breaker timeout,
    /// not inside a backoff: the 503 is terminal for the retry loop.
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

    /// A worker that answers `/generate` with a 200 after `delay`, counting
    /// the requests it took (on arrival, before the delay).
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

    /// The gateway's client for the request-timeout cases: `timeout` is its
    /// budget for a call to a worker, what `--request-timeout-secs` sets.
    fn client_with_timeout(timeout: Duration) -> Arc<reqwest::Client> {
        Arc::new(http_client_builder().timeout(timeout).build().unwrap())
    }

    /// The request's timeout is its end: one attempt on one worker, the 504
    /// `call_upstream_timeout` to the client after one timeout, no replay on
    /// the other worker, and the worker that timed out charged once.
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

    /// The gateway's response to a worker that answered `body`, with every
    /// document asked for and no `top_k`.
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
        // The Cohere-style object: no document echoed, the object's `usage`
        // carried, its `model` unread.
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
        // `rerank_request` asks for one result and no documents.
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

    /// A worker body cut short in transit (a chunk, then the connection's
    /// error) is a 502 under the relay's code for a body it could not read,
    /// not the size cap's.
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

    /// A worker that answers unsorted: the best row survives `top_k`, and
    /// the answer is sorted highest score first whatever the worker did.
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

    /// The worker's `usage` and `id` ride in the answer, and the client's
    /// `rid` names the answer when given.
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

    /// The body of a worker's answer on `url`'s `/body`, as `client` reads it.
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

    /// The buffered transcription answer's outcome names the reason from
    /// what the client sees: a body the gateway could not read whole (cut
    /// under the read) is a bad gateway under the gateway's own code, counted
    /// as the worker's connection failing (`transport_disconnect`), not as
    /// the worker-style reason of a 502; a body that arrives whole is the
    /// worker's answer, recorded by its status.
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

    /// A body the engine's stream ends with an error is the worker's
    /// transport failing under the call: a bad gateway under the read's code,
    /// the class the over-limit body takes and the one the metrics file the
    /// code under (`transport_disconnect`), never a 500 of the gateway's own.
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

    /// Loopback engine stub whose every answer is a 200 head announcing a
    /// 1000-byte body, twelve bytes of it, and then the closed connection: an
    /// engine that goes away mid-answer, as the client reads it ("end of file
    /// before message length reached").
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only server task; lives no longer than the test"
    )]
    async fn spawn_close_after_headers_stub() -> String {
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

    /// An engine that closes the connection after its head and a few bytes
    /// of the body it announced is answered the same way: a bad gateway
    /// under the read's code, with the client's reason in the message.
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

    /// The request's own timeout running out while the body is read is the
    /// request's end: the same 504 as before the head, and as final. The
    /// timeout also covers the connect and the head, which run on the wall
    /// clock, so it is wide; the clock is paused once the head is in, and
    /// the read runs the timeout out with no wait.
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

    /// A body that comes in several chunks ends in one buffer of its own
    /// length, with no room left over from the reads that built it.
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

    /// A body of many small chunks holds a bounded count of them however many
    /// come: each chunk below counts itself while it lives, and the most that
    /// live at once is the bound of held chunks and the chunk in hand. Past
    /// the bound the body ends in no more room than a join of each chunk as
    /// it comes builds.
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

    /// A body past the held chunks, of a distinct byte a chunk and uneven
    /// lengths, is read whole in the order its chunks came.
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

    pub(super) fn streaming_router(
        policy: PolicyConfig,
        max_payload_size: usize,
        workers: Vec<BasicWorker>,
    ) -> Router {
        streaming_router_with_registry(
            Arc::new(PolicyRegistry::new(policy)),
            max_payload_size,
            workers,
        )
    }

    fn streaming_router_with_key_override(
        policy: PolicyConfig,
        max_payload_size: usize,
        workers: Vec<BasicWorker>,
    ) -> Router {
        streaming_router_with_registry(
            Arc::new(PolicyRegistry::with_override(
                policy,
                RoutingKeyOverrideConfig {
                    enabled: true,
                    ..Default::default()
                },
            )),
            max_payload_size,
            workers,
        )
    }

    fn streaming_router_with_registry(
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
            // Streaming tests exercise the streamed path; 0 never buffers
            // for retries.
            max_buffered_request_bytes: 0,
            realtime_registry: Arc::new(RealtimeRegistry::new()),
            webrtc_bind_addr: None,
            webrtc_stun_server: None,
            rate_limit_manager: None,
            tenant_token_metrics_enabled: false,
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

    /// A worker of one model that declares a second name for it.
    fn aliased_worker(url: &str) -> BasicWorker {
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .models(vec![ModelCard::new("model-a").with_alias("model-a-latest")])
            .build()
    }

    type CapturedUpstreamRequest = Arc<tokio::sync::Mutex<Option<(HeaderMap, Bytes)>>>;

    /// Loopback engine stub: captures the forwarded `/generate` request and
    /// answers with the given content type and body.
    pub(super) async fn spawn_capture_stub(
        content_type: &'static str,
        response_body: &'static str,
    ) -> (String, CapturedUpstreamRequest) {
        spawn_capture_stub_on("/generate", content_type, response_body).await
    }

    /// [`spawn_capture_stub`] serving `path` instead of `/generate`.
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

    /// A request that names the message-threads beta buffers: the thread
    /// layer rebuilds the turn from its body before the route.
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

        // A valid tokens hint waives the text requirement.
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

    /// Content-blind selection cannot tell which model's worker a streamed
    /// request needs; two registered models force the buffered typed path.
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

        // Two workers serving the same lone model stay streamable.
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

    /// A lone model under an alias buffers: a body may name the alias, and
    /// the worker knows the canonical id alone.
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
    }

    /// The body decision reads the regular workers once in a membership
    /// generation: the first decision keeps their answers, a later one
    /// reads the kept answers, and the decision behind a membership change
    /// reads the members of its own generation.
    #[test]
    fn the_body_decision_asks_the_workers_once_a_generation() {
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![]);
        router
            .worker_registry
            .register_or_replace(Arc::new(plain_worker("http://worker1:8080")));
        let headers = headers_with_content_length(Some("64"));
        let streamed = BodyPath::Stream(REASON_RETRY_FORFEITED);
        // The answers the generation of the moment holds; one that holds
        // none would read its workers here.
        let kept = || {
            let generation = router.worker_registry.global_generation();
            generation.body_facts(|_| panic!("no decision kept the answers"))
        };
        let plain = BodyFacts {
            aliased: false,
            mutates: false,
        };

        assert_eq!(router.request_body_path(&headers, false), streamed);
        assert_eq!(kept(), Some(plain), "the first decision keeps the answers");
        assert_eq!(router.request_body_path(&headers, false), streamed);

        // A worker that rewrites its body joins, then leaves: each change
        // publishes a generation, and the request behind it decides by the
        // members of that generation.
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
        assert_eq!(
            kept(),
            Some(BodyFacts {
                mutates: true,
                ..plain
            })
        );
        router.worker_registry.remove(&joined).unwrap();
        assert_eq!(router.request_body_path(&headers, false), streamed);
        assert_eq!(kept(), Some(plain));
    }

    /// A regular worker of another type around a built-in one. It answers
    /// [`Worker::as_any`] with the worker it wraps, says whether it
    /// rewrites its body from a flag that changes on the handle, and counts
    /// how often it is asked. A test may pause its next metadata read.
    #[derive(Debug)]
    struct Wrapper {
        inner: BasicWorker,
        mutates: AtomicBool,
        asked: AtomicUsize,
        metadata_pause:
            parking_lot::Mutex<Option<(thread_mpsc::Sender<()>, thread_mpsc::Receiver<()>)>>,
    }

    impl Wrapper {
        fn around(url: &str) -> Self {
            Self {
                inner: plain_worker(url),
                mutates: AtomicBool::new(false),
                asked: AtomicUsize::new(0),
                metadata_pause: parking_lot::Mutex::new(None),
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
            let pause = self.metadata_pause.lock().take();
            if let Some((reached, resume)) = pause {
                reached.send(()).expect("the test waits for the pause");
                resume
                    .recv_timeout(Duration::from_secs(10))
                    .expect("the test lets the read go");
            }
            self.inner.metadata()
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

    /// A worker of another type is asked at every decision, also one that
    /// answers [`Worker::as_any`] with the built-in worker it wraps: what
    /// it says changes on the handle a generation holds, behind no
    /// membership change.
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

    /// A decision that finds answers kept reads those and asks no worker.
    /// The worker here counts how often it is asked; the test keeps the
    /// answers itself, as the first decision does for built-in workers,
    /// and keeps one this worker does not give.
    #[test]
    fn the_body_decision_asks_no_worker_behind_kept_answers() {
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![]);
        let counted = Arc::new(Wrapper::around("http://worker1:8080"));
        router
            .worker_registry
            .register_or_replace(Arc::clone(&counted) as Arc<dyn Worker>);
        let headers = headers_with_content_length(Some("64"));
        let kept = BodyFacts {
            aliased: false,
            mutates: true,
        };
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

    /// A worker a batch holds back from the fleet is routable already, so a
    /// body edit of its own buffers the body before the fleet shows it.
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

    /// A batch publishing mid-decision leaves its edit in the flag or the fleet read.
    #[test]
    fn the_body_decision_counts_a_body_edit_published_while_it_decides() {
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![]);
        let registry = &router.worker_registry;
        let standing = Arc::new(Wrapper::around("http://worker1:8080"));
        registry.register_or_replace(Arc::clone(&standing) as Arc<dyn Worker>);
        let headers = headers_with_content_length(Some("64"));
        let editing = Arc::new(Wrapper::around("http://worker2:8080"));
        editing.mutates.store(true, AtomicOrdering::SeqCst);
        let (reached, at_pause) = thread_mpsc::channel();
        let (resume, paused) = thread_mpsc::channel();

        let path = std::thread::scope(|scope| {
            let decision = registry.batch_membership(2, || {
                registry.register_or_replace(editing);
                // The decision pauses as it walks the fleet it read.
                *standing.metadata_pause.lock() = Some((reached, paused));
                let decision = scope.spawn(|| router.request_body_path(&headers, false));
                at_pause
                    .recv_timeout(Duration::from_secs(10))
                    .expect("the decision reads the fleet");
                decision
            });
            resume.send(()).expect("the decision waits");
            decision.join().expect("the decision ends")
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

    /// slime posts `/generate` without a `model`. The wildcard id must reach a
    /// model-tagged worker, and the body forwarded upstream must not carry the
    /// gateway's "unknown" placeholder: a model-aware upstream (a sidecar in
    /// front of another gateway) would 404 on it, and SGLang ignores it only
    /// by accident.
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

    /// A DP-aware worker's rank reaches the engine as the body field and as
    /// both rank headers. SGLang 1.0's `/generate` reads `x-override-routed-dp-rank`
    /// when the engine enables request header overrides.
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

    /// The same on an OpenAI route, where SGLang 1.0 reads `X-Data-Parallel-Rank`.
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

    /// A worker without a DP rank sends no rank header.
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

    /// A streamed Messages request reaches no handler, so the handler's
    /// extractor does not check its `anthropic-version`: the stream path
    /// makes the same check, with the same answer, before it selects a
    /// worker. A refused request reaches no worker and takes no turn of the
    /// routing policy.
    #[tokio::test]
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub servers live for the duration of the test process"
    )]
    async fn a_streamed_messages_request_takes_the_version_check() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Two workers that count the Messages requests they receive, under a
        // policy that keeps a rotation: a selection made for a refused
        // request would send both served requests to one worker.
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

        // A dated version is streamed, as before.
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

        // A request without the header is streamed as before, to the
        // rotation's next worker: the refused request took no turn of it.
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

    /// An oversized upload must map to the excluded 413 code. The size is the
    /// client's own fault, so it is no router error either: only the
    /// upstream-response family sees the 413.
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

    /// A stalled uploader must abort with 408 and leave the worker's circuit
    /// breaker untouched: 408 is a retryable status, so recording it as a
    /// worker outcome would trip a threshold-1 breaker here. The stall is the
    /// client's own fault, so it is no router error either: only the
    /// upstream-response family sees the 408.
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

    /// A client abort mid-upload must map to the excluded 400 code and leave
    /// the worker's threshold-1 circuit breaker untouched. The abort is the
    /// client's own fault, so it is no router error either.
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

    /// The streamed path forwards a body unread, the name it gives the model
    /// included: a request to a lone model under an alias goes back to the
    /// buffered path, which sends the worker the canonical id.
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

    /// The routed-worker header names a worker registered with credentials
    /// masked (the URL's userinfo whole), and the request-sent event line
    /// the same; a worker registered without them keeps its header byte for
    /// byte (the tests beside this one read it so).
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
        let workers = router.worker_registry.get_all();
        as_cache_aware(router.policy_registry.get_default_policy().as_ref())
            .unwrap()
            .init_workers(&workers);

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

    /// With retries disabled the parsed request must be freed at dispatch:
    /// the upstream stub refuses to answer until the probe's only remaining
    /// holder is the test itself.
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

    /// `/v1/messages/count_tokens` goes through worker selection to the
    /// worker's own endpoint, carrying the Anthropic protocol headers.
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

    /// Of the engine's `x-override-*` headers only the priority reaches the
    /// worker, on the typed and on the streamed path.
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

    /// The relay renders no prompt, so it cannot give `max_tokens: 0` the
    /// public API's empty message; it refuses the shape with a 400 naming the
    /// field, unary and streamed, and the worker never sees the request. A
    /// positive `max_tokens` is forwarded as before.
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

    /// With retries enabled the request must survive for replay: a 503 on the
    /// first attempt is retried with an identical body.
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

    /// The relayed chat body carries the client's sampling fields as the
    /// client wrote them, on the streamed and the unary path alike. The
    /// request goes through `normalize` as the extractor runs it: that is
    /// where `max_tokens` used to be rewritten into `max_completion_tokens`,
    /// a name an upstream reading only `max_tokens` ignores, answering with
    /// its default length instead of the requested one.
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

    /// The relay forwards the request as its provider profile normalized it:
    /// a MiniMax stream sent without `stream_options` reaches the upstream
    /// asking for the usage chunk the vendor's API always ends a stream with;
    /// a plain served model's stream carries no field the client did not send.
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

    /// A request pinned by a routing key whose worker answers a transient
    /// 503 is retried on another worker, not replayed on the one that just
    /// failed: one attempt there, the second on the other worker, 200.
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

        // Keys hash to either worker; the first one owned by the refusing
        // worker is the case under test (the others succeed in one attempt).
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

    /// reqwest reports a request timeout as `Kind::Request` with a `TimedOut`
    /// source, so `is_request()` is true for it too; the converter has to
    /// consult the timeout arm first or a timed-out upstream is a 500.
    #[tokio::test]
    async fn upstream_timeout_is_a_gateway_timeout() {
        // Never accepted: the connect completes into the backlog and the
        // request then waits for an answer that never comes, so the client
        // timeout fires.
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

    /// A timeout below the client is not the request's own: an `io` timeout
    /// in the error's chain (the OS gave up on a peer that stopped
    /// answering; here the request body's stream reports one) keeps today's
    /// 504 and stays replayable, as a connection that failed under the
    /// request is.
    #[tokio::test]
    async fn a_timeout_below_the_client_is_not_the_requests_own() {
        // A stub that reads the whole request body, so the body's error
        // reaches the client as the send's failure.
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

    /// The answer to a call that never reached its worker tells the client
    /// the reason and not the worker's address: reqwest puts the URL in the
    /// outer error, and the converter leaves it out.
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
        // A reserved port nobody listens at: the connect is refused.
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

    /// A worker that closes the connection before any response byte: the
    /// client files it as a request fault; the answer is the upstream's
    /// failure, replayed on another worker as before.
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

    /// A worker whose body ends before the length its head announced: the
    /// client files the read as a decode fault, and the conversion answers
    /// it as the upstream's failure. No route hands the conversion a
    /// body-read fault today (the relay's own reads answer under their codes;
    /// see `a_body_cut_short_is_one_upstream_failure_on_every_buffered_route`):
    /// the case pins the arm for a caller that will.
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

    /// Each route that buffers a worker's answer reads it through
    /// `read_worker_body_capped`, so a body cut short is the same 502.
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

    /// A worker's 200 that is not the JSON the route asked for, handed to
    /// the conversion: the upstream's failure, as an answer over the payload
    /// limit is. As above, no route reaches this arm today.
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

    /// Accepts one connection, answers a head that announces more body than
    /// it writes, and closes.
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

    /// Loopback engine stub on `path`: answers `content_type` with `chunks`,
    /// one write each, and with `cut` ends the body with an error, so the
    /// server closes the connection before the transfer's end, as an engine's
    /// own server that dies mid-stream does.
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
                    // One write per chunk: the client reads them before the cut.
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

    /// [`spawn_cut_stub`] without the pauses: the head and one chunk leave
    /// the engine's server, and the cut follows as soon as the server has
    /// flushed them (one yield of its task), so the body's error is right
    /// behind the head when the relay starts.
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

    /// A regular worker at `url` whose breaker is half-open: it opened on two
    /// failures, its timeout is over, and one success closes it. The order of
    /// a head's success and a cut's failure is then readable from its state:
    /// the success first closes it and the cut leaves it closed (one failure
    /// under the threshold of two); the cut first opens it again.
    fn half_open_worker(url: &str) -> BasicWorker {
        half_open_worker_closing_after(url, 1)
    }

    /// A half-open worker at `url` whose breaker closes only after `successes`
    /// successes: one recorded head leaves it half-open, a second closes it.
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

    /// A regular worker at `url` whose circuit breaker opens on the first failure.
    fn fragile_worker(url: &str) -> BasicWorker {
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

    /// The events of an SSE body, blank-line separated.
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

    /// An engine's server that closes the connection mid-stream used to leave
    /// the client a transfer that ended in an error: no event said why, and
    /// nothing counted the worker's failure. The relay ends the SSE response
    /// the way the gRPC path does, with a `stream_error` event and `[DONE]`,
    /// and the worker is charged.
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

    /// On a breaker that is not closed, a streamed response's successful head
    /// is recorded before the relay task is spawned, so a body the worker cuts
    /// right behind the head is sampled after the head's success and stands,
    /// instead of being erased by a success recorded after it. Read on a
    /// current-thread runtime, where the relay cannot run before the body is
    /// polled: the half-open breaker is closed by the head's success as soon
    /// as the head is relayed, the response is marked so its caller does not
    /// record it again, and the cut read afterwards is the one failure on the
    /// closed breaker.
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

        let response = router
            .forward_worker_response(
                reqwest::Response::from(upstream),
                StreamRelayMode {
                    is_stream: true,
                    rechunk: None,
                    usage: None,
                    samples: None,
                    keeps_frame: false,
                },
                RelaySource::new("m", "/v1/chat/completions", Arc::clone(&worker)),
                WorkerLoadGuard::with_key(Arc::clone(&worker), None),
            )
            .await;

        // The head is out and the relay has not run: the success is recorded.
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
        // The cut is the one failure after the success: sampled and standing.
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
        assert_eq!(
            sample("smg_worker_cb_consecutive_failures{").as_deref(),
            Some(r#"smg_worker_cb_consecutive_failures{worker="http://127.0.0.1:9"} 1"#),
            "{}",
            handle.render()
        );
    }

    /// Through the typed route on a multi-threaded runtime, against an
    /// engine's server that writes the head and dies at once (the body's
    /// error waits behind the head): the relay task could sample the cut
    /// before the caller recorded the head, and the head's success then
    /// erased the sample. With the head recorded before the relay is spawned,
    /// the half-open breaker is closed by the head and left closed by the
    /// cut, every time.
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

    /// The same, through the streamed route (the raw request body relayed as
    /// it arrives), whose caller records the head itself.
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

    /// The head's success is recorded once per request: with a breaker that
    /// closes after two successes, one clean streamed request leaves it
    /// half-open on both routes. A caller recording the head again behind
    /// `forward_worker_response` would close it (and the guards at the two
    /// callers could be removed unnoticed).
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

    /// A cut that lands inside a frame (the worker died mid-write) leaves the
    /// partial line as it is and writes the error event on its own frame, so
    /// a client that parses frame by frame still reads the typed error.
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

    /// An engine's server on `path` whose head and chunks leave at once as
    /// `content_type` and whose body then never ends, as an engine that
    /// stalls mid-answer does: the client's own timeout is what ends the
    /// read.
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

    /// A stream the gateway's request timeout cuts ends with the event that
    /// names the timeout, the code of the 504 the same request gets unary,
    /// and with `[DONE]`.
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

    /// A stream the gateway's request timeout ends is its worker's failure,
    /// as the timeout of a request that is not streamed is
    /// (`a_request_timeout_is_answered_once_and_not_replayed`), and a closed
    /// breaker's one sample of that stream: two such streams in a row open a
    /// breaker with a threshold of two, the next request finds no worker, and
    /// the outcome series counts the two failures alone. The head's success
    /// used to set the failure streak back between the two, and was counted.
    /// The timeout also covers the connect and the head, which run on the
    /// wall clock, so it is wide; the clock is paused once a head is in, and
    /// the body's read runs the timeout out with no wait.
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
        // One sample a stream: the two failures, and no head's success.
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

    /// On the Messages API the same cut ends the stream with the API's own
    /// error event, typed `api_error` as the gRPC path types a worker's
    /// failure there; the protocol has no `[DONE]`.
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

    /// A body the worker streams under any other content type is cut as
    /// before, so a partial document is not taken for a complete one, and the
    /// worker is charged the same.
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

    /// A stream the worker completes is relayed as it was: nothing is added
    /// and the worker is not charged.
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

    /// A refusal this router answers on its own is marked as reported for
    /// the access log and written at WARN within the per-second allowance,
    /// never at ERROR: the `no_available_workers` 503 of a drained pool and
    /// the `model_not_found` 404 of a model nobody serves, each under a
    /// client retrying at once.
    #[tokio::test]
    async fn a_refusal_is_marked_and_written_at_warn_within_the_allowance() {
        let errors = Arc::new(AtomicUsize::new(0));
        let refusal_lines = Arc::new(AtomicUsize::new(0));
        let _subscriber = test_subscriber(RefusalLineCounter {
            errors: Arc::clone(&errors),
            refusal_lines: Arc::clone(&refusal_lines),
        });
        let router = create_test_regular_router();
        for worker in router.worker_registry.get_all() {
            worker.set_status(openai_protocol::worker::WorkerStatus::NotReady);
        }
        let allowance = usize::try_from(placement::REFUSAL_LINES_PER_SECOND).unwrap();
        let refusals = 5 * allowance;

        for (model, status, code) in [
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
        ] {
            for _ in 0..refusals {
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
        }
        assert_eq!(
            errors.load(AtomicOrdering::Relaxed),
            0,
            "a refusal is not an error of the gateway"
        );
        assert!(
            refusal_lines.load(AtomicOrdering::Relaxed) <= 2 * allowance,
            "{refusals} refusals of each kind inside one second write at most {allowance} lines each"
        );
    }

    /// A refusal this router answers on its own (its pool drained) is counted
    /// as `unavailable`, not as a backend's error: no worker was contacted.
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

    /// A request whose every attempt came back retryable (two workers, each
    /// answering 503) is answered with the last attempt's status once its
    /// retries are spent. That answer is the request's failure: counted once
    /// in the router error family under the status's class and reason,
    /// beside the exhaustion counter, as the gRPC pipeline counts the same
    /// outcome. The duration family stays empty: nothing succeeded.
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

    /// The streamed-body route sends once and never retries, so a worker's
    /// retryable status is the request's final answer too: counted once in
    /// the router error family under the status's class and reason, with no
    /// exhaustion recorded (there was no retry budget to spend).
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

    // --- Streamed deltas per provider profile ---------------------------------
    //
    // The delta re-slicing of `routers::common::sse_rechunk` is MiniMax's
    // stream contract and applies to MiniMax models only: under every other
    // model id, and under a served model aliased under another vendor's name,
    // the relay forwards every upstream SSE event before the next one exists.
    // A guard: these tests pass on the code they were written against.

    /// Deltas per stream: two characters each, so a re-slicer holds all of
    /// them (their total stays under its slice threshold) until an idle flush
    /// or the end of the stream.
    const RELAY_DELTAS: usize = 12;
    /// The upstream parks after this many deltas until the client has read
    /// their text: whatever the client reads meanwhile left before the next
    /// delta existed, with no clock in the assertion.
    const RELAY_PARK_AFTER: usize = RELAY_DELTAS / 2;
    /// The client's patience per half; a path that held the deltas back
    /// fails here instead of hanging the suite.
    const RELAY_PATIENCE: Duration = Duration::from_secs(10);

    /// The text of upstream delta `i`.
    fn relay_text(i: usize) -> String {
        format!("{i:02}")
    }

    /// A worker whose chat completion streams `RELAY_DELTAS` short deltas and
    /// `[DONE]`, parked after `RELAY_PARK_AFTER` of them until `resume` fires.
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

    /// The next non-empty content delta of the SSE body, `None` at its end.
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

    /// Every upstream delta left the relay as its own event before the next
    /// delta existed, on both sides of the park.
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

    /// A served model aliased under a Kimi name takes Kimi's profile for
    /// either name (alias names unique to this test: the table is
    /// process-wide), and Kimi's profile re-slices nothing.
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

    /// MiniMax's stream contract: the relay holds the short deltas and
    /// re-slices them into fewer, larger events (the parked half leaves on
    /// the idle flush), the text unchanged.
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

    /// A family that buffers every body (the trait's default policy).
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

    /// Routes behind the stream-body layer that answer with the body they
    /// were handed.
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

    fn sized_post(path: &str, body: &'static str) -> Request<Body> {
        Request::builder()
            .method(Method::POST)
            .uri(path)
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .header(CONTENT_LENGTH, body.len())
            .body(Body::from(body))
            .unwrap()
    }

    /// The lean layer does what the `from_fn` form did on the paths that do
    /// not stream: a family that buffers, and a route outside the typed set,
    /// hand the request to the route with its body intact.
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

    /// On a forward-capable router the path filter decides first: a sized
    /// request to a route outside the typed set is the route's own answer
    /// and never reaches the upstream. Then the decision itself: a router
    /// that declines (no content length, so no streamed forward) hands the
    /// route the body unconsumed; one that streams relays the upstream's
    /// answer and the route never runs.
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

    /// A request preempted while its streamed forward is in flight gets the
    /// preemption answer through the layer, as it did through the extractor.
    #[tokio::test]
    async fn the_stream_body_layer_answers_a_preempted_streamed_request() {
        use tokio_util::sync::CancellationToken;

        // An upstream that accepts connections and never answers: only the
        // token can end the request.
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

    /// A worker that answers the chat route with `body` as one sized answer
    /// under `content_type`: hyper writes the `Content-Length` an upstream
    /// that knows its length would.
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

    /// A sized answer of two short deltas and `[DONE]`: the re-slicing
    /// policy holds deltas this short and merges them, so a rechunker that
    /// ran on the body shows in the relayed bytes.
    const SIZED_DELTA_BODY: &str = "data: {\"id\":\"sized\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\
                            \"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel\"},\
                            \"finish_reason\":null}]}\n\n\
                            data: {\"id\":\"sized\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\
                            \"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\
                            \"finish_reason\":null}]}\n\n\
                            data: [DONE]\n\n";

    /// A media type's name is case-insensitive (RFC 9110, section 8.3.1):
    /// a typed route relays a worker's event stream as one however the
    /// worker spells the type. Matched by its lowercase spelling alone, a
    /// `Text/Event-Stream` answer kept the upstream's `Content-Length`, as
    /// a body that is no event stream does.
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

    /// The pass-through reads the type the same way: a worker's event
    /// stream under another spelling is relayed, where it was buffered
    /// whole and refused above the payload limit.
    #[tokio::test]
    async fn a_passed_through_event_stream_is_relayed_however_the_worker_spells_its_type() {
        for content_type in ["text/event-stream", "Text/Event-Stream"] {
            let (url, _captured) = spawn_capture_stub(content_type, SIZED_DELTA_BODY).await;
            // A payload limit under the answer's length: a relayed stream
            // passes it, a buffered answer does not.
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

    /// A streamed SSE relay may change the body's length, by re-slicing it
    /// or by ending a cut stream with its error event, so a sized upstream
    /// answer reaches the client without the upstream's `Content-Length` on
    /// the re-sliced path and on the plain path alike, its text whole.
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

    /// A streamed answer that is not SSE is relayed byte for byte, on the
    /// re-chunking model and the plain one alike, so a sized upstream answer
    /// keeps the upstream's `Content-Length` and reaches the client whole.
    /// The body carries deltas the re-slicing policy would hold and merge,
    /// so a rechunker that ran under the wrong content type shows in the
    /// bytes.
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

    /// A typed request's routing text is rendered only where a policy reads
    /// it: a classic policy that routes on text is handed it, while round
    /// robin and the Grand Central document here read none and are handed
    /// none. A request that names a cache partition is rendered under
    /// either, for its partition's seed.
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

        let _heard = hearing_engine_on(&router.policy_registry);
        assert!(router.routing_derivatives(None, &request).text.is_none());
        assert!(router.routing_derivatives(None, &salted).text.is_some());
    }

    /// A typed request Grand Central placed reaches the engine by its
    /// load guard and by its answer: one dispatch where this route makes
    /// the guard, and one end with the status the attempt recorded, told
    /// through the answer the attempt keeps. No release.
    #[tokio::test]
    async fn the_engine_hears_a_typed_request_by_its_load_guard() {
        let url = spawn_sized_worker(r#"{"choices":[]}"#, "application/json").await;
        let router = streaming_router(
            PolicyConfig::RoundRobin,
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

    /// Under a spec that limits tokens, a typed request's answer states its
    /// tokens on the end the engine hears, where it carries a `usage` this
    /// router reads: read off a whole body, and off a stream's frames ahead
    /// of the stream's end. The cached part its `usage` states goes beside
    /// the two. Under a spec with no such limit the answer is not read for
    /// its end, which states none.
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
            let router = streaming_router(
                PolicyConfig::RoundRobin,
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

    /// Under a spec that limits tokens, a typed `/generate` request's whole
    /// answer states its tokens on the end the engine hears. It carries its
    /// counts in a shape of its own, an entry a sample: the tenant rate
    /// limiter's reader reads them, and a prompt of two samples is counted
    /// once. An answer in another shape states none: zero stays the word
    /// for a count nobody stated.
    #[tokio::test]
    async fn the_engine_hears_the_tokens_of_a_whole_generate_answer() {
        const SAMPLES: &str = r#"[{"meta_info":{"prompt_tokens":7,"completion_tokens":9}},{"meta_info":{"prompt_tokens":7,"completion_tokens":4}}]"#;
        const OTHER: &str = r#"{"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":9}}"#;
        for (body, completed) in [
            (SAMPLES, "completed Ok 200 in 7 out 13"),
            (OTHER, "completed Ok 200"),
        ] {
            let (url, _captured) = spawn_capture_stub("application/json", body).await;
            let router = streaming_router(
                PolicyConfig::RoundRobin,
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

    /// A typed request states its body's output limit to Grand Central:
    /// the route reads the body for it where the engine decides, through the
    /// body's own reader. A body that names no limit states none, as the
    /// case above hears.
    #[tokio::test]
    async fn the_engine_reads_the_output_limit_a_typed_request_states() {
        let url = spawn_sized_worker(r#"{"choices":[]}"#, "application/json").await;
        let router = streaming_router(
            PolicyConfig::RoundRobin,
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

    /// What the test stage heard of the engine's leases, in order.
    fn heard_of(heard: &placement::tests::Heard) -> Vec<String> {
        heard.lock().expect("the stage heard").clone()
    }

    /// [`heard_of`] once the stage heard `words` words: a stream's end is
    /// told by its relay's task, behind the body's last byte.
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

    /// The engine hears the status a worker answered, classed by the
    /// gateway's one mapping: a worker's own 5xx is the server's error and
    /// a 4xx the client's. One attempt is one end.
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

    /// A request that reached no worker ends with a status the router
    /// made: the engine hears a failed connection, not the server's error.
    #[tokio::test]
    async fn the_engine_hears_a_failed_connection_as_the_routers_status() {
        // A port nobody listens on, held refused for the whole case: a port
        // bound and let go is drawn by a neighbouring case's listener.
        let refused = RefusedAddress::reserve();
        let url = refused.http_url();
        let router = breaker_router(&[&url], fast_retry_config(1), 5);
        let heard = hearing_engine_on(&router.policy_registry);

        let response = generate(&router, "a prompt").await;

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            heard_of(&heard),
            ["issued", "dispatched Single", "completed ConnectFailed 502"]
        );
    }

    /// The Decisions adapter reads a worker's good answer whole and puts a
    /// 502 of its own in the place of one it cannot map. That answer keeps
    /// the worker's mark, and the route charges the worker's breaker with
    /// the 502. The engine hears the same status as the server's error: the
    /// worker answered, so it is no failed connection.
    #[tokio::test]
    async fn the_engine_hears_a_refused_decisions_answer_as_the_servers_error() {
        // A good status over a body that is no Decisions answer.
        let (url, hits) = fixed_status_upstream(&[UPSTREAM_ROUTE], StatusCode::OK).await;
        let worker = BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .build();
        let mut router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![worker]);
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

    /// The limit of the cases below: under the long answer, and above the
    /// router's own refusal, which the Decisions adapter reads whole.
    const REFUSED_OVER: usize = 256;
    const _: () = assert!(SIZED_DELTA_BODY.len() > REFUSED_OVER);

    /// A worker whose good answer on `path` is longer than
    /// [`REFUSED_OVER`].
    async fn spawn_long_answer(path: &'static str) -> String {
        spawn_cut_stub(path, "application/json", &[SIZED_DELTA_BODY], false).await
    }

    /// The router's 502 of a body over its limit, under its own code and
    /// with no mark of the worker's.
    fn assert_refused_over_the_limit(response: &Response) {
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            extract_error_code_from_response(response),
            "upstream_response_too_large"
        );
        assert!(!is_upstream_answer(response));
    }

    /// A body over the router's limit is the worker's answer, refused by
    /// the router. The refusal carries no mark, and the route tells the
    /// engine by the refusal's own code that the worker answered: the
    /// engine hears the server's error, as it does for the Decisions
    /// adapter's refusal, and no failed connection.
    #[tokio::test]
    async fn the_engine_hears_a_body_over_the_limit_as_the_servers_error() {
        let url = spawn_long_answer("/generate").await;
        let mut router = breaker_router(&[&url], fast_retry_config(1), 5);
        router.max_payload_size = REFUSED_OVER;
        let heard = hearing_engine_on(&router.policy_registry);

        let response = generate(&router, "a prompt").await;

        assert_refused_over_the_limit(&response);
        assert_eq!(
            heard_of(&heard),
            ["issued", "dispatched Single", "completed ServerError 502"]
        );
    }

    /// The Decisions adapter reads the router's refusal of a body over the
    /// limit whole and mints it again under the same code, so the route
    /// tells the engine the same: the server's error.
    #[tokio::test]
    async fn the_engine_hears_a_decisions_body_over_the_limit_as_the_servers_error() {
        let url = spawn_long_answer(UPSTREAM_ROUTE).await;
        let worker = BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .build();
        let mut router = streaming_router(PolicyConfig::RoundRobin, REFUSED_OVER, vec![worker]);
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

    /// Each attempt is a request of the engine's own: a first attempt its
    /// worker refused and a second one served are two leases, each with the
    /// end of its own answer.
    #[tokio::test]
    async fn the_engine_hears_each_attempts_own_end() {
        let seen = Arc::new(AtomicUsize::new(0));
        let first = refusing_first("/generate", Arc::clone(&seen)).await;
        let second = refusing_first("/generate", Arc::clone(&seen)).await;
        let router = breaker_router(&[&first, &second], fast_retry_config(3), 5);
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

    /// A worker that answers `path` busy to the first request `seen` counts
    /// and serves every later one. Workers that share one count refuse the
    /// first attempt of a request, whichever of them takes it.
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

    /// The route a transcription's form is sent to.
    const TRANSCRIPTIONS: &str = "/v1/audio/transcriptions";

    /// A transcription Grand Central placed tells the engine its end, as
    /// a typed request does: one dispatch, and one end with the status its
    /// worker answered, classed by the gateway's one mapping.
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

    /// Each attempt of a transcription is a request of the engine's own: a
    /// head its worker refused and the answer of the worker it moved to are
    /// two leases, each with the end of its own answer.
    #[tokio::test]
    async fn the_engine_hears_each_attempt_of_a_transcription() {
        let seen = Arc::new(AtomicUsize::new(0));
        let first = refusing_first(TRANSCRIPTIONS, Arc::clone(&seen)).await;
        let second = refusing_first(TRANSCRIPTIONS, Arc::clone(&seen)).await;
        let mut router = breaker_router(&[&first, &second], fast_retry_config(3), 5);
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

    /// A transcription that reached no worker ends with a status the router
    /// made: the engine hears a failed connection, not the server's error.
    #[tokio::test]
    async fn the_engine_hears_a_transcriptions_failed_send_as_the_routers_status() {
        // A port nobody listens on, held refused for the whole case: a port
        // bound and let go is drawn by a neighbouring case's listener.
        let refused = RefusedAddress::reserve();
        let url = refused.http_url();
        let router = breaker_router(&[&url], fast_retry_config(1), 5);
        let heard = hearing_engine_on(&router.policy_registry);

        let response = transcribe_clip(&router).await;

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            heard_of(&heard),
            ["issued", "dispatched Single", "completed ConnectFailed 502"]
        );
    }

    /// A streamed transcription's end is its relay's to tell, with the
    /// status the breaker takes there: the head's, whether the worker
    /// served the stream or answered it with its own failure.
    #[tokio::test]
    async fn the_engine_hears_a_streamed_transcriptions_end_from_its_relay() {
        for (status, word) in [
            (StatusCode::OK, "completed Ok 200"),
            (StatusCode::SERVICE_UNAVAILABLE, "completed ServerError 503"),
        ] {
            let (url, _) = fixed_status_upstream(&[TRANSCRIPTIONS], status).await;
            let router = breaker_router(&[&url], fast_retry_config(1), 5);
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

    /// A client that leaves a streamed transcription under a good head is
    /// reported by nobody, as on the typed route: the engine hears that end
    /// as it did before, class cancelled and no status.
    #[tokio::test]
    async fn the_engine_hears_a_transcriptions_client_that_left_as_cancelled() {
        /// A worker whose transcript streams one line and then parks.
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
        let heard = hearing_engine_on(&router.policy_registry);

        let response = transcribe_clip_as(&router, true).await;
        assert_eq!(response.status(), StatusCode::OK);
        drop(response);

        assert_eq!(
            heard_after(&heard, 3).await,
            ["issued", "dispatched Single", "completed Cancelled"]
        );
    }

    /// A streamed answer's end is its relay's to tell. The engine hears no
    /// end while the body stands, and the head's status once the stream
    /// was read to its end.
    #[tokio::test]
    async fn the_engine_hears_a_streamed_answers_end_from_its_relay() {
        let url = spawn_sized_worker(SIZED_DELTA_BODY, "text/event-stream").await;
        let router = streaming_router(
            PolicyConfig::RoundRobin,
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
        // The relay may have read the whole answer by now: the guard rides
        // in the body, and the end waits for it.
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

    /// A stream the worker cut behind a good head ends with the cut's
    /// status, which the router made: the engine hears a failed connection.
    #[tokio::test]
    async fn the_engine_hears_a_cut_stream_by_the_cuts_status() {
        const BODY: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n\
                            data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n\
                            data: [DONE]\n\n";
        let first = BODY.find("\n\n").unwrap() + 2;
        let url = test_support::spawn_sized_sse_worker_cut_after(BODY, first).await;
        let router = streaming_router(
            PolicyConfig::RoundRobin,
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

    /// A client that leaves a stream is reported by nobody: the engine
    /// hears that end as it did before, class cancelled and no status.
    #[tokio::test]
    async fn the_engine_hears_a_client_that_left_as_cancelled() {
        let resume = Arc::new(tokio::sync::Notify::new());
        let url = spawn_parked_sse_worker(Arc::clone(&resume)).await;
        let router = streaming_router(
            PolicyConfig::RoundRobin,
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

    /// A streamed answer's failed head is its route's to report, where the
    /// route records it. The relay lets the handle it was handed go before
    /// its task starts, so the engine hears the end at the body's drop,
    /// with no turn of that task between.
    #[tokio::test]
    async fn the_engine_hears_a_streams_failed_head_from_its_route() {
        let (url, _) =
            fixed_status_upstream(&["/v1/chat/completions"], StatusCode::INTERNAL_SERVER_ERROR)
                .await;
        let router = breaker_router(&[&url], fast_retry_config(1), 5);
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

    /// A relay whose hook ends the stream reports the end there, through
    /// the handle it was handed: the upstream is not read to its own end.
    #[tokio::test]
    async fn a_relays_hook_that_ends_the_stream_reports_its_end() {
        use crate::routers::http::stream_relay::ChunkStep;

        let router = streaming_router(
            PolicyConfig::RoundRobin,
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
        // The upstream stays open behind the chunk the hook ends at.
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

    /// The streamed pass-through tells the engine its ends as the typed
    /// route does. An answer read whole is told where the route records
    /// its status, through the answer the route keeps.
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
            let router = streaming_router(
                PolicyConfig::RoundRobin,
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

    /// A streamed answer on the pass-through is told by its relay, at the
    /// stream's end.
    #[tokio::test]
    async fn the_engine_hears_a_passed_through_streams_end_from_its_relay() {
        let (url, _captured) = spawn_capture_stub("text/event-stream", SIZED_DELTA_BODY).await;
        let router = streaming_router(
            PolicyConfig::RoundRobin,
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

    /// The pass-through tells a body over the limit as the typed route
    /// does: the worker answered, and the engine hears the server's error.
    #[tokio::test]
    async fn the_engine_hears_a_passed_through_body_over_the_limit_as_the_servers_error() {
        let url = spawn_long_answer("/generate").await;
        let router = streaming_router(
            PolicyConfig::RoundRobin,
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

    /// A client's own body fault on the pass-through is no worker's answer:
    /// the route records nothing on the worker and tells the engine no
    /// status.
    #[tokio::test]
    async fn the_engine_hears_no_status_of_a_clients_own_body_fault() {
        let (url, _captured) = spawn_capture_stub("application/json", "{}").await;
        let router = streaming_router(PolicyConfig::RoundRobin, 8, vec![plain_worker(&url)]);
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

    /// A document that takes its routing key from a request's own id keeps
    /// the request off the content-blind dispatch. The id stands in the
    /// body, so the dispatch hands the request back with its body unread,
    /// and the typed route reads the id and hands it to the engine. It
    /// renders no text for the id: the document's stages read none. Each
    /// request reaches the worker the engine names for its id, and no
    /// classic policy is asked. A request the engine was handed no id for
    /// would be placed by a draw over the four workers.
    #[tokio::test]
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub servers live for the duration of the test process"
    )]
    async fn a_document_keyed_by_the_request_id_takes_its_request_off_the_content_blind_dispatch() {
        use smg_grand_central::document::{AppliedSpec, KeySourceSpec, PolicySpec, RoutingKeySpec};

        // Four workers that count the generate requests they receive.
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
            // The worker the engine names for the id, asked for it alone.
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

    /// Two workers that count the generate requests they answer, with their
    /// counts: workers of `model`, or untagged ones.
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

    /// The requests each of `counts`' workers answered.
    fn answered_by(counts: &[Arc<AtomicUsize>]) -> Vec<usize> {
        let answered = |count: &Arc<AtomicUsize>| count.load(AtomicOrdering::SeqCst);
        counts.iter().map(answered).collect()
    }

    /// Where an engine decides, a streamed body is asked under the one model
    /// its fleet serves. The route reads no body, so it states the model its
    /// workers name, and the binding that names the model takes the request
    /// as it takes a typed one: the two take the turns of one rotation. The
    /// spec here binds that model alone. A request stated under the
    /// model-less id finds no binding there and is handed back for the
    /// buffered route, as the request of an untagged fleet still is.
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

    /// With no engine a streamed body is placed as it was: the policy of the
    /// model-less id decides it, also where the fleet's one model has a
    /// policy of its own. That policy would send every request to the idle
    /// worker. The default rotation takes its turns over the two.
    #[tokio::test]
    async fn a_classic_streamed_body_is_placed_by_the_model_less_policy() {
        let (workers, counts) = two_counting_workers(Some("model-a")).await;
        let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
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

    /// A typed request that names no model, as the generate route hands it.
    async fn typed_of_no_model(router: &Router) -> Response {
        let typed: GenerateRequest = serde_json::from_value(json!({ "text": "hello" })).unwrap();
        router
            .route_typed_request(None, None, typed, "/generate", UNKNOWN_MODEL_ID)
            .await
    }

    /// A router over `workers` whose engine runs the spec that `text` states.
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

    /// A router over `workers` whose engine runs a spec of one binding, of
    /// `model`, by one rotation.
    fn binding_alone(model: &str, workers: Vec<BasicWorker>) -> Router {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[{{"match":{{"model":"{model}"}},"profile":"p"}}]}}"#
        );
        router_of_spec(&text, workers)
    }

    /// Where an engine decides, a typed request that names no model is asked
    /// under the one model its fleet serves, as a body streamed through
    /// unread is: one body is decided alike whether it streams or buffers.
    /// The spec here binds that model alone. The request takes a turn of the
    /// rotation its model's named requests and streamed bodies take. Stated
    /// under the model-less id it found no binding, and was refused.
    ///
    /// Where no binding takes the model, the 501's words name the model the
    /// spec was searched under: the fleet's, not the id the request came
    /// under. A fleet of untagged workers names the model-less id itself,
    /// and a model beside untagged workers counts two: each asks under that
    /// id, as before.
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

        // No binding takes the fleet's model: the refusal names that model.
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

        // An untagged fleet, and a model beside an untagged worker: under
        // the model-less id, which the spec's one binding does not take.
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

    /// A marked break. A binding that names the model-less id took a typed
    /// request that names no model. In a fleet of one model the request is
    /// now asked under that model, and such a binding takes it no more.
    /// Where the spec binds neither the model nor every model, the request
    /// is refused by the 501 of a model that no plan binds. Its words name
    /// the fleet's model: the spec binds a plan for the model-less id. A
    /// spec that binds every model places it.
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

    /// A marked break. A spec binds the fleet's one model to one profile and
    /// every model to another. A typed request that names no model is now
    /// asked under that model: the model's binding decides it, as it decides
    /// a request that names the model and a body streamed through unread.
    /// Stated under the model-less id, the binding of every model decided
    /// it. Here the model's profile sends every request to one worker, and
    /// the other profile takes turns over the two.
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

    /// With no engine a typed request that names no model is placed as it
    /// was: the policy of the model-less id decides it, also where the
    /// fleet's one model has a policy of its own. That policy would send
    /// every request to the idle worker. The default rotation takes its
    /// turns over the two.
    #[tokio::test]
    async fn a_classic_typed_request_of_no_model_is_placed_by_the_model_less_policy() {
        let (workers, counts) = two_counting_workers(Some("model-a")).await;
        let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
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

    /// The plain path ends a cut stream with its error event too, so a sized
    /// upstream answer that is cut reaches the client without the upstream's
    /// `Content-Length`: the frames that arrived, the typed error event and
    /// `[DONE]` under no declared length the event would overrun.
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

        // An encrypted agent_message must be refused locally with 400 and never reach upstream.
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

    #[tokio::test]
    async fn route_responses_normalizes_deepseek_ultra_effort_to_max_and_rejects_aliased_zai() {
        let captured = Arc::new(parking_lot::Mutex::new(None::<(String, Value)>));
        let seen = Arc::clone(&captured);
        let app = axum::Router::new().fallback(axum::routing::post(
            move |uri: http::Uri, Json(payload): Json<Value>| {
                let seen = Arc::clone(&seen);
                async move {
                    *seen.lock() = Some((uri.path().to_owned(), payload));
                    (
                        StatusCode::OK,
                        [(CONTENT_TYPE, "application/json")],
                        serde_json::json!({
                            "id": "resp_ds_ultra",
                            "object": "response",
                            "status": "completed",
                            "output": []
                        })
                        .to_string(),
                    )
                }
            },
        ));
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
        let shadowed_ds = "shadowed-http-test/deepseek-v4-pro";
        ProviderProfile::register_model_aliases([(shadowed_ds, "zai-org/GLM-5.3")]);
        let ds_worker = BasicWorkerBuilder::new(url.clone())
            .worker_type(WorkerType::Regular)
            .status(smg_worker::worker::WorkerStatus::Ready)
            .model(ModelCard::new("deepseek-ai/DeepSeek-V4.1-Flash-1214").with_alias("ds-alias"))
            .build();
        let local_ds_worker = BasicWorkerBuilder::new(format!("{url}/local"))
            .worker_type(WorkerType::Regular)
            .status(smg_worker::worker::WorkerStatus::Ready)
            .model(ModelCard::new("local").with_alias("deepseek-v4-pro"))
            .build();
        let shadowed_ds_worker = BasicWorkerBuilder::new(format!("{url}/shadowed"))
            .worker_type(WorkerType::Regular)
            .status(smg_worker::worker::WorkerStatus::Ready)
            .model(ModelCard::new(shadowed_ds).with_alias("shadowed-ds-fast"))
            .build();
        // A DeepSeek worker advertising `gpt-4o` solely as a model-card alias
        // (with no `--model-alias` entry) must pass `ValidatedJson` and route
        // `ultra` to DeepSeek normalized as `max`.
        let card_only_oai_worker = BasicWorkerBuilder::new(format!("{url}/card-oai"))
            .worker_type(WorkerType::Regular)
            .status(smg_worker::worker::WorkerStatus::Ready)
            .model(ModelCard::new("deepseek-v4-flash").with_alias("gpt-4o"))
            .build();
        let zai_worker = BasicWorkerBuilder::new(format!("{url}/zai"))
            .worker_type(WorkerType::Regular)
            .status(smg_worker::worker::WorkerStatus::Ready)
            .model(ModelCard::new("zai-org/GLM-5.3").with_alias("opaque-glm"))
            .build();
        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![
                ds_worker,
                local_ds_worker,
                shadowed_ds_worker,
                card_only_oai_worker,
                zai_worker,
            ],
        );
        let tenant = TenantRequestMeta::new(TenantKey::new("test-ultra"));

        for (alias, expected_path, expected_model) in [
            (
                "ds-alias",
                "/v1/responses",
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            ),
            ("deepseek-v4-pro", "/local/v1/responses", "local"),
            ("shadowed-ds-fast", "/shadowed/v1/responses", shadowed_ds),
            ("gpt-4o", "/card-oai/v1/responses", "deepseek-v4-flash"),
        ] {
            let raw_body = serde_json::json!({
                "model": alias,
                "input": "hello",
                "reasoning": { "effort": "ultra" }
            })
            .to_string();
            let http_req = http::Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(raw_body))
                .unwrap();
            let openai_protocol::validated::ValidatedJson(ds_req) =
                <openai_protocol::validated::ValidatedJson<ResponsesRequest> as axum::extract::FromRequest<()>>::from_request(http_req, &())
                    .await
                    .unwrap_or_else(|e| panic!("{alias} must pass ValidatedJson: {e:?}"));
            let response = router.route_responses(None, &tenant, ds_req, alias).await;
            assert_eq!(response.status(), StatusCode::OK, "{alias}");
            let (path, forwarded) = captured
                .lock()
                .take()
                .unwrap_or_else(|| panic!("{alias} must reach upstream"));
            assert_eq!(path, expected_path, "{alias}");
            assert_eq!(forwarded["model"], expected_model, "{alias}: {forwarded}");
            assert_eq!(
                forwarded["reasoning"]["effort"], "max",
                "{alias}: {forwarded}"
            );
        }

        let zai_allowed: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "opaque-glm",
            "input": "hello",
            "reasoning": { "effort": "high" }
        }))
        .unwrap();
        let ok_zai = router
            .route_responses(None, &tenant, zai_allowed, "opaque-glm")
            .await;
        assert_eq!(ok_zai.status(), StatusCode::OK);
        let (zai_path, forwarded_zai) = captured
            .lock()
            .take()
            .expect("allowed Z.ai request must reach upstream recorder");
        assert_eq!(zai_path, "/zai/v1/responses");
        assert_eq!(forwarded_zai["model"], "zai-org/GLM-5.3", "{forwarded_zai}");
        assert_eq!(
            forwarded_zai["reasoning"]["effort"], "high",
            "{forwarded_zai}"
        );

        let zai_req: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "opaque-glm",
            "input": "hello",
            "reasoning": { "effort": "ultra" }
        }))
        .unwrap();
        let refused = router
            .route_responses(None, &tenant, zai_req, "opaque-glm")
            .await;
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        let body = http_body_util::BodyExt::collect(refused.into_body())
            .await
            .unwrap()
            .to_bytes();
        let err: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            err["error"]["code"], "reasoning_effort_not_allowed",
            "{err}"
        );
        assert_eq!(err["error"]["param"], "reasoning.effort", "{err}");
        assert!(
            captured.lock().is_none(),
            "refused alias must not reach upstream"
        );
    }

    #[tokio::test]
    async fn route_responses_retry_aborts_when_canonical_slot_becomes_replacement_alias() {
        use std::sync::atomic::Ordering;

        const SLOT: &str = "http-retry-swap-test/slot";
        ProviderProfile::register_model_aliases([("http-retry-swap-test/deepseek-v4-pro", SLOT)]);

        let slot_hits = Arc::new(AtomicUsize::new(0));
        let glm_hits = Arc::new(AtomicUsize::new(0));
        let swap_slot_hits = Arc::clone(&slot_hits);
        let swap_glm_hits = Arc::clone(&glm_hits);
        type OnFirstRequest = Arc<parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>>;
        let swap_hook: OnFirstRequest = Arc::new(parking_lot::Mutex::new(None));
        let swap_hook_srv = Arc::clone(&swap_hook);

        let app = axum::Router::new().fallback(axum::routing::post(move |uri: http::Uri| {
            let slot_hits = Arc::clone(&swap_slot_hits);
            let glm_hits = Arc::clone(&swap_glm_hits);
            let hook = Arc::clone(&swap_hook_srv);
            async move {
                if uri.path().starts_with("/glm") {
                    glm_hits.fetch_add(1, Ordering::SeqCst);
                    return (StatusCode::OK, "unexpected glm dispatch");
                }
                slot_hits.fetch_add(1, Ordering::SeqCst);
                if let Some(swap) = hook.lock().take() {
                    swap();
                }
                (StatusCode::SERVICE_UNAVAILABLE, "transient failure")
            }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let slot_url = format!("http://{addr}/slot");
        let glm_url = format!("http://{addr}/glm");
        let slot_worker = BasicWorkerBuilder::new(slot_url.clone())
            .worker_type(WorkerType::Regular)
            .status(smg_worker::worker::WorkerStatus::Ready)
            .model(ModelCard::new(SLOT))
            .build();
        let glm_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(glm_url)
                .worker_type(WorkerType::Regular)
                .status(smg_worker::worker::WorkerStatus::Ready)
                .model(ModelCard::new("zai-org/GLM-5.3").with_alias(SLOT))
                .build(),
        );
        let mut router = streaming_router(least_load_policy(), 1024 * 1024, vec![slot_worker]);
        router.retry_config.max_retries = 2;
        router.retry_config.initial_backoff_ms = 5;
        router.retry_config.max_backoff_ms = 5;

        let registry_for_swap = Arc::clone(&router.worker_registry);
        *swap_hook.lock() = Some(Box::new(move || {
            let _ = registry_for_swap.remove_by_url(&slot_url);
            registry_for_swap.register_or_replace(glm_worker);
        }));

        let tenant = TenantRequestMeta::new(TenantKey::new("test-retry-swap"));
        let req: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": SLOT,
            "input": "hello",
            "reasoning": { "effort": "ultra" }
        }))
        .unwrap();
        let response = router.route_responses(None, &tenant, req, SLOT).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            !is_retryable_response(&response),
            "model_binding_changed must stop retries immediately"
        );
        let bytes = http_body_util::BodyExt::collect(response.into_body())
            .await
            .unwrap()
            .to_bytes();
        let err: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(err["error"]["code"], "model_binding_changed", "{err}");
        assert_eq!(slot_hits.load(Ordering::SeqCst), 1);
        assert_eq!(
            glm_hits.load(Ordering::SeqCst),
            0,
            "normalized DeepSeek Responses retry must never dispatch to replacement GLM alias"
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

    /// Counts how often any span is entered on this thread's subscriber.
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

    /// A pooled connection created while a request span is current must not
    /// run under that span: hyper's executor spawns the connection task with
    /// the span current at creation, and the task would then enter it on
    /// every poll while the body streams, and for every later request the
    /// connection serves.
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
