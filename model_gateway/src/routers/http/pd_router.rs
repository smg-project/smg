use std::{
    borrow::Cow,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Instant,
};

use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{
        header::{CONTENT_TYPE, RETRY_AFTER},
        HeaderMap, HeaderValue, StatusCode,
    },
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use futures_util::StreamExt;
use memchr::memmem;
use openai_protocol::{
    chat::ChatCompletionRequest,
    common::{GenerationRequest, InputIds},
    completion::{CompletionPrompt, CompletionRequest},
    generate::GenerateRequest,
    messages::{CountMessageTokensRequest, CreateMessageRequest},
    rerank::RerankRequest,
    responses::ResponsesRequest,
    UNKNOWN_MODEL_ID,
};
use serde::{Deserialize, Serialize};
use serde_json::{
    value::{to_raw_value, RawValue},
    Value,
};
use smg_worker::{
    identity::{
        basic::{RuntimeType, Worker, WorkerLoadGuard, WorkerType},
        endpoint::Endpoint,
    },
    metrics::writers::Metrics as WorkerMetrics,
};
use tracing::{debug, error, warn};

use super::{
    request_body::RawBody,
    stream_failure::{cause, head_success_recorded, RelaySource},
    stream_relay::{relay_streaming_body, ChunkHook, ChunkMode, ChunkStep, Relay},
    tenant_rate_limit::{self, TenantCharge},
    usage,
};
use crate::{
    app_context::AppContext,
    config::types::RetryConfig,
    middleware::{sse_keepalive::names_event_stream, TenantRequestMeta},
    observability::{
        events::{self, Event},
        metrics::{bool_to_static_str, metrics_labels, Metrics},
        otel_trace::with_trace_context_http,
    },
    policies::{CacheNamespace, PolicyRegistry, WorkerRole},
    rate_limit::RateLimitManager,
    routers::{
        common::{
            attach_sized_body,
            attempt_ledger::{
                failed_side_type, is_definitive_failure, mark_failed_side, mark_upstream_answer,
                AttemptLedger,
            },
            header_utils,
            kv_transfer::{
                carries_moriio_peer_markers, connector_mode_for_worker, is_moriio_worker,
                mooncake_decode_params, mooncake_prefill_params, moriio_decode_params,
                moriio_dp_mismatch_error, moriio_endpoint, moriio_prefill_params,
                moriio_side_channel_error, moriio_write_target_error, validate_moriio_handoff,
                KvConnectorMode, MoriIoEndpoint, MoriIoTransfer, DATA_PARALLEL_RANK_HEADER,
                NIXL_PREFILL_KV_PARAMS,
            },
            overload,
            pair_index::{PdPairIndex, PdWire},
            pd_failure::{PdSide, SidePhase},
            placement::{
                self, CandidateFilter, CountAtSend, PairFailure, Placed, PlacementFailure,
                PlacementInputs, RefusalSite, RequestEnd, SingleMiss,
            },
            prefill_admission::{
                acquire_prefill, PrefillAcquireError, PrefillAdmission, PrefillAdmissionRejection,
                PrefillAhead, PrefillSelectionContext,
            },
            request_lease::{ReleasePoint, RequestLease, RoutingDerivatives},
            responses_compat::{
                lower_responses_request_for_local_backend, model_binding_changed_response,
                reject_unsupported_responses_effort,
            },
            retry::{
                is_request_timeout, is_retryable_response, request_timeout_response, RetryExecutor,
            },
            serialize_json_sized,
            snapshot::{RoutingPool, WorkerRegistry, WorkerRegistryExt},
            sse_rechunk::{find_frame_end, MAX_FRAME_BYTES},
            trim_serialization_slack,
        },
        error,
        grpc::utils::{
            error_reason_for_response, error_type_for_response, error_type_from_status,
            route_to_endpoint,
        },
        http::router::{
            convert_reqwest_error, read_body_capped, send_with_stale_conn_retry, stated_of_body,
            worker_answered, worker_body_too_large, BodyReadError, BodyTokens, RerankResponseSpec,
            Router,
        },
        inference_pool::{pool_unsupported_mode, scope_of_extensions, scope_of_meta},
        prefill_queue_full, prefill_queue_timeout, RouterTrait, PD_PREFILL_QUEUE_FULL,
        PD_PREFILL_QUEUE_TIMEOUT,
    },
};

/// Why PD pair selection produced nothing.
///
/// Split so the overload shed keeps its own error code, message and counter
/// instead of being reworded as a circuit-breaker failure by
/// [`PDRouter::handle_server_selection_error`].
type PdPair = (Arc<dyn Worker>, Arc<dyn Worker>);

/// Response extension: the side that failed the attempt by itself. Its
/// worker answered an error status before the side's first byte, or the
/// call to it failed below HTTP, or its body was cut after a successful
/// response head. The attempt is recorded on that side's worker alone
/// ([`PDRouter::record_attempt_outcomes`]), and a worker's own 500 is settled
/// on the request's ledger ([`PDRouter::settle_attempt`]).
#[derive(Clone, Copy, Debug)]
struct OwnFailure(PdSide);

/// The side that failed the attempt by itself, when the answer names one.
fn own_failure(response: &Response) -> Option<PdSide> {
    response
        .extensions()
        .get::<OwnFailure>()
        .map(|&OwnFailure(side)| side)
}

/// The status recorded for a side's call that failed below HTTP, on the
/// route that sends both sides at once. It is the gateway's 504 for the
/// request's own timeout, else the 502. The side's end is told with it.
fn below_http_status(e: &reqwest::Error) -> StatusCode {
    if is_request_timeout(e) {
        StatusCode::GATEWAY_TIMEOUT
    } else {
        StatusCode::BAD_GATEWAY
    }
}

/// The load one admitted PD request holds, each side's ahead of its send.
/// The Prefill load is said sent where a dispatch shape hands the prefill's
/// request to its client ([`PrefillAhead::sent`]), and released when the
/// Prefill phase ends. A request refused on the way drops it unsent: the
/// worker is counted no more, and Grand Central hears a release. The
/// Decode guard rides on the response body, from the decode's send on
/// ([`DecodeAhead::sent`]).
struct PdLoadGuards {
    prefill: PrefillAhead,
    decode: DecodeAhead,
}

/// A pair's decode from its selection to its send: the placement's answer
/// for the decode, and that answer's load guard made ahead of the send
/// ([`Placed::ahead`]). The decode worker is counted from the selection on,
/// under the key this route always counted it under.
///
/// Each dispatch shape sends the decode's request in one place, and says so
/// there ([`Self::sent`]): the guard a response keeps comes out of that call
/// alone. Where Grand Central placed the pair, it hears the decode's
/// dispatch at that call and the decode's end where that guard is dropped. A
/// decode that is never sent (its prefill failed, the request was refused on
/// the way) is dropped whole: its worker is counted no more, and the engine
/// hears its side of the pair released. Of a pair the engine is owed nothing
/// of, it hears none of the three.
struct DecodeAhead {
    guard: WorkerLoadGuard,
    answer: Placed,
}

impl DecodeAhead {
    /// The decode `answer` names, counted from now under `key`.
    fn new(answer: Placed, key: Option<&str>) -> Self {
        Self {
            guard: answer.ahead(key),
            answer,
        }
    }

    /// The decode worker, for what a dispatch builds ahead of the send.
    fn worker(&self) -> &dyn Worker {
        self.answer.worker().as_ref()
    }

    /// Whether a dispatch owes this decode an ask behind its prefill's
    /// answer ([`Placed::owed_behind_prefill`]): an attempt hands its
    /// dispatch the ask ([`Self::again`]) for such a decode alone.
    fn owed_behind_prefill(&self) -> bool {
        self.answer.owed_behind_prefill()
    }

    /// This decode asked again behind its prefill's answer, by the attempt's
    /// `ask`. Where the answer names another decode, the request goes to
    /// that one: its answer and the guard that counts it take the first's
    /// place here, so the send that follows is that decode's. Everywhere
    /// else the first decode stands as it was.
    fn again(self, ask: &DecodeAsk<'_>) -> Self {
        self.moved_by(ask)
    }

    /// The first half of this decode asked again of the gateway's
    /// controller, by the attempt's `ask`: the wait for the controller's
    /// answer, and nothing for a decode that is owed no call.
    fn asked<'a>(&self, ask: &AskHalf<'a>) -> Option<placement::AskDecode<'a>> {
        ask(&self.answer)
    }

    /// The second half: this decode placed by its controller's `answer`, by
    /// the attempt's `place`. It leaves the decode as [`Self::again`] does.
    fn placed<'a>(self, place: &PlaceHalf<'a>, answer: placement::AskedDecode<'a>) -> Self {
        self.moved_by(|first, ahead| place(first, ahead, answer))
    }

    /// This decode as `call` leaves it: the call takes its answer and its
    /// guard, and where it names another decode that one's answer and
    /// guard take their place.
    fn moved_by(self, call: impl FnOnce(&Placed, WorkerLoadGuard) -> DecodeMoved) -> Self {
        let (moved, guard) = call(&self.answer, self.guard);
        Self {
            guard,
            answer: moved.unwrap_or(self.answer),
        }
    }

    /// The decode's request goes out now: the worker it goes to, and the load
    /// guard that holds the worker's count to the request's end.
    fn sent(self) -> (Arc<dyn Worker>, WorkerLoadGuard) {
        let guard = self.answer.sent(self.guard);
        (self.answer.into_guarded_worker(), guard)
    }
}

/// A pair's decode asked again behind its prefill's answer
/// ([`placement::decode_again`]), as an attempt states it for the dispatch
/// that sends the two sides one behind the other: the attempt holds what
/// the placement reads of the request. In go the decode's answer and its
/// guard made ahead of the send; out come the guard to keep, and the decode
/// the request goes to now where that is another worker.
type DecodeAsk<'a> =
    dyn Fn(&Placed, WorkerLoadGuard) -> (Option<Placed>, WorkerLoadGuard) + Sync + 'a;

/// The first half of a pair's decode asked again of the gateway's controller
/// ([`placement::Asking::ask_decode`]), as an attempt states it. In goes the
/// decode's answer; out comes the wait for the controller's answer, and
/// nothing for a decode that is owed no call.
type AskHalf<'a> = dyn Fn(&Placed) -> Option<placement::AskDecode<'a>> + Sync + 'a;

/// The second half ([`placement::Asking::decode_placed`]), as an attempt
/// states it. In go the decode's answer, its guard made ahead of the send
/// and the controller's answer; out comes what [`DecodeAsk`] answers.
type PlaceHalf<'a> =
    dyn Fn(&Placed, WorkerLoadGuard, placement::AskedDecode<'a>) -> DecodeMoved + Sync + 'a;

/// What a pair's decode asked again answers, by either road: the decode the
/// request goes to now where that is another worker, and the guard to keep.
type DecodeMoved = (Option<Placed>, WorkerLoadGuard);

/// What an attempt hands its dispatch for a decode that is asked again
/// behind its prefill's answer: who decides it, with the ask in that
/// decider's form.
#[derive(Clone, Copy)]
enum AskAgain<'a> {
    /// The gateway itself: one call of its own engine ([`DecodeAsk`]).
    Here(&'a DecodeAsk<'a>),
    /// The gateway's controller: the call's two halves, between which the
    /// dispatch waits for the controller's answer. No lock of the pair
    /// crosses that wait, and nothing of the request rides in it.
    Controller(&'a AskHalf<'a>, &'a PlaceHalf<'a>),
}

/// Whether the attempt of a pair sent prefill first hands its dispatch the
/// ask for `decode` ([`AskAgain`]): the decode is owed it behind its
/// prefill's answer ([`DecodeAhead::owed_behind_prefill`]), and the pair's
/// connector is not MoRI-IO, whose prefill was told of its decode. A decode
/// the classic policies picked is owed none: its attempt builds no ask.
fn asks_decode_again(mode: &KvConnectorMode, decode: &DecodeAhead) -> bool {
    *mode != KvConnectorMode::MoriIo && decode.owed_behind_prefill()
}

/// What every dispatch body sets up before its first side goes out: the two
/// serialized sides and the two loads taken apart (each still ahead of its
/// side's send), the request headers as every side is sent them (the
/// caller's, lent while tracing is off; a copy carrying the trace context
/// while it is on), and the prefill engine's runtime label the PD metrics are
/// recorded under.
struct PdSetup<'a> {
    prefill_body: Bytes,
    decode_body: Bytes,
    prefill_ahead: PrefillAhead,
    decode: DecodeAhead,
    headers_with_trace: Cow<'a, HeaderMap>,
    runtime: &'static str,
}

impl<'a> PdSetup<'a> {
    fn new(
        headers: Option<&'a HeaderMap>,
        side_bodies: (Bytes, Bytes),
        guards: PdLoadGuards,
        prefill: &dyn Worker,
    ) -> Self {
        let (prefill_body, decode_body) = side_bodies;
        let PdLoadGuards {
            prefill: prefill_ahead,
            decode,
        } = guards;
        let headers_with_trace = with_trace_context_http(headers);
        Self {
            prefill_body,
            decode_body,
            prefill_ahead,
            decode,
            headers_with_trace,
            runtime: prefill.metadata().spec.runtime_type.as_str(),
        }
    }
}

#[derive(Debug)]
enum PdSelectionFailure {
    /// Every worker on one role is vetoed: a ready-made, already-counted 503.
    Shed(Response),
    /// The policy spec in force binds no pair plan for the model: the
    /// placement's ready-made 501.
    NoPlanBound(Response),
    /// Grand Central refused the pair's decision: the placement's
    /// ready-made 500.
    DecisionFailed(Response),
    /// The policy spec in force refused the pair, by a limit or by an
    /// admission's hold: the placement's ready-made answer, and a wait's
    /// ([`placement::turn`]).
    Refused(Response),
    /// The pre-existing string: no workers configured, all unhealthy or
    /// circuit-broken, or the policy declined.
    Unavailable(String),
    /// [`Self::Unavailable`]'s string for a role, and a reason for its line:
    /// the word Grand Central shed the pair under. The pair route's line
    /// names it, and the deep probe's answer drops it.
    ShedUnder(String, String),
    /// Both roles are up, but no prefill shares a KV transfer protocol with
    /// any decode (#2483).
    Incompatible(String),
    /// The Prefill admission queue had no room for the request.
    QueueFull,
    /// The request waited out its Prefill admission timeout.
    QueueTimeout,
}

impl From<PrefillAcquireError<Box<PairFailure>>> for PdSelectionFailure {
    fn from(error: PrefillAcquireError<Box<PairFailure>>) -> Self {
        match error {
            PrefillAcquireError::Candidate(failure) => PDRouter::pair_failure(*failure),
            PrefillAcquireError::Rejected(PrefillAdmissionRejection::QueueFull) => Self::QueueFull,
            PrefillAcquireError::Rejected(PrefillAdmissionRejection::QueueTimeout) => {
                Self::QueueTimeout
            }
            PrefillAcquireError::Rejected(PrefillAdmissionRejection::Unavailable) => {
                Self::Unavailable("No available prefill and decode worker pair".to_string())
            }
        }
    }
}

pub struct PDRouter {
    pub worker_registry: Arc<WorkerRegistry>,
    pub policy_registry: Arc<PolicyRegistry>,
    pub retry_config: RetryConfig,
    pub api_key: Option<String>,
    /// Cap on buffered worker response bodies, mirroring the ingress limit.
    max_payload_size: usize,
    prefill_admission: Option<Arc<PrefillAdmission>>,
    /// Round-robin over the data-parallel ranks of MoRI-IO pairs.
    moriio_dp_turn: AtomicUsize,
    /// The tenant rate limiter, when configured: every route that charges a
    /// tenant reserves through it before its first dispatch
    /// (`tenant_rate_limit::reserve`).
    rate_limit_manager: Option<Arc<RateLimitManager>>,
}

impl std::fmt::Debug for PDRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PDRouter")
            .field("worker_registry", &self.worker_registry)
            .field("policy_registry", &self.policy_registry)
            .field("retry_config", &self.retry_config)
            .field("prefill_admission", &self.prefill_admission)
            .finish_non_exhaustive()
    }
}

/// Who records the prefill side's outcome for an attempt: the attempt, from
/// the response status, or whoever consumed the prefill body under a
/// response that is the decode's: the drain task (the early-commit path), or
/// the unary read of a body that was cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefillOutcome {
    FromStatus,
    Drained,
}

#[derive(Clone)]
struct PDRequestContext<'a> {
    route: &'static str,
    batch_size: Option<usize>,
    is_stream: bool,
    return_logprob: bool,
    model_id: &'a str,
    headers: Option<HeaderMap>,
    /// The request's caller, as its route resolved it. An attempt states
    /// it to Grand Central alone, where the engine decides the pair.
    caller: Option<&'a TenantRequestMeta>,
    /// How many answers each of the request's prompts gets
    /// ([`TenantCharge::samples_per_prompt`]): the decode's whole
    /// `/generate` answer is counted by it for its request's end.
    samples: u32,
    /// Whether the attempt asked the decode's stream for its usage frame
    /// ([`RawBody::ask_usage_frame`]): the relay then keeps that frame from
    /// the client. Set where the attempt builds its sides.
    keeps_frame: bool,
}

/// What the decode side of a KV connector attempt states, read off the body
/// the attempt builds, so that the sequential dispatch does not parse the
/// side again to learn it.
#[derive(Clone, Copy)]
struct DecodeSideFacts {
    /// The side's `n` is at most 1, so the KV handoff can relay.
    relay: bool,
    /// The side already carries `kv_transfer_params`.
    holds_kv_params: bool,
}

/// What the PD dispatch needs to know about a request beyond what every
/// generation request tells: its route, its batch size, whether logprobs come
/// back, and the text or tokens the routing policies read when they ask.
trait PdRoute: GenerationRequest {
    const ROUTE: &'static str;

    /// The requests the dispatch fans out as a batch (the bootstrap fields
    /// take their shape from it); None for a single sequence.
    fn batch_size(&self) -> Option<usize>;

    /// Whether logprobs come back with the response (the prefill side is then
    /// merged instead of drained early).
    fn returns_logprob(&self) -> bool;

    /// The (text, tokens) the policies route on, read only when one asks.
    fn routing_inputs(&self) -> (Option<String>, Option<Vec<u32>>) {
        (Some(self.routing_text()), None)
    }
}

impl PdRoute for GenerateRequest {
    const ROUTE: &'static str = "/generate";

    fn batch_size(&self) -> Option<usize> {
        // GenerateRequest doesn't support batch via arrays, only via input_ids
        match &self.input_ids {
            Some(InputIds::Batch(batches)) if !batches.is_empty() => Some(batches.len()),
            _ => None,
        }
    }

    fn returns_logprob(&self) -> bool {
        self.return_logprob.unwrap_or(false)
    }

    fn routing_inputs(&self) -> (Option<String>, Option<Vec<u32>>) {
        match self.routing_tokens() {
            // the generate route's validator refuses a negative `input_ids`
            // entry before routing: the cast of a validated id cannot wrap
            Some(ids) => (None, Some(ids.iter().map(|&id| id as u32).collect())),
            None => (self.text.as_deref().map(str::to_string), None),
        }
    }
}

impl PdRoute for ChatCompletionRequest {
    const ROUTE: &'static str = "/v1/chat/completions";

    fn batch_size(&self) -> Option<usize> {
        self.n.filter(|&n| n > 1).map(|n| n as usize)
    }

    fn returns_logprob(&self) -> bool {
        self.logprobs
    }
}

impl PdRoute for CreateMessageRequest {
    const ROUTE: &'static str = "/v1/messages";

    fn batch_size(&self) -> Option<usize> {
        None
    }

    fn returns_logprob(&self) -> bool {
        false
    }
}

impl PdRoute for ResponsesRequest {
    const ROUTE: &'static str = "/v1/responses";

    fn batch_size(&self) -> Option<usize> {
        None
    }

    fn returns_logprob(&self) -> bool {
        false
    }
}

impl PdRoute for CompletionRequest {
    const ROUTE: &'static str = "/v1/completions";

    fn batch_size(&self) -> Option<usize> {
        match &self.prompt {
            CompletionPrompt::Texts(_) | CompletionPrompt::TokenIdBatches(_)
                if !self.prompt.is_empty() =>
            {
                Some(self.prompt.len())
            }
            _ => None,
        }
    }

    fn returns_logprob(&self) -> bool {
        self.logprobs.is_some()
    }

    fn routing_inputs(&self) -> (Option<String>, Option<Vec<u32>>) {
        match &self.prompt {
            CompletionPrompt::Text(s) => (Some(s.clone()), None),
            CompletionPrompt::Texts(v) => (v.first().map(|s| s.to_string()), None),
            // A prompt of ids routes on them, as `/generate`'s does; a batch
            // is dispatched to one worker, so its first prompt is the signal.
            CompletionPrompt::TokenIds(ids) => (None, Some(ids.clone())),
            CompletionPrompt::TokenIdBatches(batches) => (None, batches.first().cloned()),
        }
    }
}

impl PdRoute for RerankRequest {
    const ROUTE: &'static str = "/v1/rerank";

    fn batch_size(&self) -> Option<usize> {
        None
    }

    fn returns_logprob(&self) -> bool {
        false
    }
}

/// The bootstrap rendezvous an SGLang prefill worker hands out for one
/// request, as the raw JSON values both sides carry.
struct BootstrapFields {
    host: Box<RawValue>,
    port: Box<RawValue>,
    room: Box<RawValue>,
}

impl PDRouter {
    async fn proxy_to_first_prefill_worker(
        &self,
        endpoint: &str,
        headers: Option<Vec<(String, String)>>,
    ) -> Response {
        // Plain HTTP GET to the selected worker: only healthy HTTP-transport
        // prefill workers are eligible (same rule as the PD pools).
        let first_worker = self
            .worker_registry
            .get_routing_pool(UNKNOWN_MODEL_ID, RoutingPool::HttpPrefill)
            .iter()
            .find(|w| w.is_healthy())
            .cloned();

        if let Some(worker) = first_worker {
            Self::proxy_to_worker(&worker, endpoint, headers, self.max_payload_size).await
        } else {
            error::service_unavailable("no_prefill_servers", "No prefill servers available")
        }
    }

    async fn proxy_to_worker(
        worker: &Arc<dyn Worker>,
        endpoint: &str,
        headers: Option<Vec<(String, String)>>,
        max_payload_size: usize,
    ) -> Response {
        let url = worker.endpoint_url(endpoint);
        let mut request_builder = worker.http_client().get(&url);

        // A public route outside the auth middleware: the allow-listed caller
        // headers go as they are and no worker key is added (it would authenticate
        // an anonymous caller as the worker); the address's userinfo and query go
        // too. The rest stays behind, the caller's `accept-encoding` among them:
        // the worker reads the client factory's `identity`.
        if let Some(headers) = headers {
            for (name, value) in headers {
                if header_utils::should_forward_request_header(&name) {
                    request_builder = request_builder.header(name, value);
                }
            }
        }

        match send_with_stale_conn_retry(request_builder).await {
            Ok(res) => {
                let status = res.status();
                let response_headers = header_utils::preserve_response_headers(res.headers());

                match read_body_capped(res.bytes_stream(), max_payload_size).await {
                    Ok(body) => {
                        let mut response = Response::new(Body::from(body));
                        *response.status_mut() = status;
                        *response.headers_mut() = response_headers;
                        response
                    }
                    Err(BodyReadError::TooLarge) => {
                        worker_body_too_large(max_payload_size, worker.url())
                    }
                    // The request's own timeout running out mid-body ends the
                    // request as it does on every other body read of these
                    // routers (504 under its code), never as the worker's
                    // transport failing.
                    Err(BodyReadError::Transport(e)) if is_request_timeout(&e) => {
                        error!(
                            worker = Endpoint::redacted_str(worker.url()),
                            "Response body read timed out: {}",
                            cause(&e)
                        );
                        request_timeout_response(format!(
                            "Failed to read response body: {}",
                            cause(&e)
                        ))
                    }
                    Err(BodyReadError::Transport(e)) => {
                        error!(
                            worker = Endpoint::redacted_str(worker.url()),
                            "Failed to read response body: {}",
                            cause(&e)
                        );
                        error::bad_gateway(
                            "read_response_body_failed",
                            format!("Failed to read response body: {}", cause(&e)),
                        )
                    }
                }
            }
            Err(e) => {
                error!(
                    worker = Endpoint::redacted_str(worker.url()),
                    "Failed to proxy request server: {}",
                    cause(&e)
                );
                convert_reqwest_error(e)
            }
        }
    }

    #[expect(
        clippy::unused_async,
        reason = "async for API consistency with other router constructors"
    )]
    pub async fn new(ctx: &Arc<AppContext>) -> Result<Self, String> {
        Ok(PDRouter {
            worker_registry: Arc::clone(&ctx.worker_registry),
            policy_registry: Arc::clone(&ctx.policy_registry),
            retry_config: ctx.router_config.effective_retry_config(),
            api_key: ctx.router_config.api_key.clone(),
            max_payload_size: ctx.router_config.max_payload_size,
            prefill_admission: ctx.prefill_admission.clone(),
            moriio_dp_turn: AtomicUsize::new(0),
            rate_limit_manager: ctx.rate_limit_manager.clone(),
        })
    }

    /// A Prefill admission rejection is this process's own backpressure;
    /// retrying it would only queue the request behind the same limit again.
    fn should_retry_pd_response(response: &Response) -> bool {
        is_retryable_response(response)
            && !matches!(
                error::extract_error_code_from_response(response),
                PD_PREFILL_QUEUE_FULL | PD_PREFILL_QUEUE_TIMEOUT
            )
    }

    fn handle_server_selection_error(failure: PdSelectionFailure) -> Response {
        match failure {
            // Already a decision-logged 503 with the overload error code and
            // counter; re-describing it as a circuit-breaker/health failure is
            // exactly the misdiagnosis this path used to hand operators.
            PdSelectionFailure::Shed(shed) => shed,
            // Its line is written by [`Self::report_refusal`] too.
            PdSelectionFailure::NoPlanBound(refusal) => refusal,
            // The engine's own line says why it refused the decision.
            PdSelectionFailure::DecisionFailed(refusal) => refusal,
            // The policy spec in force refused the pair: a limit, or a hold.
            PdSelectionFailure::Refused(refusal) => refusal,
            PdSelectionFailure::Incompatible(error) => {
                error!("Failed to select PD pair error={}", error);
                error::service_unavailable("no_compatible_pd_pair", error)
            }
            PdSelectionFailure::QueueFull => prefill_queue_full(),
            PdSelectionFailure::QueueTimeout => prefill_queue_timeout(),
            PdSelectionFailure::Unavailable(error) => {
                // Same code the regular HTTP router and the gRPC routers use
                // for a role that is merely down, so a client can key its
                // retry on one code whatever the transport; the message
                // still names the role. Its log line is written by
                // [`Self::report_refusal`], once and rate-limited, not here.
                placement::no_available_workers(format!("No available servers: {error}"))
            }
            // The same answer for the client, and the line names the word.
            PdSelectionFailure::ShedUnder(error, reason) => {
                placement::no_available_workers_because(
                    format!("No available servers: {error}"),
                    reason,
                )
            }
        }
    }

    /// The line and marker of a refusal this router answers on its own (the
    /// `no_available_workers` 503 of a role that is down, the
    /// `no_policy_plan_for_model` 501 of a request no plan binds): one WARN
    /// per refusal, rate-limited, with both roles' state, through
    /// [`placement::report_refusal`]; the access log then keeps quiet about
    /// it. Every other response passes through unchanged. `function` is the
    /// site that answers the refusal, as the line names it.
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
                mode: "PrefillDecode",
                pools: &[
                    ("prefill", RoutingPool::HttpPrefill),
                    ("decode", RoutingPool::HttpDecode),
                ],
            },
            // The line is written inside the request's span, which carries
            // the id.
            None,
            model_id,
            refusal,
        )
    }

    fn handle_serialization_error(error: impl std::fmt::Display) -> Response {
        error!("Failed to serialize request error={}", error);
        error::internal_error("serialization_failed", "Failed to serialize request")
    }

    // Static key strings to avoid per-request allocations
    const BOOTSTRAP_HOST_KEY: &'static str = "bootstrap_host";
    const BOOTSTRAP_PORT_KEY: &'static str = "bootstrap_port";
    const BOOTSTRAP_ROOM_KEY: &'static str = "bootstrap_room";

    /// The bootstrap rendezvous for one request, generated once so both sides
    /// carry the same rooms: one value per prompt for a batch, scalars
    /// otherwise. With a selected prefill DP rank on a worker whose `dp_size`
    /// is above 1 and below `i64::MAX`, every room is congruent to that rank;
    /// otherwise the rooms are free.
    fn bootstrap_fields(
        prefill_worker: &dyn Worker,
        batch_size: Option<usize>,
        prefill_rank: Option<isize>,
    ) -> serde_json::Result<BootstrapFields> {
        let host = prefill_worker.bootstrap_host();
        let port = prefill_worker.bootstrap_port();
        // At or above the room's range the ranked draw's range,
        // `0..i64::MAX - dp_size`, would be empty.
        let room_rank = match (prefill_rank, prefill_worker.dp_size()) {
            (Some(rank), Some(dp_size))
                if dp_size > 1
                    && i64::try_from(dp_size).is_ok_and(|dp_size| dp_size < i64::MAX) =>
            {
                usize::try_from(rank)
                    .ok()
                    .filter(|&rank| rank < dp_size)
                    .map(|rank| (rank, dp_size))
            }
            _ => None,
        };
        let room = || match room_rank {
            Some((rank, dp_size)) => super::pd_types::generate_room_id_for_rank(rank, dp_size),
            None => super::pd_types::generate_room_id(),
        };
        match batch_size {
            Some(n) => {
                let rooms: Vec<u64> = (0..n).map(|_| room()).collect();
                Ok(BootstrapFields {
                    host: to_raw_value(&vec![host; n])?,
                    port: to_raw_value(&vec![port; n])?,
                    room: to_raw_value(&rooms)?,
                })
            }
            None => Ok(BootstrapFields {
                host: to_raw_value(host)?,
                port: to_raw_value(&port)?,
                room: to_raw_value(&room())?,
            }),
        }
    }

    fn inject_bootstrap(body: &mut RawBody<'_>, fields: BootstrapFields) {
        body.insert(Self::BOOTSTRAP_HOST_KEY, fields.host);
        body.insert(Self::BOOTSTRAP_PORT_KEY, fields.port);
        body.insert(Self::BOOTSTRAP_ROOM_KEY, fields.room);
    }

    fn inject_dp_rank<'a>(
        body: &mut RawBody<'a>,
        rank: isize,
        rank_key: &'a str,
    ) -> serde_json::Result<()> {
        body.insert(rank_key, to_raw_value(&rank)?);
        Ok(())
    }

    /// The `kv_transfer_params` a prefill response carries, if any. A
    /// missing field and `null` both mean the engine returned nothing to
    /// relay. The slice is forwarded as the engine wrote it, so the rest of
    /// the response is never materialized.
    fn harvest_kv_transfer_params(prefill_bytes: &[u8]) -> Option<Box<RawValue>> {
        #[derive(Deserialize)]
        struct Handoff<'a> {
            #[serde(borrow)]
            kv_transfer_params: Option<&'a RawValue>,
        }
        serde_json::from_slice::<Handoff>(prefill_bytes)
            .ok()?
            .kv_transfer_params
            .filter(|params| params.get() != "null")
            .map(ToOwned::to_owned)
    }

    /// Every PD route: the routing derivatives and the request context from
    /// the request, then the dual dispatch under the tenant's reservation
    /// (`tenant_meta`: the routes that charge a tenant). `caller` is the
    /// request's meta on every route, a route that charges nobody too: a
    /// pair states its caller to Grand Central by it.
    async fn route_pd<R: PdRoute + TenantCharge + Serialize>(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: Option<&TenantRequestMeta>,
        caller: &TenantRequestMeta,
        body: R,
        model_id: &str,
    ) -> Response {
        let canonical_model = self.worker_registry.resolve_model_alias(model_id);
        self.route_pd_resolved(
            headers,
            tenant_meta,
            caller,
            body,
            model_id,
            canonical_model,
        )
        .await
    }

    async fn route_pd_resolved<R: PdRoute + TenantCharge + Serialize>(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: Option<&TenantRequestMeta>,
        caller: &TenantRequestMeta,
        body: R,
        model_id: &str,
        canonical_model: Option<Arc<str>>,
    ) -> Response {
        // InferencePool discovery yields Regular workers only, so PD cannot form a pool-scoped pair (TLS is moot).
        if let Some(scope) = scope_of_meta(Some(caller)) {
            return pool_unsupported_mode(format!(
                "Prefill/decode routing is not supported for InferencePool {scope}"
            ));
        }
        let (text, tokens) = if self.policies_need_request_text() {
            body.routing_inputs()
        } else {
            (None, None)
        };
        let routing = RoutingDerivatives {
            tokens,
            text,
            rid_key: self
                .policy_registry
                .derive_rid_key(body.rid())
                .map(str::to_string),
            cache_namespace: CacheNamespace::derive(&body.cache_partition()),
        };
        let context = PDRequestContext {
            route: R::ROUTE,
            batch_size: body.batch_size(),
            is_stream: body.is_stream(),
            return_logprob: body.returns_logprob(),
            model_id,
            headers: headers.cloned(),
            caller: Some(caller),
            samples: body.samples_per_prompt(),
            keeps_frame: false,
        };
        self.execute_dual_dispatch_resolved(
            headers,
            tenant_meta,
            body,
            routing,
            context,
            canonical_model,
        )
        .await
    }

    #[cfg(test)]
    async fn execute_dual_dispatch<T: TenantCharge + Serialize + GenerationRequest>(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: Option<&TenantRequestMeta>,
        original_request: T,
        routing: RoutingDerivatives,
        context: PDRequestContext<'_>,
    ) -> Response {
        let canonical_model = self.worker_registry.resolve_model_alias(context.model_id);
        self.execute_dual_dispatch_resolved(
            headers,
            tenant_meta,
            original_request,
            routing,
            context,
            canonical_model,
        )
        .await
    }

    /// The dual dispatch of one request, retried as the model's retry config
    /// allows. With `tenant_meta` and the tenant rate limiter on, the request
    /// reserves its estimate once, before any dispatch, and the one answer
    /// the dispatch paths converge on resolves the reservation once
    /// (`tenant_rate_limit`), as the regular HTTP router's typed route does.
    async fn execute_dual_dispatch_resolved<T: TenantCharge + Serialize + GenerationRequest>(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: Option<&TenantRequestMeta>,
        original_request: T,
        routing: RoutingDerivatives,
        mut context: PDRequestContext<'_>,
        canonical_model: Option<Arc<str>>,
    ) -> Response {
        let start_time = Instant::now();

        let route = context.route;
        let is_stream = context.is_stream;
        let model = canonical_model.as_deref().unwrap_or(context.model_id);
        context.model_id = model;
        let model_label = self.worker_registry.metric_model_label(model);
        let endpoint = route_to_endpoint(route);

        // Record request start (Layer 2)
        Metrics::record_router_request(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_PD,
            metrics_labels::CONNECTION_HTTP,
            model_label,
            endpoint,
            bool_to_static_str(context.is_stream),
        );

        // Use per-model retry config if set by a worker, otherwise fall back to router default.
        let per_model_retry_config = self.worker_registry.get_retry_config(model);
        let retry_config = per_model_retry_config
            .as_ref()
            .unwrap_or(&self.retry_config);

        // The estimate reads the body, not the routing text: a text-reading
        // policy routes a completions batch on its first prompt alone
        // (`PdRoute::routing_inputs`), and the tenant is charged for them all.
        let estimate = tenant_rate_limit::estimate(
            self.rate_limit_manager.as_deref(),
            tenant_meta,
            &original_request,
            None,
        );
        // The body's own size in tokens, where the route hands the tenant
        // rate limiter a tenant to charge: what each attempt's placement
        // states under a limit of tokens (`stated_of_body`), the limiter's
        // own estimate where it made one. A route that charges no tenant
        // holds none.
        let sized = tenant_meta.map(|_| BodyTokens::of(estimate.as_ref()));
        let (reservation, denial) = tenant_rate_limit::reserve(estimate, model).await;

        // The lease owns the parsed request and its routing derivatives for
        // the dispatch phase; its release point encodes the retry policy.
        let lease = RequestLease::new(
            original_request,
            routing,
            ReleasePoint::from_retry_config(retry_config),
        );

        // What the request's attempts tell the worker pool: a retry selects
        // around a worker whose answer was definitive (`attempt_ledger`).
        let ledger = AttemptLedger::default();
        // The engines of the pairs the request's failed attempts were sent
        // to: a retry steps off them (`PlacementInputs::tried`).
        let tried = parking_lot::Mutex::new(Vec::new());
        // The request's attempts share its size: a retry's placement reads
        // what the first attempt's stated.
        let sized = sized.as_ref();

        let response = if let Some(denied) = denial {
            denied
        } else if lease.release_point() == ReleasePoint::AfterDispatch {
            // Retries disabled: one dispatch; the lease frees the parsed
            // request as soon as its serialized sides exist.
            let res = self
                .execute_dual_dispatch_attempt(0, headers, &lease, context, &ledger, &tried, sized)
                .await;
            // Mirror the retry executor's exhaustion accounting for a
            // retryable response that gets no retry.
            if Self::should_retry_pd_response(&res) {
                Metrics::record_worker_retries_exhausted(metrics_labels::WORKER_PREFILL, endpoint);
                Metrics::record_worker_retries_exhausted(metrics_labels::WORKER_DECODE, endpoint);
            }
            res
        } else {
            // The lease keeps the request alive for replay until the retry
            // window closes (first non-retryable response).
            let (lease, ledger, tried) = (&lease, &ledger, &tried);
            RetryExecutor::execute_response_with_retry(
                retry_config,
                {
                    move |attempt: u32| {
                        let context = context.clone();
                        async move {
                            self.execute_dual_dispatch_attempt(
                                attempt, headers, lease, context, ledger, tried, sized,
                            )
                            .await
                        }
                    }
                },
                |res, _attempt| Self::should_retry_pd_response(res),
                |delay, attempt| {
                    // Layer 3 worker metrics (PD mode uses both prefill and decode workers)
                    Metrics::record_worker_retry(metrics_labels::WORKER_PREFILL, endpoint);
                    Metrics::record_worker_retry(metrics_labels::WORKER_DECODE, endpoint);
                    Metrics::record_worker_retry_backoff(attempt, delay);
                },
                || {
                    Metrics::record_worker_retries_exhausted(
                        metrics_labels::WORKER_PREFILL,
                        endpoint,
                    );
                    Metrics::record_worker_retries_exhausted(
                        metrics_labels::WORKER_DECODE,
                        endpoint,
                    );
                },
            )
            .await
        };

        // The reservation resolves on the one answer both dispatch paths
        // converge on. A buffered answer is held whole already (each body
        // kept for it read under the payload limit, the logprob merge
        // joining the two), so the re-read takes no bound of its own.
        let response = tenant_rate_limit::resolve(
            reservation.as_ref(),
            route,
            is_stream,
            response,
            usize::MAX,
        )
        .await;

        // Record Layer 2 metrics: the duration on a success, else the error
        // class and reason of the answer. The answer is the request's whether
        // it was definitive at once or the last retryable one before the
        // retries ran out, so it counts once either way; the exhaustion
        // counters above record the spent retries beside it.
        let duration = start_time.elapsed();
        if response.status().is_success() {
            Metrics::record_router_duration(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_PD,
                metrics_labels::CONNECTION_HTTP,
                model_label,
                endpoint,
                duration,
            );
        } else {
            Metrics::record_router_error(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_PD,
                metrics_labels::CONNECTION_HTTP,
                model_label,
                endpoint,
                error_type_for_response(&response),
                error_reason_for_response(&response),
            );
        }

        response
    }

    /// One PD dispatch attempt: select the pair, lease-serialize the
    /// per-side bodies, dispatch, and record per-attempt worker outcomes.
    /// A retry selects around the workers the request's `ledger` closed the
    /// retry window on, and the attempt's answer is settled on that ledger
    /// ([`Self::settle_attempt`]). `sized` is the request's body's own
    /// size, which its attempts share ([`stated_of_body`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "an attempt carries the state its request's attempts share"
    )]
    async fn execute_dual_dispatch_attempt<T: Serialize + TenantCharge>(
        &self,
        attempt: u32,
        headers: Option<&HeaderMap>,
        lease: &RequestLease<T>,
        mut context: PDRequestContext<'_>,
        ledger: &AttemptLedger,
        tried: &parking_lot::Mutex<Vec<String>>,
        sized: Option<&BodyTokens>,
    ) -> Response {
        // Admission may queue the request, so the selection inputs are copied
        // out of the lease's synchronous view first.
        let (text, tokens, rid_key, cache_namespace) = lease.with_view(|view| {
            (
                view.text.map(str::to_string),
                view.tokens.map(Vec::from),
                view.rid_key.map(str::to_string),
                view.cache_namespace,
            )
        });
        let sticky_key = self.policy_registry.sticky_key(headers, rid_key.as_deref());
        // A retry never goes back to a worker whose answer was definitive
        // for this request. The selection may wait for admission, so the
        // filter is built here, as the gRPC selection stage builds its own,
        // and not through `AttemptLedger::with_candidate_filter`. A first
        // attempt asks nothing of each candidate.
        let admits = |worker: &dyn Worker| ledger.admits(worker);
        let candidate_filter: Option<CandidateFilter<'_>> =
            if attempt == 0 { None } else { Some(&admits) };
        // The dispatch takes the context; the settle reads the model after it.
        let model_id = context.model_id;
        if context.route == "/v1/responses" && self.worker_registry.has_binding_redirected(model_id)
        {
            return model_binding_changed_response(model_id);
        }
        let (policies, caller) = (&self.policy_registry, context.caller);
        // Copied out: the selection may wait for admission. The ask behind a
        // prefill's answer states the same list again.
        let tried_before = tried.lock().clone();
        let selected = self
            .select_pd_pair_with_admission(
                model_id,
                PlacementInputs {
                    text: text.as_deref(),
                    tokens: tokens.as_deref(),
                    headers: context.headers.as_ref(),
                    rid_key: rid_key.as_deref(),
                    // The attempt holds the key the route derived of the
                    // body's id and no copy of the id, so these inputs
                    // state that key, which no classic policy reads. Where
                    // an engine stands the selection states the body's own
                    // id in its place, read below.
                    rid: rid_key.as_deref(),
                    cache_namespace,
                    candidate_filter,
                    tried: &tried_before,
                    hold: None,
                    asked_again: false,
                    missed: None,
                },
                sticky_key,
                // The body's output limit and the request's caller, for
                // Grand Central alone, and under a limit of tokens the
                // body's own size. The selection may wait for admission, so
                // what rides with it is references: the body is read where
                // the engine decides and nowhere else, and the caller there
                // under a spec that asks it. This is the pair route's one
                // statement of its caller. The size is estimated once a
                // request: a retry's placement reads the first attempt's.
                move || {
                    lease.with_view(|view| {
                        stated_of_body(policies.callers(), view.request, sized, caller)
                    })
                },
                // The body's own id, read where an engine stands and
                // nowhere else: one request has one id, on the link to a
                // controller and in the key the gateway's own engine
                // derives.
                move || lease.with_view(|view| view.request.rid().map(str::to_owned)),
            )
            .await;
        let ((prefill, decode), guards) = match selected {
            Ok(admitted) => admitted,
            Err(e) => {
                return self.report_refusal(
                    "PDRouter::execute_dual_dispatch_attempt",
                    context.model_id,
                    Self::handle_server_selection_error(*e),
                );
            }
        };
        if context.route == "/v1/responses"
            && (!self.worker_registry.is_canonical_member(model_id, &prefill)
                || !self.worker_registry.is_canonical_member(model_id, &decode))
        {
            return model_binding_changed_response(model_id);
        }
        // The session id the pair was issued, where the spec issues one. The
        // decode's answer says it, and the attempt's answer bears it: read
        // here, since the answer goes with the guards into the dispatch.
        let issued = placement::issued_session_header(&guards.decode.answer);
        let issuing = |mut response: Response| {
            if let Some(placement::IssuedHeader(name, value)) = issued.clone() {
                response.headers_mut().insert(name, value);
            }
            response
        };

        debug!(
            "PD retry attempt {} using prefill={} decode={}",
            attempt,
            prefill.redacted_url(),
            decode.redacted_url()
        );

        // Dispatch-time re-check of both sides, the same one the regular HTTP
        // and gRPC paths take just before their load guards.
        let shedding = self.worker_registry.overload_shed_enabled();
        if let Some(shed) =
            overload::shed_if_worker_overloaded(prefill.as_ref(), context.model_id, shedding)
                .or_else(|| {
                    overload::shed_if_worker_overloaded(decode.as_ref(), context.model_id, shedding)
                })
        {
            return shed;
        }

        let raw_body_len = header_utils::content_length(headers);
        // Under a spec that limits tokens the decode of a chat or completions
        // stream is asked for its usage frame, by which its end states the
        // stream's tokens. Each build of the sides writes the ask, and says
        // whether it did: a request that asks for the frame itself is left.
        let callers = self.policy_registry.callers();

        // A MoRI-IO decode engine never recomputes the prompt, so a MoRI-IO
        // decode side alone takes the checked MoRI-IO path, whatever the prefill.
        if prefill.metadata().spec.runtime_type == RuntimeType::Vllm
            || is_moriio_worker(decode.as_ref())
        {
            // vLLM PD has no bootstrap rendezvous: the prefill side carries
            // connector params and the decode side the KV handoff, which only
            // a MoRI-IO WRITE pair can mint up front (concurrent dispatch).
            let mode = if is_moriio_worker(decode.as_ref()) {
                KvConnectorMode::MoriIo
            } else {
                connector_mode_for_worker(prefill.as_ref())
            };
            let moriio_endpoints = match mode {
                KvConnectorMode::MoriIo => {
                    match Self::moriio_pair(prefill.as_ref(), decode.as_ref()) {
                        Ok(endpoints) => Some(endpoints),
                        Err(response) => return *response,
                    }
                }
                _ => None,
            };
            let moriio_decode = moriio_endpoints.as_ref().map(|(_, decode)| decode);
            let dp_rank = moriio_decode.and_then(|decode| self.moriio_dp_rank(decode));
            // In WRITE mode the decode engine needs nothing from the prefill
            // response, so a decode worker can opt into sending both sides at
            // once.
            let concurrent_write = moriio_decode.is_some_and(|decode| {
                decode.transfer == MoriIoTransfer::Write && decode.concurrent_write
            });
            let transfer_id = match &mode {
                KvConnectorMode::Mooncake {
                    engine_id: Some(_), ..
                } => Some(format!("xfer-{}", uuid::Uuid::now_v7())),
                // vLLM's MoRIIOConstants.TRANSFER_PREFIX, so the id reads the
                // same in gateway and engine logs.
                KvConnectorMode::MoriIo => Some(format!("tx-{}", uuid::Uuid::now_v7().simple())),
                _ => None,
            };
            // Set by the closure, which runs once before the sides exist.
            let mut decode_facts = DecodeSideFacts {
                relay: true,
                holds_kv_params: true,
            };
            let sides =
                lease.serialize_sides_with(|view| -> Result<(Vec<u8>, Vec<u8>), Box<Response>> {
                    let serialization_error =
                        |e: serde_json::Error| Box::new(Self::handle_serialization_error(e));
                    let bytes = serialize_json_sized(view.request, raw_body_len)
                        .map_err(serialization_error)?;
                    let mut body = RawBody::parse(&bytes).map_err(serialization_error)?;
                    body.set_model(to_raw_value(context.model_id).map_err(serialization_error)?);

                    // The KV handoff is single-consumer: with n>1 each fan-out
                    // child on decode would pull, and the first completion
                    // frees the prefill blocks under its siblings.
                    let relay = Self::sampling_n(&body) <= 1;
                    if mode == KvConnectorMode::MoriIo {
                        if let Some(refusal) = Self::moriio_refusal(&context, headers, &body) {
                            return Err(refusal);
                        }
                    }
                    let mut prefill_body = body.clone();
                    Self::sanitize_prefill_for_kv_handoff(&mut prefill_body, context.route)
                        .map_err(serialization_error)?;
                    if mode == KvConnectorMode::MoriIo {
                        // The connector hands KV over only when the prefill
                        // stops at its one-token cap. That token is discarded,
                        // so an EOS or stop match must not end the side first.
                        prefill_body.insert(
                            "ignore_eos",
                            to_raw_value(&true).map_err(serialization_error)?,
                        );
                        prefill_body.remove("stop");
                        prefill_body.remove("stop_token_ids");
                    }
                    if relay {
                        let params = match (&mode, &transfer_id, moriio_decode) {
                            (KvConnectorMode::Nixl, _, _) => {
                                RawValue::from_string(NIXL_PREFILL_KV_PARAMS.to_owned()).ok()
                            }
                            (KvConnectorMode::Mooncake { .. }, Some(id), _) => {
                                RawValue::from_string(mooncake_prefill_params(id)).ok()
                            }
                            (KvConnectorMode::MoriIo, Some(id), Some(decode)) => {
                                RawValue::from_string(moriio_prefill_params(id, decode, dp_rank))
                                    .ok()
                            }
                            _ => None,
                        };
                        if let Some(params) = params {
                            prefill_body.insert("kv_transfer_params", params);
                        }
                    }
                    if let (true, Some(id), Some((prefill_endpoint, _))) =
                        (concurrent_write, &transfer_id, &moriio_endpoints)
                    {
                        body.insert(
                            "kv_transfer_params",
                            RawValue::from_string(moriio_decode_params(
                                id,
                                prefill_endpoint,
                                dp_rank,
                            ))
                            .map_err(serialization_error)?,
                        );
                    }
                    if context.is_stream && usage::asks_frame(context.route, callers) {
                        context.keeps_frame =
                            body.ask_usage_frame().map_err(serialization_error)?;
                    }

                    decode_facts = DecodeSideFacts {
                        relay,
                        holds_kv_params: body.contains("kv_transfer_params"),
                    };

                    let prefill_bytes = prefill_body
                        .to_bytes(raw_body_len)
                        .map_err(serialization_error)?;
                    // The decode side is the request as serialized unless the
                    // model id changed.
                    let decode_bytes = if body.mutated() {
                        body.to_bytes(raw_body_len).map_err(serialization_error)?
                    } else {
                        bytes
                    };
                    Ok((prefill_bytes, decode_bytes))
                });
            let (prefill_body, decode_body) = match sides {
                Ok(pair) => pair,
                Err(response) => return *response,
            };
            if let (Some(endpoint), Some(id)) = (moriio_decode, &transfer_id) {
                debug!(
                    "vLLM PD (MoRI-IO {:?}, {} sides): transfer_id={id} prefill={} decode={} \
                     dp_rank={dp_rank:?}",
                    endpoint.transfer,
                    if concurrent_write {
                        "concurrent"
                    } else {
                        "sequential"
                    },
                    prefill.redacted_url(),
                    decode.redacted_url()
                );
            }

            // A decode that is asked again behind its prefill is asked of
            // the gateway's controller where the gateway is under one, and
            // of its own engine where it is under none. Either call states
            // the body's own id, as the pair's selection did: one request
            // has one id, on the link and in the key the engine derives.
            // The lease lets the body go below, so the id is read here, for
            // a decode that is asked again and for no other.
            let asks = asks_decode_again(&mode, &guards.decode);
            let (controller, own_id) = if asks {
                let own = placement::OwnPlacer(self.policy_registry.engine());
                let id = lease.with_view(|view| view.request.rid().map(str::to_owned));
                match own.decider(&self.policy_registry) {
                    placement::Decider::Controller(asking) => (Some(asking), id),
                    placement::Decider::Here(_) => (None, id),
                }
            } else {
                (None, None)
            };
            let own_id = own_id.as_deref();
            lease.release_dispatch();

            if let (true, Some((prefill_endpoint, _))) = (concurrent_write, &moriio_endpoints) {
                let response = self
                    .execute_moriio_concurrent_write(
                        headers,
                        (prefill_body, decode_body),
                        transfer_id,
                        dp_rank,
                        prefill_endpoint,
                        context,
                        Arc::clone(&prefill),
                        guards,
                        ledger,
                    )
                    .await;
                let response = self.settle_attempt(ledger, model_id, [&prefill, &decode], response);
                Self::join_tried(tried, [&prefill, &decode], &response);
                return issuing(response);
            }

            // The prefill goes first: behind its answer the pair's decode is
            // asked again, with what the selection read of the request and
            // its rule for a retry, over the pair index as it stands then.
            // The request goes to the decode that answer names. A MoRI-IO
            // prefill was told of its decode (that engine's sizes, the rank
            // both sides go to, and the side channel a WRITE prefill pushes
            // to), so that pair's decode is not asked.
            //
            // Both sides stand as built for the decode the selection named,
            // which is no MoRI-IO engine where the decode is asked. A MoRI-IO
            // decode takes the transfer its prefill was told of, and this
            // prefill was told of none. So the ask is held to a decode that
            // is no such engine, beside the retry's rule.
            //
            // The ask and its rule are built where the decode is asked again
            // and nowhere else ([`asks_decode_again`]): the attempt of a
            // pair the classic policies picked makes that test, builds
            // neither and hands its dispatch no ask.
            let moved_to = parking_lot::Mutex::new(None);
            let (keeps_the_shape, ask, asked, placed);
            let again: Option<AskAgain<'_>> = if asks {
                keeps_the_shape = |worker: &dyn Worker| {
                    !is_moriio_worker(worker)
                        && candidate_filter.is_none_or(|accepts| accepts(worker))
                };
                let inputs = PlacementInputs {
                    text: text.as_deref(),
                    tokens: tokens.as_deref(),
                    headers,
                    rid_key: rid_key.as_deref(),
                    // The body's own id again, as the selection stated it
                    // to the engine.
                    rid: own_id,
                    cache_namespace,
                    candidate_filter: Some(&keeps_the_shape),
                    tried: &tried_before,
                    hold: None,
                    asked_again: false,
                    missed: None,
                };
                let pairs = || self.pd_pairs(model_id);
                let noted = |(moved, guard): DecodeMoved| {
                    if let Some(moved) = &moved {
                        *moved_to.lock() = Some(Arc::clone(moved.worker()));
                    }
                    (moved, guard)
                };
                Some(match &controller {
                    None => {
                        ask = move |first: &Placed, ahead: WorkerLoadGuard| {
                            noted(self.decode_again(model_id, &pairs, inputs, first, ahead))
                        };
                        AskAgain::Here(&ask)
                    }
                    // Each half states the call again. The call's value
                    // is not `Sync`: it holds the pair index's read as a
                    // plain call. The dispatch keeps these closures across
                    // its waits.
                    Some(asking) => {
                        asked = move |first: &Placed| {
                            let call = self.decode_call(model_id, &pairs, inputs);
                            Self::ask_decode_again(asking, call, own_id, first)
                        };
                        // This route claims no room at a decode's admission
                        // gate, and says so.
                        placed = move |first: &Placed, ahead: WorkerLoadGuard, answer| {
                            let call = self.decode_call(model_id, &pairs, inputs);
                            noted(asking.decode_placed(call, first, ahead, false, answer))
                        };
                        AskAgain::Controller(&asked, &placed)
                    }
                })
            } else {
                None
            };

            // Outcome accounting happens per-side inside the sequential path:
            // a prefill-only failure must not feed the decode worker's
            // circuit breaker (the decode side was never contacted).
            let response = self
                .execute_sequential_dispatch_internal(
                    headers,
                    (prefill_body, decode_body),
                    decode_facts,
                    mode,
                    transfer_id,
                    dp_rank,
                    context,
                    Arc::clone(&prefill),
                    guards,
                    ledger,
                    again,
                )
                .await;
            // The attempt is settled on the decode the request went to.
            let moved_to = moved_to.into_inner();
            let decode = moved_to.as_ref().unwrap_or(&decode);
            let response = self.settle_attempt(ledger, model_id, [&prefill, decode], response);
            Self::join_tried(tried, [&prefill, decode], &response);
            return issuing(response);
        }

        let sides =
            lease.serialize_sides_with(|view| -> Result<(Vec<u8>, Vec<u8>), Box<Response>> {
                let serialization_error =
                    |e: serde_json::Error| Box::new(Self::handle_serialization_error(e));
                let bytes = serialize_json_sized(view.request, raw_body_len)
                    .map_err(serialization_error)?;
                // Only a non-object body fails to parse, the shape the bootstrap
                // injection has always refused.
                let mut body = RawBody::parse(&bytes).map_err(|e| {
                    Metrics::record_pd_bootstrap_failure();
                    serialization_error(e)
                })?;
                // The prefill and decode workers only know the canonical name, so
                // forward that, not the alias the client sent.
                body.set_model(to_raw_value(context.model_id).map_err(serialization_error)?);

                let mut prefill_rank = prefill.dp_rank().map(|rank| rank as isize);
                let mut decode_rank = decode.dp_rank().map(|rank| rank as isize);

                let dp_rank_policy_opt = self.policy_registry.get_dp_rank_policy();
                if let Some(dp_rank_policy) = dp_rank_policy_opt.as_ref() {
                    let estimated_cost: isize = match (view.tokens, view.text) {
                        (Some(tokens), _) => (tokens.len() as isize).max(1),
                        (None, Some(text)) => {
                            // Calculate token count using a simple heuristic
                            // In a real implementation, we would use the tokenizer
                            // For now, use a simple words-to-tokens ratio
                            let word_count = text.split_whitespace().count();
                            // Assume average 1.3 tokens per word
                            let token_count = (word_count as f64 * 1.3).ceil() as isize;
                            token_count.max(1)
                        }
                        (None, None) => 1, // Use at least 1 to avoid no-op
                    };
                    let policy_prefill_rank =
                        dp_rank_policy.select_dp_rank(prefill.as_ref(), estimated_cost);
                    let policy_decode_rank =
                        dp_rank_policy.select_dp_rank(decode.as_ref(), estimated_cost);
                    if let Some(rank) = policy_prefill_rank {
                        prefill_rank = Some(rank);
                    }
                    if let Some(rank) = policy_decode_rank {
                        decode_rank = Some(rank);
                    }
                }

                let bootstrap =
                    Self::bootstrap_fields(prefill.as_ref(), context.batch_size, prefill_rank)
                        .map_err(serialization_error)?;
                Self::inject_bootstrap(&mut body, bootstrap);

                let mut prefill_body = body.clone();
                let mut decode_body = body;

                if let Some(p_rank) = prefill_rank {
                    Self::inject_dp_rank(&mut prefill_body, p_rank, "routed_dp_rank")
                        .map_err(serialization_error)?;
                    Self::inject_dp_rank(&mut decode_body, p_rank, "disagg_prefill_dp_rank")
                        .map_err(serialization_error)?;
                }
                if let Some(d_rank) = decode_rank {
                    Self::inject_dp_rank(&mut decode_body, d_rank, "routed_dp_rank")
                        .map_err(serialization_error)?;
                }
                if prefill_rank.is_some() || decode_rank.is_some() {
                    debug!(
                        "PD selected DP ranks prefill={:?} decode={:?}",
                        prefill_rank, decode_rank
                    );
                }
                if context.is_stream && usage::asks_frame(context.route, callers) {
                    context.keeps_frame =
                        decode_body.ask_usage_frame().map_err(serialization_error)?;
                }

                Ok((
                    prefill_body
                        .to_bytes(raw_body_len)
                        .map_err(serialization_error)?,
                    decode_body
                        .to_bytes(raw_body_len)
                        .map_err(serialization_error)?,
                ))
            });
        let (prefill_body, decode_body) = match sides {
            Ok(pair) => pair,
            Err(response) => return *response,
        };
        // The serialized sides are all dispatch needs; the lease frees the
        // parsed request and its routing derivatives now when retries are
        // disabled.
        lease.release_dispatch();

        let mut prefill_outcome = PrefillOutcome::FromStatus;
        let response = self
            .execute_dual_dispatch_internal(
                headers,
                (prefill_body, decode_body),
                context,
                Arc::clone(&prefill),
                guards,
                &mut prefill_outcome,
                ledger,
            )
            .await;
        Self::record_attempt_outcomes(
            ledger,
            prefill.as_ref(),
            decode.as_ref(),
            response.status(),
            prefill_outcome,
            head_success_recorded(&response),
            own_failure(&response),
        );
        let response = self.settle_attempt(ledger, model_id, [&prefill, &decode], response);
        Self::join_tried(tried, [&prefill, &decode], &response);
        issuing(response)
    }

    /// The engines of a pair whose answer a retry may replace join the
    /// engines the request tried, which the selection reads: the engine of
    /// the side the request's ledger closed, else both.
    fn join_tried(
        tried: &parking_lot::Mutex<Vec<String>>,
        [prefill, decode]: [&Arc<dyn Worker>; 2],
        response: &Response,
    ) {
        if !is_retryable_response(response) {
            return;
        }
        let named = failed_side_type(response);
        let mut tried = tried.lock();
        let mut join = |worker: &Arc<dyn Worker>| {
            placement::note_tried(&mut tried, worker.base_url());
        };
        if named != Some(WorkerType::Decode) {
            join(prefill);
        }
        if named != Some(WorkerType::Prefill) {
            join(decode);
        }
    }

    /// Record an attempt's outcome on both sides, or on one. A status one
    /// side failed with by itself (`failed_side`, see [`OwnFailure`]) is
    /// that worker's alone, as the sequential path records it: charged to
    /// its partner too, one failing decode worker would open the breaker of
    /// the healthy prefill worker beside it. On the early-commit path the
    /// drain records the prefill's once its body is known: the attempt's
    /// status is the decode's there, and recording it on the prefill would
    /// reset the failures the drain counts. A streamed decode head's sample
    /// is its relay's to take, at the head or at the stream's end
    /// (`create_streaming_response`), so it is not recorded here. A failure
    /// goes through the request's `ledger`, which charges a worker once a
    /// request however many of its attempts failed there.
    fn record_attempt_outcomes(
        ledger: &AttemptLedger,
        prefill: &dyn Worker,
        decode: &dyn Worker,
        status: StatusCode,
        prefill_outcome: PrefillOutcome,
        decode_head_recorded: bool,
        failed_side: Option<PdSide>,
    ) {
        let attempt_records_prefill =
            prefill_outcome == PrefillOutcome::FromStatus && failed_side != Some(PdSide::Decode);
        let attempt_records_decode = failed_side != Some(PdSide::Prefill);
        if attempt_records_prefill {
            ledger.record_outcome(prefill, status.as_u16());
        }
        if attempt_records_decode && !(decode_head_recorded && status.is_success()) {
            ledger.record_outcome(decode, status.as_u16());
        }

        // Record worker errors for server errors (5xx)
        if status.is_server_error() {
            let error_type = error_type_from_status(status);
            if attempt_records_prefill {
                Metrics::record_worker_error(
                    metrics_labels::WORKER_PREFILL,
                    metrics_labels::CONNECTION_HTTP,
                    error_type,
                );
            }
            if attempt_records_decode {
                Metrics::record_worker_error(
                    metrics_labels::WORKER_DECODE,
                    metrics_labels::CONNECTION_HTTP,
                    error_type,
                );
            }
        }
    }

    /// The answer for `side` whose worker answered a status before the side's
    /// first byte: the side never started (see `pd_failure`), under the
    /// worker's own status and with the worker's `Retry-After` when it sent
    /// one, both kept as they are so the retry layer and the client's
    /// back-off read what the worker said, with the message its error body
    /// carries. The same JSON answer whether or not the client asked for a
    /// stream: nothing of the response is out, and a client reads an error
    /// status's body as the envelope, not as events. An error body that
    /// cannot be read says so in the detail.
    ///
    /// The answer is marked as the worker's own and as the side's own
    /// failure ([`OwnFailure`]). Its 500 is definitive for the payload and
    /// is settled on the request's ledger ([`Self::settle_attempt`]). Its
    /// other statuses are replayed as before.
    async fn side_refused(
        side: PdSide,
        response: reqwest::Response,
        max_payload_size: usize,
    ) -> Response {
        let status = response.status();
        // Taken before the body read consumes the response.
        let retry_after = response.headers().get(RETRY_AFTER).cloned();
        let detail = match read_body_capped(response.bytes_stream(), max_payload_size).await {
            Ok(body) => upstream_error_message(&body),
            Err(BodyReadError::TooLarge) => {
                format!("{status}, and its error body exceeded {max_payload_size} bytes")
            }
            Err(BodyReadError::Transport(e)) => format!(
                "{status}, and its error body could not be read: {}",
                cause(&e)
            ),
        };
        let mut answer = side.answer(SidePhase::Start, status, detail);
        if let Some(value) = retry_after {
            answer.headers_mut().insert(RETRY_AFTER, value);
        }
        mark_upstream_answer(&mut answer);
        answer.extensions_mut().insert(OwnFailure(side));
        answer
    }

    /// [`Self::side_refused`] for a decode worker, with the refusal logged.
    async fn decode_refused(
        decode: &dyn Worker,
        response: reqwest::Response,
        max_payload_size: usize,
    ) -> Response {
        error!(
            "Decode server returned error status decode_url={} status={}",
            decode.redacted_url(),
            response.status()
        );
        Self::side_refused(PdSide::Decode, response, max_payload_size).await
    }

    /// An attempt's definitive answer on the request's ledger, settled as
    /// the regular HTTP route and the gRPC pipeline settle theirs, over the
    /// pairs the model's index can still form among its available workers.
    ///
    /// The worker that answered takes no further attempt of this request
    /// while a pair is left without it, and the retry selects another
    /// worker of its side. A side's status can carry its partner's part of
    /// the handoff (a decode side that is not streamed answers after the
    /// transfer), so when the worker that answered is the last of its side
    /// that can pair, the retry leaves its partner instead and keeps the
    /// worker. With no pair left either way the answer goes back to the
    /// client as it is. Any other response passes untouched.
    fn settle_attempt(
        &self,
        ledger: &AttemptLedger,
        model_id: &str,
        pair: [&Arc<dyn Worker>; 2],
        mut response: Response,
    ) -> Response {
        // Of a side's own failures only its worker's own 500 is definitive.
        let Some(side) = own_failure(&response).filter(|_| is_definitive_failure(&response)) else {
            return response;
        };
        let [prefill, decode] = pair;
        let (answered, partner) = match side {
            PdSide::Prefill => (prefill, decode),
            PdSide::Decode => (decode, prefill),
        };
        let pairs = self.pd_pairs(model_id);
        let pairs_without = |gone: &Arc<dyn Worker>| {
            let free = |worker: &Arc<dyn Worker>| {
                worker.base_url() != gone.base_url()
                    && worker.is_available()
                    && ledger.admits(worker.as_ref())
            };
            pairs
                .prefill
                .iter()
                .zip(&pairs.partners)
                .any(|(candidate, partners)| free(candidate) && partners.iter().any(&free))
        };
        let left = [answered, partner]
            .into_iter()
            .find(|&worker| pairs_without(worker));
        mark_failed_side(&mut response, left.unwrap_or(answered).as_ref());
        // With no pair left the ledger is given no pool to seek an
        // alternative in, and the answer stands.
        let pool = left.map(|_| pairs.prefill_pool.iter().chain(pairs.decode_pool.iter()));
        ledger.settle(&mut response, pair, pool.into_iter().flatten());
        response
    }

    /// The decode side's response head, once the prefill side is done with:
    /// the side's outcome recorded (a streamed head's sample is the relay's
    /// to take, at the head or at the stream's end, see
    /// `create_streaming_response`;
    /// a non-streamed success is recorded after its body is read), an error
    /// status answered, the PD TTFT taken from the dispatch to this head (the
    /// prefill wait is part of what the client experiences), and the body
    /// forwarded.
    #[expect(
        clippy::too_many_arguments,
        reason = "the sequential decode handoff carries its request ledger"
    )]
    async fn forward_decode_head(
        &self,
        decode_response: reqwest::Response,
        context: &PDRequestContext<'_>,
        decode: Arc<dyn Worker>,
        decode_guard: WorkerLoadGuard,
        runtime: &'static str,
        dispatch_start: Instant,
        ledger: &AttemptLedger,
    ) -> Response {
        events::RequestReceivedEvent {}.emit();
        let status = decode_response.status();
        if !status.is_success() {
            Self::record_sequential_side(
                ledger,
                decode.as_ref(),
                metrics_labels::WORKER_DECODE,
                status,
            );
            RequestEnd::of(&decode_guard).report(status.as_u16(), || true);
            return Self::decode_refused(decode.as_ref(), decode_response, self.max_payload_size)
                .await;
        }
        Metrics::record_pd_ttft(
            metrics_labels::BACKEND_PD,
            context.model_id,
            runtime,
            dispatch_start.elapsed(),
        );
        self.forward_decode_body(
            decode_response,
            context,
            decode,
            decode_guard,
            None,
            Some(ledger),
        )
        .await
    }

    /// A side the request's own timeout cut (see `retry::is_request_timeout`):
    /// the request's end, whichever side spent its budget. Recorded on the
    /// side's worker as the timeout, answered as the gateway's 504, which the
    /// retry layer does not replay on another pair.
    fn side_timed_out(
        ledger: &AttemptLedger,
        worker: &dyn Worker,
        role: &'static str,
        what: &str,
        e: &reqwest::Error,
    ) -> Response {
        error!(
            worker = Endpoint::redacted_str(worker.url()),
            "PD {what} timed out: {}",
            cause(e)
        );
        Self::record_sequential_side(ledger, worker, role, StatusCode::GATEWAY_TIMEOUT);
        request_timeout_response(format!("{what} timed out: {}", cause(e)))
    }

    /// A side that failed below HTTP in `phase`: the call never reached its
    /// worker or died before the side's first byte (`Start`), or the body
    /// was cut after its 2xx head (`Stream`). The request's own timeout is
    /// the request's end, whichever side spent it; anything else is the
    /// worker's 502, recorded on it and answered under the side's code of
    /// the shared vocabulary (see `pd_failure`) with the transport's reason
    /// and its causes. `what` names the call in the log and the timeout.
    fn side_failed_below_http(
        ledger: &AttemptLedger,
        side: PdSide,
        phase: SidePhase,
        what: &str,
        worker: &dyn Worker,
        e: &reqwest::Error,
    ) -> Response {
        if is_request_timeout(e) {
            return Self::side_timed_out(ledger, worker, side.name(), what, e);
        }
        error!(
            worker = Endpoint::redacted_str(worker.url()),
            worker_type = side.name(),
            "PD {what} failed below HTTP: {}",
            cause(e)
        );
        Self::record_sequential_side(ledger, worker, side.name(), StatusCode::BAD_GATEWAY);
        side.answer(phase, StatusCode::BAD_GATEWAY, cause(e))
    }

    /// A prefill side whose call failed below HTTP before its first byte.
    fn prefill_transport_failed(
        ledger: &AttemptLedger,
        prefill: &dyn Worker,
        e: &reqwest::Error,
    ) -> Response {
        Self::side_failed_below_http(
            ledger,
            PdSide::Prefill,
            SidePhase::Start,
            "Prefill request",
            prefill,
            e,
        )
    }

    /// A prefill side whose answer could not be read to its end: its stream
    /// failed after it began.
    fn prefill_read_failed(
        ledger: &AttemptLedger,
        prefill: &dyn Worker,
        e: &reqwest::Error,
    ) -> Response {
        Self::side_failed_below_http(
            ledger,
            PdSide::Prefill,
            SidePhase::Stream,
            "Prefill response",
            prefill,
            e,
        )
    }

    /// A decode side whose call failed below HTTP before its first byte. The
    /// decode's end is told through `guard`, its own, with the status the
    /// route answers and records, as no answer of its worker's.
    fn decode_transport_failed(
        ledger: &AttemptLedger,
        decode: &dyn Worker,
        guard: &WorkerLoadGuard,
        e: &reqwest::Error,
    ) -> Response {
        let refusal = Self::side_failed_below_http(
            ledger,
            PdSide::Decode,
            SidePhase::Start,
            "Decode request",
            decode,
            e,
        );
        RequestEnd::of(guard).report(refusal.status().as_u16(), || false);
        refusal
    }

    // Internal method that performs the actual dual dispatch (without retry logic)
    #[expect(
        clippy::too_many_arguments,
        reason = "one attempt carries both sides, their guards and who records the prefill"
    )]
    async fn execute_dual_dispatch_internal(
        &self,
        headers: Option<&HeaderMap>,
        side_bodies: (Bytes, Bytes),
        context: PDRequestContext<'_>,
        prefill: Arc<dyn Worker>,
        guards: PdLoadGuards,
        prefill_outcome: &mut PrefillOutcome,
        ledger: &AttemptLedger,
    ) -> Response {
        let PdSetup {
            prefill_body,
            decode_body,
            prefill_ahead,
            decode,
            headers_with_trace,
            runtime,
        } = PdSetup::new(headers, side_bodies, guards, prefill.as_ref());
        let headers = Some(&*headers_with_trace);

        // Build both requests
        let prefill_request = self.build_post_with_headers(
            prefill.as_ref(),
            context.route,
            prefill_body,
            headers,
            None,
        );
        let decode_request = self.build_post_with_headers(
            decode.worker(),
            context.route,
            decode_body,
            headers,
            None,
        );

        // Send both requests concurrently and wait for both
        // Note: Using borrowed references avoids heap allocation
        events::RequestPDSentEvent {
            prefill_url: prefill.redacted_url(),
            decode_url: decode.worker().redacted_url(),
        }
        .emit();

        // Send both requests concurrently. Use try_join so that if either side
        // hits a transport error, the other is cancelled immediately — otherwise
        // the surviving request hangs waiting for a PD bootstrap that will never
        // come (see #831).
        // Drain Prefill and release its slot inside its own future. A
        // non-streaming Decode may not send its head until generation ends.
        enum DispatchError {
            Transport(PdSide, reqwest::Error),
            Prefill(Response),
            Decode(reqwest::Response),
        }
        enum PrefillResult {
            Buffered(Option<Bytes>),
            Draining(tokio_util::task::AbortOnDropHandle<()>),
        }
        let dispatch_start = Instant::now();
        // The prefill goes out with the join below, in a future that owns
        // its load: the prefill's send is said here.
        let (prefill_guard, count) = prefill_ahead.sent();
        let prefill_fut = async {
            let resp = send_with_stale_conn_retry(prefill_request)
                .await
                .map_err(|e| {
                    // The prefill's guard stands in this future alone: its
                    // failed call is told here, with the status the attempt
                    // records for it.
                    prefill_guard
                        .end()
                        .report(below_http_status(&e).as_u16(), || false);
                    DispatchError::Transport(PdSide::Prefill, e)
                })?;
            if context.is_stream && !context.return_logprob && resp.status().is_success() {
                let prefill = Arc::clone(&prefill);
                let charges = ledger.charges().clone();
                let model_id = context.model_id.to_string();
                // The drain owns both the permit and the outcome. It may finish
                // before Decode sends headers; neither waits for the other.
                *prefill_outcome = PrefillOutcome::Drained;
                #[expect(
                    clippy::disallowed_methods,
                    reason = "drains a prefill body concurrently with Decode; aborted before client commitment and detached after it"
                )]
                let drain = tokio::spawn(async move {
                    // The worker's own success status, as the read whole
                    // keeps it, or the 502 of a body cut before its end.
                    let mut drained = resp.status();
                    let mut chunks = resp.bytes_stream();
                    while let Some(chunk) = chunks.next().await {
                        if let Err(e) = chunk {
                            warn!(
                                worker = Endpoint::redacted_str(prefill.url()),
                                "Error consuming prefill response: {}",
                                cause(&e)
                            );
                            drained = StatusCode::BAD_GATEWAY;
                            break;
                        }
                    }
                    // Through the request's charges: retried attempts whose
                    // drains all fail charge the worker once.
                    charges.record_outcome(prefill.as_ref(), drained.as_u16());
                    // The drain owns the prefill's guard to its end, and
                    // tells the prefill's end through it. It tells the
                    // status it charges: the worker's own where the body
                    // was read to its end.
                    prefill_guard
                        .end()
                        .report(drained.as_u16(), || drained.is_success());
                    if drained.is_server_error() {
                        Metrics::record_worker_error(
                            metrics_labels::WORKER_PREFILL,
                            metrics_labels::CONNECTION_HTTP,
                            error_type_from_status(drained),
                        );
                    }
                    Metrics::record_pd_prefill_duration(
                        metrics_labels::BACKEND_PD,
                        &model_id,
                        runtime,
                        dispatch_start.elapsed(),
                    );
                });
                // A Decode error or cancellation before both heads arrive
                // cancels the drain too, releasing its admission permit.
                return Ok(PrefillResult::Draining(
                    tokio_util::task::AbortOnDropHandle::new(drain),
                ));
            }
            let result = self
                .process_prefill_response(resp, prefill.url(), context.return_logprob)
                .await;
            if let Ok((consumed, _)) = &result {
                if consumed.is_server_error() {
                    // The answer is the decode's: the cut is recorded here, as
                    // the drain records it on a streamed request, while the
                    // admission slot is still held.
                    *prefill_outcome = PrefillOutcome::Drained;
                    Self::record_sequential_side(
                        ledger,
                        prefill.as_ref(),
                        metrics_labels::WORKER_PREFILL,
                        *consumed,
                    );
                }
            }
            // The prefill is told its own answer where its guard is let go,
            // ahead of the decode's: the status its body left on it, or its
            // refusal's. No handle goes on to the attempt's account, which
            // would hold this side's end for the decode's whole answer.
            match &result {
                Ok((consumed, _)) => prefill_guard
                    .end()
                    .report(consumed.as_u16(), || consumed.is_success()),
                Err(refusal) => prefill_guard
                    .end()
                    .report(refusal.status().as_u16(), || worker_answered(refusal)),
            }
            drop(prefill_guard);
            let (_, body) = result.map_err(DispatchError::Prefill)?;
            Metrics::record_pd_prefill_duration(
                metrics_labels::BACKEND_PD,
                context.model_id,
                runtime,
                dispatch_start.elapsed(),
            );
            Ok(PrefillResult::Buffered(body))
        };
        let decode_fut = async {
            let resp = send_with_stale_conn_retry(decode_request)
                .await
                .map_err(|e| DispatchError::Transport(PdSide::Decode, e))?;
            if !resp.status().is_success() {
                return Err(DispatchError::Decode(resp));
            }
            Ok((dispatch_start.elapsed(), resp))
        };
        // Both sides go out here: the decode's send is said.
        let (decode, decode_guard) = decode.sent();
        count.count();
        let pd_result = tokio::try_join!(prefill_fut, decode_fut);

        events::RequestReceivedEvent {}.emit();

        let (prefill_body, (decode_head_elapsed, decode_response)) = match pd_result {
            Ok(pair) => pair,
            Err(DispatchError::Transport(side, e)) => {
                let worker = match side {
                    PdSide::Prefill => &prefill,
                    PdSide::Decode => &decode,
                };
                // The decode's guard stands here. Its own failed call is told
                // through it, and so is the request's own timeout whichever
                // side's call it cut, as the attempt records it. A prefill
                // told its failed call where it failed.
                if side == PdSide::Decode || is_request_timeout(&e) {
                    RequestEnd::of(&decode_guard).report(below_http_status(&e).as_u16(), || false);
                }
                // The request's own timeout on either side is the request's
                // end (see `retry::request_timeout_response`). It names no
                // side, so the caller records the 504 on both workers.
                if is_request_timeout(&e) {
                    error!(
                        worker = Endpoint::redacted_str(worker.url()),
                        worker_type = side.name(),
                        "PD request timed out, both sides aborted: {}",
                        cause(&e)
                    );
                    return request_timeout_response(format!("Transport error: {}", cause(&e)));
                }
                error!(
                    worker = Endpoint::redacted_str(worker.url()),
                    worker_type = side.name(),
                    "PD {} request failed below HTTP, both sides aborted: {}",
                    side.name(),
                    cause(&e)
                );
                // Not recorded here: the caller records the response status
                // after we return, on this side's worker alone.
                let mut answer = side.answer(SidePhase::Start, StatusCode::BAD_GATEWAY, cause(&e));
                answer.extensions_mut().insert(OwnFailure(side));
                return answer;
            }
            Err(DispatchError::Prefill(response)) => return response,
            Err(DispatchError::Decode(response)) => {
                RequestEnd::of(&decode_guard).report(response.status().as_u16(), || true);
                return Self::decode_refused(decode.as_ref(), response, self.max_payload_size)
                    .await;
            }
        };

        // Process decode response
        let status = decode_response.status();
        debug!("Decode response status: {}", status);

        // Honest PD TTFT: dispatch to the decode response head — the first
        // user-visible decode output, since the gateway forwards the decode body
        // unbuffered. Complements the decode-only `smg_router_ttft_seconds`,
        // which PD never narrows to a single side.
        Metrics::record_pd_ttft(
            metrics_labels::BACKEND_PD,
            context.model_id,
            runtime,
            decode_head_elapsed,
        );

        let prefill_body = match prefill_body {
            PrefillResult::Buffered(body) => body,
            PrefillResult::Draining(drain) => {
                // The drain runs on behind this point, so a queue's
                // `can_preempt` puts the pair out no more from here. A pair
                // put out ahead of it ends with its drain: the handler's
                // watch answers.
                if !placement::committed() {
                    return placement::preempted(None);
                }
                // Both response heads succeeded. Keep draining after a client
                // disconnect, preserving the upstream KV-transfer behavior.
                drop(drain.detach());
                None
            }
        };
        self.forward_decode_body(
            decode_response,
            &context,
            decode,
            decode_guard,
            prefill_body,
            None,
        )
        .await
    }

    /// The request's fan-out factor, read from the serialized body.
    fn sampling_n(body: &RawBody<'_>) -> u64 {
        body.get("n")
            .and_then(|n| serde_json::from_str::<u64>(n.get()).ok())
            .unwrap_or(1)
    }

    /// The decode side with `kv_transfer_params` added as its last field,
    /// without parsing the side again. The side is an object this router
    /// serialized, compact and without that field, so the field goes in
    /// ahead of the closing brace: the bytes [`RawBody::insert`] and
    /// [`RawBody::to_bytes`] write for it.
    fn append_kv_transfer_params(side: &[u8], params: &RawValue) -> Vec<u8> {
        const FIELD: &[u8] = b"\"kv_transfer_params\":";
        let params = params.get().as_bytes();
        let close = side.len().saturating_sub(1);
        debug_assert_eq!(side.get(close), Some(&b'}'));
        let mut out = Vec::with_capacity(side.len() + 1 + FIELD.len() + params.len());
        out.extend_from_slice(&side[..close]);
        if close > 1 {
            out.push(b',');
        }
        out.extend_from_slice(FIELD);
        out.extend_from_slice(params);
        out.push(b'}');
        out
    }

    /// The decode side as it goes out behind a KV handoff: as serialized
    /// without params; with them spliced in where the side does not state
    /// them and ends with its closing brace, as both writers of an attempt
    /// leave it; parsed, with them inserted in place of its own, otherwise.
    fn decode_side_with_params(
        decode_body: Bytes,
        params: Option<Box<RawValue>>,
        holds_kv_params: bool,
    ) -> serde_json::Result<Bytes> {
        let Some(params) = params else {
            return Ok(decode_body);
        };
        if !holds_kv_params && decode_body.last() == Some(&b'}') {
            return Ok(Bytes::from(Self::append_kv_transfer_params(
                &decode_body,
                &params,
            )));
        }
        // The side's own length bounds the reserialization; the slack covers
        // the injected params.
        let mut decode_side = RawBody::parse(&decode_body)?;
        decode_side.insert("kv_transfer_params", params);
        Ok(Bytes::from(decode_side.to_bytes(Some(decode_body.len()))?))
    }

    /// Sanitize the prefill side for a KV handoff: the prefill engine computes
    /// KV for the prompt and must produce (at most) one token, unstreamed.
    /// The output-cap key is per-endpoint.
    fn sanitize_prefill_for_kv_handoff(
        body: &mut RawBody<'_>,
        route: &str,
    ) -> serde_json::Result<()> {
        let one = || to_raw_value(&1);
        body.insert("stream", to_raw_value(&false)?);
        // stream_options without stream=true is rejected by strict engines.
        body.remove("stream_options");
        if body.contains("n") {
            body.insert("n", one()?);
        }
        // A min_tokens floor would force decode-phase work onto the prefill side.
        body.remove("min_tokens");
        match route {
            // The engine rejects requests carrying both cap spellings, so
            // overwrite the one the client used.
            "/v1/chat/completions" if body.contains("max_completion_tokens") => {
                body.insert("max_completion_tokens", one()?);
                body.remove("max_tokens");
            }
            "/v1/responses" => body.insert("max_output_tokens", one()?),
            _ => body.insert("max_tokens", one()?),
        }
        Ok(())
    }

    /// MoRI-IO pair preconditions, checked before either side is contacted:
    /// both workers are MoRIIOConnector workers in one transfer mode, and a
    /// WRITE producer can reach the decode side channel it is told to push to
    /// (and, under concurrent dispatch, the decode engine the prefill's).
    /// Returns the (prefill, decode) endpoints the sides are tagged with.
    fn moriio_pair(
        prefill: &dyn Worker,
        decode: &dyn Worker,
    ) -> Result<(MoriIoEndpoint, MoriIoEndpoint), Box<Response>> {
        let misconfigured = |reason: String| {
            Metrics::record_pd_kv_transfer_failure();
            warn!("vLLM PD (MoRI-IO) over HTTP: {reason}");
            Box::new(error::service_unavailable(
                "moriio_pair_misconfigured",
                "the selected prefill/decode pair is not configured for MoRI-IO",
            ))
        };
        let prefill_endpoint = moriio_endpoint(prefill).map_err(misconfigured)?;
        let decode_endpoint = moriio_endpoint(decode).map_err(misconfigured)?;
        if prefill_endpoint.transfer != decode_endpoint.transfer {
            return Err(misconfigured(format!(
                "prefill {} runs {:?} but decode {} runs {:?}",
                prefill.redacted_url(),
                prefill_endpoint.transfer,
                decode.redacted_url(),
                decode_endpoint.transfer
            )));
        }
        if decode_endpoint.transfer == MoriIoTransfer::Write {
            if let Some(reason) = moriio_write_target_error(&prefill_endpoint, &decode_endpoint) {
                return Err(misconfigured(reason));
            }
        }
        if let Some(reason) = moriio_dp_mismatch_error(&prefill_endpoint, &decode_endpoint) {
            return Err(misconfigured(reason));
        }
        Ok((prefill_endpoint, decode_endpoint))
    }

    /// The data-parallel rank both sides of the next request on a MoRI-IO
    /// pair go to, if its engines run more than one.
    fn moriio_dp_rank(&self, decode: &MoriIoEndpoint) -> Option<usize> {
        (decode.dp_size > 1)
            .then(|| self.moriio_dp_turn.fetch_add(1, Ordering::Relaxed) % decode.dp_size)
    }

    /// Requests one MoRI-IO handoff cannot serve, refused before either side
    /// is contacted.
    fn moriio_refusal(
        context: &PDRequestContext<'_>,
        headers: Option<&HeaderMap>,
        body: &RawBody<'_>,
    ) -> Option<Box<Response>> {
        if !matches!(context.route, "/v1/chat/completions" | "/v1/completions") {
            return Some(Box::new(error::not_implemented(
                "moriio_route_unsupported",
                format!(
                    "MoRI-IO PD serves /v1/chat/completions and /v1/completions, not {}",
                    context.route
                ),
            )));
        }
        // Every n>1 child or batched prompt would claim the one prefill's KV,
        // and beam search builds sampling params without the handoff.
        let is_true = |key: &str| {
            body.get(key)
                .is_some_and(|v| serde_json::from_str::<bool>(v.get()).unwrap_or(false))
        };
        let embeds_batch = body
            .get("prompt_embeds")
            .and_then(|v| serde_json::from_str::<Vec<serde::de::IgnoredAny>>(v.get()).ok())
            .is_some_and(|embeds| embeds.len() > 1);
        if Self::sampling_n(body) > 1
            || context.batch_size.is_some_and(|n| n > 1)
            || embeds_batch
            || is_true("use_beam_search")
        {
            return Some(Box::new(error::bad_request(
                "moriio_fanout_unsupported",
                "n>1, batched prompts and beam search cannot share one MoRI-IO KV handoff",
            )));
        }
        // The connector prefers peer addresses parsed from the request id,
        // which vLLM takes from X-Request-Id or else the body's request_id.
        let header_ids = headers.into_iter().flat_map(|h| {
            h.get_all("x-request-id")
                .iter()
                .filter_map(|v| v.to_str().ok())
        });
        let body_id = body
            .get("request_id")
            .and_then(|v| serde_json::from_str::<String>(v.get()).ok());
        if header_ids
            .chain(body_id.as_deref())
            .any(carries_moriio_peer_markers)
        {
            return Some(Box::new(error::bad_request(
                "moriio_request_id_reserved",
                "a request id must not contain MoRI-IO peer-address markers",
            )));
        }
        None
    }

    /// vLLM PD over HTTP: send the tagged prefill side, wait for it, harvest
    /// (or synthesize) the KV handoff params, then dispatch the decode side
    /// carrying them. Mirrors the gRPC pipeline's `execute_sequential_pd`.
    ///
    /// `again` asks the pair's decode again once the prefill has answered
    /// ([`AskAgain`]): the decode side goes to the decode that answer names.
    /// Where the gateway's controller is asked, the dispatch waits for its
    /// answer there, `--grand-central-answer-wait-ms` at most. `None` where
    /// the decode the selection named stands whatever happens meanwhile.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors execute_dual_dispatch_internal's dispatch surface"
    )]
    async fn execute_sequential_dispatch_internal(
        &self,
        headers: Option<&HeaderMap>,
        side_bodies: (Bytes, Bytes),
        decode_facts: DecodeSideFacts,
        mode: KvConnectorMode,
        transfer_id: Option<String>,
        dp_rank: Option<usize>,
        context: PDRequestContext<'_>,
        prefill: Arc<dyn Worker>,
        guards: PdLoadGuards,
        ledger: &AttemptLedger,
        again: Option<AskAgain<'_>>,
    ) -> Response {
        let PdSetup {
            prefill_body,
            decode_body,
            prefill_ahead,
            decode,
            headers_with_trace,
            runtime,
        } = PdSetup::new(headers, side_bodies, guards, prefill.as_ref());
        let headers = Some(&*headers_with_trace);

        // The KV handoff is single-consumer, so an n>1 fan-out cannot use it —
        // and without the handoff a prefill side is pure wasted GPU work plus
        // serial latency. Skip prefill entirely and let decode own the prompt.
        let relay = decode_facts.relay;
        Metrics::record_pd_kv_connector_mode(mode.metrics_label());

        let dispatch_start = Instant::now();
        // The count a pair placed in its controller's stead owes its first
        // leg: the prefill's send makes it, or the decode's where no prefill
        // goes out.
        let mut decode_count = CountAtSend::default();
        let harvested = if relay {
            events::RequestPDSentEvent {
                prefill_url: prefill.redacted_url(),
                decode_url: decode.worker().redacted_url(),
            }
            .emit();

            // Each side's request names the rank its connector holds the
            // pair to and, where the connector names none, the rank of the
            // side's own worker object: an engine registered rank by rank is
            // sent the rank of the row that was picked.
            let prefill_request = self.build_post_with_headers(
                prefill.as_ref(),
                context.route,
                prefill_body,
                headers,
                dp_rank.or_else(|| prefill.dp_rank()),
            );
            // The prefill goes out here: its send is said.
            let (prefill_guard, count) = prefill_ahead.sent();
            let prefill_bytes = match Self::prefill_side_bytes(
                ledger,
                prefill.as_ref(),
                (prefill_request, count),
                self.max_payload_size,
            )
            .await
            {
                Ok(bytes) => bytes,
                Err(refusal) => {
                    // The prefill is told its refusal here, where its load
                    // stands: the status the client is answered with, the
                    // worker's own where the worker answered.
                    prefill_guard
                        .end()
                        .report(refusal.status().as_u16(), || worker_answered(&refusal));
                    return refusal;
                }
            };
            Metrics::record_pd_prefill_duration(
                metrics_labels::BACKEND_PD,
                context.model_id,
                runtime,
                dispatch_start.elapsed(),
            );

            // Harvest the handoff params the prefill engine returned (NIXL and
            // opportunistic passthrough; Mooncake returns nothing and is minted).
            let harvested = Self::harvest_kv_transfer_params(&prefill_bytes);
            // The Prefill phase is over: the prefill is told its good answer
            // through its load, and the load is released. The read keeps the
            // body and no status, so the answer is told as the worker's 200.
            prefill_guard.end().report(StatusCode::OK.as_u16(), || true);
            drop(prefill_guard);
            harvested
        } else {
            debug!(
                "vLLM PD over HTTP: n>1 fan-out cannot consume a KV handoff; \
                 dispatching to decode only"
            );
            // No prefill goes out: its load is let go as it was acquired,
            // unsent, and Grand Central hears the prefill's side released.
            let mut prefill_ahead = prefill_ahead;
            decode_count = prefill_ahead.take_count();
            drop(prefill_ahead);
            None
        };
        if mode == KvConnectorMode::MoriIo {
            let checked = match (&harvested, transfer_id.as_deref()) {
                (Some(handoff), Some(id)) => validate_moriio_handoff(handoff, id, dp_rank),
                _ => Err("prefill returned no kv_transfer_params".to_string()),
            };
            if let Err(reason) = checked {
                Metrics::record_pd_kv_transfer_failure();
                error!(
                    "vLLM PD (MoRI-IO) over HTTP: {reason}; not dispatching a decode side \
                     that would run without its KV"
                );
                return error::bad_gateway(
                    "moriio_handoff_invalid",
                    "MoRI-IO prefill returned no usable KV handoff",
                );
            }
        }
        let decode_params = match (&mode, harvested) {
            // Modern Mooncake: synthesized params under the minted transfer_id
            (
                KvConnectorMode::Mooncake {
                    host,
                    port,
                    engine_id: Some(engine_id),
                },
                _,
            ) if relay && transfer_id.is_some() => {
                let id = transfer_id.as_deref().unwrap_or_default();
                RawValue::from_string(mooncake_decode_params(id, engine_id, host, *port)).ok()
            }
            // No engine id to mint under. A fan-out to a discovered pair is not
            // this case: it falls through, and the debug line above names it.
            (
                KvConnectorMode::Mooncake {
                    engine_id: None, ..
                },
                _,
            ) => {
                // Legacy typed host/port injection is a sidecar-proto shape
                // with no HTTP equivalent; decode recomputes the prompt.
                warn!(
                    "vLLM PD over HTTP: Mooncake without a discovered kv_engine_id \
                     cannot be minted for; decode recomputes the prompt locally"
                );
                None
            }
            (
                KvConnectorMode::Nixl
                | KvConnectorMode::MoriIo
                | KvConnectorMode::Store
                | KvConnectorMode::Passthrough,
                Some(params),
            ) if relay => Some(params),
            (KvConnectorMode::Nixl, None) if relay => {
                Metrics::record_pd_kv_transfer_failure();
                warn!(
                    "vLLM PD (NIXL) over HTTP: prefill returned no kv_transfer_params; \
                     decode recomputes the prompt locally"
                );
                None
            }
            _ => None,
        };
        // The decode side goes out as serialized unless the handoff params are
        // added.
        let decode_body = match Self::decode_side_with_params(
            decode_body,
            decode_params,
            decode_facts.holds_kv_params,
        ) {
            Ok(body) => body,
            Err(e) => return Self::handle_serialization_error(e),
        };

        // The prefill has answered: the pair's decode is asked again, and the
        // decode side is built for the decode that answer names. A fan-out
        // sent no prefill, so nothing has changed that an ask would read.
        let decode = match again {
            Some(AskAgain::Here(ask)) if relay => decode.again(ask),
            // The controller's answer is placed where it arrives: nothing
            // is awaited between the two halves but that answer.
            Some(AskAgain::Controller(ask, place)) if relay => match decode.asked(ask) {
                Some(wait) => {
                    let answer = wait.await;
                    decode.placed(place, answer)
                }
                None => decode,
            },
            _ => decode,
        };
        // The decode's rank is read here, behind the ask: a decode that
        // moved is sent the rank of the row it moved to.
        let decode_request = self.build_post_with_headers(
            decode.worker(),
            context.route,
            decode_body,
            headers,
            dp_rank.or_else(|| decode.worker().dp_rank()),
        );
        // The decode side goes out here, behind its prefill's answer: its
        // send is said.
        let (decode, decode_guard) = decode.sent();
        decode_count.count();
        let decode_response = match send_with_stale_conn_retry(decode_request).await {
            Ok(response) => response,
            Err(e) => {
                return Self::decode_transport_failed(ledger, decode.as_ref(), &decode_guard, &e);
            }
        };

        self.forward_decode_head(
            decode_response,
            &context,
            decode,
            decode_guard,
            runtime,
            dispatch_start,
            ledger,
        )
        .await
    }

    /// vLLM MoRI-IO WRITE over HTTP: send both sides at once, so the decode
    /// engine allocates its blocks while the prefill engine computes and pushes
    /// the KV layer by layer. The first side to fail, by transport error or
    /// error status, ends the request, and dropping the other one makes its
    /// engine abort it. The decode response is forwarded only after the prefill
    /// has returned a valid handoff naming the side channel the decode side was
    /// sent to notify, since otherwise that decode would wait for a push that
    /// never comes.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors execute_sequential_dispatch_internal"
    )]
    async fn execute_moriio_concurrent_write(
        &self,
        headers: Option<&HeaderMap>,
        side_bodies: (Bytes, Bytes),
        transfer_id: Option<String>,
        dp_rank: Option<usize>,
        prefill_endpoint: &MoriIoEndpoint,
        context: PDRequestContext<'_>,
        prefill: Arc<dyn Worker>,
        guards: PdLoadGuards,
        ledger: &AttemptLedger,
    ) -> Response {
        let PdSetup {
            prefill_body,
            decode_body,
            prefill_ahead,
            decode,
            headers_with_trace,
            runtime,
        } = PdSetup::new(headers, side_bodies, guards, prefill.as_ref());
        let headers = Some(&*headers_with_trace);
        Metrics::record_pd_kv_connector_mode(KvConnectorMode::MoriIo.metrics_label());
        events::RequestPDSentEvent {
            prefill_url: prefill.redacted_url(),
            decode_url: decode.worker().redacted_url(),
        }
        .emit();

        let dispatch_start = Instant::now();
        let prefill_request = self.build_post_with_headers(
            prefill.as_ref(),
            context.route,
            prefill_body,
            headers,
            dp_rank,
        );
        let decode_request = self.build_post_with_headers(
            decode.worker(),
            context.route,
            decode_body,
            headers,
            dp_rank,
        );
        // Both sides go out here, one beside the other: each side's send is
        // said.
        let (prefill_guard, mut count) = prefill_ahead.sent();
        let decode_count = count.share();
        let prefill_side = Self::prefill_side_bytes(
            ledger,
            prefill.as_ref(),
            (prefill_request, count),
            self.max_payload_size,
        );
        let (decode, decode_guard) = decode.sent();
        // Either side may go out first: the first makes the count.
        let decode_side = async move {
            decode_count.count();
            send_with_stale_conn_retry(decode_request).await
        };
        tokio::pin!(decode_side);

        let mut decode_head = None;
        // Leaving this block drops the prefill side, unless it has finished.
        let first = {
            tokio::pin!(prefill_side);
            loop {
                tokio::select! {
                    outcome = &mut prefill_side => break Ok(outcome),
                    sent = &mut decode_side, if decode_head.is_none() => match sent {
                        Ok(response) if response.status().is_success() => {
                            decode_head = Some(response);
                        }
                        Ok(response) => break Err(response),
                        Err(e) => {
                            return Self::decode_transport_failed(
                                ledger,
                                decode.as_ref(),
                                &decode_guard,
                                &e,
                            );
                        }
                    },
                }
            }
        };

        let decode_response = match first {
            // A decode engine that refused the request takes no push.
            Err(refused) => refused,
            Ok(prefill_outcome) => {
                // The prefill finished: it is told its own answer here,
                // where its load stands, as the shape that sends one side
                // behind the other tells it.
                let prefill_bytes = match prefill_outcome {
                    Ok(bytes) => bytes,
                    Err(response) => {
                        prefill_guard
                            .end()
                            .report(response.status().as_u16(), || worker_answered(&response));
                        return response;
                    }
                };
                prefill_guard.end().report(StatusCode::OK.as_u16(), || true);
                drop(prefill_guard);
                Metrics::record_pd_prefill_duration(
                    metrics_labels::BACKEND_PD,
                    context.model_id,
                    runtime,
                    dispatch_start.elapsed(),
                );
                let checked = match (
                    Self::harvest_kv_transfer_params(&prefill_bytes),
                    transfer_id.as_deref(),
                ) {
                    (Some(handoff), Some(id)) => validate_moriio_handoff(&handoff, id, dp_rank)
                        .and_then(|()| {
                            moriio_side_channel_error(&handoff, prefill_endpoint)
                                .map_or(Ok(()), Err)
                        }),
                    _ => Err("prefill returned no kv_transfer_params".to_string()),
                };
                if let Err(reason) = checked {
                    Metrics::record_pd_kv_transfer_failure();
                    error!(
                        "vLLM PD (MoRI-IO) over HTTP: {reason}; aborting the decode side, \
                         which would wait for a push that never comes"
                    );
                    return error::bad_gateway(
                        "moriio_handoff_invalid",
                        "MoRI-IO prefill returned no usable KV handoff",
                    );
                }
                match decode_head {
                    Some(response) => response,
                    None => match decode_side.await {
                        Ok(response) => response,
                        Err(e) => {
                            return Self::decode_transport_failed(
                                ledger,
                                decode.as_ref(),
                                &decode_guard,
                                &e,
                            );
                        }
                    },
                }
            }
        };
        self.forward_decode_head(
            decode_response,
            &context,
            decode,
            decode_guard,
            runtime,
            dispatch_start,
            ledger,
        )
        .await
    }

    /// The prefill side of a sequential or concurrent-write dispatch: sent,
    /// refused on an error status, read whole and recorded on its worker. The
    /// error is the response the client is answered with.
    async fn prefill_side_bytes(
        ledger: &AttemptLedger,
        prefill: &dyn Worker,
        (request, count): (reqwest::RequestBuilder, CountAtSend),
        max_payload_size: usize,
    ) -> Result<Bytes, Response> {
        count.count();
        let response = match send_with_stale_conn_retry(request).await {
            Ok(response) => response,
            Err(e) => return Err(Self::prefill_transport_failed(ledger, prefill, &e)),
        };
        let status = response.status();
        if !status.is_success() {
            error!(
                "Prefill server returned error status prefill_url={} status={}",
                prefill.redacted_url(),
                status
            );
            Self::record_sequential_side(ledger, prefill, metrics_labels::WORKER_PREFILL, status);
            return Err(Self::side_refused(PdSide::Prefill, response, max_payload_size).await);
        }
        match read_body_capped(response.bytes_stream(), max_payload_size).await {
            Ok(bytes) => {
                Self::record_sequential_side(
                    ledger,
                    prefill,
                    metrics_labels::WORKER_PREFILL,
                    status,
                );
                Ok(bytes)
            }
            Err(BodyReadError::TooLarge) => {
                Self::record_sequential_side(
                    ledger,
                    prefill,
                    metrics_labels::WORKER_PREFILL,
                    StatusCode::BAD_GATEWAY,
                );
                Err(worker_body_too_large(max_payload_size, prefill.url()))
            }
            Err(BodyReadError::Transport(e)) => Err(Self::prefill_read_failed(ledger, prefill, &e)),
        }
    }

    /// Per-side outcome accounting for the sequential path: a side that was
    /// never contacted must not feed the other worker's circuit breaker.
    fn record_sequential_side(
        ledger: &AttemptLedger,
        worker: &dyn Worker,
        role: &'static str,
        status: StatusCode,
    ) {
        ledger.record_outcome(worker, status.as_u16());
        if status.is_server_error() {
            Metrics::record_worker_error(
                role,
                metrics_labels::CONNECTION_HTTP,
                error_type_from_status(status),
            );
        }
    }

    /// Forward a successful decode response to the client, streaming or not,
    /// merging prefill logprobs when requested. Shared by the parallel and
    /// sequential PD dispatch paths.
    /// `outcome_ledger` records an unstreamed answer's status on the decode
    /// worker here when the caller does not record the attempt itself.
    async fn forward_decode_body(
        &self,
        decode_response: reqwest::Response,
        context: &PDRequestContext<'_>,
        decode: Arc<dyn Worker>,
        decode_guard: WorkerLoadGuard,
        prefill_body: Option<Bytes>,
        outcome_ledger: Option<&AttemptLedger>,
    ) -> Response {
        let status = decode_response.status();
        if context.is_stream {
            // Streaming response
            let prefill_logprobs = if context.return_logprob {
                prefill_body
                    .as_ref()
                    .and_then(|body| serde_json::from_slice::<Value>(body).ok())
                    .and_then(|mut json| {
                        json.pointer_mut("/meta_info/input_token_logprobs")
                            .map(Value::take)
                    })
            } else {
                None
            };

            let mut response_headers =
                header_utils::preserve_response_headers(decode_response.headers());
            header_utils::insert_routed_worker_id(&mut response_headers, decode.redacted_url());

            self.create_streaming_response(
                decode_response.bytes_stream(),
                status,
                prefill_logprobs,
                context.return_logprob,
                RelaySource::decode_side(context.model_id, context.route, decode),
                Some(response_headers),
                decode_guard,
                context.keeps_frame,
            )
        } else {
            // Non-streaming response
            // Under a spec that limits tokens, the decode's whole body
            // states the answer's tokens on the decode's end, ahead of the
            // report below. A pair states them on that end alone, and no
            // cached part: the decode's answer counts the prefix it was
            // handed as cached. The route makes the reader's test first, on
            // the handle it holds for that report.
            let end = RequestEnd::of(&decode_guard);
            let stated = |decode_body: &[u8]| {
                let callers = self.policy_registry.callers();
                if status.is_success() && usage::end_takes(&end, callers) {
                    let (route, samples) = (context.route, Some(context.samples));
                    let cached = usage::CachedPart::NotRead;
                    usage::read_whole(route, decode_body, None, &end, callers, samples, cached);
                }
            };
            let mut response = if context.return_logprob {
                self.process_non_streaming_response(
                    decode_response,
                    decode.as_ref(),
                    status,
                    context.return_logprob,
                    prefill_body,
                    stated,
                )
                .await
            } else {
                // Direct passthrough when no logprobs needed
                let response_headers =
                    header_utils::preserve_response_headers(decode_response.headers());

                match read_body_capped(decode_response.bytes_stream(), self.max_payload_size).await
                {
                    Ok(decode_body) => {
                        stated(&decode_body);
                        let mut response = Response::new(Body::from(decode_body));
                        *response.status_mut() = status;
                        *response.headers_mut() = response_headers;
                        response
                    }
                    Err(BodyReadError::TooLarge) => {
                        let mut answer = worker_body_too_large(self.max_payload_size, decode.url());
                        answer.extensions_mut().insert(OwnFailure(PdSide::Decode));
                        answer
                    }
                    Err(BodyReadError::Transport(e)) if is_request_timeout(&e) => {
                        error!(
                            worker = Endpoint::redacted_str(decode.url()),
                            "Decode response timed out: {}",
                            cause(&e)
                        );
                        request_timeout_response(format!("Failed to read response: {}", cause(&e)))
                    }
                    Err(BodyReadError::Transport(e)) => {
                        error!(
                            worker = Endpoint::redacted_str(decode.url()),
                            "Failed to read decode response: {}",
                            cause(&e)
                        );
                        let mut answer = PdSide::Decode.answer(
                            SidePhase::Stream,
                            StatusCode::BAD_GATEWAY,
                            cause(&e),
                        );
                        answer.extensions_mut().insert(OwnFailure(PdSide::Decode));
                        answer
                    }
                }
            };

            // The decode worker is the one that produced the body the client
            // sees, on both the merged-logprob and passthrough paths.
            header_utils::insert_routed_worker_id(response.headers_mut(), decode.redacted_url());
            // The decode's answer read whole is told here for every shape,
            // through its guard, with the status the route records on its
            // worker. A status of 500 and over is the route's own, made of
            // a body it gave up. A body over the limit is the worker's
            // answer still, and one whose read failed is not.
            end.report(response.status().as_u16(), || worker_answered(&response));
            if let Some(ledger) = outcome_ledger {
                Self::record_sequential_side(
                    ledger,
                    decode.as_ref(),
                    metrics_labels::WORKER_DECODE,
                    response.status(),
                );
            }
            response
        }
    }

    /// Whether the body is read for the pair policies' sake: the registry's
    /// static answer for the two pair sides.
    fn policies_need_request_text(&self) -> bool {
        self.policy_registry.pair_needs_request_text()
    }

    /// The text the placement policies read from a count request, if they
    /// read any, with the request handed back by value: the route's local is
    /// moved here and back, never borrowed, so it keeps no slot in the task.
    fn count_tokens_routing_text(
        body: CountMessageTokensRequest,
        policies_need_text: bool,
    ) -> (Option<String>, CountMessageTokensRequest) {
        let text = policies_need_text.then(|| body.routing_text());
        (text, body)
    }

    /// The count request as the prefill worker receives it (its model the
    /// canonical one), serialized once a worker is selected and admitted, so
    /// a refusal for want of a worker or for the worker's overload serializes
    /// nothing and the request still does not ride in the route's task across
    /// the send.
    fn count_tokens_wire(
        mut body: CountMessageTokensRequest,
        canonical_model: Option<&str>,
    ) -> serde_json::Result<Bytes> {
        if let Some(canonical_model) = canonical_model {
            canonical_model.clone_into(&mut body.model);
        }
        serialize_json_sized(&body, None).map(Bytes::from)
    }

    /// Select a PD pair and take its load. With Prefill admission enabled
    /// the selection runs at the head of the admission queue. `stated`
    /// states what Grand Central alone reads of the request
    /// ([`placement::Stated`]): the pair placement makes that call where
    /// the engine decides and nowhere else. The call rides with the
    /// selection while it waits, for a pair the classic policies pick too:
    /// that is what a classic pair selection pays for it. `own_id` reads
    /// the body's own id. It is called once where an engine stands, ahead
    /// of the ask and of the admission, and the selection states that id
    /// to the engine in the inputs' place: to a controller's ask, to the
    /// placing of its answer and to the gateway's own engine. A classic
    /// selection makes no call and states the inputs as handed.
    async fn select_pd_pair_with_admission(
        &self,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        sticky_key: Option<&str>,
        stated: impl Fn() -> placement::Stated + Send + Sync,
        own_id: impl FnOnce() -> Option<String> + Send,
    ) -> Result<(PdPair, PdLoadGuards), Box<PdSelectionFailure>> {
        // Who decides the pair. A gateway under a controller asks it for
        // the pair here, ahead of the admission, and waits for the answer:
        // the admission selects under its lock and waits for nobody. The
        // route keeps its controller's side here until the answer is
        // placed.
        let own = placement::OwnPlacer(self.policy_registry.engine());
        let decider = own.decider(&self.policy_registry);
        // The id an engine is stated is the request's own, as the regular
        // router states it: the engine derives the request's key of it by
        // its document's rule. The inputs hold the key the route derived
        // of that id, which lost its suffixes once, stands only under the
        // sticky override and is shared by every request of one session.
        // The link takes one ask an id at a time, and reads a second ask
        // under an id as the first sent again. A classic selection reads
        // no id: this one test of the engine's presence is all it pays.
        let id;
        let inputs = if own.0.is_some() {
            id = own_id();
            PlacementInputs {
                rid: id.as_deref(),
                ..inputs
            }
        } else {
            inputs
        };
        // A pair an admission of the spec holds waits for its turn here,
        // whoever decides, and is asked again with its ticket: a controller
        // is asked at each round. The hold comes first: the prefill
        // admission asks the engine as the pair arrives, and a held pair
        // leaves it there, ahead of its queue. A pair that had its turn
        // takes its slot like any pair.
        let lends = own.0.is_some();
        let mut hold = placement::RequestHold::default();
        let ((prefill, decode), prefill_ahead) = loop {
            let inputs = PlacementInputs {
                hold: lends.then_some(&hold),
                ..inputs
            };
            let mut ran = placement::Runs::default();
            let ask = match &decider {
                placement::Decider::Controller(asking) => {
                    self.ask_pd_pair(asking, model_id, inputs.at_ask(&ran), stated())
                }
                placement::Decider::Here(_) => None,
            };
            let mut asked = match ask {
                Some(ask) => Some(ask.await),
                None => None,
            };
            let acquired = acquire_prefill(
                self.prefill_admission.as_deref(),
                sticky_key,
                |(prefill, _): &(Placed, Placed)| prefill,
                // The controller's answer is placed once, by the selection's
                // first call, which takes it out of its slot: the admission
                // makes that call as the pair arrives, so a controller's
                // refusal is the pair's answer there, ahead of any queue. A
                // selection asked again behind a wait for a slot finds the
                // slot empty and is the gateway's own: it says that it asks
                // again.
                |capacity| {
                    let inputs = inputs.at_run(&mut ran);
                    self.select_pd_pair(model_id, inputs, capacity, &stated, asked.take())
                },
                // The prefill's worker goes on behind its load, and what its
                // answer owes its send goes with that load.
                |(prefill, decode)| {
                    let (prefill, unsent, count) = prefill.unsent();
                    ((prefill, decode), unsent, count)
                },
            )
            .await;
            let Some(turn) = placement::turn(hold, &self.policy_registry) else {
                break acquired.map_err(|error| Box::new(PdSelectionFailure::from(error)))?;
            };
            drop(acquired);
            hold = turn
                .await
                .map_err(|refusal| Box::new(PdSelectionFailure::Refused(refusal)))?;
        };
        // Each side's load is held ahead of its send: a dispatch shape says
        // the send where that side goes out, and what a side's answer owes
        // its send stays with its load until then.
        let pair = (prefill, Arc::clone(decode.worker()));
        let guards = PdLoadGuards {
            prefill: prefill_ahead,
            decode: DecodeAhead::new(decode, sticky_key),
        };
        Ok((pair, guards))
    }

    /// A pair's decode asked again behind its prefill's answer: this route's
    /// one call of the placement's ask ([`placement::decode_again`]), over
    /// this router's registries, with no wire pinned and no test around it.
    /// `pairs` reads the pair index again. It is handed as a call, so that
    /// a pair the classic policies picked, which has nothing to ask, reads
    /// nothing: the placement makes the call for an answer of Grand
    /// Central alone. This route claims no room at a decode's admission
    /// gate, and says so.
    fn decode_again(
        &self,
        model_id: &str,
        pairs: placement::PairsAgain<'_>,
        inputs: PlacementInputs<'_>,
        first: &Placed,
        ahead: WorkerLoadGuard,
    ) -> (Option<Placed>, WorkerLoadGuard) {
        placement::decode_again(
            &self.worker_registry,
            &self.policy_registry,
            model_id,
            pairs,
            None,
            inputs,
            first,
            ahead,
            false,
        )
    }

    /// A pair's decode call as this route states it
    /// ([`placement::DecodeCall`]): over this router's registries, with no
    /// wire pinned, as its call of the engine's own is
    /// ([`Self::decode_again`]). `pairs` reads the pair index again, for a
    /// decode that is owed the call alone.
    fn decode_call<'a>(
        &'a self,
        model_id: &'a str,
        pairs: placement::PairsAgain<'a>,
        inputs: PlacementInputs<'a>,
    ) -> placement::DecodeCall<'a> {
        placement::DecodeCall {
            registry: &self.worker_registry,
            policies: &self.policy_registry,
            model_id,
            pairs,
            wire: None,
            inputs,
        }
    }

    /// Ask for the decode after the prefill answers. The wait borrows `asking`.
    ///
    /// The frame's id is `own_id`, the body's own, as the pair's ask states
    /// it ([`Self::select_pd_pair_with_admission`]). The attempt's inputs
    /// state the same id, and this half states it whatever a call's inputs
    /// hold: the link takes one ask an id at a time. Under a key that every
    /// request of one session shares, the calls of two such requests would
    /// meet there, and the second would not leave.
    fn ask_decode_again<'k>(
        asking: &'k placement::Asking,
        call: placement::DecodeCall<'_>,
        own_id: Option<&str>,
        first: &Placed,
    ) -> Option<placement::AskDecode<'k>> {
        let inputs = PlacementInputs {
            rid: own_id,
            ..call.inputs
        };
        let call = placement::DecodeCall { inputs, ..call };
        asking.ask_decode(call, first, Default::default())
    }

    /// The pair index `model_id` routes within. Shared HTTP-transport
    /// projections: this router proxies plain HTTP to the selected worker's
    /// URL, so a gRPC or ZMQ worker must never be selectable. Both pools
    /// derive from ONE snapshot's pair index: separate lookups could straddle
    /// a concurrent membership change and pair workers that never coexisted.
    fn pd_pairs(&self, model_id: &str) -> Arc<PdPairIndex> {
        let is_unknown_model = model_id == UNKNOWN_MODEL_ID;
        let mode = self.policy_registry.pd_pairing_mode();
        let by_model = self
            .worker_registry
            .model_routing_snapshot(model_id)
            .map(|snapshot| snapshot.pd_pairs(PdWire::Http, mode));
        match by_model {
            // A named model routes within its own entry. The wildcard's
            // literal "unknown" entry wins while it can pair at all; when it
            // cannot (a pool empty, or no compatible pair) both pools widen
            // together to the global snapshot, a superset of the entry. This
            // widening is all-or-nothing per index, unlike the old per-pool
            // widening, so the two pools always come from one snapshot.
            Some(index) if !is_unknown_model || index.can_pair() => index,
            _ if is_unknown_model => self
                .worker_registry
                .get_routing_snapshot(UNKNOWN_MODEL_ID)
                .pd_pairs(PdWire::Http, mode),
            _ => Arc::new(PdPairIndex::empty(PdWire::Http)),
        }
    }

    /// Asks the controller this gateway is under for the pair: the first
    /// half of the pair's placement ([`placement::Asking::ask_pair`]), over
    /// this router's registries and the pair index as it stands now, with
    /// no wire pinned. The route reads who decides the pair first
    /// ([`placement::OwnPlacer::decider`]): a classic gateway reads one
    /// cell there, and an engine under no controller two. Neither reads a
    /// pair index or states its request here. Out of line and cold: a
    /// gateway under no controller holds none of it. `asking` is the
    /// gateway's side of its controller, which the route keeps: the ask
    /// borrows it.
    #[cold]
    #[inline(never)]
    fn ask_pd_pair<'k>(
        &self,
        asking: &'k placement::Asking,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        stated: placement::Stated,
    ) -> Option<placement::AskPair<'k>> {
        let pairs = self.pd_pairs(model_id);
        asking.ask_pair(
            &self.worker_registry,
            &self.policy_registry,
            model_id,
            &pairs,
            None,
            inputs,
            stated,
            None::<placement::NoEncode>,
        )
    }

    /// Selects the pair over the pair index as it stands now, with no wire
    /// pinned ([`placement::select_pair`]). `answer` is the controller's
    /// answer where this call holds one: the admission's first selection of
    /// a pair its controller was asked for. Every other call hands `None`,
    /// and the gateway decides the pair by itself.
    fn select_pd_pair(
        &self,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        prefill_capacity: Option<&PrefillSelectionContext<'_>>,
        stated: impl FnOnce() -> placement::Stated,
        answer: Option<placement::AskedPair<'_>>,
    ) -> Result<(Placed, Placed), Box<PairFailure>> {
        debug!("Selecting PD pair: model_id={:?}", model_id);
        let pairs = self.pd_pairs(model_id);
        let pair = placement::select_pair(
            &self.worker_registry,
            &self.policy_registry,
            model_id,
            &pairs,
            None,
            prefill_capacity,
            inputs,
            stated,
            answer,
        )?;

        Ok((pair.prefill, pair.decode))
    }

    /// Map a role's placement verdict to this router's selection failure,
    /// keeping the operator-facing messages the roles always produced.
    fn pair_failure(failure: PairFailure) -> PdSelectionFailure {
        let role = match failure.role {
            WorkerRole::Prefill => "prefill",
            WorkerRole::Decode => "decode",
            WorkerRole::Single => "worker",
        };
        let unavailable =
            || format!("No available {role} workers (all circuits open or unhealthy)");
        match failure.verdict {
            PlacementFailure::AllOverloaded(shed) => PdSelectionFailure::Shed(shed),
            PlacementFailure::NoPlanBound(refusal) => PdSelectionFailure::NoPlanBound(refusal),
            PlacementFailure::DecisionFailed(refusal) => {
                PdSelectionFailure::DecisionFailed(refusal)
            }
            PlacementFailure::Refused(refusal) => PdSelectionFailure::Refused(refusal),
            PlacementFailure::NoCandidates => PdSelectionFailure::Unavailable(format!(
                "No {role} workers available. Please check if {role} servers are configured and healthy."
            )),
            PlacementFailure::Unavailable => PdSelectionFailure::Unavailable(unavailable()),
            // The role's sentence stays the client's, and the line names
            // the engine's word, with the side the answer is for.
            PlacementFailure::ShedUnder(name) => {
                let side = (failure.role != WorkerRole::Single).then_some(role);
                PdSelectionFailure::ShedUnder(unavailable(), placement::shed_under(name, side))
            }
            // Under Grand Central the name is the engine's, and a decline
            // that names no side is the pair's whole.
            PlacementFailure::PolicyDeclined(policy) => {
                PdSelectionFailure::Unavailable(match failure.role {
                    WorkerRole::Single => format!("Policy {policy} failed to select a pair"),
                    WorkerRole::Prefill | WorkerRole::Decode => {
                        format!("Policy {policy} failed to select a {role} worker")
                    }
                })
            }
            // Admission turns this verdict into a wait before it gets here.
            PlacementFailure::PrefillAtCapacity => PdSelectionFailure::Unavailable(format!(
                "No {role} workers below their Prefill admission limit"
            )),
            PlacementFailure::NoCompatiblePair {
                prefill,
                decode,
                mismatches,
            } => PdSelectionFailure::Incompatible(format!(
                "No prefill/decode pair shares a KV transfer protocol (mismatch on \
                 {mismatches:?}; prefill: {prefill:?}, decode: {decode:?})"
            )),
        }
    }

    /// The client's streaming response, read from the decode side's body. A
    /// body the decode worker ends with an error after a successful head is
    /// accounted to `source` and, when the head was SSE, ended with the typed
    /// error event, as the regular relay ends one. `keeps_frame` says that
    /// the attempt asked the decode for the stream's usage frame: the relay
    /// then keeps that frame from the client.
    #[expect(clippy::too_many_arguments)]
    fn create_streaming_response(
        &self,
        stream: impl futures_util::Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
        status: StatusCode,
        prefill_logprobs: Option<Value>,
        return_logprob: bool,
        source: RelaySource,
        headers: Option<HeaderMap>,
        decode_guard: WorkerLoadGuard,
        keeps_frame: bool,
    ) -> Response {
        // The same rule as the regular relay: a successful stream with no
        // content type is relayed as SSE. Read from the decode side's own
        // headers, before the response's content type is set below.
        let upstream_sse = match headers
            .as_ref()
            .and_then(|headers| headers.get(CONTENT_TYPE))
            .and_then(|value| value.to_str().ok())
        {
            Some(content_type) => names_event_stream(content_type),
            None => status.is_success(),
        };
        let mut response_headers = headers.unwrap_or_default();
        response_headers.insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));

        let hook = Self::decode_chunk_hook(prefill_logprobs, return_logprob);
        // The relay tells the decode's end through the handle of its guard,
        // asked here ahead of the guard's move. Under a spec that limits
        // tokens the stream is scanned for that end's tokens, and for no
        // cached part: the decode's stream counts the prefix it was handed
        // as cached. The route makes the reader's test first, on the handle
        // it just made. A stream whose usage frame the attempt asked for is
        // scanned too.
        let end = RequestEnd::of(&decode_guard);
        let callers = self.policy_registry.callers();
        let usage = (keeps_frame || usage::end_takes(&end, callers))
            .then(|| {
                let (route, cached) = (source.route(), usage::CachedPart::NotRead);
                usage::StreamUsageObserver::for_stream(
                    None,
                    route,
                    &end,
                    callers,
                    cached,
                    keeps_frame,
                )
            })
            .flatten();
        relay_streaming_body(
            stream,
            Relay {
                status,
                upstream_sse,
                source,
                end,
                guard: decode_guard,
                headers: response_headers,
                mode: ChunkMode::Hook(hook),
                usage,
            },
        )
    }

    /// Build a non-streaming PD response with `Content-Type: application/json`.
    ///
    /// Axum's `(StatusCode, Bytes).into_response()` defaults to
    /// `application/octet-stream`, which breaks OpenAI-style JSON clients.
    fn non_stream_pd_json_response(status: StatusCode, body: Bytes) -> Response {
        let mut response = Response::new(Body::from(body));
        *response.status_mut() = status;
        response
            .headers_mut()
            .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        response
    }

    // Helper to process non-streaming decode response with logprob merging.
    // `stated` is handed the decode's whole body once it is read: its route
    // reads the answer's usage there, ahead of any merge.
    async fn process_non_streaming_response(
        &self,
        res: reqwest::Response,
        decode: &dyn Worker,
        status: StatusCode,
        return_logprob: bool,
        prefill_body: Option<Bytes>,
        stated: impl FnOnce(&[u8]),
    ) -> Response {
        let response = read_body_capped(res.bytes_stream(), self.max_payload_size).await;
        let decode_body = match response {
            Ok(decode_body) => decode_body,
            Err(BodyReadError::TooLarge) => {
                let mut answer = worker_body_too_large(self.max_payload_size, decode.url());
                answer.extensions_mut().insert(OwnFailure(PdSide::Decode));
                return answer;
            }
            Err(BodyReadError::Transport(e)) if is_request_timeout(&e) => {
                error!(
                    worker = Endpoint::redacted_str(decode.url()),
                    "Decode response timed out: {}",
                    cause(&e)
                );
                return request_timeout_response(format!("Failed to read response: {}", cause(&e)));
            }
            Err(BodyReadError::Transport(e)) => {
                error!(
                    worker = Endpoint::redacted_str(decode.url()),
                    "Failed to read decode response: {}",
                    cause(&e)
                );
                let mut answer =
                    PdSide::Decode.answer(SidePhase::Stream, StatusCode::BAD_GATEWAY, cause(&e));
                answer.extensions_mut().insert(OwnFailure(PdSide::Decode));
                return answer;
            }
        };
        stated(&decode_body);

        if !return_logprob {
            return Self::non_stream_pd_json_response(status, decode_body);
        }

        let Some(prefill_body) = prefill_body else {
            return Self::non_stream_pd_json_response(status, decode_body);
        };

        // Merge logprobs from prefill and decode
        let (Ok(mut prefill_json), Ok(mut decode_json)) = (
            serde_json::from_slice::<Value>(&prefill_body),
            serde_json::from_slice::<Value>(&decode_body),
        ) else {
            warn!("Failed to parse responses for logprob merging");
            return Self::non_stream_pd_json_response(status, decode_body);
        };

        Self::merge_logprobs_in_json(&mut prefill_json, &mut decode_json);

        // Return merged response; the two side bodies together bound the
        // merge, and the trim drops whatever the prefill side didn't add.
        match serialize_json_sized(&decode_json, Some(decode_body.len() + prefill_body.len())) {
            Ok(mut body) => {
                trim_serialization_slack(&mut body);
                Self::non_stream_pd_json_response(status, Bytes::from(body))
            }
            Err(e) => {
                error!("Failed to serialize merged response: {}", e);
                Self::non_stream_pd_json_response(status, decode_body)
            }
        }
    }

    // Helper to process prefill response and extract body if needed for logprobs
    async fn process_prefill_response(
        &self,
        prefill_response: reqwest::Response,
        prefill_url: &str,
        return_logprob: bool,
    ) -> Result<(StatusCode, Option<Bytes>), Response> {
        let prefill_status = prefill_response.status();

        if !prefill_status.is_success() {
            error!(
                "Prefill server returned error status prefill_url={} status={}",
                Endpoint::redacted_str(prefill_url),
                prefill_status
            );
            return Err(Self::side_refused(
                PdSide::Prefill,
                prefill_response,
                self.max_payload_size,
            )
            .await);
        }

        // What the body leaves on the prefill worker: its status, or the 502
        // of a body that was cut while it was only consumed.
        let mut consumed = prefill_status;
        // Read prefill body if needed for logprob merging
        let prefill_body = if return_logprob {
            match read_body_capped(prefill_response.bytes_stream(), self.max_payload_size).await {
                Ok(body) => Some(body),
                // This body is the prefill side's part of the answer: over
                // the limit it is the 502, as the handoff read answers it.
                Err(BodyReadError::TooLarge) => {
                    let mut answer = worker_body_too_large(self.max_payload_size, prefill_url);
                    answer.extensions_mut().insert(OwnFailure(PdSide::Prefill));
                    return Err(answer);
                }
                // The request's own timeout is not the worker cutting its body:
                // the request goes on to the decode read.
                Err(BodyReadError::Transport(e)) if is_request_timeout(&e) => {
                    warn!(
                        worker = Endpoint::redacted_str(prefill_url),
                        "Failed to read prefill response body for logprobs: {}",
                        cause(&e)
                    );
                    None
                }
                // Cut short it is that side's failure too, under the code
                // the handoff read answers a cut body with.
                Err(BodyReadError::Transport(e)) => {
                    error!(
                        worker = Endpoint::redacted_str(prefill_url),
                        "Failed to read prefill response body for logprobs: {}",
                        cause(&e)
                    );
                    let mut answer = PdSide::Prefill.answer(
                        SidePhase::Stream,
                        StatusCode::BAD_GATEWAY,
                        cause(&e),
                    );
                    answer.extensions_mut().insert(OwnFailure(PdSide::Prefill));
                    return Err(answer);
                }
            }
        } else {
            // For non-logprob requests, consume the response chunk by chunk
            // without storing it.
            debug!("Consuming prefill response body (non-logprob request)");
            let mut chunks = prefill_response.bytes_stream();
            loop {
                match chunks.next().await {
                    Some(Ok(_)) => {}
                    Some(Err(e)) => {
                        warn!(
                            worker = Endpoint::redacted_str(prefill_url),
                            "Error consuming prefill response: {}",
                            cause(&e)
                        );
                        consumed = StatusCode::BAD_GATEWAY;
                        break;
                    }
                    None => {
                        debug!("Prefill response consumed successfully");
                        break;
                    }
                }
            }
            None
        };

        Ok((consumed, prefill_body))
    }

    /// One side's POST: the body, the allow-listed caller headers, and the
    /// credential with the precedence every other upstream call has (the
    /// caller's `Authorization`, else the worker's configured key), so a worker
    /// behind a key-protected gateway, whose caller key ends at the
    /// middleware, still carries the key the worker requires; and the
    /// data-parallel rank the side goes to, where its caller names one (the
    /// rank a MoRI-IO pair is pinned to, or the side's own worker object's),
    /// set after the forwarded headers.
    #[expect(
        clippy::unused_self,
        reason = "method on PDRouter for consistent API; may use self.api_key in future"
    )]
    fn build_post_with_headers(
        &self,
        worker: &dyn Worker,
        route: &'static str,
        body: Bytes,
        headers: Option<&HeaderMap>,
        dp_rank: Option<usize>,
    ) -> reqwest::RequestBuilder {
        let endpoint_url = worker.endpoint_url(route);
        // Every side built here is sent; counted per side, on its worker.
        WorkerMetrics::record_worker_request(worker);
        let request = attach_sized_body(
            worker
                .http_client()
                .post(endpoint_url)
                .header(CONTENT_TYPE, HeaderValue::from_static("application/json")),
            body,
        );
        let request =
            header_utils::apply_forwarded_request_headers(request, headers, worker.api_key());
        match dp_rank {
            Some(rank) => request.header(DATA_PARALLEL_RANK_HEADER, rank.to_string()),
            None => request,
        }
    }

    // Helper to merge logprobs from prefill and decode responses
    // Neither side is cloned: the caller drops the prefill tree behind this
    // call, so its entries move into the merged array, list and all.
    fn merge_logprobs_in_json(prefill_json: &mut Value, decode_json: &mut Value) -> bool {
        if let (Some(prefill_meta), Some(decode_meta)) = (
            prefill_json.get_mut("meta_info"),
            decode_json.get_mut("meta_info"),
        ) {
            if let (Some(prefill_logprobs), Some(decode_logprobs)) = (
                prefill_meta.get_mut("input_token_logprobs"),
                decode_meta.get_mut("input_token_logprobs"),
            ) {
                if let Some(prefill_arr) = prefill_logprobs.as_array_mut() {
                    // Take ownership of decode array to avoid cloning it
                    let decode_arr = std::mem::take(decode_logprobs);
                    if let Value::Array(decode_vec) = decode_arr {
                        // The prefill list becomes the merged list and grows
                        // only where it lacks the room for the decode entries
                        let mut merged = std::mem::take(prefill_arr);
                        merged.reserve_exact(decode_vec.len());
                        merged.extend(decode_vec);
                        decode_meta["input_token_logprobs"] = Value::Array(merged);
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Line-anchored detection of the SSE `data: [DONE]` terminal event in a
    /// raw upstream chunk: a match must start at a line boundary and be
    /// immediately followed by a complete empty-line event delimiter within
    /// the same chunk. Payload text that merely contains those bytes never
    /// qualifies — real EOL bytes cannot occur inside a `data:` payload
    /// (JSON escapes them). Requiring the full delimiter also rejects
    /// multi-line events like `data: [DONE]\ndata: x\n\n`, whose joined data
    /// is not exactly `[DONE]`.
    ///
    /// `at_line_start` says whether `chunk` begins at a line boundary. A
    /// sentinel or delimiter split across chunks is never treated as
    /// terminal — every byte is still forwarded and the relay then ends via
    /// upstream EOF, so deferring is always safe while a false positive
    /// kills a live stream.
    fn chunk_contains_done_event(chunk: &[u8], at_line_start: bool) -> bool {
        const DONE_EVENT: &[u8] = b"data: [DONE]";
        // Length of the EOL sequence at `bytes[pos..]`: 2 for \r\n, 1 for a
        // bare \r or \n, 0 if none.
        fn eol_len_at(bytes: &[u8], pos: usize) -> usize {
            match bytes.get(pos) {
                Some(b'\r') => 1 + usize::from(bytes.get(pos + 1) == Some(&b'\n')),
                Some(b'\n') => 1,
                _ => 0,
            }
        }
        let mut from = 0;
        while let Some(pos) = memmem::find(&chunk[from..], DONE_EVENT) {
            let start = from + pos;
            let anchored = match start.checked_sub(1) {
                None => at_line_start,
                Some(prev) => chunk[prev] == b'\n' || chunk[prev] == b'\r',
            };
            if anchored {
                let line_end = start + DONE_EVENT.len();
                let eol1 = eol_len_at(chunk, line_end);
                if eol1 > 0 && eol_len_at(chunk, line_end + eol1) > 0 {
                    return true;
                }
            }
            from = start + 1;
        }
        false
    }

    /// One data frame of a streamed decode answer written again into `out`,
    /// the prefill side's logprobs ahead of its own. `prefill_entries` is the
    /// prefill side's array as it was serialized once, short of its closing
    /// bracket. A text long enough to be shared is left out of `out`: the
    /// offset in `out` where it belongs is returned. An error leaves `out` as
    /// it was.
    fn merge_streaming_logprobs(
        prefill_entries: Option<&[u8]>,
        decode_chunk: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<Option<usize>, ()> {
        // Skip non-data chunks
        let chunk_str = std::str::from_utf8(decode_chunk).map_err(|_| ())?;
        if !chunk_str.starts_with("data: ") {
            return Err(());
        }

        // Parse JSON from chunk. The `[DONE]` sentinel must be matched
        // exactly, not by substring: payloads that merely contain that text
        // still need their logprobs merged.
        let json_str = chunk_str.trim_start_matches("data: ").trim();
        if json_str == "[DONE]" {
            return Err(());
        }
        let decode_json: Value = serde_json::from_str(json_str).map_err(|_| ())?;

        let start = out.len();
        out.extend_from_slice(b"data: ");
        let written = match prefill_entries {
            Some(prefill_entries) => write_with_prefill_entries(
                out,
                &decode_json,
                &["meta_info", "input_token_logprobs"],
                prefill_entries,
            ),
            None => serde_json::to_writer(&mut *out, &decode_json).map(|()| None),
        };
        let Ok(shared_at) = written else {
            out.truncate(start);
            return Err(());
        };
        out.extend_from_slice(b"\n\n");
        Ok(shared_at)
    }
}

/// Writes `value` as `serde_json` writes it, the array under `path` excepted:
/// that one opens with `prefill_entries` (an array as serialized, short of its
/// closing bracket) and its own entries follow. A value under `path` that is
/// no array is written `null`. A `prefill_entries` of `SHARED_ENTRIES_FROM`
/// bytes or more is not copied: the offset in `out` where it belongs is
/// returned.
fn write_with_prefill_entries(
    out: &mut Vec<u8>,
    value: &Value,
    path: &[&str],
    prefill_entries: &[u8],
) -> serde_json::Result<Option<usize>> {
    let Some((key, rest)) = path.split_first() else {
        let Value::Array(decode_entries) = value else {
            out.extend_from_slice(b"null");
            return Ok(None);
        };
        let shared_at = if prefill_entries.len() < SHARED_ENTRIES_FROM {
            out.extend_from_slice(prefill_entries);
            None
        } else {
            Some(out.len())
        };
        for (at, entry) in decode_entries.iter().enumerate() {
            if at > 0 || prefill_entries.len() > 1 {
                out.push(b',');
            }
            serde_json::to_writer(&mut *out, entry)?;
        }
        out.push(b']');
        return Ok(shared_at);
    };
    let Value::Object(object) = value else {
        return serde_json::to_writer(out, value).map(|()| None);
    };
    out.push(b'{');
    let mut shared_at = None;
    for (at, (name, member)) in object.iter().enumerate() {
        if at > 0 {
            out.push(b',');
        }
        serde_json::to_writer(&mut *out, name)?;
        out.push(b':');
        if name == key {
            shared_at = write_with_prefill_entries(out, member, rest, prefill_entries)?;
        } else {
            serde_json::to_writer(&mut *out, member)?;
        }
    }
    out.push(b'}');
    Ok(shared_at)
}

impl PDRouter {
    /// The decode side's reading of its stream. With the prefill's
    /// log-probabilities to merge, each decode chunk is split into its frames
    /// (a frame cut across chunks waits for its delimiter) and every data
    /// frame is re-encoded with them merged in; without them, or when the
    /// request did not ask for log-probabilities, each chunk is read for the
    /// `[DONE]` sentinel alone, anchored at a line start when the previous
    /// chunk ended with an end of line. Either reading ends the relay at the
    /// sentinel.
    fn decode_chunk_hook(
        prefill_logprobs: Option<Value>,
        return_logprob: bool,
    ) -> Box<dyn ChunkHook> {
        match prefill_logprobs.filter(|_| return_logprob) {
            Some(prefill_logprobs) => Box::new(LogprobMerge::new(prefill_logprobs)),
            None => {
                let mut at_line_start = true;
                Box::new(move |chunk: Bytes| {
                    let is_done = Self::chunk_contains_done_event(&chunk, at_line_start);
                    if let Some(&last) = chunk.last() {
                        at_line_start = last == b'\n' || last == b'\r';
                    }
                    ChunkStep {
                        bytes: chunk,
                        rest: Vec::new(),
                        last: is_done,
                    }
                })
            }
        }
    }
}

/// A prefill text of this many bytes or more is shared between the frames of
/// a stream; a shorter one is copied into each frame.
const SHARED_ENTRIES_FROM: usize = 2 * 1024;

/// `out` cut at every offset of `at`, with `shared` between each two pieces:
/// the first piece, then what follows it in order. No byte is copied.
fn cut_around(out: Vec<u8>, at: &[usize], shared: &Bytes) -> (Bytes, Vec<Bytes>) {
    let out = Bytes::from(out);
    let Some((&first, later)) = at.split_first() else {
        return (out, Vec::new());
    };
    let mut rest = Vec::with_capacity(2 * at.len());
    let mut from = first;
    for &cut in later {
        rest.push(shared.clone());
        rest.push(out.slice(from..cut));
        from = cut;
    }
    rest.push(shared.clone());
    rest.push(out.slice(from..));
    (out.slice(..first), rest)
}

/// The decode side's reading of its stream when the request asked for
/// log-probabilities: each chunk split into frames, every data frame
/// re-encoded with the prefill's log-probabilities merged in, a frame cut
/// across chunks held until its delimiter arrives, and the relay ended at the
/// `[DONE]` sentinel. A frame that is not one data event passes as it came,
/// and so does a frame past the re-chunker's bound, with the rest of it.
struct LogprobMerge {
    /// The prefill side's array, serialized once and short of its closing
    /// bracket: every merged frame opens its own array with this text, a
    /// short one copied into the frame and a long one as this one buffer.
    /// `None` when the prefill side's value is no array: nothing is merged
    /// then.
    prefill_entries: Option<Bytes>,
    /// The bytes after the last frame delimiter: a frame still arriving.
    partial: Vec<u8>,
    /// The rest of a frame past the bound is still arriving: it passes as it
    /// came, and a sentinel in it counts only after a line break of its own.
    overflowed: bool,
}

impl LogprobMerge {
    fn new(prefill_logprobs: Value) -> Self {
        let prefill_entries = prefill_logprobs.as_array().and_then(|entries| {
            #[cfg(test)]
            tests::PREFILL_ENTRIES_SERIALIZED.with(|count| count.set(count.get() + entries.len()));
            let mut text = serde_json::to_vec(entries).ok()?;
            text.pop();
            Some(Bytes::from(text))
        });
        Self {
            prefill_entries,
            partial: Vec::new(),
            overflowed: false,
        }
    }
}

impl ChunkHook for LogprobMerge {
    fn step(&mut self, chunk: Bytes) -> ChunkStep {
        let mut out = Vec::with_capacity(chunk.len());
        // The offsets in `out` where the shared prefill text belongs.
        let mut shared_at = Vec::new();
        // A delimiter is up to four bytes long and may straddle the boundary.
        let mut from = self.partial.len().saturating_sub(3);
        self.partial.extend_from_slice(&chunk);
        let mut start = 0;
        let mut last = false;
        while let Some((end, delimiter)) = find_frame_end(&self.partial[start..], from) {
            let frame_end = start + end + delimiter;
            let frame = &self.partial[start..frame_end];
            start = frame_end;
            from = 0;
            if self.overflowed {
                // The rest of a frame past the bound continues a line already
                // begun: it passes as it came, and a sentinel in it counts
                // only after a line break of its own.
                self.overflowed = false;
                out.extend_from_slice(frame);
                if PDRouter::chunk_contains_done_event(frame, false) {
                    last = true;
                    break;
                }
                continue;
            }
            if PDRouter::chunk_contains_done_event(frame, true) {
                out.extend_from_slice(frame);
                last = true;
                break;
            }
            let prefill_entries = self.prefill_entries.as_deref();
            match PDRouter::merge_streaming_logprobs(prefill_entries, frame, &mut out) {
                Ok(Some(at)) => shared_at.push(at),
                Ok(None) => {}
                Err(()) => out.extend_from_slice(frame),
            }
        }
        if last {
            // The sentinel ends the relay: nothing after it is read.
            self.partial.clear();
        } else {
            self.partial.drain(..start);
            if self.partial.len() > MAX_FRAME_BYTES {
                // Past the bound a frame is no longer waited for: it passes as
                // it came, and so will its rest.
                out.append(&mut self.partial);
                self.overflowed = true;
            }
        }
        let (bytes, rest) = match &self.prefill_entries {
            Some(shared) => cut_around(out, &shared_at, shared),
            None => (Bytes::from(out), Vec::new()),
        };
        ChunkStep { bytes, rest, last }
    }

    /// A last frame cut short of its delimiter goes out as it came.
    fn finish(&mut self) -> Bytes {
        Bytes::from(std::mem::take(&mut self.partial))
    }
}

#[async_trait]
impl RouterTrait for PDRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn health_generate(&self, req: Request<Body>) -> Response {
        if let Some(scope) = scope_of_extensions(req.extensions()) {
            return pool_unsupported_mode(format!(
                "Prefill/decode routing is not supported for InferencePool {scope}"
            ));
        }
        // Note: This endpoint actually causes the model to generate tokens, so we only test one pair

        // Select a random worker pair using the policy
        let (prefill, decode) = match self.select_pd_pair(
            UNKNOWN_MODEL_ID,
            PlacementInputs::default(),
            None,
            placement::Stated::nothing,
            None,
        ) {
            Ok(pair) => pair,
            // A deep probe that generates gets the same answer routing does:
            // an all-vetoed fleet fails the probe, exactly as an all-circuit-
            // broken one already did.
            Err(failure) => match Self::pair_failure(*failure) {
                PdSelectionFailure::Shed(refusal)
                | PdSelectionFailure::NoPlanBound(refusal)
                | PdSelectionFailure::DecisionFailed(refusal)
                | PdSelectionFailure::Refused(refusal) => {
                    return refusal;
                }
                PdSelectionFailure::Incompatible(e) => {
                    return error::service_unavailable("no_compatible_pd_pair", e);
                }
                PdSelectionFailure::Unavailable(e) | PdSelectionFailure::ShedUnder(e, _) => {
                    return error::service_unavailable(
                        "no_healthy_worker_pair",
                        format!("No healthy worker pair available: {e}"),
                    );
                }
                // The probe does not go through admission.
                rejection @ (PdSelectionFailure::QueueFull | PdSelectionFailure::QueueTimeout) => {
                    return Self::handle_server_selection_error(rejection);
                }
            },
        };

        let prefill_url = prefill.endpoint_url("/health_generate");
        let (prefill_result, decode_result) = tokio::join!(
            prefill.http_client().get(&prefill_url).send(),
            decode
                .http_client()
                .get(decode.endpoint_url("/health_generate"))
                .send()
        );

        // Check results
        let mut errors = Vec::new();

        match prefill_result {
            Ok(res) if res.status().is_success() => {
                debug!(
                    "Health generate passed for prefill server: {}",
                    prefill.redacted_url()
                );
            }
            Ok(res) => {
                errors.push(format!(
                    "Prefill {} returned status {}",
                    prefill.redacted_url(),
                    res.status()
                ));
            }
            // The client's error names the request's address, its query
            // kept: the answer carries its cause without the address, and
            // the masked address beside it names the side.
            Err(e) => {
                errors.push(format!(
                    "Prefill {} error: {}",
                    prefill.redacted_url(),
                    cause(&e)
                ));
            }
        }

        match decode_result {
            Ok(res) if res.status().is_success() => {
                debug!(
                    "Health generate passed for decode server: {}",
                    decode.redacted_url()
                );
            }
            Ok(res) => {
                errors.push(format!(
                    "Decode {} returned status {}",
                    decode.redacted_url(),
                    res.status()
                ));
            }
            Err(e) => {
                errors.push(format!(
                    "Decode {} error: {}",
                    decode.redacted_url(),
                    cause(&e)
                ));
            }
        }

        if errors.is_empty() {
            (
                StatusCode::OK,
                format!(
                    "Health generate passed on selected pair: prefill={}, decode={}",
                    prefill.redacted_url(),
                    decode.redacted_url()
                ),
            )
                .into_response()
        } else {
            error::service_unavailable(
                "health_generate_failed",
                format!("Health generate failed: {errors:?}"),
            )
        }
    }

    async fn get_server_info(&self, req: Request<Body>) -> Response {
        if let Some(scope) = scope_of_extensions(req.extensions()) {
            return pool_unsupported_mode(format!(
                "Prefill/decode routing is not supported for InferencePool {scope}"
            ));
        }
        self.proxy_to_first_prefill_worker("get_server_info", None)
            .await
    }

    async fn get_model_info(&self, req: Request<Body>) -> Response {
        if let Some(scope) = scope_of_extensions(req.extensions()) {
            return pool_unsupported_mode(format!(
                "Prefill/decode routing is not supported for InferencePool {scope}"
            ));
        }
        // Extract headers first to avoid Send issues
        let headers = header_utils::copy_request_headers(&req);

        // Proxy to first prefill worker
        self.proxy_to_first_prefill_worker("get_model_info", Some(headers))
            .await
    }

    async fn route_generate(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: GenerateRequest,
        model_id: &str,
    ) -> Response {
        self.route_pd(headers, Some(tenant_meta), tenant_meta, body, model_id)
            .await
    }

    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: Arc<ChatCompletionRequest>,
        model_id: &str,
    ) -> Response {
        self.route_pd(
            headers,
            Some(tenant_meta),
            tenant_meta,
            super::chat_for_upstream(Arc::unwrap_or_clone(body)),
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
        if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            return pool_unsupported_mode(format!(
                "Prefill/decode routing is not supported for InferencePool {scope}"
            ));
        }
        if let Some(refused) = super::refuse_max_tokens_zero(body.max_tokens) {
            return refused;
        }
        self.route_pd(
            headers,
            Some(tenant_meta),
            tenant_meta,
            Arc::unwrap_or_clone(body),
            model_id,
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
        if let Some(scope) = scope_of_meta(Some(tenant_meta)) {
            return pool_unsupported_mode(format!(
                "Prefill/decode routing is not supported for InferencePool {scope}"
            ));
        }
        // Counting generates nothing, so it takes one prefill worker (which
        // holds the tokenizer and prompt template) and no KV handoff. It
        // charges no tenant, and states its caller to Grand Central all the
        // same, as the single router's count does.
        let canonical_model = self.worker_registry.resolve_model_alias(model_id);
        let model_id = canonical_model.as_deref().unwrap_or(model_id);
        // The request is never borrowed here: a borrowed local keeps its slot
        // in the task across the awaits that follow, a second copy of the
        // request per count. It is moved out for its routing text, moved back,
        // and serialized once a worker is selected and admitted. The routing
        // text, when a policy reads any, is owned by the selection's block and
        // dropped at its end, before the first await: neither its slot nor
        // its buffer rides in the task across the round trip.
        //
        // A count that an admission of the policy spec holds waits for its
        // turn here, as a typed request does on the single route, and is
        // asked again with its ticket. The wait keeps the request alone:
        // the ask's answer and the routing text are dropped ahead of it.
        let mut hold = placement::RequestHold::default();
        let (placed, body) = loop {
            let (request_text, kept) =
                Self::count_tokens_routing_text(body, self.policies_need_request_text());
            let selected = placement::select_single(
                &self.worker_registry,
                &self.policy_registry,
                model_id,
                RoutingPool::HttpPrefill,
                None,
                PlacementInputs {
                    text: request_text.as_deref(),
                    tokens: None,
                    headers,
                    rid_key: None,
                    rid: None,
                    cache_namespace: None,
                    candidate_filter: None,
                    tried: &[],
                    hold: Some(&hold),
                    asked_again: false,
                    missed: None,
                },
                placement::stating(
                    &self.policy_registry,
                    Some(tenant_meta),
                    placement::Stated::nothing,
                ),
            );
            if let Some(turn) = placement::turn(hold, &self.policy_registry) {
                drop((selected, request_text));
                (hold, body) = match turn.await {
                    Ok(hold) => (hold, kept),
                    Err(refusal) => return refusal,
                };
                continue;
            }
            let placed = match selected {
                Ok(placed) => placed,
                Err(miss) => {
                    // Counts judge no pool load. A classic miss needs no pool read.
                    let judged = if miss == SingleMiss::UNSAID {
                        None
                    } else {
                        let prefills = placement::candidates(
                            &self.worker_registry,
                            model_id,
                            RoutingPool::HttpPrefill,
                            None,
                        );
                        Some(placement::classify_miss(
                            miss,
                            prefills.as_slice(),
                            model_id,
                            false,
                        ))
                    };
                    return match judged {
                        Some(placement::MissVerdict::Other(
                            PlacementFailure::NoPlanBound(refusal)
                            | PlacementFailure::DecisionFailed(refusal)
                            | PlacementFailure::Refused(refusal),
                        )) => self.report_refusal(
                            "PDRouter::route_messages_count_tokens",
                            model_id,
                            refusal,
                        ),
                        _ => error::service_unavailable(
                            "no_prefill_servers",
                            "No available prefill servers to count tokens",
                        ),
                    };
                }
            };
            break (placed, kept);
        };
        let worker = placed.worker();

        if let Some(response) = overload::shed_if_worker_overloaded(
            worker.as_ref(),
            model_id,
            self.worker_registry.overload_shed_enabled(),
        ) {
            return response;
        }
        let body = match Self::count_tokens_wire(body, canonical_model.as_deref()) {
            Ok(bytes) => bytes,
            Err(e) => return Self::handle_serialization_error(e),
        };
        // This route keeps its answer to its end and tells the request's
        // outcome through it, beside each record on the worker.
        let _load_guard = placed.guard_keeping_end(self.policy_registry.sticky_header_key(headers));
        let request = header_utils::apply_forwarded_request_headers(
            attach_sized_body(
                worker
                    .http_client()
                    .post(worker.endpoint_url("/v1/messages/count_tokens"))
                    .header(CONTENT_TYPE, "application/json"),
                body,
            ),
            headers,
            worker.api_key(),
        );
        WorkerMetrics::record_worker_request(worker.as_ref());
        placed.take_count().count();
        let res = match send_with_stale_conn_retry(request).await {
            Ok(res) => res,
            Err(e) if is_request_timeout(&e) => {
                // The request's own timeout is a 504, as on every other
                // path, and the worker records it as such.
                error!(
                    worker = Endpoint::redacted_str(worker.url()),
                    endpoint = "/v1/messages/count_tokens",
                    "PD count-tokens request timed out: {}",
                    cause(&e)
                );
                worker.record_outcome(StatusCode::GATEWAY_TIMEOUT.as_u16());
                placed.ended(StatusCode::GATEWAY_TIMEOUT.as_u16(), || false);
                return request_timeout_response(format!("count-tokens timed out: {}", cause(&e)));
            }
            Err(e) => {
                // The worker's address belongs in the log, not in the
                // client's answer: it names the endpoint an operator reads.
                error!(
                    worker = Endpoint::redacted_str(worker.url()),
                    endpoint = "/v1/messages/count_tokens",
                    "PD count-tokens request failed below HTTP: {}",
                    cause(&e)
                );
                worker.record_outcome(StatusCode::BAD_GATEWAY.as_u16());
                placed.ended(StatusCode::BAD_GATEWAY.as_u16(), || false);
                return error::bad_gateway(
                    "prefill_count_tokens_failed",
                    format!("Prefill server error: {}", cause(&e)),
                );
            }
        };
        let status = res.status();
        let mut response_headers = header_utils::preserve_response_headers(res.headers());
        header_utils::insert_routed_worker_id(&mut response_headers, worker.redacted_url());
        placement::insert_issued_session(&mut response_headers, &placed);
        match read_body_capped(res.bytes_stream(), self.max_payload_size).await {
            Ok(bytes) => {
                worker.record_outcome(status.as_u16());
                placed.ended(status.as_u16(), || true);
                let mut response = Response::new(Body::from(bytes));
                *response.status_mut() = status;
                *response.headers_mut() = response_headers;
                response
            }
            Err(BodyReadError::TooLarge) => {
                worker.record_outcome(StatusCode::BAD_GATEWAY.as_u16());
                // The worker answered, and the route refused what it gave.
                placed.ended(StatusCode::BAD_GATEWAY.as_u16(), || true);
                worker_body_too_large(self.max_payload_size, worker.url())
            }
            Err(BodyReadError::Transport(e)) if is_request_timeout(&e) => {
                error!(
                    worker = Endpoint::redacted_str(worker.url()),
                    endpoint = "/v1/messages/count_tokens",
                    "PD count-tokens response timed out: {}",
                    cause(&e)
                );
                worker.record_outcome(StatusCode::GATEWAY_TIMEOUT.as_u16());
                placed.ended(StatusCode::GATEWAY_TIMEOUT.as_u16(), || false);
                request_timeout_response(format!("count-tokens timed out: {}", cause(&e)))
            }
            Err(BodyReadError::Transport(e)) => {
                error!(
                    worker = Endpoint::redacted_str(worker.url()),
                    endpoint = "/v1/messages/count_tokens",
                    "PD count-tokens response body could not be read: {}",
                    cause(&e)
                );
                worker.record_outcome(StatusCode::BAD_GATEWAY.as_u16());
                placed.ended(StatusCode::BAD_GATEWAY.as_u16(), || false);
                error::bad_gateway(
                    "prefill_count_tokens_failed",
                    format!("Failed to read prefill response: {}", cause(&e)),
                )
            }
        }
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
        self.route_pd_resolved(
            headers,
            Some(tenant_meta),
            tenant_meta,
            body,
            model_id,
            resolved_model,
        )
        .await
    }

    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: CompletionRequest,
        model_id: &str,
    ) -> Response {
        self.route_pd(headers, Some(tenant_meta), tenant_meta, body, model_id)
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
        // A rerank charges no tenant, and states its caller as every pair does.
        let pair = self.route_pd(headers, None, tenant_meta, body, model_id);
        let response = pair.await;
        if response.status().is_success() {
            Router::build_rerank_response(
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

    fn router_type(&self) -> &'static str {
        "pd"
    }
}

/// The message of a worker's error body: the envelope's `error.message`, a
/// bare `message`, else the body's text as it is.
fn upstream_error_message(body: &[u8]) -> String {
    if let Ok(json) = serde_json::from_slice::<Value>(body) {
        if let Some(message) = json
            .get("error")
            .and_then(|error| error.get("message"))
            .and_then(Value::as_str)
            .or_else(|| json.get("message").and_then(Value::as_str))
        {
            return message.to_string();
        }
    }
    String::from_utf8_lossy(body).into_owned()
}

#[cfg(all(test, feature = "gateway-api"))]
#[path = "../../../tests/unit/routers/http/pd_router/inference_pool.rs"]
mod inference_pool;

#[cfg(test)]
mod tests {
    use axum::http::header::{AUTHORIZATION, CONTENT_LENGTH};
    use openai_protocol::model_card::ModelCard;
    use serde_json::json;
    use smg_worker::{
        health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
        test_support::RefusedAddress,
    };
    use tokio::sync::{mpsc, oneshot};
    use tokio_stream::wrappers::ReceiverStream;

    use super::*;
    use crate::{
        config::{types::PdPairingMode, PolicyConfig},
        middleware::{test_support::json_of, ReportedRefusal},
        observability::logging::test_support::{test_subscriber, RefusalLineCounter},
        routers::{
            common::{
                place_request::callers::{
                    asking, callers_engine_on, limiting_tokens_on, OWN_TENANT,
                },
                placement::tests::{
                    engine_on, hearing_engine_on, hearing_pair_sides_on, hearing_pairs_on, Heard,
                    Refusing,
                },
                prefill_admission::PrefillLoadGuard,
                sse::SSE_CHANNEL_BUFFER,
            },
            grpc::backend_client::BasicWorkerBuilder,
            http::test_support,
        },
        server::http_client_builder,
        tenant::TenantKey,
    };

    /// A call that never reached its worker, with the worker's URL on the
    /// error as reqwest attaches it.
    async fn call_refused_by(addr: std::net::SocketAddr) -> reqwest::Error {
        http_client_builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("http://{addr}/generate"))
            .send()
            .await
            .unwrap_err()
    }

    /// The message of the error envelope `response` carries.
    async fn error_message(response: Response) -> String {
        let body = json_of(response).await;
        body["error"]["message"].as_str().unwrap().to_string()
    }

    /// A side that failed below HTTP is answered with the side's words and the
    /// transport's reason, and never with the worker's address: the client is
    /// told what happened, not where the gateway's workers are.
    #[tokio::test]
    async fn a_side_that_failed_below_http_is_answered_without_the_workers_address() {
        let refused = RefusedAddress::reserve();
        let addr = refused.addr();
        let worker = BasicWorkerBuilder::new(refused.http_url()).build();
        let error = call_refused_by(addr).await;
        assert!(
            error.url().is_some(),
            "reqwest attaches the URL to the error"
        );
        let ledger = AttemptLedger::default();

        let response = PDRouter::side_failed_below_http(
            &ledger,
            PdSide::Prefill,
            SidePhase::Start,
            "prefill request",
            &worker,
            &error,
        );
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        let message = error_message(response).await;
        assert!(
            message.starts_with(PdSide::Prefill.description(SidePhase::Start)),
            "{message}"
        );
        assert!(message.contains("error sending request"), "{message}");
        assert!(!message.contains(&addr.to_string()), "{message}");
        assert!(!message.contains("for url"), "{message}");
    }

    /// The request's own timeout on a side is the gateway's 504 with the
    /// reason, and the worker's address stays out of it the same way.
    #[tokio::test]
    async fn a_side_that_timed_out_is_answered_without_the_workers_address() {
        // Never accepted: the connect completes into the backlog and the
        // request waits for an answer that never comes until the client's
        // timeout fires.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let worker = BasicWorkerBuilder::new(format!("http://{addr}")).build();
        let error = http_client_builder()
            .timeout(std::time::Duration::from_millis(100))
            .build()
            .unwrap()
            .get(format!("http://{addr}/generate"))
            .send()
            .await
            .unwrap_err();
        drop(listener);
        assert!(is_request_timeout(&error));
        let ledger = AttemptLedger::default();

        let response = PDRouter::side_failed_below_http(
            &ledger,
            PdSide::Decode,
            SidePhase::Start,
            "decode request",
            &worker,
            &error,
        );
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        let message = error_message(response).await;
        assert!(
            message.starts_with("decode request timed out: "),
            "{message}"
        );
        assert!(!message.contains(&addr.to_string()), "{message}");
        assert!(!message.contains("for url"), "{message}");
    }

    /// A route keys a chat request on its routing text: two requests of one
    /// text and two images part at the image's place, as they do in a
    /// backend's prefix cache; one image keeps one key, a request of text
    /// alone reads the text of before, and the tenant's charge counts the
    /// words of the prompt alone. The marker and its digest have their own
    /// cases in the protocol crate.
    #[test]
    fn a_chat_request_routes_on_a_marker_at_the_place_of_each_part_that_is_no_text() {
        let chat = |parts: Value| -> ChatCompletionRequest {
            serde_json::from_value(json!({
                "model": "m", "messages": [{"role": "user", "content": parts}]
            }))
            .unwrap()
        };
        let routed = |parts: Value| chat(parts).routing_inputs().0.unwrap();
        let text = json!({"type": "text", "text": "what does it show"});
        let image = |url: &str| json!({"type": "image_url", "image_url": {"url": url}});
        let around = |part: Value| json!([text, part, text]);

        assert_eq!(
            routed(json!([text, text])),
            "what does it show what does it show"
        );
        let first = routed(around(image("https://example.com/a.png")));
        let other = routed(around(image("https://example.com/b.png")));
        assert_eq!(first, routed(around(image("https://example.com/a.png"))));
        // The text in front is shared, the digests part the keys at the
        // image's place and the text behind follows the marker.
        assert_eq!(first[..18], other[..18]);
        assert_ne!(first[18..34], other[18..34]);
        assert!(first.starts_with("what does it show ") && first.ends_with(" what does it show"));
        // The route hands the marker on whole: the digest's 16 digits
        // sixteen times, 256 characters.
        assert_eq!(first.len(), 18 + 256 + 18);
        assert_eq!(first[18..274], first[18..34].repeat(16));

        let with_image = chat(around(image("https://example.com/a.png")));
        let words = chat(json!([text, text])).estimated_input_tokens(None);
        assert_eq!(with_image.estimated_input_tokens(Some(&first)), words);
        assert_eq!(with_image.estimated_input_tokens(None), words);
    }

    #[test]
    fn a_messages_request_routes_on_a_marker_at_the_place_of_each_media_or_file_block() {
        let message = |blocks: Value| -> CreateMessageRequest {
            serde_json::from_value(json!({
                "model": "m",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": blocks}]
            }))
            .unwrap()
        };
        let count = |blocks: Value| -> CountMessageTokensRequest {
            serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": blocks}]
            }))
            .unwrap()
        };
        let routed = |blocks: Value| message(blocks).routing_inputs().0.unwrap();
        let text = json!({"type": "text", "text": "what does it show"});
        let image = |url: &str| json!({"type": "image", "source": {"type": "url", "url": url}});
        let around = |block: Value| json!([text, block, text]);

        assert_eq!(
            routed(json!([text, text])),
            "what does it show what does it show"
        );
        let first = routed(around(image("https://example.com/a.png")));
        let other = routed(around(image("https://example.com/b.png")));
        assert_eq!(first, routed(around(image("https://example.com/a.png"))));
        assert_eq!(first[..18], other[..18]);
        assert_ne!(first[18..34], other[18..34]);
        assert!(first.starts_with("what does it show ") && first.ends_with(" what does it show"));
        assert_eq!(first.len(), 18 + 256 + 18);
        assert_eq!(first[18..274], first[18..34].repeat(16));

        let (count_text, _) = PDRouter::count_tokens_routing_text(
            count(around(image("https://example.com/a.png"))),
            true,
        );
        assert_eq!(count_text.as_deref(), Some(first.as_str()));

        let with_image = message(around(image("https://example.com/a.png")));
        let words = message(json!([text, text])).estimated_input_tokens(None);
        assert_eq!(with_image.estimated_input_tokens(Some(&first)), words);
        assert_eq!(with_image.estimated_input_tokens(None), words);
    }

    #[test]
    fn pd_route_facts_per_request_type() {
        fn req<T: serde::de::DeserializeOwned>(v: Value) -> T {
            serde_json::from_value(v).unwrap()
        }
        let generate: GenerateRequest = req(json!({"text": "hi", "return_logprob": true}));
        assert_eq!(GenerateRequest::ROUTE, "/generate");
        assert_eq!(generate.batch_size(), None);
        assert!(generate.returns_logprob());
        assert_eq!(generate.routing_inputs(), (Some("hi".to_string()), None));
        let batched: GenerateRequest = req(json!({"input_ids": [[1, 2], [3]]}));
        assert_eq!(batched.batch_size(), Some(2));
        assert!(!batched.returns_logprob());
        assert_eq!(batched.routing_inputs(), (None, Some(vec![1, 2])));

        let chat: ChatCompletionRequest = req(json!({
            "model": "m", "messages": [{"role": "user", "content": "hello"}],
            "n": 2, "logprobs": true, "stream": true
        }));
        assert_eq!(ChatCompletionRequest::ROUTE, "/v1/chat/completions");
        assert_eq!(chat.batch_size(), Some(2));
        assert!(chat.returns_logprob());
        assert!(chat.is_stream());
        assert_eq!(
            chat.routing_inputs().0,
            Some(chat.extract_text_for_routing())
        );
        let single: ChatCompletionRequest = req(json!({
            "model": "m", "messages": [{"role": "user", "content": "hello"}], "n": 1
        }));
        assert_eq!(single.batch_size(), None);

        let messages: CreateMessageRequest = req(json!({
            "model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "hello"}]
        }));
        assert_eq!(CreateMessageRequest::ROUTE, "/v1/messages");
        assert_eq!(
            (
                messages.batch_size(),
                messages.returns_logprob(),
                messages.is_stream()
            ),
            (None, false, false)
        );

        let responses: ResponsesRequest =
            req(json!({"model": "m", "input": "hello", "stream": true}));
        assert_eq!(ResponsesRequest::ROUTE, "/v1/responses");
        assert_eq!(
            (
                responses.batch_size(),
                responses.returns_logprob(),
                responses.is_stream()
            ),
            (None, false, true)
        );

        let completion: CompletionRequest =
            req(json!({"model": "m", "prompt": ["a", "b"], "logprobs": 1}));
        assert_eq!(CompletionRequest::ROUTE, "/v1/completions");
        assert_eq!(completion.batch_size(), Some(2));
        assert!(completion.returns_logprob());
        assert_eq!(completion.routing_inputs(), (Some("a".to_string()), None));
        let prompt: CompletionRequest = req(json!({"model": "m", "prompt": "only"}));
        assert_eq!(prompt.batch_size(), None);
        assert!(!prompt.returns_logprob());
        assert_eq!(prompt.routing_inputs(), (Some("only".to_string()), None));
        let ids: CompletionRequest = req(json!({"model": "m", "prompt": [11, 12, 13]}));
        assert_eq!(ids.batch_size(), None);
        assert_eq!(ids.routing_inputs(), (None, Some(vec![11, 12, 13])));
        let batches: CompletionRequest = req(json!({"model": "m", "prompt": [[11, 12], [13]]}));
        assert_eq!(batches.batch_size(), Some(2));
        assert_eq!(batches.routing_inputs(), (None, Some(vec![11, 12])));

        let rerank: RerankRequest = req(json!({"model": "m", "query": "q", "documents": ["d"]}));
        assert_eq!(RerankRequest::ROUTE, "/v1/rerank");
        assert_eq!(
            (
                rerank.batch_size(),
                rerank.returns_logprob(),
                rerank.is_stream()
            ),
            (None, false, false)
        );
        assert_eq!(rerank.routing_inputs(), (Some("q".to_string()), None));
    }

    /// Ceiling on a real HTTP round trip in these tests: a guard against a
    /// hang, not a budget, since a loaded machine can take seconds.
    const ROUND_TRIP_GUARD: std::time::Duration = std::time::Duration::from_secs(60);

    pub(super) fn create_test_pd_router() -> PDRouter {
        let worker_registry = Arc::new(WorkerRegistry::new());
        let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));

        PDRouter {
            worker_registry,
            policy_registry,
            retry_config: RetryConfig::default(),
            api_key: Some("test_api_key".to_string()),
            max_payload_size: 536_870_912,
            prefill_admission: None,
            moriio_dp_turn: AtomicUsize::new(0),
            rate_limit_manager: None,
        }
    }

    /// A role that is merely down answers the same 503 as the other routers,
    /// Retry-After included, so a client keys its back-off on one answer
    /// whatever the transport.
    #[test]
    fn an_unavailable_role_answers_503_with_retry_after() {
        let response = PDRouter::handle_server_selection_error(PdSelectionFailure::Unavailable(
            "No prefill workers available".to_string(),
        ));

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&response),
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

    fn create_test_worker(url: String, worker_type: WorkerType, healthy: bool) -> Box<dyn Worker> {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(worker_type)
            .build();
        let status = if healthy {
            openai_protocol::worker::WorkerStatus::Ready
        } else {
            openai_protocol::worker::WorkerStatus::NotReady
        };
        worker.set_status(status);
        Box::new(worker)
    }

    #[test]
    fn engine_specific_stream_options_survive_bootstrap_injection() {
        use openai_protocol::{
            chat::{ChatCompletionRequest, ChatMessage, MessageContent},
            common::StreamOptions,
        };

        // An engine-specific streaming option the gateway knows nothing about.
        // It must reach the backend untouched; dropping it silently disables the
        // feature the client asked for.
        let mut extra = serde_json::Map::new();
        extra.insert("step_usage_chunks".to_string(), json!("all"));

        let request = ChatCompletionRequest {
            model: "test-model".to_string(),
            messages: vec![ChatMessage::User {
                ext: Default::default(),
                content: MessageContent::Text("hello".to_string()),
                name: None,
            }],
            stream: true,
            stream_options: Some(StreamOptions {
                include_usage: Some(true),
                continuous_usage_stats: Some(true),
                other: extra,
                ..StreamOptions::default()
            }),
            ..Default::default()
        };

        let prefill = BasicWorkerBuilder::new("http://prefill:30000".to_string())
            .worker_type(WorkerType::Prefill)
            .bootstrap_port(Some(8998))
            .build();

        let bytes = serde_json::to_vec(&request).unwrap();
        let mut body = RawBody::parse(&bytes).unwrap();
        let fields = PDRouter::bootstrap_fields(&prefill, None, None).unwrap();
        PDRouter::inject_bootstrap(&mut body, fields);
        let body: Value = serde_json::from_slice(&body.to_bytes(None).unwrap()).unwrap();

        assert_eq!(body["stream_options"]["step_usage_chunks"], json!("all"));
        assert_eq!(body["stream_options"]["include_usage"], json!(true));
        assert_eq!(
            body["stream_options"]["continuous_usage_stats"],
            json!(true)
        );
        assert_eq!(body["bootstrap_port"], json!(8998));
    }

    #[test]
    fn test_done_event_detection() {
        // Production-incident payload: a delta whose arguments contained the
        // literal sentinel text; the old substring scan treated it as
        // terminal and silently killed the stream.
        let incident: &[u8] = b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\"// data: [DONE]\"}}]}}]}\n\n";
        // (chunk, chunk begins at a line boundary, expected, case)
        let cases: &[(&[u8], bool, bool, &str)] = &[
            (b"data: [DONE]\n\n", true, true, "standalone sentinel"),
            (
                b"data: {\"x\":1}\n\ndata: [DONE]\n\n",
                true,
                true,
                "sentinel after a data event",
            ),
            (b"data: [DONE]\r\n\r\n", true, true, "CRLF endings"),
            (
                b"\ndata: [DONE]\n\n",
                false,
                true,
                "line boundary inside the chunk",
            ),
            (incident, true, false, "sentinel text inside a JSON payload"),
            (
                b"data: [DONE]{\"x\":1}\n\n",
                true,
                false,
                "line continues with payload",
            ),
            (b"data: [DONE]\n\n", false, false, "chunk starts mid-line"),
            (
                b"data: [DONE]",
                true,
                false,
                "possibly a split payload line: defer",
            ),
            (
                b"data: [DONE]\n",
                true,
                false,
                "event delimiter incomplete: defer",
            ),
            (
                b"data: [DONE]\ndata: x\n\n",
                true,
                false,
                "one event, joined data is not [DONE]",
            ),
        ];
        for (chunk, at_line_start, expected, case) in cases {
            assert_eq!(
                PDRouter::chunk_contains_done_event(chunk, *at_line_start),
                *expected,
                "{case}"
            );
        }
    }

    /// The rest of a frame past the bound continues a line already begun: a
    /// sentinel at its start is text of that line, not an event, and the
    /// frames after the rest are read as before.
    #[test]
    fn the_rest_of_a_frame_past_the_bound_is_not_read_as_a_fresh_frame() {
        let mut merge = LogprobMerge::new(json!([[-0.1, 1, null]]));
        let comment = Bytes::from(format!(": {}", "x".repeat(MAX_FRAME_BYTES)));
        let flushed = merge.step(comment.clone());
        assert_eq!(
            flushed.bytes, comment,
            "past the bound it passes as it came"
        );
        assert!(!flushed.last);
        let rest = Bytes::from_static(b"data: [DONE]\n\n");
        let step = merge.step(rest.clone());
        assert_eq!(step.bytes, rest, "the rest passes as it came");
        assert!(!step.last, "the rest of a line is not the sentinel");
        let frame = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}],\"meta_info\":{\"input_token_logprobs\":[[-0.5,2,null]]}}\n\n";
        let merged = merge.step(Bytes::from(frame));
        assert!(!merged.last);
        let body = std::str::from_utf8(&merged.bytes).unwrap();
        let event: Value =
            serde_json::from_str(body.trim_end().strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(
            event["meta_info"]["input_token_logprobs"],
            json!([[-0.1, 1, null], [-0.5, 2, null]]),
            "the frame after the rest is merged: {body}"
        );
        let done = merge.step(Bytes::from_static(b"data: [DONE]\n\n"));
        assert!(
            done.last,
            "the sentinel on a line of its own ends the relay"
        );
        assert!(merge.finish().is_empty(), "nothing held past the sentinel");
    }

    /// A sentinel after the rest's own line break is an event: it ends the
    /// relay as before.
    #[test]
    fn a_sentinel_after_the_rest_of_a_frame_past_the_bound_ends_the_relay() {
        let mut merge = LogprobMerge::new(json!([[-0.1, 1, null]]));
        let comment = Bytes::from(format!(": {}", "x".repeat(MAX_FRAME_BYTES)));
        assert!(!merge.step(comment).last);
        let rest = Bytes::from_static(b"tail\ndata: [DONE]\n\n");
        let step = merge.step(rest.clone());
        assert_eq!(
            step.bytes, rest,
            "the rest and the sentinel pass as they came"
        );
        assert!(
            step.last,
            "the sentinel after the rest's line break ends the relay"
        );
        assert!(merge.finish().is_empty(), "nothing held past the sentinel");
    }

    /// Two frames in one chunk: each is merged. Before the split, the chunk
    /// failed to parse as one frame and passed unmerged.
    #[test]
    fn two_decode_frames_in_one_chunk_are_each_merged() {
        let mut merge = LogprobMerge::new(json!([[-0.1, 1, null]]));
        let frame = |id: u32| {
            format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{id}\"}}}}],\"meta_info\":{{\"input_token_logprobs\":[[-0.5,{id},null]]}}}}\n\n"
            )
        };
        let step = merge.step(Bytes::from(format!("{}{}", frame(2), frame(3))));
        assert!(!step.last);
        let body = std::str::from_utf8(&step.bytes).unwrap();
        let events: Vec<Value> = body
            .split("\n\n")
            .filter(|event| !event.is_empty())
            .map(|event| serde_json::from_str(event.strip_prefix("data: ").unwrap()).unwrap())
            .collect();
        assert_eq!(events.len(), 2, "{body}");
        assert_eq!(
            events[0]["meta_info"]["input_token_logprobs"],
            json!([[-0.1, 1, null], [-0.5, 2, null]]),
            "{body}"
        );
        assert_eq!(
            events[1]["meta_info"]["input_token_logprobs"],
            json!([[-0.1, 1, null], [-0.5, 3, null]]),
            "{body}"
        );
    }

    /// A frame cut across two chunks waits for its delimiter and is merged
    /// whole; the sentinel in the same chunk ends the relay.
    #[test]
    fn a_decode_frame_split_across_chunks_is_merged_whole() {
        let mut merge = LogprobMerge::new(json!([[-0.1, 1, null]]));
        let frame = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}],\"meta_info\":{\"input_token_logprobs\":[[-0.5,2,null]]}}\n\n";
        let (head, tail) = frame.split_at(40);
        let first = merge.step(Bytes::from(head.to_owned()));
        assert!(first.bytes.is_empty() && !first.last, "{:?}", first.bytes);
        let second = merge.step(Bytes::from(format!("{tail}data: [DONE]\n\n")));
        assert!(second.last);
        let body = std::str::from_utf8(&second.bytes).unwrap();
        let (merged, done) = body.split_once("\n\n").expect("two frames: {body}");
        let merged: Value = serde_json::from_str(merged.strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(
            merged["meta_info"]["input_token_logprobs"],
            json!([[-0.1, 1, null], [-0.5, 2, null]]),
            "{body}"
        );
        assert_eq!(done, "data: [DONE]\n\n");
        assert!(merge.finish().is_empty(), "nothing held past the sentinel");
    }

    /// A last frame cut short of its delimiter leaves at the end as it came.
    #[test]
    fn a_decode_frame_cut_short_at_the_end_leaves_as_it_came() {
        let mut merge = LogprobMerge::new(json!([[-0.1, 1, null]]));
        let step = merge.step(Bytes::from_static(b"data: {\"choices\":[{\"delta"));
        assert!(step.bytes.is_empty() && !step.last);
        assert_eq!(
            merge.finish(),
            Bytes::from_static(b"data: {\"choices\":[{\"delta")
        );
        assert!(merge.finish().is_empty(), "the tail leaves once");
    }

    /// The prefill's log-probabilities stay out of a stream the request did
    /// not ask them for: the sentinel reading relays each chunk byte for byte
    /// and ends at `[DONE]`; asked for, the same frame comes back merged.
    #[test]
    fn a_request_without_logprobs_keeps_the_sentinel_reading() {
        let prefill = json!([[-0.1, 1, null]]);
        let frame = Bytes::from_static(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}],\"meta_info\":{\"input_token_logprobs\":[[-0.5,2,null]]}}\n\n",
        );
        let mut plain = PDRouter::decode_chunk_hook(Some(prefill.clone()), false);
        let step = plain.step(frame.clone());
        assert_eq!(step.bytes, frame, "relayed as it came");
        assert!(!step.last);
        assert!(plain.step(Bytes::from_static(b"data: [DONE]\n\n")).last);
        let mut merging = PDRouter::decode_chunk_hook(Some(prefill), true);
        let step = merging.step(frame);
        let body = std::str::from_utf8(&step.bytes).unwrap();
        let merged: Value =
            serde_json::from_str(body.trim_end().strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(
            merged["meta_info"]["input_token_logprobs"],
            json!([[-0.1, 1, null], [-0.5, 2, null]]),
            "{body}"
        );
    }

    /// A frame delimiter cut across two chunks (`\n\n` and `\r\r` after
    /// their first byte, `\r\n\r\n` after any of its first three bytes): the
    /// look-back over the held bytes finds it on the second chunk and the
    /// frame is merged whole. The cut after the third byte needs all three
    /// held bytes, so a shorter look-back is red here.
    #[test]
    fn a_delimiter_cut_across_chunks_completes_its_frame_on_the_second() {
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}],\"meta_info\":{\"input_token_logprobs\":[[-0.5,2,null]]}}";
        for (delimiter, cut) in [
            ("\n\n", 1),
            ("\r\r", 1),
            ("\r\n\r\n", 1),
            ("\r\n\r\n", 2),
            ("\r\n\r\n", 3),
        ] {
            let mut merge = LogprobMerge::new(json!([[-0.1, 1, null]]));
            let (head, tail) = delimiter.split_at(cut);
            let first = merge.step(Bytes::from(format!("{body}{head}")));
            assert!(
                first.bytes.is_empty() && !first.last,
                "{delimiter:?}: {:?}",
                first.bytes
            );
            let second = merge.step(Bytes::from(tail.to_owned()));
            assert!(!second.last, "{delimiter:?}");
            let out = std::str::from_utf8(&second.bytes).unwrap();
            let (event, rest) = out.split_once("\n\n").expect("one frame");
            let merged: Value =
                serde_json::from_str(event.strip_prefix("data: ").unwrap()).unwrap();
            assert_eq!(
                merged["meta_info"]["input_token_logprobs"],
                json!([[-0.1, 1, null], [-0.5, 2, null]]),
                "{delimiter:?}: {out}"
            );
            assert!(rest.is_empty(), "{delimiter:?}: {out}");
            assert!(merge.finish().is_empty(), "{delimiter:?}: nothing held");
        }
    }

    /// A partial past the re-chunker's bound is no longer waited for: the
    /// held bytes leave as they came on the chunk that crosses the bound,
    /// and the frame's rest follows unmerged.
    #[test]
    fn a_partial_past_the_bound_passes_as_it_came() {
        let mut merge = LogprobMerge::new(json!([[-0.1, 1, null]]));
        let head = Bytes::from(format!(
            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{}",
            "x".repeat(MAX_FRAME_BYTES / 2)
        ));
        let first = merge.step(head.clone());
        assert!(
            first.bytes.is_empty() && !first.last,
            "held under the bound"
        );
        let more = Bytes::from("y".repeat(MAX_FRAME_BYTES / 2 + 1));
        let second = merge.step(more.clone());
        assert!(!second.last);
        assert_eq!(second.bytes.len(), head.len() + more.len());
        assert_eq!(&second.bytes[..head.len()], &head[..]);
        assert_eq!(&second.bytes[head.len()..], &more[..]);
        let rest = Bytes::from_static(b"\"}}]}\n\n");
        assert_eq!(
            merge.step(rest.clone()).bytes,
            rest,
            "the rest passes unmerged"
        );
        assert!(merge.finish().is_empty(), "nothing held past the bound");
    }

    thread_local! {
        /// The prefill entries `LogprobMerge` serialized on this thread, read
        /// by the case that relays a stream of many frames.
        pub(super) static PREFILL_ENTRIES_SERIALIZED: std::cell::Cell<usize> =
            const { std::cell::Cell::new(0) };
    }

    /// The merge of the value tree, as the relay ran it for every frame: the
    /// frame parsed, the prefill side's entries cloned ahead of its own, the
    /// tree written again. The cases below hold the merged frames to it.
    fn tree_merged(prefill: &Value, frame: &str) -> String {
        let mut event: Value = serde_json::from_str(frame).unwrap();
        if let (Some(prefill), Some(own)) = (
            prefill.as_array(),
            event
                .get_mut("meta_info")
                .and_then(|meta| meta.get_mut("input_token_logprobs")),
        ) {
            *own = match own.take() {
                Value::Array(own) => Value::Array(prefill.iter().cloned().chain(own).collect()),
                _ => Value::Null,
            };
        }
        format!("data: {event}\n\n")
    }

    /// A merged frame reads to the byte as the merge of the value tree wrote
    /// it: wherever the array stands in the frame, whichever side is empty,
    /// and where the frame or the prefill side holds no array to merge.
    #[test]
    fn a_merged_frame_reads_as_the_tree_merge_wrote_it() {
        let prefills = [
            json!([[-0.1, 1, "a"], [-1.5e-7, 2, null]]),
            json!([]),
            json!(null),
            json!({"not": "an array"}),
        ];
        let frames = [
            // The array first, in the middle and last in `meta_info`.
            r#"{"text":"a","meta_info":{"input_token_logprobs":[[-0.5,3,"b"]],"id":"x","n":1}}"#,
            r#"{"meta_info":{"id":"x","input_token_logprobs":[[-0.5,3,"b"],[-2.0,4,"c"]],"n":1}}"#,
            r#"{"a":1,"meta_info":{"id":"x","input_token_logprobs":[]},"z":[1,2]}"#,
            // Spaces, escapes and number forms that a second writing changes.
            "{ \"text\" : \"\\u00e9\\/\\\"\" , \"meta_info\" : { \"t\" : 1.0 , \
             \"input_token_logprobs\" : [ [ -5e-1 , 3 , null ] ] } }",
            // A member name that needs an escape, at each of the two levels above
            // the array.
            r#"{"q\"\u00e9\n":1,"meta_info":{"b\\s":2,"input_token_logprobs":[[-0.5,3,"b"]]}}"#,
            // No array of the frame to merge into.
            r#"{"meta_info":{"input_token_logprobs":null}}"#,
            r#"{"meta_info":{"input_token_logprobs":"text"}}"#,
            r#"{"meta_info":{"id":"x"}}"#,
            r#"{"meta_info":[{"input_token_logprobs":[1]}]}"#,
            r#"{"input_token_logprobs":[1],"meta_info":{"inner":{"input_token_logprobs":[2]}}}"#,
            r#"{"text":"no meta"}"#,
            r#"[{"meta_info":{"input_token_logprobs":[1]}}]"#,
            "{}",
        ];
        for prefill in &prefills {
            for frame in frames {
                let mut merge = LogprobMerge::new(prefill.clone());
                let step = merge.step(Bytes::from(format!("data: {frame}\n\n")));
                assert_eq!(
                    std::str::from_utf8(&step.bytes).unwrap(),
                    tree_merged(prefill, frame),
                    "prefill {prefill}, frame {frame}"
                );
                assert!(!step.last);
            }
        }
    }

    /// A streamed pair answer serializes the prefill side's logprobs once,
    /// however many frames carry them, and each frame of the decode side
    /// reaches the client of the generate route with those entries ahead of
    /// its own, to the byte as the merge of the value tree wrote it.
    #[tokio::test]
    async fn a_streamed_pair_serializes_the_prefill_logprobs_once() {
        const ENTRIES: usize = 50;
        const FRAMES: usize = 20;
        let prefill_logprobs: Value = (0..ENTRIES).map(|at| json!([-0.25, at, "p"])).collect();
        let frames: Vec<String> = (0..FRAMES)
            .map(|at| {
                let meta = json!({"id": "x", "input_token_logprobs": [[-0.5, at, "d"]]});
                json!({"text": "t", "meta_info": meta}).to_string()
            })
            .collect();
        let sent: String = frames
            .iter()
            .map(|frame| format!("data: {frame}\n\n"))
            .chain(["data: [DONE]\n\n".to_string()])
            .collect();
        let expected: String = frames
            .iter()
            .map(|frame| tree_merged(&prefill_logprobs, frame))
            .chain(["data: [DONE]\n\n".to_string()])
            .collect();
        let prefill_body = json!({"meta_info": {"input_token_logprobs": prefill_logprobs}});
        let prefill = axum::Router::new().fallback(axum::routing::any(move || {
            let body = prefill_body.clone();
            async move { axum::Json(body) }
        }));
        let decode = axum::Router::new().fallback(axum::routing::any(move || {
            let sent = sent.clone();
            async move { ([(CONTENT_TYPE, "text/event-stream")], sent) }
        }));
        let router = create_test_pd_router();
        register_pd_pair(&router, spawn_stub(prefill).await, spawn_stub(decode).await);
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let request: GenerateRequest =
            serde_json::from_value(json!({"text": "hi", "return_logprob": true, "stream": true}))
                .expect("valid generate request");

        PREFILL_ENTRIES_SERIALIZED.with(|count| count.set(0));
        let response = tokio::time::timeout(
            ROUND_TRIP_GUARD,
            router.route_generate(None, &tenant, request, UNKNOWN_MODEL_ID),
        )
        .await
        .expect("the client stream starts once the prefill answered");
        assert_eq!(response.status(), StatusCode::OK);
        let body = tokio::time::timeout(
            ROUND_TRIP_GUARD,
            axum::body::to_bytes(response.into_body(), usize::MAX),
        )
        .await
        .expect("the stream ends at the sentinel")
        .expect("response body");

        assert_eq!(std::str::from_utf8(&body).unwrap(), expected);
        let serialized = PREFILL_ENTRIES_SERIALIZED.with(std::cell::Cell::get);
        assert_eq!(
            serialized, ENTRIES,
            "{serialized} prefill entries serialized for {ENTRIES} entries in {FRAMES} frames"
        );
    }

    /// The merge of the value tree for an answer that is not streamed, as it
    /// stood while it cloned the prefill side's entries: the reading the
    /// moving merge is held to, shape by shape.
    fn cloned_merge(prefill_json: &Value, decode_json: &mut Value) -> bool {
        let (Some(prefill_meta), Some(decode_meta)) = (
            prefill_json.get("meta_info"),
            decode_json.get_mut("meta_info"),
        ) else {
            return false;
        };
        let (Some(prefill_logprobs), Some(decode_logprobs)) = (
            prefill_meta.get("input_token_logprobs"),
            decode_meta.get_mut("input_token_logprobs"),
        ) else {
            return false;
        };
        let Some(prefill_arr) = prefill_logprobs.as_array() else {
            return false;
        };
        let Value::Array(decode_vec) = std::mem::take(decode_logprobs) else {
            return false;
        };
        let merged = prefill_arr.iter().cloned().chain(decode_vec).collect();
        decode_meta["input_token_logprobs"] = Value::Array(merged);
        true
    }

    /// An unstreamed merge moves the prefill side's entries into the merged
    /// list: each keeps the heap address of its text, which a clone made
    /// while the original lives cannot.
    #[test]
    fn an_unstreamed_merge_moves_the_prefill_entries() {
        const ENTRIES: usize = 50;
        let entries: Value = (0..ENTRIES)
            .map(|at| json!([-0.25, at, format!("p{at}")]))
            .collect();
        let mut prefill = json!({"meta_info": {"input_token_logprobs": entries}});
        let mut decode =
            json!({"text": "t", "meta_info": {"input_token_logprobs": [[-0.5, 0, "d"]]}});
        let text_address = |entry: &Value| entry[2].as_str().map(str::as_ptr);
        let addresses: Vec<_> = prefill["meta_info"]["input_token_logprobs"]
            .as_array()
            .expect("the prefill list")
            .iter()
            .map(text_address)
            .collect();

        assert!(PDRouter::merge_logprobs_in_json(&mut prefill, &mut decode));

        let merged = decode["meta_info"]["input_token_logprobs"]
            .as_array()
            .expect("the merged list");
        assert_eq!(merged.len(), ENTRIES + 1);
        assert_eq!(merged[ENTRIES], json!([-0.5, 0, "d"]));
        let moved = merged
            .iter()
            .zip(&addresses)
            .filter(|(entry, address)| text_address(entry) == **address)
            .count();
        assert_eq!(
            moved, ENTRIES,
            "{moved} of {ENTRIES} prefill entries moved, the others cloned"
        );
    }

    /// Whatever the two answers hold at the merged key, the moving merge
    /// answers what the cloning merge answered and leaves the decode tree
    /// that merge left, to the byte.
    #[test]
    fn an_unstreamed_merge_reads_every_shape_as_the_cloning_merge() {
        let sides = [
            json!("s"),
            json!([{"meta_info": {"input_token_logprobs": [1]}}]),
            json!({"text": "t"}),
            json!({"meta_info": null}),
            json!({"meta_info": "m"}),
            json!({"meta_info": [1]}),
            json!({"meta_info": {"id": "x"}}),
            json!({"meta_info": {"input_token_logprobs": null}}),
            json!({"meta_info": {"input_token_logprobs": "s"}}),
            json!({"meta_info": {"input_token_logprobs": {"a": 1}}}),
            json!({"meta_info": {"input_token_logprobs": []}}),
            json!({"meta_info": {"id": "x", "input_token_logprobs": [[-0.5, 7, "d"]], "n": 1}}),
            json!({"meta_info": {"input_token_logprobs": [[-0.25, 1, "p"], [-0.5, 2, null], 3]}}),
        ];
        let mut merges = 0;
        for prefill in &sides {
            for decode in &sides {
                let mut expected = decode.clone();
                let expected_answer = cloned_merge(prefill, &mut expected);
                let (mut taken, mut merged) = (prefill.clone(), decode.clone());
                let answer = PDRouter::merge_logprobs_in_json(&mut taken, &mut merged);
                assert_eq!(
                    answer, expected_answer,
                    "prefill {prefill}, decode {decode}"
                );
                assert_eq!(
                    merged.to_string(),
                    expected.to_string(),
                    "prefill {prefill}, decode {decode}"
                );
                merges += usize::from(answer);
            }
        }
        assert_eq!(merges, 9, "three sides hold a list: 9 pairs merge");
    }

    /// A step copies a short prefill text into the buffer it writes a frame
    /// into, and none of a long one, however many entries it holds.
    #[test]
    fn a_frames_own_buffer_holds_no_long_prefill_text() {
        let frame = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}],\"meta_info\":{\"input_token_logprobs\":[[-0.5,2,null]]}}\n\n";
        // The prefill entries of a step, and the bytes of their text it copies.
        let copied: Vec<(i32, usize)> = [50, 1_000, 100_000]
            .into_iter()
            .map(|entries| {
                let prefill: Vec<Value> = (0..entries).map(|at| json!([-0.25, at, null])).collect();
                let text = Value::Array(prefill.clone()).to_string();
                let text = &text.as_bytes()[..text.len() - 1];
                let mut merge = LogprobMerge::new(Value::Array(prefill));

                let step = merge.step(Bytes::from(frame));

                assert!(!step.last);
                let holds_text = step.bytes.windows(text.len()).any(|piece| piece == text);
                (entries, if holds_text { text.len() } else { 0 })
            })
            .collect();

        // 50 entries are a text of 790 bytes, short of `SHARED_ENTRIES_FROM`.
        assert_eq!(copied, [(50, 790), (1_000, 0), (100_000, 0)]);
    }

    /// The frames of a stream carry a long prefill text as one buffer between
    /// the two parts of each frame, and read as they do with a copy of it.
    #[test]
    fn the_frames_of_a_stream_share_a_long_prefill_text() {
        let prefill: Vec<Value> = (0..1_000).map(|at| json!([-0.25, at, null])).collect();
        let text = Value::Array(prefill.clone()).to_string();
        let entries = &text[..text.len() - 1];
        assert!(entries.len() >= SHARED_ENTRIES_FROM);
        let frame = |id: u32| {
            format!(
                "data: {{\"id\":{id},\"meta_info\":{{\"input_token_logprobs\":[[-0.5,{id},null]]}}}}\n\n"
            )
        };
        let merged = |id: u32| {
            format!(
                "data: {{\"id\":{id},\"meta_info\":{{\"input_token_logprobs\":{entries},[-0.5,{id},null]]}}}}\n\n"
            )
        };
        let pieces = |step: ChunkStep| -> Vec<Bytes> {
            std::iter::once(step.bytes).chain(step.rest).collect()
        };
        let mut merge = LogprobMerge::new(Value::Array(prefill));

        // Two frames in one chunk, then a third in its own.
        let first = pieces(merge.step(Bytes::from(frame(1) + &frame(2))));
        let second = pieces(merge.step(Bytes::from(frame(3))));

        assert_eq!(first.concat(), (merged(1) + &merged(2)).into_bytes());
        assert_eq!(second.concat(), merged(3).into_bytes());
        let shared: Vec<&Bytes> = first
            .iter()
            .chain(&second)
            .filter(|piece| piece.as_ref() == entries.as_bytes())
            .collect();
        assert_eq!(shared.len(), 3);
        assert!(shared
            .iter()
            .all(|piece| piece.as_ptr() == shared[0].as_ptr()));
    }

    /// The length a prefill text is shared from: one byte short of it the
    /// text is copied into its frame, and the frame reads the same both ways.
    #[test]
    fn a_prefill_text_is_shared_from_its_length_on() {
        let frame = "data: {\"meta_info\":{\"input_token_logprobs\":[[-0.5,2,null]]}}\n\n";
        for (len, shared) in [
            (SHARED_ENTRIES_FROM - 1, false),
            (SHARED_ENTRIES_FROM, true),
        ] {
            // `["x…x"` is the text of a one-entry array, short of its bracket.
            let entry = "x".repeat(len - 3);
            let mut merge = LogprobMerge::new(json!([entry.as_str()]));

            let step = merge.step(Bytes::from(frame));

            assert_eq!(!step.rest.is_empty(), shared, "{len} bytes");
            let read = std::iter::once(step.bytes)
                .chain(step.rest)
                .collect::<Vec<_>>()
                .concat();
            let expected = format!(
                "data: {{\"meta_info\":{{\"input_token_logprobs\":[\"{entry}\",[-0.5,2,null]]}}}}\n\n"
            );
            assert_eq!(read, expected.into_bytes(), "{len} bytes");
        }
    }

    #[test]
    fn test_merge_streaming_logprobs_sentinel_exact_match() {
        let mut out = Vec::new();
        // The exact sentinel is skipped (caller forwards it verbatim)
        assert!(PDRouter::merge_streaming_logprobs(None, b"data: [DONE]\n\n", &mut out).is_err());
        // A payload containing "[DONE]" as text is still processed
        assert!(PDRouter::merge_streaming_logprobs(
            None,
            b"data: {\"text\":\"[DONE]\",\"meta_info\":{}}\n\n",
            &mut out
        )
        .is_ok());
    }

    #[test]
    fn test_build_post_uses_dp_base_url_for_logical_worker() {
        let router = create_test_pd_router();
        let worker = BasicWorkerBuilder::new("http://127.0.0.1:30000")
            .worker_type(WorkerType::Decode)
            .dp_config(2, 4)
            .build();

        let request = router
            .build_post_with_headers(
                &worker,
                "/generate",
                Bytes::from(r#"{"text":"hello"}"#),
                None,
                None,
            )
            .build()
            .expect("request should build");

        assert_eq!(worker.url(), "http://127.0.0.1:30000@2");
        assert_eq!(
            worker.endpoint_url("/generate"),
            "http://127.0.0.1:30000/generate"
        );
        assert_eq!(request.url().as_str(), "http://127.0.0.1:30000/generate");
    }

    /// A worker behind a key-protected gateway: the caller's gateway key ended at
    /// the middleware, so the side carries the worker's configured key; a
    /// caller's own credential, when one reaches the router, wins, once.
    #[test]
    fn the_sides_carry_the_workers_configured_key_when_the_caller_sent_none() {
        let router = create_test_pd_router();
        let worker = BasicWorkerBuilder::new("http://127.0.0.1:30000")
            .worker_type(WorkerType::Prefill)
            .api_key("worker-key")
            .build();
        let built = |headers: Option<&HeaderMap>| {
            router
                .build_post_with_headers(
                    &worker,
                    "/generate",
                    Bytes::from(r#"{"text":"hello"}"#),
                    headers,
                    None,
                )
                .build()
                .expect("request should build")
        };

        let without = built(None);
        assert_eq!(
            without
                .headers()
                .get_all(AUTHORIZATION)
                .iter()
                .collect::<Vec<_>>(),
            vec!["Bearer worker-key"]
        );

        let mut callers = HeaderMap::new();
        callers.insert(
            AUTHORIZATION,
            HeaderValue::from_static("Bearer callers-own-key"),
        );
        callers.insert("x-request-id", HeaderValue::from_static("r-1"));
        let with = built(Some(&callers));
        assert_eq!(
            with.headers()
                .get_all(AUTHORIZATION)
                .iter()
                .collect::<Vec<_>>(),
            vec!["Bearer callers-own-key"]
        );
        assert_eq!(
            with.headers()
                .get("x-request-id")
                .and_then(|v| v.to_str().ok()),
            Some("r-1")
        );
    }

    /// A public GET (the routes outside the auth middleware) adds no
    /// credential of its own: an anonymous caller behind a key-protected
    /// gateway reaches a keyed worker with no `Authorization`, and a caller's
    /// own header goes as it is.
    #[tokio::test]
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    async fn a_public_get_adds_no_credential_for_an_anonymous_caller() {
        let seen: Arc<std::sync::Mutex<Vec<Option<String>>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let app = axum::Router::new().fallback(axum::routing::any(move |req: Request| {
            let log = Arc::clone(&log);
            async move {
                let authorization = req
                    .headers()
                    .get(AUTHORIZATION)
                    .and_then(|value| value.to_str().ok())
                    .map(str::to_string);
                log.lock().unwrap().push(authorization);
                ([(CONTENT_TYPE, "application/json")], "{}")
            }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{addr}"))
                .worker_type(WorkerType::Prefill)
                .api_key("worker-key")
                .build(),
        );

        let anonymous =
            PDRouter::proxy_to_worker(&worker, "get_server_info", None, usize::MAX).await;
        assert_eq!(anonymous.status(), StatusCode::OK);
        let own = PDRouter::proxy_to_worker(
            &worker,
            "get_server_info",
            Some(vec![(
                "authorization".to_string(),
                "Bearer callers-own-key".to_string(),
            )]),
            usize::MAX,
        )
        .await;
        assert_eq!(own.status(), StatusCode::OK);
        assert_eq!(
            *seen.lock().unwrap(),
            vec![None, Some("Bearer callers-own-key".to_string())]
        );
    }

    /// The public GET forwards the caller's allow-listed headers only: the
    /// caller's `accept-encoding` is not among them, so the worker reads the
    /// client factory's `identity`; a cookie does not cross; `authorization`
    /// does.
    #[tokio::test]
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    async fn a_public_get_forwards_only_the_allow_listed_caller_headers() {
        type Seen = (Option<String>, Option<String>, Option<String>);
        let seen: Arc<std::sync::Mutex<Vec<Seen>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let app = axum::Router::new().fallback(axum::routing::any(move |req: Request| {
            let log = Arc::clone(&log);
            async move {
                let header = |name: &str| {
                    req.headers()
                        .get(name)
                        .and_then(|value| value.to_str().ok())
                        .map(str::to_string)
                };
                log.lock().unwrap().push((
                    header("authorization"),
                    header("accept-encoding"),
                    header("cookie"),
                ));
                ([(CONTENT_TYPE, "application/json")], "{}")
            }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{addr}"))
                .worker_type(WorkerType::Prefill)
                .build(),
        );

        let response = PDRouter::proxy_to_worker(
            &worker,
            "get_model_info",
            Some(vec![
                (
                    "authorization".to_string(),
                    "Bearer callers-own-key".to_string(),
                ),
                ("accept-encoding".to_string(), "gzip, deflate".to_string()),
                ("cookie".to_string(), "session=1".to_string()),
            ]),
            usize::MAX,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            *seen.lock().unwrap(),
            vec![(
                Some("Bearer callers-own-key".to_string()),
                Some("identity".to_string()),
                None
            )]
        );
    }

    /// A worker's refusal goes back as the worker sent it (its status, its
    /// body, its `Retry-After`), as the regular router's proxied GET relays
    /// it, not as an error object of the gateway's own.
    #[tokio::test]
    async fn a_proxied_get_relays_the_workers_refusal() {
        let app = axum::Router::new().fallback(|req: Request| async move {
            assert_eq!(req.uri(), "/get_server_info?token=v");
            (
                StatusCode::TOO_MANY_REQUESTS,
                [(RETRY_AFTER, "7")],
                r#"{"error":"busy"}"#,
            )
        });
        let worker = ready_prefill_worker(format!("{}?token=v", spawn_stub(app).await));
        let response =
            PDRouter::proxy_to_worker(&worker, "get_server_info", None, usize::MAX).await;

        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers()[RETRY_AFTER], "7");
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(&body[..], br#"{"error":"busy"}"#);
    }

    /// A worker that closes the connection after its head, before the body
    /// it announced, failed below HTTP: the proxied GET answers a bad gateway
    /// under the read's code, as the typed routes' buffered reads do, not a
    /// 500 of the gateway's own.
    #[tokio::test]
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    async fn a_worker_that_closes_mid_body_is_proxied_as_a_bad_gateway() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let _ = sock
                    .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 1000\r\n\r\n{\"partial\":")
                    .await;
                let _ = sock.shutdown().await;
            }
        });
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{addr}"))
                .worker_type(WorkerType::Prefill)
                .build(),
        );

        let response =
            PDRouter::proxy_to_worker(&worker, "get_server_info", None, usize::MAX).await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        let body = json_of(response).await;
        assert_eq!(body["error"]["code"], "read_response_body_failed", "{body}");
    }

    /// A worker whose answer's head arrives and whose body does not end within
    /// the request's own timeout ends the proxied GET as every other body read
    /// of these routers does: the 504 of the request's timeout, not the bad
    /// gateway of a cut transport.
    #[tokio::test]
    async fn a_worker_body_the_request_timeout_cuts_is_proxied_as_the_timeout() {
        let url = spawn_stalled_body_stub().await;
        let client = Arc::new(
            http_client_builder()
                .timeout(std::time::Duration::from_secs(1))
                .build()
                .unwrap(),
        );
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Prefill)
                .http_client(client)
                .build(),
        );

        let response =
            PDRouter::proxy_to_worker(&worker, "get_server_info", None, usize::MAX).await;
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "call_upstream_timeout"
        );
    }

    #[tokio::test]
    async fn test_select_healthy_prefill_worker() {
        let router = create_test_pd_router();

        let healthy_worker =
            create_test_worker("http://healthy".to_string(), WorkerType::Prefill, true);
        let unhealthy_worker =
            create_test_worker("http://unhealthy".to_string(), WorkerType::Prefill, false);
        let decode_worker =
            create_test_worker("http://decode".to_string(), WorkerType::Decode, true);

        router
            .worker_registry
            .register_or_replace(Arc::from(unhealthy_worker));
        router
            .worker_registry
            .register_or_replace(Arc::from(healthy_worker));
        router
            .worker_registry
            .register_or_replace(Arc::from(decode_worker));

        let result = router.select_pd_pair(
            UNKNOWN_MODEL_ID,
            PlacementInputs::default(),
            None,
            placement::Stated::nothing,
            None,
        );

        assert!(result.is_ok());
        let (prefill, _decode) = result.unwrap();

        assert_eq!(prefill.url(), "http://healthy");
        assert!(prefill.is_healthy());
    }

    #[tokio::test]
    async fn test_select_pd_pair_accepts_model_alias() {
        let router = create_test_pd_router();
        for (url, worker_type) in [
            ("http://prefill", WorkerType::Prefill),
            ("http://decode", WorkerType::Decode),
        ] {
            let worker = BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .model(ModelCard::new("GLM-5.2").with_alias("GLM-5.2-Coding"))
                .build();
            worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
            router.worker_registry.register(Arc::new(worker)).unwrap();
        }

        let (prefill, decode) = router
            .select_pd_pair(
                "GLM-5.2-Coding",
                PlacementInputs::default(),
                None,
                placement::Stated::nothing,
                None,
            )
            .expect("alias should select a PD pair");
        assert_eq!(prefill.url(), "http://prefill");
        assert_eq!(decode.url(), "http://decode");

        assert!(router
            .select_pd_pair(
                "GLM-5.2-Unknown",
                PlacementInputs::default(),
                None,
                placement::Stated::nothing,
                None,
            )
            .is_err());
    }

    #[tokio::test]
    async fn test_empty_worker_lists() {
        let router = create_test_pd_router();

        let result = router.select_pd_pair(
            UNKNOWN_MODEL_ID,
            PlacementInputs::default(),
            None,
            placement::Stated::nothing,
            None,
        );

        assert!(result.is_err());
        // No workers at all is the pre-existing unavailable string, not a shed:
        // an empty pool has nothing to be overloaded.
        match PDRouter::pair_failure(*result.unwrap_err()) {
            PdSelectionFailure::Unavailable(error) => {
                assert!(error.contains("No prefill workers available"));
            }
            PdSelectionFailure::Shed(_) => panic!("an empty fleet is not an overload shed"),
            PdSelectionFailure::NoPlanBound(_) => panic!("a classic gateway runs no policy spec"),
            PdSelectionFailure::DecisionFailed(_)
            | PdSelectionFailure::Refused(_)
            | PdSelectionFailure::ShedUnder(..) => {
                panic!("a classic gateway has no engine to refuse or to shed")
            }
            PdSelectionFailure::Incompatible(_) => {
                panic!("an empty fleet has no pairing to be incompatible about")
            }
            PdSelectionFailure::QueueFull | PdSelectionFailure::QueueTimeout => {
                panic!("selection without admission cannot be queued")
            }
        }
    }

    /// A declined policy's sentence names the role it declined for. Under
    /// Grand Central a decline may name no side: the sentence then says the
    /// pair.
    #[test]
    fn a_decline_that_names_no_side_says_the_pair() {
        let sentence = |role| {
            let failure = PairFailure {
                role,
                verdict: PlacementFailure::PolicyDeclined("a-stage"),
            };
            let PdSelectionFailure::Unavailable(sentence) = PDRouter::pair_failure(failure) else {
                panic!("a declined policy is answered as unavailable");
            };
            sentence
        };
        assert_eq!(
            sentence(WorkerRole::Single),
            "Policy a-stage failed to select a pair"
        );
        assert_eq!(
            sentence(WorkerRole::Decode),
            "Policy a-stage failed to select a decode worker"
        );
    }

    /// Loopback stub answering `{}` on any path, recording each request's
    /// path and JSON body.
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    pub(super) async fn spawn_recording_stub(
        reply: &'static str,
    ) -> (String, Arc<std::sync::Mutex<Vec<(String, Value)>>>) {
        let seen: Arc<std::sync::Mutex<Vec<(String, Value)>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let app = axum::Router::new().fallback(axum::routing::any(move |req: Request| {
            let log = Arc::clone(&log);
            async move {
                let path = req.uri().path().to_string();
                let bytes = axum::body::to_bytes(req.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                log.lock().unwrap().push((path, json));
                ([(CONTENT_TYPE, "application/json")], reply)
            }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{addr}"), seen)
    }

    /// A Prefill admission refusal (the queue full, or a queued request that
    /// waited out its admission timeout) is this process's own backpressure:
    /// the retry layer does not replay it on another pair, where a plain
    /// retryable answer is replayed, a worker's 503 and its own 429 under
    /// another code alike: the error code decides, not the status.
    #[test]
    fn a_prefill_admission_refusal_is_not_retried() {
        assert!(!PDRouter::should_retry_pd_response(&prefill_queue_full()));
        assert!(!PDRouter::should_retry_pd_response(&prefill_queue_timeout()));
        let worker_refusal = error::service_unavailable("worker_unavailable", "a worker is down");
        assert!(PDRouter::should_retry_pd_response(&worker_refusal));
        let worker_busy = error::too_many_requests("worker_busy", "a worker is saturated");
        assert!(PDRouter::should_retry_pd_response(&worker_busy));
    }

    /// A side that does not answer within the request's timeout ends the
    /// request, on the concurrent dispatch shape and on the sequential one:
    /// one attempt on the pair, the 504 `call_upstream_timeout` to the client
    /// after one timeout, no replay, and the side that timed out charged.
    #[tokio::test]
    async fn a_request_timeout_on_a_side_is_answered_once_and_not_replayed() {
        for runtime in [RuntimeType::Sglang, RuntimeType::Vllm] {
            let (prefill_url, prefill_arrivals) = spawn_delayed_stub(
                StatusCode::OK,
                json!({}),
                std::time::Duration::from_secs(10),
            )
            .await;
            let (decode_url, decode_seen) = spawn_recording_stub("{}").await;
            let mut router = create_test_pd_router();
            router.retry_config = RetryConfig {
                max_retries: 3,
                initial_backoff_ms: 1,
                max_backoff_ms: 2,
                ..Default::default()
            };
            let client = Arc::new(
                http_client_builder()
                    .timeout(std::time::Duration::from_secs(1))
                    .build()
                    .unwrap(),
            );
            for (url, worker_type) in [
                (prefill_url, WorkerType::Prefill),
                (decode_url, WorkerType::Decode),
            ] {
                let worker = BasicWorkerBuilder::new(url)
                    .worker_type(worker_type)
                    .runtime_type(runtime)
                    .http_client(Arc::clone(&client))
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold: 1,
                        success_threshold: 1,
                        timeout_duration: std::time::Duration::from_secs(60),
                        window_duration: std::time::Duration::from_secs(60),
                    })
                    .build();
                worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
                router.worker_registry.register_or_replace(Arc::new(worker));
            }
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            let chat: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .expect("valid chat request");

            let response = router
                .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
                .await;

            assert_eq!(
                response.status(),
                StatusCode::GATEWAY_TIMEOUT,
                "{runtime:?}"
            );
            assert_eq!(
                error::extract_error_code_from_response(&response),
                "call_upstream_timeout",
                "{runtime:?}"
            );
            assert!(!is_retryable_response(&response), "{runtime:?}");
            assert_eq!(
                prefill_arrivals.lock().unwrap().len(),
                1,
                "{runtime:?}: one attempt on the pair"
            );
            // The concurrent shape sent the decode side once with the prefill;
            // the sequential shape never reached it.
            assert!(taken(&decode_seen).len() <= 1, "{runtime:?}");
            let prefill = router
                .worker_registry
                .get_all()
                .into_iter()
                .find(|worker| *worker.worker_type() == WorkerType::Prefill)
                .unwrap();
            assert_eq!(
                prefill.circuit_breaker_state(),
                CircuitState::Open,
                "{runtime:?}: the timeout is the side's failure sample"
            );
        }
    }

    /// A decode side whose answer's head and first bytes leave at once and
    /// whose body then never ends, as a worker that stalls mid-answer does.
    async fn spawn_stalled_body_stub() -> String {
        let app = axum::Router::new().fallback(axum::routing::any(|| async {
            let head = futures_util::stream::iter([Ok::<_, std::io::Error>(Bytes::from_static(
                b"{\"partial\":",
            ))]);
            (
                [(CONTENT_TYPE, "application/json")],
                Body::from_stream(head.chain(futures_util::stream::pending())),
            )
        }));
        spawn_stub(app).await
    }

    /// A decode side whose head arrives and whose body does not end within
    /// the request's timeout ends the request the same way as a side that
    /// never answers: the final 504 `call_upstream_timeout`, one attempt on
    /// the pair, no replay.
    #[tokio::test]
    async fn a_decode_body_the_request_timeout_cuts_ends_the_request() {
        let (prefill_url, prefill_seen) = spawn_recording_stub("{}").await;
        let decode_url = spawn_stalled_body_stub().await;
        let mut router = create_test_pd_router();
        router.retry_config = RetryConfig {
            max_retries: 3,
            initial_backoff_ms: 1,
            max_backoff_ms: 2,
            ..Default::default()
        };
        let client = Arc::new(
            http_client_builder()
                .timeout(std::time::Duration::from_secs(1))
                .build()
                .unwrap(),
        );
        for (url, worker_type) in [
            (prefill_url, WorkerType::Prefill),
            (decode_url, WorkerType::Decode),
        ] {
            let worker = BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .runtime_type(RuntimeType::Vllm)
                .http_client(Arc::clone(&client))
                .build();
            worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
            router.worker_registry.register_or_replace(Arc::new(worker));
        }
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid chat request");

        let response = router
            .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
            .await;

        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "call_upstream_timeout"
        );
        assert!(!is_retryable_response(&response));
        assert_eq!(
            taken(&prefill_seen).len(),
            1,
            "one attempt on the pair, no replay"
        );
    }

    /// The request end of a caller whose server ends the wait by the clock
    /// (`past_the_request_end`): a minute, longer than a busy test binary
    /// holds a thread, so the end is never met in real time.
    const HELD_REQUEST_END: std::time::Duration = std::time::Duration::from_secs(60);

    /// Moves the caller's clock past `HELD_REQUEST_END`, by hand and at once
    /// (a current-thread runtime): a request timeout up to that end fires
    /// where the server stands, in every run, and no real second is waited.
    async fn past_the_request_end() {
        struct Resumed;
        impl Drop for Resumed {
            fn drop(&mut self) {
                tokio::time::resume();
            }
        }
        tokio::time::pause();
        let _resumed = Resumed;
        tokio::time::advance(HELD_REQUEST_END + std::time::Duration::from_secs(1)).await;
    }

    /// A server whose answer's head and first bytes leave at once and whose
    /// body then breaks off, on every path and method: a worker that dies
    /// mid-answer. The cut comes past a request end of up to
    /// `HELD_REQUEST_END` on the caller's clock (`past_the_request_end`): a
    /// caller that reads the cut against such a request timeout reads the
    /// timeout in every run, not only where a busy test binary holds its
    /// thread. It needs a current-thread runtime whose clock runs: on a
    /// multi-thread runtime, or with the clock paused already
    /// (`start_paused = true`), `tokio::time::pause` panics in the server's
    /// connection task and the caller is told nothing of it.
    pub(super) async fn spawn_cut_body_stub() -> String {
        let app = axum::Router::new().fallback(axum::routing::any(|| async {
            let head = futures_util::stream::iter([Ok::<_, std::io::Error>(Bytes::from_static(
                b"{\"partial\":",
            ))]);
            let cut = futures_util::stream::once(async {
                // The head and the first bytes are read before the cut.
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                past_the_request_end().await;
                Err::<Bytes, std::io::Error>(std::io::Error::other("the engine went away"))
            });
            (
                [(CONTENT_TYPE, "application/json")],
                Body::from_stream(head.chain(cut)),
            )
        }));
        spawn_stub(app).await
    }

    /// Every line this router writes about a call that failed below HTTP
    /// names its worker by the masked address and gives the HTTP client's
    /// reason without the client's URL. The client ends its error text with
    /// the URL it called, query included, after a failed send and a failed
    /// body read alike, so each row registers its failing worker with a
    /// token in the address's query and reads the row's line: three for the
    /// proxied GET, two for the parallel dispatch, four for the decode body
    /// (cut and timed out, with and without logprobs) and two for the
    /// prefill body.
    /// Every row is read to its end, so one run names every line that is
    /// written another way. (The line about a prefill body drained in the
    /// background is written from a detached task, outside this capture.)
    #[tokio::test]
    async fn a_failed_calls_line_names_the_worker_masked_without_the_clients_url() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        use PdSide::{Decode, Prefill};

        // What a row's failing server does: nothing listens at its address;
        // it takes the request and answers nothing in the request's time; its
        // head and first bytes leave and the body breaks off, or never ends.
        #[derive(Clone, Copy, Debug)]
        enum Server {
            Unreachable,
            Silent,
            Cut,
            Stalled,
        }
        use Server::{Cut, Silent, Stalled, Unreachable};

        // The call a row makes: the proxied GET, or one unstreamed chat with
        // the failing server on a side, with logprobs asked or not.
        #[derive(Clone, Copy, Debug)]
        enum Call {
            ProxiedGet,
            Chat(PdSide, bool),
        }
        use Call::{Chat, ProxiedGet};

        const BAD_GATEWAY: StatusCode = StatusCode::BAD_GATEWAY;
        const GATEWAY_TIMEOUT: StatusCode = StatusCode::GATEWAY_TIMEOUT;

        // A row that owes a timeout does not wait for it: its server moves
        // the clock past the request's end where the row owes the timeout.
        // This one takes the request and never answers.
        async fn spawn_silent_stub() -> String {
            let app = axum::Router::new().fallback(axum::routing::any(|| async {
                past_the_request_end().await;
                std::future::pending::<StatusCode>().await
            }));
            spawn_stub(app).await
        }
        // This one's head and first bytes leave at once and its body never
        // ends. The clock moves once the caller had 64 turns of the test's
        // one thread to read them: turns, not time, which a held thread
        // cannot reorder. The count rests on the loopback handing the head
        // over within those turns (each one poll of the driver, no wait):
        // were it handed over later, the timeout would be read at the send
        // and the row would miss its line.
        async fn spawn_stalled_stub() -> String {
            let app = axum::Router::new().fallback(axum::routing::any(|| async {
                let head = futures_util::stream::iter([Ok::<_, std::io::Error>(
                    Bytes::from_static(b"{\"partial\":"),
                )]);
                let stall = futures_util::stream::once(async {
                    for _ in 0..64 {
                        tokio::task::yield_now().await;
                    }
                    past_the_request_end().await;
                    std::future::pending::<Result<Bytes, std::io::Error>>().await
                });
                (
                    [(CONTENT_TYPE, "application/json")],
                    Body::from_stream(head.chain(stall)),
                )
            }));
            spawn_stub(app).await
        }

        // (the line's words, the call, the failing server, the answer)
        let rows = [
            (
                "Failed to proxy request server",
                ProxiedGet,
                Unreachable,
                BAD_GATEWAY,
            ),
            ("Failed to read response body", ProxiedGet, Cut, BAD_GATEWAY),
            (
                "Response body read timed out",
                ProxiedGet,
                Stalled,
                GATEWAY_TIMEOUT,
            ),
            (
                "PD request timed out, both sides aborted",
                Chat(Prefill, false),
                Silent,
                GATEWAY_TIMEOUT,
            ),
            (
                "request failed below HTTP, both sides aborted",
                Chat(Decode, false),
                Unreachable,
                BAD_GATEWAY,
            ),
            (
                "Failed to read decode response",
                Chat(Decode, false),
                Cut,
                BAD_GATEWAY,
            ),
            (
                "Failed to read decode response",
                Chat(Decode, true),
                Cut,
                BAD_GATEWAY,
            ),
            (
                "Decode response timed out",
                Chat(Decode, false),
                Stalled,
                GATEWAY_TIMEOUT,
            ),
            (
                "Decode response timed out",
                Chat(Decode, true),
                Stalled,
                GATEWAY_TIMEOUT,
            ),
            (
                "Error consuming prefill response",
                Chat(Prefill, false),
                Cut,
                StatusCode::OK,
            ),
            (
                "Failed to read prefill response body for logprobs",
                Chat(Prefill, true),
                Cut,
                BAD_GATEWAY,
            ),
        ];

        // No row waits out a real timeout. A busy test binary holds a thread
        // for longer than a second (its log capture is one lock), and a cut,
        // a refused connect, a healthy side's answer or a stalled side's head
        // read behind the hold was read as the request's timeout. Every
        // worker has a request end, as a registered worker's client has: a
        // worker that owes a timeout has it a minute away, where its server
        // meets it by the clock; every other worker has it ten times as far,
        // past the clock step of any row.
        let timed = Arc::new(
            http_client_builder()
                .timeout(HELD_REQUEST_END)
                .build()
                .unwrap(),
        );
        let far = Arc::new(
            http_client_builder()
                .timeout(HELD_REQUEST_END * 10)
                .build()
                .unwrap(),
        );
        let worker_at = |url: String,
                         worker_type: WorkerType,
                         client: &Arc<reqwest::Client>|
         -> Arc<dyn Worker> {
            let worker = BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .runtime_type(RuntimeType::Sglang)
                .http_client(Arc::clone(client))
                .build();
            worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
            Arc::new(worker)
        };

        let mut wrong = Vec::new();
        let mut lines_wanted = Vec::new();
        for (what, call, server, status) in rows {
            let client = match server {
                Silent | Stalled => &timed,
                Unreachable | Cut => &far,
            };
            let (url, _refused) = match server {
                Unreachable => {
                    let refused = RefusedAddress::reserve();
                    (refused.http_url(), Some(refused))
                }
                Silent => (spawn_silent_stub().await, None),
                Cut => (spawn_cut_body_stub().await, None),
                Stalled => (spawn_stalled_stub().await, None),
            };
            let registered = format!("{url}?token=s3cret");
            let answered = match call {
                ProxiedGet => {
                    let worker = worker_at(registered, WorkerType::Prefill, client);
                    PDRouter::proxy_to_worker(&worker, "get_server_info", None, usize::MAX)
                        .await
                        .status()
                }
                Chat(side, logprobs) => {
                    let healthy = healthy_stub(Shape::Parallel, side.partner()).await;
                    let (prefill_url, decode_url) = match side {
                        Prefill => (registered, healthy),
                        Decode => (healthy, registered),
                    };
                    let router = single_attempt_router();
                    for (url, worker_type, failing) in [
                        (prefill_url, WorkerType::Prefill, matches!(side, Prefill)),
                        (decode_url, WorkerType::Decode, matches!(side, Decode)),
                    ] {
                        let client = if failing { client } else { &far };
                        let worker = worker_at(url, worker_type, client);
                        router.worker_registry.register_or_replace(worker);
                    }
                    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
                    let request = serde_json::from_value(json!({
                        "model": "m",
                        "logprobs": logprobs,
                        "messages": [{"role": "user", "content": "hi"}],
                    }))
                    .expect("valid chat request");
                    router
                        .route_chat(None, &tenant, request, UNKNOWN_MODEL_ID)
                        .await
                        .status()
                }
            };
            if answered != status {
                wrong.push(format!(
                    "{what:?} ({call:?} on {server:?}): answered {answered}, not {status}"
                ));
            }
            // The masked address of these workers is the address without its query.
            lines_wanted.push((what, url));
        }

        logs.assert(|lines: &[&str]| {
            let mut wrong = wrong.clone();
            for (what, masked) in &lines_wanted {
                let named: Vec<_> = lines
                    .iter()
                    .filter(|line| line.contains(*what) && line.contains(masked.as_str()))
                    .collect();
                if named.is_empty() {
                    wrong.push(format!("{what:?}: no such line names {masked}"));
                } else if let Some(line) = named.iter().find(|line| line.contains("s3cret")) {
                    wrong.push(format!(
                        "{what:?}: the line carries the client's URL: {line}"
                    ));
                }
            }
            if wrong.is_empty() {
                Ok(())
            } else {
                Err(format!(
                    "{} findings over {} rows:\n{}",
                    wrong.len(),
                    lines_wanted.len(),
                    wrong.join("\n")
                ))
            }
        });
    }

    #[tokio::test]
    async fn messages_and_responses_dispatch_to_their_worker_routes() {
        let (prefill_url, prefill_seen) = spawn_recording_stub("{}").await;
        let (decode_url, decode_seen) = spawn_recording_stub("{}").await;

        let router = create_test_pd_router();
        router
            .worker_registry
            .register_or_replace(Arc::from(create_test_worker(
                prefill_url,
                WorkerType::Prefill,
                true,
            )));
        router
            .worker_registry
            .register_or_replace(Arc::from(create_test_worker(
                decode_url,
                WorkerType::Decode,
                true,
            )));
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let messages: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid messages request");
        let response = router
            .route_messages(None, &tenant, Arc::new(messages), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);

        let responses: ResponsesRequest = serde_json::from_value(json!({
            "model": "m",
            "input": "hi",
        }))
        .expect("valid responses request");
        let response = router
            .route_responses(None, &tenant, responses, UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);

        // Both sides of each dispatch hit the endpoint's exact worker route
        // with bootstrap fields injected into the forwarded JSON.
        for seen in [&prefill_seen, &decode_seen] {
            let seen = seen
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let paths: Vec<&str> = seen.iter().map(|(path, _)| path.as_str()).collect();
            assert_eq!(paths, ["/v1/messages", "/v1/responses"]);
            for (path, body) in seen.iter() {
                for key in ["bootstrap_host", "bootstrap_port", "bootstrap_room"] {
                    assert!(
                        body.get(key).is_some(),
                        "{path} side body is missing injected {key}"
                    );
                }
            }
        }
    }

    /// The pair shapes a rerank answer by the regular router's builder: a
    /// client reads the same rerank object from either router, not the decode
    /// worker's body as it came.
    #[tokio::test]
    async fn rerank_behind_the_pair_answers_the_gateways_rerank_object() {
        let list =
            r#"[{"score":0.25,"document":"a","index":0},{"score":0.75,"document":"b","index":1}]"#;
        let (prefill_url, _) = spawn_recording_stub(list).await;
        let (decode_url, _) = spawn_recording_stub(list).await;
        let router = create_test_pd_router();
        register_pd_pair(&router, prefill_url, decode_url.clone());

        let rerank: RerankRequest = serde_json::from_value(json!({
            "model": "m",
            "query": "q",
            "documents": ["a", "b"],
            "top_k": 1,
            "return_documents": false,
            "rid": "my-rid",
        }))
        .expect("valid rerank request");
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let response = router
            .route_rerank(None, &tenant, rerank, UNKNOWN_MODEL_ID)
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-smg-routed-worker-id"], decode_url);
        let answer = json_of(response).await;
        assert_eq!(answer["object"], "rerank");
        assert_eq!(answer["id"], "my-rid");
        assert_eq!(answer["results"], json!([{"score": 0.75, "index": 1}]));
    }

    #[tokio::test]
    async fn a_side_answer_above_the_payload_limit_reads_502() {
        use crate::routers::common::attempt_ledger::WORKER_BODY_TOO_LARGE;

        const OVER: &str =
            r#"{"object":"response","output":"one side's answer above the payload limit"}"#;
        // The limit fits one side's answer, not the other's. The prefill
        // answer is part of the client's only when logprobs are asked.
        let mut read = Vec::new();
        for (prefill, decode, logprobs, stream) in [
            ("{}", OVER, false, false),
            ("{}", OVER, true, false),
            (OVER, "{}", true, false),
            (OVER, "{}", true, true),
        ] {
            let (prefill_url, _) = spawn_recording_stub(prefill).await;
            let (decode_url, _) = spawn_recording_stub(decode).await;
            let router = PDRouter {
                max_payload_size: 64,
                ..single_attempt_router()
            };
            // A breaker that opens on the first failure shows which worker
            // the 502 is charged to.
            let pair = [
                fragile_worker(prefill_url, WorkerType::Prefill),
                fragile_worker(decode_url, WorkerType::Decode),
            ];
            for worker in &pair {
                router
                    .worker_registry
                    .register_or_replace(Arc::clone(worker));
            }
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

            let chat: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "logprobs": logprobs,
                "stream": stream,
            }))
            .expect("valid chat request");
            let response = router
                .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
                .await;
            read.push((
                response.status(),
                error_code(&response).map(str::to_owned),
                pair.map(|worker| !worker.circuit_breaker_can_execute()),
            ));
        }

        let code = Some(WORKER_BODY_TOO_LARGE.to_owned());
        let refused = |charged: [bool; 2]| (StatusCode::BAD_GATEWAY, code.clone(), charged);
        // Charged, prefill then decode: the side above the limit, alone.
        assert_eq!(
            read,
            [[false, true], [false, true], [true, false], [true, false]].map(refused)
        );
    }

    /// A prefill body cut after its 2xx head is the prefill worker's failure,
    /// and the decode worker beside it is not charged. With logprobs asked
    /// that body is part of the answer and the request reads the side's 502.
    /// Without them the client keeps the decode answer, and the cut stands on
    /// the prefill worker beside the decode's success.
    #[tokio::test]
    async fn a_cut_prefill_body_is_charged_to_the_prefill_worker() {
        let client = Arc::new(
            http_client_builder()
                .timeout(std::time::Duration::from_secs(1))
                .build()
                .unwrap(),
        );
        let mut read = Vec::new();
        for logprobs in [true, false] {
            let prefill_url = faulty_stub(Fault::CutAfterHead).await.0;
            let decode_url = healthy_stub(Shape::Parallel, PdSide::Decode).await;
            let router = single_attempt_router();
            let pair = [
                (prefill_url, WorkerType::Prefill),
                (decode_url, WorkerType::Decode),
            ]
            .map(|(url, worker_type)| {
                let worker = Arc::new(
                    BasicWorkerBuilder::new(url)
                        .worker_type(worker_type)
                        .http_client(Arc::clone(&client))
                        .build(),
                );
                worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
                router
                    .worker_registry
                    .register_or_replace(Arc::clone(&worker) as Arc<dyn Worker>);
                worker
            });
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            let chat: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "logprobs": logprobs,
            }))
            .expect("valid chat request");

            let response = router
                .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
                .await;

            // The failures and the successes each worker's breaker counted.
            let counted = pair.map(|worker| {
                let stats = worker.circuit_breaker.load().stats();
                (stats.total_failures, stats.total_successes)
            });
            read.push((
                response.status(),
                error_code(&response).map(str::to_owned),
                counted,
            ));
        }

        // Prefill then decode: the cut is the prefill worker's alone.
        assert_eq!(
            read,
            [
                (
                    StatusCode::BAD_GATEWAY,
                    Some("prefill_stream_error".to_owned()),
                    [(1, 0), (0, 0)]
                ),
                (StatusCode::OK, None, [(1, 0), (0, 1)]),
            ]
        );
    }

    #[tokio::test]
    async fn both_sides_forward_client_numbers_exactly() {
        let (prefill_url, prefill_seen) = spawn_recording_stub("{}").await;
        let (decode_url, decode_seen) = spawn_recording_stub("{}").await;

        let router = create_test_pd_router();
        for (url, worker_type) in [
            (prefill_url, WorkerType::Prefill),
            (decode_url, WorkerType::Decode),
        ] {
            router
                .worker_registry
                .register_or_replace(Arc::from(create_test_worker(url, worker_type, true)));
        }
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.7,
            "top_p": 0.95,
        }))
        .expect("valid chat request");
        let response = router
            .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);

        // The typed request stores these as f32; 0.95f32 widened to f64 is
        // 0.949999988079071, which is not the number the client sent.
        for seen in [&prefill_seen, &decode_seen] {
            let seen = seen
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (_, body) = &seen[0];
            assert_eq!(body["temperature"], json!(0.7));
            assert_eq!(body["top_p"], json!(0.95));
            assert!(body.get("bootstrap_room").is_some());
        }
    }

    /// SGLang's prefill side, under its default `follow_bootstrap_room`
    /// placement, fails a request whose `bootstrap_room % dp_size` is not the
    /// rank it runs on, so every room of a request routed to a dp-aware
    /// prefill worker is congruent to that worker's rank, single and batched.
    #[tokio::test]
    async fn the_room_is_congruent_to_the_dp_aware_prefill_rank() {
        let (prefill_url, prefill_seen) = spawn_recording_stub("{}").await;
        let (decode_url, decode_seen) = spawn_recording_stub("{}").await;

        let router = create_test_pd_router();
        let prefill = BasicWorkerBuilder::new(prefill_url)
            .worker_type(WorkerType::Prefill)
            .dp_config(3, 4)
            .build();
        prefill.set_status(openai_protocol::worker::WorkerStatus::Ready);
        router
            .worker_registry
            .register_or_replace(Arc::new(prefill));
        router
            .worker_registry
            .register_or_replace(Arc::from(create_test_worker(
                decode_url,
                WorkerType::Decode,
                true,
            )));
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        for request in [
            json!({"text": "hi"}),
            json!({"input_ids": [[1, 2], [3, 4], [5, 6]]}),
        ] {
            for _ in 0..16 {
                let request: GenerateRequest =
                    serde_json::from_value(request.clone()).expect("valid generate request");
                let response = router
                    .route_generate(None, &tenant, request, UNKNOWN_MODEL_ID)
                    .await;
                assert_eq!(response.status(), StatusCode::OK);
            }
        }

        let prefill_seen = taken(&prefill_seen);
        let decode_seen = taken(&decode_seen);
        assert_eq!(prefill_seen.len(), 32);
        assert_eq!(decode_seen.len(), 32);
        for ((_, prefill_body), (_, decode_body)) in prefill_seen.iter().zip(&decode_seen) {
            assert_eq!(
                prefill_body["bootstrap_room"],
                decode_body["bootstrap_room"]
            );
            let rooms: Vec<u64> = match &prefill_body["bootstrap_room"] {
                Value::Array(rooms) => rooms.iter().map(|r| r.as_u64().unwrap()).collect(),
                room => vec![room.as_u64().unwrap()],
            };
            for room in rooms {
                assert!(room <= i64::MAX as u64 && room % 4 == 3, "{room}");
            }
            assert_eq!(prefill_body["routed_dp_rank"], json!(3));
            assert_eq!(decode_body["disagg_prefill_dp_rank"], json!(3));
            assert_eq!(decode_body.get("routed_dp_rank"), None);
        }
    }

    #[tokio::test]
    async fn a_grouped_prefill_pins_only_a_rank_its_bootstrap_room_can_reach() {
        use std::time::Duration;

        use openai_protocol::worker::{ConnectionMode, WorkerGroupKey, WorkerSpec, WorkerStatus};
        use smg_worker::{load::monitor::poll_group_once_for_test, test_support::LoadReaders};

        use crate::{policies::MinimumTokensPolicy, routers::common::snapshot::WorkerMonitor};

        // The least-loaded row (rank 7) is stale. Rank 3 has a higher load
        // but is within the four-rank engine's reported width.
        const LOADS: &str = r#"{"loads":[
            {"dp_rank":7,"num_used_tokens":0,"max_total_num_tokens":1024},
            {"dp_rank":3,"num_used_tokens":80,"max_total_num_tokens":1024}]}"#;
        for (width, expected) in [(Some(4), Some(3)), (None, None)] {
            let (url, prefill_seen) = spawn_recording_stub(LOADS).await;
            let (decode_url, decode_seen) = spawn_recording_stub("{}").await;
            let router = create_test_pd_router();
            let mut spec = WorkerSpec::new(url);
            spec.worker_type = WorkerType::Prefill;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_size = width;
            let prefill = BasicWorkerBuilder::from_spec(spec).build();
            let group = WorkerGroupKey {
                model_id: prefill.model_id().to_owned(),
                worker_type: WorkerType::Prefill,
                connection_mode: ConnectionMode::Http,
            };
            prefill.set_status(WorkerStatus::Ready);
            router
                .worker_registry
                .register_or_replace(Arc::new(prefill));
            router
                .worker_registry
                .register_or_replace(Arc::from(create_test_worker(
                    decode_url,
                    WorkerType::Decode,
                    true,
                )));
            let monitor = Arc::new(WorkerMonitor::new(
                Arc::clone(&router.worker_registry),
                Arc::new(LoadReaders::Aware),
                1,
                false,
                false,
            ));
            poll_group_once_for_test(&monitor, &group, Duration::from_secs(10), Instant::now())
                .await;
            router
                .policy_registry
                .set_dp_rank_policy(Arc::new(MinimumTokensPolicy::new(Some(Arc::clone(
                    &monitor.worker_load_manager,
                )))));
            taken(&prefill_seen);

            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            let request = serde_json::from_value(json!({"input_ids": [[1, 2], [3, 4]]})).unwrap();
            let response = router
                .route_generate(None, &tenant, request, UNKNOWN_MODEL_ID)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            let p = &taken(&prefill_seen)[0].1;
            let d = &taken(&decode_seen)[0].1;
            assert_eq!(p["bootstrap_room"], d["bootstrap_room"]);
            assert_eq!(p["routed_dp_rank"].as_u64(), expected);
            assert_eq!(d["disagg_prefill_dp_rank"].as_u64(), expected);
            if let (Some(width), Some(rank)) = (width, expected) {
                let rooms = p["bootstrap_room"].as_array().unwrap();
                assert_eq!(rooms.len(), 2);
                assert!(rooms
                    .iter()
                    .all(|room| room.as_u64().unwrap() % width as u64 == rank));
            }
        }
    }

    #[tokio::test]
    async fn messages_count_tokens_tracks_load_auth_and_body_failure() {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

        for (client_auth, truncated) in [(None, false), (Some("Bearer client-key"), true)] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("http://{}", listener.local_addr().unwrap()))
                    .worker_type(WorkerType::Prefill)
                    .api_key("worker-key".to_string())
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold: 1,
                        ..Default::default()
                    })
                    .build(),
            );
            worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
            let router = create_test_pd_router();
            router.worker_registry.register_or_replace(worker.clone());
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            let body = serde_json::from_value(json!({"model": "m", "messages": []})).unwrap();
            let mut headers = HeaderMap::new();
            if let Some(auth) = client_auth {
                headers.insert("authorization", HeaderValue::from_static(auth));
            }
            let server = async {
                let (socket, _) = listener.accept().await.unwrap();
                let mut socket = BufReader::new(socket);
                let mut request_headers = String::new();
                loop {
                    let mut line = String::new();
                    socket.read_line(&mut line).await.unwrap();
                    if line == "\r\n" {
                        break;
                    }
                    assert!(!line.is_empty());
                    request_headers.push_str(&line);
                }
                let length: usize = request_headers
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length: "))
                    .unwrap()
                    .parse()
                    .unwrap();
                socket.read_exact(&mut vec![0; length]).await.unwrap();
                assert_eq!(worker.load(), 1);
                let auth = client_auth.unwrap_or("Bearer worker-key");
                assert!(request_headers.contains(&format!("authorization: {auth}\r\n")));
                let length = if truncated { 100 } else { 2 };
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n{{}}"
                );
                socket.write_all(response.as_bytes()).await.unwrap();
                socket.shutdown().await.unwrap();
            };
            let (response, ()) = tokio::time::timeout(ROUND_TRIP_GUARD, async {
                tokio::join!(
                    router.route_messages_count_tokens(
                        Some(&headers),
                        &tenant,
                        body,
                        UNKNOWN_MODEL_ID
                    ),
                    server,
                )
            })
            .await
            .unwrap();
            assert_eq!(
                response.status(),
                if truncated {
                    StatusCode::BAD_GATEWAY
                } else {
                    StatusCode::OK
                }
            );
            assert_eq!(worker.load(), 0);
            assert_eq!(worker.circuit_breaker_can_execute(), !truncated);
        }
    }

    /// The request's own timeout on the count-tokens route is a 504, as on
    /// every other path, whether the worker holds back the head or the body:
    /// the route answers the timeout, not a 502.
    #[tokio::test]
    async fn messages_count_tokens_answers_the_requests_own_timeout_as_504() {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        for head_sent in [false, true] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let client = Arc::new(
                http_client_builder()
                    .timeout(std::time::Duration::from_millis(100))
                    .build()
                    .unwrap(),
            );
            // One recorded failure opens the breaker: a timeout the route
            // did not record against the worker leaves it closed.
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("http://{}", listener.local_addr().unwrap()))
                    .worker_type(WorkerType::Prefill)
                    .http_client(client)
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold: 1,
                        ..Default::default()
                    })
                    .build(),
            );
            worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
            let router = create_test_pd_router();
            router.worker_registry.register_or_replace(worker.clone());
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            let body = serde_json::from_value(json!({"model": "m", "messages": []})).unwrap();
            let (release_tx, release_rx) = oneshot::channel::<()>();
            let server = async {
                let (socket, _) = listener.accept().await.unwrap();
                let mut socket = BufReader::new(socket);
                let mut line = String::new();
                socket.read_line(&mut line).await.unwrap();
                if head_sent {
                    // The head arrives whole; the body stops after one byte.
                    socket
                        .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{")
                        .await
                        .unwrap();
                }
                // The worker holds the rest until the route has answered.
                let _ = release_rx.await;
            };
            let (response, ()) = tokio::time::timeout(ROUND_TRIP_GUARD, async {
                tokio::join!(
                    async {
                        let response = router
                            .route_messages_count_tokens(None, &tenant, body, UNKNOWN_MODEL_ID)
                            .await;
                        let _ = release_tx.send(());
                        response
                    },
                    server,
                )
            })
            .await
            .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::GATEWAY_TIMEOUT,
                "head sent: {head_sent}"
            );
            assert_eq!(worker.load(), 0);
            assert!(
                !worker.circuit_breaker_can_execute(),
                "head sent: {head_sent}: the timeout was not recorded against the worker"
            );
        }
    }

    #[test]
    fn count_tokens_wire_reads_the_text_then_forwards_the_canonical_model() {
        let body: CountMessageTokensRequest = serde_json::from_value(json!({
            "model": "alias",
            "messages": [{"role": "user", "content": "count me"}],
        }))
        .unwrap();
        let expected_text = body.extract_text_for_routing();

        let (text, body) = PDRouter::count_tokens_routing_text(body, true);
        assert_eq!(text.as_deref(), Some(expected_text.as_str()));
        let forwarded: Value = serde_json::from_slice(
            &PDRouter::count_tokens_wire(body.clone(), Some("canonical")).unwrap(),
        )
        .unwrap();
        assert_eq!(forwarded["model"], "canonical");

        let (text, body) = PDRouter::count_tokens_routing_text(body, false);
        assert!(
            text.is_none(),
            "no policy reads the text, so none is extracted"
        );
        let forwarded: Value =
            serde_json::from_slice(&PDRouter::count_tokens_wire(body, None).unwrap()).unwrap();
        assert_eq!(
            forwarded["model"], "alias",
            "without a canonical model the request's own goes on the wire"
        );
    }

    #[tokio::test]
    async fn messages_count_tokens_uses_one_prefill_worker_and_no_bootstrap() {
        let (prefill_url, prefill_seen) = spawn_recording_stub(r#"{"input_tokens":42}"#).await;
        let (decode_url, decode_seen) = spawn_recording_stub("{}").await;

        let router = create_test_pd_router();
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let body = || -> CountMessageTokensRequest {
            serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "context_management": {"edits": []},
                "mcp_servers": [{"type": "url", "name": "tools", "url": "https://example.com"}],
            }))
            .expect("valid count_tokens request")
        };

        // No prefill worker: nothing to count on.
        let response = router
            .route_messages_count_tokens(None, &tenant, body(), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);

        for (url, worker_type) in [
            (prefill_url, WorkerType::Prefill),
            (decode_url, WorkerType::Decode),
        ] {
            router
                .worker_registry
                .register_or_replace(Arc::from(create_test_worker(url, worker_type, true)));
        }
        let response = router
            .route_messages_count_tokens(None, &tenant, body(), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("response body");
        assert_eq!(&bytes[..], br#"{"input_tokens":42}"#);

        let prefill_seen = prefill_seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(prefill_seen.len(), 1);
        let (path, forwarded) = &prefill_seen[0];
        assert_eq!(path, "/v1/messages/count_tokens");
        let original = serde_json::to_value(body()).unwrap();
        for field in ["context_management", "mcp_servers"] {
            assert_eq!(forwarded[field], original[field]);
            assert!(!forwarded[field].is_null());
        }
        assert!(forwarded.get("bootstrap_room").is_none());
        assert!(decode_seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_empty());
    }

    /// What the token count answers by the engine's word, on a prefill pool
    /// whose one worker is open: the count is decided as a single request.
    /// A model that the policy spec in force binds no single-request plan
    /// for is the 501 `no_policy_plan_for_model`. A decision the engine
    /// refuses is the 500 `grand_central_decision_failed`. Neither carries
    /// a retry hint. Each read the count's own 503 `no_prefill_servers`
    /// before. A filter of the spec that keeps nobody keeps
    /// that 503, and so does a prefill pool nobody is in, under each spec.
    /// The gateway's own selection has no like case for the first two: it
    /// reads no spec, and it has no engine to refuse. Its own miss reads
    /// the 503
    /// (`messages_count_tokens_uses_one_prefill_worker_and_no_bootstrap`).
    #[tokio::test]
    async fn a_token_count_is_answered_by_the_engines_word() {
        let answered = |refusing: Refusing, prefills: usize| async move {
            let router = create_test_pd_router();
            for at in 0..prefills {
                // Nothing listens there: the count is refused ahead of any
                // send.
                let url = format!("http://127.0.0.1:{}", 9700 + at);
                let worker = create_test_worker(url, WorkerType::Prefill, true);
                router
                    .worker_registry
                    .register_or_replace(Arc::from(worker));
            }
            refusing.single_on(&router.policy_registry);
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
            let body: CountMessageTokensRequest =
                serde_json::from_value(body).expect("valid count_tokens request");
            let response = router
                .route_messages_count_tokens(None, &tenant, body, UNKNOWN_MODEL_ID)
                .await;
            let code = error::extract_error_code_from_response(&response).to_string();
            let hint = response.headers().contains_key(RETRY_AFTER);
            (response.status(), code, hint)
        };
        let refused = |status: StatusCode, code: &str| (status, code.to_string(), false);

        assert_eq!(
            answered(Refusing::Unbound, 1).await,
            refused(StatusCode::NOT_IMPLEMENTED, "no_policy_plan_for_model")
        );
        assert_eq!(
            answered(Refusing::Faulted, 1).await,
            refused(
                StatusCode::INTERNAL_SERVER_ERROR,
                "grand_central_decision_failed"
            )
        );
        let unavailable = refused(StatusCode::SERVICE_UNAVAILABLE, "no_prefill_servers");
        assert_eq!(answered(Refusing::Nobody, 1).await, unavailable);
        for refusing in [Refusing::Unbound, Refusing::Faulted, Refusing::Nobody] {
            assert_eq!(answered(refusing, 0).await, unavailable, "{refusing:?}");
        }
    }

    /// A token count states its caller to Grand Central, as the single
    /// router's count does. The tenant's own profile takes the counts of its
    /// tenant, and the bands' profile another tenant's count in a band over
    /// `default`. The count charges no tenant all the same.
    #[tokio::test]
    async fn a_token_count_is_decided_by_the_binding_its_caller_names() {
        let (prefill_url, _seen) = spawn_recording_stub(r#"{"input_tokens":42}"#).await;
        let router = create_test_pd_router();
        let prefill = create_test_worker(prefill_url, WorkerType::Prefill, true);
        router
            .worker_registry
            .register_or_replace(Arc::from(prefill));
        let said = callers_engine_on(&router.policy_registry);
        let interactive = asking("interactive");
        for (tenant, headers, profile) in [
            (OWN_TENANT, None, "own"),
            ("auth:other", None, "rest"),
            ("auth:other", Some(&interactive), "high"),
        ] {
            let meta = TenantRequestMeta::new(TenantKey::new(tenant));
            let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
            let body: CountMessageTokensRequest =
                serde_json::from_value(body).expect("valid count_tokens request");
            let count = router.route_messages_count_tokens(headers, &meta, body, UNKNOWN_MODEL_ID);
            assert_eq!(count.await.status(), StatusCode::OK, "{tenant}");
            let said = std::mem::take(&mut *said.lock().expect("the profiles said"));
            assert_eq!(said, [profile], "{tenant}");
        }
    }

    /// A token count's refusal is the count's own. Both changed answers
    /// name the model the count was routed under. The 501's line is written
    /// under the count's function: under the pair route's it pointed an
    /// operator at the dual dispatch, which a count never reaches. The 500
    /// is no refusal the router reports, so it writes no such line.
    #[tokio::test]
    async fn a_token_counts_refusal_names_its_own_model_and_function() {
        /// The `function` of each refusal line this thread writes: the
        /// events that name one.
        struct RefusalFunctions(Arc<std::sync::Mutex<Vec<String>>>);

        impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for RefusalFunctions {
            fn on_event(
                &self,
                event: &tracing::Event<'_>,
                _ctx: tracing_subscriber::layer::Context<'_, S>,
            ) {
                struct Function(String);
                impl tracing::field::Visit for Function {
                    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                        if field.name() == "function" {
                            value.clone_into(&mut self.0);
                        }
                    }

                    fn record_debug(&mut self, _: &tracing::field::Field, _: &dyn std::fmt::Debug) {
                    }
                }
                if event.metadata().fields().field("function").is_some() {
                    let mut function = Function(String::new());
                    event.record(&mut function);
                    self.0.lock().unwrap().push(function.0);
                }
            }
        }

        // A model of the case's own: its refusal lines share no allowance
        // with another case's.
        const COUNTED: &str = "a-counted-model";
        let functions = Arc::new(std::sync::Mutex::new(Vec::new()));
        let _subscriber = test_subscriber(RefusalFunctions(Arc::clone(&functions)));
        let answered = |refusing: Refusing| async move {
            let router = create_test_pd_router();
            // Nothing listens there: the count is refused ahead of any send.
            let worker = BasicWorkerBuilder::new("http://127.0.0.1:9710")
                .worker_type(WorkerType::Prefill)
                .model(ModelCard::new(COUNTED))
                .build();
            worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
            router.worker_registry.register(Arc::new(worker)).unwrap();
            refusing.single_on(&router.policy_registry);
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            let body = json!({"model": COUNTED, "messages": [{"role": "user", "content": "hi"}]});
            let body: CountMessageTokensRequest =
                serde_json::from_value(body).expect("valid count_tokens request");
            let response = router
                .route_messages_count_tokens(None, &tenant, body, COUNTED)
                .await;
            error_message(response).await
        };

        assert_eq!(
            answered(Refusing::Unbound).await,
            format!("the policy spec in force binds no single-request plan for model '{COUNTED}'")
        );
        assert_eq!(
            answered(Refusing::Faulted).await,
            format!("Grand Central made no decision for model '{COUNTED}'. The fault is the gateway's own.")
        );
        assert_eq!(
            *functions.lock().unwrap(),
            ["PDRouter::route_messages_count_tokens"]
        );
    }

    /// The count route asks the pair's text question, and its request is
    /// decided as a single one over the prefill pool: by the model's main
    /// policy under the classic policies, by the binding of single requests
    /// under Grand Central. Beside a cache-aware main policy with
    /// round-robin sides the two sides read no text. So neither kind builds
    /// the count's text, and both place it on the same worker, the one that
    /// holds less.
    #[tokio::test]
    async fn a_count_beside_quiet_sides_is_placed_with_no_text_under_either_kind() {
        use smg_grand_central::document::AppliedSpec;

        use crate::{
            config::types::{RouterConfig, RoutingMode},
            policies::Side,
        };

        let settings = RouterConfig {
            mode: RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: Some(PolicyConfig::RoundRobin),
                decode_policy: Some(PolicyConfig::RoundRobin),
            },
            policy: PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096),
            ..Default::default()
        };
        let classic = PolicyRegistry::new(settings.policy.clone());
        let engine = PolicyRegistry::for_engine(
            settings.policy.clone(),
            settings.routing_key_override.clone(),
        );
        let document = settings.policy_document().expect("the settings' document");
        engine_on(
            &engine,
            AppliedSpec::validate(&document).expect("a valid document"),
        );
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let body = || -> CountMessageTokensRequest {
            serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "count me"}],
            }))
            .expect("valid count_tokens request")
        };
        for (kind, policies) in [("classic", classic), ("engine", engine)] {
            // The router factory names each side's policy at the start.
            for side in [Side::Prefill, Side::Decode] {
                policies.set_side_policy(side, &PolicyConfig::RoundRobin);
            }
            let router = PDRouter {
                policy_registry: Arc::new(policies),
                ..create_test_pd_router()
            };
            let reads = router.policies_need_request_text();
            let (text, _) = PDRouter::count_tokens_routing_text(body(), reads);
            assert!(text.is_none(), "{kind}: the two sides read no text");

            let (busy_url, busy_seen) = spawn_recording_stub(r#"{"input_tokens":42}"#).await;
            let (idle_url, idle_seen) = spawn_recording_stub(r#"{"input_tokens":42}"#).await;
            let busy: Arc<dyn Worker> =
                Arc::from(create_test_worker(busy_url, WorkerType::Prefill, true));
            let idle: Arc<dyn Worker> =
                Arc::from(create_test_worker(idle_url, WorkerType::Prefill, true));
            for _ in 0..3 {
                busy.increment_load();
            }
            for worker in [busy, idle] {
                router.worker_registry.register_or_replace(worker);
            }
            let response = router
                .route_messages_count_tokens(None, &tenant, body(), UNKNOWN_MODEL_ID)
                .await;
            assert_eq!(response.status(), StatusCode::OK, "{kind}");
            let arrived = [&busy_seen, &idle_seen].map(|seen| {
                seen.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .len()
            });
            assert_eq!(arrived, [0, 1], "{kind}: the worker that holds less");
        }
    }

    /// The prefill/decode relay renders no prompt either: `max_tokens: 0` is
    /// refused with the 400 naming the field before any side is dispatched, and
    /// neither worker sees the request; a positive `max_tokens` takes both sides.
    #[tokio::test]
    async fn max_tokens_zero_is_refused_before_the_prefill_decode_dispatch() {
        let (prefill_url, prefill_seen) = spawn_recording_stub("{}").await;
        let (decode_url, decode_seen) = spawn_recording_stub("{}").await;

        let router = create_test_pd_router();
        for (url, worker_type) in [
            (prefill_url, WorkerType::Prefill),
            (decode_url, WorkerType::Decode),
        ] {
            router
                .worker_registry
                .register_or_replace(Arc::from(create_test_worker(url, worker_type, true)));
        }
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let request = |max_tokens: u32| -> CreateMessageRequest {
            serde_json::from_value(json!({
                "model": "m",
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .expect("valid messages request")
        };

        let response = router
            .route_messages(None, &tenant, Arc::new(request(0)), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "max_tokens_zero_not_relayed"
        );
        for seen in [&prefill_seen, &decode_seen] {
            assert!(seen
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty());
        }

        let response = router
            .route_messages(None, &tenant, Arc::new(request(16)), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        for seen in [&prefill_seen, &decode_seen] {
            let seen = seen
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0].0, "/v1/messages");
        }
    }

    /// Serves `app` on an ephemeral loopback port.
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    pub(super) async fn spawn_stub(app: axum::Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    fn register_pd_pair(router: &PDRouter, prefill_url: String, decode_url: String) {
        for (url, worker_type) in [
            (prefill_url, WorkerType::Prefill),
            (decode_url, WorkerType::Decode),
        ] {
            router
                .worker_registry
                .register_or_replace(Arc::from(create_test_worker(url, worker_type, true)));
        }
    }

    /// The public probe masks both addresses even when a connection fails.
    #[tokio::test]
    async fn health_generate_names_the_pair_it_tried_with_masked_addresses() {
        async fn probe(prefill: &str, decode: &str) -> (StatusCode, String) {
            let with_secrets = |url: &str| {
                let with_password = url.replacen("http://", "http://user:s3cret@", 1);
                format!("{with_password}/?token=s3cret")
            };
            let router = create_test_pd_router();
            register_pd_pair(&router, with_secrets(prefill), with_secrets(decode));
            let request = Request::builder().body(Body::empty()).unwrap();
            let response = tokio::time::timeout(ROUND_TRIP_GUARD, router.health_generate(request))
                .await
                .expect("the probe answers");
            let status = response.status();
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            (status, String::from_utf8(body.to_vec()).unwrap())
        }
        let answering = |status: StatusCode| {
            let answer = move |req: Request| async move {
                assert_eq!(req.uri().query(), Some("token=s3cret"));
                status
            };
            spawn_stub(axum::Router::new().route("/health_generate", axum::routing::get(answer)))
        };
        let (healthy_prefill, healthy_decode) = (
            answering(StatusCode::OK).await,
            answering(StatusCode::OK).await,
        );
        let (failing_prefill, failing_decode) = (
            answering(StatusCode::INTERNAL_SERVER_ERROR).await,
            answering(StatusCode::INTERNAL_SERVER_ERROR).await,
        );
        let (refused_prefill, refused_decode) =
            (RefusedAddress::reserve(), RefusedAddress::reserve());
        let (refused_prefill, refused_decode) =
            (refused_prefill.http_url(), refused_decode.http_url());

        let mut carrying = Vec::new();
        for (prefill, decode, wanted) in [
            (&healthy_prefill, &healthy_decode, StatusCode::OK),
            (
                &failing_prefill,
                &refused_decode,
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                &refused_prefill,
                &failing_decode,
                StatusCode::SERVICE_UNAVAILABLE,
            ),
        ] {
            let (status, body) = probe(prefill, decode).await;
            assert_eq!(status, wanted, "{body}");
            if body.contains("s3cret") {
                carrying.push(body);
                continue;
            }
            for side in [prefill, decode] {
                let masked = side.replacen("http://", "http://***@", 1);
                assert!(body.contains(&masked), "{masked} is not named in: {body}");
            }
            // The side that refused the connection is answered with the
            // transport's reason after the client's own words.
            if wanted == StatusCode::SERVICE_UNAVAILABLE {
                assert!(
                    body.contains(" error: error sending request: "),
                    "the refused side is answered without its reason: {body}"
                );
            }
        }
        assert!(
            carrying.is_empty(),
            "bodies of the probe that carry the secret: {carrying:#?}"
        );
    }

    fn streaming_chat() -> ChatCompletionRequest {
        serde_json::from_value(json!({
            "model": "m",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid chat request")
    }

    const DECODE_SSE: &str = "data: {\"choices\":[]}\n\ndata: [DONE]\n\n";

    /// Reports on drop whether the prefill SSE body was read to its end. A
    /// body dropped early means the gateway closed the prefill connection.
    struct PrefillBodyProbe {
        completed: bool,
        report: Option<oneshot::Sender<bool>>,
    }

    impl PrefillBodyProbe {
        fn mark_completed(&mut self) {
            self.completed = true;
        }
    }

    impl Drop for PrefillBodyProbe {
        fn drop(&mut self) {
            if let Some(report) = self.report.take() {
                let _ = report.send(self.completed);
            }
        }
    }

    #[tokio::test]
    async fn stream_commits_on_decode_head_and_drains_prefill_body() {
        check_prefill_drain(false).await;
        check_prefill_drain(true).await;
    }

    /// On the early-commit path the drain owns the prefill outcome: the
    /// attempt's status (the decode's 2xx) must not reset the failures the
    /// drain records, or a prefill whose body keeps failing never trips a
    /// breaker with a threshold above one.
    #[test]
    fn a_drained_prefill_outcome_is_not_overwritten_by_the_attempt_status() {
        let breaker = CircuitBreakerConfig {
            failure_threshold: 2,
            ..Default::default()
        };
        let worker = |name: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(format!("http://{name}:8000"))
                    .worker_type(worker_type)
                    .circuit_breaker_config(breaker.clone())
                    .build(),
            )
        };
        let decode = worker("decode", WorkerType::Decode);
        for (outcome, trips) in [
            (PrefillOutcome::Drained, true),
            (PrefillOutcome::FromStatus, false),
        ] {
            let prefill = worker("prefill", WorkerType::Prefill);
            for _ in 0..2 {
                // What the drain records when the prefill body fails.
                prefill.record_outcome(StatusCode::BAD_GATEWAY.as_u16());
                PDRouter::record_attempt_outcomes(
                    &AttemptLedger::default(),
                    prefill.as_ref(),
                    decode.as_ref(),
                    StatusCode::OK,
                    outcome,
                    false,
                    None,
                );
            }
            assert_eq!(!prefill.circuit_breaker_can_execute(), trips, "{outcome:?}");
        }
        assert!(decode.circuit_breaker_can_execute());
    }

    /// Streaming /v1/messages takes the same early commit as chat: the client
    /// stream starts on the decode head while the prefill body is still open.
    #[tokio::test]
    async fn stream_messages_commits_on_the_decode_head() {
        let guard = std::time::Duration::from_secs(60);
        let release = Arc::new(tokio::sync::Notify::new());
        let prefill_release = Arc::clone(&release);
        let prefill = axum::Router::new().route(
            "/v1/messages",
            axum::routing::post(move || {
                let release = Arc::clone(&prefill_release);
                async move {
                    let body = futures_util::stream::unfold(
                        (0u8, release),
                        move |(step, release)| async move {
                            match step {
                                0 => Some((
                                    Ok::<_, std::io::Error>(Bytes::from_static(b": keepalive\n\n")),
                                    (1, release),
                                )),
                                1 => {
                                    release.notified().await;
                                    Some((Ok(Bytes::from_static(b"data: {}\n\n")), (2, release)))
                                }
                                _ => None,
                            }
                        },
                    );
                    (
                        [(CONTENT_TYPE, "text/event-stream")],
                        Body::from_stream(body),
                    )
                }
            }),
        );
        let decode = axum::Router::new().route(
            "/v1/messages",
            axum::routing::post(|| async { ([(CONTENT_TYPE, "text/event-stream")], DECODE_SSE) }),
        );
        let router = create_test_pd_router();
        let prefill: Arc<dyn Worker> = Arc::from(create_test_worker(
            spawn_stub(prefill).await,
            WorkerType::Prefill,
            true,
        ));
        let decode: Arc<dyn Worker> = Arc::from(create_test_worker(
            spawn_stub(decode).await,
            WorkerType::Decode,
            true,
        ));
        router.worker_registry.register_or_replace(prefill.clone());
        router.worker_registry.register_or_replace(decode.clone());
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 16,
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid messages request");

        let response = tokio::time::timeout(
            guard,
            router.route_messages(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID),
        )
        .await
        .expect("the client stream must not wait for the prefill body");
        assert_eq!(response.status(), StatusCode::OK);
        let body = tokio::time::timeout(
            guard,
            axum::body::to_bytes(response.into_body(), usize::MAX),
        )
        .await
        .expect("decode stream must complete while prefill is still open")
        .expect("response body");
        assert_eq!(&body[..], DECODE_SSE.as_bytes());
        assert_eq!(
            prefill.load(),
            1,
            "the prefill guard is held until its body drains"
        );
        release.notify_one();
        tokio::time::timeout(guard, async {
            while prefill.load() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("prefill load must be released after draining");
        assert!(prefill.circuit_breaker_can_execute());
    }

    async fn check_prefill_drain(fail_body: bool) {
        let release = Arc::new(tokio::sync::Notify::new());
        let (report_tx, report_rx) = oneshot::channel();
        let report_tx = Arc::new(std::sync::Mutex::new(Some(report_tx)));
        let prefill_release = Arc::clone(&release);
        // Prefill answers 200 at once but holds its body open until released,
        // like an engine that streams only once prefill and KV transfer end.
        let prefill = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move || {
                let release = Arc::clone(&prefill_release);
                let probe = PrefillBodyProbe {
                    completed: false,
                    report: report_tx.lock().unwrap().take(),
                };
                async move {
                    let body = futures_util::stream::unfold(
                        (0u8, probe, release),
                        move |(step, mut probe, release)| async move {
                            match step {
                                0 => Some((
                                    Ok::<_, std::io::Error>(Bytes::from_static(b": keepalive\n\n")),
                                    (1, probe, release),
                                )),
                                1 => {
                                    release.notified().await;
                                    if fail_body {
                                        return Some((
                                            Err(std::io::Error::other("prefill body failed")),
                                            (2, probe, release),
                                        ));
                                    }
                                    Some((
                                        Ok(Bytes::from_static(b"data: [DONE]\n\n")),
                                        (2, probe, release),
                                    ))
                                }
                                _ => {
                                    probe.mark_completed();
                                    None
                                }
                            }
                        },
                    );
                    (
                        [(CONTENT_TYPE, "text/event-stream")],
                        Body::from_stream(body),
                    )
                }
            }),
        );
        let decode = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(|| async { ([(CONTENT_TYPE, "text/event-stream")], DECODE_SSE) }),
        );
        let router = create_test_pd_router();
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(spawn_stub(prefill).await)
                .worker_type(WorkerType::Prefill)
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..Default::default()
                })
                .build(),
        );
        prefill.set_status(openai_protocol::worker::WorkerStatus::Ready);
        let decode: Arc<dyn Worker> = Arc::from(create_test_worker(
            spawn_stub(decode).await,
            WorkerType::Decode,
            true,
        ));
        router.worker_registry.register_or_replace(prefill.clone());
        router.worker_registry.register_or_replace(decode.clone());
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let response = tokio::time::timeout(
            ROUND_TRIP_GUARD,
            router.route_chat(None, &tenant, Arc::new(streaming_chat()), UNKNOWN_MODEL_ID),
        )
        .await
        .expect("the client stream must not wait for the prefill body");
        assert_eq!(response.status(), StatusCode::OK);
        let body = tokio::time::timeout(
            ROUND_TRIP_GUARD,
            axum::body::to_bytes(response.into_body(), usize::MAX),
        )
        .await
        .expect("decode stream must complete while prefill is still open")
        .expect("response body");
        assert_eq!(&body[..], DECODE_SSE.as_bytes());
        assert_eq!(prefill.load(), 1);
        assert_eq!(decode.load(), 0);

        release.notify_one();
        let completed = tokio::time::timeout(ROUND_TRIP_GUARD, report_rx)
            .await
            .expect("prefill body must be released")
            .expect("probe report");
        assert_eq!(completed, !fail_body);
        tokio::time::timeout(ROUND_TRIP_GUARD, async {
            while prefill.load() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("prefill load must be released after draining");
        assert_eq!(prefill.circuit_breaker_can_execute(), !fail_body);
    }

    #[tokio::test]
    async fn stream_prefill_error_head_is_not_committed() {
        let prefill = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(|| async {
                (StatusCode::SERVICE_UNAVAILABLE, r#"{"error":"busy"}"#)
            }),
        );
        let decode = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(|| async { ([(CONTENT_TYPE, "text/event-stream")], DECODE_SSE) }),
        );
        let mut router = create_test_pd_router();
        router.retry_config.max_retries = 1;
        register_pd_pair(&router, spawn_stub(prefill).await, spawn_stub(decode).await);
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let response = router
            .route_chat(None, &tenant, Arc::new(streaming_chat()), UNKNOWN_MODEL_ID)
            .await;

        // A prefill 5xx stays a status the retry layer and the client can act
        // on, not a 200 carrying an in-band stream error.
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    /// The pair's last retryable answer, once the request's retries are
    /// spent, is the request's failure: counted once in the router error
    /// family beside the exhaustion counters, as the regular router counts
    /// its own. One attempt here (retries off), ended by the prefill side's
    /// 503.
    #[test]
    fn an_exhausted_requests_last_retryable_answer_counts_as_its_error() {
        use crate::observability::metrics::test_support::render_with_recorder;

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let rendered = render_with_recorder(|| {
            runtime.block_on(async {
                let prefill = axum::Router::new().route(
                    "/v1/chat/completions",
                    axum::routing::post(|| async {
                        (StatusCode::SERVICE_UNAVAILABLE, r#"{"error":"busy"}"#)
                    }),
                );
                let decode = axum::Router::new().route(
                    "/v1/chat/completions",
                    axum::routing::post(|| async {
                        ([(CONTENT_TYPE, "text/event-stream")], DECODE_SSE)
                    }),
                );
                let mut router = create_test_pd_router();
                router.retry_config.max_retries = 1;
                register_pd_pair(&router, spawn_stub(prefill).await, spawn_stub(decode).await);
                let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

                let response = router
                    .route_chat(None, &tenant, Arc::new(streaming_chat()), UNKNOWN_MODEL_ID)
                    .await;
                assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            });
        });
        let errors: Vec<&str> = rendered
            .lines()
            .filter(|line| line.starts_with("smg_router_request_errors_total{"))
            .collect();
        assert!(
            errors.iter().any(|line| {
                line.contains("router_type=\"http\"")
                    && line.contains("backend_type=\"pd\"")
                    && line.contains("endpoint=\"chat\"")
                    && line.contains("error_type=\"backend_error\"")
                    && line.ends_with(" 1")
            }),
            "the request's last answer counts once as its error:\n{rendered}"
        );
        assert_eq!(errors.len(), 1, "one sample, one label set:\n{rendered}");
        assert!(
            rendered.lines().any(|line| {
                line.starts_with("smg_worker_retries_exhausted_total{")
                    && line.contains("worker_type=\"prefill\"")
                    && line.contains("endpoint=\"chat\"")
                    && line.ends_with(" 1")
            }),
            "{rendered}"
        );
    }

    #[tokio::test]
    async fn vllm_pd_dispatches_sequentially_with_nixl_relay() {
        let (prefill_url, prefill_seen) = spawn_recording_stub(
            r#"{"kv_transfer_params":{"remote_engine_id":"eng0","remote_block_ids":[1,2]}}"#,
        )
        .await;
        let (decode_url, decode_seen) =
            spawn_recording_stub(r#"{"object":"chat.completion"}"#).await;

        let router = create_test_pd_router();
        for worker in sequential_pair(prefill_url, decode_url) {
            router.worker_registry.register_or_replace(worker);
        }
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 50,
            "top_p": 0.95,
            "stream_options": {"include_usage": true},
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid chat request");
        let response = router
            .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);

        // Prefill side: sanitized to a one-token unstreamed probe, tagged with
        // the NIXL handoff params.
        let prefill_seen = prefill_seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(prefill_seen.len(), 1, "exactly one prefill request");
        let (path, body) = &prefill_seen[0];
        assert_eq!(path, "/v1/chat/completions");
        assert_eq!(body.get("max_tokens"), Some(&Value::from(1)));
        assert_eq!(body.get("top_p"), Some(&json!(0.95)));
        assert_eq!(body.get("stream"), Some(&Value::Bool(false)));
        assert_eq!(body.get("stream_options"), None);
        assert_eq!(
            body.pointer("/kv_transfer_params/do_remote_decode"),
            Some(&Value::Bool(true))
        );

        // Decode side: original sampling, carrying the params the prefill
        // engine returned — proof the sides ran sequentially.
        let decode_seen = decode_seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(decode_seen.len(), 1, "exactly one decode request");
        let (path, body) = &decode_seen[0];
        assert_eq!(path, "/v1/chat/completions");
        assert_eq!(body.get("max_tokens"), Some(&Value::from(50)));
        assert_eq!(body.get("top_p"), Some(&json!(0.95)));
        assert_eq!(
            body.pointer("/kv_transfer_params/remote_engine_id"),
            Some(&Value::from("eng0"))
        );
        assert_eq!(body.get("bootstrap_room"), None, "no bootstrap on vLLM PD");
    }

    /// Every request a Mooncake pair's two sides are sent for `chat`, the
    /// prefill side's first. The prefill engine's id was discovered
    /// (`engine_id`) or was not, and its server answers with handoff params
    /// of its own, which neither Mooncake form relays.
    async fn mooncake_pair_sees(engine_id: Option<&str>, chat: Value) -> [Vec<(String, Value)>; 2] {
        let (prefill_url, prefill_seen) =
            spawn_recording_stub(r#"{"kv_transfer_params":{"remote_engine_id":"its-own"}}"#).await;
        let (decode_url, decode_seen) =
            spawn_recording_stub(r#"{"object":"chat.completion"}"#).await;
        let mut prefill = BasicWorkerBuilder::new(prefill_url)
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Vllm)
            .kv_connector("MooncakeConnector")
            .bootstrap_port(Some(9123));
        if let Some(engine_id) = engine_id {
            prefill = prefill.kv_engine_id(engine_id);
        }
        let decode = BasicWorkerBuilder::new(decode_url)
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Vllm);
        let router = create_test_pd_router();
        for worker in [prefill.build(), decode.build()] {
            worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
            router.worker_registry.register_or_replace(Arc::new(worker));
        }
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let chat: ChatCompletionRequest = serde_json::from_value(chat).expect("valid chat request");
        let response = router
            .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        [taken(&prefill_seen), taken(&decode_seen)]
    }

    /// What a Mooncake pair's two sides are sent for one chat request of one
    /// choice, the prefill body first.
    async fn sent_to_a_mooncake_pair(engine_id: Option<&str>) -> [Value; 2] {
        let chat = json!({
            "model": "m",
            "max_tokens": 50,
            "messages": [{"role": "user", "content": "hi"}],
        });
        let [prefill, decode] = mooncake_pair_sees(engine_id, chat).await;
        [(prefill, "prefill"), (decode, "decode")].map(|(mut requests, side)| {
            assert_eq!(requests.len(), 1, "exactly one {side} request");
            let (path, body) = requests.remove(0);
            assert_eq!(path, "/v1/chat/completions", "{side}");
            body
        })
    }

    /// A Mooncake pair whose prefill engine's id was discovered: one minted
    /// transfer id goes to both sides. The prefill side pins its blocks
    /// under it; the decode side pulls them by it from the prefill engine's
    /// bootstrap address.
    #[tokio::test]
    async fn vllm_pd_mooncake_mints_one_transfer_id_for_both_sides() {
        let [prefill, decode] = sent_to_a_mooncake_pair(Some("eng0")).await;
        let transfer_id = prefill
            .pointer("/kv_transfer_params/transfer_id")
            .and_then(Value::as_str)
            .expect("a transfer id on the prefill side");
        assert!(transfer_id.starts_with("xfer-"), "{transfer_id}");
        assert_eq!(
            prefill.get("kv_transfer_params"),
            Some(&json!({
                "do_remote_decode": true,
                "do_remote_prefill": false,
                "transfer_id": transfer_id,
            }))
        );
        assert_eq!(
            decode.get("kv_transfer_params"),
            Some(&json!({
                "do_remote_decode": false,
                "do_remote_prefill": true,
                "transfer_id": transfer_id,
                "remote_engine_id": "eng0",
                "remote_bootstrap_addr": "http://127.0.0.1:9123",
            }))
        );
    }

    /// A Mooncake pair whose prefill engine's id was not discovered: nothing
    /// is minted, neither side carries handoff params, and the gateway warns
    /// that the decode side recomputes the prompt.
    #[tokio::test]
    #[tracing_test::traced_test]
    async fn vllm_pd_mooncake_without_an_engine_id_sends_no_handoff_params() {
        let [prefill, decode] = sent_to_a_mooncake_pair(None).await;
        assert_eq!(prefill.get("kv_transfer_params"), None);
        assert_eq!(decode.get("kv_transfer_params"), None);
        assert!(logs_contain(
            "Mooncake without a discovered kv_engine_id cannot be minted for"
        ));
    }

    /// A fan-out request skips the prefill side, so nothing is minted for it
    /// whatever the pair. Only a pair whose engine id was not discovered is
    /// warned about: the other pair's id is there.
    #[tokio::test]
    async fn vllm_pd_mooncake_fanout_warns_only_without_an_engine_id() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        // The discovered pair goes first: a test's log only grows.
        for (engine_id, warned) in [(Some("eng0"), false), (None, true)] {
            let chat = json!({
                "model": "m",
                "n": 2,
                "max_tokens": 50,
                "messages": [{"role": "user", "content": "hi"}],
            });
            let [prefill, decode] = mooncake_pair_sees(engine_id, chat).await;
            assert!(prefill.is_empty(), "{engine_id:?}: no prefill side");
            assert_eq!(decode.len(), 1, "{engine_id:?}: one decode request");
            assert_eq!(decode[0].1.get("kv_transfer_params"), None, "{engine_id:?}");
            assert_eq!(
                logs.contain("Mooncake without a discovered kv_engine_id cannot be minted for"),
                warned,
                "{engine_id:?}: the warning that names a missing engine id"
            );
        }
    }

    #[tokio::test]
    async fn vllm_pd_fanout_skips_the_prefill_side() {
        let (prefill_url, prefill_seen) = spawn_recording_stub("{}").await;
        let (decode_url, decode_seen) =
            spawn_recording_stub(r#"{"object":"chat.completion"}"#).await;

        let router = create_test_pd_router();
        for worker in sequential_pair(prefill_url, decode_url) {
            router.worker_registry.register_or_replace(worker);
        }
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "n": 2,
            "max_tokens": 50,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid chat request");
        let response = router
            .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);

        // The single-consumer KV handoff cannot serve an n>1 fan-out, so the
        // prefill side is skipped entirely rather than burned for nothing.
        let prefill_seen = prefill_seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(
            prefill_seen.is_empty(),
            "prefill side must not be contacted"
        );

        let decode_seen = decode_seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(decode_seen.len(), 1, "exactly one decode request");
        let (_, body) = &decode_seen[0];
        assert_eq!(body.get("n"), Some(&Value::from(2)));
        assert_eq!(body.get("kv_transfer_params"), None);
    }

    type Seen = Arc<std::sync::Mutex<Vec<(String, Value)>>>;

    /// What the MoRI-IO producer stub answers a prefill side with.
    #[derive(Debug, Clone, Copy)]
    enum StubHandoff {
        /// The handoff a vLLM 0.30 producer returns, under the minted id.
        Minted,
        /// The same handoff under another request's transfer id.
        Foreign,
        /// No kv_transfer_params at all.
        Missing,
        /// The minted handoff, naming a notify port the prefill is not labeled with.
        OtherNotifyPort,
        /// The minted handoff with its block ids as a string.
        MalformedBlockIds,
        /// The minted handoff naming another address of the prefill engine
        /// than its label, with the labeled ports.
        OtherHost,
    }

    fn stub_handoff(transfer_id: &Value) -> Value {
        json!({
            "do_remote_prefill": true, "do_remote_decode": false,
            "remote_block_ids": [[7, 8]], "remote_engine_id": "10.0.0.1:6301",
            "remote_host": "10.0.0.1", "remote_handshake_port": "6301",
            "remote_notify_port": "61005", "tp_size": 2,
            "transfer_id": transfer_id,
        })
    }

    /// A MoRI-IO producer stub that records each request it answers.
    async fn spawn_moriio_prefill_stub(handoff: StubHandoff) -> (String, Seen) {
        let seen: Seen = Arc::default();
        let log = Arc::clone(&seen);
        let app = axum::Router::new().fallback(axum::routing::any(move |req: Request| {
            let log = Arc::clone(&log);
            async move {
                let path = req.uri().path().to_string();
                let bytes = axum::body::to_bytes(req.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                let minted = body
                    .pointer("/kv_transfer_params/transfer_id")
                    .cloned()
                    .unwrap_or(Value::Null);
                let reply = match handoff {
                    StubHandoff::Minted => json!({"kv_transfer_params": stub_handoff(&minted)}),
                    StubHandoff::Foreign => {
                        json!({"kv_transfer_params": stub_handoff(&json!("tx-foreign"))})
                    }
                    StubHandoff::Missing => json!({}),
                    StubHandoff::OtherNotifyPort => {
                        let mut params = stub_handoff(&minted);
                        params["remote_notify_port"] = json!("61006");
                        json!({"kv_transfer_params": params})
                    }
                    StubHandoff::MalformedBlockIds => {
                        let mut params = stub_handoff(&minted);
                        params["remote_block_ids"] = json!("7,8");
                        json!({"kv_transfer_params": params})
                    }
                    StubHandoff::OtherHost => {
                        let mut params = stub_handoff(&minted);
                        params["remote_host"] = json!("10.9.9.9");
                        params["remote_engine_id"] = json!("10.9.9.9:6301");
                        json!({"kv_transfer_params": params})
                    }
                };
                log.lock().unwrap().push((path, body));
                axum::Json(reply)
            }
        }));
        (spawn_stub(app).await, seen)
    }

    /// Register a MoRI-IO pair; a `None` prefill mode registers a prefill
    /// worker without any KV connector.
    fn register_moriio_pair(
        router: &PDRouter,
        prefill: (String, Option<&str>),
        decode: (String, &str),
    ) {
        register_moriio_pair_with(router, prefill, decode, &[]);
    }

    pub(super) const CONCURRENT_WRITE: (&str, &str) = ("moriio_write_dispatch", "concurrent");

    /// As [`register_moriio_pair`], with extra labels on the decode worker.
    pub(super) fn register_moriio_pair_with(
        router: &PDRouter,
        (prefill_url, prefill_mode): (String, Option<&str>),
        (decode_url, decode_mode): (String, &str),
        decode_labels: &[(&str, &str)],
    ) {
        let mut prefill = BasicWorkerBuilder::new(prefill_url)
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Vllm);
        if let Some(mode) = prefill_mode {
            prefill = prefill
                .kv_connector("MoRIIOConnector")
                .label("moriio_mode", mode)
                .label("moriio_host", "10.0.0.1");
        }
        let mut decode = BasicWorkerBuilder::new(decode_url)
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Vllm)
            .kv_connector("MoRIIOConnector")
            .label("moriio_mode", decode_mode)
            .label("moriio_host", "10.0.0.2")
            .label("moriio_notify_port", "62005")
            .label("tp_size", "4");
        for (key, value) in decode_labels {
            decode = decode.label(*key, *value);
        }
        for worker in [prefill.build(), decode.build()] {
            worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
            router.worker_registry.register_or_replace(Arc::new(worker));
        }
    }

    /// Send a minimal request for `route`, with `extra` merged over its
    /// fields, carrying `kv_transfer_params` of the client's own.
    pub(super) async fn moriio_call(
        router: &PDRouter,
        route: &str,
        headers: Option<&HeaderMap>,
        extra: &Value,
    ) -> Response {
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let mut body = json!({
            "model": "m",
            "max_tokens": 50,
            "kv_transfer_params": {"remote_host": "client-chosen"},
        });
        let fields = body.as_object_mut().unwrap();
        match route {
            "/v1/chat/completions" => {
                fields.insert(
                    "messages".into(),
                    json!([{"role": "user", "content": "hi"}]),
                );
            }
            "/v1/completions" => {
                fields.insert("prompt".into(), json!("hi"));
            }
            _ => {
                fields.clear();
                fields.insert("text".into(), json!("hi"));
            }
        }
        fields.extend(extra.as_object().cloned().unwrap_or_default());
        match route {
            "/v1/chat/completions" => {
                let request = serde_json::from_value(body).expect("valid chat request");
                router
                    .route_chat(headers, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
                    .await
            }
            "/v1/completions" => {
                let request = serde_json::from_value(body).expect("valid completion request");
                router
                    .route_completion(headers, &tenant, request, UNKNOWN_MODEL_ID)
                    .await
            }
            _ => {
                let request = serde_json::from_value(body).expect("valid generate request");
                router
                    .route_generate(headers, &tenant, request, UNKNOWN_MODEL_ID)
                    .await
            }
        }
    }

    fn error_code(response: &Response) -> Option<&str> {
        response
            .headers()
            .get(error::HEADER_X_SMG_ERROR_CODE)
            .and_then(|v| v.to_str().ok())
    }

    fn taken(seen: &Seen) -> Vec<(String, Value)> {
        std::mem::take(
            &mut *seen
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }

    #[tokio::test]
    async fn vllm_pd_moriio_tags_prefill_and_relays_the_validated_handoff() {
        let sequential = [("moriio_write_dispatch", "sequential")];
        for (mode, decode_labels, route) in [
            ("read", &[][..], "/v1/chat/completions"),
            ("read", &[CONCURRENT_WRITE][..], "/v1/chat/completions"),
            ("write", &[][..], "/v1/chat/completions"),
            ("write", &sequential[..], "/v1/chat/completions"),
            ("write", &[CONCURRENT_WRITE][..], "/v1/chat/completions"),
            ("read", &[][..], "/v1/completions"),
            ("write", &[][..], "/v1/completions"),
            ("write", &[CONCURRENT_WRITE][..], "/v1/completions"),
        ] {
            let (prefill_url, prefill_seen) = spawn_moriio_prefill_stub(StubHandoff::Minted).await;
            let (decode_url, decode_seen) = spawn_recording_stub(r#"{"choices":[]}"#).await;
            let router = create_test_pd_router();
            register_moriio_pair_with(
                &router,
                (prefill_url, Some(mode)),
                (decode_url, mode),
                decode_labels,
            );
            let case = format!("{mode} {decode_labels:?} {route}");

            let stops = json!({"stop": ["\n"], "stop_token_ids": [7]});
            let response = moriio_call(&router, route, None, &stops).await;
            assert_eq!(response.status(), StatusCode::OK, "{case}");

            let prefill = taken(&prefill_seen);
            assert_eq!(prefill.len(), 1, "{case}: one prefill request");
            assert_eq!(prefill[0].0, route);
            let params = prefill[0].1.get("kv_transfer_params").unwrap();
            let transfer_id = params.get("transfer_id").and_then(Value::as_str).unwrap();
            assert!(transfer_id.starts_with("tx-"), "{case}: {transfer_id}");
            let mut expected = json!({
                "do_remote_decode": true, "do_remote_prefill": false,
                "remote_engine_id": null, "remote_block_ids": null,
                "transfer_id": transfer_id, "remote_dp_size": 1, "remote_tp_size": 4,
            });
            if mode == "write" {
                // The producer pushes before the decode side exists, so it is
                // told where; the client's own remote_host never reaches it.
                expected["remote_host"] = json!("10.0.0.2");
                expected["remote_handshake_port"] = json!(6301);
                expected["remote_notify_port"] = json!(62005);
            }
            assert_eq!(params, &expected, "{case}");
            assert_eq!(prefill[0].1.get("max_tokens"), Some(&Value::from(1)));
            // The prefill must stop at its cap to return a handoff.
            assert_eq!(prefill[0].1.get("ignore_eos"), Some(&json!(true)));
            assert_eq!(prefill[0].1.get("stop"), None);
            assert_eq!(prefill[0].1.get("stop_token_ids"), None);

            let decode = taken(&decode_seen);
            assert_eq!(decode.len(), 1, "{case}: one decode request");
            assert_eq!(decode[0].0, route);
            // READ ignores the dispatch label: its decode engine pulls what the
            // prefill reports.
            let concurrent = mode == "write" && decode_labels.contains(&CONCURRENT_WRITE);
            let expected_decode = if concurrent {
                // Minted up front: the decode side goes out with the prefill.
                json!({
                    "do_remote_decode": false, "do_remote_prefill": true,
                    "remote_engine_id": null, "remote_block_ids": null,
                    "transfer_id": transfer_id, "remote_dp_size": 1,
                    "remote_host": "10.0.0.1", "remote_handshake_port": 6301,
                    "remote_notify_port": 61005,
                })
            } else {
                // Relayed verbatim, so `tp_size` stays the prefill's own TP.
                stub_handoff(&json!(transfer_id))
            };
            assert_eq!(
                decode[0].1.get("kv_transfer_params"),
                Some(&expected_decode),
                "{case}"
            );
            assert_eq!(decode[0].1.get("max_tokens"), Some(&Value::from(50)));
            assert_eq!(decode[0].1.get("stop"), stops.get("stop"));
            assert_eq!(
                decode[0].1.get("stop_token_ids"),
                stops.get("stop_token_ids")
            );
            assert_eq!(decode[0].1.get("ignore_eos"), None);
        }
    }

    /// The data-parallel rank header and the body of each request a stub got.
    type RankSeen = Arc<std::sync::Mutex<Vec<(Option<String>, Value)>>>;

    fn rank_header(req: &Request) -> Option<String> {
        req.headers()
            .get(DATA_PARALLEL_RANK_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned)
    }

    /// A MoRI-IO producer stub with four data-parallel ranks. Like a vLLM 0.30
    /// producer, its handoff names the rank the request ran on: the routed
    /// one, or `answer_rank` when set.
    async fn spawn_moriio_dp_prefill_stub(answer_rank: Option<u64>) -> (String, RankSeen) {
        let seen: RankSeen = Arc::default();
        let log = Arc::clone(&seen);
        let app = axum::Router::new().fallback(axum::routing::any(move |req: Request| {
            let log = Arc::clone(&log);
            async move {
                let rank = rank_header(&req);
                let bytes = axum::body::to_bytes(req.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                let mut handoff = stub_handoff(
                    body.pointer("/kv_transfer_params/transfer_id")
                        .unwrap_or(&Value::Null),
                );
                let ran_on = answer_rank
                    .or_else(|| rank.as_deref().and_then(|r| r.parse().ok()))
                    .unwrap_or(0);
                handoff["remote_dp_rank"] = json!(ran_on);
                handoff["remote_dp_rank_override"] = json!(true);
                handoff["remote_dp_size"] = json!(4);
                log.lock().unwrap().push((rank, body));
                axum::Json(json!({"kv_transfer_params": handoff}))
            }
        }));
        (spawn_stub(app).await, seen)
    }

    async fn spawn_moriio_dp_decode_stub() -> (String, RankSeen) {
        let seen: RankSeen = Arc::default();
        let log = Arc::clone(&seen);
        let app = axum::Router::new().fallback(axum::routing::any(move |req: Request| {
            let log = Arc::clone(&log);
            async move {
                let rank = rank_header(&req);
                let bytes = axum::body::to_bytes(req.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                log.lock().unwrap().push((rank, body));
                ([(CONTENT_TYPE, "application/json")], r#"{"choices":[]}"#)
            }
        }));
        (spawn_stub(app).await, seen)
    }

    /// Register a MoRI-IO pair whose engines run the given numbers of
    /// data-parallel ranks, with extra labels on the decode worker.
    fn register_moriio_dp_pair(
        router: &PDRouter,
        (prefill_url, prefill_dp): (String, &str),
        (decode_url, decode_dp): (String, &str),
        mode: &str,
        decode_labels: &[(&str, &str)],
    ) {
        let prefill = BasicWorkerBuilder::new(prefill_url)
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Vllm)
            .kv_connector("MoRIIOConnector")
            .label("moriio_mode", mode)
            .label("moriio_host", "10.0.0.1")
            .label("dp_size", prefill_dp);
        let mut decode = BasicWorkerBuilder::new(decode_url)
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Vllm)
            .kv_connector("MoRIIOConnector")
            .label("moriio_mode", mode)
            .label("moriio_host", "10.0.0.2")
            .label("dp_size", decode_dp);
        for (key, value) in decode_labels {
            decode = decode.label(*key, *value);
        }
        for worker in [prefill.build(), decode.build()] {
            worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
            router.worker_registry.register_or_replace(Arc::new(worker));
        }
    }

    fn taken_ranked(seen: &RankSeen) -> Vec<(Option<String>, Value)> {
        std::mem::take(
            &mut *seen
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }

    #[tokio::test]
    async fn vllm_pd_moriio_pins_both_sides_to_one_dp_rank() {
        for (mode, decode_labels) in [
            ("read", &[][..]),
            ("write", &[][..]),
            ("write", &[CONCURRENT_WRITE][..]),
        ] {
            let (prefill_url, prefill_seen) = spawn_moriio_dp_prefill_stub(None).await;
            let (decode_url, decode_seen) = spawn_moriio_dp_decode_stub().await;
            let router = create_test_pd_router();
            register_moriio_dp_pair(
                &router,
                (prefill_url, "4"),
                (decode_url, "4"),
                mode,
                decode_labels,
            );
            let case = format!("{mode} {decode_labels:?}");
            for _ in 0..4 {
                let response = moriio_call(&router, "/v1/completions", None, &json!({})).await;
                assert_eq!(response.status(), StatusCode::OK, "{case}");
            }

            let decode = taken_ranked(&decode_seen);
            let mut ranks = Vec::new();
            for (prefill_rank, prefill_body) in taken_ranked(&prefill_seen) {
                let params = prefill_body.get("kv_transfer_params").unwrap();
                let rank: u64 = prefill_rank.as_deref().unwrap().parse().unwrap();
                assert_eq!(params["remote_dp_size"], 4, "{case}");
                assert_eq!(params["remote_dp_rank"], rank, "{case}");
                let transfer_id = &params["transfer_id"];
                let (decode_rank, decode_body) = decode
                    .iter()
                    .find(|(_, body)| &body["kv_transfer_params"]["transfer_id"] == transfer_id)
                    .unwrap();
                assert_eq!(
                    decode_rank, &prefill_rank,
                    "{case}: one rank for both sides"
                );
                let decode_params = &decode_body["kv_transfer_params"];
                assert_eq!(decode_params["remote_dp_rank"], rank, "{case}");
                if decode_labels.contains(&CONCURRENT_WRITE) {
                    assert_eq!(decode_params["remote_dp_size"], 4, "{case}");
                    assert_eq!(decode_params.get("remote_dp_rank_override"), None);
                } else {
                    // Relayed verbatim from the producer.
                    assert_eq!(decode_params["remote_dp_rank_override"], true, "{case}");
                }
                ranks.push(rank);
            }
            ranks.sort_unstable();
            assert_eq!(ranks, [0, 1, 2, 3], "{case}: every rank in turn");
        }
    }

    #[tokio::test]
    async fn vllm_pd_moriio_refuses_a_pair_with_different_dp_sizes() {
        for (prefill_dp, decode_dp) in [("4", "1"), ("1", "4"), ("2", "4")] {
            let (prefill_url, prefill_seen) = spawn_moriio_dp_prefill_stub(None).await;
            let (decode_url, decode_seen) = spawn_moriio_dp_decode_stub().await;
            let router = create_test_pd_router();
            register_moriio_dp_pair(
                &router,
                (prefill_url, prefill_dp),
                (decode_url, decode_dp),
                "write",
                &[],
            );
            let response = moriio_call(&router, "/v1/completions", None, &json!({})).await;
            let case = format!("prefill dp {prefill_dp}, decode dp {decode_dp}");
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE, "{case}");
            assert_eq!(error_code(&response), Some("moriio_pair_misconfigured"));
            assert!(taken_ranked(&prefill_seen).is_empty(), "{case}");
            assert!(taken_ranked(&decode_seen).is_empty(), "{case}");
        }
    }

    #[tokio::test]
    async fn vllm_pd_moriio_fails_a_handoff_from_another_dp_rank() {
        for decode_labels in [&[][..], &[CONCURRENT_WRITE][..]] {
            // The producer reports rank 0 whatever rank the request went to.
            // A retry would go to the next rank, so allow only one attempt.
            let (prefill_url, prefill_seen) = spawn_moriio_dp_prefill_stub(Some(0)).await;
            let (decode_url, decode_seen) = spawn_moriio_dp_decode_stub().await;
            let router = single_attempt_router();
            register_moriio_dp_pair(
                &router,
                (prefill_url, "4"),
                (decode_url, "4"),
                "write",
                decode_labels,
            );
            let pinned_to_0 = moriio_call(&router, "/v1/completions", None, &json!({})).await;
            assert_eq!(pinned_to_0.status(), StatusCode::OK, "{decode_labels:?}");
            let pinned_to_1 = moriio_call(&router, "/v1/completions", None, &json!({})).await;
            assert_eq!(
                pinned_to_1.status(),
                StatusCode::BAD_GATEWAY,
                "{decode_labels:?}"
            );
            assert_eq!(error_code(&pinned_to_1), Some("moriio_handoff_invalid"));
            assert_eq!(taken_ranked(&prefill_seen).len(), 2);
            // A sequential decode side is never sent; a concurrent one went out
            // with the prefill, and its answer is dropped.
            let decode_sends = if decode_labels.is_empty() { 1 } else { 2 };
            assert_eq!(taken_ranked(&decode_seen).len(), decode_sends);
        }
    }

    #[tokio::test]
    async fn vllm_pd_moriio_takes_a_handoff_host_other_than_the_label() {
        for decode_labels in [&[][..], &[CONCURRENT_WRITE][..]] {
            let (prefill_url, _) = spawn_moriio_prefill_stub(StubHandoff::OtherHost).await;
            let (decode_url, decode_seen) = spawn_recording_stub(r#"{"choices":[]}"#).await;
            let router = create_test_pd_router();
            register_moriio_pair_with(
                &router,
                (prefill_url, Some("write")),
                (decode_url, "write"),
                decode_labels,
            );

            let response = moriio_call(&router, "/v1/chat/completions", None, &json!({})).await;
            assert_eq!(response.status(), StatusCode::OK, "{decode_labels:?}");
            let decode = taken(&decode_seen);
            let host = decode[0].1.pointer("/kv_transfer_params/remote_host");
            // Sequentially the decode dials the address the prefill engine
            // reports; a concurrent decode side was already told the label.
            let expected = if decode_labels.is_empty() {
                "10.9.9.9"
            } else {
                "10.0.0.1"
            };
            assert_eq!(host, Some(&json!(expected)), "{decode_labels:?}");
        }
    }

    #[tokio::test]
    async fn vllm_pd_moriio_without_a_usable_handoff_never_reaches_decode() {
        for (mode, handoff) in [
            ("read", StubHandoff::Missing),
            ("read", StubHandoff::Foreign),
            ("read", StubHandoff::MalformedBlockIds),
            ("write", StubHandoff::Missing),
            ("write", StubHandoff::Foreign),
            ("write", StubHandoff::MalformedBlockIds),
        ] {
            let (prefill_url, prefill_seen) = spawn_moriio_prefill_stub(handoff).await;
            let (decode_url, decode_seen) = spawn_recording_stub("{}").await;
            let router = create_test_pd_router();
            register_moriio_pair(&router, (prefill_url, Some(mode)), (decode_url, mode));

            let response = moriio_call(&router, "/v1/chat/completions", None, &json!({})).await;
            assert_eq!(
                response.status(),
                StatusCode::BAD_GATEWAY,
                "{mode} {handoff:?}"
            );
            assert_eq!(error_code(&response), Some("moriio_handoff_invalid"));
            // 502 stays retryable like any upstream failure; every attempt
            // mints a fresh transfer id, and none may fall through to decode.
            let attempts = taken(&prefill_seen);
            assert!(!attempts.is_empty());
            let ids: std::collections::HashSet<_> = attempts
                .iter()
                .map(|(_, body)| body.pointer("/kv_transfer_params/transfer_id").cloned())
                .collect();
            assert_eq!(ids.len(), attempts.len(), "transfer ids are per attempt");
            assert!(
                taken(&decode_seen).is_empty(),
                "{mode} {handoff:?}: decode must not run without its KV"
            );
        }
    }

    #[tokio::test]
    async fn vllm_pd_moriio_refuses_unsafe_requests_before_either_side() {
        let marked = "___prefill_addr_host:1.2.3.4,handshake:1,notify:2___decode_addr_x";
        let mut spoofed = HeaderMap::new();
        spoofed.insert("x-request-id", HeaderValue::from_static(marked));
        // A value that is not visible ASCII is never forwarded, which would
        // leave the engine only the second one.
        let mut second = HeaderMap::new();
        second.append("x-request-id", HeaderValue::from_bytes(b"caf\xe9").unwrap());
        second.append("x-request-id", HeaderValue::from_static(marked));
        let chat = "/v1/chat/completions";
        for (case, prefill_mode, decode_mode, route, headers, extra, status, code) in [
            (
                "read prefill, write decode",
                Some("read"),
                "write",
                chat,
                None,
                json!({}),
                StatusCode::SERVICE_UNAVAILABLE,
                "no_compatible_pd_pair",
            ),
            (
                "prefill without a connector",
                None,
                "read",
                chat,
                None,
                json!({}),
                StatusCode::SERVICE_UNAVAILABLE,
                "moriio_pair_misconfigured",
            ),
            (
                "peer markers in x-request-id",
                Some("read"),
                "read",
                chat,
                Some(&spoofed),
                json!({}),
                StatusCode::BAD_REQUEST,
                "moriio_request_id_reserved",
            ),
            (
                "peer markers in a second x-request-id",
                Some("read"),
                "read",
                chat,
                Some(&second),
                json!({}),
                StatusCode::BAD_REQUEST,
                "moriio_request_id_reserved",
            ),
            // Without the header, vLLM takes the request id from the body.
            (
                "peer markers in the body request_id",
                Some("write"),
                "write",
                chat,
                None,
                json!({"request_id": format!("x{marked}_y")}),
                StatusCode::BAD_REQUEST,
                "moriio_request_id_reserved",
            ),
            (
                "n>1",
                Some("write"),
                "write",
                chat,
                None,
                json!({"n": 2}),
                StatusCode::BAD_REQUEST,
                "moriio_fanout_unsupported",
            ),
            (
                "batched prompts",
                Some("read"),
                "read",
                "/v1/completions",
                None,
                json!({"prompt": ["a", "b"]}),
                StatusCode::BAD_REQUEST,
                "moriio_fanout_unsupported",
            ),
            (
                "batched prompt embeddings",
                Some("read"),
                "read",
                "/v1/completions",
                None,
                json!({"prompt_embeds": ["AAAA", "AAAA"]}),
                StatusCode::BAD_REQUEST,
                "moriio_fanout_unsupported",
            ),
            (
                "beam search",
                Some("write"),
                "write",
                chat,
                None,
                json!({"use_beam_search": true}),
                StatusCode::BAD_REQUEST,
                "moriio_fanout_unsupported",
            ),
            (
                "route without a verified handoff",
                Some("read"),
                "read",
                "/generate",
                None,
                json!({}),
                StatusCode::NOT_IMPLEMENTED,
                "moriio_route_unsupported",
            ),
        ] {
            let (prefill_url, prefill_seen) = spawn_moriio_prefill_stub(StubHandoff::Minted).await;
            let (decode_url, decode_seen) = spawn_recording_stub("{}").await;
            let router = create_test_pd_router();
            register_moriio_pair(
                &router,
                (prefill_url, prefill_mode),
                (decode_url, decode_mode),
            );

            let response = moriio_call(&router, route, headers, &extra).await;
            assert_eq!(response.status(), status, "{case}");
            assert_eq!(error_code(&response), Some(code), "{case}");
            assert!(taken(&prefill_seen).is_empty(), "{case}");
            assert!(taken(&decode_seen).is_empty(), "{case}");
        }
    }

    #[tokio::test]
    async fn vllm_pd_moriio_decode_behind_a_non_vllm_prefill_is_refused() {
        // Pairing off lets an SGLang prefill reach a MoRI-IO decode; without
        // the decode-side check this would take the bootstrap path.
        let (prefill_url, prefill_seen) = spawn_moriio_prefill_stub(StubHandoff::Minted).await;
        let (decode_url, decode_seen) = spawn_recording_stub("{}").await;
        let router = PDRouter {
            policy_registry: Arc::new(
                PolicyRegistry::new(PolicyConfig::RoundRobin)
                    .with_pd_pairing_mode(PdPairingMode::Off),
            ),
            ..create_test_pd_router()
        };
        let prefill = BasicWorkerBuilder::new(prefill_url)
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Sglang)
            .build();
        let decode = BasicWorkerBuilder::new(decode_url)
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Vllm)
            .kv_connector("MoRIIOConnector")
            .label("moriio_mode", "read")
            .build();
        for worker in [prefill, decode] {
            worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
            router.worker_registry.register_or_replace(Arc::new(worker));
        }

        let response = moriio_call(&router, "/v1/chat/completions", None, &json!({})).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error_code(&response), Some("moriio_pair_misconfigured"));
        assert!(taken(&prefill_seen).is_empty());
        assert!(taken(&decode_seen).is_empty());
    }

    /// A pair refused for running two transfer modes is named in the warning
    /// by masked addresses.
    #[test]
    fn a_pair_refused_for_its_transfer_modes_is_named_masked() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        let worker = |url: &str, worker_type, mode: &str| {
            BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .runtime_type(RuntimeType::Vllm)
                .kv_connector("MoRIIOConnector")
                .label("moriio_mode", mode)
                .build()
        };
        let prefill = worker(
            "http://user:s3cret@10.0.0.1:8100",
            WorkerType::Prefill,
            "read",
        );
        let decode = worker(
            "http://user:s3cret@10.0.0.2:8200",
            WorkerType::Decode,
            "write",
        );
        assert!(PDRouter::moriio_pair(&prefill, &decode).is_err());
        assert!(logs.contain(
            "prefill http://***@10.0.0.1:8100 runs Read but decode http://***@10.0.0.2:8200 runs Write"
        ));
        assert!(!logs.contain("s3cret"));
    }

    #[test]
    fn moriio_pair_needs_one_mode_and_a_write_target_the_prefill_reaches() {
        let worker = |url: &str, worker_type, mode: &str| {
            BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .runtime_type(RuntimeType::Vllm)
                .kv_connector("MoRIIOConnector")
                .label("moriio_mode", mode)
                .build()
        };
        let refusal = |result: Result<(MoriIoEndpoint, MoriIoEndpoint), Box<Response>>| {
            result
                .err()
                .map(|response| error_code(&response).map(str::to_string))
        };
        let prefill = worker("http://10.0.0.1:8100", WorkerType::Prefill, "write");
        let decode = worker("http://10.0.0.2:8200", WorkerType::Decode, "write");
        assert!(PDRouter::moriio_pair(&prefill, &decode).is_ok());
        let misconfigured = Some(Some("moriio_pair_misconfigured".to_string()));
        // With pairing off, this check alone keeps READ and WRITE apart.
        let read_prefill = worker("http://10.0.0.1:8100", WorkerType::Prefill, "read");
        assert_eq!(
            refusal(PDRouter::moriio_pair(&read_prefill, &decode)),
            misconfigured
        );
        // A decode registered by loopback URL is not where a remote producer
        // can push.
        let loopback = worker("http://127.0.0.1:8200", WorkerType::Decode, "write");
        assert_eq!(
            refusal(PDRouter::moriio_pair(&prefill, &loopback)),
            misconfigured
        );
        // A concurrent decode side is sent to the prefill as named here, which
        // a loopback prefill URL does not.
        let concurrent = |dispatch: &str| {
            BasicWorkerBuilder::new("http://10.0.0.2:8200")
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::Vllm)
                .kv_connector("MoRIIOConnector")
                .label("moriio_mode", "write")
                .label("moriio_write_dispatch", dispatch)
                .build()
        };
        let loopback = worker("http://127.0.0.1:8100", WorkerType::Prefill, "write");
        assert!(PDRouter::moriio_pair(&loopback, &decode).is_ok());
        assert_eq!(
            refusal(PDRouter::moriio_pair(&loopback, &concurrent("concurrent"))),
            misconfigured
        );
        assert!(PDRouter::moriio_pair(&prefill, &concurrent("concurrent")).is_ok());
        assert_eq!(
            refusal(PDRouter::moriio_pair(&prefill, &concurrent("eager"))),
            misconfigured
        );
    }

    pub(super) type Arrivals = Arc<std::sync::Mutex<Vec<Value>>>;

    /// A stub that records each request body, then answers `reply` with
    /// `status` after `delay`.
    pub(super) async fn spawn_delayed_stub(
        status: StatusCode,
        reply: Value,
        delay: std::time::Duration,
    ) -> (String, Arrivals) {
        let seen: Arrivals = Arc::default();
        let log = Arc::clone(&seen);
        let app = axum::Router::new().fallback(axum::routing::any(move |req: Request| {
            let (log, reply) = (Arc::clone(&log), reply.clone());
            async move {
                let bytes = axum::body::to_bytes(req.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                log.lock()
                    .unwrap()
                    .push(serde_json::from_slice(&bytes).unwrap_or(Value::Null));
                tokio::time::sleep(delay).await;
                (status, axum::Json(reply))
            }
        }));
        (spawn_stub(app).await, seen)
    }

    pub(super) fn single_attempt_router() -> PDRouter {
        PDRouter {
            retry_config: RetryConfig {
                max_retries: 1,
                ..Default::default()
            },
            ..create_test_pd_router()
        }
    }

    #[tokio::test]
    async fn vllm_pd_moriio_write_sends_both_sides_at_once() {
        let prefill_answered: Arc<std::sync::Mutex<Option<Instant>>> = Arc::default();
        let answered = Arc::clone(&prefill_answered);
        let prefill_app = axum::Router::new().fallback(axum::routing::any(move |req: Request| {
            let answered = Arc::clone(&answered);
            async move {
                let bytes = axum::body::to_bytes(req.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                *answered.lock().unwrap() = Some(Instant::now());
                let minted = body
                    .pointer("/kv_transfer_params/transfer_id")
                    .cloned()
                    .unwrap_or(Value::Null);
                axum::Json(json!({"kv_transfer_params": stub_handoff(&minted)}))
            }
        }));
        let decode_arrived: Arc<std::sync::Mutex<Option<Instant>>> = Arc::default();
        let arrived = Arc::clone(&decode_arrived);
        let decode_app = axum::Router::new().fallback(axum::routing::any(move || {
            let arrived = Arc::clone(&arrived);
            async move {
                *arrived.lock().unwrap() = Some(Instant::now());
                axum::Json(json!({"choices": []}))
            }
        }));
        let router = create_test_pd_router();
        register_moriio_pair_with(
            &router,
            (spawn_stub(prefill_app).await, Some("write")),
            (spawn_stub(decode_app).await, "write"),
            &[CONCURRENT_WRITE],
        );

        let response = moriio_call(&router, "/v1/chat/completions", None, &json!({})).await;
        assert_eq!(response.status(), StatusCode::OK);
        let arrived = decode_arrived.lock().unwrap().expect("decode contacted");
        let answered = prefill_answered.lock().unwrap().expect("prefill answered");
        assert!(
            arrived < answered,
            "the decode side must not wait for the prefill"
        );
    }

    #[tokio::test]
    async fn vllm_pd_moriio_write_fails_fast_without_a_pushing_prefill() {
        // A decode that waits for KV: it must be abandoned, not awaited.
        let waiting = std::time::Duration::from_secs(30);
        for (case, status, reply, expected, code) in [
            (
                "prefill error",
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"error": {"message": "boom"}}),
                StatusCode::INTERNAL_SERVER_ERROR,
                "prefill_worker_failed_to_start",
            ),
            (
                "no handoff",
                StatusCode::OK,
                json!({}),
                StatusCode::BAD_GATEWAY,
                "moriio_handoff_invalid",
            ),
        ] {
            // Answer after the decode side has surely arrived.
            let (prefill_url, _) =
                spawn_delayed_stub(status, reply, std::time::Duration::from_millis(100)).await;
            let (decode_url, decode_seen) =
                spawn_delayed_stub(StatusCode::OK, json!({"choices": []}), waiting).await;
            let router = single_attempt_router();
            register_moriio_pair_with(
                &router,
                (prefill_url, Some("write")),
                (decode_url, "write"),
                &[CONCURRENT_WRITE],
            );

            let started = Instant::now();
            let response = moriio_call(&router, "/v1/chat/completions", None, &json!({})).await;
            assert!(started.elapsed() < waiting, "{case}: waited for the decode");
            assert_eq!(response.status(), expected, "{case}");
            assert_eq!(error_code(&response), Some(code), "{case}");
            assert!(
                !decode_seen.lock().unwrap().is_empty(),
                "{case}: the decode side goes out with the prefill"
            );
        }
    }

    #[tokio::test]
    async fn vllm_pd_moriio_write_fails_fast_when_the_decode_is_unreachable() {
        let computing = std::time::Duration::from_secs(30);
        let (prefill_url, _) = spawn_delayed_stub(StatusCode::OK, json!({}), computing).await;
        let refused = RefusedAddress::reserve();
        let decode_url = refused.http_url();
        let router = single_attempt_router();
        register_moriio_pair_with(
            &router,
            (prefill_url, Some("write")),
            (decode_url, "write"),
            &[CONCURRENT_WRITE],
        );

        let started = Instant::now();
        let response = moriio_call(&router, "/v1/chat/completions", None, &json!({})).await;
        assert!(started.elapsed() < computing, "waited for the prefill");
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(error_code(&response), Some("decode_worker_failed_to_start"));
    }

    #[tokio::test]
    async fn vllm_pd_moriio_write_fails_fast_when_the_decode_refuses() {
        let computing = std::time::Duration::from_secs(30);
        let (prefill_url, prefill_seen) =
            spawn_delayed_stub(StatusCode::OK, json!({}), computing).await;
        // Refuse once the prefill request has surely arrived.
        let (decode_url, decode_seen) = spawn_delayed_stub(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({"error": "busy"}),
            std::time::Duration::from_millis(100),
        )
        .await;
        let router = single_attempt_router();
        register_moriio_pair_with(
            &router,
            (prefill_url, Some("write")),
            (decode_url, "write"),
            &[CONCURRENT_WRITE],
        );

        let started = Instant::now();
        let response = moriio_call(&router, "/v1/chat/completions", None, &json!({})).await;
        assert!(started.elapsed() < computing, "waited for the prefill");
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(!prefill_seen.lock().unwrap().is_empty());
        assert!(!decode_seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn vllm_pd_moriio_write_holds_an_early_decode_answer_until_the_handoff_checks_out() {
        for handoff in [StubHandoff::Missing, StubHandoff::OtherNotifyPort] {
            let (prefill_url, _) = spawn_moriio_prefill_stub(handoff).await;
            let (decode_url, decode_seen) =
                spawn_recording_stub(r#"{"choices":[{"text":"early"}]}"#).await;
            let router = single_attempt_router();
            register_moriio_pair_with(
                &router,
                (prefill_url, Some("write")),
                (decode_url, "write"),
                &[CONCURRENT_WRITE],
            );

            let response = moriio_call(&router, "/v1/chat/completions", None, &json!({})).await;
            assert_eq!(response.status(), StatusCode::BAD_GATEWAY, "{handoff:?}");
            assert_eq!(error_code(&response), Some("moriio_handoff_invalid"));
            assert_eq!(
                taken(&decode_seen).len(),
                1,
                "{handoff:?}: decode side sent"
            );
        }
    }

    /// The prefill sanitizer as it edits a `Value`: the wire contract the
    /// raw editor reproduces byte for byte.
    fn sanitize_prefill_value(json: &mut Value, route: &str) {
        let Some(obj) = json.as_object_mut() else {
            return;
        };
        obj.insert("stream".to_string(), Value::Bool(false));
        obj.remove("stream_options");
        if obj.contains_key("n") {
            obj.insert("n".to_string(), Value::from(1));
        }
        obj.remove("min_tokens");
        match route {
            "/v1/chat/completions" if obj.contains_key("max_completion_tokens") => {
                obj.insert("max_completion_tokens".to_string(), Value::from(1));
                obj.remove("max_tokens");
            }
            "/v1/responses" => {
                obj.insert("max_output_tokens".to_string(), Value::from(1));
            }
            _ => {
                obj.insert("max_tokens".to_string(), Value::from(1));
            }
        }
    }

    /// Sanitize `body` for `route` through the raw editor, check the bytes
    /// against the `Value` oracle, and return the result parsed.
    fn sanitized_prefill(body: Value, route: &str) -> Value {
        let bytes = serde_json::to_vec(&body).unwrap();
        let mut raw = RawBody::parse(&bytes).unwrap();
        PDRouter::sanitize_prefill_for_kv_handoff(&mut raw, route).unwrap();
        let raw_bytes = raw.to_bytes(Some(bytes.len())).unwrap();

        let mut oracle = body;
        sanitize_prefill_value(&mut oracle, route);
        assert_eq!(raw_bytes, serde_json::to_vec(&oracle).unwrap(), "{route}");
        serde_json::from_slice(&raw_bytes).unwrap()
    }

    #[test]
    fn prefill_sanitization_is_route_aware() {
        let chat = sanitized_prefill(
            json!({"max_completion_tokens": 99, "max_tokens": 88, "n": 3,
                "stream": true, "stream_options": {"include_usage": true}, "min_tokens": 5}),
            "/v1/chat/completions",
        );
        assert_eq!(chat.get("max_completion_tokens"), Some(&Value::from(1)));
        assert_eq!(chat.get("max_tokens"), None, "both caps would be rejected");
        assert_eq!(chat.get("n"), Some(&Value::from(1)));
        assert_eq!(chat.get("stream"), Some(&Value::Bool(false)));
        assert_eq!(chat.get("stream_options"), None);
        assert_eq!(chat.get("min_tokens"), None);

        // Without the long cap spelling a chat request is capped like a completion.
        let chat = sanitized_prefill(
            json!({"messages": [], "max_tokens": 88, "stream": false}),
            "/v1/chat/completions",
        );
        assert_eq!(chat.get("max_tokens"), Some(&Value::from(1)));

        let responses = sanitized_prefill(
            json!({"max_output_tokens": 99, "stream": true}),
            "/v1/responses",
        );
        assert_eq!(responses.get("max_output_tokens"), Some(&Value::from(1)));

        let completion = sanitized_prefill(json!({"prompt": "hi"}), "/v1/completions");
        assert_eq!(completion.get("max_tokens"), Some(&Value::from(1)));
    }

    /// A routed pair's request body carries the bootstrap host a client
    /// dials: for a prefill side with no rank whose address is a token
    /// before a host of digits, that host and never the token. One prompt
    /// and a batch of two.
    #[test]
    fn a_pairs_request_body_carries_the_bootstrap_host_a_client_dials() {
        let prefill = BasicWorkerBuilder::new("http://s3cret-token@2130706433")
            .worker_type(WorkerType::Prefill)
            .bootstrap_port(Some(8998))
            .build();
        let bytes = br#"{"text":"hi"}"#.to_vec();
        for batch in [None, Some(2)] {
            let mut body = RawBody::parse(&bytes).unwrap();
            let fields = PDRouter::bootstrap_fields(&prefill, batch, None).unwrap();
            PDRouter::inject_bootstrap(&mut body, fields);
            let sent = String::from_utf8(body.to_bytes(None).unwrap().to_vec()).unwrap();
            assert!(sent.contains("127.0.0.1"), "{sent}");
            assert!(!sent.contains("s3cret"), "{sent}");
        }
    }

    #[test]
    fn bootstrap_rooms_follow_the_prefill_rank_only_on_a_multi_rank_worker() {
        let worker = |dp: Option<(usize, usize)>| {
            let builder =
                BasicWorkerBuilder::new("http://prefill:8000").worker_type(WorkerType::Prefill);
            match dp {
                Some((rank, size)) => builder.dp_config(rank, size),
                None => builder,
            }
            .build()
        };
        let rooms = |worker: &dyn Worker, batch_size: Option<usize>, rank: Option<isize>| {
            let fields = PDRouter::bootstrap_fields(worker, batch_size, rank).unwrap();
            match serde_json::from_str::<Value>(fields.room.get()).unwrap() {
                Value::Array(rooms) => rooms.iter().map(|r| r.as_u64().unwrap()).collect(),
                room => vec![room.as_u64().unwrap()],
            }
        };
        let in_range = |room: &u64| *room <= i64::MAX as u64;

        let rank1_of_4 = worker(Some((1, 4)));
        for batch_size in [None, Some(3)] {
            for _ in 0..64 {
                for room in rooms(&rank1_of_4, batch_size, Some(1)) {
                    assert!(in_range(&room) && room % 4 == 1, "{room}");
                }
            }
        }

        // Without a selected rank, on a single-rank worker, on a worker with no
        // DP size, or with a rank outside the worker's DP size, the room is free.
        let rank0_of_1 = worker(Some((0, 1)));
        let plain = worker(None);
        for (worker, rank) in [
            (&rank1_of_4, None),
            (&rank0_of_1, Some(0)),
            (&plain, Some(1)),
            (&rank1_of_4, Some(4)),
            (&rank1_of_4, Some(-1)),
        ] {
            let free: Vec<u64> = (0..64).flat_map(|_| rooms(worker, Some(2), rank)).collect();
            assert!(free.iter().all(in_range));
            let residues: std::collections::HashSet<u64> = free.iter().map(|r| r % 4).collect();
            assert!(residues.len() > 1, "{rank:?}: {residues:?}");
        }
    }

    /// A prefill worker whose DP size is at or above the room's range gets a
    /// free room, like a worker of one rank: the ranked draw would have no
    /// range to draw from.
    #[test]
    fn a_dp_size_the_room_cannot_carry_gets_a_free_room() {
        let rooms = |size: usize| -> Vec<u64> {
            let worker = BasicWorkerBuilder::new("http://prefill:8000")
                .worker_type(WorkerType::Prefill)
                .dp_config(1, size)
                .build();
            let fields = PDRouter::bootstrap_fields(&worker, Some(64), Some(1)).unwrap();
            serde_json::from_str(fields.room.get()).unwrap()
        };
        // The ranked draw's range is `0..i64::MAX - size`: `edge` is the last
        // size it is not empty for (one room, the rank itself), and from
        // `edge + 1` on the worker takes the free room.
        let edge = usize::try_from(i64::MAX - 1).unwrap();
        assert!(rooms(edge).iter().all(|&room| room == 1));
        for size in [edge + 1, usize::MAX] {
            let free: std::collections::HashSet<u64> = rooms(size).into_iter().collect();
            assert!(
                free.len() > 1 && free.iter().all(|&room| room <= i64::MAX as u64),
                "{size}: {free:?}"
            );
        }
    }

    #[test]
    fn bootstrap_and_rank_edits_match_the_value_pipeline_bytes() {
        let prefill =
            create_test_worker("http://prefill:8000".to_string(), WorkerType::Prefill, true);
        for batch_size in [None, Some(3)] {
            let fields = PDRouter::bootstrap_fields(prefill.as_ref(), batch_size, None).unwrap();
            let as_value = |raw: &RawValue| serde_json::from_str::<Value>(raw.get()).unwrap();
            let (host, port, room) = (
                as_value(&fields.host),
                as_value(&fields.port),
                as_value(&fields.room),
            );
            match batch_size {
                Some(n) => {
                    assert_eq!(host.as_array().unwrap().len(), n);
                    assert_eq!(port.as_array().unwrap().len(), n);
                    assert_eq!(room.as_array().unwrap().len(), n);
                }
                None => assert!(room.is_u64()),
            }

            let request = json!({
                "model": "alias",
                "input_ids": [[1, 2], [3, 4], [5, 6]],
                "stream": false
            });
            let bytes = serde_json::to_vec(&request).unwrap();
            let mut body = RawBody::parse(&bytes).unwrap();
            body.set_model(to_raw_value("canonical").unwrap());
            PDRouter::inject_bootstrap(&mut body, fields);
            let mut prefill_side = body.clone();
            let mut decode_side = body;
            PDRouter::inject_dp_rank(&mut prefill_side, 2, "routed_dp_rank").unwrap();
            PDRouter::inject_dp_rank(&mut decode_side, 2, "disagg_prefill_dp_rank").unwrap();
            PDRouter::inject_dp_rank(&mut decode_side, 5, "routed_dp_rank").unwrap();

            // The same edits on a Value, the pipeline these bytes replace.
            let mut oracle = request;
            super::super::set_request_model(&mut oracle, "canonical");
            let obj = oracle.as_object_mut().unwrap();
            obj.insert("bootstrap_host".to_string(), host);
            obj.insert("bootstrap_port".to_string(), port);
            obj.insert("bootstrap_room".to_string(), room);
            let mut oracle_prefill = oracle.clone();
            let mut oracle_decode = oracle;
            oracle_prefill
                .as_object_mut()
                .unwrap()
                .insert("routed_dp_rank".to_string(), Value::from(2));
            let decode_obj = oracle_decode.as_object_mut().unwrap();
            decode_obj.insert("disagg_prefill_dp_rank".to_string(), Value::from(2));
            decode_obj.insert("routed_dp_rank".to_string(), Value::from(5));

            assert_eq!(
                prefill_side.to_bytes(Some(bytes.len())).unwrap(),
                serde_json::to_vec(&oracle_prefill).unwrap()
            );
            assert_eq!(
                decode_side.to_bytes(Some(bytes.len())).unwrap(),
                serde_json::to_vec(&oracle_decode).unwrap()
            );
        }
    }

    #[test]
    fn harvested_kv_transfer_params_are_the_prefill_response_slice() {
        let harvested = |body: &str| {
            PDRouter::harvest_kv_transfer_params(body.as_bytes())
                .map(|params| params.get().to_owned())
        };
        assert_eq!(
            harvested(
                r#"{"id":"x","kv_transfer_params":{"remote_engine_id":"eng0","remote_block_ids":[1,2]}}"#
            )
            .as_deref(),
            Some(r#"{"remote_engine_id":"eng0","remote_block_ids":[1,2]}"#)
        );
        assert_eq!(harvested(r#"{"kv_transfer_params":null}"#), None);
        assert_eq!(harvested(r#"{"id":"x"}"#), None);
        assert_eq!(harvested("[1,2]"), None);
        assert_eq!(harvested("not json"), None);
    }

    #[tokio::test]
    async fn messages_and_responses_endpoints_dispatch_through_pd() {
        let router = create_test_pd_router();
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let messages: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid messages request");
        let response = router
            .route_messages(None, &tenant, Arc::new(messages), UNKNOWN_MODEL_ID)
            .await;
        // The endpoint reaches PD selection (and fails on the empty fleet)
        // instead of falling through to the trait's 501 default.
        assert_ne!(response.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);

        let responses: ResponsesRequest = serde_json::from_value(json!({
            "model": "m",
            "input": "hi",
        }))
        .expect("valid responses request");
        let response = router
            .route_responses(None, &tenant, responses, UNKNOWN_MODEL_ID)
            .await;
        assert_ne!(response.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[test]
    fn test_worker_load_metrics() {
        let prefill_worker: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://prefill".to_string(),
            WorkerType::Prefill,
            true,
        ));
        let decode_worker: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://decode".to_string(),
            WorkerType::Decode,
            true,
        ));

        let _prefill_guard = WorkerLoadGuard::with_key(prefill_worker.clone(), None);
        let _decode_guard = WorkerLoadGuard::with_key(decode_worker.clone(), None);

        assert_eq!(prefill_worker.load(), 1);
        assert_eq!(decode_worker.load(), 1);

        drop(_prefill_guard);
        drop(_decode_guard);

        assert_eq!(prefill_worker.load(), 0);
        assert_eq!(decode_worker.load(), 0);
    }

    /// A decode worker that answers an error status to a streamed request
    /// gets the answer an unstreamed one gets: the side's failure to start,
    /// in the JSON envelope under the worker's status, the body's own words
    /// (the quoted word that once broke the frame) as the detail. Nothing of
    /// the response was out, so the client reads the envelope, not events.
    #[tokio::test]
    async fn a_streamed_decode_refusal_is_the_json_answer_an_unstreamed_one_gets() {
        let upstream = http::Response::builder()
            .status(StatusCode::INTERNAL_SERVER_ERROR)
            .body(r#"{"error":"boom \"quoted\""}"#)
            .unwrap();

        let response = PDRouter::side_refused(
            PdSide::Decode,
            reqwest::Response::from(upstream),
            usize::MAX,
        )
        .await;

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(error_code(&response), Some("decode_worker_failed_to_start"));
        assert_eq!(
            response
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("application/json")
        );
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let parsed: Value = serde_json::from_slice(&body).expect("the envelope is valid JSON");
        assert_eq!(parsed["error"]["code"], "decode_worker_failed_to_start");
        assert_eq!(parsed["error"]["type"], "server_error");
        assert_eq!(
            parsed["error"]["message"],
            r#"Decode worker failed to start: {"error":"boom \"quoted\""}"#
        );
    }

    /// A worker that refuses with a back-off hint keeps it: the 429's
    /// `Retry-After` rides on the side's answer, under the worker's status,
    /// so the client's back-off reads what the worker said, on a streamed
    /// and an unstreamed request alike.
    #[tokio::test]
    async fn a_refused_side_keeps_the_workers_retry_after() {
        let upstream = http::Response::builder()
            .status(StatusCode::TOO_MANY_REQUESTS)
            .header(RETRY_AFTER, "7")
            .body(r#"{"error":"busy"}"#)
            .unwrap();

        let response = PDRouter::side_refused(
            PdSide::Prefill,
            reqwest::Response::from(upstream),
            usize::MAX,
        )
        .await;

        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            error_code(&response),
            Some("prefill_worker_failed_to_start")
        );
        assert_eq!(
            response
                .headers()
                .get(RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("7")
        );
    }

    /// PD twin of the regular router's release test: with retries disabled
    /// the lease must free the parsed request once the serialized sides
    /// exist, before either upstream side answers. The decode stub refuses to
    /// respond until the probe's only remaining holder is the test itself.
    #[tokio::test]
    async fn pd_disabled_retries_release_parsed_request_before_upstream_responds() {
        use std::sync::atomic::Ordering;

        use crate::routers::common::request_lease::test_probe::{
            spawn_immediate_stub, spawn_release_gated_stub, DropProbeRequest,
        };

        let probe = Arc::new(());
        let prefill_url = spawn_immediate_stub().await;
        let (decode_url, released) = spawn_release_gated_stub(Arc::downgrade(&probe)).await;

        let router = create_test_pd_router();
        let router = PDRouter {
            retry_config: RetryConfig {
                max_retries: 1,
                ..Default::default()
            },
            ..router
        };
        router
            .worker_registry
            .register_or_replace(Arc::from(create_test_worker(
                prefill_url,
                WorkerType::Prefill,
                true,
            )));
        router
            .worker_registry
            .register_or_replace(Arc::from(create_test_worker(
                decode_url,
                WorkerType::Decode,
                true,
            )));

        let context = PDRequestContext {
            route: "/generate",
            batch_size: None,
            is_stream: false,
            return_logprob: false,
            model_id: UNKNOWN_MODEL_ID,
            headers: None,
            caller: None,
            samples: 1,
            keeps_frame: false,
        };
        let request = DropProbeRequest {
            text: "hello".to_string(),
            _probe: Arc::clone(&probe),
        };

        let response = router
            .execute_dual_dispatch(None, None, request, RoutingDerivatives::default(), context)
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            released.load(Ordering::SeqCst),
            "the parsed request must be freed before the decode side answers"
        );
    }

    /// The admission tests' hang guard: a verdict that follows a stub's
    /// release or the router's own cancellation must arrive within it; the
    /// guard only turns a hung dispatch into a failure. A loaded runner
    /// changes the tests' duration, never their verdict.
    const HANG_GUARD: std::time::Duration = std::time::Duration::from_secs(30);

    /// How long a pending side's stub waits before answering by itself: far
    /// past `HANG_GUARD`, so an answer within the guard is the test's doing
    /// (a release) or the router's (a cancellation), never the stub's.
    pub(super) const PENDING_ANSWER: std::time::Duration = std::time::Duration::from_secs(3600);

    /// A router with one prefill seat and a queue of one, over the two stubs.
    /// The queue's own timeout is as far out as a pending stub's answer: a
    /// queued request that is never admitted runs into `HANG_GUARD`, not into
    /// the queue's clock.
    fn admission_test_router(prefill_url: String, decode_url: String) -> PDRouter {
        let router = PDRouter {
            prefill_admission: Some(Arc::new(PrefillAdmission::new(1, 1, PENDING_ANSWER))),
            ..create_test_pd_router()
        };
        for (url, role) in [
            (prefill_url, WorkerType::Prefill),
            (decode_url, WorkerType::Decode),
        ] {
            router
                .worker_registry
                .register_or_replace(Arc::from(create_test_worker(url, role, true)));
        }
        router
    }

    /// The prefill side's answer frees its seat before the decode side's
    /// head: a request queued behind it is admitted once the prefill stub is
    /// released, while the dispatch still waits for the decode stub. Both
    /// stubs answer only when the test lets go of their probe (their own
    /// answer is `PENDING_ANSWER` away), so each verdict is a release's
    /// effect awaited under `HANG_GUARD`, never a clock's.
    #[tokio::test]
    async fn pd_prefill_release_admits_next_request_before_decode_head() {
        use std::sync::atomic::Ordering;

        use crate::routers::common::request_lease::test_probe::spawn_release_gated_stub_with_deadline;

        for is_stream in [false, true] {
            for return_logprob in [false, true] {
                let prefill_probe = Arc::new(());
                let prefill_hold = Arc::clone(&prefill_probe);
                let decode_probe = Arc::new(());
                let decode_hold = Arc::clone(&decode_probe);
                let (prefill_url, prefill_released) = spawn_release_gated_stub_with_deadline(
                    Arc::downgrade(&prefill_probe),
                    PENDING_ANSWER,
                )
                .await;
                let (decode_url, decode_released) = spawn_release_gated_stub_with_deadline(
                    Arc::downgrade(&decode_probe),
                    PENDING_ANSWER,
                )
                .await;
                let router = admission_test_router(prefill_url, decode_url);
                let ((prefill, decode), guards) = router
                    .select_pd_pair_with_admission(
                        UNKNOWN_MODEL_ID,
                        PlacementInputs::default(),
                        None,
                        placement::Stated::nothing,
                        || None,
                    )
                    .await
                    .unwrap();
                let context = PDRequestContext {
                    route: "/generate",
                    batch_size: None,
                    is_stream,
                    return_logprob,
                    model_id: UNKNOWN_MODEL_ID,
                    headers: None,
                    caller: None,
                    samples: 1,
                    keeps_frame: false,
                };
                let mut outcome = PrefillOutcome::FromStatus;
                let ledger = AttemptLedger::default();
                let dispatch = router.execute_dual_dispatch_internal(
                    None,
                    (Bytes::from_static(b"{}"), Bytes::from_static(b"{}")),
                    context,
                    Arc::clone(&prefill),
                    guards,
                    &mut outcome,
                    &ledger,
                );
                tokio::pin!(dispatch);

                let next = router.select_pd_pair_with_admission(
                    UNKNOWN_MODEL_ID,
                    PlacementInputs::default(),
                    None,
                    placement::Stated::nothing,
                    || None,
                );
                tokio::pin!(next);
                tokio::select! {
                    biased;
                    _ = &mut dispatch => panic!("Decode must remain blocked"),
                    _ = &mut next => panic!("Prefill must remain occupied until it responds"),
                    () = tokio::task::yield_now() => {}
                }
                assert_eq!(
                    router.prefill_admission.as_ref().unwrap().queued_requests(),
                    1
                );
                assert_eq!(prefill.load(), 1);
                assert_eq!(decode.load(), 1);
                assert!(!prefill_released.load(Ordering::SeqCst));

                drop(prefill_hold);
                let (_, next_guards) = tokio::select! {
                    _ = &mut dispatch => panic!("Decode must remain blocked"),
                    result = tokio::time::timeout(HANG_GUARD, &mut next) => {
                        result.expect("completed Prefill must admit the queued request").unwrap()
                    }
                };
                assert!(prefill_released.load(Ordering::SeqCst));
                assert!(!decode_released.load(Ordering::SeqCst));
                assert_eq!(decode.load(), 2);
                drop(next_guards);
                assert_eq!(prefill.load(), 0);
                assert_eq!(decode.load(), 1);

                drop(decode_hold);
                let response = tokio::time::timeout(HANG_GUARD, dispatch)
                    .await
                    .expect("released Decode must finish");
                assert_eq!(response.status(), StatusCode::OK);
                axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                assert_eq!(prefill.load(), 0);
                assert_eq!(decode.load(), 0);
            }
        }
    }

    #[tokio::test]
    async fn pd_prefill_release_preserves_response_and_logprobs() {
        for is_stream in [false, true] {
            for return_logprob in [false, true] {
                let (prefill_url, _) = spawn_recording_stub(
                    r#"{"meta_info":{"input_token_logprobs":[[-0.1,1,"p"]]}}"#,
                )
                .await;
                let (decode_url, _) = spawn_recording_stub(if is_stream {
                    "data: {\"text\":\"answer\",\"meta_info\":{\"input_token_logprobs\":[[-0.2,2,\"d\"]]}}\n\n"
                } else {
                    r#"{"text":"answer","meta_info":{"input_token_logprobs":[[-0.2,2,"d"]]}}"#
                })
                .await;
                let router = admission_test_router(prefill_url, decode_url);
                let ((prefill, _), guards) = router
                    .select_pd_pair_with_admission(
                        UNKNOWN_MODEL_ID,
                        PlacementInputs::default(),
                        None,
                        placement::Stated::nothing,
                        || None,
                    )
                    .await
                    .unwrap();
                let mut outcome = PrefillOutcome::FromStatus;
                let response = router
                    .execute_dual_dispatch_internal(
                        None,
                        (Bytes::from_static(b"{}"), Bytes::from_static(b"{}")),
                        PDRequestContext {
                            route: "/generate",
                            batch_size: None,
                            is_stream,
                            return_logprob,
                            model_id: UNKNOWN_MODEL_ID,
                            headers: None,
                            caller: None,
                            samples: 1,
                            keeps_frame: false,
                        },
                        prefill,
                        guards,
                        &mut outcome,
                        &AttemptLedger::default(),
                    )
                    .await;
                assert_eq!(response.status(), StatusCode::OK);
                let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                let body = std::str::from_utf8(&body).unwrap();
                let value: Value = serde_json::from_str(if is_stream {
                    body.strip_prefix("data: ").unwrap().trim()
                } else {
                    body
                })
                .unwrap();
                assert_eq!(value["text"], "answer");
                assert_eq!(
                    value["meta_info"]["input_token_logprobs"],
                    if return_logprob {
                        json!([[-0.1, 1, "p"], [-0.2, 2, "d"]])
                    } else {
                        json!([[-0.2, 2, "d"]])
                    }
                );
            }
        }
    }

    /// Each side can fail while the other is still waiting for its head: a
    /// missing route exercises HTTP errors, a port that refuses the connection
    /// exercises transport errors, and a cancellation drops two pending
    /// sides. The pending side's stub answers by itself only after
    /// `PENDING_ANSWER`, far past `HANG_GUARD`, so the dispatch ending at all
    /// is the router cancelling that side; the guard only turns a hung
    /// dispatch into a failure. A loaded runner changes the test's duration,
    /// never its verdict.
    #[tokio::test]
    async fn pd_prefill_release_on_error_or_cancellation() {
        use crate::routers::common::request_lease::test_probe::spawn_immediate_stub;

        for failed_prefill in [false, true] {
            for failure in ["http", "transport", "cancel"] {
                let (blocked_url, _) =
                    spawn_delayed_stub(StatusCode::OK, json!({}), PENDING_ANSWER).await;
                let (failed_url, _refusing) = match failure {
                    "http" => (format!("{}/missing", spawn_immediate_stub().await), None),
                    "transport" => {
                        let refused = RefusedAddress::reserve();
                        (refused.http_url(), Some(refused))
                    }
                    _ => (
                        spawn_delayed_stub(StatusCode::OK, json!({}), PENDING_ANSWER)
                            .await
                            .0,
                        None,
                    ),
                };
                let (prefill_url, decode_url) = if failed_prefill {
                    (failed_url, blocked_url)
                } else {
                    (blocked_url, failed_url)
                };
                let router = admission_test_router(prefill_url, decode_url);
                let ((prefill, decode), guards) = router
                    .select_pd_pair_with_admission(
                        UNKNOWN_MODEL_ID,
                        PlacementInputs::default(),
                        None,
                        placement::Stated::nothing,
                        || None,
                    )
                    .await
                    .unwrap();
                let context = PDRequestContext {
                    route: "/generate",
                    batch_size: None,
                    is_stream: false,
                    return_logprob: false,
                    model_id: UNKNOWN_MODEL_ID,
                    headers: None,
                    caller: None,
                    samples: 1,
                    keeps_frame: false,
                };
                {
                    let mut outcome = PrefillOutcome::FromStatus;
                    let ledger = AttemptLedger::default();
                    let dispatch = router.execute_dual_dispatch_internal(
                        None,
                        (Bytes::from_static(b"{}"), Bytes::from_static(b"{}")),
                        context,
                        Arc::clone(&prefill),
                        guards,
                        &mut outcome,
                        &ledger,
                    );
                    tokio::pin!(dispatch);
                    if failure == "cancel" {
                        tokio::select! {
                            biased;
                            _ = &mut dispatch => panic!("both sides must remain blocked"),
                            () = tokio::task::yield_now() => {}
                        }
                        assert_eq!(prefill.load(), 1);
                        assert_eq!(decode.load(), 1);
                    } else {
                        let response = tokio::time::timeout(HANG_GUARD, dispatch)
                            .await
                            .expect("a failed side must cancel the pending side");
                        assert_eq!(
                            response.status(),
                            if failure == "http" {
                                StatusCode::NOT_FOUND
                            } else {
                                StatusCode::BAD_GATEWAY
                            }
                        );
                    }
                }
                assert_eq!(prefill.load(), 0);
                assert_eq!(decode.load(), 0);
            }
        }
    }

    /// A breaker that opens on two failures, whose timeout is over at once
    /// and which closes again after `successes` successes.
    fn breaker_closing_after(successes: u32) -> CircuitBreakerConfig {
        CircuitBreakerConfig {
            failure_threshold: 2,
            success_threshold: successes,
            timeout_duration: std::time::Duration::ZERO,
            ..Default::default()
        }
    }

    /// A ready decode worker built from `builder` whose breaker is half-open:
    /// it opened on two failures, its timeout is over, and `successes`
    /// successes close it, so the order of a head's success and a cut's
    /// failure is readable from its state.
    fn half_open_decode_worker_closing_after(
        builder: BasicWorkerBuilder,
        successes: u32,
    ) -> Arc<dyn Worker> {
        use smg_worker::health::circuit_breaker::CircuitState;

        let worker: Arc<dyn Worker> = Arc::new(
            builder
                .worker_type(WorkerType::Decode)
                .circuit_breaker_config(breaker_closing_after(successes))
                .build(),
        );
        worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
        worker.record_circuit_breaker_outcome(false);
        worker.record_circuit_breaker_outcome(false);
        assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);
        worker
    }

    /// A decode worker whose half-open breaker closes on one success.
    fn half_open_decode_worker() -> Arc<dyn Worker> {
        half_open_decode_worker_closing_after(BasicWorkerBuilder::new("http://decode:8000"), 1)
    }

    /// A ready prefill worker at `url`, a regular engine's.
    fn ready_prefill_worker(url: String) -> Arc<dyn Worker> {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Prefill)
                .build(),
        );
        worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
        worker
    }

    /// On a breaker that is not closed, a decode stream's successful head is
    /// recorded before the relay task is spawned, so a body the worker cuts
    /// right behind the head is sampled after the head's success and stands.
    /// Read on a current-thread runtime, where the relay cannot run before
    /// the body is polled: the half-open breaker is closed by the head as
    /// soon as the head is relayed, the response is marked so the attempt
    /// does not record it again, and the cut read afterwards is the one
    /// standing failure.
    #[tokio::test]
    async fn a_decode_heads_success_is_recorded_before_the_relay_can_sample_a_cut() {
        use smg_worker::health::circuit_breaker::CircuitState;

        let router = create_test_pd_router();
        let decode = half_open_decode_worker();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let sample = |family: &str| {
            handle
                .render()
                .lines()
                .find(|line| {
                    line.starts_with(family) && line.contains(r#"worker="http://decode:8000""#)
                })
                .map(str::to_string)
        };
        let items: Vec<Result<Bytes, std::io::Error>> = vec![
            Ok(Bytes::from_static(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
            )),
            Err(std::io::Error::other("the engine went away")),
        ];
        let upstream = http::Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, "text/event-stream")
            .body(reqwest::Body::wrap_stream(futures_util::stream::iter(
                items,
            )))
            .unwrap();

        let response = router.create_streaming_response(
            reqwest::Response::from(upstream).bytes_stream(),
            StatusCode::OK,
            None,
            false,
            RelaySource::decode_side(
                UNKNOWN_MODEL_ID,
                "/v1/chat/completions",
                Arc::clone(&decode),
            ),
            None,
            WorkerLoadGuard::with_key(Arc::clone(&decode), None),
            false,
        );

        // The head is out and the relay has not run: the success is recorded.
        assert!(head_success_recorded(&response));
        assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);
        assert!(
            sample("smg_worker_cb_outcomes_total{")
                .is_some_and(|line| line.contains(r#"outcome="success""#) && line.ends_with(" 1")),
            "{}",
            handle.render()
        );

        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body = std::str::from_utf8(&body).unwrap();
        assert!(
            body.contains("stream_error") && body.ends_with("data: [DONE]\n\n"),
            "{body}"
        );
        // The cut is the one failure after the success: sampled and standing.
        assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);
        assert_eq!(
            sample("smg_worker_cb_consecutive_failures{").as_deref(),
            Some(r#"smg_worker_cb_consecutive_failures{worker="http://decode:8000"} 1"#),
            "{}",
            handle.render()
        );
    }

    /// The attempt does not record a decode head the relay already recorded:
    /// a second success sample would count twice toward closing a half-open
    /// breaker.
    #[test]
    fn the_attempt_skips_a_decode_head_the_relay_recorded() {
        use smg_worker::health::circuit_breaker::CircuitState;

        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://prefill:8000")
                .worker_type(WorkerType::Prefill)
                .build(),
        );
        let recorded = half_open_decode_worker();
        PDRouter::record_attempt_outcomes(
            &AttemptLedger::default(),
            prefill.as_ref(),
            recorded.as_ref(),
            StatusCode::OK,
            PrefillOutcome::FromStatus,
            true,
            None,
        );
        assert_eq!(recorded.circuit_breaker_state(), CircuitState::HalfOpen);

        let unrecorded = half_open_decode_worker();
        PDRouter::record_attempt_outcomes(
            &AttemptLedger::default(),
            prefill.as_ref(),
            unrecorded.as_ref(),
            StatusCode::OK,
            PrefillOutcome::FromStatus,
            false,
            None,
        );
        assert_eq!(unrecorded.circuit_breaker_state(), CircuitState::Closed);
    }

    /// The head's success is recorded once per request on each PD path: with
    /// a breaker that closes after two successes, one clean streamed request
    /// leaves the decode worker half-open with one success sample. On the
    /// parallel path the attempt skips the head the relay recorded; the
    /// sequential path, which records the decode side before it forwards the
    /// body, leaves a streamed head's success to the relay.
    #[tokio::test]
    async fn a_streamed_decode_heads_success_is_recorded_once_on_the_parallel_and_sequential_paths()
    {
        use smg_worker::health::circuit_breaker::CircuitState;

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let success_samples = |url: &str| {
            handle
                .render()
                .lines()
                .find(|line| {
                    line.starts_with("smg_worker_cb_outcomes_total{")
                        && line.contains(&format!(r#"worker="{url}""#))
                        && line.contains(r#"outcome="success""#)
                })
                .map(str::to_string)
        };

        // The parallel path: a regular prefill engine's server.
        let (prefill_url, _seen) = spawn_recording_stub("{}").await;
        let decode_url = spawn_cut_stub(
            "/v1/chat/completions",
            "text/event-stream",
            CHAT_SSE_CHUNKS,
            false,
        )
        .await;
        let decode =
            half_open_decode_worker_closing_after(BasicWorkerBuilder::new(decode_url.clone()), 2);
        let router = create_test_pd_router();
        router
            .worker_registry
            .register_or_replace(ready_prefill_worker(prefill_url));
        router
            .worker_registry
            .register_or_replace(Arc::clone(&decode));
        let response = stream_chat_through(&router).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(body.starts_with(CHAT_SSE_CHUNKS[0].as_bytes()), "{body:?}");
        assert_eq!(
            decode.circuit_breaker_state(),
            CircuitState::HalfOpen,
            "the parallel path recorded the head's success once"
        );
        assert!(
            success_samples(&decode_url).is_some_and(|line| line.ends_with(" 1")),
            "{}",
            handle.render()
        );

        // The sequential path: a prefill engine whose side must finish first,
        // its server answering the handoff the decode side carries.
        let (prefill_url, _seen) = spawn_recording_stub(
            r#"{"kv_transfer_params":{"remote_engine_id":"eng0","remote_block_ids":[1,2]}}"#,
        )
        .await;
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(prefill_url)
                .worker_type(WorkerType::Prefill)
                .runtime_type(RuntimeType::Vllm)
                .kv_connector("NixlConnector")
                .build(),
        );
        prefill.set_status(openai_protocol::worker::WorkerStatus::Ready);
        let decode_url = spawn_cut_stub(
            "/v1/chat/completions",
            "text/event-stream",
            CHAT_SSE_CHUNKS,
            false,
        )
        .await;
        let decode = half_open_decode_worker_closing_after(
            BasicWorkerBuilder::new(decode_url.clone()).runtime_type(RuntimeType::Vllm),
            2,
        );
        let router = create_test_pd_router();
        router.worker_registry.register_or_replace(prefill);
        router
            .worker_registry
            .register_or_replace(Arc::clone(&decode));
        let response = stream_chat_through(&router).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(body.starts_with(CHAT_SSE_CHUNKS[0].as_bytes()), "{body:?}");
        assert_eq!(
            decode.circuit_breaker_state(),
            CircuitState::HalfOpen,
            "the sequential path recorded the head's success once"
        );
        assert!(
            success_samples(&decode_url).is_some_and(|line| line.ends_with(" 1")),
            "{}",
            handle.render()
        );
    }

    /// Through the chat route on a multi-threaded runtime, against a decode
    /// engine's server that writes the head and dies at once (the body's
    /// error waits behind the head): the relay task could sample the cut
    /// before the attempt recorded the head, and the head's success then
    /// erased the sample. With the head recorded before the relay is spawned,
    /// the half-open decode breaker is closed by the head and left closed by
    /// the cut, every time.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_cut_right_behind_the_decode_head_is_sampled_after_the_heads_success() {
        use smg_worker::health::circuit_breaker::CircuitState;

        const ROUNDS: usize = 40;
        let decode_url = spawn_abrupt_cut_stub("/v1/chat/completions", CHAT_SSE_CHUNKS[0]).await;
        let (prefill_url, _seen) = spawn_recording_stub("{}").await;
        let mut reopened = Vec::new();
        for round in 0..ROUNDS {
            let router = create_test_pd_router();
            let decode = half_open_decode_worker_closing_after(
                BasicWorkerBuilder::new(decode_url.clone()),
                1,
            );
            router
                .worker_registry
                .register_or_replace(ready_prefill_worker(prefill_url.clone()));
            router
                .worker_registry
                .register_or_replace(Arc::clone(&decode));
            let response = stream_chat_through(&router).await;
            assert_eq!(response.status(), StatusCode::OK);
            let _ = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let state = decode.circuit_breaker_state();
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
    async fn test_streaming_load_tracking() {
        use futures_util::StreamExt;
        use tokio::time::{sleep, Duration};

        let router = create_test_pd_router();

        let prefill_worker =
            create_test_worker("http://prefill".to_string(), WorkerType::Prefill, true);
        let decode_worker =
            create_test_worker("http://decode".to_string(), WorkerType::Decode, true);

        router
            .worker_registry
            .register_or_replace(Arc::from(prefill_worker));
        router
            .worker_registry
            .register_or_replace(Arc::from(decode_worker));

        let prefill_workers = router.worker_registry.get_prefill_workers();
        let decode_workers = router.worker_registry.get_decode_workers();

        let prefill_ref = prefill_workers[0].clone();
        let decode_ref = decode_workers[0].clone();

        assert_eq!(prefill_ref.load(), 0);
        assert_eq!(decode_ref.load(), 0);

        let (tx, rx) = mpsc::channel(SSE_CHANNEL_BUFFER);
        let stream = ReceiverStream::new(rx);

        {
            let prefill_guard = PrefillLoadGuard::Unbounded {
                _guard: WorkerLoadGuard::with_key(prefill_ref.clone(), None),
            };
            let decode_guard = WorkerLoadGuard::with_key(decode_ref.clone(), None);

            assert_eq!(prefill_ref.load(), 1);
            assert_eq!(decode_ref.load(), 1);

            let response = router.create_streaming_response(
                stream.map(Ok),
                StatusCode::OK,
                None,
                false,
                RelaySource::decode_side(UNKNOWN_MODEL_ID, "/generate", Arc::clone(&decode_ref)),
                None,
                decode_guard,
                false,
            );

            // The Prefill guard is independent of the response body.
            drop(prefill_guard);
            assert_eq!(prefill_ref.load(), 0);
            assert_eq!(decode_ref.load(), 1);

            tx.send(Bytes::from("test data")).await.unwrap();

            sleep(Duration::from_millis(10)).await;

            // Decode load is held while the response body exists.
            assert_eq!(prefill_ref.load(), 0);
            assert_eq!(decode_ref.load(), 1);

            drop(tx);

            // Response (and its body with guards) dropped here
            drop(response);
        }

        // Guards dropped when response dropped
        assert_eq!(prefill_ref.load(), 0);
        assert_eq!(decode_ref.load(), 0);
    }

    /// [`spawn_cut_stub`] without the pauses: the head and one chunk leave
    /// the engine's server, and the cut follows as soon as the server has
    /// flushed them (one yield of its task), so the body's error is right
    /// behind the head when the relay starts.
    async fn spawn_abrupt_cut_stub(path: &'static str, chunk: &'static str) -> String {
        let app = axum::Router::new().route(
            path,
            axum::routing::post(move || async move {
                let head =
                    futures_util::stream::iter(vec![Ok(Bytes::from_static(chunk.as_bytes()))]);
                let cut = futures_util::stream::once(async {
                    tokio::task::yield_now().await;
                    Err::<Bytes, std::io::Error>(std::io::Error::other("the engine went away"))
                });
                (
                    [(CONTENT_TYPE, "text/event-stream")],
                    Body::from_stream(head.chain(cut)),
                )
            }),
        );
        spawn_stub(app).await
    }

    /// A decode engine's server on `path`: answers `content_type` with
    /// `chunks`, one write each, and with `cut` ends the body with an error,
    /// so the server closes the connection before the transfer's end, as an
    /// engine's own server that dies mid-stream does.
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
                let body = futures_util::stream::iter(items).then(|item| async move {
                    // One write per chunk: the relay reads them before the cut.
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                    item
                });
                ([(CONTENT_TYPE, content_type)], Body::from_stream(body))
            }),
        );
        spawn_stub(app).await
    }

    /// A worker of `worker_type` at `url` whose circuit breaker opens on the
    /// first failure, ready to be paired.
    fn fragile_worker(url: String, worker_type: WorkerType) -> Arc<dyn Worker> {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..Default::default()
                })
                .build(),
        );
        worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
        worker
    }

    /// The router's one pair: a prefill worker whose server answers `{}` and
    /// a decode worker at `decode_url`, both with threshold-1 breakers, so a
    /// charge to either side shows.
    async fn register_fragile_pair(
        router: &PDRouter,
        decode_url: String,
    ) -> (Arc<dyn Worker>, Arc<dyn Worker>) {
        let (prefill_url, _seen) = spawn_recording_stub("{}").await;
        let prefill = fragile_worker(prefill_url, WorkerType::Prefill);
        let decode = fragile_worker(decode_url, WorkerType::Decode);
        router
            .worker_registry
            .register_or_replace(Arc::clone(&prefill));
        router
            .worker_registry
            .register_or_replace(Arc::clone(&decode));
        (prefill, decode)
    }

    async fn stream_chat_through(router: &PDRouter) -> Response {
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        router
            .route_chat(None, &tenant, Arc::new(streaming_chat()), UNKNOWN_MODEL_ID)
            .await
    }

    /// The PD router's own streaming path takes the relay's rule: a decode
    /// worker that declared its length and went away mid-body reaches the
    /// client without the decode worker's `Content-Length`, with the frames
    /// that arrived, the typed error event and `[DONE]`.
    #[tokio::test]
    async fn a_cut_sized_decode_stream_ends_with_its_error_event_and_no_length() {
        const BODY: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n\
                            data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n\
                            data: [DONE]\n\n";
        let first = BODY.find("\n\n").unwrap() + 2;
        let prefill = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(|| async { ([(CONTENT_TYPE, "text/event-stream")], DECODE_SSE) }),
        );
        let router = create_test_pd_router();
        register_pd_pair(
            &router,
            spawn_stub(prefill).await,
            test_support::spawn_sized_sse_worker_cut_after(BODY, first).await,
        );
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let response = tokio::time::timeout(
            ROUND_TRIP_GUARD,
            router.route_chat(None, &tenant, Arc::new(streaming_chat()), UNKNOWN_MODEL_ID),
        )
        .await
        .expect("the client stream starts on the decode head");
        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            !response.headers().contains_key(CONTENT_LENGTH),
            "a cut decode stream's length is not the decode worker's"
        );
        let bytes = tokio::time::timeout(
            ROUND_TRIP_GUARD,
            axum::body::to_bytes(response.into_body(), usize::MAX),
        )
        .await
        .expect("the body ends after the error event")
        .expect("response body");
        let body = std::str::from_utf8(&bytes).unwrap();
        let events = sse_events(body);
        assert_eq!(events.len(), 3, "{body}");
        assert_eq!(events[0], BODY[..first].trim_end());
        let error: Value = serde_json::from_str(events[1].strip_prefix("data: ").unwrap())
            .expect("the error event is a frame of its own");
        assert_eq!(error["error"]["type"], "stream_error", "{body}");
        assert_eq!(events[2], "data: [DONE]");
    }

    /// The decode side's answer is an event stream however the worker spells
    /// the type (a media type's name is case-insensitive, RFC 9110, section
    /// 8.3.1): the relay may change its length, so a sized
    /// `Text/Event-Stream` answer reaches the client without the decode
    /// worker's `Content-Length` too.
    #[tokio::test]
    async fn a_decode_stream_is_an_event_stream_however_the_worker_spells_its_type() {
        const BODY: &str =
            "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\ndata: [DONE]\n\n";
        for content_type in ["text/event-stream", "Text/Event-Stream"] {
            let prefill = axum::Router::new().route(
                "/v1/chat/completions",
                axum::routing::post(|| async { axum::Json(json!({})) }),
            );
            let decode = axum::Router::new().route(
                "/v1/chat/completions",
                axum::routing::post(move || async move { ([(CONTENT_TYPE, content_type)], BODY) }),
            );
            let router = create_test_pd_router();
            register_pd_pair(&router, spawn_stub(prefill).await, spawn_stub(decode).await);
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

            let response = tokio::time::timeout(
                ROUND_TRIP_GUARD,
                router.route_chat(None, &tenant, Arc::new(streaming_chat()), UNKNOWN_MODEL_ID),
            )
            .await
            .expect("the client stream starts once the prefill answered");
            assert_eq!(response.status(), StatusCode::OK, "{content_type}");
            assert!(
                !response.headers().contains_key(CONTENT_LENGTH),
                "{content_type}: the decode worker's length is not the relay's"
            );
        }
    }

    /// With logprobs asked for, the relay re-encodes each frame with the
    /// prefill's logprobs merged in, so a sized decode answer grows past its
    /// declared length: the client gets the merged frame and no length.
    #[tokio::test]
    async fn a_sized_decode_stream_with_merged_logprobs_carries_no_length() {
        const BODY: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}],\
                            \"meta_info\":{\"input_token_logprobs\":[[-0.5,2,null]]}}\n\n";
        let prefill = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(|| async {
                axum::Json(json!({"meta_info": {"input_token_logprobs": [[-0.1, 1, null]]}}))
            }),
        );
        let router = create_test_pd_router();
        // The one frame is sent whole and the body closes cleanly, so the
        // only growth is the merge's.
        register_pd_pair(
            &router,
            spawn_stub(prefill).await,
            test_support::spawn_sized_sse_worker_cut_after(BODY, BODY.len()).await,
        );
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let mut request = streaming_chat();
        request.logprobs = true;

        let response = tokio::time::timeout(
            ROUND_TRIP_GUARD,
            router.route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID),
        )
        .await
        .expect("the client stream starts once the prefill answered");
        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            !response.headers().contains_key(CONTENT_LENGTH),
            "a merged stream's length is not the decode worker's"
        );
        let bytes = tokio::time::timeout(
            ROUND_TRIP_GUARD,
            axum::body::to_bytes(response.into_body(), usize::MAX),
        )
        .await
        .expect("the body ends at the upstream's clean close")
        .expect("response body");
        assert!(
            bytes.len() > BODY.len(),
            "the merged frames grew past the declared length"
        );
        let body = std::str::from_utf8(&bytes).unwrap();
        let events = sse_events(body);
        assert_eq!(events.len(), 1, "{body}");
        let frame: Value = serde_json::from_str(events[0].strip_prefix("data: ").unwrap())
            .expect("the merged frame is one data event");
        assert_eq!(
            frame["meta_info"]["input_token_logprobs"],
            json!([[-0.1, 1, null], [-0.5, 2, null]]),
            "{body}"
        );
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

    /// A decode engine's server that closes the connection mid-stream used
    /// to leave the client a transfer that ended in an error: no event said
    /// why, and nothing counted the decode worker's failure. The relay ends
    /// the SSE response the way the regular relay and the gRPC path do, with
    /// a `stream_error` event and `[DONE]`, and the decode worker is charged;
    /// the prefill worker, whose side completed, is not.
    #[tokio::test]
    async fn a_decode_cut_mid_stream_ends_the_sse_response_with_a_typed_error_event_and_done() {
        let decode_url = spawn_cut_stub(
            "/v1/chat/completions",
            "text/event-stream",
            CHAT_SSE_CHUNKS,
            true,
        )
        .await;
        let router = create_test_pd_router();
        let (prefill, decode) = register_fragile_pair(&router, decode_url).await;

        let response = stream_chat_through(&router).await;

        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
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
        assert!(
            !decode.circuit_breaker_can_execute(),
            "the cut is the decode worker's failure: its threshold-1 breaker opens"
        );
        assert!(
            prefill.circuit_breaker_can_execute(),
            "the prefill side completed and is not charged"
        );
    }

    /// A cut that lands inside a frame (the decode engine died mid-write)
    /// leaves the partial line as it is and writes the error event on its
    /// own frame, so a client that parses frame by frame still reads the
    /// typed error.
    #[tokio::test]
    async fn a_decode_cut_inside_a_frame_writes_the_error_event_on_its_own_frame() {
        const CHUNKS: &[&str] = &[
            "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"con",
        ];
        let decode_url =
            spawn_cut_stub("/v1/chat/completions", "text/event-stream", CHUNKS, true).await;
        let router = create_test_pd_router();
        let (_prefill, decode) = register_fragile_pair(&router, decode_url).await;

        let response = stream_chat_through(&router).await;

        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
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
        assert!(!decode.circuit_breaker_can_execute());
    }

    /// On the Messages API the same cut ends the stream with the API's own
    /// error event, typed `api_error` as the gRPC path types a worker's
    /// failure there; the protocol has no `[DONE]`.
    #[tokio::test]
    async fn a_decode_cut_on_a_messages_stream_ends_it_with_the_api_s_error_event() {
        let decode_url = spawn_cut_stub(
            "/v1/messages",
            "text/event-stream",
            MESSAGES_SSE_CHUNKS,
            true,
        )
        .await;
        let router = create_test_pd_router();
        let (_prefill, decode) = register_fragile_pair(&router, decode_url).await;
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 16,
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap();

        let response = router
            .route_messages(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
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
        assert!(!decode.circuit_breaker_can_execute());
    }

    /// A body the decode engine streams under any other content type is cut
    /// as before, so a partial document is not taken for a complete one, and
    /// the decode worker is charged the same.
    #[tokio::test]
    async fn a_decode_cut_on_a_non_sse_body_still_ends_the_transfer_in_error_and_is_counted() {
        let decode_url = spawn_cut_stub(
            "/v1/chat/completions",
            "application/json",
            &["{\"choices\":[{\"message\":{\"content\":\"par"],
            true,
        )
        .await;
        let router = create_test_pd_router();
        let (_prefill, decode) = register_fragile_pair(&router, decode_url).await;

        let response = stream_chat_through(&router).await;

        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .is_err(),
            "a cut JSON body is not made to look complete"
        );
        assert!(
            !decode.circuit_breaker_can_execute(),
            "the cut is the decode worker's failure: its threshold-1 breaker opens"
        );
    }

    /// A stream the decode engine completes is relayed as it was: nothing is
    /// added and neither worker is charged.
    #[tokio::test]
    async fn a_decode_stream_that_completes_is_relayed_unchanged() {
        let decode_url = spawn_cut_stub(
            "/v1/chat/completions",
            "text/event-stream",
            CHAT_SSE_CHUNKS,
            false,
        )
        .await;
        let router = create_test_pd_router();
        let (prefill, decode) = register_fragile_pair(&router, decode_url).await;

        let response = stream_chat_through(&router).await;

        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            std::str::from_utf8(&body).unwrap(),
            CHAT_SSE_CHUNKS.concat()
        );
        assert!(decode.circuit_breaker_can_execute());
        assert!(prefill.circuit_breaker_can_execute());
    }

    /// The sequential shape's pair: a prefill engine of the handoff kind (its
    /// side runs first, its server answering the handoff the decode side
    /// carries) and a decode engine of the same runtime, both ready.
    pub(super) fn sequential_pair(prefill_url: String, decode_url: String) -> [Arc<dyn Worker>; 2] {
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(prefill_url)
                .worker_type(WorkerType::Prefill)
                .runtime_type(RuntimeType::Vllm)
                .kv_connector("NixlConnector")
                .build(),
        );
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(decode_url)
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        for worker in [&prefill, &decode] {
            worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
        }
        [prefill, decode]
    }

    /// Which dispatch shape a failure row runs on.
    #[derive(Clone, Copy, Debug)]
    pub(super) enum Shape {
        Sequential,
        Parallel,
    }

    /// What the failing side's server does.
    #[derive(Clone, Copy, Debug)]
    enum Fault {
        /// Nothing listens at its address: the call fails below HTTP.
        Unreachable,
        /// It answers the status, with an error body, before the side's
        /// first byte.
        Refuses(StatusCode),
        /// It answers a 2xx head and dies before the body's end.
        CutAfterHead,
    }

    /// The words the refusing servers put in their error body.
    const REFUSAL: &str = "the engine says no";

    /// A healthy server for `side` on `shape`: what its partner's failure is
    /// measured next to.
    async fn healthy_stub(shape: Shape, side: PdSide) -> String {
        spawn_recording_stub(healthy_answer(shape, side)).await.0
    }

    /// What a healthy server for `side` on `shape` answers.
    fn healthy_answer(shape: Shape, side: PdSide) -> &'static str {
        match (shape, side) {
            (Shape::Sequential, PdSide::Prefill) => {
                r#"{"kv_transfer_params":{"remote_engine_id":"eng0","remote_block_ids":[1,2]}}"#
            }
            (Shape::Parallel, PdSide::Prefill) => "{}",
            (_, PdSide::Decode) => r#"{"choices":[]}"#,
        }
    }

    /// A server with `fault` for the failing side; an unreachable side's
    /// refused address comes along and holds its port for the row.
    async fn faulty_stub(fault: Fault) -> (String, Option<RefusedAddress>) {
        match fault {
            Fault::Unreachable => {
                let refused = RefusedAddress::reserve();
                (refused.http_url(), Some(refused))
            }
            Fault::Refuses(status) => (
                spawn_delayed_stub(
                    status,
                    json!({"error": {"message": REFUSAL}}),
                    std::time::Duration::ZERO,
                )
                .await
                .0,
                None,
            ),
            Fault::CutAfterHead => (
                spawn_cut_stub(
                    "/v1/chat/completions",
                    "application/json",
                    &["{\"choices\":["],
                    true,
                )
                .await,
                None,
            ),
        }
    }

    /// One chat through `router`, streamed or not.
    async fn chat_through(router: &PDRouter, streamed: bool) -> Response {
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let request = serde_json::from_value(json!({
            "model": "m",
            "stream": streamed,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid chat request");
        router
            .route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
            .await
    }

    /// How a side's failure is named, row by row, on both dispatch shapes:
    /// this router answers the vocabulary the gRPC prefill-decode path
    /// answers (`routers::common::pd_failure`; the gRPC rows run in the
    /// `grpc_pd_side_failure_codes` integration test), the status the
    /// failure's own class, the message opening with the side's words and
    /// ending with the worker's own. A side that fails below HTTP is a 502
    /// under the side's start code; a status the worker answered before the
    /// side's first byte is kept as it is, a 429 included, under the same
    /// code; a side cut after its 2xx head is its stream's failure; and a
    /// streamed request the decode worker refuses gets the JSON answer an
    /// unstreamed one gets. (A decode stream cut after the response began
    /// cannot change its status and keeps the typed `stream_error` event:
    /// `a_decode_cut_mid_stream_ends_the_sse_response_with_a_typed_error_event_and_done`.)
    #[tokio::test]
    async fn a_side_failure_is_named_by_the_shared_vocabulary_on_both_dispatch_shapes() {
        use Fault::{CutAfterHead, Refuses, Unreachable};
        use PdSide::{Decode, Prefill};
        use Shape::{Parallel, Sequential};
        use SidePhase::{Start, Stream};
        const BAD_GATEWAY: StatusCode = StatusCode::BAD_GATEWAY;
        const SERVICE_UNAVAILABLE: StatusCode = StatusCode::SERVICE_UNAVAILABLE;
        const TOO_MANY_REQUESTS: StatusCode = StatusCode::TOO_MANY_REQUESTS;

        // (shape, failing side, its fault, streamed request, status, phase)
        let rows = [
            (Sequential, Prefill, Unreachable, false, BAD_GATEWAY, Start),
            (
                Sequential,
                Prefill,
                Refuses(SERVICE_UNAVAILABLE),
                false,
                SERVICE_UNAVAILABLE,
                Start,
            ),
            (
                Sequential,
                Prefill,
                Refuses(TOO_MANY_REQUESTS),
                false,
                TOO_MANY_REQUESTS,
                Start,
            ),
            (
                Sequential,
                Prefill,
                CutAfterHead,
                false,
                BAD_GATEWAY,
                Stream,
            ),
            (Sequential, Decode, Unreachable, false, BAD_GATEWAY, Start),
            (
                Sequential,
                Decode,
                Refuses(SERVICE_UNAVAILABLE),
                false,
                SERVICE_UNAVAILABLE,
                Start,
            ),
            (
                Sequential,
                Decode,
                Refuses(TOO_MANY_REQUESTS),
                false,
                TOO_MANY_REQUESTS,
                Start,
            ),
            (
                Sequential,
                Decode,
                Refuses(SERVICE_UNAVAILABLE),
                true,
                SERVICE_UNAVAILABLE,
                Start,
            ),
            (Sequential, Decode, CutAfterHead, false, BAD_GATEWAY, Stream),
            (Parallel, Prefill, Unreachable, false, BAD_GATEWAY, Start),
            (
                Parallel,
                Prefill,
                Refuses(SERVICE_UNAVAILABLE),
                false,
                SERVICE_UNAVAILABLE,
                Start,
            ),
            (
                Parallel,
                Prefill,
                Refuses(TOO_MANY_REQUESTS),
                false,
                TOO_MANY_REQUESTS,
                Start,
            ),
            (Parallel, Decode, Unreachable, false, BAD_GATEWAY, Start),
            (
                Parallel,
                Decode,
                Refuses(SERVICE_UNAVAILABLE),
                false,
                SERVICE_UNAVAILABLE,
                Start,
            ),
            (
                Parallel,
                Decode,
                Refuses(SERVICE_UNAVAILABLE),
                true,
                SERVICE_UNAVAILABLE,
                Start,
            ),
        ];
        let total = rows.len();
        let mut mismatches = Vec::new();
        for (shape, side, fault, streamed, status, phase) in rows {
            let case = format!("{shape:?} {side:?} {fault:?} streamed={streamed}");
            let (failing, _refusing) = faulty_stub(fault).await;
            let healthy = healthy_stub(shape, side.partner()).await;
            let (prefill_url, decode_url) = match side {
                Prefill => (failing, healthy),
                Decode => (healthy, failing),
            };
            let router = single_attempt_router();
            match shape {
                Sequential => {
                    for worker in sequential_pair(prefill_url, decode_url) {
                        router.worker_registry.register_or_replace(worker);
                    }
                }
                Parallel => register_pd_pair(&router, prefill_url, decode_url),
            }

            let response = chat_through(&router, streamed).await;

            // Every row is read to its end, so one run names every row that
            // answers something else.
            let got_status = response.status();
            let header_code = error_code(&response).unwrap_or("none").to_string();
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let envelope = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            let body_code = envelope["error"]["code"].as_str().unwrap_or("none");
            let message = envelope["error"]["message"].as_str().unwrap_or_default();
            let words = format!("{}: ", side.description(phase));
            let own_words = !matches!(fault, Refuses(_)) || message.ends_with(REFUSAL);
            let right = got_status == status
                && header_code == side.code(phase)
                && body_code == side.code(phase)
                && message.starts_with(&words)
                && own_words;
            if !right {
                mismatches.push(format!(
                    "{case}: expected {status} {} {words:?}..., got {got_status} header {header_code} body {body_code} {message:?} ({})",
                    side.code(phase),
                    String::from_utf8_lossy(&body).chars().take(160).collect::<String>()
                ));
            }
        }
        assert!(
            mismatches.is_empty(),
            "{} of {total} rows do not answer the shared vocabulary:\n{}",
            mismatches.len(),
            mismatches.join("\n")
        );
    }

    /// The three shapes a pair's two sides go out in. Each has its own line
    /// where the decode side is sent.
    #[derive(Clone, Copy, Debug)]
    enum Sends {
        BothAtOnce,
        PrefillFirst,
        ConcurrentWrite,
    }

    /// A router of one attempt over one healthy pair that is sent in `shape`,
    /// with Grand Central placing its pairs, and what that engine's decode
    /// stage hears (`hearing_pairs_on`).
    async fn heard_pair_router(shape: Sends) -> (PDRouter, Heard) {
        let router = single_attempt_router();
        let heard = hearing_pairs_on(&router.policy_registry, false);
        match shape {
            Sends::BothAtOnce => register_pd_pair(
                &router,
                healthy_stub(Shape::Parallel, PdSide::Prefill).await,
                healthy_stub(Shape::Parallel, PdSide::Decode).await,
            ),
            Sends::PrefillFirst => {
                let prefill = healthy_stub(Shape::Sequential, PdSide::Prefill).await;
                let decode = healthy_stub(Shape::Sequential, PdSide::Decode).await;
                for worker in sequential_pair(prefill, decode) {
                    router.worker_registry.register_or_replace(worker);
                }
            }
            Sends::ConcurrentWrite => {
                let (prefill, _) = spawn_moriio_prefill_stub(StubHandoff::Minted).await;
                let decode = healthy_stub(Shape::Sequential, PdSide::Decode).await;
                register_moriio_pair_with(
                    &router,
                    (prefill, Some("write")),
                    (decode, "write"),
                    &[CONCURRENT_WRITE],
                );
            }
        }
        (router, heard)
    }

    /// Every word Grand Central hears of one unstreamed chat request it
    /// placed on a healthy pair that is sent in `shape`, once the answer's
    /// body is read to its end.
    async fn heard_of_a_served_pair(shape: Sends) -> Vec<String> {
        let (router, heard) = heard_pair_router(shape).await;
        let response = chat_through(&router, false).await;
        assert_eq!(response.status(), StatusCode::OK, "{shape:?}");
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let heard = heard.lock().expect("the stage heard");
        heard.clone()
    }

    /// The walks of a body the pair route places, and its answer's status.
    /// The route states `caller` and hands the tenant rate limiter `tenant`:
    /// the caller on most routes, nobody on a rerank's. The engine reads the
    /// stated size nowhere yet, so the request counts its own walks.
    async fn walks_of_one_pair(
        router: &PDRouter,
        tenant: Option<&TenantRequestMeta>,
        caller: &TenantRequestMeta,
    ) -> (usize, StatusCode) {
        use crate::routers::http::router::body_sizes::WalkedRequest;

        let context = PDRequestContext {
            route: "/generate",
            batch_size: None,
            is_stream: false,
            return_logprob: false,
            model_id: UNKNOWN_MODEL_ID,
            headers: None,
            caller: Some(caller),
            samples: 1,
            keeps_frame: false,
        };
        let (request, walks) = WalkedRequest::of("one two three");
        let routing = RoutingDerivatives::default();
        let answer = router.execute_dual_dispatch(None, tenant, request, routing, context);
        let status = answer.await.status();
        (walks.load(Ordering::SeqCst), status)
    }

    /// The pair route sizes a request's body where Grand Central decides
    /// under a limit of tokens, and under no other spec. A classic pair
    /// never makes the route's call: it walks no body, whatever the
    /// callers' word says. A spec sets that word by an admission that is on
    /// and states such a limit; the case sets it by hand.
    #[tokio::test]
    async fn the_pair_route_sizes_a_body_under_a_limit_of_tokens_alone() {
        let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let charged = Some(&caller);
        let classic = single_attempt_router();
        register_pd_pair(
            &classic,
            healthy_stub(Shape::Parallel, PdSide::Prefill).await,
            healthy_stub(Shape::Parallel, PdSide::Decode).await,
        );
        limiting_tokens_on(&classic.policy_registry);
        let walked = walks_of_one_pair(&classic, charged, &caller).await;
        assert_eq!(walked, (0, StatusCode::OK), "classic");

        let (router, _heard) = heard_pair_router(Sends::BothAtOnce).await;
        let walked = walks_of_one_pair(&router, charged, &caller).await;
        assert_eq!(walked, (0, StatusCode::OK), "no limit of tokens");
        limiting_tokens_on(&router.policy_registry);
        let walked = walks_of_one_pair(&router, charged, &caller).await;
        assert_eq!(walked, (1, StatusCode::OK), "a limit of tokens");
    }

    /// A pair whose route hands the tenant rate limiter no tenant states no
    /// size under a limit of tokens: it is placed with its caller stated and
    /// its body unwalked, as a rerank's is.
    #[tokio::test]
    async fn a_pair_that_charges_no_tenant_walks_no_body_under_a_limit_of_tokens() {
        let (router, _heard) = heard_pair_router(Sends::BothAtOnce).await;
        limiting_tokens_on(&router.policy_registry);
        let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let walked = walks_of_one_pair(&router, None, &caller).await;
        assert_eq!(walked, (0, StatusCode::OK));
    }

    /// A pair the route tries again is placed again and sized once under a
    /// limit of tokens: each retry's placement reads the size that the
    /// first attempt's left in the request's cell.
    #[tokio::test]
    async fn a_retried_pair_is_sized_once_under_a_limit_of_tokens() {
        let refusing = StatusCode::SERVICE_UNAVAILABLE;
        let prefill_url = healthy_stub(Shape::Parallel, PdSide::Prefill).await;
        let (decode_url, arrivals) = refusing_stub(refusing).await;
        let router = quick_retry_router();
        let _heard = hearing_pairs_on(&router.policy_registry, false);
        register_pd_pair(&router, prefill_url, decode_url);
        limiting_tokens_on(&router.policy_registry);
        let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let walked = walks_of_one_pair(&router, Some(&caller), &caller).await;

        let attempts = arrivals.lock().unwrap().len();
        assert_eq!(attempts, router.retry_config.max_retries as usize);
        assert_eq!(walked, (1, refusing), "tried again, and sized once");
    }

    /// A pair under the tenant rate limiter and under a limit of tokens is
    /// walked once: the limiter's estimate, made before any dispatch, is
    /// the size its placement states. Under a spec with no such limit the
    /// limiter's walk is its only one too.
    #[tokio::test]
    async fn a_pair_under_the_limiter_is_walked_once_under_a_limit_of_tokens() {
        use crate::routers::http::router::body_sizes::a_limiter;

        let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let (mut router, _heard) = heard_pair_router(Sends::BothAtOnce).await;
        router.rate_limit_manager = Some(a_limiter());
        let walked = walks_of_one_pair(&router, Some(&caller), &caller).await;
        assert_eq!(walked, (1, StatusCode::OK), "no limit of tokens");
        limiting_tokens_on(&router.policy_registry);
        let walked = walks_of_one_pair(&router, Some(&caller), &caller).await;
        assert_eq!(walked, (1, StatusCode::OK), "a limit of tokens");
    }

    /// Both sides at once: the engine hears the prefill's dispatch and the
    /// decode's where the two requests go out, then each side's end where
    /// its guard is dropped, the prefill's at its answer and the decode's
    /// behind the answer's body, each with that side's own good answer.
    /// Nothing is released.
    #[tokio::test]
    async fn the_engine_hears_both_sides_of_a_pair_sent_at_once() {
        assert_eq!(
            heard_of_a_served_pair(Sends::BothAtOnce).await,
            [
                "issued",
                "issued",
                "dispatched Prefill",
                "dispatched Decode",
                "completed Ok 200",
                "completed Ok 200",
            ]
        );
    }

    /// The prefill first: the engine hears the decode's dispatch where the
    /// decode's request goes out, behind the prefill's answer, and not at the
    /// selection, where the decode's guard is made. The prefill's guard is
    /// dropped at its answer, ahead of that send. This document picks the
    /// decode with its prefill, so the engine refuses the ask behind the
    /// prefill's answer as a decode that was not left to choose: the first
    /// decode goes out, and nothing more is heard of the ask.
    #[tokio::test]
    async fn the_engine_hears_the_decode_of_a_pair_sent_behind_its_prefill() {
        assert_eq!(
            heard_of_a_served_pair(Sends::PrefillFirst).await,
            [
                "issued",
                "issued",
                "dispatched Prefill",
                "completed Ok 200",
                "dispatched Decode",
                "completed Ok 200",
            ]
        );
    }

    /// A MoRI-IO pair written concurrently: the engine hears the decode's
    /// dispatch where the decode's request goes out beside its prefill's,
    /// then the two ends as the both-at-once shape tells them.
    #[tokio::test]
    async fn the_engine_hears_both_sides_of_a_pair_written_concurrently() {
        assert_eq!(
            heard_of_a_served_pair(Sends::ConcurrentWrite).await,
            [
                "issued",
                "issued",
                "dispatched Prefill",
                "dispatched Decode",
                "completed Ok 200",
                "completed Ok 200",
            ]
        );
    }

    /// What the stage heard of each side's end, sorted: a completion or a
    /// release, as a stage that names sides says it
    /// (`hearing_pair_sides_on`). The two guards of an attempt drop in an
    /// order the cases do not hold.
    fn ends_heard(heard: &Heard) -> Vec<String> {
        let heard = heard.lock().expect("the stage heard");
        let ends = heard
            .iter()
            .filter(|word| word.starts_with("completed") || word.starts_with("released"));
        let mut ends: Vec<String> = ends.cloned().collect();
        ends.sort();
        ends
    }

    /// [`ends_heard`] once the stage heard `count` ends: a drain and a relay
    /// tell their side's end from a task of their own.
    async fn ends_heard_at(heard: &Heard, count: usize) -> Vec<String> {
        for _ in 0..2_000 {
            if ends_heard(heard).len() >= count {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        ends_heard(heard)
    }

    /// A ready worker for `side` of a pair that is sent in `shape`, whose
    /// calls time out after `timeout` where one is given.
    fn pair_worker(
        shape: Shape,
        side: PdSide,
        url: String,
        timeout: Option<std::time::Duration>,
    ) -> Arc<dyn Worker> {
        let worker_type = match side {
            PdSide::Prefill => WorkerType::Prefill,
            PdSide::Decode => WorkerType::Decode,
        };
        let mut worker = BasicWorkerBuilder::new(url).worker_type(worker_type);
        if let Shape::Sequential = shape {
            worker = worker.runtime_type(RuntimeType::Vllm);
            if side == PdSide::Prefill {
                worker = worker.kv_connector("NixlConnector");
            }
        }
        if let Some(timeout) = timeout {
            let client = http_client_builder().timeout(timeout).build().unwrap();
            worker = worker.http_client(Arc::new(client));
        }
        let worker: Arc<dyn Worker> = Arc::new(worker.build());
        worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
        worker
    }

    /// A streamed pair tells both ends from tasks of their own. The
    /// prefill's drain tells through the guard it owns. The decode's relay
    /// tells through the handle the route asked of the decode's guard,
    /// behind the body's last byte. A decode stream cut behind its good
    /// head is told as a failed connection, as the relay accounts it, and
    /// leaves the prefill its own answer.
    #[tokio::test]
    async fn the_engine_hears_both_ends_of_a_streamed_pair() {
        for (cut, decode_end) in [
            (false, "completed Decode Ok 200"),
            (true, "completed Decode ConnectFailed 502"),
        ] {
            let decode_url = spawn_cut_stub(
                "/v1/chat/completions",
                "text/event-stream",
                CHAT_SSE_CHUNKS,
                cut,
            )
            .await;
            let router = single_attempt_router();
            let heard = hearing_pair_sides_on(&router.policy_registry);
            register_fragile_pair(&router, decode_url).await;

            let response = stream_chat_through(&router).await;
            assert_eq!(response.status(), StatusCode::OK, "cut={cut}");
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!(
                ends_heard_at(&heard, 2).await,
                [decode_end, "completed Prefill Ok 200"],
                "cut={cut}"
            );
        }
    }

    /// Under a spec that limits tokens a pair states its answer's tokens on
    /// its decode's end alone. They are read off the decode's whole body,
    /// and off the frames of its stream ahead of the stream's end. The
    /// prefill's end states none. Under a spec with no such limit the
    /// decode's answer is not read for its end, which states none either.
    ///
    /// The decode's answer counts the prefix its engine was handed as
    /// cached, six of the prompt's seven tokens here. A pair states no
    /// cached part of it, whole or streamed.
    #[tokio::test]
    async fn the_engine_hears_a_pairs_tokens_on_its_decodes_end_alone() {
        const WHOLE: &str = r#"{"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":9,"prompt_tokens_details":{"cached_tokens":6}}}"#;
        const STREAMED: &[&str] = &[
            "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":9,\"prompt_tokens_details\":{\"cached_tokens\":6}}}\n\n",
            "data: [DONE]\n\n",
        ];
        for (streamed, limited) in [(false, false), (true, false), (false, true), (true, true)] {
            let router = single_attempt_router();
            let heard = hearing_pair_sides_on(&router.policy_registry);
            if limited {
                limiting_tokens_on(&router.policy_registry);
            }
            let response = if streamed {
                let decode_url =
                    spawn_cut_stub("/v1/chat/completions", "text/event-stream", STREAMED, false)
                        .await;
                register_fragile_pair(&router, decode_url).await;
                stream_chat_through(&router).await
            } else {
                register_pd_pair(
                    &router,
                    healthy_stub(Shape::Parallel, PdSide::Prefill).await,
                    spawn_recording_stub(WHOLE).await.0,
                );
                chat_through(&router, false).await
            };
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "streamed={streamed} limited={limited}"
            );
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let decode_end = if limited {
                "completed Decode Ok 200 in 7 out 9"
            } else {
                "completed Decode Ok 200"
            };
            assert_eq!(
                ends_heard_at(&heard, 2).await,
                [decode_end, "completed Prefill Ok 200"],
                "streamed={streamed} limited={limited}"
            );
        }
    }

    /// Under a spec that limits tokens a pair states the tokens of its
    /// decode's whole `/generate` answer on the decode's end, read by the
    /// tenant rate limiter's reader: a prompt of two samples is counted
    /// once.
    #[tokio::test]
    async fn the_engine_hears_a_pairs_generate_tokens_on_its_decodes_end() {
        const SAMPLES: &str = r#"[{"meta_info":{"prompt_tokens":7,"completion_tokens":9}},{"meta_info":{"prompt_tokens":7,"completion_tokens":4}}]"#;
        let router = single_attempt_router();
        let heard = hearing_pair_sides_on(&router.policy_registry);
        limiting_tokens_on(&router.policy_registry);
        register_pd_pair(
            &router,
            healthy_stub(Shape::Parallel, PdSide::Prefill).await,
            spawn_recording_stub(SAMPLES).await.0,
        );
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let request: GenerateRequest = serde_json::from_value(json!({
            "text": "a prompt",
            "sampling_params": {"n": 2},
        }))
        .expect("a generate request");

        let response = router
            .route_generate(None, &tenant, request, UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();

        assert_eq!(
            ends_heard_at(&heard, 2).await,
            [
                "completed Decode Ok 200 in 7 out 13",
                "completed Prefill Ok 200"
            ]
        );
    }

    /// Each side of a pair is told its own answer where its route records
    /// that side, row by row on both dispatch shapes. It is told the status
    /// its worker answered, as the worker's own. Or it is told the status
    /// the route made of its failed call, as no answer of the worker's. A
    /// side the gateway dropped is told by nobody: a decode that was never
    /// sent is released, and the partner of a side that failed first ends
    /// with no status. Where both sides go out at once and the decode
    /// fails, the prefill's server never answers, so the prefill is in
    /// flight when it is dropped.
    #[tokio::test]
    async fn the_engine_hears_each_sides_own_answer_where_a_side_fails() {
        use Fault::{CutAfterHead, Refuses, Unreachable};
        use PdSide::{Decode, Prefill};
        use Shape::{Parallel, Sequential};
        const UNAVAILABLE: Fault = Refuses(StatusCode::SERVICE_UNAVAILABLE);
        const BUSY: Fault = Refuses(StatusCode::TOO_MANY_REQUESTS);
        const NEVER_SENT: &str = "released Decode Abandoned";
        const DROPPED: &str = "Cancelled";
        const GOOD: &str = "Ok 200";
        const NO_CONNECTION: &str = "ConnectFailed 502";
        const SERVER: &str = "ServerError 503";
        const CLIENT: &str = "ClientError 429";

        // (shape, failing side, its fault, streamed request, the decode's
        // end, the prefill's end). An end is a completion's class, with its
        // status where one was told, or the release of a decode never sent.
        let rows = [
            // One behind the other: a prefill's failure ends the request
            // ahead of the decode's send.
            (
                Sequential,
                Prefill,
                Unreachable,
                false,
                NEVER_SENT,
                NO_CONNECTION,
            ),
            (Sequential, Prefill, UNAVAILABLE, false, NEVER_SENT, SERVER),
            (Sequential, Prefill, BUSY, false, NEVER_SENT, CLIENT),
            (
                Sequential,
                Prefill,
                CutAfterHead,
                false,
                NEVER_SENT,
                NO_CONNECTION,
            ),
            // A decode fails behind a prefill that was told its good answer.
            (Sequential, Decode, Unreachable, false, NO_CONNECTION, GOOD),
            (Sequential, Decode, UNAVAILABLE, false, SERVER, GOOD),
            (Sequential, Decode, UNAVAILABLE, true, SERVER, GOOD),
            (Sequential, Decode, CutAfterHead, false, NO_CONNECTION, GOOD),
            // Both at once: the decode was sent, and is dropped where its
            // prefill fails first.
            (
                Parallel,
                Prefill,
                Unreachable,
                false,
                DROPPED,
                NO_CONNECTION,
            ),
            (Parallel, Prefill, UNAVAILABLE, false, DROPPED, SERVER),
            (Parallel, Prefill, BUSY, false, DROPPED, CLIENT),
            // A prefill body that breaks off while it is only consumed does
            // not end the request: the decode's answer is the client's.
            (Parallel, Prefill, CutAfterHead, false, GOOD, NO_CONNECTION),
            // Both at once, and the decode fails while its prefill is in
            // flight: the prefill is dropped.
            (Parallel, Decode, Unreachable, false, NO_CONNECTION, DROPPED),
            (Parallel, Decode, UNAVAILABLE, false, SERVER, DROPPED),
            (Parallel, Decode, UNAVAILABLE, true, SERVER, DROPPED),
        ];
        let total = rows.len();
        let mut mismatches = Vec::new();
        for (shape, side, fault, streamed, decode_end, prefill_end) in rows {
            let (failing, _refusing) = faulty_stub(fault).await;
            let healthy = match (shape, side) {
                (Parallel, Decode) => spawn_held_stub("{}").await.url,
                _ => healthy_stub(shape, side.partner()).await,
            };
            let (prefill_url, decode_url) = match side {
                Prefill => (failing, healthy),
                Decode => (healthy, failing),
            };
            let router = single_attempt_router();
            let heard = hearing_pair_sides_on(&router.policy_registry);
            register_fleet(&router, shape, &prefill_url, &[decode_url.as_str()]);

            let response = chat_through(&router, streamed).await;
            let status = response.status();
            drop(response);
            let said = |side: &str, end: &str| match end {
                NEVER_SENT => NEVER_SENT.to_owned(),
                end => format!("completed {side} {end}"),
            };
            let mut ends = [said("Decode", decode_end), said("Prefill", prefill_end)];
            ends.sort_unstable();
            let got = ends_heard(&heard);
            if got != ends {
                mismatches.push(format!(
                    "{shape:?} {side:?} {fault:?} streamed={streamed}: answered {status}, heard {got:?}, expected {ends:?}"
                ));
            }
        }
        assert!(
            mismatches.is_empty(),
            "{} of {total} rows tell another end:\n{}",
            mismatches.len(),
            mismatches.join("\n")
        );
    }

    /// A prefill that answers a success other than 200 is told by what its
    /// route's read keeps of it. Sent at once with its decode, the read
    /// answers the worker's own status, and so does the drain of a streamed
    /// pair: the prefill is told it. Sent ahead of its decode, the read
    /// keeps the body and no status, and the prefill's good answer is told
    /// as status 200. The class is `Ok` on each, and the decode is told its
    /// own 200.
    #[tokio::test]
    async fn the_engine_hears_a_prefills_other_success_by_what_its_read_keeps() {
        for (shape, streamed, prefill_end) in [
            (Shape::Parallel, false, "completed Prefill Ok 202"),
            (Shape::Parallel, true, "completed Prefill Ok 202"),
            (Shape::Sequential, false, "completed Prefill Ok 200"),
        ] {
            let answer = serde_json::from_str(healthy_answer(shape, PdSide::Prefill))
                .expect("a healthy answer is JSON");
            let (prefill_url, _) =
                spawn_delayed_stub(StatusCode::ACCEPTED, answer, std::time::Duration::ZERO).await;
            let decode_url = if streamed {
                let (path, kind) = ("/v1/chat/completions", "text/event-stream");
                spawn_cut_stub(path, kind, CHAT_SSE_CHUNKS, false).await
            } else {
                healthy_stub(shape, PdSide::Decode).await
            };
            let router = single_attempt_router();
            let heard = hearing_pair_sides_on(&router.policy_registry);
            register_fleet(&router, shape, &prefill_url, &[decode_url.as_str()]);

            let response = chat_through(&router, streamed).await;
            assert_eq!(response.status(), StatusCode::OK, "{shape:?} {streamed}");
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            // A drain and a relay tell their side's end from a task of
            // their own.
            assert_eq!(
                ends_heard_at(&heard, 2).await,
                ["completed Decode Ok 200", prefill_end],
                "{shape:?} {streamed}"
            );
        }
    }

    /// Both sides at once, and the decode fails behind a prefill that had
    /// answered. The engine hears the prefill's own good answer, told where
    /// its guard was let go, and then the decode's refusal. The breaker's
    /// record differs: the attempt is the decode's own failure, recorded on
    /// the decode alone, so nothing is recorded on the prefill.
    #[tokio::test]
    async fn the_engine_hears_a_prefills_own_answer_ahead_of_its_decodes_failure() {
        let decode_stub = spawn_held_stub_answering(
            StatusCode::SERVICE_UNAVAILABLE,
            |_| json!({"error": {"message": REFUSAL}}),
        )
        .await;
        let router = single_attempt_router();
        let heard = hearing_pair_sides_on(&router.policy_registry);
        let (prefill, decode) = register_fragile_pair(&router, decode_stub.url.clone()).await;

        let prefill_ends = async {
            decode_stub.reached.notified().await;
            assert_eq!(ends_heard_at(&heard, 1).await, ["completed Prefill Ok 200"]);
            decode_stub.answers.notify_one();
        };
        let (response, ()) = served_beside(chat_through(&router, false), prefill_ends).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        drop(response);

        assert_eq!(
            ends_heard(&heard),
            [
                "completed Decode ServerError 503",
                "completed Prefill Ok 200"
            ]
        );
        assert!(!decode.circuit_breaker_can_execute());
        assert!(prefill.circuit_breaker_can_execute());
    }

    /// The request's own timeout on a pair. One behind the other, the side
    /// whose call met it is told the timeout. A prefill that had answered
    /// was told its answer, and a decode that was never sent is released.
    /// Both at once, the engine hears the timeout on the decode always, as
    /// the attempt records it. On the prefill it hears the timeout where
    /// the prefill's own call met it, and the prefill's own answer where it
    /// had answered. It hears nothing where the prefill was still in
    /// flight. The breaker's record differs in those last two: the
    /// attempt's 504 is recorded on both workers.
    #[tokio::test]
    async fn the_engine_hears_the_requests_own_timeout_by_what_each_side_had_done() {
        use std::time::Duration;

        use Shape::{Parallel, Sequential};
        const SHORT: Option<Duration> = Some(Duration::from_millis(300));
        // Long enough for the other side's answer to come first on a loaded
        // machine.
        const AMPLE: Option<Duration> = Some(Duration::from_secs(3));
        const SILENT: Duration = Duration::from_secs(30);
        const AT_ONCE: (Duration, Option<Duration>) = (Duration::ZERO, None);
        const TIMED_OUT: &str = "completed Decode Timeout 504";

        // (shape, the prefill's delay and timeout, the decode's delay and
        // timeout, the decode's end, the prefill's end)
        let rows = [
            (
                Sequential,
                (SILENT, SHORT),
                AT_ONCE,
                "released Decode Abandoned",
                "completed Prefill Timeout 504",
            ),
            (
                Sequential,
                AT_ONCE,
                (SILENT, SHORT),
                TIMED_OUT,
                "completed Prefill Ok 200",
            ),
            // The prefill had answered when the decode's call timed out.
            (
                Parallel,
                AT_ONCE,
                (SILENT, AMPLE),
                TIMED_OUT,
                "completed Prefill Ok 200",
            ),
            // The prefill was still in flight.
            (
                Parallel,
                (SILENT, None),
                (SILENT, SHORT),
                TIMED_OUT,
                "completed Prefill Cancelled",
            ),
            // The prefill's own call met the timeout.
            (
                Parallel,
                (SILENT, SHORT),
                AT_ONCE,
                TIMED_OUT,
                "completed Prefill Timeout 504",
            ),
        ];
        for (shape, prefill, decode, decode_end, prefill_end) in rows {
            let case = format!("{shape:?}: {decode_end}, {prefill_end}");
            let router = single_attempt_router();
            let heard = hearing_pair_sides_on(&router.policy_registry);
            for ((delay, timeout), side) in [(prefill, PdSide::Prefill), (decode, PdSide::Decode)] {
                let reply =
                    serde_json::from_str(healthy_answer(shape, side)).expect("a JSON reply");
                let (url, _arrivals) = spawn_delayed_stub(StatusCode::OK, reply, delay).await;
                let worker = pair_worker(shape, side, url, timeout);
                router.worker_registry.register_or_replace(worker);
            }

            let response = chat_through(&router, false).await;
            assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT, "{case}");
            drop(response);
            let mut ends = [decode_end, prefill_end];
            ends.sort_unstable();
            assert_eq!(ends_heard(&heard), ends, "{case}");
        }
    }

    /// A side's body over the payload limit is told as the server's error
    /// on that side: the worker answered, and the route refused what it
    /// gave. One behind the other the prefill's handoff is over
    /// the limit and the decode is never sent. Both at once the decode's
    /// body is over it behind a good prefill. Or the prefill's body is,
    /// which the route reads whole where the request asks for logprobs, and
    /// the decode is dropped.
    #[tokio::test]
    async fn the_engine_hears_a_body_over_the_limit_as_the_servers_error() {
        const OVER: &str =
            r#"{"object":"response","output":"one side's answer above the payload limit"}"#;
        const NEVER_SENT: &str = "released Decode Abandoned";
        const DECODE_REFUSED: &str = "completed Decode ServerError 502";
        const PREFILL_REFUSED: &str = "completed Prefill ServerError 502";
        // (shape, the prefill's answer, the decode's answer, logprobs, the
        // decode's end, the prefill's end)
        let rows = [
            (
                Shape::Sequential,
                healthy_answer(Shape::Sequential, PdSide::Prefill),
                "{}",
                false,
                NEVER_SENT,
                PREFILL_REFUSED,
            ),
            (
                Shape::Parallel,
                "{}",
                OVER,
                false,
                DECODE_REFUSED,
                "completed Prefill Ok 200",
            ),
            (
                Shape::Parallel,
                "{}",
                OVER,
                true,
                DECODE_REFUSED,
                "completed Prefill Ok 200",
            ),
            (
                Shape::Parallel,
                OVER,
                "{}",
                true,
                "completed Decode Cancelled",
                PREFILL_REFUSED,
            ),
        ];
        for (shape, prefill, decode, logprobs, decode_end, prefill_end) in rows {
            let case = format!("{shape:?} logprobs={logprobs}: {decode_end}, {prefill_end}");
            let router = PDRouter {
                max_payload_size: 64,
                ..single_attempt_router()
            };
            let heard = hearing_pair_sides_on(&router.policy_registry);
            for (reply, side) in [(prefill, PdSide::Prefill), (decode, PdSide::Decode)] {
                let (url, _seen) = spawn_recording_stub(reply).await;
                let worker = pair_worker(shape, side, url, None);
                router.worker_registry.register_or_replace(worker);
            }
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            let chat: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "logprobs": logprobs,
            }))
            .expect("valid chat request");

            let response = router
                .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
                .await;
            assert_eq!(response.status(), StatusCode::BAD_GATEWAY, "{case}");
            drop(response);
            let mut ends = [decode_end, prefill_end];
            ends.sort_unstable();
            assert_eq!(ends_heard(&heard), ends, "{case}");
        }
    }

    /// The route reads a prefill's body whole where the request asks for
    /// logprobs. One that its worker cuts short is told as a failed
    /// connection: the refusal is the route's own, and no answer of the
    /// worker's stands. The decode is dropped.
    #[tokio::test]
    async fn the_engine_hears_a_prefill_body_cut_while_read_whole_as_a_failed_connection() {
        let (prefill_url, _refusing) = faulty_stub(Fault::CutAfterHead).await;
        let decode_url = healthy_stub(Shape::Parallel, PdSide::Decode).await;
        let router = single_attempt_router();
        let heard = hearing_pair_sides_on(&router.policy_registry);
        for (url, side) in [(prefill_url, PdSide::Prefill), (decode_url, PdSide::Decode)] {
            let worker = pair_worker(Shape::Parallel, side, url, None);
            router.worker_registry.register_or_replace(worker);
        }
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "logprobs": true,
        }))
        .expect("valid chat request");

        let response = router
            .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        drop(response);
        assert_eq!(
            ends_heard(&heard),
            [
                "completed Decode Cancelled",
                "completed Prefill ConnectFailed 502"
            ]
        );
    }

    /// The drain's twin of the case above: a streamed pair's prefill body
    /// that breaks off under its drain is told as a failed connection, no
    /// answer of the worker's. The decode's stream is the client's and ends
    /// well.
    #[tokio::test]
    async fn the_engine_hears_a_prefill_body_cut_under_its_drain_as_a_failed_connection() {
        let (prefill_url, _refusing) = faulty_stub(Fault::CutAfterHead).await;
        let decode_url = spawn_cut_stub(
            "/v1/chat/completions",
            "text/event-stream",
            CHAT_SSE_CHUNKS,
            false,
        )
        .await;
        let router = single_attempt_router();
        let heard = hearing_pair_sides_on(&router.policy_registry);
        register_fleet(
            &router,
            Shape::Parallel,
            &prefill_url,
            &[decode_url.as_str()],
        );

        let response = stream_chat_through(&router).await;
        assert_eq!(response.status(), StatusCode::OK);
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            ends_heard_at(&heard, 2).await,
            [
                "completed Decode Ok 200",
                "completed Prefill ConnectFailed 502"
            ]
        );
    }

    /// A fan-out of more than one answer sends no prefill. The route lets
    /// the prefill's guard go unsent and tells its end nothing, and the
    /// decode is told its own answer.
    #[tokio::test]
    async fn the_engine_hears_no_answer_of_a_prefill_a_fan_out_never_sends() {
        let (prefill_url, prefill_seen) =
            spawn_recording_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
        let decode_url = healthy_stub(Shape::Sequential, PdSide::Decode).await;
        let router = single_attempt_router();
        let heard = hearing_pair_sides_on(&router.policy_registry);
        register_fleet(
            &router,
            Shape::Sequential,
            &prefill_url,
            &[decode_url.as_str()],
        );
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let request = serde_json::from_value(json!({
            "model": "m",
            "n": 2,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid chat request");

        let response = router
            .route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();

        assert!(taken(&prefill_seen).is_empty(), "no prefill is sent");
        let ends = ends_heard(&heard);
        assert_eq!(ends.len(), 2, "{ends:?}");
        assert_eq!(ends[0], "completed Decode Ok 200");
        // The prefill's end, whatever its word, states no status.
        let stated = ends[1].ends_with(|last: char| last.is_ascii_digit());
        assert!(ends[1].contains("Prefill") && !stated, "{ends:?}");
    }

    /// A MoRI-IO pair written concurrently tells the side that answered and
    /// leaves the side it dropped to nobody. The rows: a decode that
    /// refuses, or whose call fails, while its prefill is in flight, and a
    /// prefill that does either while its decode is.
    #[tokio::test]
    async fn the_engine_hears_the_side_that_answered_of_a_pair_written_concurrently() {
        use Fault::{Refuses, Unreachable};
        const UNAVAILABLE: Fault = Refuses(StatusCode::SERVICE_UNAVAILABLE);
        // (the side that fails, its fault, the decode's end, the prefill's
        // end)
        let rows = [
            (
                PdSide::Decode,
                UNAVAILABLE,
                "completed Decode ServerError 503",
                "completed Prefill Cancelled",
            ),
            (
                PdSide::Decode,
                Unreachable,
                "completed Decode ConnectFailed 502",
                "completed Prefill Cancelled",
            ),
            (
                PdSide::Prefill,
                UNAVAILABLE,
                "completed Decode Cancelled",
                "completed Prefill ServerError 503",
            ),
            // The route's own answer for a call that failed is no answer
            // of the worker's.
            (
                PdSide::Prefill,
                Unreachable,
                "completed Decode Cancelled",
                "completed Prefill ConnectFailed 502",
            ),
        ];
        for (fails, fault, decode_end, prefill_end) in rows {
            let case = format!("{fails:?} {fault:?}");
            let (failing, _refusing) = faulty_stub(fault).await;
            // Never let to answer: in flight where its partner fails.
            let held = spawn_held_stub("{}").await;
            let (prefill_url, decode_url) = match fails {
                PdSide::Prefill => (failing, held.url.clone()),
                PdSide::Decode => (held.url.clone(), failing),
            };
            let router = single_attempt_router();
            let heard = hearing_pair_sides_on(&router.policy_registry);
            register_moriio_pair_with(
                &router,
                (prefill_url, Some("write")),
                (decode_url, "write"),
                &[CONCURRENT_WRITE],
            );

            let response = moriio_call(&router, "/v1/chat/completions", None, &json!({})).await;
            assert!(!response.status().is_success(), "{case}");
            drop(response);
            assert_eq!(ends_heard(&heard), [decode_end, prefill_end], "{case}");
        }
    }

    /// A MoRI-IO pair written concurrently whose decode's call fails behind
    /// a prefill that had answered. The engine hears the prefill's own good
    /// answer, told where its load was let go, and then the decode's failed
    /// connection, as the route answers it.
    #[tokio::test]
    async fn the_engine_hears_a_concurrent_writes_prefill_ahead_of_its_decodes_failed_call() {
        let (prefill, _) = spawn_moriio_prefill_stub(StubHandoff::Minted).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let decode = format!("http://{}", listener.local_addr().unwrap());
        let router = single_attempt_router();
        let heard = hearing_pair_sides_on(&router.policy_registry);
        register_moriio_pair_with(
            &router,
            (prefill, Some("write")),
            (decode, "write"),
            &[CONCURRENT_WRITE],
        );

        let decode_hangs_up = async {
            // The decode's call is taken and left without an answer.
            let held = listener.accept().await.unwrap();
            assert_eq!(ends_heard_at(&heard, 1).await, ["completed Prefill Ok 200"]);
            drop(held);
            // The route sends the call once more: it is hung up on too.
            drop(listener.accept().await.unwrap());
        };
        let no_fields = json!({});
        let call = moriio_call(&router, "/v1/chat/completions", None, &no_fields);
        let (response, ()) = served_beside(call, decode_hangs_up).await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        drop(response);

        assert_eq!(
            ends_heard(&heard),
            [
                "completed Decode ConnectFailed 502",
                "completed Prefill Ok 200"
            ]
        );
    }

    /// The last word the engine hears of one count request. The router
    /// makes one attempt on its one prefill worker at `url`, under a payload
    /// `limit` and the call's own `timeout` where one is given.
    async fn count_heard(
        url: String,
        limit: Option<usize>,
        timeout: Option<std::time::Duration>,
    ) -> Option<String> {
        let mut router = single_attempt_router();
        if let Some(limit) = limit {
            router.max_payload_size = limit;
        }
        let heard = hearing_engine_on(&router.policy_registry);
        let worker = pair_worker(Shape::Parallel, PdSide::Prefill, url, timeout);
        router.worker_registry.register_or_replace(worker);
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let body = serde_json::from_value(json!({"model": "m", "messages": []})).unwrap();

        let response = router
            .route_messages_count_tokens(None, &tenant, body, UNKNOWN_MODEL_ID)
            .await;
        drop(response);
        let heard = heard.lock().expect("the stage heard");
        heard.last().cloned()
    }

    /// The count route places one prefill worker and keeps its answer to
    /// its end. The engine hears the count's outcome beside each record on
    /// the worker. It hears the worker's own status where it answered, and
    /// a failed connection where its call failed below HTTP. It hears the
    /// server's error where its answer was over the payload limit.
    ///
    /// It hears the request's own timeout where the call met it, ahead of
    /// the answer's head or in its body. It hears a failed connection where
    /// the body broke off.
    #[tokio::test]
    async fn the_engine_hears_a_count_requests_outcome() {
        use std::time::Duration;

        const SHORT: Option<Duration> = Some(Duration::from_millis(300));
        const TIMED_OUT: &str = "completed Timeout 504";

        // (the worker's fault, a payload limit under its answer, the end)
        let rows = [
            (None, None, "completed Ok 200"),
            (
                Some(Fault::Refuses(StatusCode::SERVICE_UNAVAILABLE)),
                None,
                "completed ServerError 503",
            ),
            (
                Some(Fault::Unreachable),
                None,
                "completed ConnectFailed 502",
            ),
            (None, Some(8), "completed ServerError 502"),
        ];
        for (fault, limit, end) in rows {
            let (url, _refusing) = match fault {
                None => (spawn_recording_stub(r#"{"input_tokens":3}"#).await.0, None),
                Some(fault) => faulty_stub(fault).await,
            };
            let heard = count_heard(url, limit, None).await;
            assert_eq!(heard.as_deref(), Some(end), "{fault:?} {limit:?}");
        }

        // (what the worker's server does, the call's own timeout, the end)
        // A loaded machine may meet the timeout ahead of the stalled body's
        // head: the word is the same.
        let (silent, _) =
            spawn_delayed_stub(StatusCode::OK, json!({}), Duration::from_secs(30)).await;
        let rows = [
            ("sends no head", silent, SHORT, TIMED_OUT),
            (
                "stalls in its body",
                spawn_stalled_body_stub().await,
                SHORT,
                TIMED_OUT,
            ),
            (
                "breaks its body off",
                spawn_cut_body_stub().await,
                None,
                "completed ConnectFailed 502",
            ),
        ];
        for (serves, url, timeout, end) in rows {
            let heard = count_heard(url, None, timeout).await;
            assert_eq!(heard.as_deref(), Some(end), "{serves}");
        }
    }

    /// A decode that is never sent is no dispatch: where the prefill refuses
    /// a pair that is sent prefill first, the engine hears the prefill's
    /// dispatch and its end with the refusal's status, and the decode's side
    /// released. The decode worker was counted from the selection, and is
    /// counted no more.
    #[tokio::test]
    async fn the_engine_hears_a_decode_that_is_never_sent_as_released() {
        let router = single_attempt_router();
        let heard = hearing_pairs_on(&router.policy_registry, false);
        let (prefill, _) = faulty_stub(Fault::Refuses(StatusCode::SERVICE_UNAVAILABLE)).await;
        let decode = healthy_stub(Shape::Sequential, PdSide::Decode).await;
        let [_, decode] = sequential_pair(prefill, decode).map(|worker| {
            router
                .worker_registry
                .register_or_replace(Arc::clone(&worker));
            worker
        });

        let response = chat_through(&router, false).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        drop(response);

        let mut heard = heard.lock().expect("the stage heard").clone();
        heard.sort();
        assert_eq!(
            heard,
            [
                "completed ServerError 503",
                "dispatched Prefill",
                "issued",
                "issued",
                "released Abandoned",
            ]
        );
        assert_eq!(decode.load(), 0);
    }

    /// Under a document that picks a pair's decode behind its prefill, the
    /// prefill-first dispatch asks the decode again once the prefill has
    /// answered. With one decode the answer names it again, and it stands:
    /// the engine books the decode at the ask and tells the prefill's end,
    /// which it held back for that booking, and it hears the decode's
    /// dispatch where the decode's request goes out.
    #[tokio::test]
    async fn a_decode_asked_again_behind_its_prefill_stands_where_it_is_named_again() {
        let router = single_attempt_router();
        let heard = hearing_pairs_on(&router.policy_registry, true);
        let prefill = healthy_stub(Shape::Sequential, PdSide::Prefill).await;
        let decode = healthy_stub(Shape::Sequential, PdSide::Decode).await;
        for worker in sequential_pair(prefill, decode) {
            router.worker_registry.register_or_replace(worker);
        }

        let response = chat_through(&router, false).await;
        assert_eq!(response.status(), StatusCode::OK);
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            *heard.lock().expect("the stage heard"),
            [
                "issued",
                "dispatched Prefill",
                "issued",
                "completed Ok 200",
                "dispatched Decode",
                "completed Ok 200",
            ]
        );
    }

    /// A pair the classic policies picked has nothing to ask behind its
    /// prefill's answer: the route's one call answers the guard it was
    /// handed, which counts the decode as before, and never makes the call
    /// that reads the pair index again.
    #[test]
    fn a_classic_pair_reads_no_pair_index_behind_its_prefill() {
        let router = create_test_pd_router();
        let [_, decode] = sequential_pair("http://p:1".to_owned(), "http://d:1".to_owned());
        let first = Placed::from(Arc::clone(&decode));
        let ahead = first.ahead(None);

        let (moved, guard) = router.decode_again(
            UNKNOWN_MODEL_ID,
            &|| panic!("a classic pair reads the pair index again"),
            PlacementInputs::default(),
            &first,
            ahead,
        );
        assert!(moved.is_none(), "a classic pair's decode stands");
        assert!(guard.counts(&decode));
        assert_eq!(decode.load(), 1);
        drop(first.sent(guard));
        assert_eq!(decode.load(), 0);
    }

    /// A server that says when a request reached it and answers when the
    /// case lets it, with how many requests reached it.
    struct HeldStub {
        url: String,
        hits: Arc<AtomicUsize>,
        reached: Arc<tokio::sync::Notify>,
        answers: Arc<tokio::sync::Notify>,
    }

    /// A [`HeldStub`] that answers `reply` as JSON on every path.
    async fn spawn_held_stub(reply: &'static str) -> HeldStub {
        let reply: Value = serde_json::from_str(reply).expect("a JSON reply");
        spawn_held_stub_with(move |_| reply.clone()).await
    }

    /// A [`HeldStub`] that answers, on every path, what `reply` makes of the
    /// JSON body it was sent.
    async fn spawn_held_stub_with(
        reply: impl Fn(&Value) -> Value + Clone + Send + Sync + 'static,
    ) -> HeldStub {
        spawn_held_stub_answering(StatusCode::OK, reply).await
    }

    /// [`spawn_held_stub_with`] under `status`.
    async fn spawn_held_stub_answering(
        status: StatusCode,
        reply: impl Fn(&Value) -> Value + Clone + Send + Sync + 'static,
    ) -> HeldStub {
        let hits = Arc::new(AtomicUsize::new(0));
        let reached = Arc::new(tokio::sync::Notify::new());
        let answers = Arc::new(tokio::sync::Notify::new());
        let held = (
            Arc::clone(&hits),
            Arc::clone(&reached),
            Arc::clone(&answers),
        );
        let app = axum::Router::new().fallback(axum::routing::any(move |req: Request| {
            let (hits, reached, answers) = held.clone();
            let reply = reply.clone();
            async move {
                let bytes = axum::body::to_bytes(req.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                let sent: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                hits.fetch_add(1, Ordering::SeqCst);
                reached.notify_one();
                answers.notified().await;
                (status, axum::Json(reply(&sent)))
            }
        }));
        HeldStub {
            url: spawn_stub(app).await,
            hits,
            reached,
            answers,
        }
    }

    /// `served` driven beside `meanwhile`, the steps a case takes while its
    /// request is in flight, with what those steps answer. An answer that
    /// comes before the steps end fails the case: its steps would wait for
    /// ever on a server the request never reached.
    async fn served_beside<T>(
        served: impl std::future::Future<Output = Response>,
        meanwhile: impl std::future::Future<Output = T>,
    ) -> (Response, T) {
        tokio::pin!(served, meanwhile);
        let stepped = tokio::select! {
            biased;
            stepped = &mut meanwhile => stepped,
            response = &mut served => {
                panic!("answered {} before the case's steps ended", response.status())
            }
        };
        (served.await, stepped)
    }

    /// The request moves where the answer names another decode. Here the
    /// decode the selection named stops being ready while the prefill runs:
    /// the ask behind the prefill's answer names the other decode, which is
    /// sent the request and counted for it, and the first is sent nothing
    /// and is counted no more. The engine hears one decode's dispatch and
    /// end, and no release.
    #[tokio::test]
    async fn a_decode_that_stops_being_ready_behind_its_prefill_hands_the_request_on() {
        let prefill_stub =
            spawn_held_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
        let first_stub = spawn_held_stub(r#"{"choices":[]}"#).await;
        let second_stub = spawn_held_stub(r#"{"choices":[]}"#).await;

        let router = single_attempt_router();
        let heard = hearing_pairs_on(&router.policy_registry, true);
        let [prefill, first] = sequential_pair(prefill_stub.url.clone(), first_stub.url.clone());
        let second: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(second_stub.url.clone())
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        second.set_status(openai_protocol::worker::WorkerStatus::Ready);
        for worker in [&prefill, &first, &second] {
            router
                .worker_registry
                .register_or_replace(Arc::clone(worker));
        }

        let leaves = async {
            prefill_stub.reached.notified().await;
            // The decode the selection named is the one counted from then on.
            let (named, other) = if first.load() == 1 {
                (&first, &second)
            } else {
                (&second, &first)
            };
            assert_eq!((named.load(), other.load()), (1, 0));
            named.set_status(openai_protocol::worker::WorkerStatus::NotReady);
            prefill_stub.answers.notify_one();

            tokio::select! {
                () = first_stub.reached.notified() => {}
                () = second_stub.reached.notified() => {}
            }
            assert_eq!(
                (named.load(), other.load()),
                (0, 1),
                "the request is counted on the decode it went to"
            );
            first_stub.answers.notify_one();
            second_stub.answers.notify_one();
            (named, other)
        };
        let (response, (named, other)) = served_beside(chat_through(&router, false), leaves).await;
        assert_eq!(response.status(), StatusCode::OK);
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!((named.load(), other.load()), (0, 0));

        let sent_to = |worker: &Arc<dyn Worker>| {
            let stub = if worker.url() == first.url() {
                &first_stub
            } else {
                &second_stub
            };
            stub.hits.load(Ordering::SeqCst)
        };
        assert_eq!((sent_to(named), sent_to(other)), (0, 1));
        assert_eq!(
            *heard.lock().expect("the stage heard"),
            [
                "issued",
                "dispatched Prefill",
                "issued",
                "completed Ok 200",
                "dispatched Decode",
                "completed Ok 200",
            ]
        );
    }

    /// A MoRI-IO pair's decode is not asked again behind its prefill: that
    /// prefill was told of its decode, so the request goes to the decode the
    /// selection named, whatever became of it while the prefill ran. Here
    /// that decode stops being ready meanwhile, under a document that picks
    /// a pair's decode behind its prefill. It is sent the request all the
    /// same and stays counted for it; the other decode is sent nothing and
    /// is never counted. The engine hears the body's output limit at the
    /// pair's one decision, each side's dispatch and end, the decode booked
    /// at its send, and no release. Both transfer modes of a pair sent
    /// prefill first.
    #[tokio::test]
    async fn a_moriio_pairs_decode_is_not_asked_again_behind_its_prefill() {
        for transfer in ["read", "write"] {
            let prefill_stub = spawn_held_stub_with(|sent| {
                let minted = sent.pointer("/kv_transfer_params/transfer_id");
                json!({"kv_transfer_params": stub_handoff(minted.unwrap_or(&Value::Null))})
            })
            .await;
            let first_stub = spawn_held_stub(r#"{"choices":[]}"#).await;
            let second_stub = spawn_held_stub(r#"{"choices":[]}"#).await;

            let router = single_attempt_router();
            let heard = hearing_pairs_on(&router.policy_registry, true);
            for decode in [&first_stub, &second_stub] {
                register_moriio_pair_with(
                    &router,
                    (prefill_stub.url.clone(), Some(transfer)),
                    (decode.url.clone(), transfer),
                    &[],
                );
            }
            let [first, second] = [&first_stub, &second_stub].map(|stub| {
                let worker = router.worker_registry.get_by_url(&stub.url);
                worker.expect("a registered decode")
            });

            let meanwhile = async {
                prefill_stub.reached.notified().await;
                // The decode the selection named is the one counted from then on.
                let (named, other) = if first.load() == 1 {
                    (&first, &second)
                } else {
                    (&second, &first)
                };
                assert_eq!((named.load(), other.load()), (1, 0), "{transfer}");
                named.set_status(openai_protocol::worker::WorkerStatus::NotReady);
                prefill_stub.answers.notify_one();

                tokio::select! {
                    () = first_stub.reached.notified() => {}
                    () = second_stub.reached.notified() => {}
                }
                assert_eq!(
                    (named.load(), other.load()),
                    (1, 0),
                    "{transfer}: the request stays counted on the decode the selection named"
                );
                first_stub.answers.notify_one();
                second_stub.answers.notify_one();
                (named, other)
            };
            let no_extra = json!({});
            let served = moriio_call(&router, "/v1/chat/completions", None, &no_extra);
            let (response, (named, other)) = served_beside(served, meanwhile).await;
            assert_eq!(response.status(), StatusCode::OK, "{transfer}");
            axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!((named.load(), other.load()), (0, 0), "{transfer}");

            let sent_to = |worker: &Arc<dyn Worker>| {
                let stub = if worker.url() == first.url() {
                    &first_stub
                } else {
                    &second_stub
                };
                stub.hits.load(Ordering::SeqCst)
            };
            assert_eq!((sent_to(named), sent_to(other)), (1, 0), "{transfer}");
            assert_eq!(
                *heard.lock().expect("the stage heard"),
                [
                    "limit 50",
                    "issued",
                    "dispatched Prefill",
                    "issued",
                    "dispatched Decode",
                    "completed Ok 200",
                    "completed Ok 200",
                ],
                "{transfer}"
            );
        }
    }

    /// A decode of `router`'s fleet behind the prefill at `prefill_url` that
    /// answers every request its own 500, with what arrives at its server.
    async fn refusing_decode(router: &PDRouter, prefill_url: &str) -> (Arc<dyn Worker>, Arrivals) {
        let (url, arrivals) = refusing_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
        register_fleet(router, Shape::Sequential, prefill_url, &[url.as_str()]);
        let worker = router.worker_registry.get_by_url(&url);
        (worker.expect("a registered decode"), arrivals)
    }

    /// A failed attempt is settled on the decode its request went to. Here
    /// the decode the selection named stops being ready while the prefill
    /// runs, and the decode the ask names answers its own 500. That decode
    /// is the one the request leaves: no other pair is left, so the client
    /// reads its 500 after one attempt. Settled on the decode the selection
    /// named, the request would be sent to the decode that failed it once
    /// more.
    #[tokio::test]
    async fn a_moved_decodes_own_500_is_settled_on_the_decode_that_answered() {
        let prefill_stub =
            spawn_held_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
        let router = quick_retry_router();
        let _heard = hearing_pairs_on(&router.policy_registry, true);
        let (first, first_arrivals) = refusing_decode(&router, &prefill_stub.url).await;
        let (second, second_arrivals) = refusing_decode(&router, &prefill_stub.url).await;

        let first_named = std::cell::Cell::new(false);
        let meanwhile = async {
            prefill_stub.reached.notified().await;
            first_named.set(first.load() == 1);
            let named = if first_named.get() { &first } else { &second };
            named.set_status(openai_protocol::worker::WorkerStatus::NotReady);
            // Every prefill request is let go from here on, a retry's too.
            loop {
                prefill_stub.answers.notify_one();
                prefill_stub.reached.notified().await;
            }
        };
        let response = tokio::select! {
            response = chat_through(&router, false) => response,
            () = meanwhile => panic!("the case's steps never end"),
        };

        let arrived = |arrivals: &Arrivals| arrivals.lock().unwrap().len();
        let (named, moved_to) = if first_named.get() {
            (arrived(&first_arrivals), arrived(&second_arrivals))
        } else {
            (arrived(&second_arrivals), arrived(&first_arrivals))
        };
        assert_eq!(
            (
                response.status(),
                prefill_stub.hits.load(Ordering::SeqCst),
                named,
                moved_to
            ),
            (StatusCode::INTERNAL_SERVER_ERROR, 1, 0, 1),
            "the answer, the prefill's requests, the requests at the decode the selection named \
             and at the decode the request moved to"
        );
    }

    /// A retry's decode is asked again under the retry's own rule: a worker
    /// that answered the request its own 500 takes no further attempt of
    /// it, behind the prefill as at the selection. Here the first attempt's
    /// decode answers its own 500, and the decode the retry names stops
    /// being ready while the retry's prefill runs. The ask finds nobody it
    /// may name, so the retry's decode stands and is sent the request.
    #[tokio::test]
    async fn a_retrys_decode_is_asked_again_under_the_retrys_rule() {
        let prefill_stub =
            spawn_held_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
        let router = quick_retry_router();
        let _heard = hearing_pairs_on(&router.policy_registry, true);
        let (first, first_arrivals) = refusing_decode(&router, &prefill_stub.url).await;
        let (second, second_arrivals) = refusing_decode(&router, &prefill_stub.url).await;

        let first_retried = std::cell::Cell::new(false);
        let meanwhile = async {
            // The first attempt goes to the decode its own ask names, either
            // of the two.
            prefill_stub.reached.notified().await;
            prefill_stub.answers.notify_one();
            // The retry names the other decode, the one counted now, which
            // stops being ready while the retry's prefill runs.
            prefill_stub.reached.notified().await;
            first_retried.set(first.load() == 1);
            let (answered, retried) = if first_retried.get() {
                (&second, &first)
            } else {
                (&first, &second)
            };
            assert_eq!((answered.load(), retried.load()), (0, 1));
            retried.set_status(openai_protocol::worker::WorkerStatus::NotReady);
            loop {
                prefill_stub.answers.notify_one();
                prefill_stub.reached.notified().await;
            }
        };
        let response = tokio::select! {
            response = chat_through(&router, false) => response,
            () = meanwhile => panic!("the case's steps never end"),
        };

        let arrived = |arrivals: &Arrivals| arrivals.lock().unwrap().len();
        let (answered, retried) = if first_retried.get() {
            (arrived(&second_arrivals), arrived(&first_arrivals))
        } else {
            (arrived(&first_arrivals), arrived(&second_arrivals))
        };
        assert_eq!(
            (
                response.status(),
                prefill_stub.hits.load(Ordering::SeqCst),
                answered,
                retried
            ),
            (StatusCode::INTERNAL_SERVER_ERROR, 2, 1, 1),
            "the answer, the prefill's requests, the requests at the decode that answered the \
             first attempt and at the decode the retry named"
        );
    }

    /// A decode policy with a favourite: the worker at that address whenever
    /// it is among the candidates, as a policy that holds a session or a
    /// cached prefix picks one worker for one request at every attempt.
    #[derive(Debug)]
    struct Favours(String);

    impl crate::policies::LoadBalancingPolicy for Favours {
        fn select_worker(
            &self,
            workers: &[Arc<dyn Worker>],
            _info: &crate::policies::SelectWorkerInfo,
        ) -> Option<usize> {
            workers
                .iter()
                .position(|worker| worker.url() == self.0)
                .or_else(|| (!workers.is_empty()).then_some(0))
        }

        fn name(&self) -> &'static str {
            "favours"
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// The default retry allowance with no real back-off between attempts.
    fn quick_retry_router() -> PDRouter {
        PDRouter {
            retry_config: RetryConfig {
                initial_backoff_ms: 1,
                max_backoff_ms: 1,
                ..Default::default()
            },
            ..create_test_pd_router()
        }
    }

    /// A server that answers `status` with an error body before its side's
    /// first byte, and what arrived at it.
    async fn refusing_stub(status: StatusCode) -> (String, Arrivals) {
        spawn_delayed_stub(
            status,
            json!({"error": {"message": REFUSAL}}),
            std::time::Duration::ZERO,
        )
        .await
    }

    /// One prefill worker of `shape` and the decode workers behind it.
    pub(super) fn register_fleet(
        router: &PDRouter,
        shape: Shape,
        prefill_url: &str,
        decode_urls: &[&str],
    ) {
        for decode_url in decode_urls {
            let (prefill_url, decode_url) = (prefill_url.to_string(), (*decode_url).to_string());
            match shape {
                Shape::Sequential => {
                    for worker in sequential_pair(prefill_url, decode_url) {
                        router.worker_registry.register_or_replace(worker);
                    }
                }
                Shape::Parallel => register_pd_pair(router, prefill_url, decode_url),
            }
        }
    }

    /// A pair request keyed by its body's request id alone reaches the
    /// engine with its key. Under the document the settings make of
    /// `consistent_hashing` sides with the sticky override on, both turns of
    /// a conversation go to one decode engine, and sixteen conversations do
    /// not all go to one.
    #[tokio::test]
    async fn a_pair_request_keyed_by_its_bodys_id_reaches_the_engine_with_its_key() {
        use smg_grand_central::document::AppliedSpec;

        use crate::config::types::{RouterConfig, RoutingKeyOverrideConfig, RoutingMode};

        let settings = RouterConfig {
            mode: RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: None,
                decode_policy: None,
            },
            policy: PolicyConfig::ConsistentHashing,
            routing_key_override: RoutingKeyOverrideConfig {
                enabled: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let policies = PolicyRegistry::for_engine(
            settings.policy.clone(),
            settings.routing_key_override.clone(),
        );
        let document = settings.policy_document().expect("the settings' document");
        engine_on(
            &policies,
            AppliedSpec::validate(&document).expect("a valid document"),
        );
        let router = PDRouter {
            policy_registry: Arc::new(policies),
            ..create_test_pd_router()
        };
        let prefill_url = healthy_stub(Shape::Sequential, PdSide::Prefill).await;
        let mut decodes = Vec::new();
        for _ in 0..4 {
            let answer = healthy_answer(Shape::Sequential, PdSide::Decode);
            decodes.push(spawn_recording_stub(answer).await);
        }
        let decode_urls: Vec<&str> = decodes.iter().map(|(url, _)| url.as_str()).collect();
        register_fleet(&router, Shape::Sequential, &prefill_url, &decode_urls);
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        // One entry a request: the decode servers it arrived at.
        let mut reached: Vec<Vec<usize>> = Vec::new();
        for conversation in 0..16 {
            for turn in 1..=2 {
                let request = serde_json::from_value(json!({
                    "model": "m",
                    "rid": format!("conv-{conversation}_t{turn}"),
                    "messages": [{"role": "user", "content": "hi"}],
                }))
                .expect("valid chat request");
                let response = router
                    .route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
                    .await;
                assert_eq!(response.status(), StatusCode::OK);
                reached.push(
                    decodes
                        .iter()
                        .enumerate()
                        .filter(|(_, (_, seen))| {
                            !std::mem::take(&mut *seen.lock().unwrap()).is_empty()
                        })
                        .map(|(at, _)| at)
                        .collect(),
                );
            }
        }

        let apart: Vec<&[Vec<usize>]> = reached
            .chunks(2)
            .filter(
                |turns| !matches!(turns, [first, second] if first.len() == 1 && first == second),
            )
            .collect();
        assert!(
            apart.is_empty(),
            "the turns of a conversation went apart: {apart:?}"
        );
        let mut engines = reached.concat();
        engines.sort_unstable();
        engines.dedup();
        assert!(
            engines.len() > 1,
            "sixteen conversations went to one decode: {engines:?}"
        );
    }

    /// A pair goes through the engine under the sticky override's rule.
    /// Under the document the settings make of round-robin sides with the
    /// override on, every turn of a conversation reaches the prefill engine
    /// and the decode engine its first turn reached. A conversation is keyed
    /// by its routing key header where it carries one, ahead of its body's
    /// id, and by that id where it carries none. The requests are sent a
    /// turn at a time, ten conversations to a turn: under round robin alone
    /// a conversation's three turns would reach three engines of a side.
    #[tokio::test]
    async fn a_pairs_conversation_keeps_its_two_engines_under_the_overrides_rule() {
        conversations_keep_their_engines(PolicyConfig::RoundRobin).await;
    }

    /// Beside a prefill under `consistent_hashing` the override's rule
    /// names the decode side alone. Every turn of a conversation still
    /// reaches one prefill engine, by the ring over its key, and the decode
    /// engine its first turn reached, by its pin.
    #[tokio::test]
    async fn a_pairs_conversation_keeps_its_engines_beside_a_hash_prefill() {
        conversations_keep_their_engines(PolicyConfig::ConsistentHashing).await;
    }

    /// Ten conversations of three turns through the pair route. The
    /// document is the one the settings make of the `prefill` policy beside
    /// a round-robin decode with the override on. The turns of each
    /// conversation reach one engine a side.
    async fn conversations_keep_their_engines(prefill: PolicyConfig) {
        use smg_grand_central::document::AppliedSpec;

        use crate::config::types::{RouterConfig, RoutingKeyOverrideConfig, RoutingMode};

        // Ten conversations of three turns. The first five carry their key
        // in the header beside an id of the turn's own, and the others in
        // the lineage of their id alone.
        const CONVERSATIONS: usize = 10;

        // A side under round robin spreads the conversations by its turns.
        // A ring spreads them by its hash of addresses a run draws.
        let by_turns = matches!(prefill, PolicyConfig::RoundRobin);
        let settings = RouterConfig {
            mode: RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: Some(prefill),
                decode_policy: Some(PolicyConfig::RoundRobin),
            },
            policy: PolicyConfig::RoundRobin,
            routing_key_override: RoutingKeyOverrideConfig {
                enabled: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let policies = PolicyRegistry::for_engine(
            settings.policy.clone(),
            settings.routing_key_override.clone(),
        );
        let document = settings.policy_document().expect("the settings' document");
        engine_on(
            &policies,
            AppliedSpec::validate(&document).expect("a valid document"),
        );
        let router = PDRouter {
            policy_registry: Arc::new(policies),
            ..create_test_pd_router()
        };
        // Three engines a side, each with what arrived at it. A decode
        // names no transport, so every prefill pairs with every decode.
        let (mut prefills, mut decodes) = (Vec::new(), Vec::new());
        for _ in 0..3 {
            let prefill = healthy_answer(Shape::Sequential, PdSide::Prefill);
            let decode = healthy_answer(Shape::Sequential, PdSide::Decode);
            let prefill = spawn_recording_stub(prefill).await;
            let decode = spawn_recording_stub(decode).await;
            for worker in sequential_pair(prefill.0.clone(), decode.0.clone()) {
                router.worker_registry.register_or_replace(worker);
            }
            prefills.push(prefill);
            decodes.push(decode);
        }
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        // The engines of a side a request arrived at, by their places.
        let reached = |side: &[(String, Seen)]| -> Vec<usize> {
            side.iter()
                .enumerate()
                .filter(|(_, (_, seen))| !std::mem::take(&mut *seen.lock().unwrap()).is_empty())
                .map(|(at, _)| at)
                .collect()
        };

        // What each conversation's turns reached: the prefill engines and
        // the decode engines of a turn.
        let mut turns_of: Vec<Vec<(Vec<usize>, Vec<usize>)>> = vec![Vec::new(); CONVERSATIONS];
        for turn in 1..=3 {
            for (conversation, turns) in turns_of.iter_mut().enumerate() {
                let by_header = conversation < CONVERSATIONS / 2;
                let rid = if by_header {
                    format!("request-{conversation}-{turn}")
                } else {
                    format!("conv-{conversation}_t{turn}")
                };
                let mut headers = HeaderMap::new();
                if by_header {
                    let key = format!("conv-{conversation}");
                    let key = HeaderValue::from_str(&key).expect("the key's text");
                    headers.insert("x-smg-routing-key", key);
                }
                let request = serde_json::from_value(json!({
                    "model": "m",
                    "rid": rid,
                    "messages": [{"role": "user", "content": "hi"}],
                }))
                .expect("valid chat request");
                let response = router
                    .route_chat(Some(&headers), &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
                    .await;
                assert_eq!(response.status(), StatusCode::OK);
                turns.push((reached(&prefills), reached(&decodes)));
            }
        }

        // Each conversation's one prefill and its one decode.
        let mut kept = Vec::new();
        for turns in &turns_of {
            let first = turns.first().expect("a conversation's first turn");
            assert!(
                turns.iter().all(|turn| turn == first),
                "the turns of a conversation went apart: {turns:?}"
            );
            assert_eq!(
                (first.0.len(), first.1.len()),
                (1, 1),
                "a turn reaches one engine a side: {first:?}"
            );
            kept.push((first.0[0], first.1[0]));
        }
        let engines = |side: fn(&(usize, usize)) -> usize| {
            let mut engines: Vec<usize> = kept.iter().map(side).collect();
            engines.sort_unstable();
            engines.dedup();
            engines.len()
        };
        assert!(
            (!by_turns || engines(|pair| pair.0) > 1) && engines(|pair| pair.1) > 1,
            "ten conversations went to one engine of a side: {kept:?}"
        );
    }

    /// A decode worker's own 500, answered before the side's first byte, is
    /// its answer for the payload: a replay on it costs the same work for
    /// the same answer. With no other decode worker available the request
    /// makes one attempt and the client reads the worker's 500, as on the
    /// regular HTTP route and the gRPC prefill-decode route. A status that
    /// says "not served now" (503) is replayed for every attempt the retry
    /// config allows. Both dispatch shapes.
    #[tokio::test]
    async fn a_lone_decode_workers_own_500_goes_back_after_one_attempt() {
        let mut mismatches = Vec::new();
        for shape in [Shape::Sequential, Shape::Parallel] {
            for (status, replayed) in [
                (StatusCode::INTERNAL_SERVER_ERROR, false),
                (StatusCode::SERVICE_UNAVAILABLE, true),
            ] {
                let prefill_url = healthy_stub(shape, PdSide::Prefill).await;
                let (decode_url, arrivals) = refusing_stub(status).await;
                let router = quick_retry_router();
                register_fleet(&router, shape, &prefill_url, &[decode_url.as_str()]);

                let response = chat_through(&router, false).await;

                let attempts = arrivals.lock().unwrap().len();
                let expected = if replayed {
                    router.retry_config.max_retries as usize
                } else {
                    1
                };
                if response.status() != status || attempts != expected {
                    mismatches.push(format!(
                        "{shape:?}: {} after {attempts} attempts on the refusing decode worker, \
                         expected {status} after {expected}",
                        response.status()
                    ));
                }
            }
        }
        assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    }

    /// With another decode worker available the retry leaves the decode
    /// worker that answered its own 500, even under a policy that picks
    /// that worker whenever it is a candidate: one attempt on it, then the
    /// free worker's answer. Placed as a first attempt, a retry would go
    /// back to the refusing worker every time. Both dispatch shapes.
    #[tokio::test]
    async fn the_retry_leaves_a_decode_worker_that_answered_its_own_500() {
        for shape in [Shape::Sequential, Shape::Parallel] {
            let prefill_url = healthy_stub(shape, PdSide::Prefill).await;
            let (refusing_url, refused) = refusing_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
            let (free_url, served) = spawn_recording_stub(r#"{"choices":[]}"#).await;
            let router = quick_retry_router();
            register_fleet(
                &router,
                shape,
                &prefill_url,
                &[refusing_url.as_str(), free_url.as_str()],
            );
            router
                .policy_registry
                .set_decode_policy(Arc::new(Favours(refusing_url)));

            let response = chat_through(&router, false).await;

            assert_eq!(
                (
                    response.status(),
                    refused.lock().unwrap().len(),
                    served.lock().unwrap().len()
                ),
                (StatusCode::OK, 1, 1),
                "{shape:?}: the answer, the attempts on the refusing decode worker, the \
                 requests the free one served"
            );
        }
    }

    /// A decode worker's 503 is replayed, and the retry leaves the worker
    /// that gave it while another decode worker is available, even under a
    /// policy that picks that worker whenever it is a candidate: one attempt
    /// on it, then the free worker's answer. Both dispatch shapes.
    #[tokio::test]
    async fn the_retry_leaves_a_decode_worker_that_answered_503() {
        for shape in [Shape::Sequential, Shape::Parallel] {
            let prefill_url = healthy_stub(shape, PdSide::Prefill).await;
            let (refusing_url, refused) = refusing_stub(StatusCode::SERVICE_UNAVAILABLE).await;
            let (free_url, served) = spawn_recording_stub(r#"{"choices":[]}"#).await;
            let router = quick_retry_router();
            register_fleet(
                &router,
                shape,
                &prefill_url,
                &[refusing_url.as_str(), free_url.as_str()],
            );
            router
                .policy_registry
                .set_decode_policy(Arc::new(Favours(refusing_url)));

            let response = chat_through(&router, false).await;

            assert_eq!(
                (
                    response.status(),
                    refused.lock().unwrap().len(),
                    served.lock().unwrap().len()
                ),
                (StatusCode::OK, 1, 1),
                "{shape:?}: the answer, the attempts on the refusing decode worker, the \
                 requests the free one served"
            );
        }
    }

    /// The prefill side's twin of the lone decode worker: a prefill worker's
    /// own 500, answered before the side's first byte, is its answer for
    /// the payload. With no other pair to take the request it makes one
    /// attempt and the client reads the worker's 500. A 503 is replayed for
    /// every attempt the retry config allows. Both dispatch shapes.
    #[tokio::test]
    async fn a_lone_prefill_workers_own_500_goes_back_after_one_attempt() {
        let mut mismatches = Vec::new();
        for shape in [Shape::Sequential, Shape::Parallel] {
            for (status, replayed) in [
                (StatusCode::INTERNAL_SERVER_ERROR, false),
                (StatusCode::SERVICE_UNAVAILABLE, true),
            ] {
                let (prefill_url, arrivals) = refusing_stub(status).await;
                let decode_url = healthy_stub(shape, PdSide::Decode).await;
                let router = quick_retry_router();
                register_fleet(&router, shape, &prefill_url, &[decode_url.as_str()]);

                let response = chat_through(&router, false).await;

                let attempts = arrivals.lock().unwrap().len();
                let expected = if replayed {
                    router.retry_config.max_retries as usize
                } else {
                    1
                };
                if response.status() != status || attempts != expected {
                    mismatches.push(format!(
                        "{shape:?}: {} after {attempts} attempts on the refusing prefill worker, \
                         expected {status} after {expected}",
                        response.status()
                    ));
                }
            }
        }
        assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    }

    /// With another prefill worker available the retry leaves the prefill
    /// worker that answered its own 500, even under a policy that picks
    /// that worker whenever it is a candidate: one attempt on it, then the
    /// answer through the free worker. Both dispatch shapes.
    #[tokio::test]
    async fn the_retry_leaves_a_prefill_worker_that_answered_its_own_500() {
        for shape in [Shape::Sequential, Shape::Parallel] {
            let (refusing_url, refused) = refusing_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
            let (free_url, served) =
                spawn_recording_stub(healthy_answer(shape, PdSide::Prefill)).await;
            let decode_url = healthy_stub(shape, PdSide::Decode).await;
            let router = quick_retry_router();
            for prefill_url in [&refusing_url, &free_url] {
                register_fleet(&router, shape, prefill_url, &[decode_url.as_str()]);
            }
            router
                .policy_registry
                .set_prefill_policy(Arc::new(Favours(refusing_url)));

            let response = chat_through(&router, false).await;

            assert_eq!(
                (
                    response.status(),
                    refused.lock().unwrap().len(),
                    served.lock().unwrap().len()
                ),
                (StatusCode::OK, 1, 1),
                "{shape:?}: the answer, the attempts on the refusing prefill worker, the \
                 requests the free one served"
            );
        }
    }

    /// The last prefill worker that can pair is not left on its own 500
    /// while another decode worker can take the request with it: the retry
    /// leaves the decode partner and keeps the prefill worker, as it does
    /// on the other side, even under a policy that picks that decode worker
    /// whenever it is a candidate. One attempt with each decode worker, then
    /// the prefill worker's 500 goes back. Both dispatch shapes.
    #[tokio::test]
    async fn the_retry_leaves_the_partner_of_the_last_prefill_worker_that_can_pair() {
        for shape in [Shape::Sequential, Shape::Parallel] {
            let (prefill_url, refused) = refusing_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
            let first_url = healthy_stub(shape, PdSide::Decode).await;
            let second_url = healthy_stub(shape, PdSide::Decode).await;
            let router = quick_retry_router();
            register_fleet(
                &router,
                shape,
                &prefill_url,
                &[first_url.as_str(), second_url.as_str()],
            );
            router
                .policy_registry
                .set_decode_policy(Arc::new(Favours(first_url)));

            let response = chat_through(&router, false).await;

            assert_eq!(
                (response.status(), refused.lock().unwrap().len()),
                (StatusCode::INTERNAL_SERVER_ERROR, 2),
                "{shape:?}: the answer, the attempts on the refusing prefill worker"
            );
        }
    }

    /// A decode side's status can carry its prefill partner's part of the
    /// handoff, so the last decode worker that can pair is not left on its
    /// own 500 while another prefill worker can take the request: the retry
    /// leaves the prefill partner and keeps the decode worker, even under a
    /// policy that picks that prefill worker whenever it is a candidate.
    /// One attempt a prefill worker, then the decode worker's 500 goes
    /// back. Both dispatch shapes.
    #[tokio::test]
    async fn the_retry_leaves_the_partner_of_the_last_decode_worker_that_can_pair() {
        for shape in [Shape::Sequential, Shape::Parallel] {
            let answer = healthy_answer(shape, PdSide::Prefill);
            let (first_url, first) = spawn_recording_stub(answer).await;
            let (second_url, second) = spawn_recording_stub(answer).await;
            let (decode_url, refused) = refusing_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
            let router = quick_retry_router();
            for prefill_url in [&first_url, &second_url] {
                register_fleet(&router, shape, prefill_url, &[decode_url.as_str()]);
            }
            router
                .policy_registry
                .set_prefill_policy(Arc::new(Favours(first_url)));

            let response = chat_through(&router, false).await;

            assert_eq!(
                (response.status(), refused.lock().unwrap().len()),
                (StatusCode::INTERNAL_SERVER_ERROR, 2),
                "{shape:?}: the answer, the attempts on the refusing decode worker"
            );
            // The sequential shape's prefill side runs first, so its servers
            // count every attempt that chose them.
            if matches!(shape, Shape::Sequential) {
                assert_eq!(
                    (first.lock().unwrap().len(), second.lock().unwrap().len()),
                    (1, 1),
                    "the requests each prefill worker took"
                );
            }
        }
    }

    /// The alternative to a decode worker that answered its own 500 is a
    /// decode worker an available prefill worker can hand off to. A decode
    /// worker whose only compatible prefill worker is down is none: the
    /// client reads the worker's 500 after one attempt, where a retry would
    /// find no pair and answer the placement's refusal in its place.
    #[tokio::test]
    async fn a_decode_worker_no_prefill_worker_can_hand_off_to_is_no_alternative() {
        let prefill_url = healthy_stub(Shape::Sequential, PdSide::Prefill).await;
        let (decode_url, refused) = refusing_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
        let (unpaired_url, unpaired) = spawn_recording_stub(r#"{"choices":[]}"#).await;
        let router = quick_retry_router();
        let register = |url: &str, worker_type: WorkerType, connector: &str, ready: bool| {
            let worker = BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .runtime_type(RuntimeType::Vllm)
                .kv_connector(connector)
                .build();
            if ready {
                worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
            }
            router.worker_registry.register_or_replace(Arc::new(worker));
        };
        register(&prefill_url, WorkerType::Prefill, "NixlConnector", true);
        register(&decode_url, WorkerType::Decode, "NixlConnector", true);
        // A second pair on another transfer protocol, its prefill worker not
        // ready: its decode worker is available and cannot be paired.
        register(
            "http://127.0.0.1:9",
            WorkerType::Prefill,
            "MoRIIOConnector",
            false,
        );
        register(&unpaired_url, WorkerType::Decode, "MoRIIOConnector", true);

        let response = chat_through(&router, false).await;

        assert_eq!(
            (
                response.status(),
                refused.lock().unwrap().len(),
                unpaired.lock().unwrap().len()
            ),
            (StatusCode::INTERNAL_SERVER_ERROR, 1, 0),
            "the answer, the attempts on the decode worker that answered, the requests the \
             unpaired decode worker took"
        );
    }

    /// The concurrent-write dispatch settles a decode worker's own 500 as
    /// the other two shapes do: a lone pair makes one attempt and the
    /// client reads the worker's 500.
    #[tokio::test]
    async fn a_concurrent_write_pairs_decode_500_goes_back_after_one_attempt() {
        let computing = std::time::Duration::from_secs(30);
        let (prefill_url, _) = spawn_delayed_stub(StatusCode::OK, json!({}), computing).await;
        let (decode_url, refused) = refusing_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
        let router = quick_retry_router();
        register_moriio_pair_with(
            &router,
            (prefill_url, Some("write")),
            (decode_url, "write"),
            &[CONCURRENT_WRITE],
        );

        let response = moriio_call(&router, "/v1/chat/completions", None, &json!({})).await;

        assert_eq!(
            (response.status(), refused.lock().unwrap().len()),
            (StatusCode::INTERNAL_SERVER_ERROR, 1),
            "the answer, the attempts on the refusing decode worker"
        );
    }

    /// On the parallel dispatch a status one side fails with by itself is
    /// recorded on that side's worker alone, as the sequential path and the
    /// gRPC prefill-decode route record it: its own error status, or a call
    /// to it that failed below HTTP, including a successful response whose
    /// body was cut. Every worker's breaker opens on its first failure here,
    /// so a charge to either side shows: the failing side's is open after one
    /// request and its partner's is closed.
    /// Charged with its partner's failure, a healthy worker leaves the
    /// rotation with the failing one.
    #[tokio::test]
    async fn a_sides_own_failure_is_charged_to_its_worker_alone() {
        use Fault::{CutAfterHead, Refuses, Unreachable};
        use PdSide::{Decode, Prefill};

        let rows = [
            (Decode, Refuses(StatusCode::INTERNAL_SERVER_ERROR)),
            (Decode, Unreachable),
            (Decode, CutAfterHead),
            (Prefill, Refuses(StatusCode::INTERNAL_SERVER_ERROR)),
            (Prefill, Unreachable),
        ];
        let mut mismatches = Vec::new();
        for (side, fault) in rows {
            let (failing_url, _refusing) = faulty_stub(fault).await;
            let healthy_url = healthy_stub(Shape::Parallel, side.partner()).await;
            let failing = fragile_worker(
                failing_url,
                match side {
                    Prefill => WorkerType::Prefill,
                    Decode => WorkerType::Decode,
                },
            );
            let partner = fragile_worker(
                healthy_url,
                match side {
                    Prefill => WorkerType::Decode,
                    Decode => WorkerType::Prefill,
                },
            );
            let router = single_attempt_router();
            for worker in [&failing, &partner] {
                router
                    .worker_registry
                    .register_or_replace(Arc::clone(worker));
            }

            let response = chat_through(&router, false).await;

            let charged = (
                !failing.circuit_breaker_can_execute(),
                !partner.circuit_breaker_can_execute(),
            );
            if response.status().is_success() || charged != (true, false) {
                mismatches.push(format!(
                    "{side:?} {fault:?}: {}, the failing side's breaker open: {}, its partner's breaker open: {}",
                    response.status(),
                    charged.0,
                    charged.1
                ));
            }
        }
        assert!(
            mismatches.is_empty(),
            "a side's own failure is not its worker's alone:\n{}",
            mismatches.join("\n")
        );
    }

    /// A non-streamed decode body cut on the sequential path is the decode
    /// worker's failure, not the successful response head recorded earlier.
    #[tokio::test]
    async fn a_sequential_decode_cut_is_charged_to_the_decode_worker() {
        let (decode_url, _refusing) = faulty_stub(Fault::CutAfterHead).await;
        let prefill_url = healthy_stub(Shape::Sequential, PdSide::Prefill).await;
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(prefill_url)
                .worker_type(WorkerType::Prefill)
                .runtime_type(RuntimeType::Vllm)
                .kv_connector("NixlConnector")
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..Default::default()
                })
                .build(),
        );
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(decode_url)
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::Vllm)
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..Default::default()
                })
                .build(),
        );
        let router = single_attempt_router();
        for worker in [&prefill, &decode] {
            worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
            router
                .worker_registry
                .register_or_replace(Arc::clone(worker));
        }

        let response = chat_through(&router, false).await;

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert!(
            prefill.circuit_breaker_can_execute(),
            "the decode's cut is charged to the prefill worker"
        );
        assert!(!decode.circuit_breaker_can_execute());
    }

    /// Retrying one request after its sequential decode body is cut charges
    /// that request to the decode worker once, not once per attempt.
    #[tokio::test]
    async fn retried_sequential_decode_cuts_charge_one_breaker_failure() {
        let (decode_url, _refusing) = faulty_stub(Fault::CutAfterHead).await;
        let (prefill_url, attempts) =
            spawn_recording_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(prefill_url)
                .worker_type(WorkerType::Prefill)
                .runtime_type(RuntimeType::Vllm)
                .kv_connector("NixlConnector")
                .build(),
        );
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(decode_url)
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::Vllm)
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 2,
                    ..Default::default()
                })
                .build(),
        );
        let router = PDRouter {
            retry_config: RetryConfig {
                max_retries: 2,
                initial_backoff_ms: 1,
                max_backoff_ms: 1,
                ..Default::default()
            },
            ..create_test_pd_router()
        };
        for worker in [&prefill, &decode] {
            worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
            router
                .worker_registry
                .register_or_replace(Arc::clone(worker));
        }

        let response = chat_through(&router, false).await;

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            attempts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len(),
            2
        );
        assert!(
            decode.circuit_breaker_can_execute(),
            "one request's retried decode cuts opened the breaker"
        );
    }

    /// The parallel dispatch's twin: a decode worker's 503 is replayed for
    /// every attempt the retry config allows, and the request charges that
    /// worker once.
    #[tokio::test]
    async fn retried_parallel_decode_refusals_charge_one_breaker_failure() {
        let prefill_url = healthy_stub(Shape::Parallel, PdSide::Prefill).await;
        let (decode_url, attempts) = refusing_stub(StatusCode::SERVICE_UNAVAILABLE).await;
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(decode_url)
                .worker_type(WorkerType::Decode)
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 2,
                    ..Default::default()
                })
                .build(),
        );
        decode.set_status(openai_protocol::worker::WorkerStatus::Ready);
        let router = quick_retry_router();
        let prefill = create_test_worker(prefill_url, WorkerType::Prefill, true);
        for worker in [Arc::from(prefill), Arc::clone(&decode)] {
            router.worker_registry.register_or_replace(worker);
        }

        let response = chat_through(&router, false).await;

        assert_eq!(
            (response.status(), attempts.lock().unwrap().len()),
            (
                StatusCode::SERVICE_UNAVAILABLE,
                router.retry_config.max_retries as usize
            ),
            "the answer and the attempts on the refusing decode worker"
        );
        assert!(
            decode.circuit_breaker_can_execute(),
            "one request's retried decode refusals opened the breaker"
        );
    }

    /// The drain's twin: a streamed request's prefill body is cut on every
    /// attempt while its decode worker refuses, and the request charges the
    /// prefill worker once.
    #[tokio::test]
    async fn retried_prefill_drain_cuts_charge_one_breaker_failure() {
        let (prefill_url, _) = faulty_stub(Fault::CutAfterHead).await;
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(prefill_url)
                .worker_type(WorkerType::Prefill)
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 2,
                    ..Default::default()
                })
                .build(),
        );
        prefill.set_status(openai_protocol::worker::WorkerStatus::Ready);
        // The decode worker refuses once the attempt's drain has read the cut
        // and let go of the prefill worker.
        let drained = Arc::clone(&prefill);
        let refusals = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&refusals);
        let decode = axum::Router::new().fallback(axum::routing::any(move || {
            let (drained, counted) = (Arc::clone(&drained), Arc::clone(&counted));
            async move {
                tokio::time::timeout(std::time::Duration::from_secs(10), async {
                    while drained.load() != 0 {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect("the attempt's prefill drain must release its guard");
                counted.fetch_add(1, Ordering::SeqCst);
                (StatusCode::SERVICE_UNAVAILABLE, REFUSAL)
            }
        }));
        let router = quick_retry_router();
        let decode = create_test_worker(spawn_stub(decode).await, WorkerType::Decode, true);
        for worker in [Arc::clone(&prefill), Arc::from(decode)] {
            router.worker_registry.register_or_replace(worker);
        }

        let response = chat_through(&router, true).await;

        assert_eq!(
            (response.status(), refusals.load(Ordering::SeqCst)),
            (
                StatusCode::SERVICE_UNAVAILABLE,
                router.retry_config.max_retries as usize
            ),
            "the answer and the attempts on the refusing decode worker"
        );
        assert!(
            prefill.circuit_breaker_can_execute(),
            "one request's retried prefill body cuts opened the breaker"
        );
        // ...and the request did charge it: the next request's failure is the
        // second one the breaker counts, and opens it.
        AttemptLedger::default().record_outcome(prefill.as_ref(), 503);
        assert!(
            !prefill.circuit_breaker_can_execute(),
            "the request's one charge reached the prefill worker's breaker"
        );
    }

    /// A request with no prefill/decode pair to take it is refused with the
    /// `no_available_workers` 503, marked as reported for the access log,
    /// and written at WARN within the per-second allowance, never at ERROR:
    /// two ERROR lines per refusal made a client's retry loop a log storm.
    #[tokio::test]
    async fn a_refusal_for_a_role_that_is_down_is_marked_and_written_at_warn_within_the_allowance()
    {
        let errors = Arc::new(AtomicUsize::new(0));
        let refusal_lines = Arc::new(AtomicUsize::new(0));
        let _subscriber = test_subscriber(RefusalLineCounter {
            errors: Arc::clone(&errors),
            refusal_lines: Arc::clone(&refusal_lines),
        });
        let router = create_test_pd_router();
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let allowance = usize::try_from(placement::REFUSAL_LINES_PER_SECOND).unwrap();

        let refusals = 5 * allowance;
        for _ in 0..refusals {
            let chat: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .expect("valid chat request");
            let response = router
                .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
                .await;
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                error::extract_error_code_from_response(&response),
                placement::NO_AVAILABLE_WORKERS_CODE
            );
            assert!(
                response.extensions().get::<ReportedRefusal>().is_some(),
                "the refusal is marked as reported, so the access log keeps quiet"
            );
        }
        assert_eq!(
            errors.load(Ordering::Relaxed),
            0,
            "a refusal is not an error of the gateway"
        );
        assert!(
            refusal_lines.load(Ordering::Relaxed) <= allowance,
            "{refusals} refusals inside one second write at most {allowance} lines"
        );
    }

    /// A pair of a model that the policy spec in force binds no pair plan
    /// for is refused with a 501 under the cause's own code, with no retry
    /// hint, in words that name the cause, though both its workers are
    /// open: no worker is asked. The refusal is marked as reported and
    /// written at WARN, never at ERROR. Judged from the pools, the client
    /// read "No available decode workers" and was told to come back in a
    /// second.
    #[tokio::test]
    async fn a_pair_the_spec_binds_no_plan_for_is_refused_501_with_no_retry_hint() {
        let errors = Arc::new(AtomicUsize::new(0));
        let refusal_lines = Arc::new(AtomicUsize::new(0));
        let _subscriber = test_subscriber(RefusalLineCounter {
            errors: Arc::clone(&errors),
            refusal_lines: Arc::clone(&refusal_lines),
        });
        // Nothing listens at either address: a request that reached one
        // would answer a failed dispatch.
        let router = pair_router_under(
            false,
            "http://127.0.0.1:9".to_string(),
            "http://127.0.0.1:10".to_string(),
        );
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid chat request");
        let response = router
            .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            placement::NO_PLAN_BOUND_CODE
        );
        assert!(response.headers().get(RETRY_AFTER).is_none());
        assert!(
            response.extensions().get::<ReportedRefusal>().is_some(),
            "the refusal is marked as reported, so the access log keeps quiet"
        );
        assert_eq!(errors.load(Ordering::Relaxed), 0);
        assert_eq!(refusal_lines.load(Ordering::Relaxed), 1);
        // The client's words name the model the request was routed under.
        assert_eq!(
            error_message(response).await,
            format!("the policy spec in force binds no pair plan for model '{UNKNOWN_MODEL_ID}'. Where a pair's binding of the model stands behind a single binding that matches it, write the pair's binding first")
        );
    }

    /// A pair router whose engine runs a stock document, over one registered
    /// pair at the two addresses. Where `pair_plan`, the stock pair of two
    /// rotations, which binds a pair plan for every model. Else the stock
    /// rotation, which binds single requests alone: no pair plan for any
    /// model.
    fn pair_router_under(pair_plan: bool, prefill_url: String, decode_url: String) -> PDRouter {
        use smg_grand_central::document::{AppliedSpec, PolicySpec};

        use crate::config::types::RoutingKeyOverrideConfig;

        let document = if pair_plan {
            PolicySpec::pair_presets("round_robin", "round_robin")
        } else {
            PolicySpec::preset("round_robin")
        };
        let document = document.expect("a stock document");
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        engine_on(
            &policies,
            AppliedSpec::validate(&document).expect("a valid document"),
        );
        let router = PDRouter {
            policy_registry: Arc::new(policies),
            ..create_test_pd_router()
        };
        register_pd_pair(&router, prefill_url, decode_url);
        router
    }

    /// A pair no plan binds is counted as a verdict on the configuration,
    /// as a pair no transfer protocol joins is: by its status for the type,
    /// and under the reason of a fleet that cannot serve the request as it
    /// is configured. No worker was asked, and the gateway's own processing
    /// did not fail: counted by its status alone, the reason read
    /// `internal`.
    #[test]
    fn a_pair_no_plan_binds_is_counted_as_a_configuration_verdict() {
        use metrics_exporter_prometheus::PrometheusBuilder;

        let router = pair_router_under(
            false,
            "http://127.0.0.1:9".to_string(),
            "http://127.0.0.1:10".to_string(),
        );
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid chat request");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let response = metrics::with_local_recorder(&recorder, || {
            runtime.block_on(router.route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID))
        });
        assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
        let rendered = handle.render();
        let line = rendered
            .lines()
            .find(|line| {
                line.starts_with("smg_router_request_errors_total{")
                    && line.contains("router_type=\"http\"")
                    && line.contains("backend_type=\"pd\"")
            })
            .unwrap_or_else(|| panic!("a router error is counted:\n{rendered}"));
        assert!(line.contains("error_type=\"backend_error\""), "{line}");
        assert!(line.contains("reason=\"no_capable_worker\""), "{line}");
        assert!(line.ends_with(" 1"), "{line}");
    }

    /// The deep probe gets the answer routing gives. Under a spec that
    /// binds a pair plan for every model it reads a healthy pair as
    /// healthy, as it did. Under one that binds no pair plan for the name
    /// the probe asks under, it reads the unbound plan's 501: judged from
    /// the pools, it read `no_healthy_worker_pair` on a fleet with nobody
    /// down.
    #[tokio::test]
    async fn the_deep_probe_reads_an_unbound_plan_as_routing_does() {
        async fn probe(pair_plan: bool) -> Response {
            let answering =
                || spawn_stub(axum::Router::new().fallback(|| async { StatusCode::OK }));
            let router = pair_router_under(pair_plan, answering().await, answering().await);
            let request = Request::builder().body(Body::empty()).unwrap();
            tokio::time::timeout(ROUND_TRIP_GUARD, router.health_generate(request))
                .await
                .expect("the probe answers")
        }
        let healthy = probe(true).await;
        assert_eq!(healthy.status(), StatusCode::OK);
        let refused = probe(false).await;
        assert_eq!(refused.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(
            error::extract_error_code_from_response(&refused),
            placement::NO_PLAN_BOUND_CODE
        );
    }

    /// A pair router whose engine answers a pair as `refusing` says, over one
    /// registered pair whose workers stand open. Nothing listens at either
    /// address: a request that reached one would answer a failed dispatch.
    fn pair_router_refusing(refusing: Refusing) -> PDRouter {
        use crate::config::types::RoutingKeyOverrideConfig;

        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        refusing.pair_on(&policies);
        let router = PDRouter {
            policy_registry: Arc::new(policies),
            ..create_test_pd_router()
        };
        register_pd_pair(
            &router,
            "http://127.0.0.1:9".to_string(),
            "http://127.0.0.1:10".to_string(),
        );
        router
    }

    /// What the pair route answers a pair by the engine's word, though both
    /// its workers are open: no worker is asked. A pair's decision the
    /// engine refuses is the 500 `grand_central_decision_failed`, with no
    /// retry hint, and the route does not replay it. Judged from the pools,
    /// the client read "No available decode workers" and was told to come
    /// back in a second. A filter that keeps no prefill reads as the
    /// prefill's role unavailable, in the role's own sentence, and the
    /// refusal's line names the filter and the side the answer is for: the
    /// decode's where the placement answers for the decodes. The gateway's
    /// own pair selection has no like case for the first: it has no engine
    /// to refuse. For the second it names a policy that picked nobody
    /// (`pair_pass`, in `model_gateway/src/routers/common/placement.rs`),
    /// and no stage: it has none.
    #[tokio::test]
    async fn the_pair_route_answers_a_pair_by_the_engines_word() {
        let answered = |refusing: Refusing| async move {
            let router = pair_router_refusing(refusing);
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            let chat: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .expect("valid chat request");
            router
                .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
                .await
        };

        let faulted = answered(Refusing::Faulted).await;
        assert_eq!(faulted.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            error::extract_error_code_from_response(&faulted),
            placement::DECISION_FAILED_CODE
        );
        assert!(faulted.headers().get(RETRY_AFTER).is_none());
        assert!(!is_retryable_response(&faulted));

        let nobody = answered(Refusing::Nobody).await;
        assert_eq!(nobody.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&nobody),
            placement::NO_AVAILABLE_WORKERS_CODE
        );
        assert_eq!(
            placement::refusal_reason(&nobody),
            Some("Grand Central shed the pair under nobody, answered for its prefill side")
        );
        assert_eq!(
            error_message(nobody).await,
            "No available servers: No available prefill workers (all circuits open or \
             unhealthy)"
        );

        // The side is the one the answer is for: under the same word the
        // line says the decode's where the placement answers for the decodes.
        let for_decodes = PairFailure {
            role: WorkerRole::Decode,
            verdict: PlacementFailure::ShedUnder("nobody"),
        };
        let PdSelectionFailure::ShedUnder(sentence, reason) = PDRouter::pair_failure(for_decodes)
        else {
            panic!("a shed under the engine's word is answered as one");
        };
        assert_eq!(
            sentence,
            "No available decode workers (all circuits open or unhealthy)"
        );
        assert_eq!(
            reason,
            "Grand Central shed the pair under nobody, answered for its decode side"
        );
    }

    /// The deep probe gets the answer routing gives for a decision the
    /// engine refuses too: the 500 `grand_central_decision_failed`, with no
    /// retry hint, and no worker is asked. Judged from the pools, the probe
    /// read the 503 `no_healthy_worker_pair` on a fleet with nobody down.
    #[tokio::test]
    async fn the_deep_probe_reads_a_refused_decision_as_routing_does() {
        let router = pair_router_refusing(Refusing::Faulted);
        let request = Request::builder().body(Body::empty()).unwrap();
        let refused = tokio::time::timeout(ROUND_TRIP_GUARD, router.health_generate(request))
            .await
            .expect("the probe answers");
        assert_eq!(refused.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            error::extract_error_code_from_response(&refused),
            placement::DECISION_FAILED_CODE
        );
        assert!(refused.headers().get(RETRY_AFTER).is_none());
    }

    /// A refusal this router answers on its own (no prefill/decode pair to
    /// take the request) is counted as `unavailable`, not as a backend's
    /// error: no worker was contacted.
    #[test]
    fn a_refusal_this_router_answers_is_counted_as_unavailable() {
        use metrics_exporter_prometheus::PrometheusBuilder;

        let router = create_test_pd_router();
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid chat request");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let response = metrics::with_local_recorder(&recorder, || {
            runtime.block_on(router.route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID))
        });
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            placement::NO_AVAILABLE_WORKERS_CODE
        );
        let rendered = handle.render();
        let line = rendered
            .lines()
            .find(|line| {
                line.starts_with("smg_router_request_errors_total{")
                    && line.contains("router_type=\"http\"")
                    && line.contains("backend_type=\"pd\"")
            })
            .unwrap_or_else(|| panic!("a router error is counted:\n{rendered}"));
        assert!(line.contains("error_type=\"unavailable\""), "{line}");
        assert!(line.ends_with(" 1"), "{line}");
    }

    /// What every dispatch body takes from the setup: the sides and the
    /// guards as given (the guards keep both workers loaded until the setup
    /// is dropped), the request headers kept under the trace injection, the
    /// prefill engine's runtime as the label.
    #[test]
    fn pd_setup_keeps_the_sides_the_guards_and_the_headers() {
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://prefill:30000".to_string())
                .worker_type(WorkerType::Prefill)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://decode:30000".to_string())
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        let guards = PdLoadGuards {
            prefill: PrefillAhead::classic(PrefillLoadGuard::Unbounded {
                _guard: WorkerLoadGuard::with_key(Arc::clone(&prefill), None),
            }),
            decode: DecodeAhead::new(Placed::from(Arc::clone(&decode)), None),
        };
        assert_eq!((prefill.load(), decode.load()), (1, 1));
        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", HeaderValue::from_static("req-1"));

        let setup = PdSetup::new(
            Some(&headers),
            (
                Bytes::from_static(b"{\"side\":\"prefill\"}"),
                Bytes::from_static(b"{\"side\":\"decode\"}"),
            ),
            guards,
            prefill.as_ref(),
        );
        assert_eq!(setup.prefill_body.as_ref(), b"{\"side\":\"prefill\"}");
        assert_eq!(setup.decode_body.as_ref(), b"{\"side\":\"decode\"}");
        assert_eq!(
            setup
                .headers_with_trace
                .get("x-request-id")
                .and_then(|v| v.to_str().ok()),
            Some("req-1")
        );
        assert_eq!(setup.runtime, RuntimeType::Vllm.as_str());
        assert_eq!((prefill.load(), decode.load()), (1, 1));
        drop(setup);
        assert_eq!((prefill.load(), decode.load()), (0, 0));
    }

    #[tokio::test]
    async fn route_responses_pd_normalizes_deepseek_ultra_effort_to_max_and_rejects_aliased_zai() {
        let prefill_seen = Arc::new(parking_lot::Mutex::new(None::<(String, Value)>));
        let decode_seen = Arc::new(parking_lot::Mutex::new(None::<(String, Value)>));
        let spawn_stub = |slot: Arc<parking_lot::Mutex<Option<(String, Value)>>>| async move {
            let app = axum::Router::new().fallback(axum::routing::post(
                move |uri: http::Uri, axum::Json(payload): axum::Json<Value>| {
                    let slot = Arc::clone(&slot);
                    async move {
                        *slot.lock() = Some((uri.path().to_owned(), payload));
                        (
                            StatusCode::OK,
                            [(CONTENT_TYPE, "application/json")],
                            serde_json::json!({
                                "id": "resp_pd_ultra",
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
            format!("http://{addr}")
        };
        let prefill_url = spawn_stub(Arc::clone(&prefill_seen)).await;
        let decode_url = spawn_stub(Arc::clone(&decode_seen)).await;

        let router = single_attempt_router();
        let ds_card =
            ModelCard::new("deepseek-ai/DeepSeek-V4.1-Flash-1214").with_alias("ds-pd-alias");
        let local_ds_card = ModelCard::new("local-pd").with_alias("deepseek-v4-pro");
        let zai_card = ModelCard::new("zai-org/GLM-5.3").with_alias("opaque-glm-pd");
        router.worker_registry.register_or_replace(Arc::new(
            BasicWorkerBuilder::new(prefill_url.clone())
                .worker_type(WorkerType::Prefill)
                .status(smg_worker::worker::WorkerStatus::Ready)
                .model(ds_card.clone())
                .build(),
        ));
        router.worker_registry.register_or_replace(Arc::new(
            BasicWorkerBuilder::new(decode_url.clone())
                .worker_type(WorkerType::Decode)
                .status(smg_worker::worker::WorkerStatus::Ready)
                .model(ds_card)
                .build(),
        ));
        router.worker_registry.register_or_replace(Arc::new(
            BasicWorkerBuilder::new(format!("{prefill_url}/local"))
                .worker_type(WorkerType::Prefill)
                .status(smg_worker::worker::WorkerStatus::Ready)
                .model(local_ds_card.clone())
                .build(),
        ));
        router.worker_registry.register_or_replace(Arc::new(
            BasicWorkerBuilder::new(format!("{decode_url}/local"))
                .worker_type(WorkerType::Decode)
                .status(smg_worker::worker::WorkerStatus::Ready)
                .model(local_ds_card)
                .build(),
        ));
        router.worker_registry.register_or_replace(Arc::new(
            BasicWorkerBuilder::new(format!("{prefill_url}/zai"))
                .worker_type(WorkerType::Prefill)
                .status(smg_worker::worker::WorkerStatus::Ready)
                .model(zai_card.clone())
                .build(),
        ));
        router.worker_registry.register_or_replace(Arc::new(
            BasicWorkerBuilder::new(format!("{decode_url}/zai"))
                .worker_type(WorkerType::Decode)
                .status(smg_worker::worker::WorkerStatus::Ready)
                .model(zai_card)
                .build(),
        ));

        let tenant = TenantRequestMeta::new(TenantKey::new("test-pd-ultra"));
        for (alias, expected_path, expected_model) in [
            (
                "ds-pd-alias",
                "/v1/responses",
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            ),
            ("deepseek-v4-pro", "/local/v1/responses", "local-pd"),
        ] {
            let ds_req: ResponsesRequest = serde_json::from_value(serde_json::json!({
                "model": alias,
                "input": "hello",
                "reasoning": { "effort": "ultra" }
            }))
            .unwrap();
            let response = router.route_responses(None, &tenant, ds_req, alias).await;
            assert_eq!(response.status(), StatusCode::OK, "{alias}");
            for (side, slot) in [("prefill", &prefill_seen), ("decode", &decode_seen)] {
                let (path, body) = slot
                    .lock()
                    .take()
                    .unwrap_or_else(|| panic!("{alias} {side} must receive normalized request"));
                assert_eq!(path, expected_path, "{alias} {side}");
                assert_eq!(body["model"], expected_model, "{alias} {side}: {body}");
                assert_eq!(body["reasoning"]["effort"], "max", "{alias} {side}: {body}");
            }
        }

        let zai_allowed: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "opaque-glm-pd",
            "input": "hello",
            "reasoning": { "effort": "high" }
        }))
        .unwrap();
        let ok_zai = router
            .route_responses(None, &tenant, zai_allowed, "opaque-glm-pd")
            .await;
        assert_eq!(ok_zai.status(), StatusCode::OK);
        for (side, slot) in [("prefill", &prefill_seen), ("decode", &decode_seen)] {
            let (path, body) = slot
                .lock()
                .take()
                .unwrap_or_else(|| panic!("allowed Z.ai request must reach {side} recorder"));
            assert_eq!(path, "/zai/v1/responses", "{side}");
            assert_eq!(body["model"], "zai-org/GLM-5.3", "{side}: {body}");
            assert_eq!(body["reasoning"]["effort"], "high", "{side}: {body}");
        }

        let zai_req: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "opaque-glm-pd",
            "input": "hello",
            "reasoning": { "effort": "ultra" }
        }))
        .unwrap();
        let refused = router
            .route_responses(None, &tenant, zai_req, "opaque-glm-pd")
            .await;
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(refused.into_body(), usize::MAX)
            .await
            .unwrap();
        let err: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            err["error"]["code"], "reasoning_effort_not_allowed",
            "{err}"
        );
        assert_eq!(err["error"]["param"], "reasoning.effort", "{err}");
        assert!(prefill_seen.lock().is_none());
        assert!(decode_seen.lock().is_none());
    }

    mod grand_central;
}

// A gateway under a controller. Its cases stand on the two targets that
// build a controller.
#[cfg(test)]
#[path = "../../../tests/unit/routers/http/pd_router/under_controller.rs"]
mod under_controller;

// The id a pair's request states to Grand Central.
#[cfg(test)]
#[path = "../../../tests/unit/routers/http/pd_router/stated_id.rs"]
mod stated_id;

// The binding a pair's request takes in a gateway alone, and its key.
#[cfg(test)]
#[path = "../../../tests/unit/routers/http/pd_router/own_binding.rs"]
mod own_binding;

// The handoff params a KV connector attempt splices into its decode side.
#[cfg(test)]
#[path = "../../../tests/unit/routers/http/pd_router/kv_params_splice.rs"]
mod kv_params_splice;

// The count of a pair placed in its controller's stead, made at its send.
#[cfg(test)]
#[path = "../../../tests/unit/routers/http/pd_router/counted_at_send.rs"]
mod counted_at_send;

// A token count and a pair that an admission of the policy spec holds.
#[cfg(test)]
#[path = "../../../tests/unit/routers/http/pd_router/holds.rs"]
mod holds;

// A stream's usage frame, asked of a pair's decode under a limit of tokens.
#[cfg(test)]
#[path = "../../../tests/unit/routers/http/pd_router/usage_frame.rs"]
mod usage_frame;
