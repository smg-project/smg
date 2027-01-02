//! Request execution: dispatch one attempt of the retained execution plan.

use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use axum::response::Response;
use futures::{
    future::try_join_all,
    stream::{FuturesUnordered, Stream, StreamExt},
};
use smg_grpc_client::{
    is_transport_failure, media_identity::sglang as media_contract, RequestDeadline,
};
use smg_worker::{
    health::{liveness, liveness::SideReprieve},
    identity::basic::{ConnectionModeExt, RuntimeType, Worker, WorkerTypeExt},
    metrics::writers::Metrics as WorkerMetrics,
};
use tokio::sync::{oneshot, watch};
use tokio_util::task::AbortOnDropHandle;
use tracing::{debug, error, info_span, warn, Instrument};

use super::{
    grouped_dp::hash_rank,
    helpers::{maybe_inject_pd_metadata, maybe_inject_pd_rendezvous},
    pd_protocol::{PdDispatch, PdProtocol},
    worker_selection::WorkerSelectionStage,
};
use crate::{
    config::GroupedDpSticky,
    observability::{
        cache_trace,
        metrics::{metrics_labels, Metrics},
    },
    routers::{
        common::{
            attempt_ledger::{
                is_definitive_failure, mark_failed_side, mark_upstream_answer, AttemptLedger,
                Charges,
            },
            pd_admission,
            pd_failure::{deregistered_decode_response, deregistered_response, PdSide, SidePhase},
            placement::{CountAtSend, Placed, RequestEnd},
            prefill_load::{PrefillAhead, PrefillLoadGuard},
            retry::mark_non_retryable,
            snapshot::WorkerRegistry,
        },
        error,
        grpc::{
            backend_client::{BackendClient, EncodeDispatchFailure},
            common::stages::{
                dispatch_metadata::weight_version_of,
                encode::{EncodeDispatchPlan, PreparedInputJob, PreparedInputPlan},
            },
            context::{
                stage_output, ClientSelection, DispatchContext, EncodeOutputs, ExecutionPlan,
                ExecutionPlanKind, ExecutionResult, LoadGuards, PdTiming, WorkerSelection,
            },
            multimodal::ec_push::PushCleanup,
            proto_wrapper::{
                DispatchBooking, FanoutStream, FirstItem, PrefillTicket, ProtoEmbedRequest,
                ProtoGenerateRequest, ProtoGenerateResponse, ProtoRequest, ProtoStream,
                ShmCleanupGuard,
            },
            sequential_pd::{
                batch_skips_prefill, execute_sequential_pd, DecodeBehindPrefill, SequentialPlan,
            },
            utils::{
                account_pd_side_failure,
                isolation::unfinished,
                stream_failure::{cool_down_if_disconnected, cool_down_stream, UpstreamClass},
                tonic_ext::{is_receive_bound_refusal, LogStatus, TonicResultExt, TonicStatusExt},
            },
            zmq_client::CacheSessionHeaders,
        },
        inference_pool::{backend_tls_unsupported, pool_unavailable, scope_of_meta},
    },
};

pub(crate) type StreamResult = Result<ProtoStream, tonic::Status>;

pub(crate) type SideDispatch = Pin<Box<dyn Future<Output = StreamResult> + Send>>;

enum PdDispatchOutcome {
    Both(StreamResult, StreamResult),
    FailedFirst {
        side: PdSide,
        error: tonic::Status,
        partner: SideDispatch,
    },
}

/// Admission and the load guards read this same count, which is also the number of PD bootstrap
/// rooms the plan posts.
pub(crate) fn plan_sub_requests(plan: &ExecutionPlan, workers: Option<&WorkerSelection>) -> usize {
    plan_sub_requests_on(
        plan,
        workers
            .and_then(WorkerSelection::disaggregated_runtime_type)
            .copied(),
    )
}

fn plan_sub_requests_on(plan: &ExecutionPlan, runtime: Option<RuntimeType>) -> usize {
    let protocol = runtime.and_then(PdProtocol::for_runtime);
    let width = |request: &ProtoGenerateRequest| {
        protocol
            .and_then(|protocol| pd_fanout_width(request, protocol))
            .map_or(1, |n| n as usize)
    };
    match plan {
        ExecutionPlan::Batch {
            kind: ExecutionPlanKind::Single,
            requests,
            ..
        } => requests.len(),
        ExecutionPlan::Batch { requests, .. } => requests.iter().map(width).sum(),
        ExecutionPlan::PrefillDecode(request) | ExecutionPlan::EncodePrefillDecode { request } => {
            width(request)
        }
        ExecutionPlan::Single(_) => 1,
        ExecutionPlan::EmbedBatch { requests, .. } => requests.len(),
    }
}

/// A multimodal payload is one SHM segment the prefill unlinks on read, so it cannot go to n
/// prefills.
fn pd_fanout_width(request: &ProtoGenerateRequest, protocol: PdProtocol) -> Option<u32> {
    if !protocol.dispatch.splits_samples()
        || request.has_mm_inputs()
        || request.has_vllm_media_refs()
    {
        return None;
    }
    let n = request.sampling_n();
    (n > 1).then_some(n)
}

fn pd_sub_request_id(base_id: &str, index: u32) -> String {
    format!("{base_id}-{index}")
}

fn trace_engine_ids(
    plan: &mut ExecutionPlan,
    workers: Option<&WorkerSelection>,
) -> (Vec<String>, bool) {
    let protocol = if matches!(
        plan,
        ExecutionPlan::Single(_)
            | ExecutionPlan::Batch {
                kind: ExecutionPlanKind::Single,
                ..
            }
    ) {
        None
    } else {
        workers
            .and_then(WorkerSelection::disaggregated_runtime_type)
            .and_then(|runtime| PdProtocol::for_runtime(*runtime))
    };
    let mut ids: Vec<_> = plan
        .generate_requests_mut()
        .flat_map(|request| {
            let width = protocol.and_then(|protocol| pd_fanout_width(request, protocol));
            let base_id = request.request_id().to_owned();
            (0..width.unwrap_or(1)).map(move |index| {
                if width.is_some() {
                    pd_sub_request_id(&base_id, index)
                } else {
                    base_id.clone()
                }
            })
        })
        .take(33)
        .collect();
    let complete = !ids.is_empty() && ids.len() <= 32;
    ids.truncate(32);
    (ids, complete)
}

fn fan_out_pd_request(
    request: &ProtoGenerateRequest,
    n: u32,
    mut remint: impl FnMut(&mut ProtoGenerateRequest),
) -> Vec<ProtoGenerateRequest> {
    let base_id = request.request_id().to_string();
    (0..n)
        .map(|i| {
            let mut sub = request.clone();
            sub.set_request_id(pd_sub_request_id(&base_id, i));
            sub.set_sampling_n(1);
            sub.offset_sampling_seed(i);
            remint(&mut sub);
            sub
        })
        .collect()
}

fn pd_fanout_requests(
    request: &ProtoGenerateRequest,
    n: u32,
    workers: &WorkerSelection,
    room_residue: Option<RoomResidue>,
) -> Vec<ProtoGenerateRequest> {
    fan_out_pd_request(request, n, |sub| {
        maybe_inject_pd_metadata(sub, workers);
        maybe_inject_pd_rendezvous(sub, workers);
        if let Some(residue) = room_residue {
            residue.apply(sub);
        }
    })
}

fn pd_side_labels(workers: &WorkerSelection) -> (&'static str, &'static str) {
    match workers {
        WorkerSelection::Disaggregated {
            prefill, decode, ..
        } => (
            prefill.connection_mode().as_metric_label(),
            decode.connection_mode().as_metric_label(),
        ),
        WorkerSelection::Single { worker } => {
            let label = worker.connection_mode().as_metric_label();
            (label, label)
        }
    }
}

/// Past this, a batch starts no further lookup of a peer: a name is advice, and the send waits.
const PEER_LOOKUPS: Duration = Duration::from_millis(1);

#[expect(
    clippy::manual_async_fn,
    reason = "an inline mark on an async fn stops at the function that makes the future; on the async block it reaches the body"
)]
pub(crate) fn execute_plan<'a>(
    ctx: &'a mut DispatchContext,
    mut execution_plan: ExecutionPlan,
    last_attempt: bool,
    request_timeout: Option<Duration>,
    grouped_dp_sticky: GroupedDpSticky,
    selection: &'a WorkerSelectionStage,
) -> impl Future<Output = Result<(), Response>> + Send + 'a {
    #[inline(always)]
    async move {
        if let Some(scope) = scope_of_meta(ctx.caller.as_ref()) {
            if scope.has_tls() {
                return Err(backend_tls_unsupported(format!(
                    "BackendTLSPolicy on InferencePool {scope} is not supported for gRPC workers"
                )));
            }
            if let Some(workers) = ctx.workers.as_ref() {
                if !workers
                    .workers()
                    .into_iter()
                    .all(|w| scope.accepts(w.as_ref()))
                {
                    return Err(pool_unavailable(format!(
                        "Selected worker is outside InferencePool {scope}"
                    )));
                }
            }
        }
        // One bootstrap room per backend request the plan posts: admission must claim for all of a
        // batched completion's sub-requests, or the siblings walk past a gate that asked about one.
        let sub_requests = plan_sub_requests(&execution_plan, ctx.workers.as_ref());

        // Admission runs before this attempt claims anything else: a request waiting in the
        // engine's queue would burn the prefill's bootstrap deadline and strand both rooms.
        let admission = match ctx
            .workers
            .as_ref()
            .and_then(WorkerSelection::decode_worker)
        {
            Some(decode) => {
                let never_fits = || {
                    selection.widest_decode_short_of(
                        &ctx.model_id,
                        ctx.routing.runtime_pin,
                        |runtime| plan_sub_requests_on(&execution_plan, Some(runtime)),
                    )
                };
                let admission =
                    pd_admission::admit_decode(decode, never_fits, &ctx.model_id, sub_requests)
                        .await?;
                if admission.as_ref().is_some_and(|claim| claim.waited) {
                    pair_still_registered(ctx.workers.as_ref(), selection.worker_registry())?;
                }
                admission
            }
            None => None,
        };

        // Dispatch consumes the encode jobs; an early error before dispatch drops them and reclaims
        // the SHM.
        let mut encode = match &ctx.encode_outputs {
            Some(EncodeOutputs::PreparedInput(input)) if !last_attempt && sub_requests == 1 => {
                Some(EncodeOutputs::PreparedInput(input.clone()))
            }
            _ => ctx.encode_outputs.take(),
        };
        let encode_watch = &mut ctx.encode_watch;

        let clients = stage_output(ctx.clients.as_mut(), "execute_plan")?;

        let workers = stage_output(ctx.workers.as_ref(), "execute_plan")?;
        let ledger = &ctx.ledger;

        let ahead = decode_guard_is_made_ahead(&execution_plan, workers);
        let sticky_key = ctx.sticky_key.as_deref();
        let guards = if ahead {
            LoadGuards::behind_prefill(workers, sticky_key, sub_requests)
        } else {
            LoadGuards::scaled(workers, sticky_key, sub_requests)
        };
        let guards = ctx
            .load_guards
            .insert(LoadGuards::admitted(admission, guards));
        let mut moved = None;
        let mut behind = ahead.then(|| DecodeBehindPrefill {
            stage: selection,
            model_id: ctx.model_id.as_str(),
            routing: &ctx.routing,
            headers: ctx.headers.as_ref(),
            wire: ctx.wire,
            tried: &ctx.tried,
            attempt: Some(ctx.attempt),
            guards,
            moved: &mut moved,
        });
        pin_grouped_dp_rank(
            &mut execution_plan,
            workers,
            || clients.single().and_then(BackendClient::pinnable_ranks),
            ctx.sticky_key.as_deref(),
            grouped_dp_sticky,
        );
        let room_residue = pin_grouped_dp_prefill_room(
            &mut execution_plan,
            workers,
            || match &*clients {
                ClientSelection::Disaggregated { prefill, .. } => prefill.connected_engines(),
                ClientSelection::Single { .. } => None,
            },
            ctx.sticky_key.as_deref(),
            grouped_dp_sticky,
        );
        let namespace = ctx.routing.cache_namespace;
        let plan = &mut execution_plan;
        selection.name_peers(plan, workers, &ctx.model_id, namespace, PEER_LOOKUPS);
        // The Prefill admission slot worker selection took for this attempt. It
        // is released when the Prefill phase ends, not with the load guards.
        let prefill_guard = ctx.pd_prefill_guard.take();

        let dispatch = stage_output(ctx.dispatch.as_ref(), "execute_plan")?;
        let request_id = dispatch.request_id.as_str();
        let model = dispatch.model.as_str();
        let request_type = execution_plan.request_type();
        let mode = execution_plan.mode_label();
        if cache_trace::enabled() {
            let (engine_ids, engine_ids_complete) =
                trace_engine_ids(&mut execution_plan, Some(workers));
            ctx.cache_trace = cache_trace::dispatch(
                ctx.root_request_id.as_deref(),
                ctx.attempt,
                engine_ids,
                engine_ids_complete,
                mode,
            );
        }

        let span = info_span!(
            target: "smg::otel-trace",
            "grpc_execute",
            request_type,
            request_id = %request_id,
            model = %model,
            mode = %mode,
            otel.status_code = tracing::field::Empty,
        );

        // The deadline runs from here: the admission wait above is gateway queueing with its own
        // bound, not time the worker had.
        let dispatched_at = tokio::time::Instant::now();
        let deadline =
            request_timeout.map(|timeout| RequestDeadline::after_from(dispatched_at, timeout));
        if let (Some(EncodeOutputs::PreparedInput(input)), Some(limit)) = (&mut encode, deadline) {
            input.limit_deadline(limit);
        }
        let language_model_reads_grids = ctx.routing.language_model_reads_grids;
        let dispatch = async {
            match execution_plan {
                ExecutionPlan::Single(request) => match request {
                    ProtoRequest::Generate(req) => {
                        execute_single(
                            req,
                            clients,
                            workers,
                            workers.take_count(),
                            ledger,
                            dispatched_at.into_std(),
                            &CacheSessionHeaders::new(ctx.headers.as_ref()),
                        )
                        .await
                    }
                    ProtoRequest::Embed(req) => {
                        execute_embed(vec![req], clients, workers, ledger).await
                    }
                },
                ExecutionPlan::EmbedBatch { requests, .. } => {
                    execute_embed(requests, clients, workers, ledger).await
                }
                // The disaggregated arms are boxed: their futures are over ten times the single
                // arm's and would size every attempt's dispatch future.
                ExecutionPlan::PrefillDecode(req) => {
                    let prefill = require_prefill_guard(prefill_guard)?;
                    Box::pin(execute_pd_dispatch(
                        req,
                        clients,
                        workers,
                        model,
                        prefill,
                        ledger,
                        room_residue,
                        None,
                        None,
                        behind.take(),
                        language_model_reads_grids,
                        selection.worker_registry(),
                    ))
                    .await
                }
                ExecutionPlan::EncodePrefillDecode { request } => {
                    let prefill = require_prefill_guard(prefill_guard)?;
                    Box::pin(execute_epd_dispatch(
                        request,
                        clients,
                        workers,
                        model,
                        encode,
                        encode_watch,
                        prefill,
                        ledger,
                        behind.take(),
                        language_model_reads_grids,
                        selection.worker_registry(),
                    ))
                    .await
                }
                ExecutionPlan::Batch { kind, requests, .. } => {
                    execute_batch_dispatch(
                        kind,
                        requests,
                        clients,
                        workers,
                        model,
                        prefill_guard,
                        ledger,
                        dispatched_at.into_std(),
                        &CacheSessionHeaders::new(ctx.headers.as_ref()),
                        &mut behind,
                        language_model_reads_grids,
                        selection.worker_registry(),
                    )
                    .await
                }
            }
        }
        .instrument(span.clone());
        let mut result = match deadline {
            Some(deadline) => match tokio::time::timeout_at(deadline.at(), dispatch).await {
                Ok(result) => result,
                Err(_) => {
                    let waited_on = moved.as_ref().unwrap_or(workers);
                    Err(dispatch_timed_out(deadline, waited_on, ledger, request_id))
                }
            },
            None => dispatch.await,
        };
        // No await lies between the dispatch's return and this, so a stream takes its layer ahead
        // of any reader's watch and a failure is told before the retry's backoff.
        match workers {
            WorkerSelection::Single { worker } => {
                if worker.tells_end() {
                    tell_end(&mut result, workers.end(ctx.load_guards.as_ref()));
                }
            }
            WorkerSelection::Disaggregated { decode, .. } => {
                std::hint::cold_path();
                if decode.tells_end() {
                    tell_decode_end(&mut result, workers, ctx.load_guards.as_ref());
                }
            }
        }
        if let Some(moved) = moved {
            if let Some(dispatch) = ctx.dispatch.as_mut() {
                dispatch.weight_version = Some(weight_version_of(Some(&moved)));
            }
            ctx.workers = Some(moved);
        }
        // An earlier attempt keeps its share of the budget: the retained plan still owns the same
        // media, and a replay would send it again.
        if last_attempt
            || (result.is_ok()
                && matches!(ctx.encode_outputs, Some(EncodeOutputs::PreparedInput(_))))
        {
            ctx.encode_outputs = None;
            ctx.multimodal_inflight.take();
        }
        let result = match result {
            Ok(result) => result,
            Err(response) => {
                span.record("otel.status_code", "ERROR");
                return Err(response);
            }
        };
        let mut result = result;
        if let Some(deadline) = deadline {
            result.apply_deadline(deadline);
        }
        if let Some(guards) = ctx.load_guards.take() {
            ctx.load_guards = Some(LoadGuards::traced(span, guards));
        }

        ctx.response.execution_result = Some(result);
        Ok(())
    }
}

#[inline(never)]
fn tell_end(result: &mut Result<ExecutionResult, Response>, end: RequestEnd) {
    match result {
        Ok(result) => result.report_through(end),
        Err(response) => {
            if let Some(untold) = UntoldEnd::take(response) {
                end.report(untold.status, || untold.answered);
            }
        }
    }
}

#[inline(never)]
fn tell_decode_end(
    result: &mut Result<ExecutionResult, Response>,
    workers: &WorkerSelection,
    guards: Option<&LoadGuards>,
) {
    tell_end(result, workers.decode_end(guards));
}

#[derive(Clone, Copy)]
struct UntoldEnd {
    status: u16,
    answered: bool,
}

impl UntoldEnd {
    #[inline]
    fn owed(workers: &WorkerSelection, read: impl FnOnce() -> Option<(u16, bool)>) -> Option<Self> {
        if !workers.tells_end() {
            return None;
        }
        read().map(|(status, answered)| Self { status, answered })
    }

    fn mark(self, response: &mut Response) {
        response.extensions_mut().insert(self);
    }

    fn take(response: &mut Response) -> Option<Self> {
        response.extensions_mut().remove::<Self>()
    }
}

pub(in crate::routers::grpc) fn owe_decode_end(
    response: &mut Response,
    workers: &WorkerSelection,
    read: impl FnOnce() -> Option<(u16, bool)>,
) {
    if !workers.decode_tells_end() {
        return;
    }
    if let Some((status, answered)) = read() {
        UntoldEnd { status, answered }.mark(response);
    }
}

pub(in crate::routers::grpc) fn tell_prefill_failure(guard: &PrefillLoadGuard, e: &tonic::Status) {
    let end = guard.end();
    if !end.is_empty() {
        if let Some((status, answered)) = e.end_status() {
            end.report(status, || answered);
        }
    }
}

/// Answers whether the failure was the prefill's own sample.
#[cold]
#[inline(never)]
fn tell_sampled_prefill_failure(guard: &PrefillLoadGuard, e: &tonic::Status) -> bool {
    let sampled = !is_encode_dispatch_failure(e) && !is_decode_silence(e);
    if sampled {
        tell_prefill_failure(guard, e);
    }
    sampled
}

#[cold]
#[inline(never)]
fn both_sides_failed(mut prefill: Response, mut decode: Response, sampled_apart: bool) -> Response {
    if let Some(untold) = UntoldEnd::take(&mut decode).filter(|_| sampled_apart) {
        untold.mark(&mut prefill);
    }
    prefill
}

fn dispatch_timed_out(
    deadline: RequestDeadline,
    workers: &WorkerSelection,
    ledger: &AttemptLedger,
    request_id: &str,
) -> Response {
    let status = deadline.status();
    let urls: Vec<&str> = workers
        .workers()
        .map(|worker| worker.redacted_url())
        .collect();
    warn!(
        request_id = %request_id,
        workers = ?urls,
        timeout = ?deadline.timeout(),
        "Request timed out before the worker answered its call; the call is dropped, which cancels the request on the worker"
    );
    if let Some(worker) = workers.decode_worker().or_else(|| workers.single()) {
        if let Some(sample) = status.breaker_status() {
            ledger.record_outcome(worker.as_ref(), sample);
        }
        UpstreamClass::account_dispatch_failure(
            worker.worker_type().as_metric_label(),
            worker.connection_mode().as_metric_label(),
            &status,
        );
    }
    let mut response = status.to_http_error(
        "start_generation_failed",
        format!("Failed to start generation: {}", status.message()),
    );
    if let Some(untold) = UntoldEnd::owed(workers, || status.end_status()) {
        untold.mark(&mut response);
    }
    owe_decode_end(&mut response, workers, || status.end_status());
    response
}

fn require_prefill_guard<G>(guard: Option<G>) -> Result<G, Response> {
    guard.ok_or_else(|| {
        error!(
            function = "execute_plan",
            "PD dispatch without a Prefill admission slot"
        );
        error::internal_error(
            "prefill_admission_missing",
            "PD dispatch without a Prefill admission slot",
        )
    })
}

pub(crate) trait PrefillSend {
    fn sent(self) -> Result<(PrefillLoadGuard, CountAtSend), Response>;
    fn skipped(self) -> CountAtSend;

    fn batch_dispatched_at(&self) -> Option<Instant> {
        None
    }
}

impl PrefillSend for PrefillAhead {
    #[inline]
    fn sent(self) -> Result<(PrefillLoadGuard, CountAtSend), Response> {
        Ok(PrefillAhead::sent(self))
    }
    fn skipped(mut self) -> CountAtSend {
        self.take_count()
    }
}

struct SubRequestLoad(Option<PrefillLoadGuard>, CountAtSend, Instant);

impl PrefillSend for SubRequestLoad {
    #[inline]
    fn sent(self) -> Result<(PrefillLoadGuard, CountAtSend), Response> {
        Ok((require_prefill_guard(self.0)?, self.1))
    }
    fn skipped(self) -> CountAtSend {
        self.1
    }

    #[inline]
    fn batch_dispatched_at(&self) -> Option<Instant> {
        Some(self.2)
    }
}

fn decode_guard_is_made_ahead(plan: &ExecutionPlan, workers: &WorkerSelection) -> bool {
    workers.decode().is_some_and(Placed::owed_behind_prefill)
        && match plan {
            ExecutionPlan::PrefillDecode(_) | ExecutionPlan::EncodePrefillDecode { .. } => true,
            ExecutionPlan::Batch { kind, .. } => matches!(
                kind,
                ExecutionPlanKind::PrefillDecode | ExecutionPlanKind::EncodePrefillDecode
            ),
            ExecutionPlan::Single(_) | ExecutionPlan::EmbedBatch { .. } => false,
        }
        && workers
            .disaggregated_runtime_type()
            .and_then(|runtime| PdProtocol::for_runtime(*runtime))
            .is_none_or(|protocol| protocol.dispatch == PdDispatch::Sequential)
}

#[inline(always)]
fn pd_selection_missing() -> Response {
    error!(
        function = "execute_pd_dispatch",
        "PD mode requires disaggregated worker selection"
    );
    error::internal_error(
        "pd_mode_requires_disaggregated_workers",
        "PD mode requires disaggregated worker selection",
    )
}

#[inline(always)]
fn pd_runtime_unsupported(runtime_type: &RuntimeType) -> Response {
    error!(
        function = "execute_pd_dispatch",
        runtime_type = ?runtime_type,
        "Runtime does not support PD disaggregated mode"
    );
    error::bad_request(
        "runtime_pd_not_supported",
        "This runtime does not support PD disaggregated mode",
    )
}

#[inline(never)]
fn pd_batch_refusal(
    requests: &[ProtoGenerateRequest],
    workers: &WorkerSelection,
    language_model_reads_grids: bool,
) -> Result<(), Response> {
    let Some(runtime_type) = workers.disaggregated_runtime_type() else {
        return Err(pd_selection_missing());
    };
    let Some(protocol) = PdProtocol::for_runtime(*runtime_type) else {
        return Err(pd_runtime_unsupported(runtime_type));
    };
    match protocol.dispatch {
        PdDispatch::Sequential => requests.iter().try_for_each(|request| {
            SequentialPlan::refuses(request, workers, language_model_reads_grids)
        }),
        PdDispatch::Parallel => Ok(()),
    }
}

#[inline(never)]
fn batch_decode_sent(
    behind: DecodeBehindPrefill<'_>,
    workers: &WorkerSelection,
) -> Option<Instant> {
    let decode = workers.decode()?;
    behind.guards.map_decode(|ahead| decode.sent(ahead));
    Some(Instant::now())
}

/// A side can leave the registry while its request waits for a decode room.
fn pair_still_registered(
    workers: Option<&WorkerSelection>,
    registry: &WorkerRegistry,
) -> Result<(), Response> {
    let prefill = workers.and_then(WorkerSelection::prefill_worker);
    let decode = workers.and_then(WorkerSelection::decode_worker);
    for (side, worker) in [(PdSide::Prefill, prefill), (PdSide::Decode, decode)] {
        if let Some(gone) = worker.filter(|worker| !registry.is_current_handle(worker)) {
            return Err(deregistered_response(side, gone.as_ref()));
        }
    }
    Ok(())
}

#[expect(clippy::too_many_arguments)]
pub(super) async fn execute_pd_dispatch(
    proto_request: ProtoGenerateRequest,
    clients: &mut ClientSelection,
    workers: &WorkerSelection,
    model: &str,
    prefill: impl PrefillSend,
    ledger: &AttemptLedger,
    room_residue: Option<RoomResidue>,
    encode: Option<EncodeWatch>,
    prepared_deadline: Option<tokio::time::Instant>,
    behind: Option<DecodeBehindPrefill<'_>>,
    language_model_reads_grids: bool,
    worker_registry: &WorkerRegistry,
) -> Result<ExecutionResult, Response> {
    let Some(runtime_type) = workers.disaggregated_runtime_type() else {
        return Err(pd_selection_missing());
    };
    let Some(protocol) = PdProtocol::for_runtime(*runtime_type) else {
        return Err(pd_runtime_unsupported(runtime_type));
    };
    let streaming = proto_request.stream();
    let batch_dispatched_at = prefill.batch_dispatched_at();
    let result = match protocol.dispatch {
        PdDispatch::Sequential => {
            let plan = SequentialPlan::decide(&proto_request, workers, language_model_reads_grids)?;
            execute_sequential_pd(
                plan,
                proto_request,
                clients,
                workers,
                model,
                prefill,
                ledger,
                behind,
                batch_dispatched_at,
                worker_registry,
            )
            .await
        }
        PdDispatch::Parallel => {
            let (prefill_guard, count) = prefill.sent()?;
            match pd_fanout_width(&proto_request, protocol) {
                Some(n) => {
                    execute_fanout_pd(
                        proto_request,
                        n,
                        clients,
                        workers,
                        (prefill_guard, count),
                        ledger,
                        room_residue,
                        encode,
                        None,
                    )
                    .await
                }
                None => {
                    execute_parallel_pd(
                        proto_request,
                        clients,
                        workers,
                        (prefill_guard, count),
                        ledger,
                        encode,
                        prepared_deadline,
                    )
                    .await
                }
            }
        }
    }?;
    Ok(attribute_pd_sides(
        result,
        workers,
        streaming,
        batch_dispatched_at,
    ))
}

fn attribute_pd_sides(
    result: ExecutionResult,
    workers: &WorkerSelection,
    streaming: bool,
    batch_dispatched_at: Option<Instant>,
) -> ExecutionResult {
    let ExecutionResult::PrefillDecode {
        prefill,
        decode,
        prefill_guards,
        pd_timing,
        prefill_input_logprobs,
    } = result
    else {
        return result;
    };
    let attribute = |stream: ProtoStream, worker: Option<&Arc<dyn Worker>>| match worker {
        Some(worker) => stream.tracked(Arc::clone(worker), 0, false),
        None => stream,
    };
    // A decode side already on a worker is left as it is: a second layer would sample its success
    // twice.
    let decode = match workers.decode_worker() {
        Some(worker) if decode.worker().is_none() => {
            let ttft_from =
                streaming.then_some(batch_dispatched_at.unwrap_or(pd_timing.decode_sent));
            (*decode).tracked_decode_side(Arc::clone(worker), ttft_from)
        }
        _ => *decode,
    };
    ExecutionResult::PrefillDecode {
        prefill: attribute(prefill, workers.prefill_worker()),
        decode: Box::new(decode),
        prefill_guards,
        pd_timing,
        prefill_input_logprobs,
    }
}

fn build_fanout_prepared_encodes(
    subs: &mut [ProtoGenerateRequest],
    input: PreparedInputPlan,
    workers: &WorkerSelection,
) -> Result<Vec<PreparedInputJob>, Response> {
    let mut jobs = Vec::with_capacity(subs.len());
    for sub in subs {
        let ProtoGenerateRequest::Sglang(sglang_sub) = sub else {
            return Err(error::internal_error(
                "prepared_input",
                "expected SGLang request",
            ));
        };
        let job = input
            .clone()
            .job(sglang_sub, workers)
            .map_err(|s| s.to_http_error("prepared_input", s.message().to_owned()))?;
        jobs.push(job);
    }
    Ok(jobs)
}

/// Build and launch one prepared-input encode watch per fan-out sample, sharing `ledger`'s
/// per-request charge tracker across all samples.
fn launch_fanout_prepared_encodes(
    subs: &mut [ProtoGenerateRequest],
    input: PreparedInputPlan,
    workers: &WorkerSelection,
    count: &mut CountAtSend,
    ledger: &AttemptLedger,
) -> Result<Vec<(EncodeWatch, tokio::time::Instant)>, Response> {
    let request = input.request_deadline;
    build_fanout_prepared_encodes(subs, input, workers).map(|jobs| {
        jobs.into_iter()
            .map(|job| {
                let encoders = job.encoders();
                let deadline = job.deadline();
                let send = job.dispatch(count.share(), ledger.charges().clone());
                let mut watch = launch_prepared_encode(encoders, send);
                watch.request_deadline = request;
                (watch, deadline)
            })
            .collect()
    })
}

#[expect(clippy::too_many_arguments)]
async fn execute_fanout_pd(
    proto_request: ProtoGenerateRequest,
    n: u32,
    clients: &mut ClientSelection,
    workers: &WorkerSelection,
    (prefill_guard, mut count): (PrefillLoadGuard, CountAtSend),
    ledger: &AttemptLedger,
    room_residue: Option<RoomResidue>,
    encode: Option<EncodeWatch>,
    prepared: Option<PreparedInputPlan>,
) -> Result<ExecutionResult, Response> {
    let mut subs = pd_fanout_requests(&proto_request, n, workers, room_residue);
    debug!(
        request_id = proto_request.request_id(),
        samples = n,
        "PD fan-out: one single-sample pair per sample, each with its own room"
    );
    let child_encodes: Vec<(Option<EncodeWatch>, Option<tokio::time::Instant>)> =
        if let Some(input) = prepared {
            launch_fanout_prepared_encodes(&mut subs, input, workers, &mut count, ledger)?
                .into_iter()
                .map(|(watch, deadline)| (Some(watch), Some(deadline)))
                .collect()
        } else {
            vec![(encode, None); subs.len()]
        };
    let guards = prefill_guard.replicate_to(subs.len());
    let sent = guards.into_iter().zip(count.legs(subs.len()));
    let dispatches = subs.into_iter().zip(sent).zip(child_encodes).map(
        |((sub, sent), (child_encode, child_deadline))| {
            let mut clients = clients.clone();
            async move {
                execute_parallel_pd(
                    sub,
                    &mut clients,
                    workers,
                    sent,
                    ledger,
                    child_encode,
                    child_deadline,
                )
                .await
            }
        },
    );
    let results = try_join_all(dispatches).await?;

    let mut prefills = Vec::with_capacity(results.len());
    let mut decodes = Vec::with_capacity(results.len());
    let mut prefill_guards = Vec::with_capacity(results.len());
    let mut timing: Option<PdTiming> = None;
    for result in results {
        let ExecutionResult::PrefillDecode {
            prefill,
            decode,
            prefill_guards: guards,
            pd_timing,
            prefill_input_logprobs: _,
        } = result
        else {
            error!(
                function = "execute_fanout_pd",
                "PD fan-out child returned a non-PD result"
            );
            return Err(error::internal_error(
                "pd_fanout_unexpected_result",
                "PD fan-out child returned a non-PD result",
            ));
        };
        prefills.push(prefill);
        decodes.push(*decode);
        prefill_guards.extend(guards);
        timing = Some(match timing {
            Some(earliest) if earliest.prefill_start <= pd_timing.prefill_start => earliest,
            _ => pd_timing,
        });
    }
    let Some(pd_timing) = timing else {
        return Err(error::internal_error(
            "pd_fanout_empty",
            "PD fan-out produced no dispatch",
        ));
    };
    Ok(ExecutionResult::PrefillDecode {
        prefill: ProtoStream::Fanout(FanoutStream::new(prefills)),
        decode: Box::new(ProtoStream::Fanout(FanoutStream::new(decodes))),
        prefill_guards,
        pd_timing,
        prefill_input_logprobs: None,
    })
}

/// Dispatch one EPD attempt: launch the encode handoff alongside PD dispatch and disarm push
/// cleanups on success.
#[expect(clippy::too_many_arguments)]
pub(super) async fn execute_epd_dispatch(
    mut proto_request: ProtoGenerateRequest,
    clients: &mut ClientSelection,
    workers: &WorkerSelection,
    model: &str,
    encode: Option<EncodeOutputs>,
    encode_watch: &mut Option<EncodeWatch>,
    mut prefill: PrefillAhead,
    ledger: &AttemptLedger,
    behind: Option<DecodeBehindPrefill<'_>>,
    language_model_reads_grids: bool,
    worker_registry: &WorkerRegistry,
) -> Result<ExecutionResult, Response> {
    let non_retryable_encode = matches!(
        encode,
        Some(EncodeOutputs::Push(_) | EncodeOutputs::PreparedInput(_))
    );
    let single = proto_request.sampling_n() == 1;
    let streaming = proto_request.stream();
    let outcome: Result<ExecutionResult, Response> = async {
        if let Some(n) = workers
            .disaggregated_runtime_type()
            .and_then(|runtime| PdProtocol::for_runtime(*runtime))
            .and_then(|protocol| pd_fanout_width(&proto_request, protocol))
        {
            if let Some(EncodeOutputs::PreparedInput(input)) = encode {
                let result = execute_fanout_pd(
                    proto_request,
                    n,
                    clients,
                    workers,
                    prefill.sent(),
                    ledger,
                    None,
                    None,
                    Some(*input),
                )
                .await?;
                return Ok(attribute_pd_sides(result, workers, streaming, None));
            }
        }
        let (mut cleanup, prepared_deadline) = prepare_epd_attempt(
            &mut proto_request,
            workers,
            encode,
            encode_watch,
            &mut prefill,
            ledger,
        )
        .await?;
        let result = execute_pd_dispatch(
            proto_request,
            clients,
            workers,
            model,
            prefill,
            ledger,
            None,
            encode_watch.clone(),
            prepared_deadline,
            behind,
            language_model_reads_grids,
            worker_registry,
        )
        .await;
        if result.is_ok() {
            if let Some(cleanups) = cleanup.as_mut() {
                for cleanup in cleanups {
                    cleanup.disarm();
                }
            }
        } else if non_retryable_encode {
            // Cancel outstanding parts before another attempt can start.
            *encode_watch = None;
        }
        result
    }
    .await;
    outcome.map_err(|mut response| {
        if non_retryable_encode
            && !(single && response.extensions().get::<FailedEncode>().is_some())
        {
            mark_non_retryable(&mut response);
        }
        response
    })
}

async fn prepare_epd_attempt(
    proto_request: &mut ProtoGenerateRequest,
    workers: &WorkerSelection,
    encode: Option<EncodeOutputs>,
    carried: &mut Option<EncodeWatch>,
    prefill: &mut PrefillAhead,
    ledger: &AttemptLedger,
) -> Result<(Option<Vec<PushCleanup>>, Option<tokio::time::Instant>), Response> {
    match encode {
        Some(EncodeOutputs::PreparedInput(input)) => {
            let ProtoGenerateRequest::Sglang(request) = proto_request else {
                return Err(error::internal_error(
                    "prepared_input",
                    "expected SGLang request",
                ));
            };
            let limit = input.request_deadline;
            let job = input
                .job(request, workers)
                .map_err(|s| s.to_http_error("prepared_input", s.message().to_owned()))?;
            let encoders = job.encoders();
            let deadline = job.deadline();
            let send = job.dispatch(prefill.share_count(), ledger.charges().clone());
            let mut watch = launch_prepared_encode(encoders, send);
            watch.request_deadline = limit;
            *carried = Some(watch);
            Ok((None, Some(deadline)))
        }
        Some(EncodeOutputs::Push(plan)) => {
            let cleanups = plan.encode(proto_request, prefill.take_count()).await?;
            Ok((Some(cleanups), None))
        }
        Some(EncodeOutputs::Rendezvous { dispatch, .. }) => {
            *carried = launch_encode_dispatch(dispatch, prefill.share_count());
            proto_request.clear_mm_pixel_values();
            Ok((None, None))
        }
        None => {
            proto_request.clear_mm_pixel_values();
            Ok((None, None))
        }
    }
}

/// Failure watch and dispatched encoder handles carried across PD attempts so retries retain the
/// encoders that actually received encode work.
#[derive(Clone, Debug)]
pub(crate) struct EncodeWatch {
    watch: watch::Receiver<Option<EncodeDispatchFailure>>,
    encoders: Arc<[Arc<dyn Worker>]>,
    request_deadline: Option<RequestDeadline>,
}

impl EncodeWatch {
    pub(crate) fn new(
        watch: watch::Receiver<Option<EncodeDispatchFailure>>,
        encoders: Arc<[Arc<dyn Worker>]>,
    ) -> Self {
        Self {
            watch,
            encoders,
            request_deadline: None,
        }
    }

    pub(crate) fn encoders(&self) -> &[Arc<dyn Worker>] {
        &self.encoders
    }
}

fn behind_encode_workers<'a>(
    encode: Option<&'a EncodeWatch>,
    workers: &'a WorkerSelection,
) -> impl Iterator<Item = &'a Arc<dyn Worker>> {
    let from_watch = encode.map(EncodeWatch::encoders);
    let from_selection = from_watch
        .is_none()
        .then(|| workers.encode_assignments())
        .flatten()
        .unwrap_or(&[]);
    from_watch
        .unwrap_or(&[])
        .iter()
        .chain(from_selection.iter().map(|assignment| &assignment.worker))
}

const ENCODE_FAILURE_GRACE: Duration = Duration::from_millis(150);

const PREPARED_LAYOUT_EXPORT_FAILED: &str = "P layout export failed";

struct EncodeRace {
    watch: EncodeWatch,
    worker: Arc<dyn Worker>,
    connection: &'static str,
    request_id: String,
}

impl EncodeRace {
    fn verdict(&self, failure: &EncodeDispatchFailure) -> tonic::Status {
        encode_failure_verdict(&self.worker, &self.request_id, failure, "dispatch")
    }

    async fn failed_verdict(&mut self) -> Option<tonic::Status> {
        await_encode_failure_grace(&mut self.watch)
            .await
            .map(|failure| self.verdict(&failure))
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "EPD encode dispatch is intentionally supervised in the background while the prefill side blocks on embedding receive."
)]
pub(super) fn launch_encode_dispatch(
    encode_dispatch: EncodeDispatchPlan,
    count: CountAtSend,
) -> Option<EncodeWatch> {
    if encode_dispatch.is_empty() {
        return None;
    }

    let num_encode_items = encode_dispatch.len();
    let jobs = encode_dispatch.into_jobs();
    let mut encoders: Vec<Arc<dyn Worker>> = Vec::new();
    for job in &jobs {
        if !encoders.iter().any(|seen| Arc::ptr_eq(seen, job.worker())) {
            encoders.push(Arc::clone(job.worker()));
        }
    }
    let encoders: Arc<[Arc<dyn Worker>]> = encoders.into();
    let counts = count.legs(jobs.len());
    let sends: FuturesUnordered<_> = jobs
        .into_iter()
        .zip(counts)
        .map(|(job, count)| {
            AbortOnDropHandle::new(tokio::spawn(
                async move { job.dispatch(count).await }.in_current_span(),
            ))
        })
        .collect();

    debug!(
        num_encode_items,
        "EPD encode dispatch issued with prefill/decode"
    );

    let outcomes = sends.map(|join_res| match join_res {
        Ok(outcome) => outcome,
        Err(join_err) => {
            let logged = unfinished(&join_err);
            error!(
                function = "execute_epd_dispatch",
                error = logged,
                "Encode dispatch task did not finish after EPD dispatch"
            );
            Err(EncodeDispatchFailure::Quoting {
                message: join_err.to_string(),
                logged: logged.to_string(),
                lost: None,
            })
        }
    });
    let (failed_tx, failed_rx) = watch::channel(None);
    tokio::spawn(supervise_encode_sends(outcomes, failed_tx).in_current_span());
    Some(EncodeWatch::new(failed_rx, encoders))
}

/// Spawn the background supervisor that owns a prepared-input encode dispatch until either the
/// send completes or every `EncodeWatch` clone for the request is dropped.
#[expect(
    clippy::disallowed_methods,
    reason = "the request watches own the encoder RPC"
)]
fn launch_prepared_encode(
    encoders: Arc<[Arc<dyn Worker>]>,
    send: impl Future<Output = Result<(), EncodeDispatchFailure>> + Send + 'static,
) -> EncodeWatch {
    let (failed, watch) = watch::channel(None);
    tokio::spawn(
        async move {
            tokio::select! {
                biased;
                () = failed.closed() => {},
                () = supervise_encode_sends(Box::pin(futures::stream::once(send)), failed.clone()) => {},
            }
        }
        .in_current_span(),
    );
    EncodeWatch::new(watch, encoders)
}

/// Drain background encode dispatch outcomes and publish the first failure on `failed` while
/// any `EncodeWatch` clone remains live.
async fn supervise_encode_sends(
    mut outcomes: impl Stream<Item = Result<(), EncodeDispatchFailure>> + Unpin,
    failed: watch::Sender<Option<EncodeDispatchFailure>>,
) {
    while let Some(outcome) = tokio::select! {
        biased;
        () = failed.closed() => None,
        outcome = outcomes.next() => outcome,
    } {
        let Err(failure) = outcome else {
            continue;
        };
        error!(
            function = "execute_epd_dispatch",
            error = %failure.logged(),
            "Backend encode dispatch failed after EPD dispatch; the prefill side's wait ends on it"
        );
        debug!(error = %failure, "Encode dispatch failure text");
        failed.send_if_modified(|failed| {
            if failed.is_none() {
                *failed = Some(failure);
                true
            } else {
                false
            }
        });
    }
}

/// Prepared RPCs and layout attachment require at least one whole millisecond.
fn prepared_budget_spent(deadline: tokio::time::Instant) -> bool {
    deadline
        .saturating_duration_since(tokio::time::Instant::now())
        .as_millis()
        == 0
}

async fn next_encode_failure(watch: &mut EncodeWatch) -> Option<EncodeDispatchFailure> {
    loop {
        if let Some(mut failure) = watch.watch.borrow_and_update().clone() {
            // The capped encoder RPC can expire before the gateway timer is polled,
            // including while waiting for the release acknowledgement after layout export.
            if let (EncodeDispatchFailure::Status(status), Some(limit)) =
                (&mut failure, watch.request_deadline)
            {
                if status.code() == tonic::Code::DeadlineExceeded
                    && prepared_budget_spent(limit.at())
                {
                    **status = limit.status();
                }
            }
            return Some(failure);
        }
        if watch.watch.changed().await.is_err() {
            return None;
        }
    }
}

async fn encode_dispatch_failed(watch: Option<&mut EncodeWatch>) -> EncodeDispatchFailure {
    let Some(watch) = watch else {
        return std::future::pending().await;
    };
    match next_encode_failure(watch).await {
        Some(failure) => failure,
        None => std::future::pending().await,
    }
}

async fn await_encode_failure_grace(watch: &mut EncodeWatch) -> Option<EncodeDispatchFailure> {
    tokio::time::timeout(ENCODE_FAILURE_GRACE, next_encode_failure(watch))
        .await
        .ok()
        .flatten()
}

fn is_prepared_layout_export_cancelled(status: &tonic::Status) -> bool {
    status.code() == tonic::Code::Cancelled && status.message() == PREPARED_LAYOUT_EXPORT_FAILED
}

#[expect(clippy::too_many_arguments)]
pub(super) async fn execute_batch_dispatch(
    kind: ExecutionPlanKind,
    requests: Vec<ProtoGenerateRequest>,
    clients: &ClientSelection,
    workers: &WorkerSelection,
    model: &str,
    prefill_guard: Option<PrefillAhead>,
    ledger: &AttemptLedger,
    dispatched_at: Instant,
    session_headers: &CacheSessionHeaders<'_>,
    behind: &mut Option<DecodeBehindPrefill<'_>>,
    language_model_reads_grids: bool,
    worker_registry: &WorkerRegistry,
) -> Result<ExecutionResult, Response> {
    let mut decode_dispatched_at = dispatched_at;
    let (prefill_guards, count): (Vec<Option<PrefillLoadGuard>>, _) = match kind {
        ExecutionPlanKind::Single => (
            requests.iter().map(|_| None).collect(),
            workers.take_count(),
        ),
        ExecutionPlanKind::PrefillDecode | ExecutionPlanKind::EncodePrefillDecode => {
            let prefill = require_prefill_guard(prefill_guard)?;
            prefill.ahead_of_its_send(|| {
                pd_batch_refusal(&requests, workers, language_model_reads_grids)
            })?;
            let rt = workers.disaggregated_runtime_type();
            let p = rt.and_then(|r| PdProtocol::for_runtime(*r));
            let sequential = p.is_some_and(|p| p.dispatch == PdDispatch::Sequential);
            let decode = workers.decode_worker().filter(|_| sequential);
            if let Some(d) = decode.filter(|w| !worker_registry.is_current_handle(w)) {
                return Err(deregistered_decode_response(d.as_ref()));
            }
            // Said even where the refusal above is skipped: a prefill that owes no send pairs with
            // a decode that keeps no side, whose send tells the engine nothing.
            if let Some(sent_at) = behind
                .take()
                .and_then(|behind| batch_decode_sent(behind, workers))
            {
                decode_dispatched_at = sent_at;
            }
            if sequential && batch_skips_prefill(workers, &requests) {
                (requests.iter().map(|_| None).collect(), prefill.skipped())
            } else {
                let (load, count) = prefill.sent();
                let loads = load.replicate_to(requests.len());
                (loads.into_iter().map(Some).collect(), count)
            }
        }
    };
    let counts = count.legs(requests.len());
    let dispatches = requests
        .into_iter()
        .zip(prefill_guards.into_iter().zip(counts))
        .map(|(request, (prefill_guard, count))| {
            let mut clients = clients.clone();
            async move {
                match kind {
                    ExecutionPlanKind::Single => {
                        execute_single(
                            request,
                            &mut clients,
                            workers,
                            count,
                            ledger,
                            dispatched_at,
                            session_headers,
                        )
                        .await
                    }
                    ExecutionPlanKind::PrefillDecode | ExecutionPlanKind::EncodePrefillDecode => {
                        execute_pd_dispatch(
                            request,
                            &mut clients,
                            workers,
                            model,
                            SubRequestLoad(prefill_guard, count, decode_dispatched_at),
                            ledger,
                            None, // the room as minted: no sticky prefill rank
                            None, // no encode dispatch on this path
                            None, // no prepared-input handoff on batch completion path
                            None, // the decode's send is said: by its guard, or by the batch above
                            language_model_reads_grids,
                            worker_registry,
                        )
                        .await
                    }
                }
            }
        });

    let results = try_join_all(dispatches).await?;
    Ok(ExecutionResult::Batch { results })
}

fn pin_grouped_dp_rank(
    plan: &mut ExecutionPlan,
    workers: &WorkerSelection,
    pinnable_ranks: impl FnOnce() -> Option<usize>,
    sticky_key: Option<&str>,
    sticky: GroupedDpSticky,
) {
    if sticky == GroupedDpSticky::Off {
        return;
    }
    let (ExecutionPlan::Single(ProtoRequest::Generate(request)), Some(key)) = (plan, sticky_key)
    else {
        return;
    };
    let Some(worker) = workers.single() else {
        return;
    };
    if worker.dp_rank().is_some() {
        return;
    }
    let pinnable_ranks = pinnable_ranks();
    let Some(size) = worker.dp_size().or(pinnable_ranks).filter(|&size| size > 1) else {
        return;
    };
    let rank = match sticky {
        GroupedDpSticky::Off => return,
        GroupedDpSticky::Hash => hash_rank(key, size),
    };
    if pinnable_ranks.is_none_or(|ranks| rank < ranks) {
        request.set_data_parallel_rank(rank as i32);
    } else {
        debug!(
            request_id = request.request_id(),
            worker = worker.redacted_url(),
            rank,
            size,
            pinnable_ranks,
            "Sticky key's grouped data-parallel rank is past the ranks its worker's connection \
             places a pin on; the request keeps the connector's pick"
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RoomResidue {
    rank: usize,
    ranks: usize,
}

impl RoomResidue {
    /// Returns false, and changes nothing, for a request without a room.
    fn apply(self, request: &mut ProtoGenerateRequest) -> bool {
        request.set_kv_bootstrap_room_residue(self.rank, self.ranks)
    }
}

fn pin_grouped_dp_prefill_room(
    plan: &mut ExecutionPlan,
    workers: &WorkerSelection,
    prefill_engines: impl FnOnce() -> Option<usize>,
    sticky_key: Option<&str>,
    sticky: GroupedDpSticky,
) -> Option<RoomResidue> {
    if sticky == GroupedDpSticky::Off {
        return None;
    }
    let key = sticky_key?;
    let prefill = workers.prefill_worker()?;
    if prefill.dp_rank().is_some() {
        return None;
    }
    // The engine places by the room's residue modulo the engines its connection connected.
    let ranks = prefill_engines()
        .or_else(|| prefill.dp_size())
        .filter(|&ranks| ranks > 1)?;
    let rank = match sticky {
        GroupedDpSticky::Off => return None,
        GroupedDpSticky::Hash => hash_rank(key, ranks),
    };
    let residue = RoomResidue { rank, ranks };
    let unpinned = match plan {
        ExecutionPlan::PrefillDecode(request) => {
            if residue.apply(request) {
                return Some(residue);
            }
            "a request on a runtime other than TokenSpeed"
        }
        ExecutionPlan::EncodePrefillDecode { .. } => "an EPD request",
        ExecutionPlan::Batch { .. } => "a batched request",
        ExecutionPlan::Single(_) | ExecutionPlan::EmbedBatch { .. } => return None,
    };
    note_unpinned_prefill_room(prefill.as_ref(), unpinned);
    None
}

fn note_unpinned_prefill_room(prefill: &dyn Worker, request: &'static str) {
    static NOTED: OnceLock<()> = OnceLock::new();
    NOTED.get_or_init(|| {
        warn!(
            prefill_worker = %prefill.redacted_url(),
            request,
            "--grouped-dp-sticky carries a sticky key's prefill rank only in the bootstrap room \
             of a single TokenSpeed disaggregated request; this one keeps its random room, so \
             its prefill rank is not pinned (logged once)"
        );
    });
}

pub(super) async fn execute_single(
    mut proto_request: ProtoGenerateRequest,
    clients: &mut ClientSelection,
    workers: &WorkerSelection,
    count: CountAtSend,
    ledger: &AttemptLedger,
    dispatched_at: Instant,
    session_headers: &CacheSessionHeaders<'_>,
) -> Result<ExecutionResult, Response> {
    let client = clients.single_or_mismatch("execute_single")?;

    if let Some(rank) = workers.single().and_then(|w| w.dp_rank()) {
        proto_request.set_data_parallel_rank(rank as i32);
    }

    let prompt_tokens = u64::try_from(proto_request.prompt_len()).unwrap_or(u64::MAX);
    let streaming = proto_request.stream();
    let worker = workers.single();
    if let Some(worker) = worker {
        WorkerMetrics::record_worker_request(worker.as_ref());
    }
    let send_shm = ShmCleanupGuard::track_current(&proto_request);
    let sent = client.generate_with_cache_session(proto_request, Some(session_headers), count);
    let result = dispatch_single_booked(
        Box::pin(send_shm.guard(sent)),
        worker,
        prompt_tokens,
        streaming,
        dispatched_at,
    )
    .await;
    // A call the worker took is no success yet: the stream samples it at its first response.
    if let Some(status) = result.breaker_status().filter(|_| result.is_err()) {
        workers.record_outcome(ledger, status);
    }

    let stream = result.map_err(|e| {
        if let Some(worker) = workers.single() {
            UpstreamClass::account_dispatch_failure(
                worker.worker_type().as_metric_label(),
                worker.connection_mode().as_metric_label(),
                &e,
            );
        }
        let mut response = start_failure_response(
            &e,
            "execute_single",
            "Failed to start generation",
            "start_generation_failed",
        );
        if let Some(untold) = UntoldEnd::owed(workers, || e.end_status()) {
            untold.mark(&mut response);
        }
        response
    })?;
    Ok(ExecutionResult::Single {
        stream,
        dispatch_start: dispatched_at,
    })
}

/// Booking comes before the call is polled because gRPC servicers answer the call together with the
/// first message; booked at return, the prompt was never pending.
async fn dispatch_single_booked(
    call: impl Future<Output = StreamResult>,
    worker: Option<&Arc<dyn Worker>>,
    prompt_tokens: u64,
    streaming: bool,
    dispatched_at: Instant,
) -> StreamResult {
    let Some(worker) = worker else {
        return call.await;
    };
    let booking = DispatchBooking::book_at(worker, prompt_tokens, streaming, dispatched_at);
    let stream = cool_down_stream(call.await, Some(worker))?;
    Ok(stream.tracked_single_booked(Arc::clone(worker), booking))
}

pub(crate) fn start_failure_response(
    e: &tonic::Status,
    function: &'static str,
    description: &str,
    code: &str,
) -> Response {
    debug!(function = function, error = %e, "Worker failure text");
    let logged = LogStatus(e);
    // The media failed, not the worker: another worker fetching the same URL would meet the same
    // host, so the request is not replayed.
    if let Some(fault) = e.media_fault() {
        warn!(function = function, error = %logged, ?fault, "{}: the request's media failed", description);
        let mut response = e.to_http_error(e.media_code().as_str(), e.media_message(fault));
        mark_non_retryable(&mut response);
        return response;
    }
    if let Some(response) = e.constraint_failure_response() {
        warn!(
            function = function,
            error = %logged,
            "{}: the engine could not continue the request under its constraint",
            description
        );
        return response;
    }
    if let Some(response) = e.constraint_refusal_response() {
        warn!(
            function = function,
            error = %logged,
            "{}: the worker refused the request's constraint",
            description
        );
        return response;
    }
    if e.http_status().is_client_error() {
        warn!(function = function, error = %logged, "{}: engine rejected the request", description);
    } else {
        error!(function = function, error = %logged, "{}", description);
    }
    let detail = e.client_message();
    let mut response = e.to_http_error(code, format!("{description}: {detail}"));
    // INTERNAL is the servicers' code for a request the engine took and failed on; tonic gives the
    // same code to an HTTP/2 protocol fault, which is no worker answer.
    if e.code() == tonic::Code::Internal && !is_transport_failure(e) {
        mark_upstream_answer(&mut response);
    }
    // The worker already spent its whole media-sidecar budget on this input;
    // another attempt costs the same again. Other sidecar failures fail fast.
    if e.code() == tonic::Code::Unavailable && e.message().starts_with("sidecar_timeout") {
        mark_non_retryable(&mut response);
    }
    response
}

pub(crate) const MAX_IN_FLIGHT_EMBED_CALLS: usize = 256;

/// The index rides the call's own future: an async block around the call would hold that future
/// twice and double every call's task.
async fn embed_in_window<C>(calls: impl ExactSizeIterator<Item = C>) -> Vec<C::Output>
where
    C: Future,
{
    use futures::FutureExt;

    let mut calls = calls.enumerate();
    let mut in_flight = FuturesUnordered::new();
    let mut answers = Vec::with_capacity(calls.len());
    loop {
        while in_flight.len() < MAX_IN_FLIGHT_EMBED_CALLS {
            let Some((index, call)) = calls.next() else {
                break;
            };
            in_flight.push(call.map(move |answer| (index, answer)));
        }
        let Some(answer) = in_flight.next().await else {
            break;
        };
        answers.push(answer);
    }
    answers.sort_unstable_by_key(|(index, _)| *index);
    answers.into_iter().map(|(_, answer)| answer).collect()
}

/// A sibling call in flight is never dropped mid-way, so the worker's own account of the calls it
/// admitted stays whole.
async fn execute_embed(
    requests: Vec<ProtoEmbedRequest>,
    clients: &mut ClientSelection,
    workers: &WorkerSelection,
    ledger: &AttemptLedger,
) -> Result<ExecutionResult, Response> {
    use futures::{future::join_all, TryFutureExt};

    let client = &*clients.single_or_mismatch("execute_embed")?;

    let worker = workers.single();
    let mut counts = workers.take_count().legs(requests.len());
    let calls = requests.into_iter().map(|request| {
        if let Some(worker) = worker {
            WorkerMetrics::record_worker_request(worker.as_ref());
        }
        client
            .embed(request, counts.next().unwrap_or_default())
            .inspect_err(move |status| cool_down_if_disconnected(worker, status))
    });
    let answers = if calls.len() <= MAX_IN_FLIGHT_EMBED_CALLS {
        join_all(calls).await
    } else {
        Box::pin(embed_in_window(calls)).await
    };
    let sample = worker.and_then(|worker| batch_breaker_status(&answers, worker.as_ref()));
    if let Some(status) = sample {
        workers.record_outcome(ledger, status);
    }
    let result: Result<Vec<_>, _> = answers.into_iter().collect();

    let responses = result.map_err(|e| {
        if let Some(worker) = workers.single() {
            UpstreamClass::account_dispatch_failure(
                worker.worker_type().as_metric_label(),
                worker.connection_mode().as_metric_label(),
                &e,
            );
        }
        let mut response = start_failure_response(
            &e,
            "execute_embed",
            "Failed to start embedding",
            "start_embedding_failed",
        );
        if let Some(untold) = UntoldEnd::owed(workers, || embed_end_owed(sample, &e)) {
            untold.mark(&mut response);
        }
        response
    })?;

    Ok(ExecutionResult::Embedding { responses })
}

fn embed_end_owed(sample: Option<u16>, first: &tonic::Status) -> Option<(u16, bool)> {
    let status = sample.filter(|&status| status != 200)?;
    Some((status, !first.is_no_answer()))
}

fn batch_breaker_status<T>(
    answers: &[Result<T, tonic::Status>],
    worker: &dyn Worker,
) -> Option<u16> {
    let rank = |status: u16| {
        if worker.is_breaker_failure(status) {
            3
        } else if worker.resilience().capacity_status_codes.contains(&status) {
            2
        } else {
            u8::from(status >= 400)
        }
    };
    answers
        .iter()
        .filter_map(TonicResultExt::breaker_status)
        .max_by_key(|status| rank(*status))
}

pub(crate) struct PdSides<'a> {
    pub(crate) workers: &'a WorkerSelection,
    pub(crate) ledger: &'a AttemptLedger,
    pub(crate) prefill_label: &'static str,
    pub(crate) decode_label: &'static str,
    pub(crate) request_id: String,
    pub(crate) prompt_tokens: u64,
    /// The client's flag, not the prefill request's: the sequential shape sends its prefill
    /// unstreamed.
    pub(crate) streaming: bool,
    pub(crate) awaits_encode: bool,
}

impl<'a> PdSides<'a> {
    pub(crate) fn of(
        workers: &'a WorkerSelection,
        ledger: &'a AttemptLedger,
        prefill_request: &ProtoGenerateRequest,
        streaming: bool,
    ) -> Self {
        let (prefill_label, decode_label) = pd_side_labels(workers);
        let prompt_tokens = u64::try_from(prefill_request.prompt_len()).unwrap_or(u64::MAX);
        let request_id = prefill_request.request_id().to_string();
        Self {
            workers,
            ledger,
            prefill_label,
            decode_label,
            request_id,
            prompt_tokens,
            streaming,
            awaits_encode: prefill_request.awaits_encode(),
        }
    }
}

const SGLANG_MEDIA_IDENTITY_TIMEOUT: Duration = Duration::from_secs(5);

/// Only the gateway deadline carries the request timeout status.
#[derive(Clone, Copy, Debug)]
struct PreparedDeadline {
    layout: tokio::time::Instant,
    request: Option<RequestDeadline>,
}

impl PreparedDeadline {
    /// A ready layout can win the timer race. Attachment rechecks the remaining budget.
    async fn attach(
        self,
        rx: oneshot::Receiver<Vec<u8>>,
        decode: &mut ProtoGenerateRequest,
    ) -> Result<(), tonic::Status> {
        match attach_decode_layout(self.layout, rx, decode).await {
            Err(s) if s.code() == tonic::Code::DeadlineExceeded => Err(self.expired()),
            result => result,
        }
    }

    fn expired(self) -> tonic::Status {
        match self.request {
            Some(limit) => limit.status(),
            None => tonic::Status::deadline_exceeded("prepared layout expired"),
        }
    }
}

/// An encoder refused before prefill exported a layout to decode.
#[derive(Clone)]
pub(crate) struct FailedEncode(pub(crate) String);

/// Decode cannot start until prefill exports the layout. Prefer a ready layout or
/// definitive prefill error over a simultaneous encoder refusal.
async fn await_prepared_prefill(
    prefill: SideDispatch,
    race: &mut EncodeRace,
    limits: PreparedDeadline,
) -> Result<StreamResult, FailedEncode> {
    let deadline = limits.layout;
    let expired = || encode_verdict(limits.expired());
    let (failure, prefill_error) = tokio::select! {
        biased;
        result = prefill => match result {
            // An encoder's notify_forget can cancel the rendezvous before its RPC answers.
            Err(error) if matches!(error.code(), tonic::Code::Cancelled | tonic::Code::NotFound)
                && !is_transport_failure(&error) => {
                let Ok(Some(failure)) = tokio::time::timeout_at(deadline, await_encode_failure_grace(&mut race.watch)).await else {
                    return Ok(Err(error));
                };
                (failure, Some(error))
            }
            result => return Ok(result),
        },
        failure = encode_dispatch_failed(Some(&mut race.watch)) => (failure, None),
        // Neither the layout timer nor the encoder's own timeout is a prefill sample.
        () = tokio::time::sleep_until(deadline) => return Ok(Err(expired())),
    };
    if prepared_budget_spent(deadline) {
        match &failure {
            // A confirmed refusal accounts for the receiver abort. A timeout alone does not.
            EncodeDispatchFailure::Refused { .. } => return Ok(Err(expired())),
            EncodeDispatchFailure::Status(s) if s.code() == tonic::Code::DeadlineExceeded => {
                return Ok(Err(prefill_error.unwrap_or_else(expired)));
            }
            _ => {}
        }
    }
    let verdict = race.verdict(&failure);
    match failure {
        EncodeDispatchFailure::Refused { encoder, .. } => Err(FailedEncode(encoder)),
        _ => Ok(Err(verdict)),
    }
}

async fn execute_parallel_pd(
    proto_request: ProtoGenerateRequest,
    clients: &mut ClientSelection,
    workers: &WorkerSelection,
    (prefill_guard, count): (PrefillLoadGuard, CountAtSend),
    ledger: &AttemptLedger,
    encode: Option<EncodeWatch>,
    prepared_deadline: Option<tokio::time::Instant>,
) -> Result<ExecutionResult, Response> {
    let streaming = proto_request.stream();
    let runtime = workers
        .disaggregated_runtime_type()
        .map(|r| r.as_str())
        .unwrap_or("");
    let (prefill_client, decode_client) =
        clients.disaggregated_or_mismatch("execute_parallel_pd")?;

    let (mut prefill_request, mut decode_request) = parallel_pd_requests(proto_request, workers);
    let prepared = ProtoGenerateRequest::split_prepared(&mut prefill_request, &mut decode_request)
        .map_err(|s| s.to_http_error("prepared_input", s.message().to_owned()))?
        .map(|timeout| {
            // The wire budget rounds down to milliseconds. Keep the job's absolute limit.
            let deadline = PreparedDeadline {
                layout: prepared_deadline.unwrap_or_else(|| tokio::time::Instant::now() + timeout),
                request: encode.as_ref().and_then(|watch| watch.request_deadline),
            };
            let (tx, rx) = oneshot::channel();
            (tx, (deadline, rx))
        });
    let (prepared_prefill, prepared_decode) = match prepared {
        Some((p, d)) => (Some(p), Some(d)),
        None => (None, None),
    };
    let reuse_key = sglang_media_reuse_key(&prefill_request, workers);
    if reuse_key.is_some() {
        if let ProtoGenerateRequest::Sglang(req) = &mut prefill_request {
            req.return_media_identity = true;
        }
    }
    let (identity_tx, identity_rx) = oneshot::channel();
    let await_identity = reuse_key.is_some();

    // `generate` only establishes the prefill stream here, so prefill duration cannot be measured,
    // only TTFT; prefill_start anchors it.
    let prefill_start = Instant::now();
    let sides = PdSides::of(workers, ledger, &prefill_request, streaming);
    // The prefill side's silence is bounded from its dispatch: a call that
    // returns no stream, or a stream with nothing on it, within the bound
    // fails the attempt instead of holding the request (and the decode room
    // the admission gate claimed for it) until its own timeout. A side whose
    // embeddings come from an encode worker has the encoder's forward and
    // the transfer in front of its first response as well.
    let prefill_worker = workers.prefill_worker();
    let mut bound = prefill_worker.and_then(|worker| {
        if prefill_request.awaits_encode() {
            PrefillBound::behind_encoders(
                worker,
                behind_encode_workers(encode.as_ref(), workers),
                sides.prompt_tokens,
                prefill_start,
            )
        } else {
            PrefillBound::at(worker, sides.prompt_tokens, prefill_start)
        }
    });
    if let (Some(bound), Some((limits, _))) = (&mut bound, &prepared_decode) {
        bound.prepared = Some(*limits);
    }
    // Each side owns its client handle (a cheap channel clone, the same one
    // batched dispatch takes per sub-request) so the side still in flight when
    // its partner fails can be moved off the request path.
    let mut prefill_client = prefill_client.clone();
    let mut decode_client = decode_client.clone();
    for worker in [workers.prefill_worker(), workers.decode_worker()]
        .into_iter()
        .flatten()
    {
        WorkerMetrics::record_worker_request(worker.as_ref());
    }
    // Booked before its call is polled: a servicer that sends headers with the first message
    // answers only once prefill is done. The bound above was read before booking.
    let mut prefill_ticket = prefill_worker.and_then(|worker| {
        if prefill_request.awaits_encode() {
            PrefillTicket::book_behind_encode(
                worker,
                behind_encode_workers(encode.as_ref(), workers),
                sides.prompt_tokens,
            )
        } else {
            PrefillTicket::book(worker, sides.prompt_tokens)
        }
    });
    let mut counts = count.legs(2);
    let (prefill_count, decode_count) = (counts.next(), counts.next());
    let prefill_cooled = prefill_worker.cloned();
    let decode_cooled = workers.decode_worker().cloned();
    let shm = ShmCleanupGuard::track_current(&prefill_request);
    let mut prefill_dispatch: SideDispatch = Box::pin(dispatch_prefill_within(
        PrefillWait {
            bound: bound.clone(),
            encode: encode.clone(),
        },
        Box::pin(async move {
            let count = prefill_count.unwrap_or_default();
            let sent = prefill_client.generate_with_cache_session(prefill_request, None, count);
            let mut stream = cool_down_stream(shm.guard(sent).await, prefill_cooled.as_ref())?;
            if let Some(tx) = prepared_prefill {
                relay_prefill_layout(stream.next(), tx).await?;
            }
            if await_identity {
                // This is a preprocessing control item, not a token or proof
                // that KV transfer completed. Consume it before tracking TTFT.
                let identity = match tokio::time::timeout(
                    SGLANG_MEDIA_IDENTITY_TIMEOUT,
                    stream.first_item_ahead(),
                )
                .await
                {
                    Ok(Some(Ok(ProtoGenerateResponse::Sglang(response))))
                        if response.response.is_none() && response.media_identity.is_some() =>
                    {
                        let identity = response.media_identity.clone();
                        let _ = stream.next().await;
                        identity
                    }
                    _ => None,
                };
                let _ = identity_tx.send(identity);
            }
            Ok(stream)
        }),
        prefill_worker.cloned(),
        workers.decode_worker().cloned(),
        sides.prefill_label,
        sides.request_id.clone(),
        sides.prompt_tokens,
    ));
    let mut encode_race = encode
        .clone()
        .zip(prefill_worker.cloned())
        .map(|(watch, worker)| EncodeRace {
            watch,
            worker,
            connection: sides.prefill_label,
            request_id: sides.request_id.clone(),
        });
    if let Some((deadline, rx)) = prepared_decode {
        let race = encode_race.as_mut().ok_or_else(|| {
            error::internal_error("prepared_input", "missing prepared encoder dispatch")
        })?;
        let stream = match await_prepared_prefill(prefill_dispatch, race, deadline).await {
            Err(refused) => {
                let mut response = encode_refusal();
                response.extensions_mut().insert(refused);
                return Err(response);
            }
            Ok(Err(error)) => {
                tell_sampled_prefill_failure(&prefill_guard, &error);
                record_silence_outcome(workers, ledger, &error);
                return Err(pd_side_error(
                    PdSide::Prefill,
                    sides.prefill_label,
                    &error,
                    workers,
                ));
            }
            Ok(Ok(stream)) => stream,
        };
        // A local layout error precedes the decode RPC and cannot be its breaker sample.
        deadline
            .attach(rx, &mut decode_request)
            .await
            .map_err(|s| s.to_http_error("prepared_input", s.message().to_owned()))?;
        prefill_dispatch = Box::pin(std::future::ready(Ok(stream)));
    }
    let decode_shm = ShmCleanupGuard::track_current(&decode_request);
    let decode_dispatch: SideDispatch = Box::pin(async move {
        if let Some(key) = reuse_key {
            // Bound the optimization, not just inference. Stale capability
            // metadata or a legacy worker must not deadlock the PD rendezvous.
            if let Ok(Ok(Some(identity))) =
                tokio::time::timeout(SGLANG_MEDIA_IDENTITY_TIMEOUT, identity_rx).await
            {
                if let ProtoGenerateRequest::Sglang(req) = &mut decode_request {
                    if media_contract::validate(&identity, req, &key) {
                        req.media_identity = Some(Box::new(identity));
                    }
                }
            }
        }
        let count = decode_count.unwrap_or_default();
        let sent = decode_client.generate_with_cache_session(decode_request, None, count);
        cool_down_stream(decode_shm.guard(sent).await, decode_cooled.as_ref())
    });

    let handoff_to = bound.as_ref().and(prefill_worker);
    match dispatch_pd_sides(
        prefill_dispatch,
        decode_dispatch,
        handoff_to,
        encode_race,
        prefill_ticket.as_mut(),
    )
    .await
    {
        PdDispatchOutcome::Both(prefill_result, decode_result) => {
            parallel_sides_answered(
                &sides,
                prefill_result,
                decode_result,
                PrefillWait { bound, encode },
                prefill_ticket,
                prefill_guard,
                PdTiming {
                    prefill_start,
                    decode_sent: prefill_start,
                    runtime,
                },
            )
            .await
        }
        PdDispatchOutcome::FailedFirst {
            side,
            error,
            partner,
        } => {
            if side == PdSide::Prefill {
                tell_sampled_prefill_failure(&prefill_guard, &error);
            }
            Err(parallel_side_failed_first(&sides, side, &error, partner))
        }
    }
}

async fn relay_prefill_layout(
    first: impl Future<Output = Option<Result<ProtoGenerateResponse, tonic::Status>>>,
    mut tx: oneshot::Sender<Vec<u8>>,
) -> Result<(), tonic::Status> {
    // A silence verdict can retire this read after the foreground timer is gone.
    let item = tokio::select! {
        () = tx.closed() => return Err(tonic::Status::cancelled(PREPARED_LAYOUT_EXPORT_FAILED)),
        item = first => item,
    };
    let input = match item {
        Some(Ok(response)) => response.into_prepared_layout(),
        Some(Err(error)) => return Err(error),
        None => None,
    }
    .ok_or_else(|| tonic::Status::data_loss("P did not export prepared input"))?;
    let _ = tx.send(input);
    Ok(())
}

pub(crate) async fn attach_decode_layout(
    deadline: tokio::time::Instant,
    rx: oneshot::Receiver<Vec<u8>>,
    decode: &mut ProtoGenerateRequest,
) -> Result<(), tonic::Status> {
    let bytes = tokio::time::timeout_at(deadline, rx)
        .await
        .map_err(|_| tonic::Status::deadline_exceeded("prepared layout expired"))?
        .map_err(|_| tonic::Status::cancelled(PREPARED_LAYOUT_EXPORT_FAILED))?;
    decode.attach_prepared_layout(bytes, deadline)
}

fn sglang_media_reuse_key(req: &ProtoGenerateRequest, workers: &WorkerSelection) -> Option<String> {
    let ProtoGenerateRequest::Sglang(req) = req else {
        return None;
    };
    if !req.prepared_control.is_empty() || !media_contract::reusable_request(req) {
        return None;
    }
    let prefill = workers.prefill_worker()?;
    let decode = workers.decode_worker()?;
    let key = prefill.metadata().spec.labels.get(media_contract::LABEL)?;
    (!key.is_empty() && decode.metadata().spec.labels.get(media_contract::LABEL) == Some(key))
        .then(|| key.clone())
}

fn parallel_pd_requests(
    proto_request: ProtoGenerateRequest,
    workers: &WorkerSelection,
) -> (ProtoGenerateRequest, ProtoGenerateRequest) {
    // TokenSpeed decode still needs multimodal metadata to pad placeholders and compute MRoPE; drop
    // raw pixels and encode rooms, keep per-item metadata.
    let mut prefill_request = proto_request;
    let mut decode_request = prefill_request.clone_without_mm_pixels_or_prepared_prompt();
    decode_request.clear_encode_bootstrap_info();
    // A decode engine takes the prompt from its prefill and reads from no peer.
    decode_request.set_peer_source(None);
    if let Some(rank) = workers.prefill_worker().and_then(|w| w.dp_rank()) {
        prefill_request.set_data_parallel_rank(rank as i32);
    }
    if let Some(rank) = workers.decode_worker().and_then(|w| w.dp_rank()) {
        decode_request.set_data_parallel_rank(rank as i32);
    }
    (prefill_request, decode_request)
}

async fn parallel_sides_answered(
    sides: &PdSides<'_>,
    prefill_result: StreamResult,
    decode_result: StreamResult,
    wait: PrefillWait,
    mut prefill_ticket: Option<PrefillTicket>,
    prefill_guard: PrefillLoadGuard,
    pd_timing: PdTiming,
) -> Result<ExecutionResult, Response> {
    if let (Ok(stream), Some(ticket)) = (&prefill_result, prefill_ticket.as_mut()) {
        if let Some(response) = stream.ahead_response() {
            ticket.first_response_at(
                u64::from(response.cached_tokens()),
                response.is_output(),
                liveness::now_ms(),
            );
        }
    }
    let workers = sides.workers;
    record_pd_dispatch_outcomes(workers, sides.ledger, &prefill_result, &decode_result);
    let plain_decode_bound = wait
        .bound
        .as_ref()
        .filter(|_| !sides.streaming)
        .map(|bound| bound.partner_bound);

    let prefill_silence = prefill_result.as_ref().is_err_and(|e| {
        is_prefill_silence(e) || is_decode_silence(e) || is_encode_dispatch_failure(e)
    });
    let sampled_apart = match &prefill_result {
        Err(e) => tell_sampled_prefill_failure(&prefill_guard, e),
        Ok(_) => true,
    };
    let prefill = prefill_result
        .map_err(|e| pd_side_error(PdSide::Prefill, sides.prefill_label, &e, workers));
    let decode =
        decode_result.map_err(|e| pd_side_error(PdSide::Decode, sides.decode_label, &e, workers));
    let (prefill_stream, mut decode_stream) = match (prefill, decode) {
        (Ok(prefill), Ok(decode)) => (prefill, decode),
        // A prefill given up on for a verdict may yet start the handoff into the decode's room, so
        // the decode's abort is deferred until its first item (30 s at most).
        (Err(response), Ok(decode)) if prefill_silence => {
            drop(decode.defer_abort_until_first_item());
            return Err(response);
        }
        // The dispatch hands on its first failure alone, so no request reaches this arm; it keeps
        // the rule for a join that hands on both.
        (Err(response), Err(decode)) => {
            return Err(both_sides_failed(response, decode, sampled_apart));
        }
        (Err(response), Ok(_)) | (Ok(_), Err(response)) => return Err(response),
    };

    let prefill_worker = workers.prefill_worker();
    let mut prefill_stream = match prefill_worker {
        Some(worker) => {
            prefill_stream.tracked_prefill_side_booked(Arc::clone(worker), prefill_ticket)
        }
        None => prefill_stream,
    };
    match first_prefill_response_within(
        &mut prefill_stream,
        wait,
        prefill_worker,
        workers
            .decode_worker()
            .map(|decode| (decode, &mut decode_stream)),
        sides.prefill_label,
        &sides.request_id,
        sides.prompt_tokens,
    )
    .await
    {
        Err(e) => {
            // The decode's abort waits for its first response (30 s at most): a handoff the silent
            // prefill may yet start must not be torn down mid-write.
            drop(prefill_stream);
            drop(decode_stream.defer_abort_until_first_item());
            record_silence_outcome(workers, sides.ledger, &e);
            tell_sampled_prefill_failure(&prefill_guard, &e);
            return Err(pd_side_error(
                PdSide::Prefill,
                sides.prefill_label,
                &e,
                workers,
            ));
        }
        // A side whose first item is a failure is charged once, where its reader meets it; a stream
        // that ended with nothing on it is no success either.
        Ok(FirstItem::Response) => {
            workers.record_outcome_prefill(sides.ledger, 200);
            prefill_guard.end().report(200, || true);
        }
        Ok(FirstItem::Failure | FirstItem::End) => {}
    }

    // The decode side's abort is deferred until its first response: tearing it down mid KV handoff
    // can crash or leak on the engine.
    let decode_stream = match plain_decode_bound {
        Some(bound) => decode_stream.defer_abort_within(bound),
        None => decode_stream.defer_abort_until_first_item(),
    };

    Ok(ExecutionResult::PrefillDecode {
        prefill: prefill_stream,
        decode: Box::new(decode_stream),
        prefill_guards: vec![Some(prefill_guard)],
        pd_timing,
        prefill_input_logprobs: None,
    })
}

fn parallel_side_failed_first(
    sides: &PdSides<'_>,
    side: PdSide,
    error: &tonic::Status,
    partner: SideDispatch,
) -> Response {
    let workers = sides.workers;
    let status = error.breaker_status();
    // Only the side that answered is recorded: `retire_pd_side` records the abandoned one when it
    // answers, and a prefill partner behind an encode watch records nothing.
    let (label, partner_label, partner_worker) = match side {
        PdSide::Prefill => {
            record_silence_outcome(workers, sides.ledger, error);
            (
                sides.prefill_label,
                sides.decode_label,
                workers.decode_worker(),
            )
        }
        PdSide::Decode => {
            if let Some(status) = status {
                workers.record_outcome_decode(sides.ledger, status);
            }
            (
                sides.decode_label,
                sides.prefill_label,
                // A retired wait would hold the request's encode watch past
                // the request: a prefill side behind one is dropped instead.
                workers.prefill_worker().filter(|_| !sides.awaits_encode),
            )
        }
    };
    if let Some(worker) = partner_worker {
        let retirement = if is_prefill_silence(error)
            || is_decode_silence(error)
            || is_encode_dispatch_failure(error)
        {
            Retirement::PartnerSilent
        } else {
            Retirement::PartnerFailed(sides.ledger.charges().clone())
        };
        retire_pd_side(
            side.partner(),
            partner_label,
            Arc::clone(worker),
            partner,
            retirement,
        );
    }
    pd_side_error(side, label, error, workers)
}

async fn dispatch_pd_sides(
    mut prefill: SideDispatch,
    mut decode: SideDispatch,
    handoff_to: Option<&Arc<dyn Worker>>,
    mut encode: Option<EncodeRace>,
    mut prefill_ticket: Option<&mut PrefillTicket>,
) -> PdDispatchOutcome {
    /// The `select!` handlers may only classify; moving a still-pending side out happens after the
    /// macro's borrows end.
    enum DispatchStep {
        Prefill(StreamResult),
        Decode(StreamResult),
        Alone(PdSide, tonic::Status),
        Witnessed(bool),
        EncodeFailed(EncodeDispatchFailure),
    }

    // At most one is `Some` at the loop's top: the second answer returns, which also keeps both
    // `select!` branches from being disabled at once.
    let mut prefill_result: Option<StreamResult> = None;
    let mut decode_result: Option<StreamResult> = None;
    let mut watching = handoff_to.is_some();

    loop {
        let witnessing = watching && prefill_result.is_none() && decode_result.is_some();
        // Biased: a decode answer landing in the wakeup of the prefill side's deadline is credited
        // before the side is judged.
        let step = tokio::select! {
            biased;
            failure = encode_dispatch_failed(encode.as_mut().map(|race| &mut race.watch)),
                if encode.is_some() => DispatchStep::EncodeFailed(failure),
            handed_off = decode_handed_off(decode_result.as_mut().and_then(|r| r.as_mut().ok())),
                if witnessing => DispatchStep::Witnessed(handed_off),
            result = &mut decode, if decode_result.is_none() => match result {
                Err(error) if prefill_result.is_none() => DispatchStep::Alone(PdSide::Decode, error),
                result => DispatchStep::Decode(result),
            },
            result = &mut prefill, if prefill_result.is_none() => match result {
                Err(error) if decode_result.is_none() => DispatchStep::Alone(PdSide::Prefill, error),
                result => DispatchStep::Prefill(result),
            },
            error = prefill_failed_ahead(
                prefill_result.as_mut().and_then(|r| r.as_mut().ok()),
                prefill_ticket.as_deref_mut(),
            ),
                if matches!(prefill_result, Some(Ok(_))) =>
                    DispatchStep::Alone(PdSide::Prefill, error),
        };

        match step {
            DispatchStep::EncodeFailed(failure) => {
                let Some(race) = encode.take() else {
                    continue;
                };
                let error = race.verdict(&failure);
                match prefill_result.take() {
                    Some(_answered) => {}
                    None => retire_pd_side(
                        PdSide::Prefill,
                        race.connection,
                        Arc::clone(&race.worker),
                        prefill,
                        Retirement::Silent,
                    ),
                }
                return match decode_result.take() {
                    Some(decode_answer) => PdDispatchOutcome::Both(Err(error), decode_answer),
                    None => PdDispatchOutcome::FailedFirst {
                        side: PdSide::Prefill,
                        error,
                        partner: decode,
                    },
                };
            }
            DispatchStep::Witnessed(handed_off) => {
                watching = false;
                if let Some(worker) = handoff_to.filter(|_| handed_off) {
                    worker.note_prefill_handoff();
                }
            }
            DispatchStep::Alone(side, error) => {
                // An encoder failure that triggered `notify_forget` may still be in flight; a short
                // grace lets its typed status win over the cascading abort.
                let prefer_encode = side == PdSide::Prefill
                    || (side == PdSide::Decode && is_prepared_layout_export_cancelled(&error));
                if prefer_encode {
                    if let Some(mut race) = encode.take() {
                        if let Some(verdict) = race.failed_verdict().await {
                            if side == PdSide::Decode {
                                if prefill_result.take().is_none() {
                                    retire_pd_side(
                                        PdSide::Prefill,
                                        race.connection,
                                        Arc::clone(&race.worker),
                                        prefill,
                                        Retirement::Silent,
                                    );
                                }
                                return PdDispatchOutcome::FailedFirst {
                                    side: PdSide::Prefill,
                                    error: verdict,
                                    partner: Box::pin(std::future::ready(Err(error))),
                                };
                            }
                            drop(prefill_result.take());
                            return PdDispatchOutcome::FailedFirst {
                                side: PdSide::Prefill,
                                error: verdict,
                                partner: decode,
                            };
                        }
                    }
                }
                let partner = match side {
                    PdSide::Prefill => decode,
                    PdSide::Decode => prefill,
                };
                return PdDispatchOutcome::FailedFirst {
                    side,
                    error,
                    partner,
                };
            }
            DispatchStep::Prefill(mut result) => match decode_result.take() {
                Some(decode) => {
                    if result.is_err() {
                        if let Some(mut race) = encode.take() {
                            if let Some(verdict) = race.failed_verdict().await {
                                result = Err(verdict);
                            }
                        }
                    }
                    return PdDispatchOutcome::Both(result, decode);
                }
                None => prefill_result = Some(result),
            },
            DispatchStep::Decode(result) => match prefill_result.take() {
                Some(prefill_answer) => {
                    if result
                        .as_ref()
                        .is_err_and(is_prepared_layout_export_cancelled)
                    {
                        if let Some(mut race) = encode.take() {
                            if let Some(verdict) = race.failed_verdict().await {
                                drop(prefill_answer);
                                return PdDispatchOutcome::FailedFirst {
                                    side: PdSide::Prefill,
                                    error: verdict,
                                    partner: Box::pin(std::future::ready(result)),
                                };
                            }
                        }
                    }
                    return PdDispatchOutcome::Both(prefill_answer, result);
                }
                None => decode_result = Some(result),
            },
        }
    }
}

async fn prefill_failed_ahead(
    prefill: Option<&mut ProtoStream>,
    ticket: Option<&mut PrefillTicket>,
) -> tonic::Status {
    if let Some(prefill) = prefill {
        if let Some(status) = prefill.first_failure_ahead().await {
            return status;
        }
        if let (Some(response), Some(ticket)) = (prefill.ahead_response(), ticket) {
            ticket.first_response_at(
                u64::from(response.cached_tokens()),
                response.is_output(),
                liveness::now_ms(),
            );
        }
    }
    std::future::pending().await
}

async fn decode_handed_off(decode: Option<&mut ProtoStream>) -> bool {
    match decode {
        Some(decode) => {
            matches!(decode.first_item_ahead().await, Some(Ok(response)) if response.is_output())
        }
        None => std::future::pending().await,
    }
}

fn pd_side_error(
    side: PdSide,
    connection: &'static str,
    error: &tonic::Status,
    workers: &WorkerSelection,
) -> Response {
    if side == PdSide::Prefill && is_encode_dispatch_failure(error) {
        return encode_dispatch_failure_response_for(error);
    }
    if side == PdSide::Prefill && is_prefill_silence(error) {
        if let Some(prefill) = workers.prefill_worker() {
            return prefill_silence_response(error, prefill);
        }
    }
    if side == PdSide::Prefill && is_decode_silence(error) {
        if let Some(decode) = workers.decode_worker() {
            let mut response = decode_silence_response(error, decode);
            owe_decode_end(&mut response, workers, || error.end_status());
            return response;
        }
    }
    UpstreamClass::account_dispatch_failure(side.name(), connection, error);
    account_pd_side_failure(side.name(), error);
    let worker = match side {
        PdSide::Prefill => workers.prefill_worker(),
        PdSide::Decode => workers.decode_worker(),
    };
    let mut response = pd_start_failure_response(side, worker, error, "execute_parallel_pd");
    if side == PdSide::Decode {
        owe_decode_end(&mut response, workers, || error.end_status());
    }
    response
}

pub(crate) fn pd_start_failure_response(
    side: PdSide,
    worker: Option<&Arc<dyn Worker>>,
    error: &tonic::Status,
    function: &'static str,
) -> Response {
    let mut response = start_failure_response(
        error,
        function,
        side.description(SidePhase::Start),
        side.code(SidePhase::Start),
    );
    if is_definitive_failure(&response) {
        if let Some(worker) = worker {
            mark_failed_side(&mut response, worker.as_ref());
        }
    }
    response
}

#[derive(Clone, Debug)]
pub(crate) enum Retirement {
    PartnerFailed(Charges),
    PartnerSilent,
    Silent,
    HandoffSilent,
}

impl Retirement {
    fn cause(&self) -> &'static str {
        match self {
            Self::PartnerFailed(_) => "its partner failed",
            Self::PartnerSilent => "its partner fell silent",
            Self::Silent => "its silence bound passed",
            Self::HandoffSilent => "its first-token bound passed during the handoff",
        }
    }

    fn defer_abort(&self) -> bool {
        matches!(self, Self::PartnerSilent | Self::HandoffSilent)
    }

    fn charges(&self) -> Option<&Charges> {
        match self {
            Self::PartnerFailed(charges) => Some(charges),
            Self::PartnerSilent | Self::Silent | Self::HandoffSilent => None,
        }
    }
}

pub(crate) const RETIRE_DISPATCH_MAX_WAIT: Duration = Duration::from_secs(30);
tokio::task_local! { static RETIRE_DEADLINE: tokio::time::Instant; }

/// Dropping the abandoned side's stream as soon as it arrives is the only thing that releases its
/// engine-side room early; stalled dispatches cancel after [`RETIRE_DISPATCH_MAX_WAIT`].
#[expect(
    clippy::disallowed_methods,
    reason = "the abandoned PD side is retired off the request path and bounded by RETIRE_DISPATCH_MAX_WAIT"
)]
pub(crate) fn retire_pd_side(
    side: PdSide,
    connection: &'static str,
    worker: Arc<dyn Worker>,
    dispatch: SideDispatch,
    retirement: Retirement,
) {
    let now = tokio::time::Instant::now();
    let d = RETIRE_DEADLINE.try_with(|d| *d);
    let deadline = d.unwrap_or(now + RETIRE_DISPATCH_MAX_WAIT);
    let rem = deadline.saturating_duration_since(now);
    tokio::spawn(RETIRE_DEADLINE.scope(deadline, async move {
        let Ok(result) = tokio::time::timeout_at(deadline, dispatch).await else {
            warn!(
                side = side.name(),
                worker = worker.redacted_url(),
                cause = retirement.cause(),
                bound_ms = u64::try_from(rem.as_millis()).unwrap_or(u64::MAX),
                "Abandoned PD side dispatch did not settle within its retirement bound; cancelling"
            );
            return;
        };
        if let (Some(charges), Some(status)) = (
            retirement.charges(),
            result.breaker_status().filter(|_| result.is_err()),
        ) {
            charges.record_outcome(worker.as_ref(), status);
        }
        let cause = retirement.cause();
        match result {
            Ok(stream) => {
                debug!(
                    side = side.name(),
                    worker = worker.redacted_url(),
                    cause,
                    "Aborting the room of an abandoned PD side"
                );
                if retirement.defer_abort() {
                    drop(stream.defer_abort_until_first_item());
                } else {
                    drop(stream);
                }
            }
            Err(error) if retirement.charges().is_some() => {
                UpstreamClass::account_dispatch_failure(side.name(), connection, &error);
                error!(
                    function = "retire_pd_side",
                    side = side.name(),
                    worker = worker.redacted_url(),
                    cause,
                    error = %LogStatus(&error),
                    "Abandoned PD side failed after its request had given up on it"
                );
                debug!(side = side.name(), error = %error, "Worker failure text");
            }
            Err(error) => {
                debug!(
                    side = side.name(),
                    worker = worker.redacted_url(),
                    cause,
                    error = %error,
                    "Abandoned PD side failed late; its request had charged what it gave up on"
                );
            }
        }
    }));
}

/// Tells a prefill side's silence verdict from an engine's own `DEADLINE_EXCEEDED`.
const PREFILL_SILENCE_MESSAGE: &str = "prefill side produced nothing within";

const DECODE_SILENCE_MESSAGE: &str = "decode worker produced nothing within";

#[derive(Clone, Debug)]
pub(crate) struct PrefillBound {
    prepared: Option<PreparedDeadline>,
    dispatched: Instant,
    deadline: Instant,
    bound: Duration,
    /// Reprieve window once `deadline` has passed: equal to `bound` for a plain side, and to the
    /// worker's ordinary prefill reprieve window ([`liveness::prefill_side_reprieve_bound`]) for a
    /// side behind encode workers so unrelated plain answers do not renew behind-encode grace.
    reprieve_bound: Duration,
    /// Silence a stalled decode partner is judged by ([`stalled_decode_partner`]): a decode side's
    /// bound for the prompt, counting prefill time once where `bound` counts it twice.
    partner_bound: Duration,
    backlog: Arc<OnceLock<Duration>>,
}

impl PrefillBound {
    pub(crate) fn at(
        worker: &Arc<dyn Worker>,
        prompt_tokens: u64,
        dispatched: Instant,
    ) -> Option<Self> {
        let bound = liveness::prefill_side_bound(worker, prompt_tokens)?;
        Self::on(worker, prompt_tokens, bound, bound, dispatched)
    }

    #[cfg(test)]
    pub(crate) fn behind_encode(
        worker: &Arc<dyn Worker>,
        prompt_tokens: u64,
        dispatched: Instant,
    ) -> Option<Self> {
        Self::behind_encoders(worker, std::iter::empty(), prompt_tokens, dispatched)
    }

    /// [`Self::at`] for a side awaiting encode workers (see
    /// [`liveness::prefill_side_bound_behind_encoders`]). A stalled decode partner is read only
    /// once the side's bound has passed; past that initial bound,
    /// [`liveness::prefill_side_reprieve_within`] grants only the worker's ordinary reprieve
    /// window, so unrelated plain answers cannot renew the behind-encode grace.
    pub(crate) fn behind_encoders<'a>(
        worker: &Arc<dyn Worker>,
        encoders: impl IntoIterator<Item = &'a Arc<dyn Worker>>,
        prompt_tokens: u64,
        dispatched: Instant,
    ) -> Option<Self> {
        let bound = liveness::prefill_side_bound_behind_encoders(worker, encoders, prompt_tokens)?;
        let reprieve_bound = liveness::prefill_side_reprieve_bound(worker, prompt_tokens)?;
        Self::on(worker, prompt_tokens, bound, reprieve_bound, dispatched)
    }

    fn on(
        worker: &Arc<dyn Worker>,
        prompt_tokens: u64,
        bound: Duration,
        reprieve_bound: Duration,
        dispatched: Instant,
    ) -> Option<Self> {
        let partner_bound = liveness::decode_side_bound(worker, prompt_tokens)?;
        Self::of(bound, dispatched).map(|bound| Self {
            reprieve_bound,
            partner_bound,
            ..bound
        })
    }

    /// A bound past the clock's range never expires: `None`, and the side stays unbounded.
    fn of(bound: Duration, dispatched: Instant) -> Option<Self> {
        let deadline = dispatched.checked_add(bound)?;
        Some(Self {
            prepared: None,
            dispatched,
            deadline,
            bound,
            reprieve_bound: bound,
            partner_bound: bound,
            backlog: Arc::default(),
        })
    }
}

pub(crate) struct PrefillWait {
    pub(crate) bound: Option<PrefillBound>,
    pub(crate) encode: Option<EncodeWatch>,
}

#[derive(Clone, Copy, Debug)]
struct PrefillSilence {
    bound: Duration,
    waited: Duration,
    silent: Option<Duration>,
    window: Duration,
}

fn prefill_side_silent(
    worker: &Arc<dyn Worker>,
    connection: &'static str,
    request_id: &str,
    prompt_tokens: u64,
    silence: PrefillSilence,
    phase: &'static str,
) -> tonic::Status {
    let millis = |span: Duration| u64::try_from(span.as_millis()).unwrap_or(u64::MAX);
    let ago = |ago: Option<Duration>| {
        ago.map_or_else(|| "never".to_string(), |ago| format!("{ago:.1?} ago"))
    };
    let worker_last_answer = ago(worker.prefill_answered_ago());
    let worker_last_handoff = ago(worker.prefill_handed_off_ago());
    warn!(
        request_id = %request_id,
        worker = worker.redacted_url(),
        worker_type = metrics_labels::WORKER_PREFILL,
        phase,
        prompt_tokens,
        bound_ms = millis(silence.bound),
        waited_ms = millis(silence.waited),
        worker_silent_ms = silence.silent.map(millis),
        window_ms = millis(silence.window),
        worker_last_answer = %worker_last_answer,
        worker_last_handoff = %worker_last_handoff,
        "PD prefill side produced nothing past its silence bound, and its worker answered no other side for its silence window; giving up on it"
    );
    Metrics::record_worker_error(
        metrics_labels::WORKER_PREFILL,
        connection,
        metrics_labels::ERROR_TIMEOUT,
    );
    let PrefillSilence {
        bound,
        waited,
        silent,
        window,
    } = silence;
    let worker_silent = match silent {
        Some(silent) => {
            format!("its worker answered nothing for {silent:.1?} of a {window:.1?} window")
        }
        None => format!("its worker never answered (a {window:.1?} window)"),
    };
    tonic::Status::deadline_exceeded(format!(
        "{PREFILL_SILENCE_MESSAGE} {waited:.1?} of its dispatch ({phase}, bound {bound:.1?}): {worker_silent}"
    ))
}

pub(crate) fn is_prefill_silence(status: &tonic::Status) -> bool {
    status.code() == tonic::Code::DeadlineExceeded
        && status.message().starts_with(PREFILL_SILENCE_MESSAGE)
}

const ENCODE_DISPATCH_FAILED_MESSAGE: &str = "the request's encode dispatch failed";

const ENCODE_VERDICT_METADATA_KEY: &str = "x-smg-encode-verdict";

fn is_client_media_encode_status(status: &tonic::Status) -> bool {
    if status.media_fault().is_some() {
        return true;
    }
    !is_transport_failure(status)
        && !is_receive_bound_refusal(status)
        && status.http_status() == http::StatusCode::BAD_REQUEST
}

fn encode_verdict(mut status: tonic::Status) -> tonic::Status {
    status.metadata_mut().insert(
        ENCODE_VERDICT_METADATA_KEY,
        tonic::metadata::MetadataValue::from_static("1"),
    );
    status
}

fn encode_failure_verdict(
    worker: &Arc<dyn Worker>,
    request_id: &str,
    failure: &EncodeDispatchFailure,
    phase: &'static str,
) -> tonic::Status {
    warn!(
        request_id = %request_id,
        worker = worker.redacted_url(),
        worker_type = metrics_labels::WORKER_PREFILL,
        phase,
        error = %failure.logged(),
        "PD prefill side given up on: the request's encode dispatch failed, so its embedding is not coming"
    );
    if let EncodeDispatchFailure::Status(status) = failure {
        if is_client_media_encode_status(status) || smg_grpc_client::is_request_timeout(status) {
            return encode_verdict((**status).clone());
        }
    }
    tonic::Status::failed_precondition(format!(
        "{ENCODE_DISPATCH_FAILED_MESSAGE} ({phase}): {failure}"
    ))
}

pub(crate) fn is_encode_dispatch_failure(status: &tonic::Status) -> bool {
    status.metadata().contains_key(ENCODE_VERDICT_METADATA_KEY)
        || (status.code() == tonic::Code::FailedPrecondition
            && status.message().starts_with(ENCODE_DISPATCH_FAILED_MESSAGE))
}

fn encode_dispatch_failure_response_for(status: &tonic::Status) -> Response {
    if status.metadata().contains_key(ENCODE_VERDICT_METADATA_KEY) {
        let mut response = if let Some(fault) = status.media_fault() {
            status.to_http_error(status.media_code().as_str(), status.media_message(fault))
        } else if status.code() == tonic::Code::DeadlineExceeded {
            status.to_http_error("prepared_input", status.message().to_owned())
        } else {
            status.to_http_error("invalid_request", status.client_message().to_string())
        };
        mark_non_retryable(&mut response);
        return response;
    }
    encode_dispatch_failure_response()
}

pub(crate) fn encode_dispatch_failure_response() -> Response {
    let mut response = encode_refusal();
    mark_non_retryable(&mut response);
    response
}

fn encode_refusal() -> Response {
    error::bad_gateway(
        "encode_dispatch_failed",
        "Encode dispatch failed: the request's encode dispatch was not taken, so its embedding is not coming; the request can be retried",
    )
}

/// `None` without a partner: the sequential shape sends the decode after the prefill answered, so a
/// silent prefill there is its own.
fn stalled_decode_partner(
    partner: Option<&Arc<dyn Worker>>,
    bound: Duration,
) -> Option<(Arc<dyn Worker>, Duration)> {
    let decode = partner?;
    let silence = decode
        .output_silence()
        .filter(|silence| *silence >= bound)?;
    Some((Arc::clone(decode), silence))
}

fn decode_partner_silent(
    prefill: &Arc<dyn Worker>,
    decode: &Arc<dyn Worker>,
    connection: &'static str,
    request_id: &str,
    bound: Duration,
    silence: Duration,
    phase: &'static str,
) -> tonic::Status {
    warn!(
        request_id = %request_id,
        worker = decode.redacted_url(),
        worker_type = metrics_labels::WORKER_DECODE,
        prefill_worker = prefill.redacted_url(),
        phase,
        bound_ms = u64::try_from(bound.as_millis()).unwrap_or(u64::MAX),
        decode_silence_ms = u64::try_from(silence.as_millis()).unwrap_or(u64::MAX),
        "PD decode worker has produced nothing for the silence bound on the streams it was serving, and the prefill side waits on it; giving up on the pair and charging the decode worker"
    );
    Metrics::record_worker_error(
        metrics_labels::WORKER_DECODE,
        connection,
        metrics_labels::ERROR_TIMEOUT,
    );
    tonic::Status::deadline_exceeded(format!(
        "{DECODE_SILENCE_MESSAGE} {bound:.1?} of the prefill side's dispatch ({phase}): the prefill \
         side waited on it (decode silent for {silence:.1?})"
    ))
}

fn is_decode_silence(status: &tonic::Status) -> bool {
    status.code() == tonic::Code::DeadlineExceeded
        && status.message().starts_with(DECODE_SILENCE_MESSAGE)
}

pub(crate) fn decode_silence_response(
    status: &tonic::Status,
    decode: &Arc<dyn Worker>,
) -> Response {
    let mut response = PdSide::Decode.answer(
        SidePhase::Silent,
        http::StatusCode::GATEWAY_TIMEOUT,
        status.message(),
    );
    mark_failed_side(&mut response, decode.as_ref());
    response
}

fn record_pd_dispatch_outcomes(
    workers: &WorkerSelection,
    ledger: &AttemptLedger,
    prefill_result: &StreamResult,
    decode_result: &StreamResult,
) {
    match prefill_result {
        // The encode's failure, not the sides': the prefill worker never
        // got to answer, and its partner is retired uncharged.
        Err(e) if is_encode_dispatch_failure(e) => {}
        Err(e) if is_decode_silence(e) => record_silence_outcome(workers, ledger, e),
        _ => workers.record_prefill_decode_outcomes(
            ledger,
            prefill_result
                .breaker_status()
                .filter(|_| prefill_result.is_err()),
            decode_result
                .breaker_status()
                .filter(|_| decode_result.is_err()),
        ),
    }
}

fn record_silence_outcome(
    workers: &WorkerSelection,
    ledger: &AttemptLedger,
    error: &tonic::Status,
) {
    if is_encode_dispatch_failure(error) {
        return;
    }
    if let Some(status) = error.breaker_status() {
        if is_decode_silence(error) {
            workers.record_outcome_decode(ledger, status);
        } else {
            workers.record_outcome_prefill(ledger, status);
        }
    }
}

pub(crate) fn prefill_silence_response(
    status: &tonic::Status,
    prefill: &Arc<dyn Worker>,
) -> Response {
    let mut response = PdSide::Prefill.answer(
        SidePhase::Silent,
        http::StatusCode::GATEWAY_TIMEOUT,
        status.message(),
    );
    mark_failed_side(&mut response, prefill.as_ref());
    response
}

const LATE_POLL_TOLERANCE: Duration = Duration::from_millis(250);

/// `None` when the timer was polled on time or the wait has spent its one `bound` of void rounds:
/// the round is judged.
pub(crate) fn void_round(
    deadline: Instant,
    bound: Duration,
    voided: &mut Duration,
    worker: &Arc<dyn Worker>,
    request_id: &str,
) -> Option<Instant> {
    let now = Instant::now();
    let late = now.saturating_duration_since(deadline);
    if late <= LATE_POLL_TOLERANCE {
        return None;
    }
    let more = late.min(bound.saturating_sub(*voided));
    if more.is_zero() {
        return None;
    }
    *voided += more;
    debug!(
        request_id = %request_id,
        worker = worker.redacted_url(),
        late_ms = u64::try_from(late.as_millis()).unwrap_or(u64::MAX),
        "a silence round is void: its timer was polled late"
    );
    Some(now + more)
}

fn judge_prefill_side(
    worker: &Arc<dyn Worker>,
    partner: Option<&Arc<dyn Worker>>,
    bound: &PrefillBound,
    connection: &'static str,
    request_id: &str,
    prompt_tokens: u64,
    phase: &'static str,
) -> Result<Duration, tonic::Status> {
    let waited = bound.dispatched.elapsed();
    let standing = liveness::prefill_side_reprieve_within(
        worker,
        bound.bound,
        bound.reprieve_bound,
        waited,
        &bound.backlog,
    );
    if standing.past_bound() {
        if let Some((decode, silence)) = stalled_decode_partner(partner, bound.partner_bound) {
            return Err(decode_partner_silent(
                worker,
                &decode,
                connection,
                request_id,
                bound.partner_bound,
                silence,
                phase,
            ));
        }
    }
    match standing {
        SideReprieve::WithinBound(more) | SideReprieve::FirstAnswerDue(more) => Ok(more),
        SideReprieve::Silent { silent, window } => Err(prefill_side_silent(
            worker,
            connection,
            request_id,
            prompt_tokens,
            PrefillSilence {
                bound: bound.bound,
                waited,
                silent,
                window,
            },
            phase,
        )),
    }
}

pub(crate) async fn dispatch_prefill_within(
    wait: PrefillWait,
    mut dispatch: SideDispatch,
    worker: Option<Arc<dyn Worker>>,
    partner: Option<Arc<dyn Worker>>,
    connection: &'static str,
    request_id: String,
    prompt_tokens: u64,
) -> StreamResult {
    let PrefillWait { bound, mut encode } = wait;
    let (Some(bound), Some(worker)) = (bound, worker) else {
        tokio::select! {
            biased;
            _ = encode_dispatch_failed(encode.as_mut()) => drop(encode),
            result = &mut dispatch => return result,
        }
        return dispatch.await;
    };
    let mut deadline = bound.deadline;
    let mut voided = Duration::ZERO;
    loop {
        let timed = tokio::select! {
            biased;
            _ = encode_dispatch_failed(encode.as_mut()) => None,
            timed = tokio::time::timeout_at(deadline.into(), &mut dispatch) => Some(timed),
        };
        let Some(timed) = timed else {
            // A silence verdict here would charge the worker with the embedding that is not coming.
            // The watch goes first: a retired call holding it keeps the other encode sends alive.
            drop(encode);
            return dispatch.await;
        };
        if let Ok(result) = timed {
            return result;
        }
        // Judging silence records a worker error and retires the RPC. Check the layout first.
        if let Some(limits) = bound.prepared.filter(|p| prepared_budget_spent(p.layout)) {
            return Err(encode_verdict(limits.expired()));
        }
        if let Some(later) = void_round(deadline, bound.bound, &mut voided, &worker, &request_id) {
            deadline = later;
            continue;
        }
        match judge_prefill_side(
            &worker,
            partner.as_ref(),
            &bound,
            connection,
            &request_id,
            prompt_tokens,
            "dispatch",
        ) {
            Ok(more) => deadline = Instant::now() + more,
            Err(verdict) => {
                retire_pd_side(
                    PdSide::Prefill,
                    connection,
                    Arc::clone(&worker),
                    dispatch,
                    Retirement::Silent,
                );
                return Err(verdict);
            }
        }
    }
}

pub(crate) async fn first_prefill_response_within(
    stream: &mut ProtoStream,
    wait: PrefillWait,
    worker: Option<&Arc<dyn Worker>>,
    partner: Option<(&Arc<dyn Worker>, &mut ProtoStream)>,
    connection: &'static str,
    request_id: &str,
    prompt_tokens: u64,
) -> Result<FirstItem, tonic::Status> {
    let Some(worker) = worker else {
        return Ok(FirstItem::Response);
    };
    let PrefillWait { bound, mut encode } = wait;
    let Some(bound) = bound else {
        let Some(watch) = encode.as_mut() else {
            return Ok(FirstItem::Response);
        };
        let first = tokio::select! {
            biased;
            failure = encode_dispatch_failed(Some(watch)) => {
                return Err(encode_failure_verdict(worker, request_id, &failure, "first_response"));
            }
            first = stream.first_response() => first,
        };
        if matches!(first, FirstItem::Failure) {
            if let Some(failure) = await_encode_failure_grace(watch).await {
                return Err(encode_failure_verdict(
                    worker,
                    request_id,
                    &failure,
                    "first_response",
                ));
            }
        }
        return Ok(first);
    };
    let partner_worker = partner.as_ref().map(|(partner, _)| *partner);
    let mut decode = partner
        .map(|(_, decode)| decode)
        .filter(|decode| !decode.holds_item_ahead());
    let mut deadline = bound.deadline;
    let mut voided = Duration::ZERO;
    loop {
        tokio::select! {
            biased;
            failure = encode_dispatch_failed(encode.as_mut()), if encode.is_some() => {
                return Err(encode_failure_verdict(worker, request_id, &failure, "first_response"));
            }
            handed_off = decode_handed_off(decode.as_deref_mut()), if decode.is_some() => {
                if handed_off {
                    worker.note_prefill_handoff();
                }
                decode = None;
                continue;
            }
            first = stream.first_response_within(deadline) => {
                if let Ok(first) = first {
                    if matches!(first, FirstItem::Failure) {
                        if let Some(watch) = encode.as_mut() {
                            if let Some(failure) = await_encode_failure_grace(watch).await {
                                return Err(encode_failure_verdict(
                                    worker,
                                    request_id,
                                    &failure,
                                    "first_response",
                                ));
                            }
                        }
                    }
                    return Ok(first);
                }
            }
        }
        if let Some(later) = void_round(deadline, bound.bound, &mut voided, worker, request_id) {
            deadline = later;
            continue;
        }
        let more = judge_prefill_side(
            worker,
            partner_worker,
            &bound,
            connection,
            request_id,
            prompt_tokens,
            "first_response",
        )?;
        deadline = Instant::now() + more;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::{collections::HashSet, sync::Arc, time::Duration};

    use smg_grpc_client::{sglang_proto as sglang, tokenspeed_proto as ts, vllm_proto as vllm};
    use smg_worker::{
        health::{circuit_breaker::CircuitBreakerConfig, resilience::ResolvedResilience},
        identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
        test_support::no_health_check,
    };

    use super::*;
    use crate::routers::{
        common::{
            attempt_ledger::FailedSide,
            placement::tests::{heard_pair, heard_request, Heard},
            retry::is_retryable_response,
        },
        grpc::{
            backend_client::BasicWorkerBuilder,
            common::stages::encode,
            proto_wrapper::ProtoEmbedComplete,
            regular::streaming::tests::eof::{complete, scripted_stream},
        },
    };

    type EncodeSend = Pin<Box<dyn Future<Output = Result<(), EncodeDispatchFailure>> + Send>>;

    #[test]
    fn the_void_rounds_of_one_wait_add_up_to_one_bound() {
        let bound = Duration::from_secs(1);
        let late = Duration::from_millis(400);
        let polled_late = || {
            Instant::now()
                .checked_sub(late)
                .expect("an instant 400 ms back")
        };
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://prefill:30000")
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        );
        let mut voided = Duration::ZERO;
        let mut rounds = 0;
        while let Some(later) = void_round(polled_late(), bound, &mut voided, &worker, "request") {
            assert!(later > Instant::now(), "a void round waits on");
            rounds += 1;
            assert!(rounds <= 3, "one bound of void rounds, then a verdict");
        }
        assert_eq!(voided, bound, "the void rounds add up to the bound");
        assert!(rounds >= 2, "400 ms of lateness a round: {rounds} rounds");

        let mut unspent = Duration::ZERO;
        assert_eq!(
            void_round(Instant::now(), bound, &mut unspent, &worker, "request"),
            None
        );
        assert_eq!(unspent, Duration::ZERO, "a poll on time is judged");
    }

    #[tokio::test]
    async fn the_partner_of_a_silent_prefill_is_not_charged_for_its_late_failure() {
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://decode:30001")
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..Default::default()
                })
                .build(),
        );
        let late: SideDispatch =
            Box::pin(async { Err(tonic::Status::unavailable("the handoff never came")) });
        retire_pd_side(
            PdSide::Decode,
            "grpc",
            Arc::clone(&decode),
            late,
            Retirement::PartnerSilent,
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            decode.circuit_breaker_can_execute(),
            "a late failure after the prefill fell silent is not the decode worker's fault"
        );
        assert!(Retirement::PartnerSilent.defer_abort());
        assert!(Retirement::PartnerSilent.charges().is_none());
        let partner_failed = Retirement::PartnerFailed(Charges::default());
        assert!(partner_failed.charges().is_some());
        assert!(!partner_failed.defer_abort());
        assert!(Retirement::Silent.charges().is_none());
    }

    #[tokio::test]
    async fn the_late_stream_of_a_side_retired_for_its_partners_failure_earns_no_breaker_success() {
        use smg_worker::health::circuit_breaker::CircuitState;
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://decode:30002")
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 2,
                    ..Default::default()
                })
                .build(),
        );
        decode.record_outcome(504);
        let late: SideDispatch =
            Box::pin(async { Ok(ProtoStream::Fanout(FanoutStream::new(Vec::new()))) });
        retire_pd_side(
            PdSide::Decode,
            "grpc",
            Arc::clone(&decode),
            late,
            Retirement::PartnerFailed(Charges::default()),
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);
        decode.record_outcome(504);
        assert_eq!(
            decode.circuit_breaker_state(),
            CircuitState::Open,
            "the late stream earned no success between the two failures"
        );
    }

    #[tokio::test]
    async fn the_retired_sides_of_one_request_charge_one_breaker_failure() {
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://decode:30003")
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 2,
                    ..Default::default()
                })
                .build(),
        );
        let mut workers = tokenspeed_pair();
        if let WorkerSelection::Disaggregated { decode: side, .. } = &mut workers {
            *side = Arc::clone(&decode).into();
        }
        let ledger = AttemptLedger::default();
        let sides = PdSides::of(&workers, &ledger, &tokenspeed_request(1, None), false);
        let refused = tonic::Status::unavailable("prefill refused");
        for _attempt in 0..2 {
            let late = answers_after(Duration::ZERO);
            drop(parallel_side_failed_first(
                &sides,
                PdSide::Prefill,
                &refused,
                late,
            ));
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            decode.circuit_breaker_can_execute(),
            "one request charged the retired decode worker once an attempt"
        );
        AttemptLedger::default().record_outcome(decode.as_ref(), 503);
        assert!(
            !decode.circuit_breaker_can_execute(),
            "the retired side's late failure was charged once: the next request's opens the breaker"
        );
    }

    #[tokio::test]
    async fn retire_pd_side_bounds_stalled_queued_dispatch_and_cancels_send_before_shm_cleanup() {
        use std::{
            path::{Path, PathBuf},
            sync::atomic::{AtomicBool, Ordering},
            task::{Context, Poll},
        };

        use smg_grpc_client::{
            common_proto as common,
            vllm_proto::{
                self,
                generate_response::Response as VllmResponse,
                tensor_data::Payload,
                vllm_engine_server::{VllmEngine, VllmEngineServer},
            },
        };
        use tokio::sync::Notify;
        use tonic::{
            transport::Server, Request as TonicRequest, Response as TonicResponse, Status,
        };

        use crate::routers::grpc::{
            client::GrpcClient,
            proto_wrapper::{mm_shm_dev_writable, write_tokenspeed_shm_with},
            test_engine::serve_on_loopback,
        };

        type GenStream =
            Pin<Box<dyn Stream<Item = Result<vllm_proto::GenerateResponse, Status>> + Send>>;
        type KvStream = Pin<Box<dyn Stream<Item = Result<common::KvEventBatch, Status>> + Send>>;
        type TokStream =
            Pin<Box<dyn Stream<Item = Result<common::GetTokenizerChunk, Status>> + Send>>;

        #[derive(Clone)]
        struct SingleSlotVllmStub {
            entered: Arc<Notify>,
            release: Arc<Notify>,
            seen_ids: Arc<parking_lot::Mutex<Vec<String>>>,
        }

        #[tonic::async_trait]
        impl VllmEngine for SingleSlotVllmStub {
            type GenerateStream = GenStream;
            type SubscribeKvEventsStream = KvStream;
            type GetTokenizerStream = TokStream;

            async fn generate(
                &self,
                req: TonicRequest<vllm_proto::GenerateRequest>,
            ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
                let id = req.into_inner().request_id;
                let is_blocker = id == "blocker";
                self.seen_ids.lock().push(id);
                if is_blocker {
                    self.entered.notify_one();
                    self.release.notified().await;
                }
                let done = vllm_proto::GenerateResponse {
                    response: Some(VllmResponse::Complete(vllm_proto::GenerateComplete {
                        output_ids: vec![7],
                        finish_reason: "stop".to_owned(),
                        prompt_tokens: 1,
                        completion_tokens: 1,
                        ..Default::default()
                    })),
                };
                Ok(TonicResponse::new(Box::pin(futures::stream::iter([Ok(
                    done,
                )]))))
            }

            async fn embed(
                &self,
                _: TonicRequest<vllm_proto::EmbedRequest>,
            ) -> Result<TonicResponse<vllm_proto::EmbedResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn health_check(
                &self,
                _: TonicRequest<vllm_proto::HealthCheckRequest>,
            ) -> Result<TonicResponse<vllm_proto::HealthCheckResponse>, Status> {
                Ok(TonicResponse::new(vllm_proto::HealthCheckResponse {
                    healthy: true,
                    message: "ok".to_owned(),
                }))
            }

            async fn abort(
                &self,
                _: TonicRequest<vllm_proto::AbortRequest>,
            ) -> Result<TonicResponse<vllm_proto::AbortResponse>, Status> {
                Ok(TonicResponse::new(vllm_proto::AbortResponse {}))
            }

            async fn flush_cache(
                &self,
                _: TonicRequest<common::FlushCacheRequest>,
            ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn start_profile(
                &self,
                _: TonicRequest<common::StartProfileRequest>,
            ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn stop_profile(
                &self,
                _: TonicRequest<common::StopProfileRequest>,
            ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn get_model_info(
                &self,
                _: TonicRequest<vllm_proto::GetModelInfoRequest>,
            ) -> Result<TonicResponse<vllm_proto::GetModelInfoResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn get_server_info(
                &self,
                _: TonicRequest<vllm_proto::GetServerInfoRequest>,
            ) -> Result<TonicResponse<vllm_proto::GetServerInfoResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn get_loads(
                &self,
                _: TonicRequest<vllm_proto::GetLoadsRequest>,
            ) -> Result<TonicResponse<vllm_proto::GetLoadsResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn get_tokenizer(
                &self,
                _: TonicRequest<common::GetTokenizerRequest>,
            ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn subscribe_kv_events(
                &self,
                _: TonicRequest<common::SubscribeKvEventsRequest>,
            ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
                Err(Status::unimplemented("unused"))
            }
        }

        struct CleanupOnPanic(Option<PathBuf>);
        impl Drop for CleanupOnPanic {
            fn drop(&mut self) {
                if let Some(path) = self.0.take() {
                    let _ = std::fs::remove_file(path);
                }
            }
        }

        struct PendingSendDropOrder {
            shm_path: PathBuf,
            dropped: Arc<AtomicBool>,
            saw_shm_on_drop: Arc<AtomicBool>,
        }

        impl Future for PendingSendDropOrder {
            type Output = StreamResult;

            fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
                Poll::Pending
            }
        }

        impl Drop for PendingSendDropOrder {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
                self.saw_shm_on_drop
                    .store(self.shm_path.exists(), Ordering::SeqCst);
            }
        }

        if !mm_shm_dev_writable() {
            return;
        }

        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://decode:30009")
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        );

        let vllm_req_with_shm = |id: &str, handle: Option<common::ShmHandle>| {
            ProtoGenerateRequest::Vllm(Box::new(vllm_proto::GenerateRequest {
                request_id: id.to_owned(),
                mm_inputs: handle.map(|h| vllm_proto::MultimodalInputs {
                    pixel_values: Some(vllm_proto::TensorData {
                        payload: Some(Payload::Shm(h)),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            }))
        };

        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let seen_ids = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let stub = SingleSlotVllmStub {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            seen_ids: Arc::clone(&seen_ids),
        };
        let (addr, server) = serve_on_loopback(
            Server::builder()
                .max_concurrent_streams(1)
                .add_service(VllmEngineServer::new(stub)),
        )
        .await;
        let url = format!("http://{addr}");
        let mut blocker_client = GrpcClient::connect(&url, "vllm")
            .await
            .expect("connect blocker client");
        let mut queued_client = blocker_client.clone();
        let mut followup_client = blocker_client.clone();

        let blocker_req = vllm_req_with_shm("blocker", None);
        #[expect(clippy::disallowed_methods, reason = "test-only HTTP/2 slot occupier")]
        let blocker_task = tokio::spawn(async move { blocker_client.generate(blocker_req).await });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("blocker RPC occupied the single HTTP/2 stream slot");
        assert_eq!(*seen_ids.lock(), vec!["blocker".to_owned()]);

        let handle1 = write_tokenspeed_shm_with(4, |b| {
            b.copy_from_slice(&[5, 6, 7, 8]);
            Ok(())
        })
        .expect("stage queued /dev/shm");
        let shm_path1 = Path::new("/dev/shm").join(&handle1.name);
        let mut panic_guard1 = CleanupOnPanic(Some(shm_path1.clone()));
        let queued_req = vllm_req_with_shm("queued-decode", Some(handle1));
        let shm_guard1 = ShmCleanupGuard::collect(std::iter::once(&queued_req));
        let send_shm1 = shm_guard1.track_send(&queued_req);

        tokio::time::pause();

        let dispatch1: SideDispatch =
            Box::pin(send_shm1.guard(async move { queued_client.generate(queued_req).await }));
        retire_pd_side(
            PdSide::Decode,
            "grpc",
            Arc::clone(&decode),
            dispatch1,
            Retirement::HandoffSilent,
        );
        drop(shm_guard1);

        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert!(
            shm_path1.exists(),
            "retired dispatch holds /dev/shm until retirement settles or times out"
        );

        tokio::time::advance(RETIRE_DISPATCH_MAX_WAIT + Duration::from_secs(1)).await;
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert!(
            !shm_path1.exists(),
            "stalled queued retired dispatch must cancel and reclaim /dev/shm within bound"
        );
        panic_guard1.0 = None;

        tokio::time::resume();
        release.notify_one();
        let blocker_stream = tokio::time::timeout(Duration::from_secs(5), blocker_task)
            .await
            .expect("blocker task joined")
            .expect("blocker task did not panic")
            .expect("live HTTP/2 connection still completes blocker RPC");
        drop(blocker_stream);
        let mut followup_stream = tokio::time::timeout(
            Duration::from_secs(5),
            followup_client.generate(vllm_req_with_shm("followup", None)),
        )
        .await
        .expect("follow-up RPC completed on reopened single-slot connection")
        .expect("follow-up RPC succeeded");
        let item = tokio::time::timeout(Duration::from_secs(5), followup_stream.next())
            .await
            .expect("follow-up response received");
        assert!(
            matches!(item, Some(Ok(_))),
            "follow-up RPC must complete on the same connection"
        );
        assert_eq!(
            *seen_ids.lock(),
            vec!["blocker".to_owned(), "followup".to_owned()],
            "cancelled queued RPC must never be transmitted after the stream slot reopens"
        );
        server.abort();

        tokio::time::pause();
        let handle2 = write_tokenspeed_shm_with(4, |b| {
            b.copy_from_slice(&[1, 3, 5, 7]);
            Ok(())
        })
        .expect("stage drop-order /dev/shm");
        let shm_path2 = Path::new("/dev/shm").join(&handle2.name);
        let mut panic_guard2 = CleanupOnPanic(Some(shm_path2.clone()));
        let order_req = vllm_req_with_shm("drop-order", Some(handle2));
        let shm_guard2 = ShmCleanupGuard::collect(std::iter::once(&order_req));
        let send_shm2 = shm_guard2.track_send(&order_req);
        let dropped = Arc::new(AtomicBool::new(false));
        let saw_shm_on_drop = Arc::new(AtomicBool::new(false));
        let drop_check = PendingSendDropOrder {
            shm_path: shm_path2.clone(),
            dropped: Arc::clone(&dropped),
            saw_shm_on_drop: Arc::clone(&saw_shm_on_drop),
        };
        let dispatch2: SideDispatch = Box::pin(send_shm2.guard(drop_check));
        retire_pd_side(
            PdSide::Decode,
            "grpc",
            Arc::clone(&decode),
            dispatch2,
            Retirement::HandoffSilent,
        );
        drop(shm_guard2);

        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        tokio::time::advance(RETIRE_DISPATCH_MAX_WAIT + Duration::from_secs(1)).await;
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert!(
            dropped.load(Ordering::SeqCst),
            "pending send must be dropped"
        );
        assert!(
            saw_shm_on_drop.load(Ordering::SeqCst),
            "outstanding send must be cancelled before ShmSendGuard unlinks /dev/shm"
        );
        assert!(
            !shm_path2.exists(),
            "/dev/shm must be unlinked once the cancelled send releases ShmSendGuard"
        );
        panic_guard2.0 = None;
    }

    #[tokio::test(start_paused = true)]
    async fn retire_pd_side_keeps_original_deadline_across_prefill_silence_re_retirement() {
        use std::{
            path::{Path, PathBuf},
            sync::atomic::{AtomicBool, Ordering},
            task::{Context, Poll},
        };

        use smg_grpc_client::vllm_proto::{self, tensor_data::Payload};

        use crate::{
            observability::logging::test_support::test_subscriber,
            routers::grpc::proto_wrapper::{mm_shm_dev_writable, write_tokenspeed_shm_with},
        };

        #[derive(Clone, Debug)]
        struct WarnEvent {
            message: String,
            bound_ms: Option<u64>,
        }

        #[derive(Clone, Default)]
        struct BoundCapture(Arc<parking_lot::Mutex<Vec<WarnEvent>>>);

        impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for BoundCapture {
            fn on_event(
                &self,
                event: &tracing::Event<'_>,
                _ctx: tracing_subscriber::layer::Context<'_, S>,
            ) {
                struct Visitor {
                    message: String,
                    bound_ms: Option<u64>,
                }
                impl tracing::field::Visit for Visitor {
                    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
                        if field.name() == "bound_ms" {
                            self.bound_ms = Some(value);
                        }
                    }
                    fn record_debug(
                        &mut self,
                        field: &tracing::field::Field,
                        value: &dyn std::fmt::Debug,
                    ) {
                        if field.name() == "message" {
                            self.message = format!("{value:?}");
                        }
                    }
                }
                if *event.metadata().level() == tracing::Level::WARN {
                    let mut v = Visitor {
                        message: String::new(),
                        bound_ms: None,
                    };
                    event.record(&mut v);
                    self.0.lock().push(WarnEvent {
                        message: v.message,
                        bound_ms: v.bound_ms,
                    });
                }
            }
        }

        let captured = BoundCapture::default();
        let _sub = test_subscriber(captured.clone());

        struct CleanupOnPanic(Option<PathBuf>);
        impl Drop for CleanupOnPanic {
            fn drop(&mut self) {
                if let Some(path) = self.0.take() {
                    let _ = std::fs::remove_file(path);
                }
            }
        }

        struct PendingSendDropOrder {
            shm_path: PathBuf,
            dropped: Arc<AtomicBool>,
            saw_shm_on_drop: Arc<AtomicBool>,
        }

        impl Future for PendingSendDropOrder {
            type Output = StreamResult;

            fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
                Poll::Pending
            }
        }

        impl Drop for PendingSendDropOrder {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
                self.saw_shm_on_drop
                    .store(self.shm_path.exists(), Ordering::SeqCst);
            }
        }

        if !mm_shm_dev_writable() {
            return;
        }

        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://prefill:30010")
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        );
        let handle = write_tokenspeed_shm_with(4, |b| {
            b.copy_from_slice(&[2, 4, 6, 8]);
            Ok(())
        })
        .expect("stage nested retirement /dev/shm");
        let shm_path = Path::new("/dev/shm").join(&handle.name);
        let mut panic_guard = CleanupOnPanic(Some(shm_path.clone()));
        let req = ProtoGenerateRequest::Vllm(Box::new(vllm_proto::GenerateRequest {
            request_id: "nested-retire".to_owned(),
            mm_inputs: Some(vllm_proto::MultimodalInputs {
                pixel_values: Some(vllm_proto::TensorData {
                    payload: Some(Payload::Shm(handle)),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        }));
        let shm_guard = ShmCleanupGuard::collect(std::iter::once(&req));
        let send_shm = shm_guard.track_send(&req);
        let dropped = Arc::new(AtomicBool::new(false));
        let saw_shm_on_drop = Arc::new(AtomicBool::new(false));
        let inner_dispatch: SideDispatch = Box::pin(send_shm.guard(PendingSendDropOrder {
            shm_path: shm_path.clone(),
            dropped: Arc::clone(&dropped),
            saw_shm_on_drop: Arc::clone(&saw_shm_on_drop),
        }));

        let wrapped: SideDispatch = Box::pin(dispatch_prefill_within(
            PrefillWait {
                bound: Some(bound_from(
                    tokio::time::Instant::now().into_std(),
                    Duration::from_secs(10),
                )),
                encode: None,
            },
            inner_dispatch,
            Some(Arc::clone(&prefill)),
            None,
            metrics_labels::CONNECTION_GRPC,
            "nested-retire".to_owned(),
            64,
        ));
        retire_pd_side(
            PdSide::Prefill,
            metrics_labels::CONNECTION_GRPC,
            Arc::clone(&prefill),
            wrapped,
            Retirement::PartnerFailed(AttemptLedger::default().charges().clone()),
        );
        drop(shm_guard);

        tokio::time::advance(Duration::from_secs(10)).await;
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert!(
            !dropped.load(Ordering::SeqCst) && shm_path.exists(),
            "silence re-retirement at 10s keeps the inner dispatch alive until original 30s cutoff"
        );

        tokio::time::advance(RETIRE_DISPATCH_MAX_WAIT - Duration::from_secs(10)).await;
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert!(
            dropped.load(Ordering::SeqCst),
            "nested retirement must cancel at the original 30s cutoff, not restart a fresh 30s timer"
        );
        assert!(
            saw_shm_on_drop.load(Ordering::SeqCst),
            "cancelled send must drop before SHM cleanup"
        );
        assert!(
            !shm_path.exists(),
            "/dev/shm must be reclaimed at the original retirement cutoff"
        );
        let warn_events = captured.0.lock().clone();
        let timeout_warn = warn_events
            .iter()
            .find(|e| e.message.contains("Abandoned PD side dispatch"))
            .expect("nested retirement timeout must emit a warning");
        assert_eq!(
            timeout_warn.bound_ms,
            Some(20_000),
            "nested retirement warning must log remaining bound_ms (20000), got {timeout_warn:?}"
        );
        panic_guard.0 = None;
    }

    #[tokio::test]
    async fn timed_out_retry_retains_shm_for_retired_tokenspeed_prefill() {
        use std::{
            fs,
            path::{Path, PathBuf},
        };

        use smg_grpc_client::{
            common_proto as common,
            tokenspeed_proto::{
                generate_response::Response as TsResponse,
                tensor_data::Payload as TsPayload,
                token_speed_scheduler_server::{TokenSpeedScheduler, TokenSpeedSchedulerServer},
            },
        };
        use tokio::sync::{oneshot, Notify};
        use tonic::{
            transport::Server, Request as TonicRequest, Response as TonicResponse, Status,
        };

        use crate::routers::grpc::{
            client::GrpcClient,
            proto_wrapper::{
                collect_tokenspeed_generate_request_shm_handles, mm_shm_dev_writable,
                write_tokenspeed_shm_with,
            },
            test_engine::serve_on_loopback,
        };

        if !mm_shm_dev_writable() {
            return;
        }

        type TsGenStream = Pin<Box<dyn Stream<Item = Result<ts::GenerateResponse, Status>> + Send>>;
        type TsKvStream = Pin<Box<dyn Stream<Item = Result<common::KvEventBatch, Status>> + Send>>;
        type TsTokStream =
            Pin<Box<dyn Stream<Item = Result<common::GetTokenizerChunk, Status>> + Send>>;
        type ReadResult = Arc<parking_lot::Mutex<Option<Result<Vec<u8>, String>>>>;

        #[derive(Clone, Copy)]
        enum RetiredBehavior {
            DelayedRead,
            DelayedFail,
            AcceptedBeforeRetryFinishes,
            DelayedHeadersThenErrorTrailers,
        }

        #[derive(Clone)]
        struct RetiredStub {
            behavior: RetiredBehavior,
            arrived: Arc<Notify>,
            release_headers: Arc<Notify>,
            release_read: Arc<Notify>,
            release_abort: Arc<Notify>,
            aborted: Arc<Notify>,
            done: Arc<Notify>,
            read_result: ReadResult,
        }

        #[tonic::async_trait]
        impl TokenSpeedScheduler for RetiredStub {
            type GenerateStream = TsGenStream;
            type SubscribeKvEventsStream = TsKvStream;
            type GetTokenizerStream = TsTokStream;

            async fn generate(
                &self,
                request: TonicRequest<ts::GenerateRequest>,
            ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
                let inner = request.into_inner();
                let handles = collect_tokenspeed_generate_request_shm_handles(&inner);
                self.arrived.notify_one();
                self.release_headers.notified().await;
                match self.behavior {
                    RetiredBehavior::DelayedRead => {
                        for handle in handles {
                            let path = Path::new("/dev/shm").join(&handle.name);
                            let res = fs::read(&path).map_err(|e| e.to_string());
                            if res.is_ok() {
                                let _ = fs::remove_file(&path);
                            }
                            *self.read_result.lock() = Some(res);
                        }
                        self.done.notify_one();
                        Ok(TonicResponse::new(Box::pin(futures::stream::empty())))
                    }
                    RetiredBehavior::DelayedFail => {
                        self.done.notify_one();
                        Err(Status::unavailable("retired prefill failed"))
                    }
                    RetiredBehavior::AcceptedBeforeRetryFinishes => {
                        let release_read = Arc::clone(&self.release_read);
                        let done = Arc::clone(&self.done);
                        let read_result = Arc::clone(&self.read_result);
                        let stream = futures::stream::once(async move {
                            release_read.notified().await;
                            for handle in handles {
                                let path = Path::new("/dev/shm").join(&handle.name);
                                let res = fs::read(&path).map_err(|e| e.to_string());
                                if res.is_ok() {
                                    let _ = fs::remove_file(&path);
                                }
                                *read_result.lock() = Some(res);
                            }
                            done.notify_one();
                            Ok(ts::GenerateResponse {
                                response: Some(TsResponse::Complete(ts::GenerateComplete {
                                    output_ids: vec![1],
                                    finish_reason: "stop".to_owned(),
                                    ..Default::default()
                                })),
                                ..Default::default()
                            })
                        });
                        Ok(TonicResponse::new(Box::pin(stream)))
                    }
                    RetiredBehavior::DelayedHeadersThenErrorTrailers => {
                        let release_read = Arc::clone(&self.release_read);
                        let done = Arc::clone(&self.done);
                        let stream = futures::stream::once(async move {
                            release_read.notified().await;
                            done.notify_one();
                            Err(Status::unavailable("retired prefill failed in trailers"))
                        });
                        Ok(TonicResponse::new(Box::pin(stream)))
                    }
                }
            }

            async fn abort(
                &self,
                _: TonicRequest<ts::AbortRequest>,
            ) -> Result<TonicResponse<ts::AbortResponse>, Status> {
                self.aborted.notify_one();
                if matches!(
                    self.behavior,
                    RetiredBehavior::AcceptedBeforeRetryFinishes
                        | RetiredBehavior::DelayedHeadersThenErrorTrailers
                ) {
                    self.release_abort.notified().await;
                }
                Ok(TonicResponse::new(ts::AbortResponse {
                    success: true,
                    message: String::new(),
                }))
            }

            async fn health_check(
                &self,
                _: TonicRequest<ts::HealthCheckRequest>,
            ) -> Result<TonicResponse<ts::HealthCheckResponse>, Status> {
                Ok(TonicResponse::new(ts::HealthCheckResponse {
                    healthy: true,
                    message: "ok".to_owned(),
                }))
            }

            async fn get_model_info(
                &self,
                _: TonicRequest<ts::GetModelInfoRequest>,
            ) -> Result<TonicResponse<ts::GetModelInfoResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn get_server_info(
                &self,
                _: TonicRequest<ts::GetServerInfoRequest>,
            ) -> Result<TonicResponse<ts::GetServerInfoResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn get_loads(
                &self,
                _: TonicRequest<ts::GetLoadsRequest>,
            ) -> Result<TonicResponse<ts::GetLoadsResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn subscribe_kv_events(
                &self,
                _: TonicRequest<common::SubscribeKvEventsRequest>,
            ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn flush_cache(
                &self,
                _: TonicRequest<common::FlushCacheRequest>,
            ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn start_profile(
                &self,
                _: TonicRequest<common::StartProfileRequest>,
            ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn stop_profile(
                &self,
                _: TonicRequest<common::StopProfileRequest>,
            ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn get_tokenizer(
                &self,
                _: TonicRequest<common::GetTokenizerRequest>,
            ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
                Err(Status::unimplemented("unused"))
            }
        }

        #[derive(Clone)]
        struct RetryTimeoutStub {
            close_tx: Arc<parking_lot::Mutex<Option<oneshot::Sender<()>>>>,
            aborted: Arc<Notify>,
        }

        #[tonic::async_trait]
        impl TokenSpeedScheduler for RetryTimeoutStub {
            type GenerateStream = TsGenStream;
            type SubscribeKvEventsStream = TsKvStream;
            type GetTokenizerStream = TsTokStream;

            async fn generate(
                &self,
                _: TonicRequest<ts::GenerateRequest>,
            ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
                let (tx, rx) = oneshot::channel::<()>();
                *self.close_tx.lock() = Some(tx);
                let stream = futures::stream::unfold(Some(rx), |rx| async move {
                    if let Some(rx) = rx {
                        let _ = rx.await;
                    }
                    None::<(
                        Result<ts::GenerateResponse, Status>,
                        Option<oneshot::Receiver<()>>,
                    )>
                });
                Ok(TonicResponse::new(Box::pin(stream)))
            }

            async fn abort(
                &self,
                _: TonicRequest<ts::AbortRequest>,
            ) -> Result<TonicResponse<ts::AbortResponse>, Status> {
                if let Some(tx) = self.close_tx.lock().take() {
                    let _ = tx.send(());
                }
                self.aborted.notify_one();
                Ok(TonicResponse::new(ts::AbortResponse {
                    success: true,
                    message: String::new(),
                }))
            }

            async fn health_check(
                &self,
                _: TonicRequest<ts::HealthCheckRequest>,
            ) -> Result<TonicResponse<ts::HealthCheckResponse>, Status> {
                Ok(TonicResponse::new(ts::HealthCheckResponse {
                    healthy: true,
                    message: "ok".to_owned(),
                }))
            }

            async fn get_model_info(
                &self,
                _: TonicRequest<ts::GetModelInfoRequest>,
            ) -> Result<TonicResponse<ts::GetModelInfoResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn get_server_info(
                &self,
                _: TonicRequest<ts::GetServerInfoRequest>,
            ) -> Result<TonicResponse<ts::GetServerInfoResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn get_loads(
                &self,
                _: TonicRequest<ts::GetLoadsRequest>,
            ) -> Result<TonicResponse<ts::GetLoadsResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn subscribe_kv_events(
                &self,
                _: TonicRequest<common::SubscribeKvEventsRequest>,
            ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn flush_cache(
                &self,
                _: TonicRequest<common::FlushCacheRequest>,
            ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn start_profile(
                &self,
                _: TonicRequest<common::StartProfileRequest>,
            ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn stop_profile(
                &self,
                _: TonicRequest<common::StopProfileRequest>,
            ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
                Err(Status::unimplemented("unused"))
            }

            async fn get_tokenizer(
                &self,
                _: TonicRequest<common::GetTokenizerRequest>,
            ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
                Err(Status::unimplemented("unused"))
            }
        }

        struct CleanupOnPanic(Option<PathBuf>);
        impl Drop for CleanupOnPanic {
            fn drop(&mut self) {
                if let Some(path) = self.0.take() {
                    let _ = fs::remove_file(path);
                }
            }
        }

        struct NotifyOnDrop(Arc<Notify>);
        impl Drop for NotifyOnDrop {
            fn drop(&mut self) {
                self.0.notify_one();
            }
        }

        let payload = [5_u8, 6, 7, 8];
        for (label, behavior) in [
            (
                "retired prefill reads after retry timeout drain",
                RetiredBehavior::DelayedRead,
            ),
            (
                "retired prefill failure reclaims shm after retry timeout drain",
                RetiredBehavior::DelayedFail,
            ),
            (
                "retired prefill accepted headers keeps shm until its own drain finishes",
                RetiredBehavior::AcceptedBeforeRetryFinishes,
            ),
            (
                "retired prefill late headers then error trailers reclaims shm after both drains",
                RetiredBehavior::DelayedHeadersThenErrorTrailers,
            ),
        ] {
            let p0_stub = RetiredStub {
                behavior,
                arrived: Arc::new(Notify::new()),
                release_headers: Arc::new(Notify::new()),
                release_read: Arc::new(Notify::new()),
                release_abort: Arc::new(Notify::new()),
                aborted: Arc::new(Notify::new()),
                done: Arc::new(Notify::new()),
                read_result: Arc::new(parking_lot::Mutex::new(None)),
            };
            let p1_stub = RetryTimeoutStub {
                close_tx: Arc::new(parking_lot::Mutex::new(None)),
                aborted: Arc::new(Notify::new()),
            };
            let (p0_addr, p0_srv) = serve_on_loopback(
                Server::builder().add_service(TokenSpeedSchedulerServer::new(p0_stub.clone())),
            )
            .await;
            let (p1_addr, p1_srv) = serve_on_loopback(
                Server::builder().add_service(TokenSpeedSchedulerServer::new(p1_stub.clone())),
            )
            .await;

            let p0_worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("grpc://{p0_addr}"))
                    .worker_type(WorkerType::Prefill)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .build(),
            );
            let mut p0_client = GrpcClient::connect(&format!("http://{p0_addr}"), "tokenspeed")
                .await
                .expect("connect p0");
            let mut p1_client = GrpcClient::connect(&format!("http://{p1_addr}"), "tokenspeed")
                .await
                .expect("connect p1");

            let handle = write_tokenspeed_shm_with(payload.len(), |b| {
                b.copy_from_slice(&payload);
                Ok(())
            })
            .expect("stage /dev/shm");
            let shm_path = Path::new("/dev/shm").join(&handle.name);
            let mut panic_guard = CleanupOnPanic(Some(shm_path.clone()));
            let req = ProtoGenerateRequest::TokenSpeed(Box::new(ts::GenerateRequest {
                request_id: "ts-retire-retry".to_owned(),
                mm_inputs: Some(ts::MultimodalInputs {
                    items: vec![ts::MultimodalItem {
                        encoder_input: Some(ts::TensorData {
                            payload: Some(TsPayload::Shm(handle)),
                            ..Default::default()
                        }),
                        ..Default::default()
                    }],
                }),
                ..Default::default()
            }));
            let shm_guard = ShmCleanupGuard::collect(std::iter::once(&req));

            let p0_req = req.clone();
            let p0_shm = shm_guard.track_send(&p0_req);
            let p0_dispatch: SideDispatch =
                Box::pin(p0_shm.guard(async move { p0_client.generate(p0_req).await }));
            retire_pd_side(
                PdSide::Prefill,
                metrics_labels::CONNECTION_GRPC,
                Arc::clone(&p0_worker),
                p0_dispatch,
                Retirement::PartnerFailed(AttemptLedger::default().charges().clone()),
            );
            tokio::time::timeout(Duration::from_secs(5), p0_stub.arrived.notified())
                .await
                .expect("retired prefill reached server");

            let retry_drain_dropped = Arc::new(Notify::new());
            let mut p1_stream = tokio::time::timeout(
                Duration::from_secs(5),
                shm_guard.clone().scope(async {
                    let p1_req = req.clone();
                    let p1_shm = ShmCleanupGuard::track_current(&p1_req);
                    p1_shm.guard(p1_client.generate(p1_req)).await
                }),
            )
            .await
            .expect("retry prefill generate returned headers within 5s")
            .expect("retry prefill accepted headers");
            p1_stream.hold(Box::new(NotifyOnDrop(Arc::clone(&retry_drain_dropped))));
            if matches!(behavior, RetiredBehavior::AcceptedBeforeRetryFinishes) {
                p0_stub.release_headers.notify_one();
                tokio::time::timeout(Duration::from_secs(5), p0_stub.aborted.notified())
                    .await
                    .expect("retired prefill entered detached abort+drain");
            }
            p1_stream.apply_deadline(RequestDeadline::after(Duration::from_millis(50)));
            let first = tokio::time::timeout(Duration::from_secs(5), p1_stream.next())
                .await
                .expect("local request timeout fires before first item");
            assert!(
                matches!(first, Some(Err(ref s)) if smg_grpc_client::is_request_timeout(s)),
                "{label}: expected local request timeout"
            );
            drop(p1_stream);
            drop(shm_guard);

            tokio::time::timeout(Duration::from_secs(5), p1_stub.aborted.notified())
                .await
                .expect("retry detached cleanup sent abort");
            tokio::time::timeout(Duration::from_secs(5), retry_drain_dropped.notified())
                .await
                .expect("retry detached cleanup dropped held guards");
            assert!(
                shm_path.exists(),
                "{label}: retry timeout cleanup must not unlink /dev/shm while retired prefill still needs it"
            );

            match behavior {
                RetiredBehavior::DelayedRead => {
                    p0_stub.release_headers.notify_one();
                    tokio::time::timeout(Duration::from_secs(5), p0_stub.done.notified())
                        .await
                        .expect("retired prefill finished reading");
                    assert_eq!(
                        p0_stub.read_result.lock().clone(),
                        Some(Ok(payload.to_vec())),
                        "{label}: retired prefill must read intact /dev/shm without ENOENT"
                    );
                    assert!(
                        !shm_path.exists(),
                        "{label}: prefill unlinked segment after read"
                    );
                }
                RetiredBehavior::DelayedFail => {
                    p0_stub.release_headers.notify_one();
                    tokio::time::timeout(Duration::from_secs(5), p0_stub.done.notified())
                        .await
                        .expect("retired prefill returned failure");
                    let reclaimed = tokio::time::timeout(Duration::from_secs(5), async {
                        while shm_path.exists() {
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                    })
                    .await;
                    assert!(
                        reclaimed.is_ok(),
                        "{label}: /dev/shm must be reclaimed once retired prefill fails without reading"
                    );
                }
                RetiredBehavior::AcceptedBeforeRetryFinishes => {
                    p0_stub.release_read.notify_one();
                    tokio::time::timeout(Duration::from_secs(5), p0_stub.done.notified())
                        .await
                        .expect("retired prefill finished reading during drain");
                    assert_eq!(
                        p0_stub.read_result.lock().clone(),
                        Some(Ok(payload.to_vec())),
                        "{label}: retired prefill must read intact /dev/shm before its drain ends"
                    );
                    p0_stub.release_abort.notify_one();
                }
                RetiredBehavior::DelayedHeadersThenErrorTrailers => {
                    p0_stub.release_headers.notify_one();
                    tokio::time::timeout(Duration::from_secs(5), p0_stub.aborted.notified())
                        .await
                        .expect(
                            "retired prefill accepted headers and entered detached abort+drain",
                        );
                    assert!(
                        shm_path.exists(),
                        "{label}: /dev/shm must remain intact while retired prefill drain is open"
                    );
                    p0_stub.release_read.notify_one();
                    tokio::time::timeout(Duration::from_secs(5), p0_stub.done.notified())
                        .await
                        .expect("retired prefill yielded error trailers");
                    assert!(
                        shm_path.exists(),
                        "{label}: /dev/shm must remain intact until retired prefill abort finishes"
                    );
                    p0_stub.release_abort.notify_one();
                    let reclaimed = tokio::time::timeout(Duration::from_secs(2), async {
                        while shm_path.exists() {
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                    })
                    .await;
                    assert!(
                        reclaimed.is_ok(),
                        "{label}: /dev/shm must be reclaimed after both drains finish"
                    );
                }
            }
            panic_guard.0 = None;
            p0_srv.abort();
            p1_srv.abort();
        }
    }

    fn tokenspeed_request(n: u32, seed: Option<u64>) -> ProtoGenerateRequest {
        ProtoGenerateRequest::TokenSpeed(Box::new(ts::GenerateRequest {
            request_id: "req".to_string(),
            sampling_params: Some(ts::SamplingParams {
                n,
                sampling_seed: seed,
                ..Default::default()
            }),
            ..Default::default()
        }))
    }

    #[test]
    fn sglang_identity_requires_matching_capabilities_and_keeps_fallback_refs() {
        use smg_grpc_client::{media_identity::sglang as contract, sglang_proto as sg};
        let request = ProtoGenerateRequest::Sglang(Box::new(sg::GenerateRequest {
            request_id: "identity".into(),
            tokenized: Some(sg::TokenizedInput {
                input_ids: vec![1, 7, 2],
                ..Default::default()
            }),
            mm_inputs: Some(Box::new(sg::MultimodalInputs {
                image_urls: vec!["data:image/png;base64,AA==".into()],
                ..Default::default()
            })),
            disaggregated_params: Some(sg::DisaggregatedParams {
                bootstrap_host: "prefill".into(),
                bootstrap_port: 8998,
                bootstrap_room: 1,
            }),
            ..Default::default()
        }));
        for (pk, dk, expected) in [
            ("", "", false),
            ("key", "", false),
            ("key", "other", false),
            ("key", "key", true),
        ] {
            let side_worker = |role, key: &str| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new("grpc://worker:30000")
                        .worker_type(role)
                        .runtime_type(RuntimeType::Sglang)
                        .connection_mode(ConnectionMode::Grpc)
                        .label(contract::LABEL, key)
                        .build(),
                )
            };
            let workers = WorkerSelection::Disaggregated {
                encode_assignments: None,
                prefill: side_worker(WorkerType::Prefill, pk),
                decode: side_worker(WorkerType::Decode, dk).into(),
                runtime_type: RuntimeType::Sglang,
            };
            assert_eq!(
                sglang_media_reuse_key(&request, &workers).is_some(),
                expected
            );
            let (_, decode) = parallel_pd_requests(request.clone(), &workers);
            let ProtoGenerateRequest::Sglang(decode) = decode else {
                panic!("expected SGLang decode request")
            };
            assert!(contract::has_media_refs(&decode));
            assert_eq!(decode.tokenized.unwrap().input_ids, [1, 7, 2]);
        }
    }

    fn classic_ahead(workers: &WorkerSelection) -> PrefillAhead {
        use smg_worker::identity::basic::WorkerLoadGuard;

        let prefill = workers.prefill_worker().expect("a pair's prefill");
        PrefillAhead::classic(PrefillLoadGuard::Unbounded {
            _guard: WorkerLoadGuard::with_key(Arc::clone(prefill), None),
        })
    }

    pub(crate) fn tokenspeed_pair() -> WorkerSelection {
        let worker = |url: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(worker_type)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .connection_mode(ConnectionMode::Grpc)
                    .build(),
            )
        };
        WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill: worker("grpc://prefill:30000", WorkerType::Prefill),
            decode: worker("grpc://decode:30000", WorkerType::Decode).into(),
            runtime_type: RuntimeType::TokenSpeed,
        }
    }

    #[test]
    fn tokenspeed_parallel_pd_forwards_selected_ranks_without_changing_the_room() {
        for (p_rank, p_size, d_rank, d_size) in [
            (Some(0), 1, Some(7), 16),
            (Some(3), 16, Some(7), 16),
            (Some(3), 8, Some(11), 16),
            (None, 1, None, 1),
        ] {
            let worker = |url, role, rank, size| -> Arc<dyn Worker> {
                let mut builder = BasicWorkerBuilder::new(url)
                    .worker_type(role)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .connection_mode(ConnectionMode::Grpc);
                if let Some(rank) = rank {
                    builder = builder.dp_config(rank, size);
                }
                Arc::new(builder.build())
            };
            let workers = WorkerSelection::Disaggregated {
                encode_assignments: None,
                prefill: worker("grpc://prefill:30000", WorkerType::Prefill, p_rank, p_size),
                decode: worker("grpc://decode:30000", WorkerType::Decode, d_rank, d_size).into(),
                runtime_type: RuntimeType::TokenSpeed,
            };
            let mut request = tokenspeed_request(1, None);
            maybe_inject_pd_rendezvous(&mut request, &workers);
            let ProtoGenerateRequest::TokenSpeed(original) = &request else {
                panic!("expected TokenSpeed request");
            };
            let bootstrap = original.kv_bootstrap_info.clone();
            let (prefill, decode) = parallel_pd_requests(request, &workers);
            let (
                ProtoGenerateRequest::TokenSpeed(prefill),
                ProtoGenerateRequest::TokenSpeed(decode),
            ) = (prefill, decode)
            else {
                panic!("expected TokenSpeed requests");
            };
            assert_eq!(prefill.data_parallel_rank, p_rank.map(|r| r as i32));
            assert_eq!(decode.data_parallel_rank, d_rank.map(|r| r as i32));
            assert_eq!(prefill.kv_bootstrap_info, bootstrap);
            assert_eq!(decode.kv_bootstrap_info, bootstrap);
            if let Some(rank) = p_rank {
                assert_eq!(
                    bootstrap.unwrap().bootstrap_room % p_size as i64,
                    rank as i64
                );
            }
        }
    }

    #[test]
    fn a_pairs_prefill_alone_is_told_the_peer_to_read_from() {
        let source = smg_grand_central::engine::PeerSource::new("10.0.0.2:7100".into(), 2048);
        let mut request = tokenspeed_request(1, None);
        assert!(request.set_peer_source(Some(source)));
        let (prefill, decode) = parallel_pd_requests(request, &tokenspeed_pair());
        let holder = |request| match request {
            ProtoGenerateRequest::TokenSpeed(request) => {
                request.peer_prefix_hint.map(|hint| hint.holder)
            }
            _ => panic!("expected TokenSpeed requests"),
        };
        assert_eq!(holder(prefill).as_deref(), Some("10.0.0.2:7100"));
        assert_eq!(holder(decode), None);
    }

    #[test]
    fn a_side_that_fails_its_rendezvous_at_dispatch_is_counted() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let workers = tokenspeed_pair();
        metrics::with_local_recorder(&recorder, || {
            pd_side_error(
                PdSide::Prefill,
                metrics_labels::CONNECTION_GRPC,
                &tonic::Status::internal(
                    "Prefill bootstrap failed for request rank=0 req.rid='r1' \
                     req.bootstrap_room=41 with exception KVTransferError(bootstrap_room=41): \
                     Request 41 timed out after 120.0s in KVPoll.Bootstrapping",
                ),
                &workers,
            );
            pd_side_error(
                PdSide::Decode,
                metrics_labels::CONNECTION_GRPC,
                &tonic::Status::unavailable("connection reset"),
                &workers,
            );
        });
        let rendered = handle.render();
        let counted: Vec<&str> = rendered
            .lines()
            .filter(|line| line.starts_with("smg_pd_rendezvous_failures_total{"))
            .collect();
        assert_eq!(counted.len(), 1, "{rendered}");
        assert!(
            counted[0].contains(r#"leg="prefill""#)
                && counted[0].contains(r#"phase="bootstrap""#)
                && counted[0].ends_with(" 1"),
            "{rendered}"
        );
    }

    #[test]
    fn engine_rejections_at_start_are_4xx_under_the_same_error_code() {
        let rejected = start_failure_response(
            &tonic::Status::invalid_argument("Invalid grammar specification"),
            "execute_single",
            "Failed to start generation",
            "start_generation_failed",
        );
        assert_eq!(rejected.status(), http::StatusCode::BAD_REQUEST);
        assert_eq!(
            rejected
                .headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .unwrap(),
            "start_generation_failed"
        );

        let failed = start_failure_response(
            &tonic::Status::internal("engine died"),
            "execute_single",
            "Failed to start generation",
            "start_generation_failed",
        );
        assert_eq!(failed.status(), http::StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            failed
                .headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .unwrap(),
            "start_generation_failed"
        );
    }

    #[tokio::test]
    async fn a_refused_constraint_at_start_is_the_requests_400_under_no_sides_code() {
        use smg_grpc_client::constraint_refused_status;

        use crate::{
            middleware::messages_errors::into_messages_envelope,
            routers::common::retry::NonRetryable,
        };

        let why = "The structural tag constraint cannot be enforced: xgrammar drops \
                   `propertyNames` at `/properties/config`";
        for (function, description, code) in [
            (
                "execute_single",
                "Failed to start generation",
                "start_generation_failed",
            ),
            (
                "execute_parallel_pd",
                PdSide::Prefill.description(SidePhase::Start),
                PdSide::Prefill.code(SidePhase::Start),
            ),
        ] {
            let response = start_failure_response(
                &constraint_refused_status(why),
                function,
                description,
                code,
            );
            assert_eq!(response.status(), http::StatusCode::BAD_REQUEST, "{code}");
            assert_eq!(
                response
                    .headers()
                    .get(error::HEADER_X_SMG_ERROR_CODE)
                    .unwrap(),
                "unsupported_constraint",
                "{code}"
            );
            assert!(
                response.extensions().get::<NonRetryable>().is_some(),
                "{code}"
            );
            let body = axum::body::to_bytes(response.into_body(), 1 << 16)
                .await
                .expect("body");
            let body: serde_json::Value = serde_json::from_slice(&body).expect("json");
            assert_eq!(body["error"]["message"], why, "{code}");
            assert_eq!(body["error"]["code"], "unsupported_constraint", "{code}");

            let plain = start_failure_response(
                &tonic::Status::invalid_argument(why),
                function,
                description,
                code,
            );
            assert_eq!(
                plain.headers().get(error::HEADER_X_SMG_ERROR_CODE).unwrap(),
                code
            );
        }

        let messages = into_messages_envelope(
            start_failure_response(
                &constraint_refused_status(why),
                "execute_parallel_pd",
                PdSide::Prefill.description(SidePhase::Start),
                PdSide::Prefill.code(SidePhase::Start),
            ),
            "msg_refused".to_string(),
        )
        .await;
        assert_eq!(messages.status(), http::StatusCode::BAD_REQUEST);
        assert_eq!(
            messages
                .headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .unwrap(),
            "unsupported_constraint"
        );
        let messages = axum::body::to_bytes(messages.into_body(), 1 << 16)
            .await
            .expect("body");
        let messages: serde_json::Value = serde_json::from_slice(&messages).expect("json");
        assert_eq!(messages["error"]["type"], "invalid_request_error");
        assert_eq!(messages["error"]["message"], why);
        assert!(
            messages["error"].get("code").is_none(),
            "the messages envelope carries no code: {messages}"
        );
    }

    #[test]
    fn a_side_start_the_worker_cancelled_is_a_retryable_502_not_a_rejection() {
        use crate::routers::common::retry::is_retryable_response;

        let cancelled = start_failure_response(
            &tonic::Status::cancelled("operation was canceled"),
            "execute_sequential_pd",
            PdSide::Decode.description(SidePhase::Start),
            PdSide::Decode.code(SidePhase::Start),
        );
        assert_eq!(cancelled.status(), http::StatusCode::BAD_GATEWAY);
        assert_eq!(
            cancelled
                .headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .unwrap(),
            "decode_worker_failed_to_start"
        );
        assert!(is_retryable_response(&cancelled));
    }

    #[test]
    fn a_side_start_lost_to_an_http2_fault_is_a_retryable_502_not_the_workers_answer() {
        use smg_grpc_client::h2::{Error, Reason};

        use crate::routers::common::{
            attempt_ledger::is_definitive_failure, retry::is_retryable_response,
        };

        for reason in [
            Reason::ENHANCE_YOUR_CALM,
            Reason::PROTOCOL_ERROR,
            Reason::CANCEL,
        ] {
            let status = tonic::Status::from_error(Box::new(Error::from(reason)));
            let failed = start_failure_response(
                &status,
                "execute_parallel_pd",
                PdSide::Prefill.description(SidePhase::Start),
                PdSide::Prefill.code(SidePhase::Start),
            );
            assert_eq!(failed.status(), http::StatusCode::BAD_GATEWAY, "{reason:?}");
            assert!(is_retryable_response(&failed), "{reason:?}");
            assert!(!is_definitive_failure(&failed), "{reason:?}");
        }
    }

    #[test]
    fn a_sides_own_500_before_its_first_byte_closes_the_window_on_its_worker_alone() {
        use crate::routers::common::attempt_ledger::is_definitive_failure;

        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let decode = Arc::clone(workers.decode_worker().expect("a pair"));
        let code = |response: &Response| {
            response
                .headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned)
        };

        let ledger = AttemptLedger::default();
        let mut answered = pd_side_error(
            PdSide::Prefill,
            metrics_labels::CONNECTION_GRPC,
            &tonic::Status::internal("engine died"),
            &workers,
        );
        assert_eq!(answered.status(), http::StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            code(&answered).as_deref(),
            Some("prefill_worker_failed_to_start")
        );
        assert!(is_definitive_failure(&answered));
        assert!(
            answered.extensions().get::<FailedSide>().is_some(),
            "the side's worker is named"
        );
        ledger.settle(&mut answered, workers.workers(), [&prefill, &decode]);
        assert!(
            !ledger.admits(prefill.as_ref()),
            "the prefill worker that answered is out"
        );
        assert!(ledger.admits(decode.as_ref()), "its decode partner is not");
        assert!(
            !is_retryable_response(&answered),
            "no other prefill worker: the worker's own answer is the client's"
        );

        let other_decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://decode-2:30000")
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::TokenSpeed)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        let ledger = AttemptLedger::default();
        let mut answered = pd_side_error(
            PdSide::Decode,
            metrics_labels::CONNECTION_GRPC,
            &tonic::Status::internal("engine died"),
            &workers,
        );
        assert_eq!(
            code(&answered).as_deref(),
            Some("decode_worker_failed_to_start")
        );
        ledger.settle(
            &mut answered,
            workers.workers(),
            [&prefill, &decode, &other_decode],
        );
        assert!(!ledger.admits(decode.as_ref()));
        assert!(ledger.admits(prefill.as_ref()));
        assert!(ledger.admits(other_decode.as_ref()));
        assert!(
            is_retryable_response(&answered),
            "the other decode worker takes the request"
        );

        let refused = pd_side_error(
            PdSide::Decode,
            metrics_labels::CONNECTION_GRPC,
            &tonic::Status::unavailable("the engine is busy"),
            &workers,
        );
        assert_eq!(refused.status(), http::StatusCode::SERVICE_UNAVAILABLE);
        assert!(!is_definitive_failure(&refused));
        assert!(refused.extensions().get::<FailedSide>().is_none());
        assert!(is_retryable_response(&refused));
    }

    #[test]
    fn a_spent_sidecar_budget_is_not_retried_but_a_fast_sidecar_failure_is() {
        use crate::routers::common::retry::is_retryable_response;

        let start = |status: tonic::Status| {
            start_failure_response(
                &status,
                "execute_single",
                "Failed to start generation",
                "start_generation_failed",
            )
        };

        let timed_out = start(tonic::Status::unavailable(
            "sidecar_timeout: no result for job ef684cf9 within 300000 ms",
        ));
        assert_eq!(timed_out.status(), http::StatusCode::SERVICE_UNAVAILABLE);
        assert!(!is_retryable_response(&timed_out));

        for message in [
            "sidecar_overloaded: 8 jobs queued (cap 8)",
            "sidecar_unavailable: connection refused",
            "sidecar_protocol: undecodable result",
            "sidecar_push_failed: ConnectionResetError: reset",
            "worker is saturated",
        ] {
            let failed = start(tonic::Status::unavailable(message));
            assert_eq!(failed.status(), http::StatusCode::SERVICE_UNAVAILABLE);
            assert!(is_retryable_response(&failed), "{message}");
        }

        let rejected = start(tonic::Status::invalid_argument(
            "sidecar_timeout mentioned in a client error",
        ));
        assert_eq!(rejected.status(), http::StatusCode::BAD_REQUEST);
        assert!(!is_retryable_response(&rejected));
    }

    #[test]
    fn pd_fanout_width_applies_to_multi_sample_text_requests_on_parallel_pd() {
        let tokenspeed = PdProtocol::for_runtime(RuntimeType::TokenSpeed).unwrap();
        assert_eq!(
            pd_fanout_width(&tokenspeed_request(3, None), tokenspeed),
            Some(3)
        );
        assert_eq!(
            pd_fanout_width(&tokenspeed_request(1, None), tokenspeed),
            None
        );
        assert_eq!(
            pd_fanout_width(&tokenspeed_request(0, None), tokenspeed),
            None
        );

        let sglang = ProtoGenerateRequest::Sglang(Box::new(sglang::GenerateRequest {
            request_id: "req".to_string(),
            sampling_params: Some(sglang::SamplingParams {
                n: 2,
                ..Default::default()
            }),
            ..Default::default()
        }));
        assert_eq!(
            pd_fanout_width(
                &sglang,
                PdProtocol::for_runtime(RuntimeType::Sglang).unwrap()
            ),
            Some(2)
        );

        let mut multimodal = tokenspeed_request(3, None);
        if let ProtoGenerateRequest::TokenSpeed(req) = &mut multimodal {
            req.mm_inputs = Some(ts::MultimodalInputs::default());
        }
        assert_eq!(pd_fanout_width(&multimodal, tokenspeed), None);

        let vllm = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            request_id: "req".to_string(),
            sampling_params: Some(vllm::SamplingParams {
                n: 3,
                ..Default::default()
            }),
            ..Default::default()
        }));
        assert_eq!(
            pd_fanout_width(&vllm, PdProtocol::for_runtime(RuntimeType::Vllm).unwrap()),
            None
        );
    }

    #[test]
    fn fan_out_pd_request_gives_each_sample_its_own_id_seed_and_room() {
        let request = tokenspeed_request(3, Some(7));
        let mut next_room = 100;
        let subs = fan_out_pd_request(&request, 3, |sub| {
            sub.set_kv_bootstrap_info("prefill".to_string(), 8998, next_room);
            next_room += 1;
        });
        assert_eq!(subs.len(), 3);
        let mut rooms = Vec::new();
        for (i, sub) in subs.iter().enumerate() {
            assert_eq!(sub.request_id(), format!("req-{i}"));
            assert_eq!(sub.sampling_n(), 1);
            let ProtoGenerateRequest::TokenSpeed(req) = sub else {
                panic!("sub-request changed runtime");
            };
            let params = req.sampling_params.as_ref().unwrap();
            assert_eq!(params.sampling_seed, Some(7 + i as u64));
            rooms.push(req.kv_bootstrap_info.as_ref().unwrap().bootstrap_room);
        }
        assert_eq!(rooms, vec![100, 101, 102]);
        assert_eq!(request.sampling_n(), 3);
    }

    #[test]
    fn fan_out_pd_request_leaves_an_unset_seed_unset() {
        for sub in &fan_out_pd_request(&tokenspeed_request(2, None), 2, |_| {}) {
            let ProtoGenerateRequest::TokenSpeed(req) = sub else {
                panic!("sub-request changed runtime");
            };
            assert_eq!(req.sampling_params.as_ref().unwrap().sampling_seed, None);
        }
    }

    #[test]
    fn plan_sub_requests_counts_fanned_out_samples() {
        let workers = tokenspeed_pair();
        let fanned = ExecutionPlan::PrefillDecode(tokenspeed_request(4, None));
        assert_eq!(plan_sub_requests(&fanned, Some(&workers)), 4);
        let (ids, complete) = trace_engine_ids(&mut fanned.clone(), Some(&workers));
        let dispatched: Vec<_> = fan_out_pd_request(&tokenspeed_request(4, None), 4, |_| {})
            .iter()
            .map(|request| request.request_id().to_owned())
            .collect();
        assert_eq!(ids, dispatched);
        assert!(complete);
        let (ids, complete) = trace_engine_ids(
            &mut ExecutionPlan::PrefillDecode(tokenspeed_request(33, None)),
            Some(&workers),
        );
        assert_eq!(ids.len(), 32);
        assert!(!complete);
        assert_eq!(plan_sub_requests(&fanned, None), 1);

        let plain = ExecutionPlan::PrefillDecode(tokenspeed_request(1, None));
        assert_eq!(plan_sub_requests(&plain, Some(&workers)), 1);

        let batch = ExecutionPlan::Batch {
            kind: ExecutionPlanKind::PrefillDecode,
            shared_request_id: "cmpl-1".to_string(),
            requests: vec![tokenspeed_request(2, None), tokenspeed_request(1, None)],
        };
        assert_eq!(plan_sub_requests(&batch, Some(&workers)), 3);
    }

    pub(crate) fn never_answers() -> SideDispatch {
        Box::pin(std::future::pending())
    }

    pub(crate) fn fails_now(message: &'static str) -> SideDispatch {
        Box::pin(async move { Err(tonic::Status::deadline_exceeded(message)) })
    }

    pub(crate) fn answers_after(delay: Duration) -> SideDispatch {
        Box::pin(async move {
            tokio::time::sleep(delay).await;
            Err(tonic::Status::unavailable("late side"))
        })
    }

    #[tokio::test(start_paused = true)]
    async fn a_failed_prefill_answers_without_waiting_for_the_decode_side() {
        let started = tokio::time::Instant::now();
        let outcome = dispatch_pd_sides(
            fails_now("bootstrap timeout"),
            never_answers(),
            None,
            None,
            None,
        )
        .await;

        assert_eq!(
            started.elapsed(),
            Duration::ZERO,
            "the prefill error must not wait on the decode side"
        );
        match outcome {
            PdDispatchOutcome::FailedFirst { side, error, .. } => {
                assert_eq!(side, PdSide::Prefill);
                assert_eq!(error.message(), "bootstrap timeout");
            }
            PdDispatchOutcome::Both(..) => panic!("expected a fail-fast outcome"),
        }
    }

    #[tokio::test]
    async fn a_prefill_stream_that_fails_at_once_answers_without_waiting_for_the_decode_call() {
        for (first, status) in [(Vec::new(), "13"), (vec![complete(0, "error")], "0")] {
            let (stream, _server) = scripted_stream(first, status).await;
            let prefill: SideDispatch = Box::pin(async { Ok(stream) });
            let outcome = tokio::time::timeout(
                Duration::from_secs(5),
                dispatch_pd_sides(prefill, never_answers(), None, None, None),
            )
            .await
            .expect("the prefill's failure must not wait on the decode call");

            match outcome {
                PdDispatchOutcome::FailedFirst { side, error, .. } => {
                    assert_eq!(side, PdSide::Prefill);
                    assert_eq!(error.code(), tonic::Code::Internal);
                }
                PdDispatchOutcome::Both(..) => panic!("expected a fail-fast outcome"),
            }
        }

        let (stream, _server) = scripted_stream(vec![complete(0, "stop")], "0").await;
        let prefill: SideDispatch = Box::pin(async { Ok(stream) });
        let decode = answers_after(Duration::from_millis(200));
        match dispatch_pd_sides(prefill, decode, None, None, None).await {
            PdDispatchOutcome::Both(Ok(mut prefill), _) => {
                assert!(prefill.holds_item_ahead(), "the response stays held");
                assert!(matches!(prefill.next().await, Some(Ok(_))));
            }
            _ => panic!("a response must not fail the dispatch"),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_failed_decode_answers_without_waiting_for_the_prefill_side() {
        let outcome = dispatch_pd_sides(
            answers_after(Duration::from_secs(120)),
            fails_now("decode refused"),
            None,
            None,
            None,
        )
        .await;

        match outcome {
            PdDispatchOutcome::FailedFirst { side, error, .. } => {
                assert_eq!(side, PdSide::Decode);
                assert_eq!(error.message(), "decode refused");
            }
            PdDispatchOutcome::Both(..) => panic!("expected a fail-fast outcome"),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_decode_sides_first_item_is_pulled_ahead_while_the_prefill_dispatches() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let ends: SideDispatch =
            Box::pin(async { Ok(ProtoStream::Fanout(FanoutStream::new(Vec::new()))) });
        let prefill_dispatch = answers_after(Duration::from_secs(1));
        match dispatch_pd_sides(prefill_dispatch, ends, Some(&prefill), None, None).await {
            PdDispatchOutcome::Both(_, Ok(decode)) => assert!(decode.holds_item_ahead()),
            _ => panic!("both sides answered"),
        }
        assert_eq!(
            prefill.prefill_handed_off_ago(),
            None,
            "an end is no handoff"
        );
    }

    pub(crate) fn failure(result: StreamResult) -> tonic::Status {
        match result {
            Err(status) => status,
            Ok(_) => panic!("expected the dispatch to fail"),
        }
    }

    fn three_second_bound() -> PrefillBound {
        bound_from(Instant::now(), Duration::from_secs(3))
    }

    fn bound_from(dispatched: Instant, bound: Duration) -> PrefillBound {
        PrefillBound::of(bound, dispatched).expect("a bound within the clock's range")
    }

    fn encode_race(prefill: &Arc<dyn Worker>, watch: EncodeWatch) -> EncodeRace {
        EncodeRace {
            watch,
            worker: Arc::clone(prefill),
            connection: metrics_labels::CONNECTION_GRPC,
            request_id: "chatcmpl-encode-failed".to_string(),
        }
    }

    fn encode_watch() -> (EncodeWatch, watch::Sender<Option<EncodeDispatchFailure>>) {
        encode_watch_for(Arc::from([]))
    }

    fn encode_watch_for(
        encoders: Arc<[Arc<dyn Worker>]>,
    ) -> (EncodeWatch, watch::Sender<Option<EncodeDispatchFailure>>) {
        let (failed_tx, failed_rx) = watch::channel(None);
        (EncodeWatch::new(failed_rx, encoders), failed_tx)
    }

    #[tokio::test(start_paused = true)]
    async fn prepared_retry_ends_at_layout_or_definitive_prefill_failure() {
        let workers = tokenspeed_pair();
        let (watch, tx) = encode_watch();
        let mut race = encode_race(workers.prefill_worker().unwrap(), watch);
        let at = tokio::time::Instant::now() + Duration::from_secs(1);
        let deadline = PreparedDeadline {
            layout: at,
            request: None,
        };
        tx.send_replace(Some(EncodeDispatchFailure::Refused {
            encoder: "refused".into(),
            reason: "unavailable".into(),
        }));
        let layout: SideDispatch =
            Box::pin(async { Ok(ProtoStream::Fanout(FanoutStream::new(Vec::new()))) });
        assert!(matches!(
            await_prepared_prefill(layout, &mut race, deadline).await,
            Ok(Ok(_))
        ));
        let failed: SideDispatch = Box::pin(async { Err(tonic::Status::internal("scheduler")) });
        assert!(
            matches!(await_prepared_prefill(failed, &mut race, deadline).await, Ok(Err(error)) if error.code() == tonic::Code::Internal)
        );
        assert!(
            matches!(await_prepared_prefill(never_answers(), &mut race, deadline).await, Err(FailedEncode(url)) if url == "refused")
        );
    }

    fn assert_encode_timeout(workers: &WorkerSelection, status: &tonic::Status, code: &str) {
        assert!(is_encode_dispatch_failure(status));
        let conn = metrics_labels::CONNECTION_GRPC;
        let response = pd_side_error(PdSide::Prefill, conn, status, workers);
        assert_eq!(response.status(), http::StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(response.headers()[error::HEADER_X_SMG_ERROR_CODE], code);
        assert!(!is_retryable_response(&response));
    }

    #[tokio::test(start_paused = true)]
    async fn prepared_retry_preserves_the_worker_verdict_at_the_deadline() {
        let workers = tokenspeed_pair();
        let (watch, tx) = encode_watch();
        let mut race = encode_race(workers.prefill_worker().unwrap(), watch);
        let request = RequestDeadline::after(Duration::from_millis(100));
        let at = request.at();
        let limits = PreparedDeadline {
            layout: at,
            request: Some(request),
        };
        let local = PreparedDeadline {
            layout: at,
            request: None,
        };
        let silent = |deadline| -> SideDispatch {
            let worker = Arc::clone(workers.prefill_worker().unwrap());
            let mut bound = bound_from(
                Instant::now() - Duration::from_millis(100),
                Duration::from_millis(50),
            );
            bound.prepared = Some(deadline);
            Box::pin(async move { first_media_prompt(&worker, bound, never_answers()).await })
        };
        let early = await_prepared_prefill(silent(local), &mut race, local).await;
        assert!(matches!(early, Ok(Err(s)) if is_prefill_silence(&s)));
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let timeout =
            EncodeDispatchFailure::Status(Box::new(tonic::Status::deadline_exceeded("ack")));
        let refused = EncodeDispatchFailure::Refused {
            encoder: "refused".into(),
            reason: "unavailable".into(),
        };
        // The encoder RPC can expire a fraction of a millisecond before the layout timer.
        tokio::time::advance(Duration::from_micros(99_500)).await;
        for reply in [Some(refused), Some(timeout), None] {
            let cascade = matches!(reply, Some(EncodeDispatchFailure::Refused { .. }));
            tx.send_replace(reply);
            let failed: SideDispatch = Box::pin(async { Err(tonic::Status::not_found("prefill")) });
            let result =
                tokio::time::timeout_at(at, await_prepared_prefill(failed, &mut race, limits))
                    .await;
            let Ok(Ok(Err(status))) = result else {
                panic!("expected a terminal verdict")
            };
            if cascade {
                use smg_grpc_client::h2::{Error, Reason};

                assert_encode_timeout(&workers, &status, "call_upstream_timeout");
                let reset = tonic::Status::from_error(Box::new(Error::from(Reason::CANCEL)));
                let failed: SideDispatch = Box::pin(async move { Err(reset) });
                let result = await_prepared_prefill(failed, &mut race, limits).await;
                assert!(matches!(result, Ok(Err(s)) if is_transport_failure(&s)));
            } else {
                assert_eq!(status.code(), tonic::Code::NotFound);
            }
            for (deadline, code) in [(local, "prepared_input"), (limits, "call_upstream_timeout")] {
                for prefill in [never_answers(), silent(deadline)] {
                    let Ok(Err(status)) =
                        await_prepared_prefill(prefill, &mut race, deadline).await
                    else {
                        panic!("expected layout timeout")
                    };
                    assert_encode_timeout(&workers, &status, code);
                }
            }
        }
        let rendered = recorder.handle().render();
        assert!(!rendered.contains("smg_worker_errors_total"), "{rendered}");
        let (layout, rx) = oneshot::channel();
        layout.send(vec![7]).unwrap();
        let mut decode = ProtoGenerateRequest::Sglang(Box::default());
        let error = limits.attach(rx, &mut decode).await.unwrap_err();
        assert!(smg_grpc_client::is_request_timeout(&error));
        assert!(decode.as_sglang().prepared_input.is_empty());
        tx.send_replace(Some(encoder_media_fault(
            smg_grpc_client::WorkerMediaFault::Client,
            "invalid_multimodal_request",
            "bad image",
        )));
        assert!(
            matches!(await_prepared_prefill(never_answers(), &mut race, limits).await, Ok(Err(s)) if s.code() == tonic::Code::InvalidArgument)
        );
    }

    async fn encode_fails_after(
        after: Duration,
        failed_tx: watch::Sender<Option<EncodeDispatchFailure>>,
    ) {
        tokio::time::sleep(after).await;
        let _ = failed_tx.send(Some(EncodeDispatchFailure::Transport(
            "connect to encode worker grpc://encode:30002 failed: connection refused".to_string(),
        )));
    }

    #[tokio::test(start_paused = true)]
    async fn a_pd_dispatch_whose_encode_dispatch_failed_is_given_up_on_at_once() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let (watch, failed_tx) = encode_watch();
        let started = tokio::time::Instant::now();
        let (outcome, ()) = tokio::join!(
            dispatch_pd_sides(
                never_answers(),
                never_answers(),
                None,
                Some(encode_race(&prefill, watch)),
                None,
            ),
            encode_fails_after(Duration::from_millis(200), failed_tx),
        );
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_millis(200) && elapsed < Duration::from_secs(1),
            "given up on at the encode's failure: {elapsed:?}"
        );
        let PdDispatchOutcome::FailedFirst {
            side,
            error,
            partner,
        } = outcome
        else {
            panic!("the prefill side's verdict, the decode dispatch as its partner");
        };
        assert_eq!(side, PdSide::Prefill);
        drop(partner);
        assert_eq!(error.code(), tonic::Code::FailedPrecondition);
        assert!(is_encode_dispatch_failure(&error), "{error:?}");
        assert!(!is_prefill_silence(&error));
        assert!(error.message().contains("connection refused"), "{error:?}");

        let response = pd_side_error(
            PdSide::Prefill,
            metrics_labels::CONNECTION_GRPC,
            &error,
            &workers,
        );
        assert_eq!(response.status(), http::StatusCode::BAD_GATEWAY);
        assert_eq!(
            response
                .headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .and_then(|value| value.to_str().ok()),
            Some("encode_dispatch_failed")
        );
        assert!(
            response.extensions().get::<FailedSide>().is_none(),
            "the prefill worker is not the failed side"
        );
        assert!(
            !is_retryable_response(&response),
            "the plan's encode jobs are spent: no replay"
        );
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("a body");
        let body = String::from_utf8_lossy(&body);
        assert!(
            body.contains("encode_dispatch_failed")
                && !body.contains("encode:30002")
                && !body.contains("connection refused"),
            "the client learns the code, not the worker or the failure's words: {body}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn an_encode_dispatch_failure_after_the_prefill_answered_still_ends_the_dispatch() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let (watch, failed_tx) = encode_watch();
        let answered: SideDispatch =
            Box::pin(async { Ok(ProtoStream::Fanout(FanoutStream::new(Vec::new()))) });
        let started = tokio::time::Instant::now();
        let (outcome, ()) = tokio::join!(
            dispatch_pd_sides(
                answered,
                never_answers(),
                Some(&prefill),
                Some(encode_race(&prefill, watch)),
                None,
            ),
            encode_fails_after(Duration::from_millis(200), failed_tx),
        );
        assert!(started.elapsed() < Duration::from_secs(1));
        match outcome {
            PdDispatchOutcome::FailedFirst { side, error, .. } => {
                assert_eq!(side, PdSide::Prefill);
                assert!(is_encode_dispatch_failure(&error), "{error:?}");
            }
            PdDispatchOutcome::Both(..) => panic!("the decode side had not answered"),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_encode_dispatch_failure_after_the_decode_answered_ends_the_dispatch_with_both_in() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let (watch, failed_tx) = encode_watch();
        let answered: SideDispatch =
            Box::pin(async { Ok(ProtoStream::Fanout(FanoutStream::new(Vec::new()))) });
        let (outcome, ()) = tokio::join!(
            dispatch_pd_sides(
                never_answers(),
                answered,
                None,
                Some(encode_race(&prefill, watch)),
                None,
            ),
            encode_fails_after(Duration::from_millis(200), failed_tx),
        );
        match outcome {
            PdDispatchOutcome::Both(Err(error), Ok(_decode)) => {
                assert!(is_encode_dispatch_failure(&error), "{error:?}");
            }
            _ => panic!("the prefill's encode verdict beside the decode's answer"),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_first_failed_encode_send_is_published_while_a_sibling_is_still_pending() {
        let (mut watch, failed_tx) = encode_watch();
        let outcomes: FuturesUnordered<EncodeSend> = FuturesUnordered::new();
        outcomes.push(Box::pin(async {
            Err(EncodeDispatchFailure::Transport(
                "connect to encode worker grpc://encode:30002 failed: connection refused"
                    .to_string(),
            ))
        }));
        outcomes.push(Box::pin(std::future::pending()));
        let (first, ()) = tokio::join!(
            tokio::time::timeout(
                Duration::from_secs(1),
                encode_dispatch_failed(Some(&mut watch))
            ),
            async {
                let _ = tokio::time::timeout(
                    Duration::from_secs(2),
                    supervise_encode_sends(outcomes, failed_tx),
                )
                .await;
            },
        );
        let first = first.expect("published before the pending sibling ends");
        assert!(first.to_string().contains("connection refused"), "{first}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_prefill_dispatch_behind_a_taken_encode_is_judged_by_its_bound_as_before() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let (watch, supervisor) = encode_watch();
        drop(supervisor);
        let started = tokio::time::Instant::now();
        let result = dispatch_prefill_within(
            PrefillWait {
                bound: Some(three_second_bound()),
                encode: Some(watch),
            },
            never_answers(),
            Some(prefill),
            None,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-encode-taken".to_string(),
            256,
        )
        .await;
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_secs(3) && elapsed < Duration::from_secs(4),
            "{elapsed:?}"
        );
        assert!(is_prefill_silence(&failure(result)));
    }

    #[tokio::test(start_paused = true)]
    async fn a_prefill_dispatch_behind_a_failed_encode_is_not_judged_silent_past_its_bound() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let (watch, supervisor) = encode_watch();
        let mut dispatch = Box::pin(dispatch_prefill_within(
            PrefillWait {
                bound: Some(three_second_bound()),
                encode: Some(watch),
            },
            never_answers(),
            Some(prefill),
            None,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-encode-failed-retired".to_string(),
            256,
        ));
        assert!(
            tokio::time::timeout(Duration::from_millis(1), &mut dispatch)
                .await
                .is_err(),
            "in flight before the failure"
        );
        supervisor
            .send(Some(EncodeDispatchFailure::Transport(
                "encode worker refused".to_string(),
            )))
            .expect("the dispatch holds the watch");
        tokio::time::advance(Duration::from_secs(30)).await;
        assert!(
            tokio::time::timeout(Duration::from_millis(1), &mut dispatch)
                .await
                .is_err(),
            "the retired call is awaited as it is, past its bound"
        );
        assert!(
            supervisor.is_closed(),
            "the retired call has let go of the watch"
        );
        let mut unbound = Box::pin(dispatch_prefill_within(
            PrefillWait {
                bound: None,
                encode: Some(EncodeWatch::new(supervisor.subscribe(), Arc::from([]))),
            },
            never_answers(),
            None,
            None,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-encode-failed-retired".to_string(),
            256,
        ));
        assert!(
            tokio::time::timeout(Duration::from_millis(1), &mut unbound)
                .await
                .is_err(),
            "the retired call is awaited as it is"
        );
        assert!(
            supervisor.is_closed(),
            "without a bound the retired call has let go of the watch too"
        );
    }

    #[test]
    fn a_prefill_side_behind_an_encode_watch_is_dropped_when_its_decode_partner_fails_first() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime");
            rt.block_on(async {
                let workers = tokenspeed_pair();
                let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
                // One failure short of opening: a sampled failure opens it.
                for _ in 1..CircuitBreakerConfig::default().failure_threshold {
                    prefill.record_circuit_breaker_outcome(false);
                }
                let ledger = AttemptLedger::default();
                let request = ProtoGenerateRequest::TokenSpeed(Box::new(ts::GenerateRequest {
                    request_id: "chatcmpl-decode-failed-first".to_string(),
                    encode_bootstrap_info: Some(ts::EncodeBootstrapInfo {
                        items: vec![ts::EncodeItemBootstrapInfo::default()],
                    }),
                    ..Default::default()
                }));
                let sides = PdSides::of(&workers, &ledger, &request, false);
                let (watch, supervisor) = encode_watch();
                let (send, mut send_ended) = oneshot::channel::<()>();
                let mut supervised = Box::pin(supervise_encode_sends(
                    Box::pin(futures::stream::once(async move {
                        let _send = send;
                        std::future::pending().await
                    })),
                    supervisor.clone(),
                ));
                let (late_failure, call) = oneshot::channel::<tonic::Status>();

                let outcome = dispatch_pd_sides(
                    Box::pin(dispatch_prefill_within(
                        PrefillWait {
                            bound: None,
                            encode: Some(watch.clone()),
                        },
                        Box::pin(async move { Err(call.await.expect("the late failure")) }),
                        Some(Arc::clone(&prefill)),
                        workers.decode_worker().cloned(),
                        metrics_labels::CONNECTION_GRPC,
                        "chatcmpl-decode-failed-first".to_string(),
                        256,
                    )),
                    Box::pin(async {
                        tokio::task::yield_now().await;
                        Err(tonic::Status::unavailable("decode refused"))
                    }),
                    None,
                    Some(encode_race(&prefill, watch.clone())),
                    None,
                )
                .await;
                let PdDispatchOutcome::FailedFirst {
                    side,
                    error,
                    partner,
                } = outcome
                else {
                    panic!("the decode side's failure, its partner still dispatching");
                };
                assert_eq!(side, PdSide::Decode);
                parallel_side_failed_first(&sides, side, &error, partner);

                assert!(
                    late_failure
                        .send(tonic::Status::unavailable("prefill failed late"))
                        .is_err(),
                    "the pending prefill call is dropped: nothing awaits its late failure"
                );
                assert_eq!(
                    supervisor.receiver_count(),
                    1,
                    "the attempt has left no copy of the watch behind"
                );
                assert!(
                    tokio::time::timeout(Duration::from_millis(10), &mut supervised)
                        .await
                        .is_err(),
                    "the sends stay in flight while the request holds the watch"
                );
                assert!(
                    prefill.circuit_breaker_can_execute(),
                    "no failure is sampled on the prefill worker"
                );

                drop(watch);
                tokio::time::timeout(Duration::from_secs(5), supervised)
                    .await
                    .expect("the supervisor ends with the request");
                assert_eq!(
                    send_ended.try_recv(),
                    Err(oneshot::error::TryRecvError::Closed),
                    "the send in flight is dropped with the supervisor"
                );

                let (awaited, call) = oneshot::channel::<()>();
                parallel_side_failed_first(
                    &PdSides::of(&workers, &ledger, &tokenspeed_request(1, None), false),
                    PdSide::Decode,
                    &error,
                    Box::pin(async move {
                        let _call = call;
                        std::future::pending().await
                    }),
                );
                assert!(
                    !awaited.is_closed(),
                    "with no encode watch the prefill side is retired: its call is still awaited"
                );
            });
        });
        let rendered = handle.render();
        assert!(
            !rendered.lines().any(|line| {
                line.starts_with("smg_worker_errors_total{")
                    && line.contains(r#"worker_type="prefill""#)
            }),
            "no dispatch failure is counted on the prefill worker: {rendered}"
        );
    }

    #[test]
    fn the_encode_verdict_is_neither_a_silence_nor_a_sides_fault() {
        let status = tonic::Status::failed_precondition(format!(
            "{ENCODE_DISPATCH_FAILED_MESSAGE} (dispatch): encode worker refused"
        ));
        assert!(is_encode_dispatch_failure(&status));
        assert!(!is_prefill_silence(&status));
        assert!(!is_decode_silence(&status));
        assert!(!is_encode_dispatch_failure(
            &tonic::Status::failed_precondition("the engine's own precondition")
        ));
        let response = encode_dispatch_failure_response();
        assert_eq!(response.status(), http::StatusCode::BAD_GATEWAY);
        assert!(!is_retryable_response(&response));
    }

    #[tokio::test]
    async fn a_prefill_first_response_wait_ends_on_a_reported_encode_dispatch_failure() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let (watch, failed_tx) = encode_watch();
        encode_fails_after(Duration::ZERO, failed_tx).await;
        let mut stream = ProtoStream::Fanout(FanoutStream::new(Vec::new()))
            .tracked_prefill_side_booked(Arc::clone(&prefill), PrefillTicket::book(&prefill, 256));
        let status = first_prefill_response_within(
            &mut stream,
            PrefillWait {
                bound: Some(three_second_bound()),
                encode: Some(watch),
            },
            Some(&prefill),
            None,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-encode-failed-late",
            256,
        )
        .await
        .expect_err("the encode verdict, not the stream's end");
        assert!(is_encode_dispatch_failure(&status), "{status:?}");
        assert!(status.message().contains("(first_response)"), "{status:?}");
        assert!(!is_prefill_silence(&status) && !is_decode_silence(&status));
    }

    #[tokio::test]
    async fn a_prefill_first_response_wait_without_a_bound_still_ends_on_an_encode_failure() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let (watch, failed_tx) = encode_watch();
        encode_fails_after(Duration::ZERO, failed_tx).await;
        let mut stream = ProtoStream::Fanout(FanoutStream::new(Vec::new()))
            .tracked_prefill_side_booked(Arc::clone(&prefill), PrefillTicket::book(&prefill, 256));
        let status = first_prefill_response_within(
            &mut stream,
            PrefillWait {
                bound: None,
                encode: Some(watch),
            },
            Some(&prefill),
            None,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-encode-failed-rule-off",
            256,
        )
        .await
        .expect_err("the encode verdict, not the stream's end");
        assert!(is_encode_dispatch_failure(&status), "{status:?}");
        assert!(status.message().contains("(first_response)"), "{status:?}");
    }

    #[tokio::test]
    async fn a_prefill_first_response_wait_without_a_bound_or_a_watch_reads_nothing() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let mut stream = ProtoStream::Fanout(FanoutStream::new(Vec::new()))
            .tracked_prefill_side_booked(Arc::clone(&prefill), PrefillTicket::book(&prefill, 256));
        let first = first_prefill_response_within(
            &mut stream,
            PrefillWait {
                bound: None,
                encode: None,
            },
            Some(&prefill),
            None,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-plain-pd-rule-off",
            256,
        )
        .await
        .expect("no verdict without a bound or a watch");
        assert!(matches!(first, FirstItem::Response), "{first:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_replay_races_the_watch_the_first_attempt_left() {
        let (first_attempts_watch, failed_tx) = encode_watch();
        let mut carried = Some(first_attempts_watch);
        let mut request = tokenspeed_request(1, None);
        let (cleanups, deadline) = prepare_epd_attempt(
            &mut request,
            &tokenspeed_pair(),
            None,
            &mut carried,
            &mut classic_ahead(&tokenspeed_pair()),
            &AttemptLedger::default(),
        )
        .await
        .expect("nothing to encode");
        assert!(cleanups.is_none(), "no push plan, nothing to disarm");
        assert!(deadline.is_none());
        let mut watch = carried
            .clone()
            .expect("the first attempt's watch stands for the replay");
        let started = tokio::time::Instant::now();
        let (failure, ()) = tokio::join!(
            encode_dispatch_failed(Some(&mut watch)),
            encode_fails_after(Duration::from_millis(200), failed_tx),
        );
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_millis(200) && elapsed < Duration::from_secs(1),
            "the replay's wait ends at the first attempt's encode failure: {elapsed:?}"
        );
        assert!(
            failure.to_string().contains("connection refused"),
            "{failure}"
        );
    }

    fn encoder_media_fault(
        fault: smg_grpc_client::WorkerMediaFault,
        code: &'static str,
        message: &str,
    ) -> EncodeDispatchFailure {
        let base = match fault {
            smg_grpc_client::WorkerMediaFault::Client => tonic::Status::invalid_argument(message),
            smg_grpc_client::WorkerMediaFault::Transient => tonic::Status::unavailable(message),
        };
        let status = smg_grpc_client::stamp_media_code(fault.stamp(base), code);
        EncodeDispatchFailure::Status(Box::new(status))
    }

    #[tokio::test]
    async fn encoder_client_media_verdicts_preserve_status_while_infra_stays_502() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));

        let client_fault = encoder_media_fault(
            smg_grpc_client::WorkerMediaFault::Client,
            "invalid_multimodal_request",
            "Video preprocessing failed: expected aspect ratio < 200:1",
        );
        let verdict = encode_failure_verdict(&prefill, "req-client", &client_fault, "dispatch");
        assert!(is_encode_dispatch_failure(&verdict), "{verdict:?}");
        let resp = pd_side_error(
            PdSide::Prefill,
            metrics_labels::CONNECTION_GRPC,
            &verdict,
            &workers,
        );
        assert_eq!(resp.status(), http::StatusCode::BAD_REQUEST);
        assert_eq!(
            resp.headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .and_then(|v| v.to_str().ok()),
            Some("invalid_multimodal_request")
        );
        assert!(!is_retryable_response(&resp));
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(
            String::from_utf8_lossy(&body).contains("expected aspect ratio < 200:1"),
            "{body:?}"
        );

        let transient_fault = encoder_media_fault(
            smg_grpc_client::WorkerMediaFault::Transient,
            "media_fetch_failed",
            "dns lookup failed for https://origin.invalid/a.png",
        );
        let verdict =
            encode_failure_verdict(&prefill, "req-transient", &transient_fault, "dispatch");
        assert!(is_encode_dispatch_failure(&verdict), "{verdict:?}");
        let resp = pd_side_error(
            PdSide::Prefill,
            metrics_labels::CONNECTION_GRPC,
            &verdict,
            &workers,
        );
        assert_eq!(resp.status(), http::StatusCode::BAD_GATEWAY);
        assert_eq!(
            resp.headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .and_then(|v| v.to_str().ok()),
            Some("media_fetch_failed")
        );
        assert!(!is_retryable_response(&resp));

        let invalid = EncodeDispatchFailure::Status(Box::new(tonic::Status::invalid_argument(
            "too many images: 20 > 10",
        )));
        let verdict = encode_failure_verdict(&prefill, "req-invalid", &invalid, "dispatch");
        assert!(is_encode_dispatch_failure(&verdict), "{verdict:?}");
        let resp = pd_side_error(
            PdSide::Prefill,
            metrics_labels::CONNECTION_GRPC,
            &verdict,
            &workers,
        );
        assert_eq!(resp.status(), http::StatusCode::BAD_REQUEST);
        assert_eq!(
            resp.headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .and_then(|v| v.to_str().ok()),
            Some("invalid_request")
        );
        assert!(!is_retryable_response(&resp));

        for infra in [
            EncodeDispatchFailure::Status(Box::new(tonic::Status::internal("cuda oom"))),
            EncodeDispatchFailure::Status(Box::new(tonic::Status::unavailable("shutting down"))),
            EncodeDispatchFailure::Transport("connection refused".into()),
        ] {
            let verdict = encode_failure_verdict(&prefill, "req-infra", &infra, "dispatch");
            assert!(is_encode_dispatch_failure(&verdict), "{verdict:?}");
            let resp = pd_side_error(
                PdSide::Prefill,
                metrics_labels::CONNECTION_GRPC,
                &verdict,
                &workers,
            );
            assert_eq!(resp.status(), http::StatusCode::BAD_GATEWAY);
            assert_eq!(
                resp.headers()
                    .get(error::HEADER_X_SMG_ERROR_CODE)
                    .and_then(|v| v.to_str().ok()),
                Some("encode_dispatch_failed")
            );
            assert!(!is_retryable_response(&resp));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn prefill_cascading_abort_waits_briefly_for_typed_encode_failure() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let (watch, failed_tx) = encode_watch();
        let prefill_abort: SideDispatch = Box::pin(async {
            Err(tonic::Status::internal(
                "Failed to register receive URL with encoder: 404",
            ))
        });
        let (outcome, ()) = tokio::join!(
            dispatch_pd_sides(
                prefill_abort,
                never_answers(),
                None,
                Some(encode_race(&prefill, watch)),
                None,
            ),
            async move {
                tokio::time::sleep(Duration::from_millis(25)).await;
                let _ = failed_tx.send(Some(encoder_media_fault(
                    smg_grpc_client::WorkerMediaFault::Client,
                    "invalid_multimodal_request",
                    "image decode error: invalid PNG",
                )));
            }
        );
        let PdDispatchOutcome::FailedFirst { side, error, .. } = outcome else {
            panic!("expected FailedFirst with encoder verdict");
        };
        assert_eq!(side, PdSide::Prefill);
        assert!(is_encode_dispatch_failure(&error), "{error:?}");
        assert_eq!(error.code(), tonic::Code::InvalidArgument);
        let resp = pd_side_error(
            PdSide::Prefill,
            metrics_labels::CONNECTION_GRPC,
            &error,
            &workers,
        );
        assert_eq!(resp.status(), http::StatusCode::BAD_REQUEST);
        assert_eq!(
            resp.headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .and_then(|v| v.to_str().ok()),
            Some("invalid_multimodal_request")
        );
    }

    #[tokio::test(start_paused = true)]
    async fn decode_layout_export_cancel_waits_for_typed_encode_failure() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));

        for prefill_opened_stream in [false, true] {
            let (watch, failed_tx) = encode_watch();
            let prefill_call: SideDispatch = if prefill_opened_stream {
                Box::pin(async { Ok(ProtoStream::Fanout(FanoutStream::new(Vec::new()))) })
            } else {
                never_answers()
            };
            let decode_cancel: SideDispatch = Box::pin(async move {
                if prefill_opened_stream {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                Err(tonic::Status::cancelled("P layout export failed"))
            });
            let (outcome, ()) = tokio::join!(
                dispatch_pd_sides(
                    prefill_call,
                    decode_cancel,
                    None,
                    Some(encode_race(&prefill, watch)),
                    None,
                ),
                async move {
                    tokio::time::sleep(Duration::from_millis(25)).await;
                    let _ = failed_tx.send(Some(encoder_media_fault(
                        smg_grpc_client::WorkerMediaFault::Client,
                        "media_too_large",
                        "video exceeds size cap",
                    )));
                }
            );
            let PdDispatchOutcome::FailedFirst { side, error, .. } = outcome else {
                panic!(
                    "expected FailedFirst with encoder verdict (opened={prefill_opened_stream})"
                );
            };
            assert_eq!(side, PdSide::Prefill);
            assert!(is_encode_dispatch_failure(&error), "{error:?}");
            let resp = pd_side_error(
                PdSide::Prefill,
                metrics_labels::CONNECTION_GRPC,
                &error,
                &workers,
            );
            assert_eq!(resp.status(), http::StatusCode::BAD_REQUEST);
            assert_eq!(
                resp.headers()
                    .get(error::HEADER_X_SMG_ERROR_CODE)
                    .and_then(|v| v.to_str().ok()),
                Some("media_too_large")
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn prefill_failure_after_clean_encode_returns_without_grace_delay() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let (watch, failed_tx) = encode_watch();
        drop(failed_tx); // supervisor completed with Ok
        let started = tokio::time::Instant::now();
        let prefill_err: SideDispatch = Box::pin(async { Err(tonic::Status::internal("boom")) });
        let outcome = dispatch_pd_sides(
            prefill_err,
            never_answers(),
            None,
            Some(encode_race(&prefill, watch)),
            None,
        )
        .await;
        assert!(started.elapsed() < Duration::from_millis(10));
        let PdDispatchOutcome::FailedFirst { side, error, .. } = outcome else {
            panic!("expected prefill error");
        };
        assert_eq!(side, PdSide::Prefill);
        assert!(!is_encode_dispatch_failure(&error));
        assert_eq!(error.code(), tonic::Code::Internal);
    }

    #[tokio::test]
    async fn first_prefill_failure_waits_for_typed_encode_failure() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        for bound in [Some(three_second_bound()), None] {
            let (watch, failed_tx) = encode_watch();
            let (stream, _server) = scripted_stream(Vec::new(), "13").await;
            let mut stream = stream.tracked_prefill_side_booked(
                Arc::clone(&prefill),
                PrefillTicket::book(&prefill, 256),
            );
            let (result, ()) = tokio::join!(
                first_prefill_response_within(
                    &mut stream,
                    PrefillWait {
                        bound,
                        encode: Some(watch),
                    },
                    Some(&prefill),
                    None,
                    metrics_labels::CONNECTION_GRPC,
                    "chatcmpl-first-failure-race",
                    256,
                ),
                async move {
                    tokio::time::sleep(Duration::from_millis(25)).await;
                    let _ = failed_tx.send(Some(encoder_media_fault(
                        smg_grpc_client::WorkerMediaFault::Client,
                        "invalid_multimodal_request",
                        "corrupt image payload",
                    )));
                }
            );
            let status = result.expect_err("expected encoder verdict");
            assert!(is_encode_dispatch_failure(&status), "{status:?}");
            assert_eq!(status.code(), tonic::Code::InvalidArgument);
        }
    }

    #[tokio::test]
    async fn a_text_only_attempt_and_its_replay_race_no_watch() {
        let mut carried = None;
        let mut request = tokenspeed_request(1, None);
        for _attempt in 0..2 {
            let (cleanups, deadline) = prepare_epd_attempt(
                &mut request,
                &tokenspeed_pair(),
                None,
                &mut carried,
                &mut classic_ahead(&tokenspeed_pair()),
                &AttemptLedger::default(),
            )
            .await
            .expect("nothing to encode");
            assert!(cleanups.is_none());
            assert!(deadline.is_none());
            assert!(carried.is_none());
        }
    }

    fn prepared_epd_cap(role: WorkerType) -> String {
        let mut cap = encode::test_capability(role, 1);
        cap.bootstrap_host = "10.0.0.8".into();
        cap.bootstrap_port = 8998;
        cap.receive_endpoint = "10.0.0.9:5000".into();
        cap.ready = true;
        serde_json::to_string(&cap).expect("capability json")
    }

    fn prepared_epd_worker(role: WorkerType) -> Arc<dyn Worker> {
        use smg_worker::pd::prepared_input::CAPABILITY_LABEL;

        let cap = prepared_epd_cap(role);
        let url = format!("grpc://{}:30000", role.as_metric_label());
        Arc::new(
            BasicWorkerBuilder::new(url)
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Grpc)
                .worker_type(role)
                .label(CAPABILITY_LABEL, cap)
                .build(),
        )
    }

    pub(crate) fn prepared_image_plan(n: u32) -> PreparedInputPlan {
        use crate::routers::grpc::context::RequestContext;

        let req = Arc::new(
            serde_json::from_value(serde_json::json!({
                "model": "qwen3-vl",
                "n": n,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
                ]}]
            }))
            .expect("chat request"),
        );
        let ctx = RequestContext::for_chat(req, None, "qwen3-vl".into(), encode::test_components());
        encode::plan_prepared_input(&ctx)
            .expect("valid prepared plan")
            .expect("image produces a prepared plan")
    }

    fn prepared_workers(encoder: Arc<dyn Worker>) -> WorkerSelection {
        use crate::routers::grpc::context::EncodeWorkerAssignment;

        WorkerSelection::Disaggregated {
            encode_assignments: Some(vec![EncodeWorkerAssignment {
                item_index: 0,
                worker: encoder,
            }]),
            prefill: prepared_epd_worker(WorkerType::Prefill),
            decode: prepared_epd_worker(WorkerType::Decode).into(),
            runtime_type: RuntimeType::Sglang,
        }
    }

    #[test]
    fn pd_fanout_splits_prepared_epd_samples_with_unique_rooms_and_rids() {
        use std::collections::HashSet;

        use prost::Message as _;
        use smg_grpc_client::sglang_managed::{proto as managed_proto, LAYOUT, VERSION};

        let workers = prepared_workers(prepared_epd_worker(WorkerType::Encode));
        let prepared = prepared_image_plan(3);
        let proto_request = ProtoGenerateRequest::Sglang(Box::new(sglang::GenerateRequest {
            request_id: "epd-fan".to_string(),
            sampling_params: Some(sglang::SamplingParams {
                n: 3,
                ..Default::default()
            }),
            ..Default::default()
        }));
        let sglang_protocol = PdProtocol::for_runtime(RuntimeType::Sglang).unwrap();
        let n = pd_fanout_width(&proto_request, sglang_protocol).unwrap();
        assert_eq!(n, 3);
        let mut subs = pd_fanout_requests(&proto_request, n, &workers, None);
        let jobs = build_fanout_prepared_encodes(&mut subs, prepared, &workers).unwrap();
        assert_eq!(jobs.len(), 3);
        let mut rooms = HashSet::new();
        let mut prefill_rids = HashSet::new();
        let mut decode_rids = HashSet::new();
        for (i, sub) in subs.iter().enumerate() {
            assert_eq!(sub.request_id(), format!("epd-fan-{i}"));
            assert_eq!(sub.sampling_n(), 1);
            let ProtoGenerateRequest::Sglang(sg) = sub else {
                panic!("expected Sglang sub-request");
            };
            let control = managed_proto::PrefillStart::decode(sg.prepared_control.as_slice())
                .expect("prepared control must be stamped");
            assert_eq!(control.version, VERSION);
            assert_eq!(control.image_count, 1);
            let binding = control.binding.unwrap();
            assert_eq!(binding.layout_contract, LAYOUT);
            let room = binding.bootstrap.unwrap().room;
            assert!(rooms.insert(room));
            assert!(prefill_rids.insert(binding.prefill_rid));
            assert!(decode_rids.insert(binding.decode_rid));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn prepared_encode_timeout_after_layout_is_terminal() {
        use smg_worker::pd::prepared_input::CAPABILITY_LABEL;

        use crate::routers::grpc::backend_client::tests::{
            spawn_scripted_sglang_encoder_with_labels, ScriptedEncodeReply,
        };

        let replies = (0..3)
            .map(|_| ScriptedEncodeReply::Immediate(Err(tonic::Status::deadline_exceeded("ack"))))
            .collect();
        let (encoder, server) = spawn_scripted_sglang_encoder_with_labels(
            replies,
            CircuitBreakerConfig::default(),
            &[(CAPABILITY_LABEL, &prepared_epd_cap(WorkerType::Encode))],
        )
        .await;
        let workers = prepared_workers(encoder);
        let request = ProtoGenerateRequest::Sglang(Box::default());
        let mut subs = pd_fanout_requests(&request, 3, &workers, None);
        let mut single = subs.pop().unwrap();
        let ledger = AttemptLedger::default();
        let mut plan = prepared_image_plan(1);
        let delay = Duration::from_secs(5);
        plan.limit_deadline(RequestDeadline::after(delay));
        let mut count = CountAtSend::default();
        let mut jobs =
            launch_fanout_prepared_encodes(&mut subs, plan.clone(), &workers, &mut count, &ledger)
                .unwrap();
        assert_eq!(jobs.len(), 2);
        let mut watch = None;
        let (_, at) = prepare_epd_attempt(
            &mut single,
            &workers,
            Some(EncodeOutputs::PreparedInput(Box::new(plan))),
            &mut watch,
            &mut classic_ahead(&workers),
            &ledger,
        )
        .await
        .unwrap();
        jobs.push((watch.unwrap(), at.unwrap()));
        // Export every layout before polling the encoder acknowledgements.
        for (decode, (_, at)) in subs.iter_mut().chain([&mut single]).zip(&jobs) {
            let (tx, rx) = oneshot::channel();
            tx.send(vec![7]).unwrap();
            attach_decode_layout(*at, rx, decode).await.unwrap();
        }
        tokio::time::advance(delay - Duration::from_micros(500)).await;
        let mut capped = jobs[0].0.clone();
        let timeout = tonic::Status::deadline_exceeded("ack");
        capped.watch = watch::channel(Some(EncodeDispatchFailure::Status(Box::new(timeout)))).1;
        let mut race = encode_race(workers.prefill_worker().unwrap(), capped);
        let error = race.failed_verdict().await.unwrap();
        assert_encode_timeout(&workers, &error, "call_upstream_timeout");
        tokio::time::advance(Duration::from_micros(500)).await;
        tokio::time::resume();
        for (watch, _) in jobs {
            let race = encode_race(workers.prefill_worker().unwrap(), watch);
            let dispatch =
                dispatch_pd_sides(never_answers(), never_answers(), None, Some(race), None);
            let PdDispatchOutcome::FailedFirst { error, .. } =
                tokio::time::timeout(delay, dispatch).await.unwrap()
            else {
                panic!("missing encoder verdict")
            };
            assert_encode_timeout(&workers, &error, "call_upstream_timeout");
        }
        server.abort();
    }

    #[tokio::test(start_paused = true)]
    async fn prepared_encode_observers_end_when_the_last_request_watch_leaves() {
        let (owner, mut released) = oneshot::channel::<()>();
        let watch = launch_prepared_encode(Arc::from([]), async move {
            let _owner = owner;
            std::future::pending().await
        });
        let retry_watch = watch.clone();
        drop(watch);
        assert!(
            tokio::time::timeout(Duration::from_millis(1), &mut released)
                .await
                .is_err()
        );
        drop(retry_watch);
        assert!(tokio::time::timeout(Duration::from_millis(1), released)
            .await
            .unwrap()
            .is_err());
    }

    #[test]
    fn prepared_encode_cancellation_when_watch_drops_leaves_encoder_uncharged() {
        use smg_worker::health::circuit_breaker::CircuitState;

        use crate::routers::grpc::backend_client::tests::{
            encode_cb, send_encode, spawn_scripted_sglang_encoder, with_encode_metrics_rt,
            ScriptedEncodeReply,
        };

        let rendered = with_encode_metrics_rt(|_| async {
            let (arrived_tx, arrived_rx) = oneshot::channel();
            let (_release_tx, release_rx) = oneshot::channel();
            let (dropped_tx, dropped_rx) = oneshot::channel();
            let (worker, server) = spawn_scripted_sglang_encoder(
                vec![ScriptedEncodeReply::Delayed {
                    arrived: arrived_tx,
                    release: release_rx,
                    dropped: Some(dropped_tx),
                }],
                encode_cb(1, Duration::from_secs(60)),
            )
            .await;

            let rpc_worker = Arc::clone(&worker);
            let watch = launch_prepared_encode(Arc::from([Arc::clone(&worker)]), async move {
                send_encode(rpc_worker.as_ref(), "cancel-in-flight").await
            });
            tokio::time::timeout(Duration::from_secs(2), arrived_rx)
                .await
                .expect("encode RPC reached the server")
                .expect("arrival signal");

            drop(watch);
            tokio::time::timeout(Duration::from_secs(2), dropped_rx)
                .await
                .expect("dropping the watch must cancel the in-flight encode RPC")
                .expect("drop signal");

            assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
            assert!(worker.is_available());
            server.abort();
        });
        assert!(
            !rendered.lines().any(|line| {
                line.starts_with("smg_worker_errors_total{")
                    && line.contains(r#"worker_type="encode""#)
            }),
            "cancelling an in-flight encode RPC must not count worker errors:\n{rendered}"
        );
    }

    #[tokio::test]
    async fn prepared_encode_dropped_watch_skips_polling_a_failing_send() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let polled = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&polled);
        let watch = launch_prepared_encode(Arc::from([]), async move {
            flag.store(true, Ordering::SeqCst);
            Err(EncodeDispatchFailure::Status(Box::new(
                tonic::Status::unavailable("must not run after watch drop"),
            )))
        });
        // Drop before yielding so `failed.closed()` is already ready when the spawned task polls.
        drop(watch);
        tokio::task::yield_now().await;
        assert!(
            !polled.load(Ordering::SeqCst),
            "biased select must drop send without polling when the watch is already closed"
        );
    }

    #[tokio::test]
    async fn prepared_encode_preserves_request_span_for_trace_injection() {
        use smg_grpc_client::{
            sglang_encoder_proto::{
                self as sglang_encoder,
                sglang_encoder_server::{SglangEncoder, SglangEncoderServer},
            },
            SglangSchedulerClient, TraceInjector,
        };
        use smg_worker::worker::EngineDial;

        use crate::{
            observability::logging::test_support::TestSubscriber,
            routers::grpc::test_engine::serve_on_loopback,
        };

        const TRACEPARENT: &str = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";

        struct TraceCaptureEncoder {
            seen: parking_lot::Mutex<Option<oneshot::Sender<Option<String>>>>,
        }

        #[tonic::async_trait]
        impl SglangEncoder for TraceCaptureEncoder {
            async fn encode(
                &self,
                request: tonic::Request<sglang_encoder::EncodeRequest>,
            ) -> Result<tonic::Response<sglang_encoder::EncodeResponse>, tonic::Status>
            {
                let traceparent = request
                    .metadata()
                    .get("traceparent")
                    .and_then(|value| value.to_str().ok())
                    .map(ToOwned::to_owned);
                if let Some(tx) = self.seen.lock().take() {
                    let _ = tx.send(traceparent);
                }
                Ok(tonic::Response::new(
                    sglang_encoder::EncodeResponse::default(),
                ))
            }

            async fn send(
                &self,
                _request: tonic::Request<sglang_encoder::SendRequest>,
            ) -> Result<tonic::Response<sglang_encoder::SendResponse>, tonic::Status> {
                Err(tonic::Status::unimplemented("unused in unit test"))
            }

            async fn scheduler_receive_url(
                &self,
                _request: tonic::Request<sglang_encoder::SchedulerReceiveUrlRequest>,
            ) -> Result<tonic::Response<sglang_encoder::SchedulerReceiveUrlResponse>, tonic::Status>
            {
                Err(tonic::Status::unimplemented("unused in unit test"))
            }
        }

        struct SpanReadingTraceInjector {
            expected_span: tracing::span::Id,
        }

        impl TraceInjector for SpanReadingTraceInjector {
            fn inject(
                &self,
                metadata: &mut tonic::metadata::MetadataMap,
            ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
                if tracing::Span::current().id() == Some(self.expected_span.clone()) {
                    metadata.insert("traceparent", TRACEPARENT.parse()?);
                }
                Ok(())
            }
        }

        let _subscriber = TestSubscriber::install(tracing_subscriber::registry());
        let span = tracing::info_span!("grpc_execute");
        let expected_span = span.id().expect("registry assigns span id");

        let (seen_tx, seen_rx) = oneshot::channel();
        let router = tonic::transport::Server::builder().add_service(SglangEncoderServer::new(
            TraceCaptureEncoder {
                seen: parking_lot::Mutex::new(Some(seen_tx)),
            },
        ));
        let (addr, server) = serve_on_loopback(router).await;
        let client = SglangSchedulerClient::connect_with(
            &format!("grpc://{addr}"),
            Arc::new(SpanReadingTraceInjector { expected_span }),
            &EngineDial::default(),
        )
        .await
        .expect("connect mock encoder");

        let _watch = span.in_scope(|| {
            launch_prepared_encode(Arc::from([]), async move {
                client
                    .encode_native(
                        sglang_encoder::EncodeRequest {
                            req_id: "span-propagated".to_string(),
                            mm_items: vec!["https://example.test/image.png".to_string()],
                            num_parts: 1,
                            part_idx: 0,
                            modality: "image".to_string(),
                            prefill_host: "127.0.0.1".to_string(),
                            ..Default::default()
                        },
                        Duration::from_secs(5),
                    )
                    .await
                    .map_err(|status| EncodeDispatchFailure::Status(Box::new(status)))
            })
        });

        let observed = tokio::time::timeout(Duration::from_secs(2), seen_rx)
            .await
            .expect("encode RPC reached mock server")
            .expect("captured traceparent");
        assert_eq!(observed.as_deref(), Some(TRACEPARENT));
        server.abort();
    }

    #[test]
    fn fanout_prepared_encodes_charge_the_breaker_at_most_once_per_request() {
        use smg_worker::{
            health::circuit_breaker::CircuitState, pd::prepared_input::CAPABILITY_LABEL,
        };

        use crate::routers::grpc::{
            backend_client::tests::{
                encode_cb, encode_error_count, spawn_scripted_sglang_encoder_with_labels,
                with_encode_metrics_rt, ScriptedEncodeReply,
            },
            context::EncodeWorkerAssignment,
        };

        let rendered = with_encode_metrics_rt(|_| async {
            let encode_cap = prepared_epd_cap(WorkerType::Encode);
            let (encoder, server) = spawn_scripted_sglang_encoder_with_labels(
                vec![
                    ScriptedEncodeReply::Immediate(Err(tonic::Status::unavailable("not ready"))),
                    ScriptedEncodeReply::Immediate(Err(tonic::Status::unavailable("not ready"))),
                    ScriptedEncodeReply::Immediate(Err(tonic::Status::unavailable("not ready"))),
                ],
                encode_cb(2, Duration::from_secs(60)),
                &[(CAPABILITY_LABEL, encode_cap.as_str())],
            )
            .await;
            let workers = WorkerSelection::Disaggregated {
                encode_assignments: Some(vec![EncodeWorkerAssignment {
                    item_index: 0,
                    worker: Arc::clone(&encoder),
                }]),
                prefill: prepared_epd_worker(WorkerType::Prefill),
                decode: prepared_epd_worker(WorkerType::Decode).into(),
                runtime_type: RuntimeType::Sglang,
            };

            let refused = |failure| {
                matches!(
                    failure,
                    EncodeDispatchFailure::Refused { encoder: url, reason }
                        if url == encoder.base_url() && reason == LogStatus(&tonic::Status::unavailable("not ready")).to_string()
                )
            };
            // Request 1: two fan-out samples through the production launcher share one ledger, so
            // retaining both watches until both UNAVAILABLE RPCs settle must keep a threshold-2
            // breaker closed.
            let req1 = ProtoGenerateRequest::Sglang(Box::new(sglang::GenerateRequest {
                request_id: "epd-fan-1".to_string(),
                sampling_params: Some(sglang::SamplingParams {
                    n: 2,
                    ..Default::default()
                }),
                ..Default::default()
            }));
            let mut subs = pd_fanout_requests(&req1, 2, &workers, None);
            let ledger_one = AttemptLedger::default();
            let mut count_one = CountAtSend::default();
            let mut watches: Vec<EncodeWatch> = launch_fanout_prepared_encodes(
                &mut subs,
                prepared_image_plan(2),
                &workers,
                &mut count_one,
                &ledger_one,
            )
            .expect("launch fan-out encodes")
            .into_iter()
            .map(|(watch, _deadline)| watch)
            .collect();
            assert_eq!(watches.len(), 2);
            for watch in &mut watches {
                let failure =
                    tokio::time::timeout(Duration::from_secs(2), next_encode_failure(watch))
                        .await
                        .expect("fan-out encode failure timed out")
                        .expect("fan-out encode must report failure");
                assert!(refused(failure));
            }
            assert_eq!(
                encoder.circuit_breaker_state(),
                CircuitState::Closed,
                "two failing fan-out samples from one request must charge the breaker at most once"
            );
            assert!(encoder.is_available());
            drop(watches);

            // Request 2: a distinct request through `prepare_epd_attempt` supplies the second
            // breaker failure and opens the threshold-2 encoder breaker.
            let mut req2 = ProtoGenerateRequest::Sglang(Box::new(sglang::GenerateRequest {
                request_id: "epd-single-2".to_string(),
                disaggregated_params: Some(sglang::DisaggregatedParams {
                    bootstrap_host: "10.0.0.8".to_string(),
                    bootstrap_port: 8998,
                    bootstrap_room: 42,
                }),
                ..Default::default()
            }));
            let mut carried = None;
            let ledger_two = AttemptLedger::default();
            prepare_epd_attempt(
                &mut req2,
                &workers,
                Some(EncodeOutputs::PreparedInput(Box::new(prepared_image_plan(
                    1,
                )))),
                &mut carried,
                &mut classic_ahead(&workers),
                &ledger_two,
            )
            .await
            .expect("prepare second request");
            let mut watch = carried.expect("second request watch");
            let failure =
                tokio::time::timeout(Duration::from_secs(2), next_encode_failure(&mut watch))
                    .await
                    .expect("second encode failure timed out")
                    .expect("second encode must report failure");
            assert!(refused(failure));
            assert_eq!(
                encoder.circuit_breaker_state(),
                CircuitState::Open,
                "a second failing request must open the threshold-2 encoder breaker"
            );
            server.abort();
        });
        assert_eq!(
            encode_error_count(&rendered, metrics_labels::ERROR_BACKEND),
            Some(3),
            "worker error metrics must still count every failed encode RPC:\n{rendered}"
        );
    }

    #[test]
    fn the_encode_verdict_charges_neither_sides_breaker() {
        let worker = |url: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(worker_type)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .connection_mode(ConnectionMode::Grpc)
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold: 2,
                        ..Default::default()
                    })
                    .build(),
            )
        };
        let workers = WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill: worker("grpc://prefill:30000", WorkerType::Prefill),
            decode: worker("grpc://decode:30000", WorkerType::Decode).into(),
            runtime_type: RuntimeType::TokenSpeed,
        };
        let ledger = AttemptLedger::default();
        let status = tonic::Status::failed_precondition(format!(
            "{ENCODE_DISPATCH_FAILED_MESSAGE} (dispatch): encode worker refused"
        ));
        let prefill_result: StreamResult = Err(status.clone());
        let decode_result: StreamResult = Ok(ProtoStream::Fanout(FanoutStream::new(Vec::new())));
        let (prefill, decode) = workers.disaggregated_pair().expect("a pair");
        prefill.record_circuit_breaker_outcome(false);
        decode.record_circuit_breaker_outcome(false);
        record_pd_dispatch_outcomes(&workers, &ledger, &prefill_result, &decode_result);
        record_silence_outcome(&workers, &ledger, &status);
        prefill.record_circuit_breaker_outcome(false);
        decode.record_circuit_breaker_outcome(false);
        assert!(
            !prefill.circuit_breaker_can_execute(),
            "the encode verdict sampled nothing on the prefill worker: its streak was not reset"
        );
        assert!(
            !decode.circuit_breaker_can_execute(),
            "the encode verdict sampled nothing on the decode worker: its streak was not reset"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_prefill_dispatch_past_its_bound_is_given_up_on_at_the_bound() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let started = tokio::time::Instant::now();
        let result = dispatch_prefill_within(
            PrefillWait {
                bound: Some(three_second_bound()),
                encode: None,
            },
            never_answers(),
            Some(Arc::clone(&prefill)),
            None,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-silent".to_string(),
            256,
        )
        .await;
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_secs(3) && elapsed < Duration::from_secs(4),
            "given up on at the bound, not later: {elapsed:?}"
        );
        let status = failure(result);
        assert_eq!(status.code(), tonic::Code::DeadlineExceeded);
        assert!(is_prefill_silence(&status), "{status:?}");

        let response = pd_side_error(
            PdSide::Prefill,
            metrics_labels::CONNECTION_GRPC,
            &status,
            &workers,
        );
        assert_eq!(response.status(), http::StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(
            response
                .headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .and_then(|value| value.to_str().ok()),
            Some("prefill_worker_silent")
        );
        assert!(
            response.extensions().get::<FailedSide>().is_some(),
            "the retry window closes on the prefill worker alone"
        );
        assert!(
            is_retryable_response(&response),
            "another prefill worker may take the request"
        );
    }

    async fn first_media_prompt(
        prefill: &Arc<dyn Worker>,
        bound: PrefillBound,
        side: SideDispatch,
    ) -> StreamResult {
        dispatch_prefill_within(
            PrefillWait {
                bound: Some(bound),
                encode: None,
            },
            side,
            Some(Arc::clone(prefill)),
            None,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-first-image".to_string(),
            95,
        )
        .await
    }

    /// The first media request of a fresh EPD deployment: the prefill's first response waits on the
    /// encoder's forward and the transfer. A plain side's bound (no encode rooms) gives it up at
    /// the threshold while the encoder still runs.
    #[tokio::test(start_paused = true)]
    async fn a_first_prefill_dispatch_under_a_plain_bound_is_given_up_on_while_the_encoder_runs() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let started = tokio::time::Instant::now();
        let plain = PrefillBound::at(&prefill, 95, Instant::now()).expect("the rule is on");
        assert_eq!(
            plain.bound,
            Duration::from_secs(3),
            "a plain side on a worker that has answered nothing: the threshold"
        );
        let answer = answers_after(Duration::from_millis(3_500));
        let status = failure(first_media_prompt(&prefill, plain, answer).await);
        assert!(
            is_prefill_silence(&status),
            "given up on at the threshold while the encoder runs: {status:?}"
        );
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_secs(3) && elapsed < Duration::from_millis(3_500),
            "at the threshold, before the answer: {elapsed:?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_first_prefill_dispatch_behind_an_encode_worker_waits_out_the_encoders_first_forward()
    {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let encoder_forward = Duration::from_millis(3_500);
        let started = tokio::time::Instant::now();
        let behind =
            PrefillBound::behind_encode(&prefill, 95, Instant::now()).expect("the rule is on");
        assert_eq!(
            behind.bound,
            Duration::from_secs(120),
            "behind an encode worker: the cold-shape grace"
        );
        assert_eq!(
            behind.partner_bound,
            Duration::from_secs(3),
            "the partner's own bound is unchanged; it is read once the side's bound has passed, as under the cold-shape grace"
        );
        let answer = answers_after(encoder_forward);
        let status = failure(first_media_prompt(&prefill, behind, answer).await);
        assert!(
            !is_prefill_silence(&status),
            "the side's answer passed through: {status:?}"
        );
        assert_eq!(status.message(), "late side");
        let elapsed = started.elapsed();
        assert!(
            elapsed >= encoder_forward && elapsed < Duration::from_secs(4),
            "the answer's own time, not a verdict: {elapsed:?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_first_prefill_dispatch_behind_an_encode_worker_that_never_answers_is_given_up_on_at_the_grace(
    ) {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let started = tokio::time::Instant::now();
        let behind =
            PrefillBound::behind_encode(&prefill, 95, Instant::now()).expect("the rule is on");
        let ticket = PrefillTicket::book_behind_encode(&prefill, std::iter::empty(), 95);
        let status = failure(first_media_prompt(&prefill, behind, never_answers()).await);
        drop(ticket);
        assert!(is_prefill_silence(&status), "{status:?}");
        assert!(
            status.message().contains("bound 120.0s")
                && status.message().contains("answered nothing for 120.0s"),
            "the verdict names the 120 s initial bound and elapsed silence: {status:?}"
        );
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_secs(120) && elapsed < Duration::from_secs(121),
            "given up on at the grace, not later: {elapsed:?}"
        );
        let spent =
            PrefillBound::behind_encode(&prefill, 95, Instant::now()).expect("the rule is on");
        assert_eq!(
            spent.bound,
            Duration::from_secs(3),
            "the grace spent: the threshold until the worker answers"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn first_media_after_text_and_cold_peer_encoder_wait_out_cold_forward() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let encode_worker = |url: &str| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Encode)
                    .connection_mode(ConnectionMode::Grpc)
                    .build(),
            )
        };
        let e1 = encode_worker("grpc://encode-1:30020");
        let e2 = encode_worker("grpc://encode-2:30022");

        // Plain text answers first with a longer prompt than the unexpanded media prompt.
        let text_rt = prefill.runtime_state().unwrap();
        text_rt.note_prefill_started(42, true);
        text_rt.note_prefill_ended(42, true, Some(0));

        // First media request (unexpanded 35 <= 42) gets cold grace and waits out cold e1.
        let first_media =
            PrefillBound::behind_encoders(&prefill, [&e1, &e1], 35, Instant::now()).unwrap();
        assert_eq!(
            first_media.bound,
            Duration::from_secs(120),
            "first media behind cold e1 after plain text gets cold grace"
        );
        let started = tokio::time::Instant::now();
        let status = failure(
            first_media_prompt(
                &prefill,
                first_media,
                answers_after(Duration::from_millis(3_500)),
            )
            .await,
        );
        assert!(
            !is_prefill_silence(&status),
            "first media after text waited out cold encoder: {status:?}"
        );
        assert!(started.elapsed() >= Duration::from_millis(3_500));

        // First encoded answer warms both prefill and e1; second media on e1 uses threshold.
        prefill
            .engine_activity()
            .unwrap()
            .note_encoded_cold_start_started();
        prefill
            .engine_activity()
            .unwrap()
            .note_encoded_cold_start_ended(true);
        e1.engine_activity()
            .unwrap()
            .note_encoded_cold_start_started();
        e1.engine_activity()
            .unwrap()
            .note_encoded_cold_start_ended(true);
        let warm_e1 = PrefillBound::behind_encoders(&prefill, [&e1], 35, Instant::now()).unwrap();
        assert_eq!(
            warm_e1.bound,
            Duration::from_secs(3),
            "second media on warm e1 returns to threshold"
        );

        // Cold e2 gets its own spend-once grace even after e1 warmed prefill.
        let cold_e2 = PrefillBound::behind_encoders(&prefill, [&e2], 35, Instant::now()).unwrap();
        assert_eq!(
            cold_e2.bound,
            Duration::from_secs(120),
            "cold e2 gets grace after e1 warmed prefill"
        );
        let started = tokio::time::Instant::now();
        let status = failure(
            first_media_prompt(
                &prefill,
                cold_e2,
                answers_after(Duration::from_millis(3_500)),
            )
            .await,
        );
        assert!(!is_prefill_silence(&status), "cold e2 waited out forward");
        assert!(started.elapsed() >= Duration::from_millis(3_500));

        // Dropping an unanswered behind-encode ticket banks time on e2 so dead e2 spends grace once.
        let t0 = liveness::now_ms().max(1);
        let dead_ticket = PrefillTicket::book_behind_encode_at(&prefill, [&e2], 35, t0);
        tokio::time::advance(Duration::from_secs(120)).await;
        drop(dead_ticket);
        let spent_e2 = PrefillBound::behind_encoders(&prefill, [&e2], 35, Instant::now()).unwrap();
        assert_eq!(
            spent_e2.bound,
            Duration::from_secs(3),
            "dead e2 falls back to threshold after spending grace once"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn plain_text_answers_do_not_renew_stalled_behind_encode_grace() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let e1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://encode-stalled:30020")
                .worker_type(WorkerType::Encode)
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        );
        let rt = prefill.runtime_state().unwrap();
        rt.note_prefill_started(64, true);
        rt.note_prefill_ended(64, true, Some(0));

        // Both a shorter prompt and a longer prompt keep the ordinary 3 s reprieve window.
        let longer = PrefillBound::behind_encoders(&prefill, [&e1], 128, Instant::now()).unwrap();
        assert_eq!(longer.bound, Duration::from_secs(120));
        assert_eq!(longer.reprieve_bound, Duration::from_secs(3));

        let bound = PrefillBound::behind_encoders(&prefill, [&e1], 35, Instant::now()).unwrap();
        assert_eq!(bound.bound, Duration::from_secs(120));
        assert_eq!(bound.reprieve_bound, Duration::from_secs(3));

        let started = tokio::time::Instant::now();
        let text_worker = Arc::clone(&prefill);
        let text_pings = async move {
            // Answer plain text at 50 s and 100 s (within 120 s of the 120 s deadline, but past
            // the 3 s ordinary reprieve window) and again at 150 s if the grace were renewed.
            for _ in 0..3 {
                tokio::time::sleep(Duration::from_secs(50)).await;
                let rt = text_worker.runtime_state().unwrap();
                rt.note_prefill_started(64, true);
                rt.note_prefill_ended(64, true, Some(0));
            }
        };
        let status = tokio::select! {
            result = first_media_prompt(&prefill, bound, never_answers()) => failure(result),
            () = text_pings => panic!("behind-encode grace was renewed past 120 s by text pings"),
        };
        assert!(is_prefill_silence(&status), "{status:?}");
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_secs(120) && elapsed < Duration::from_secs(121),
            "stalled encoder times out at 120 s despite periodic text answers: {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn carried_encode_watch_preserves_dispatched_encoders_on_retry_without_assignments() {
        let retry_workers = tokenspeed_pair();
        let prefill = Arc::clone(retry_workers.prefill_worker().expect("a pair"));
        let e1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://encode-retry:30020")
                .worker_type(WorkerType::Encode)
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        );
        // Warm prefill on encoded traffic; e1 is still cold.
        let p_rt = prefill.runtime_state().unwrap();
        p_rt.note_prefill_started(64, true);
        p_rt.note_prefill_ended(64, true, Some(0));
        prefill
            .engine_activity()
            .unwrap()
            .note_encoded_cold_start_started();
        prefill
            .engine_activity()
            .unwrap()
            .note_encoded_cold_start_ended(true);

        let (first_watch, _tx) = encode_watch_for(Arc::from([Arc::clone(&e1)]));
        let mut carried = Some(first_watch);
        let mut request = tokenspeed_request(1, None);
        prepare_epd_attempt(
            &mut request,
            &retry_workers,
            None,
            &mut carried,
            &mut classic_ahead(&retry_workers),
            &AttemptLedger::default(),
        )
        .await
        .expect("retry carries first attempt's encode watch");

        assert!(retry_workers.encode_assignments().is_none());
        let retry_bound = PrefillBound::behind_encoders(
            &prefill,
            behind_encode_workers(carried.as_ref(), &retry_workers),
            35,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(
            retry_bound.bound,
            Duration::from_secs(120),
            "retry retains cold encoder grace from carried EncodeWatch"
        );
    }

    #[tokio::test]
    async fn ahead_prefill_response_settles_encoded_ticket_on_decode_failure_without_replay_double_count(
    ) {
        let encode_worker = |url: &str| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Encode)
                    .connection_mode(ConnectionMode::Grpc)
                    .build(),
            )
        };

        // Case 1: successful prefill read ahead of a failing decode still warms prefill & encoder.
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let e1 = encode_worker("grpc://encode-ahead-ok:30020");
        let mut ticket = PrefillTicket::book_behind_encode(&prefill, [&e1], 35);
        let (stream, _server) = scripted_stream(vec![complete(0, "stop")], "0").await;
        let outcome = dispatch_pd_sides(
            Box::pin(async { Ok(stream) }),
            answers_after(Duration::from_millis(50)),
            None,
            None,
            ticket.as_mut(),
        )
        .await;
        let PdDispatchOutcome::Both(prefill_res, decode_res) = outcome else {
            panic!("expected Both(Ok(prefill), Err(decode))");
        };
        assert!(prefill_res.is_ok() && decode_res.is_err());
        // Simulates parallel_sides_answered returning early on decode error and dropping ticket.
        drop(ticket);
        assert!(
            prefill
                .engine_activity()
                .unwrap()
                .encoded_cold_start_answered(),
            "ahead prefill response warmed prefill despite decode failure"
        );
        assert!(
            e1.engine_activity().unwrap().encoded_cold_start_answered(),
            "ahead prefill response warmed encoder despite decode failure"
        );
        assert_eq!(
            prefill.runtime_state().unwrap().prefill_backlog(),
            Duration::ZERO
        );

        // Case 2: aborted prefill read ahead of a failing decode must NOT warm prefill or encoder.
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let e2 = encode_worker("grpc://encode-ahead-abort:30020");
        let mut ticket = PrefillTicket::book_behind_encode(&prefill, [&e2], 35);
        let (stream, _server) = scripted_stream(vec![complete(0, "abort")], "0").await;
        let outcome = dispatch_pd_sides(
            Box::pin(async { Ok(stream) }),
            answers_after(Duration::from_millis(50)),
            None,
            None,
            ticket.as_mut(),
        )
        .await;
        assert!(matches!(outcome, PdDispatchOutcome::Both(Ok(_), Err(_))));
        drop(ticket);
        assert!(
            !prefill
                .engine_activity()
                .unwrap()
                .encoded_cold_start_answered(),
            "ahead abort Complete must not warm prefill"
        );
        assert!(
            prefill.prefill_answered_ago().is_none(),
            "ahead abort Complete must not count as a successful plain prefill answer"
        );
        assert!(
            !e2.engine_activity().unwrap().encoded_cold_start_answered(),
            "ahead abort Complete must not warm encoder"
        );

        // Case 3: ahead-settled ticket attached to TrackedStream does not double-count on replay.
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let e3 = encode_worker("grpc://encode-ahead-replay:30020");
        let mut ticket = PrefillTicket::book_behind_encode(&prefill, [&e3], 35);
        // Book a second unrelated prompt so a double-release of 35 tokens would drain it to 0.
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_started(35, true);
        let (stream, _server) = scripted_stream(vec![complete(0, "stop")], "0").await;
        let outcome = dispatch_pd_sides(
            Box::pin(async { Ok(stream) }),
            Box::pin(async {
                tokio::time::sleep(Duration::from_millis(50)).await;
                Ok(ProtoStream::Fanout(FanoutStream::new(Vec::new())))
            }),
            None,
            None,
            ticket.as_mut(),
        )
        .await;
        let PdDispatchOutcome::Both(Ok(stream), Ok(_)) = outcome else {
            panic!("expected Both(Ok, Ok)");
        };
        let mut tracked = stream.tracked_prefill_side_booked(Arc::clone(&prefill), ticket);
        assert_eq!(tracked.first_response().await, FirstItem::Response);
        assert!(
            prefill.runtime_state().unwrap().prefill_backlog() > Duration::ZERO,
            "replaying an ahead-settled item must not release the ticket's tokens a second time"
        );
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_ended(35, true, Some(0));
        assert_eq!(
            prefill.runtime_state().unwrap().prefill_backlog(),
            Duration::ZERO
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_prefill_that_answers_within_its_bound_passes_through() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let status = failure(
            dispatch_prefill_within(
                PrefillWait {
                    bound: Some(three_second_bound()),
                    encode: None,
                },
                answers_after(Duration::from_secs(1)),
                Some(prefill),
                None,
                metrics_labels::CONNECTION_GRPC,
                "chatcmpl-late".to_string(),
                256,
            )
            .await,
        );
        assert_eq!(status.message(), "late side");
        assert!(!is_prefill_silence(&status));
        assert!(!is_prefill_silence(&tonic::Status::deadline_exceeded(
            "bootstrap timeout"
        )));
        let status = failure(
            dispatch_prefill_within(
                PrefillWait {
                    bound: None,
                    encode: None,
                },
                fails_now("refused"),
                None,
                None,
                metrics_labels::CONNECTION_GRPC,
                "chatcmpl-unbounded".to_string(),
                256,
            )
            .await,
        );
        assert_eq!(status.message(), "refused");
    }

    #[tokio::test]
    async fn a_prefill_stream_that_answers_within_its_bound_is_left_for_its_reader() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let mut stream = ProtoStream::Fanout(FanoutStream::new(Vec::new()))
            .tracked_prefill_side_booked(Arc::clone(&prefill), PrefillTicket::book(&prefill, 256));
        let first = first_prefill_response_within(
            &mut stream,
            PrefillWait {
                bound: Some(three_second_bound()),
                encode: None,
            },
            Some(&prefill),
            None,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-ended",
            256,
        )
        .await
        .expect("ended within the bound");
        assert_eq!(first, FirstItem::End);
        assert!(stream.next().await.is_none(), "the end is replayed");
    }

    #[tokio::test]
    async fn a_prefill_dispatch_past_its_bound_waits_on_while_its_worker_answers() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let bound = Duration::from_secs(1);
        let answered_at = Duration::from_millis(500);
        let other_side = async {
            tokio::time::sleep(answered_at).await;
            prefill
                .runtime_state()
                .unwrap()
                .note_prefill_started(256, true);
            prefill
                .runtime_state()
                .unwrap()
                .note_prefill_ended(256, true, Some(0));
        };
        let started = Instant::now();
        let (result, ()) = tokio::join!(
            dispatch_prefill_within(
                PrefillWait {
                    bound: Some(bound_from(started, bound)),
                    encode: None
                },
                never_answers(),
                Some(Arc::clone(&prefill)),
                None,
                metrics_labels::CONNECTION_GRPC,
                "chatcmpl-queued".to_string(),
                256,
            ),
            other_side
        );
        let elapsed = started.elapsed();
        let status = failure(result);
        assert!(is_prefill_silence(&status), "{status:?}");
        assert!(
            elapsed >= answered_at + bound && elapsed < answered_at + 3 * bound,
            "given up on a bound after the worker's latest answer, not at its own bound: {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn a_prefill_dispatch_in_flight_before_a_longer_prompt_waits_through_the_build() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_started(256, true);
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_ended(256, true, Some(0));
        let bound = Duration::from_secs(1);
        let landed_at = Duration::from_millis(500);
        let shown_at = Duration::from_millis(2_500);
        let longer_prompt = async {
            tokio::time::sleep(landed_at).await;
            prefill
                .runtime_state()
                .unwrap()
                .note_prefill_started(8_192, true);
            tokio::time::sleep(shown_at - landed_at).await;
            prefill
                .runtime_state()
                .unwrap()
                .note_prefill_ended(8_192, true, Some(0));
        };
        let started = Instant::now();
        let (result, ()) = tokio::join!(
            dispatch_prefill_within(
                PrefillWait {
                    bound: Some(bound_from(started, bound)),
                    encode: None
                },
                never_answers(),
                Some(Arc::clone(&prefill)),
                None,
                metrics_labels::CONNECTION_GRPC,
                "chatcmpl-behind-a-build".to_string(),
                256,
            ),
            longer_prompt
        );
        let elapsed = started.elapsed();
        let status = failure(result);
        assert!(is_prefill_silence(&status), "{status:?}");
        assert!(
            elapsed >= shown_at + bound && elapsed < shown_at + 3 * bound,
            "given up on a bound after the shape was shown, not at its own bound: {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn a_prefill_dispatch_in_a_burst_after_an_idle_spell_waits_on_past_its_bound() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_started(10_000, true);
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_ended(10_000, true, Some(0));
        tokio::time::sleep(Duration::from_millis(2_500)).await;
        for _ in 0..2 {
            prefill
                .runtime_state()
                .unwrap()
                .note_prefill_started(10_000, true);
        }
        let bound = Duration::from_secs(1);
        let started = Instant::now();
        let result = dispatch_prefill_within(
            PrefillWait {
                bound: Some(bound_from(started, bound)),
                encode: None,
            },
            answers_after(Duration::from_millis(1_500)),
            Some(Arc::clone(&prefill)),
            None,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-burst-after-idle".to_string(),
            10_000,
        )
        .await;
        let status = failure(result);
        assert!(
            !is_prefill_silence(&status),
            "a worker prefilling the run it got after an idle spell is not frozen: {status:?}"
        );
        assert_eq!(status.message(), "late side");
    }

    #[tokio::test]
    async fn a_prefill_dispatch_in_a_burst_on_a_worker_that_never_answered_waits_on_past_its_bound()
    {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        for _ in 0..40 {
            prefill
                .runtime_state()
                .unwrap()
                .note_prefill_started(100_000, true);
        }
        let bound = Duration::from_secs(1);
        let started = Instant::now();
        let result = dispatch_prefill_within(
            PrefillWait {
                bound: Some(bound_from(started, bound)),
                encode: None,
            },
            answers_after(Duration::from_millis(2_500)),
            Some(Arc::clone(&prefill)),
            None,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-cold-burst".to_string(),
            100_000,
        )
        .await;
        let status = failure(result);
        assert!(
            !is_prefill_silence(&status),
            "a cold worker prefilling a burst is not frozen: {status:?}"
        );
        assert_eq!(status.message(), "late side");
    }

    #[tokio::test]
    async fn a_prefill_dispatch_on_a_frozen_worker_is_given_up_on_once_its_backlog_had_its_time() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        // Taken before the run's first prompt is booked: the rule counts its window in whole
        // milliseconds from that booking, so real time may read a millisecond short.
        let started = Instant::now();
        for _ in 0..2 {
            prefill
                .runtime_state()
                .unwrap()
                .note_prefill_started(10_000, true);
        }
        let bound = Duration::from_secs(1);
        let backlog = Duration::from_secs(2);
        let arrivals = async {
            tokio::time::sleep(bound + Duration::from_millis(500)).await;
            loop {
                prefill
                    .runtime_state()
                    .unwrap()
                    .note_prefill_started(2_000, true);
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        };
        let result = tokio::select! {
            result = dispatch_prefill_within(
                PrefillWait { bound: Some(bound_from(started, bound)), encode: None },
                never_answers(),
                Some(Arc::clone(&prefill)),
                None,
                metrics_labels::CONNECTION_GRPC,
                "chatcmpl-frozen".to_string(),
                10_000,
            ) => result,
            () = arrivals => unreachable!("the arrivals never end on their own"),
        };
        let elapsed = started.elapsed();
        let silent = prefill
            .runtime_state()
            .unwrap()
            .prefill_unanswered_run()
            .expect("the run never answered");
        let status = failure(result);
        assert!(is_prefill_silence(&status), "{status:?}");
        assert!(
            silent >= backlog
                && elapsed + Duration::from_millis(1) >= backlog
                && elapsed < backlog + bound,
            "given up on once the backlog had its time, no later than a bound after: silent {silent:?}, {elapsed:?} since before the first prompt"
        );
        assert!(
            status.message().contains("of a 2.0s window"),
            "the verdict names the window that judged it: {status:?}"
        );
    }

    #[tokio::test]
    async fn a_prefill_dispatch_on_a_worker_frozen_mid_run_is_given_up_on_a_bound_after_its_last_answer(
    ) {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_started(20_000, true);
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_started(2_000, true);
        tokio::time::sleep(Duration::from_millis(1_100)).await;
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_ended(20_000, true, Some(0));
        let answered = Instant::now();
        let bound = Duration::from_secs(1);
        let arrivals = async {
            loop {
                tokio::time::sleep(Duration::from_millis(50)).await;
                prefill
                    .runtime_state()
                    .unwrap()
                    .note_prefill_started(2_000, true);
            }
        };
        let result = tokio::select! {
            result = dispatch_prefill_within(
                PrefillWait { bound: Some(bound_from(answered, bound)), encode: None },
                never_answers(),
                Some(Arc::clone(&prefill)),
                None,
                metrics_labels::CONNECTION_GRPC,
                "chatcmpl-frozen-mid-run".to_string(),
                2_000,
            ) => result,
            () = arrivals => unreachable!("the arrivals never end on their own"),
        };
        let elapsed = answered.elapsed();
        let status = failure(result);
        assert!(is_prefill_silence(&status), "{status:?}");
        assert!(
            elapsed >= bound && elapsed < 2 * bound,
            "given up on a bound after the latest answer: {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn a_prefill_dispatch_on_a_worker_frozen_at_a_runs_start_is_given_up_on_its_backlog_at_the_bound(
    ) {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_started(20_000, true);
        tokio::time::sleep(Duration::from_millis(1_100)).await;
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_ended(20_000, true, Some(0));
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_started(2_000, true);
        let bound = Duration::from_secs(1);
        let started = Instant::now();
        let arrivals = async {
            loop {
                tokio::time::sleep(Duration::from_millis(50)).await;
                prefill
                    .runtime_state()
                    .unwrap()
                    .note_prefill_started(2_000, true);
            }
        };
        let result = tokio::select! {
            result = dispatch_prefill_within(
                PrefillWait { bound: Some(bound_from(started, bound)), encode: None },
                never_answers(),
                Some(Arc::clone(&prefill)),
                None,
                metrics_labels::CONNECTION_GRPC,
                "chatcmpl-frozen-at-run-start".to_string(),
                2_000,
            ) => result,
            () = arrivals => unreachable!("the arrivals never end on their own"),
        };
        let elapsed = started.elapsed();
        let status = failure(result);
        assert!(is_prefill_silence(&status), "{status:?}");
        assert!(
            elapsed >= 2 * bound && elapsed < 4 * bound,
            "given up on once the backlog read at the bound (about 2.3 s) had its time: {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn a_stalled_decode_partner_behind_a_growing_prefill_backlog_is_charged_at_the_bound() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let decode = Arc::clone(workers.decode_worker().expect("a pair"));
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_started(20_000, true);
        tokio::time::sleep(Duration::from_millis(1_100)).await;
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_ended(20_000, true, Some(0));
        decode.runtime_state().unwrap().note_output_started();
        decode.runtime_state().unwrap().note_token_progress();
        tokio::time::sleep(Duration::from_millis(200)).await;
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_started(2_000, true);
        let bound = Duration::from_secs(1);
        let started = Instant::now();
        let arrivals = async {
            loop {
                tokio::time::sleep(Duration::from_millis(50)).await;
                prefill
                    .runtime_state()
                    .unwrap()
                    .note_prefill_started(2_000, true);
            }
        };
        let result = tokio::select! {
            result = dispatch_prefill_within(
                PrefillWait { bound: Some(bound_from(started, bound)), encode: None },
                never_answers(),
                Some(Arc::clone(&prefill)),
                Some(Arc::clone(&decode)),
                metrics_labels::CONNECTION_GRPC,
                "chatcmpl-stalled-decode-backlog".to_string(),
                2_000,
            ) => result,
            () = arrivals => unreachable!("the arrivals never end on their own"),
        };
        let elapsed = started.elapsed();
        let status = failure(result);
        assert!(is_decode_silence(&status), "{status:?}");
        assert!(
            elapsed >= bound && elapsed < 2 * bound,
            "the decode verdict comes at the prefill's bound: {elapsed:?}"
        );
        decode.runtime_state().unwrap().note_output_ended();
    }

    #[test]
    fn a_stalled_decode_partner_is_judged_by_a_decode_sides_bound() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let decode = Arc::clone(workers.decode_worker().expect("a pair"));
        decode.runtime_state().unwrap().note_output_started();
        decode.runtime_state().unwrap().note_token_progress();
        std::thread::sleep(Duration::from_millis(600));
        let dispatched = Instant::now()
            .checked_sub(Duration::from_secs(2))
            .expect("a clock two seconds old");
        let bound = PrefillBound {
            partner_bound: Duration::from_millis(300),
            ..bound_from(dispatched, Duration::from_secs(2))
        };
        let status = judge_prefill_side(
            &prefill,
            Some(&decode),
            &bound,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-partner-bound",
            32_768,
            "first_response",
        )
        .expect_err("its worker answered nothing within the side's bound");
        assert!(is_decode_silence(&status), "{status:?}");
        decode.runtime_state().unwrap().note_output_ended();
    }

    #[test]
    fn a_parallel_prefill_past_its_bound_is_charged_to_a_decode_partner_that_stalled_mid_stream() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let bound = Duration::from_secs(1);
        let at = |started: Instant| Some(bound_from(started, bound));
        metrics::with_local_recorder(&recorder, || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime");
            rt.block_on(async {
                let workers = tokenspeed_pair();
                let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
                let decode = Arc::clone(workers.decode_worker().expect("a pair"));

                decode.runtime_state().unwrap().note_output_started();
                decode.runtime_state().unwrap().note_token_progress();
                tokio::time::sleep(Duration::from_millis(200)).await;
                let started = Instant::now();
                let status = failure(
                    dispatch_prefill_within(
                        PrefillWait {
                            bound: at(started),
                            encode: None,
                        },
                        never_answers(),
                        Some(Arc::clone(&prefill)),
                        Some(Arc::clone(&decode)),
                        metrics_labels::CONNECTION_GRPC,
                        "chatcmpl-stalled-decode".to_string(),
                        256,
                    )
                    .await,
                );
                let elapsed = started.elapsed();
                assert!(
                    elapsed >= bound && elapsed < 2 * bound,
                    "the verdict comes at the prefill's bound, as before: {elapsed:?}"
                );
                assert!(is_decode_silence(&status), "{status:?}");
                assert!(!is_prefill_silence(&status), "{status:?}");
                let response = pd_side_error(
                    PdSide::Prefill,
                    metrics_labels::CONNECTION_GRPC,
                    &status,
                    &workers,
                );
                assert_eq!(response.status(), http::StatusCode::GATEWAY_TIMEOUT);
                assert_eq!(
                    response
                        .headers()
                        .get(error::HEADER_X_SMG_ERROR_CODE)
                        .and_then(|value| value.to_str().ok()),
                    Some("decode_worker_silent")
                );
                assert!(
                    response.extensions().get::<FailedSide>().is_some(),
                    "the retry window closes on the decode worker alone"
                );
                assert!(
                    is_retryable_response(&response),
                    "another decode worker may take the request"
                );

                let producing = async {
                    loop {
                        decode.runtime_state().unwrap().note_token_progress();
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                };
                let status = tokio::select! {
                    result = dispatch_prefill_within(
                        PrefillWait { bound: at(Instant::now()), encode: None },
                        never_answers(),
                        Some(Arc::clone(&prefill)),
                        Some(Arc::clone(&decode)),
                        metrics_labels::CONNECTION_GRPC,
                        "chatcmpl-live-decode".to_string(),
                        256,
                    ) => failure(result),
                    () = producing => unreachable!("the producer never ends on its own"),
                };
                assert!(is_prefill_silence(&status), "{status:?}");

                decode.runtime_state().unwrap().note_output_ended();
                assert!(decode.output_silence().is_none());
                let status = failure(
                    dispatch_prefill_within(
                        PrefillWait {
                            bound: at(Instant::now()),
                            encode: None,
                        },
                        never_answers(),
                        Some(Arc::clone(&prefill)),
                        Some(Arc::clone(&decode)),
                        metrics_labels::CONNECTION_GRPC,
                        "chatcmpl-idle-decode".to_string(),
                        256,
                    )
                    .await,
                );
                assert!(is_prefill_silence(&status), "{status:?}");
            });
        });
        let rendered = handle.render();
        let count = |worker_type: &str| -> f64 {
            rendered
                .lines()
                .filter(|line| line.starts_with("smg_worker_errors_total{"))
                .filter(|line| line.contains(&format!("worker_type=\"{worker_type}\"")))
                .filter(|line| line.contains("error_type=\"timeout\""))
                .filter_map(|line| line.rsplit(' ').next())
                .filter_map(|value| value.parse::<f64>().ok())
                .sum()
        };
        assert_eq!(
            count("decode"),
            1.0,
            "one timeout on the stalled decode:\n{rendered}"
        );
        assert_eq!(
            count("prefill"),
            2.0,
            "the two verdicts that stayed the prefill's:\n{rendered}"
        );
    }

    #[test]
    fn a_decode_verdict_on_the_prefills_dispatch_is_charged_to_the_decode_when_both_sides_answered()
    {
        use smg_worker::health::circuit_breaker::CircuitState;
        let pair = || {
            let worker = |url: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(url)
                        .worker_type(worker_type)
                        .runtime_type(RuntimeType::TokenSpeed)
                        .connection_mode(ConnectionMode::Grpc)
                        .circuit_breaker_config(CircuitBreakerConfig {
                            failure_threshold: 1,
                            ..Default::default()
                        })
                        .build(),
                )
            };
            WorkerSelection::Disaggregated {
                encode_assignments: None,
                prefill: worker("grpc://prefill:30000", WorkerType::Prefill),
                decode: worker("grpc://decode:30000", WorkerType::Decode).into(),
                runtime_type: RuntimeType::TokenSpeed,
            }
        };
        let decode_stream = || Ok(ProtoStream::Fanout(FanoutStream::new(Vec::new())));
        let bound = Duration::from_secs(3);

        let workers = pair();
        let (prefill, decode) = workers.disaggregated_pair().expect("a pair");
        let verdict = decode_partner_silent(
            prefill,
            decode,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-both-decode",
            bound,
            bound,
            "dispatch",
        );
        record_pd_dispatch_outcomes(
            &workers,
            &AttemptLedger::default(),
            &Err(verdict),
            &decode_stream(),
        );
        assert_eq!(
            decode.circuit_breaker_state(),
            CircuitState::Open,
            "the verdict is the decode's breaker failure"
        );
        assert_eq!(
            prefill.circuit_breaker_state(),
            CircuitState::Closed,
            "the prefill waited on its partner"
        );

        let workers = pair();
        let (prefill, decode) = workers.disaggregated_pair().expect("a pair");
        let verdict = prefill_side_silent(
            prefill,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-both-prefill",
            256,
            PrefillSilence {
                bound,
                waited: bound,
                silent: None,
                window: bound,
            },
            "dispatch",
        );
        record_pd_dispatch_outcomes(
            &workers,
            &AttemptLedger::default(),
            &Err(verdict),
            &decode_stream(),
        );
        assert_eq!(prefill.circuit_breaker_state(), CircuitState::Open);
        assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);
    }

    #[test]
    fn plan_sub_requests_counts_every_batched_prompt() {
        let single = ExecutionPlan::PrefillDecode(ProtoGenerateRequest::Vllm(Box::default()));
        assert_eq!(plan_sub_requests(&single, None), 1);

        let batch = ExecutionPlan::Batch {
            kind: ExecutionPlanKind::PrefillDecode,
            shared_request_id: "cmpl-1".to_string(),
            requests: (0..4)
                .map(|_| ProtoGenerateRequest::Vllm(Box::default()))
                .collect(),
        };
        assert_eq!(plan_sub_requests(&batch, None), 4);
    }

    #[test]
    fn a_sequential_dispatch_holds_nothing_for_a_decode_no_end_is_owed_of() {
        use crate::{
            policies::PolicyRegistry,
            routers::common::placement::{
                select_pair,
                tests::{engine_registry, hearing_pairs_on, one_pair, pairs_of, placing, MODEL},
                PlacementInputs, Stated,
            },
        };

        let plan = ExecutionPlan::PrefillDecode(ProtoGenerateRequest::Vllm(Box::default()));
        let registry = one_pair();
        let selected = |policies: &PolicyRegistry, runtime_type| {
            let pairs = pairs_of(&registry, policies);
            let inputs = PlacementInputs::default();
            let pair = select_pair(
                &registry,
                policies,
                MODEL,
                &pairs,
                None,
                None,
                inputs,
                Stated::nothing,
                None,
            );
            let pair = pair.expect("the pair is placed");
            WorkerSelection::Disaggregated {
                encode_assignments: None,
                prefill: Arc::clone(pair.prefill.worker()),
                decode: pair.decode,
                runtime_type,
            }
        };

        let owed_nothing = placing("round_robin");
        assert!(!decode_guard_is_made_ahead(
            &plan,
            &selected(&owed_nothing, RuntimeType::Vllm)
        ));

        let by_engine = engine_registry();
        let _heard = hearing_pairs_on(&by_engine, true);
        assert!(decode_guard_is_made_ahead(
            &plan,
            &selected(&by_engine, RuntimeType::Vllm)
        ));
        assert!(
            !decode_guard_is_made_ahead(&plan, &selected(&by_engine, RuntimeType::Sglang)),
            "both sides of the parallel shape go out with the dispatch"
        );
        assert!(
            decode_guard_is_made_ahead(&plan, &selected(&by_engine, RuntimeType::Mlx)),
            "a runtime with no pair protocol refuses the request ahead of its sends"
        );

        let batch = ExecutionPlan::Batch {
            kind: ExecutionPlanKind::PrefillDecode,
            shared_request_id: "cmpl-1".to_string(),
            requests: vec![ProtoGenerateRequest::Vllm(Box::default())],
        };
        assert!(
            decode_guard_is_made_ahead(&batch, &selected(&by_engine, RuntimeType::Vllm)),
            "a batch says its decode's send behind its sub-requests' refusals"
        );
        assert!(decode_guard_is_made_ahead(
            &batch,
            &selected(&by_engine, RuntimeType::Mlx)
        ));
        assert!(
            !decode_guard_is_made_ahead(&batch, &selected(&by_engine, RuntimeType::Sglang)),
            "a batch of the parallel shape refuses nothing ahead of its sends"
        );
        assert!(!decode_guard_is_made_ahead(
            &batch,
            &selected(&owed_nothing, RuntimeType::Vllm)
        ));
    }

    #[test]
    fn a_batchs_ask_reads_the_selection_and_every_sub_request() {
        use smg_worker::labels::SUPPORTS_VISION_LABEL;

        let side = |url: &str, worker_type, vision: Option<&str>| {
            let mut worker = BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .runtime_type(RuntimeType::Vllm)
                .connection_mode(ConnectionMode::Grpc)
                .kv_connector("NixlConnector");
            if let Some(vision) = vision {
                worker = worker.label(SUPPORTS_VISION_LABEL, vision);
            }
            let worker: Arc<dyn Worker> = Arc::new(worker.build());
            worker
        };
        let code = |asked: Result<(), Response>| {
            asked.err().and_then(|refused| {
                refused
                    .headers()
                    .get(error::HEADER_X_SMG_ERROR_CODE)
                    .and_then(|code| code.to_str().ok())
                    .map(str::to_owned)
            })
        };
        let text = || ProtoGenerateRequest::Vllm(Box::default());
        let references = || {
            ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
                media_refs: Some(vllm::MediaRefs::default()),
                ..Default::default()
            }))
        };

        let pair = WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill: side("grpc://prefill:30000", WorkerType::Prefill, None),
            decode: side("grpc://decode:30000", WorkerType::Decode, Some("false")).into(),
            runtime_type: RuntimeType::Vllm,
        };
        assert_eq!(code(pd_batch_refusal(&[text(), text()], &pair, true)), None);
        assert_eq!(
            code(pd_batch_refusal(&[text(), references()], &pair, true)).as_deref(),
            Some("pd_decode_language_model_only_media_refs"),
            "the second sub-request alone is refused"
        );

        let single = WorkerSelection::Single {
            worker: side("grpc://single:30000", WorkerType::Regular, None).into(),
        };
        assert_eq!(
            code(pd_batch_refusal(&[text()], &single, true)).as_deref(),
            Some("pd_mode_requires_disaggregated_workers")
        );
    }

    #[test]
    fn pd_side_labels_reflect_each_sides_transport() {
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("ipc:///tmp/smg-test-prefill")
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Zmq)
                .build(),
        );
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://decode:30000")
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        );
        let selection = WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill,
            decode: decode.into(),
            runtime_type: RuntimeType::TokenSpeed,
        };
        assert_eq!(
            pd_side_labels(&selection),
            (
                metrics_labels::CONNECTION_ZMQ,
                metrics_labels::CONNECTION_GRPC
            ),
            "each PD side must carry its own transport label"
        );
    }

    #[test]
    fn clone_without_mm_pixels_keeps_pixels_on_the_original_only() {
        let mut request = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            request_id: "pd-1".to_string(),
            mm_inputs: Some(vllm::MultimodalInputs::default()),
            ..Default::default()
        }));
        let clone = request.clone_without_mm_pixels();
        let ProtoGenerateRequest::Vllm(original) = request else {
            panic!("expected vLLM request");
        };
        let ProtoGenerateRequest::Vllm(decode) = clone else {
            panic!("expected vLLM clone");
        };
        assert!(original.mm_inputs.is_some(), "prefill side keeps pixels");
        assert!(
            decode.mm_inputs.is_none(),
            "hash-less mm payload is dropped whole on the decode side"
        );
        assert_eq!(decode.request_id, "pd-1");
    }

    #[test]
    fn clone_without_mm_pixels_keeps_vllm_media_refs() {
        let refs = vllm::MediaRefs {
            items: vec![vllm::MediaRef {
                modality: smg_grpc_client::common_proto::Modality::Image as i32,
                url: "https://a/1.png".to_string(),
                ..Default::default()
            }],
        };
        let mut request = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            request_id: "pd-refs".to_string(),
            ..Default::default()
        }));
        request
            .set_media_refs(refs.clone())
            .expect("vLLM request accepts media refs");
        assert!(request.has_vllm_media_refs());
        let clone = request.clone_without_mm_pixels();
        let ProtoGenerateRequest::Vllm(decode) = clone else {
            panic!("expected vLLM clone");
        };
        assert_eq!(decode.media_refs, Some(refs));
        assert!(decode.mm_inputs.is_none());
    }

    #[test]
    fn clone_without_mm_pixels_or_media_refs_leaves_both_on_the_original() {
        let mut request = media_refs_request("pd-refs-out", 1);
        if let ProtoGenerateRequest::Vllm(req) = &mut request {
            req.mm_inputs = Some(vllm::MultimodalInputs {
                pixel_values: Some(vllm::TensorData {
                    shape: vec![1, 3],
                    dtype: "float32".to_string(),
                    payload: Some(vllm::tensor_data::Payload::Inline(vec![0; 12].into())),
                }),
                mm_hashes: vec!["h1".to_string()],
                mm_placeholders: vec![vllm::PlaceholderRange {
                    offset: 2,
                    length: 1,
                }],
                ..Default::default()
            });
        }
        let clone = request.clone_without_mm_pixels_or_media_refs();
        let ProtoGenerateRequest::Vllm(original) = request else {
            panic!("expected vLLM request");
        };
        let ProtoGenerateRequest::Vllm(side) = clone else {
            panic!("expected vLLM clone");
        };
        assert_eq!(
            original.media_refs.map(|refs| refs.items.len()),
            Some(1),
            "the original keeps its references"
        );
        assert!(
            original
                .mm_inputs
                .is_some_and(|mm| mm.pixel_values.is_some()),
            "and its pixels"
        );
        assert!(side.media_refs.is_none(), "the clone carries no references");
        let side_mm = side
            .mm_inputs
            .as_ref()
            .expect("the clone keeps the batch's identity");
        assert!(side_mm.pixel_values.is_none(), "but not its pixels");
        assert_eq!(side_mm.mm_hashes, vec!["h1".to_string()]);
        let Some(vllm::generate_request::Input::Tokenized(tokenized)) = &side.input else {
            panic!("the clone stays tokenized");
        };
        assert_eq!(tokenized.input_ids, vec![7, 8, 9]);
        assert_eq!(side.request_id, "pd-refs-out");
    }

    pub(crate) fn media_refs_request(id: &str, n: u32) -> ProtoGenerateRequest {
        let mut request = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            request_id: id.to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: "describe <|image|>".to_string(),
                    input_ids: vec![7, 8, 9],
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                n,
                ..Default::default()
            }),
            ..Default::default()
        }));
        request
            .set_media_refs(vllm::MediaRefs {
                items: vec![vllm::MediaRef {
                    modality: smg_grpc_client::common_proto::Modality::Image as i32,
                    url: "https://a/1.png".to_string(),
                    ..Default::default()
                }],
            })
            .expect("vLLM request accepts media refs");
        request
    }

    #[test]
    fn media_refs_request_never_fans_out() {
        let sglang = PdProtocol::for_runtime(RuntimeType::Sglang).unwrap();
        assert_eq!(sglang.dispatch, PdDispatch::Parallel);
        assert_eq!(pd_fanout_width(&media_refs_request("fan", 3), sglang), None);
    }

    #[test]
    fn clone_without_mm_pixels_keeps_vllm_identity_and_grid_tensors() {
        let grid = vllm::TensorData {
            shape: vec![1, 3],
            dtype: "int64".to_string(),
            payload: Some(vllm::tensor_data::Payload::Inline(vec![0; 24].into())),
        };
        let mut request = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            request_id: "pd-2".to_string(),
            mm_inputs: Some(vllm::MultimodalInputs {
                pixel_values: Some(vllm::TensorData::default()),
                model_specific_tensors: std::collections::HashMap::from([
                    ("image_grid_thw".to_string(), grid.clone()),
                    ("video_grid_thw".to_string(), vllm::TensorData::default()),
                    ("aspect_ratios".to_string(), grid.clone()),
                    ("second_per_grid_ts".to_string(), grid.clone()),
                    ("ts_sizes".to_string(), grid.clone()),
                    ("video_second_per_grid".to_string(), grid),
                ]),
                flat_keys: std::collections::HashMap::from([(
                    "second_per_grid_ts".to_string(),
                    "ts_sizes".to_string(),
                )]),
                im_token_id: Some(151_655),
                mm_placeholders: vec![vllm::PlaceholderRange {
                    offset: 3,
                    length: 4,
                }],
                mm_hashes: vec!["h1".to_string()],
                batched_keys: vec![
                    "pixel_values".to_string(),
                    "image_grid_thw".to_string(),
                    "aspect_ratios".to_string(),
                ],
                keep_on_cpu_keys: vec!["image_grid_thw".to_string()],
                ..Default::default()
            }),
            ..Default::default()
        }));
        let clone = request.clone_without_mm_pixels();
        let ProtoGenerateRequest::Vllm(original) = request else {
            panic!("expected vLLM request");
        };
        let ProtoGenerateRequest::Vllm(decode) = clone else {
            panic!("expected vLLM clone");
        };
        let original_mm = original.mm_inputs.expect("prefill side keeps mm_inputs");
        assert!(
            original_mm.pixel_values.is_some(),
            "prefill side keeps pixels"
        );
        assert_eq!(original_mm.model_specific_tensors.len(), 6);
        assert_eq!(original_mm.batched_keys.len(), 3);
        let decode_mm = decode.mm_inputs.expect("decode side keeps identity");
        assert!(
            decode_mm.pixel_values.is_none(),
            "decode side never carries pixels"
        );
        let mut decode_keys: Vec<_> = decode_mm.model_specific_tensors.keys().collect();
        decode_keys.sort();
        assert_eq!(
            decode_keys,
            vec![
                "image_grid_thw",
                "second_per_grid_ts",
                "ts_sizes",
                "video_second_per_grid"
            ]
        );
        assert_eq!(decode_mm.batched_keys, vec!["image_grid_thw".to_string()]);
        assert_eq!(
            decode_mm.keep_on_cpu_keys,
            vec!["image_grid_thw".to_string()]
        );
        assert_eq!(
            decode_mm.flat_keys,
            std::collections::HashMap::from([(
                "second_per_grid_ts".to_string(),
                "ts_sizes".to_string()
            )])
        );
        assert_eq!(decode_mm.mm_hashes, vec!["h1".to_string()]);
        assert_eq!(decode_mm.mm_placeholders.len(), 1);
        assert_eq!(decode_mm.im_token_id, Some(151_655));
    }

    #[test]
    fn clone_without_mm_pixels_keeps_tokenspeed_item_metadata() {
        let item = ts::MultimodalItem {
            encoder_input: Some(ts::TensorData::default()),
            placeholder_token_id: Some(7),
            ..Default::default()
        };
        let mut request = ProtoGenerateRequest::TokenSpeed(Box::new(ts::GenerateRequest {
            mm_inputs: Some(ts::MultimodalInputs { items: vec![item] }),
            ..Default::default()
        }));
        let clone = request.clone_without_mm_pixels();
        let ProtoGenerateRequest::TokenSpeed(original) = request else {
            panic!("expected TokenSpeed request");
        };
        let ProtoGenerateRequest::TokenSpeed(decode) = clone else {
            panic!("expected TokenSpeed clone");
        };
        let original_item = &original.mm_inputs.as_ref().unwrap().items[0];
        assert!(
            original_item.encoder_input.is_some(),
            "prefill side keeps encoder input"
        );
        let decode_item = &decode.mm_inputs.as_ref().unwrap().items[0];
        assert!(
            decode_item.encoder_input.is_none(),
            "decode side drops encoder input"
        );
        assert_eq!(
            decode_item.placeholder_token_id,
            Some(7),
            "decode side keeps per-item metadata"
        );
    }

    pub(crate) fn vllm_pd_mm_request() -> ProtoGenerateRequest {
        let grid = vllm::TensorData {
            shape: vec![1, 3],
            dtype: "int64".to_string(),
            payload: Some(vllm::tensor_data::Payload::Inline(vec![0; 24].into())),
        };
        let mut request = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            request_id: "pd-lmo".to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: vec![1, 2, 151_655, 151_655, 3],
                },
            )),
            mm_inputs: Some(vllm::MultimodalInputs {
                pixel_values: Some(vllm::TensorData::default()),
                model_specific_tensors: std::collections::HashMap::from([(
                    "image_grid_thw".to_string(),
                    grid,
                )]),
                im_token_id: Some(151_655),
                mm_placeholders: vec![vllm::PlaceholderRange {
                    offset: 2,
                    length: 2,
                }],
                mm_hashes: vec!["img-hash".to_string()],
                ..Default::default()
            }),
            extra_mm_inputs: vec![vllm::MultimodalInputs {
                mm_hashes: vec!["vid-hash".to_string()],
                modality: smg_grpc_client::common_proto::Modality::Video as i32,
                ..Default::default()
            }],
            ..Default::default()
        }));
        request.set_kv_transfer_params_json("{\"do_remote_prefill\":true}".to_string());
        request
            .set_media_refs(vllm::MediaRefs {
                items: vec![vllm::MediaRef {
                    modality: smg_grpc_client::common_proto::Modality::Image as i32,
                    url: "https://a/1.png".to_string(),
                    ..Default::default()
                }],
            })
            .expect("vLLM request accepts media refs");
        request
    }

    #[test]
    fn clone_without_mm_keeps_only_hashes_ids_and_kv_params() {
        let mut request = vllm_pd_mm_request();
        let clone = request.clone_without_mm();
        let ProtoGenerateRequest::Vllm(original) = request else {
            panic!("expected vLLM request");
        };
        let ProtoGenerateRequest::Vllm(decode) = clone else {
            panic!("expected vLLM clone");
        };

        let original_mm = original
            .mm_inputs
            .as_ref()
            .expect("prefill keeps mm_inputs");
        assert!(original_mm.pixel_values.is_some());
        assert!(original.media_refs.is_some());

        let Some(vllm::generate_request::Input::Tokenized(tokenized)) = &decode.input else {
            panic!("decode side stays tokenized");
        };
        assert_eq!(tokenized.input_ids, vec![1, 2, 151_655, 151_655, 3]);

        assert_eq!(
            decode.kv_transfer_params_json.as_deref(),
            Some("{\"do_remote_prefill\":true}")
        );

        assert!(decode.media_refs.is_none());

        let decode_mm = decode.mm_inputs.expect("hash identity kept");
        assert_eq!(decode_mm.mm_hashes, vec!["img-hash".to_string()]);
        assert!(decode_mm.pixel_values.is_none());
        assert!(decode_mm.model_specific_tensors.is_empty());
        assert!(decode_mm.mm_placeholders.is_empty());
        assert!(decode_mm.im_token_id.is_none());
        assert!(decode_mm.batched_keys.is_empty());
        assert!(decode_mm.flat_keys.is_empty());
        assert_eq!(decode.extra_mm_inputs.len(), 1);
        let extra = &decode.extra_mm_inputs[0];
        assert_eq!(extra.mm_hashes, vec!["vid-hash".to_string()]);
        assert_eq!(
            extra.modality,
            smg_grpc_client::common_proto::Modality::Video as i32
        );
    }

    #[test]
    fn clone_without_mm_drops_hashless_batches_whole() {
        let mut request = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            mm_inputs: Some(vllm::MultimodalInputs {
                pixel_values: Some(vllm::TensorData::default()),
                ..Default::default()
            }),
            ..Default::default()
        }));
        let clone = request.clone_without_mm();
        let ProtoGenerateRequest::Vllm(decode) = clone else {
            panic!("expected vLLM clone");
        };
        assert!(
            decode.mm_inputs.is_none(),
            "a hash-less batch carries no identity worth keeping"
        );
    }

    #[test]
    fn has_vllm_mrope_grids_reads_every_batch() {
        let plain = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            mm_inputs: Some(vllm::MultimodalInputs {
                mm_hashes: vec!["h".to_string()],
                ..Default::default()
            }),
            ..Default::default()
        }));
        assert!(!plain.has_vllm_mrope_grids());

        let mut mixed = vllm_pd_mm_request();
        let ProtoGenerateRequest::Vllm(req) = &mut mixed else {
            panic!("expected vLLM request");
        };
        req.mm_inputs
            .as_mut()
            .unwrap()
            .model_specific_tensors
            .clear();
        req.extra_mm_inputs[0]
            .model_specific_tensors
            .insert("video_grid_thw".to_string(), vllm::TensorData::default());
        assert!(mixed.has_vllm_mrope_grids());

        let text = ProtoGenerateRequest::Vllm(Box::default());
        assert!(!text.has_vllm_mrope_grids());
    }

    #[test]
    fn has_kv_transfer_params_reads_both_wire_forms() {
        let mut json = ProtoGenerateRequest::Vllm(Box::default());
        assert!(!json.has_kv_transfer_params());
        json.set_kv_transfer_params_json("{\"do_remote_prefill\":true}".to_string());
        assert!(json.has_kv_transfer_params());

        let mut typed = ProtoGenerateRequest::Vllm(Box::default());
        typed.set_kv_transfer_params("10.0.0.1".to_string(), 8998);
        assert!(typed.has_kv_transfer_params());

        assert!(!tokenspeed_request(1, None).has_kv_transfer_params());
    }

    #[test]
    fn sanitize_sampling_for_prefill_forces_length_capped_finish() {
        let mut request = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(128),
                min_tokens: 16,
                n: 4,
                stop: vec!["</s>".to_string()],
                stop_token_ids: vec![2],
                ignore_eos: false,
                ..Default::default()
            }),
            ..Default::default()
        }));
        request.sanitize_sampling_for_prefill(1);
        let ProtoGenerateRequest::Vllm(req) = request else {
            panic!("expected vLLM request");
        };
        let params = req.sampling_params.unwrap();
        assert_eq!(params.max_tokens, Some(1));
        assert_eq!(params.min_tokens, 0);
        assert_eq!(params.n, 1);
        assert!(params.stop.is_empty());
        assert!(params.stop_token_ids.is_empty());
        assert!(params.ignore_eos);
    }

    #[test]
    fn sampling_n_defaults_to_one() {
        let unset = ProtoGenerateRequest::Vllm(Box::default());
        assert_eq!(unset.sampling_n(), 1);

        let zero = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            sampling_params: Some(vllm::SamplingParams {
                n: 0,
                ..Default::default()
            }),
            ..Default::default()
        }));
        assert_eq!(zero.sampling_n(), 1);

        let four = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            sampling_params: Some(vllm::SamplingParams {
                n: 4,
                ..Default::default()
            }),
            ..Default::default()
        }));
        assert_eq!(four.sampling_n(), 4);
    }

    #[test]
    fn kv_transfer_params_json_complete_accessor_filters_empty() {
        use crate::routers::grpc::proto_wrapper::ProtoGenerateComplete;

        let mut complete = ProtoGenerateComplete::Vllm(Box::new(vllm::GenerateComplete {
            kv_transfer_params_json: Some(r#"{"do_remote_prefill":true}"#.to_string()),
            ..Default::default()
        }));
        assert_eq!(
            complete.take_kv_transfer_params_json().as_deref(),
            Some(r#"{"do_remote_prefill":true}"#)
        );
        assert_eq!(complete.take_kv_transfer_params_json(), None);

        let mut empty = ProtoGenerateComplete::Vllm(Box::new(vllm::GenerateComplete {
            kv_transfer_params_json: Some(String::new()),
            ..Default::default()
        }));
        assert_eq!(empty.take_kv_transfer_params_json(), None);

        let mut unset = ProtoGenerateComplete::Vllm(Box::default());
        assert_eq!(unset.take_kv_transfer_params_json(), None);
    }

    #[cfg(all(
        feature = "jemalloc-stats",
        not(target_env = "msvc"),
        not(target_env = "musl")
    ))]
    #[test]
    fn kv_transfer_params_json_is_taken_without_a_copy() {
        use crate::routers::grpc::{
            proto_wrapper::ProtoGenerateComplete, testing::bytes_allocated_during,
        };

        let mut complete = ProtoGenerateComplete::Vllm(Box::new(vllm::GenerateComplete {
            kv_transfer_params_json: Some("x".repeat(1024)),
            ..Default::default()
        }));
        let mut taken = None;
        let bytes = bytes_allocated_during(|| taken = complete.take_kv_transfer_params_json());
        assert_eq!(bytes, 0);
        assert_eq!(taken.map(|json| json.len()), Some(1024));
    }

    #[tokio::test]
    async fn a_single_dispatch_is_booked_on_its_worker_before_its_call_answers() {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://w1:30000").build());
        fn books(worker: &Arc<dyn Worker>) -> (Duration, usize) {
            (
                worker.runtime_state().unwrap().prefill_backlog(),
                worker.runtime_state().unwrap().tracked_load(),
            )
        }
        // 4,096 prompt tokens at the cold prior read as 409 ms of backlog.
        let pending = Duration::from_millis(409);
        let none = (Duration::ZERO, 0);
        for (streaming, pile) in [(true, 1), (false, 0)] {
            let seen = Arc::new(std::sync::Mutex::new(None));
            let call = {
                let worker = Arc::clone(&worker);
                let seen = Arc::clone(&seen);
                async move {
                    *seen.lock().unwrap() = Some(books(&worker));
                    Ok(ProtoStream::Fanout(FanoutStream::<ProtoStream>::new(
                        Vec::new(),
                    )))
                }
            };
            let stream =
                dispatch_single_booked(call, Some(&worker), 4_096, streaming, Instant::now())
                    .await
                    .expect("the call answered");
            assert_eq!(
                seen.lock().unwrap().take(),
                Some((pending, pile)),
                "pending prefill and in the pile while the call runs (streaming {streaming})"
            );
            assert_eq!(
                books(&worker),
                (pending, pile),
                "handed to the stream: booked once, not again"
            );
            drop(stream);
            assert_eq!(books(&worker), none, "released with the stream");
        }
        let failed = dispatch_single_booked(
            async { Err(tonic::Status::unavailable("refused")) },
            Some(&worker),
            4_096,
            true,
            Instant::now(),
        )
        .await;
        assert!(failed.is_err(), "the call's failure is the dispatch's");
        assert_eq!(
            books(&worker),
            none,
            "a call that fails gives the booking back"
        );
    }

    fn grouped_worker(url: &str, size: usize) -> WorkerSelection {
        WorkerSelection::Single {
            worker: Arc::new(
                BasicWorkerBuilder::new(url)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .connection_mode(ConnectionMode::Zmq)
                    .zmq_engine_group(size)
                    .build(),
            )
            .into(),
        }
    }

    fn pinned_rank(request: &ProtoGenerateRequest) -> Option<i32> {
        let ProtoGenerateRequest::TokenSpeed(request) = request else {
            panic!("expected a TokenSpeed request");
        };
        request.data_parallel_rank
    }

    fn attempt(
        sticky: GroupedDpSticky,
        workers: &WorkerSelection,
        key: Option<&str>,
    ) -> Option<i32> {
        attempt_on(sticky, workers, None, key)
    }

    fn attempt_on(
        sticky: GroupedDpSticky,
        workers: &WorkerSelection,
        pinnable_ranks: Option<usize>,
        key: Option<&str>,
    ) -> Option<i32> {
        let mut plan = ExecutionPlan::Single(ProtoRequest::Generate(tokenspeed_request(1, None)));
        pin_grouped_dp_rank(&mut plan, workers, || pinnable_ranks, key, sticky);
        let ExecutionPlan::Single(ProtoRequest::Generate(request)) = &plan else {
            panic!("the plan stays a single generate request");
        };
        pinned_rank(request)
    }

    #[test]
    fn with_pinning_off_no_request_is_pinned() {
        let workers = grouped_worker("ipc:///tmp/unpinned.ipc", 2);
        assert_eq!(attempt(GroupedDpSticky::Off, &workers, Some("conv")), None);
    }

    #[test]
    fn hash_placement_pins_every_key_to_its_hash_rank() {
        fn hashed(key: &str, size: usize) -> i32 {
            (xxhash_rust::xxh3::xxh3_64(key.as_bytes()) % size as u64) as i32
        }

        for size in [2, 3, 8] {
            let workers = grouped_worker(&format!("ipc:///tmp/hash-{size}.ipc"), size);
            for i in 0..100 {
                let key = format!("conv-{i}");
                for _ in 0..2 {
                    let rank = attempt(GroupedDpSticky::Hash, &workers, Some(&key));
                    assert_eq!(rank, Some(hashed(&key, size)), "{key} of {size}");
                }
            }
        }
    }

    #[test]
    fn a_key_whose_rank_the_connection_cannot_place_is_left_to_the_connector() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        let workers = grouped_worker("ipc:///tmp/partial.ipc", 4);
        let hash = |ranks: usize, key: &str| {
            attempt_on(GroupedDpSticky::Hash, &workers, Some(ranks), Some(key))
        };
        let mut left = 0;
        for i in 0..32 {
            let key = format!("conv-{i}");
            let hashed = hash_rank(&key, 4) as i32;
            let rank = hash(2, &key);
            assert_eq!(rank, (hashed < 2).then_some(hashed), "{key}, 2 of 4 placed");
            left += usize::from(rank.is_none());
            assert_eq!(hash(4, &key), Some(hashed), "{key}, all 4 placed");
            assert_eq!(hash(0, &key), None, "{key}, none placed");
        }
        assert!((1..32).contains(&left), "keys on either side: {left} left");
        logs.assert(|lines: &[&str]| {
            let logged: Vec<&&str> = lines
                .iter()
                .filter(|line| line.contains("keeps the connector's pick"))
                .collect();
            let placing = |ranks: usize| {
                let ranks = format!("pinnable_ranks={ranks}");
                logged
                    .iter()
                    .filter(|line| {
                        line.contains("ipc:///tmp/partial.ipc")
                            && line.contains("size=4")
                            && line.contains(&ranks)
                    })
                    .count()
            };
            if (logged.len(), placing(2), placing(0)) == (left + 32, left, 32) {
                Ok(())
            } else {
                Err(format!(
                    "{left} lines placing 2 and 32 placing none expected: {logged:?}"
                ))
            }
        });
    }

    #[test]
    fn a_group_its_engines_declared_is_pinned_by_the_engines_connected() {
        let workers = WorkerSelection::Single {
            worker: Arc::new(
                BasicWorkerBuilder::new("ipc:///tmp/declared.ipc")
                    .runtime_type(RuntimeType::TokenSpeed)
                    .connection_mode(ConnectionMode::Zmq)
                    .build(),
            )
            .into(),
        };
        let hash = |ranks: usize, key: &str| {
            attempt_on(GroupedDpSticky::Hash, &workers, Some(ranks), Some(key))
        };
        for i in 0..32 {
            let key = format!("conv-{i}");
            assert_eq!(hash(4, &key), Some(hash_rank(&key, 4) as i32), "{key}");
        }
        assert_eq!(hash(1, "conv"), None, "one engine");
    }

    #[test]
    fn only_a_grouped_worker_is_pinned() {
        let single = |builder: BasicWorkerBuilder| WorkerSelection::Single {
            worker: Arc::new(builder.connection_mode(ConnectionMode::Zmq).build()).into(),
        };
        for workers in [
            single(BasicWorkerBuilder::new("ipc:///tmp/ranked.ipc").dp_config(1, 2)),
            single(BasicWorkerBuilder::new("ipc:///tmp/ungrouped.ipc")),
            single(BasicWorkerBuilder::new("ipc:///tmp/one.ipc").zmq_engine_group(1)),
            tokenspeed_pair(),
        ] {
            assert_eq!(attempt(GroupedDpSticky::Hash, &workers, Some("conv")), None);
        }
    }

    #[test]
    fn only_a_single_generate_request_with_a_sticky_key_is_pinned() {
        let workers = grouped_worker("ipc:///tmp/unkeyed.ipc", 2);
        assert_eq!(
            attempt(GroupedDpSticky::Hash, &workers, None),
            None,
            "no sticky key"
        );

        let mut batch = ExecutionPlan::Batch {
            kind: ExecutionPlanKind::Single,
            shared_request_id: "batch".to_string(),
            requests: vec![tokenspeed_request(1, None), tokenspeed_request(1, None)],
        };
        pin_grouped_dp_rank(
            &mut batch,
            &workers,
            || None,
            Some("conv"),
            GroupedDpSticky::Hash,
        );
        assert!(
            batch
                .generate_requests_mut()
                .all(|request| pinned_rank(request).is_none()),
            "a batch's prompts"
        );
    }

    fn grouped_pair(prefill: Option<usize>, decode: Option<usize>) -> WorkerSelection {
        let worker = |url: &str, worker_type, engines: Option<usize>| -> Arc<dyn Worker> {
            let mut builder = BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .runtime_type(RuntimeType::TokenSpeed)
                .connection_mode(ConnectionMode::Zmq);
            if let Some(engines) = engines {
                builder = builder.zmq_engine_group(engines);
            }
            Arc::new(builder.build())
        };
        WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill: worker("ipc:///tmp/pd-prefill.ipc", WorkerType::Prefill, prefill),
            decode: worker("ipc:///tmp/pd-decode.ipc", WorkerType::Decode, decode).into(),
            runtime_type: RuntimeType::TokenSpeed,
        }
    }

    fn room_of(request: &ProtoGenerateRequest) -> Option<i64> {
        match request {
            ProtoGenerateRequest::TokenSpeed(request) => request
                .kv_bootstrap_info
                .as_ref()
                .map(|info| info.bootstrap_room),
            _ => None,
        }
    }

    fn pd_attempt(
        sticky: GroupedDpSticky,
        workers: &WorkerSelection,
        engines: Option<usize>,
        key: Option<&str>,
    ) -> (Option<RoomResidue>, i64) {
        let mut request = tokenspeed_request(1, None);
        maybe_inject_pd_rendezvous(&mut request, workers);
        let mut plan = ExecutionPlan::PrefillDecode(request);
        let residue = pin_grouped_dp_prefill_room(&mut plan, workers, || engines, key, sticky);
        let ExecutionPlan::PrefillDecode(request) = &plan else {
            panic!("the plan stays a PD request");
        };
        assert_eq!(pinned_rank(request), None, "no rank pin on the request");
        let room = room_of(request).expect("a PD request carries a room");
        assert!(room >= 0);
        if let Some(RoomResidue { rank, ranks }) = residue {
            assert_eq!(room % ranks as i64, rank as i64, "{room}");
        }
        (residue, room)
    }

    #[test]
    fn a_pd_prefill_room_carries_the_sticky_keys_rank() {
        for size in [2, 4, 8] {
            let workers = grouped_pair(Some(size), Some(size));
            let attempt = |sticky, key: &str| pd_attempt(sticky, &workers, Some(size), Some(key));
            let mut seen = HashSet::new();
            for i in 0..64 {
                let key = format!("conv-{i}");
                let rank = hash_rank(&key, size);
                let (first, first_room) = attempt(GroupedDpSticky::Hash, &key);
                let (again, again_room) = attempt(GroupedDpSticky::Hash, &key);
                assert_eq!(first, Some(RoomResidue { rank, ranks: size }), "{key}");
                assert_eq!(again, first, "{key}, retried");
                assert_ne!(first_room, again_room, "each attempt mints a fresh room");
                seen.insert(rank);
            }
            assert_eq!(seen.len(), size, "64 keys reach every engine of {size}");
            let unpinned: HashSet<i64> = (0..256)
                .map(|_| attempt(GroupedDpSticky::Off, "conv-0"))
                .map(|(residue, room)| {
                    assert_eq!(residue, None, "pinning off");
                    room % size as i64
                })
                .collect();
            assert_eq!(unpinned.len(), size);
        }
    }

    #[test]
    fn an_unsized_pd_prefill_room_is_pinned_by_its_engine_count() {
        let unsized_pair = grouped_pair(None, None);
        let (sized_2, sized_4) = (grouped_pair(Some(2), None), grouped_pair(Some(4), None));
        for i in 0..64 {
            let key = format!("conv-{i}");
            let pin = |workers: &WorkerSelection, engines| {
                pd_attempt(GroupedDpSticky::Hash, workers, engines, Some(&key)).0
            };
            let rank = hash_rank(&key, 4);
            let expected = Some(RoomResidue { rank, ranks: 4 });
            assert_eq!(pin(&unsized_pair, Some(4)), expected, "{key}: connected");
            assert_eq!(pin(&sized_2, Some(4)), expected, "{key}: over dp_size");
            assert_eq!(pin(&sized_4, None), expected, "{key}: dp_size alone");
        }
        let unpinned: HashSet<i64> = (0..256)
            .map(|_| pd_attempt(GroupedDpSticky::Hash, &unsized_pair, None, Some("conv")))
            .map(|(residue, room)| {
                assert_eq!(residue, None, "no size and no count");
                room % 4
            })
            .collect();
        assert_eq!(unpinned.len(), 4, "the room stays random");
    }

    #[test]
    fn every_sample_of_a_sticky_pd_request_carries_the_keys_prefill_rank() {
        let workers = grouped_pair(Some(4), Some(4));
        let mut request = tokenspeed_request(8, None);
        maybe_inject_pd_rendezvous(&mut request, &workers);
        let mut plan = ExecutionPlan::PrefillDecode(request);
        let residue = pin_grouped_dp_prefill_room(
            &mut plan,
            &workers,
            || Some(4),
            Some("conv-7"),
            GroupedDpSticky::Hash,
        );
        let rank = hash_rank("conv-7", 4);
        assert_eq!(residue, Some(RoomResidue { rank, ranks: 4 }));
        let ExecutionPlan::PrefillDecode(request) = &plan else {
            panic!("the plan stays a PD request");
        };

        let rooms_of = |residue| -> Vec<i64> {
            pd_fanout_requests(request, 8, &workers, residue)
                .iter()
                .map(|sub| room_of(sub).expect("a sample carries a room"))
                .collect()
        };
        let rooms: HashSet<i64> = rooms_of(residue).into_iter().collect();
        assert_eq!(rooms.len(), 8, "a room per sample");
        for room in rooms {
            assert!(room >= 0);
            assert_eq!(room % 4, rank as i64, "{room}");
        }
        let unpinned: HashSet<i64> = (0..32)
            .flat_map(|_| rooms_of(None))
            .map(|room| room % 4)
            .collect();
        assert_eq!(unpinned.len(), 4, "unpinned samples' rooms stay random");
    }

    #[test]
    fn only_a_single_tokenspeed_pd_request_to_a_grouped_prefill_worker_is_pinned() {
        let workers = grouped_pair(Some(4), Some(4));
        let hashed = |workers: &WorkerSelection, engines, key| {
            pd_attempt(GroupedDpSticky::Hash, workers, engines, key).0
        };
        assert_eq!(hashed(&workers, Some(4), None), None, "no sticky key");
        let one = grouped_pair(None, None);
        assert_eq!(hashed(&one, Some(1), Some("conv")), None, "one engine");

        let ranked = |url, worker_type| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(worker_type)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .dp_config(3, 4)
                    .build(),
            )
        };
        let dp_aware = WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill: ranked("grpc://prefill:30000", WorkerType::Prefill),
            decode: ranked("grpc://decode:30000", WorkerType::Decode).into(),
            runtime_type: RuntimeType::TokenSpeed,
        };
        let (residue, room) = pd_attempt(GroupedDpSticky::Hash, &dp_aware, None, Some("conv"));
        assert_eq!((residue, room % 4), (None, 3), "dp-aware: as minted");

        let minted = || {
            let mut request = tokenspeed_request(1, None);
            maybe_inject_pd_rendezvous(&mut request, &workers);
            request
        };
        for mut plan in [
            ExecutionPlan::Batch {
                kind: ExecutionPlanKind::PrefillDecode,
                shared_request_id: "batch".to_string(),
                requests: vec![minted(), minted()],
            },
            ExecutionPlan::EncodePrefillDecode { request: minted() },
            ExecutionPlan::PrefillDecode(ProtoGenerateRequest::Vllm(Box::default())),
        ] {
            let rooms = |plan: &mut ExecutionPlan| -> Vec<Option<i64>> {
                plan.generate_requests_mut()
                    .map(|request| room_of(request))
                    .collect()
            };
            let minted_rooms = rooms(&mut plan);
            let residue = pin_grouped_dp_prefill_room(
                &mut plan,
                &workers,
                || Some(4),
                Some("conv"),
                GroupedDpSticky::Hash,
            );
            assert_eq!(residue, None, "{minted_rooms:?}");
            assert_eq!(rooms(&mut plan), minted_rooms, "left as minted");
        }
    }

    #[test]
    fn the_batch_breaker_sample_is_the_worst_answer_by_the_workers_reading() {
        use tonic::{Code, Status};
        let worker_with = |resilience: ResolvedResilience| {
            BasicWorkerBuilder::new("grpc://worker:30000")
                .connection_mode(ConnectionMode::Grpc)
                .resilience(resilience)
                .build()
        };
        let default = worker_with(ResolvedResilience::default());
        let err = |code: Code| Err::<(), _>(Status::new(code, "the stub's answer"));
        let sample = |answers: &[Result<(), Status>]| batch_breaker_status(answers, &default);

        assert_eq!(sample(&[Ok(()), err(Code::ResourceExhausted)]), Some(429));
        assert_eq!(
            sample(&[err(Code::ResourceExhausted), err(Code::Unavailable)]),
            Some(503)
        );
        assert_eq!(
            sample(&[err(Code::InvalidArgument), err(Code::ResourceExhausted)]),
            Some(429)
        );
        assert_eq!(
            sample(&[err(Code::InvalidArgument), Ok(()), err(Code::Unavailable)]),
            Some(503)
        );
        assert_eq!(
            sample(&[err(Code::Unavailable), Ok(()), err(Code::InvalidArgument)]),
            Some(503)
        );
        assert_eq!(sample(&[Ok(()), Ok(())]), Some(200));
        assert_eq!(sample(&[]), None);
        let media_fault = Err::<(), _>(Status::unavailable(
            "HTTP error while fetching media: 404 Not Found",
        ));
        assert_eq!(sample(&[media_fault, Ok(())]), Some(200));

        let capacity_503 = worker_with(ResolvedResilience {
            capacity_status_codes: [503].into_iter().collect(),
            ..ResolvedResilience::default()
        });
        let answers = [err(Code::Internal), err(Code::Unavailable)];
        assert!(matches!(
            batch_breaker_status(&answers, &default),
            Some(500 | 503)
        ));
        assert_eq!(batch_breaker_status(&answers, &capacity_503), Some(500));
    }

    pub(crate) fn bears_untold_end(response: &Response) -> bool {
        response.extensions().get::<UntoldEnd>().is_some()
    }

    fn heard_of(heard: &Heard) -> Vec<String> {
        heard.lock().expect("the stage heard").clone()
    }

    #[test]
    fn the_plan_takes_the_end_a_failed_dispatch_owes_off_its_answer_and_tells_it() {
        let failed = || error::internal_error("stub_failed", "the stub's answer");

        for (status, answered, end_heard) in [
            (500, true, "completed ServerError 500"),
            (503, false, "completed ConnectFailed 503"),
        ] {
            let (heard, guard, end) = heard_request();
            let mut answer = failed();
            let owed = UntoldEnd { status, answered };
            owed.mark(&mut answer);
            assert!(bears_untold_end(&answer));
            let mut result = Err(answer);
            tell_end(&mut result, end);
            assert!(result.is_err_and(|answer| !bears_untold_end(&answer)));
            drop(guard);
            assert_eq!(heard_of(&heard), ["issued", "dispatched Single", end_heard]);
        }

        let (heard, guard, end) = heard_request();
        let mut result = Err(failed());
        tell_end(&mut result, end);
        drop((result, guard));
        assert_eq!(
            heard_of(&heard),
            ["issued", "dispatched Single", "completed Cancelled"]
        );

        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://w:30000").build());
        let classic = WorkerSelection::Single {
            worker: worker.into(),
        };
        for selection in [classic, tokenspeed_pair()] {
            assert!(!selection.tells_end() && !selection.decode_tells_end());
            let owed = UntoldEnd::owed(&selection, || panic!("no end is owed"));
            assert!(owed.is_none());
            let mut answer = failed();
            owe_decode_end(&mut answer, &selection, || panic!("no end is owed"));
            assert!(!bears_untold_end(&answer));
        }
    }

    fn heard_pair_dispatch() -> (Heard, WorkerSelection, PrefillLoadGuard, LoadGuards) {
        let (heard, pair) = heard_pair();
        let prefill = PrefillLoadGuard::Unbounded {
            _guard: pair.prefill.guard(None),
        };
        let workers = WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill: Arc::clone(pair.prefill.worker()),
            decode: pair.decode,
            runtime_type: RuntimeType::TokenSpeed,
        };
        let guards = LoadGuards::new(&workers, None);
        (heard, workers, prefill, guards)
    }

    fn ends_of(heard: &Heard) -> Vec<String> {
        let mut ends = heard_of(heard);
        ends.retain(|word| word.starts_with("completed") || word.starts_with("released"));
        ends.sort();
        ends
    }

    #[test]
    fn a_silence_verdict_is_told_to_the_side_the_breaker_charges() {
        let verdict =
            |words: &str| tonic::Status::deadline_exceeded(format!("{words} 3s of its dispatch"));
        let rows = [
            (
                verdict(PREFILL_SILENCE_MESSAGE),
                [
                    "completed Decode Cancelled",
                    "completed Prefill Timeout 504",
                ],
            ),
            (
                verdict(DECODE_SILENCE_MESSAGE),
                [
                    "completed Decode Timeout 504",
                    "completed Prefill Cancelled",
                ],
            ),
        ];
        for (silence, ends) in rows {
            let (heard, workers, prefill, guards) = heard_pair_dispatch();
            assert!(workers.decode_tells_end() && !workers.tells_end());
            let on_the_prefill = tell_sampled_prefill_failure(&prefill, &silence);
            let answer = pd_side_error(
                PdSide::Prefill,
                metrics_labels::CONNECTION_GRPC,
                &silence,
                &workers,
            );
            assert_eq!(bears_untold_end(&answer), !on_the_prefill, "{silence:?}");
            let mut result = Err(answer);
            tell_end(&mut result, workers.decode_end(Some(&guards)));
            assert!(result.is_err_and(|answer| !bears_untold_end(&answer)));
            drop((prefill, guards));
            assert_eq!(ends_of(&heard), ends, "{silence:?}");
        }
    }

    #[test]
    fn two_failed_dispatches_tell_each_side_as_the_breaker_samples_it() {
        let encode_failed = tonic::Status::failed_precondition(format!(
            "{ENCODE_DISPATCH_FAILED_MESSAGE} (dispatch): refused"
        ));
        let stalled = tonic::Status::deadline_exceeded(format!(
            "{DECODE_SILENCE_MESSAGE} 3s of the prefill side's dispatch"
        ));
        let rows = [
            (
                tonic::Status::unavailable("the prefill refused"),
                [
                    "completed Decode ServerError 500",
                    "completed Prefill ServerError 503",
                ],
            ),
            (
                encode_failed,
                ["completed Decode Cancelled", "completed Prefill Cancelled"],
            ),
            (
                stalled,
                [
                    "completed Decode Timeout 504",
                    "completed Prefill Cancelled",
                ],
            ),
        ];
        for (prefill_failure, ends) in rows {
            let (heard, workers, prefill, guards) = heard_pair_dispatch();
            let row = format!("{prefill_failure:?}");
            let grpc = metrics_labels::CONNECTION_GRPC;
            let decode_failure = tonic::Status::internal("the decode failed");
            let sampled_apart = tell_sampled_prefill_failure(&prefill, &prefill_failure);
            let prefill_answer = pd_side_error(PdSide::Prefill, grpc, &prefill_failure, &workers);
            let decode_answer = pd_side_error(PdSide::Decode, grpc, &decode_failure, &workers);
            let answer = both_sides_failed(prefill_answer, decode_answer, sampled_apart);
            let mut result = Err(answer);
            tell_end(&mut result, workers.decode_end(Some(&guards)));
            assert!(
                result.is_err_and(|answer| !bears_untold_end(&answer)),
                "{row}"
            );
            drop((prefill, guards));
            assert_eq!(ends_of(&heard), ends, "{row}");
        }
    }

    #[test]
    fn a_classic_batchs_streams_take_no_layer() {
        use crate::routers::grpc::proto_wrapper::{FanoutStream, ProtoStream};

        let unit = || ExecutionResult::Single {
            stream: ProtoStream::Fanout(FanoutStream::new(Vec::new())),
            dispatch_start: Instant::now(),
        };
        let mut batch = ExecutionResult::Batch {
            results: vec![unit(), unit()],
        };
        batch.report_through(RequestEnd::default());
        let ExecutionResult::Batch { results } = &batch else {
            panic!("a batch");
        };
        for result in results {
            assert!(matches!(
                result,
                ExecutionResult::Single {
                    stream: ProtoStream::Fanout(_),
                    ..
                }
            ));
        }
    }

    #[tokio::test]
    async fn a_batchs_streams_tell_one_end_and_its_first_failure_stands() {
        let orders: [([&'static str; 2], &[usize], &str); 4] = [
            (
                ["13", "0"],
                &[0, 1],
                "completed ServerError 500 in 2 out 24",
            ),
            (
                ["0", "13"],
                &[0, 1],
                "completed ServerError 500 in 2 out 24",
            ),
            (["0", "0"], &[0, 1], "completed Ok 200 in 2 out 24"),
            (["0", "0"], &[1], "completed Cancelled in 1 out 12"),
        ];
        for (statuses, read, end_heard) in orders {
            let (heard, guard, end) = heard_request();
            let mut results = Vec::new();
            let mut servers = Vec::new();
            for status in statuses {
                let (stream, server) = scripted_stream(vec![complete(0, "stop")], status).await;
                servers.push(server);
                results.push(ExecutionResult::Single {
                    stream,
                    dispatch_start: Instant::now(),
                });
            }
            let mut batch = ExecutionResult::Batch { results };
            batch.report_through(end);
            let ExecutionResult::Batch { results } = &mut batch else {
                panic!("a batch");
            };
            for &index in read {
                let ExecutionResult::Single { stream, .. } = &mut results[index] else {
                    panic!("a single request's result");
                };
                while stream.next().await.is_some() {}
            }
            drop((batch, guard));
            assert_eq!(
                heard_of(&heard),
                ["issued", "dispatched Single", end_heard],
                "{statuses:?}, read {read:?}"
            );
        }
    }

    #[tokio::test]
    async fn a_batchs_stream_that_ended_ahead_of_its_layer_waits_for_its_siblings() {
        let (heard, guard, end) = heard_request();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://d:30000").build());
        let (ended, _first) = scripted_stream(Vec::new(), "0").await;
        let mut ended = ended.tracked_decode_side(worker, None);
        assert_eq!(ended.first_response().await, FirstItem::End);
        let (failing, _second) = scripted_stream(vec![complete(0, "stop")], "13").await;
        let unit = |stream| ExecutionResult::Single {
            stream,
            dispatch_start: Instant::now(),
        };
        let mut batch = ExecutionResult::Batch {
            results: vec![unit(ended), unit(failing)],
        };
        batch.report_through(end);
        let ExecutionResult::Batch { results } = &mut batch else {
            panic!("a batch");
        };
        for result in results {
            let ExecutionResult::Single { stream, .. } = result else {
                panic!("a single request's result");
            };
            while stream.next().await.is_some() {}
        }
        drop((batch, guard));
        assert_eq!(
            heard_of(&heard),
            [
                "issued",
                "dispatched Single",
                "completed ServerError 500 in 1 out 12"
            ]
        );
    }

    #[tokio::test]
    #[expect(
        clippy::disallowed_methods,
        reason = "bounded test fixture; mock engine task is explicitly aborted"
    )]
    async fn a_sequential_pd_batch_times_its_shared_outcome_from_the_batch_dispatch() {
        use std::sync::Mutex;

        use mock_worker::{
            config::{Config as MockConfig, SchedulerWire},
            grpc::serve_with_listener,
            overrides::fresh_for_port,
        };
        use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
        use smg_grand_central::{
            document::{AppliedSpec, PolicySpec},
            engine::{Candidate, RequestFacts, Scorer, TieBand},
            stages::{Lifecycle, StageRegistry},
            tracking::{EventSet, Lease, Outcome},
        };
        use smg_grpc_client::{
            vllm_proto::{
                generate_request::Input, GenerateRequest, SamplingParams, TokenizedInput,
            },
            VllmEngineClient,
        };
        use smg_worker::identity::basic::WorkerLoadGuard;
        use tokio::net::TcpListener;

        use crate::routers::{
            common::{
                placement::{
                    hold::placed_or_limited,
                    tests::{engine_on, engine_registry},
                    PlacementInputs, RequestEnd, Stated,
                },
                snapshot::WorkerRegistry,
            },
            grpc::{backend_client::BackendClient, client::GrpcClient},
        };

        #[derive(Debug)]
        struct HearsTtft(Arc<Mutex<Vec<u32>>>);

        impl Scorer for HearsTtft {
            fn name(&self) -> &'static str {
                "batch_ttft"
            }

            fn score(
                &self,
                _: &RequestFacts<'_>,
                _: &[Candidate],
                _: &[u32],
                out: &mut [f32],
            ) -> TieBand {
                out.fill(0.0);
                TieBand::NORMALIZED
            }
        }

        impl Lifecycle for HearsTtft {
            fn hears(&self) -> EventSet {
                EventSet::LEASE
            }

            fn on_completed(&self, _: &Lease, outcome: &Outcome) {
                self.0
                    .lock()
                    .expect("the stage heard")
                    .push(outcome.ttft_micros);
            }
        }

        let heard = Arc::new(Mutex::new(Vec::new()));
        let kept = Arc::clone(&heard);
        let mut stages = StageRegistry::builtin();
        stages
            .scorer("batch_ttft", move || Box::new(HearsTtft(Arc::clone(&kept))))
            .expect("a free name");
        let document: PolicySpec = serde_json::from_str(
            r#"{"apiVersion":"smg.policy/v1","generation":1,"profiles":{"p":{"score":["batch_ttft"],"pick":"best"}}}"#,
        )
        .expect("a policy document");
        let spec = AppliedSpec::validate_in(&document, &stages, &[]).expect("valid");
        let policies = engine_registry();
        engine_on(&policies, spec);
        let registry = WorkerRegistry::new();
        let regular = BasicWorkerBuilder::new("grpc://w:30000")
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        registry.register(Arc::new(regular)).expect("registers");
        let guard = placed_or_limited(
            &registry,
            &policies,
            PlacementInputs::default(),
            Stated::nothing,
        )
        .expect("places")
        .guard(None);

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock worker");
        let port = listener.local_addr().expect("mock worker address").port();
        let config = Arc::new(MockConfig {
            admin_port: None,
            host: "127.0.0.1".to_owned(),
            http_base_port: 0,
            http_count: 0,
            grpc_base_port: port,
            grpc_count: 1,
            grpc_wire: SchedulerWire::Vllm,
            zmq_handshake: None,
            zmq_count: 0,
            zmq_start_index: 0,
            model_id: "m".to_owned(),
            tokenizer_path: "m".to_owned(),
            gen_delay: Duration::ZERO,
            output_tokens: 2,
            realistic: false,
            ..MockConfig::default()
        });
        fresh_for_port(port);
        let engine = tokio::spawn(serve_with_listener(config, listener));
        let url = format!("http://127.0.0.1:{port}");
        let vllm = VllmEngineClient::connect(&url)
            .await
            .expect("connect mock vllm");
        let client = BackendClient::Grpc(GrpcClient::Vllm(vllm));
        let clients = ClientSelection::Disaggregated {
            prefill: client.clone(),
            decode: client,
        };
        let side = |url, worker_type| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(worker_type)
                    .runtime_type(RuntimeType::Vllm)
                    .connection_mode(ConnectionMode::Grpc)
                    .build(),
            )
        };
        let prefill = side("grpc://p:1", WorkerType::Prefill);
        let decode = side("grpc://d:1", WorkerType::Decode);
        let registry = WorkerRegistry::new();
        registry.register(Arc::clone(&decode));
        let workers = WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill: Arc::clone(&prefill),
            decode: decode.into(),
            runtime_type: RuntimeType::Vllm,
        };
        let ahead = PrefillAhead::classic(PrefillLoadGuard::Unbounded {
            _guard: WorkerLoadGuard::with_key(prefill, None),
        });
        let req = |id: &str| {
            ProtoGenerateRequest::Vllm(Box::new(GenerateRequest {
                request_id: id.to_owned(),
                stream: true,
                input: Some(Input::Tokenized(TokenizedInput {
                    original_text: "hi".to_owned(),
                    input_ids: vec![1, 2],
                })),
                sampling_params: Some(SamplingParams {
                    max_tokens: Some(4),
                    n: 1,
                    ..Default::default()
                }),
                ..Default::default()
            }))
        };
        let dispatched_at = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .expect("a second of uptime");
        let before_call = Instant::now();
        let mut batch = execute_batch_dispatch(
            ExecutionPlanKind::PrefillDecode,
            vec![req("b-0"), req("b-1")],
            &clients,
            &workers,
            "m",
            Some(ahead),
            &AttemptLedger::default(),
            dispatched_at,
            &CacheSessionHeaders::new(None),
            &mut None,
            false,
            &registry,
        )
        .await
        .expect("batch dispatches");
        batch.report_through(RequestEnd::of(&guard));
        let ExecutionResult::Batch { results } = &mut batch else {
            panic!("a batch");
        };
        for result in results {
            let ExecutionResult::PrefillDecode {
                decode, pd_timing, ..
            } = result
            else {
                panic!("a PD sub-result");
            };
            assert!(
                pd_timing.decode_sent >= before_call,
                "per-RPC decode_sent clock stays independent of batch origin"
            );
            let mut output = false;
            while let Some(item) = decode.next().await {
                output |= item
                    .expect("each decode streams clean")
                    .carries_output_tokens();
            }
            assert!(output, "each prompt decodes an output token");
        }
        drop((batch, guard));
        engine.abort();
        let ttfts = heard.lock().expect("the stage heard").clone();
        assert!(
            matches!(ttfts[..], [ttft] if ttft >= 1_000_000),
            "expected shared outcome TTFT from batch dispatch (>= 1s), heard {ttfts:?}"
        );
    }

    #[tokio::test]
    #[expect(
        clippy::disallowed_methods,
        reason = "bounded test fixture; mock engine tasks are explicitly aborted"
    )]
    async fn a_behind_prefill_pd_batch_times_ttft_at_or_after_its_decode_send() {
        use std::sync::Mutex;

        use mock_worker::{
            config::{Config as MockConfig, SchedulerWire},
            grpc::serve_with_listener,
            overrides::fresh_for_port,
        };
        use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
        use smg_grand_central::{
            document::{AppliedSpec, PolicySpec},
            engine::{Candidate, RequestFacts, Scorer, TieBand},
            stages::{Lifecycle, StageRegistry},
            tracking::{EventSet, Lease, Outcome, Side, TransportClass},
        };
        use smg_grpc_client::{
            vllm_proto::{
                generate_request::Input, GenerateRequest, SamplingParams, TokenizedInput,
            },
            VllmEngineClient,
        };
        use tokio::net::TcpListener;

        use crate::routers::{
            common::{
                pair_index::PdWire,
                placement::{
                    select_pair,
                    tests::{engine_on, engine_registry},
                    PipelinePin, PlacementInputs, Stated, WireConstraint,
                },
                prefill_load::hold_unbounded,
                snapshot::{WorkerRegistry, WorkerRegistryExt},
            },
            grpc::{
                backend_client::BackendClient,
                client::GrpcClient,
                common::stages::{
                    cache_partition::CachePartitionDemand,
                    worker_selection::{WorkerSelectionMode, WorkerSelectionStage},
                    ContextRequirements,
                },
                context::{LoadGuards, RoutingSnapshot},
            },
        };

        #[derive(Debug)]
        struct HearsOutcomes(Arc<Mutex<Vec<Outcome>>>);

        impl Scorer for HearsOutcomes {
            fn name(&self) -> &'static str {
                "batch_outcomes"
            }

            fn score(
                &self,
                _: &RequestFacts<'_>,
                _: &[Candidate],
                _: &[u32],
                out: &mut [f32],
            ) -> TieBand {
                out.fill(0.0);
                TieBand::NORMALIZED
            }
        }

        impl Lifecycle for HearsOutcomes {
            fn hears(&self) -> EventSet {
                EventSet::LEASE
            }

            fn on_completed(&self, _: &Lease, outcome: &Outcome) {
                self.0.lock().expect("the stage heard").push(*outcome);
            }
        }

        let heard = Arc::new(Mutex::new(Vec::new()));
        let kept = Arc::clone(&heard);
        let mut stages = StageRegistry::builtin();
        stages
            .scorer("batch_outcomes", move || {
                Box::new(HearsOutcomes(Arc::clone(&kept)))
            })
            .expect("a free name");
        let mut document =
            PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
        document.generation = 1;
        let decode_profile = document.profiles.get_mut("decode").expect("decode profile");
        decode_profile.score = vec!["batch_outcomes".into()];
        decode_profile.pick = "best".into();
        let spec = AppliedSpec::validate_in(&document, &stages, &[]).expect("valid");
        let policies = Arc::new(engine_registry());
        engine_on(&policies, spec);

        let registry = Arc::new(WorkerRegistry::new());
        let side = |url, worker_type| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new("m"))
                    .worker_type(worker_type)
                    .runtime_type(RuntimeType::Vllm)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            )
        };
        registry
            .register(side("grpc://p:30001", WorkerType::Prefill))
            .expect("register prefill");
        registry
            .register(side("grpc://d:30002", WorkerType::Decode))
            .expect("register decode");
        let pairs = registry
            .get_routing_snapshot("m")
            .pd_pairs(PdWire::Grpc, policies.pd_pairing_mode());
        let pair = select_pair(
            &registry,
            &policies,
            "m",
            &pairs,
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing,
            None,
        )
        .expect("places pair");
        let ((prefill, decode), ahead) = hold_unbounded(
            pair,
            None,
            |pair| &pair.prefill,
            |pair| {
                let (prefill, unsent, count) = pair.prefill.unsent();
                ((prefill, pair.decode), unsent, count)
            },
        );
        let workers = WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill,
            decode,
            runtime_type: RuntimeType::Vllm,
        };
        assert!(
            workers.decode().is_some_and(Placed::owed_behind_prefill),
            "grand central pair decodes are owed behind prefill"
        );
        let mut guards = LoadGuards::behind_prefill(&workers, None, 2);
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::clone(&policies),
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        let routing = RoutingSnapshot {
            context_requirements: ContextRequirements::default(),
            routing_text: None,
            prefill_image_prefix: None,
            rid: None,
            cache_namespace: None,
            needs_vision: false,
            decode_needs_vision: false,
            language_model_reads_grids: false,
            cache_partition: CachePartitionDemand::default(),
            runtime_pin: None,
            compiled_reading: false,
        };
        let wire = WireConstraint {
            runtime: RuntimeType::Vllm,
            connection: ConnectionMode::Grpc,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
            detail: false,
        };
        let mut moved = None;
        let mut behind = Some(DecodeBehindPrefill {
            stage: &stage,
            model_id: "m",
            routing: &routing,
            headers: None,
            wire,
            tried: &[],
            attempt: None,
            guards: &mut guards,
            moved: &mut moved,
        });

        let spawn_mock = |gen_delay| async move {
            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind mock worker");
            let port = listener.local_addr().expect("mock worker address").port();
            let config = Arc::new(MockConfig {
                admin_port: None,
                host: "127.0.0.1".to_owned(),
                http_base_port: 0,
                http_count: 0,
                grpc_base_port: port,
                grpc_count: 1,
                grpc_wire: SchedulerWire::Vllm,
                zmq_handshake: None,
                zmq_count: 0,
                zmq_start_index: 0,
                model_id: "m".to_owned(),
                tokenizer_path: "m".to_owned(),
                gen_delay,
                output_tokens: 2,
                realistic: false,
                ..MockConfig::default()
            });
            fresh_for_port(port);
            let engine = tokio::spawn(serve_with_listener(config, listener));
            let url = format!("http://127.0.0.1:{port}");
            let vllm = VllmEngineClient::connect(&url)
                .await
                .expect("connect mock vllm");
            (BackendClient::Grpc(GrpcClient::Vllm(vllm)), engine)
        };
        let (prefill_client, prefill_engine) = spawn_mock(Duration::from_millis(50)).await;
        let (decode_client, decode_engine) = spawn_mock(Duration::ZERO).await;
        let clients = ClientSelection::Disaggregated {
            prefill: prefill_client,
            decode: decode_client,
        };
        let req = |id: &str| {
            ProtoGenerateRequest::Vllm(Box::new(GenerateRequest {
                request_id: id.to_owned(),
                stream: true,
                input: Some(Input::Tokenized(TokenizedInput {
                    original_text: "hi".to_owned(),
                    input_ids: vec![1, 2],
                })),
                sampling_params: Some(SamplingParams {
                    max_tokens: Some(4),
                    n: 1,
                    ..Default::default()
                }),
                ..Default::default()
            }))
        };
        let dispatched_at = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .expect("a second of uptime");
        let mut batch = execute_batch_dispatch(
            ExecutionPlanKind::PrefillDecode,
            vec![req("bp-0"), req("bp-1")],
            &clients,
            &workers,
            "m",
            Some(ahead),
            &AttemptLedger::default(),
            dispatched_at,
            &CacheSessionHeaders::new(None),
            &mut behind,
            false,
            &registry,
        )
        .await
        .expect("batch dispatches");
        assert!(behind.is_none(), "batch_decode_sent consumed behind");
        let decode_end = workers.decode_end(Some(&guards));
        batch.report_through(decode_end);
        let ExecutionResult::Batch { results } = &mut batch else {
            panic!("a batch");
        };
        assert_eq!(results.len(), 2);
        let mut min_prefill_to_decode = u32::MAX;
        for result in results {
            let ExecutionResult::PrefillDecode {
                decode, pd_timing, ..
            } = result
            else {
                panic!("a PD sub-result");
            };
            let prefill_to_decode = u32::try_from(
                pd_timing
                    .decode_sent
                    .duration_since(pd_timing.prefill_start)
                    .as_micros(),
            )
            .unwrap_or(u32::MAX);
            min_prefill_to_decode = min_prefill_to_decode.min(prefill_to_decode);
            let mut output = false;
            while let Some(item) = decode.next().await {
                output |= item
                    .expect("each decode streams clean")
                    .carries_output_tokens();
            }
            assert!(output, "each prompt decodes an output token");
        }
        drop((batch, guards));
        prefill_engine.abort();
        decode_engine.abort();
        let outcomes = heard.lock().expect("the stage heard").clone();
        let decode = outcomes
            .iter()
            .find(|outcome| outcome.side == Side::Decode)
            .copied()
            .expect("decode outcome recorded");
        assert_eq!(
            (decode.class, decode.status),
            (TransportClass::Ok, 200),
            "decode outcome {decode:?}"
        );
        assert!(
            min_prefill_to_decode >= 25_000,
            "prefill delay did not separate decode_sent from prefill_start: {min_prefill_to_decode} us"
        );
        assert!(
            decode.ttft_micros >= min_prefill_to_decode,
            "shared behind-prefill PD batch ttft {} < shortest prefill-to-decode interval {}",
            decode.ttft_micros,
            min_prefill_to_decode
        );
        assert!(
            decode.ttft_micros <= decode.duration_micros,
            "behind-prefill PD batch ttft {} > duration {}",
            decode.ttft_micros,
            decode.duration_micros
        );
    }

    #[test]
    fn a_failed_embedding_owes_its_sample_and_its_first_failures_word() {
        let engine = tonic::Status::internal("the engine failed");
        assert_eq!(embed_end_owed(Some(500), &engine), Some((500, true)));
        let ended = tonic::Status::cancelled("the worker's side ended the call");
        assert_eq!(embed_end_owed(Some(502), &ended), Some((502, false)));
        let refused = tonic::Status::invalid_argument("a bad input");
        assert_eq!(embed_end_owed(Some(502), &refused), Some((502, true)));
        assert_eq!(embed_end_owed(Some(200), &refused), None);
        assert_eq!(embed_end_owed(None, &refused), None);
    }

    #[test]
    fn an_embedding_in_hand_tells_the_workers_200_and_one_of_no_answer_nothing() {
        let answer = |prompt_tokens| {
            ProtoEmbedComplete::Vllm(vllm::EmbedResponse {
                prompt_tokens,
                ..Default::default()
            })
        };
        for (responses, end_heard) in [
            (vec![answer(0)], "completed Ok 200"),
            (vec![answer(3), answer(4)], "completed Ok 200 in 7 out 0"),
            (Vec::new(), "completed Cancelled"),
        ] {
            let (heard, guard, end) = heard_request();
            let mut result = ExecutionResult::Embedding { responses };
            result.report_through(end);
            drop((result, guard));
            assert_eq!(heard_of(&heard), ["issued", "dispatched Single", end_heard]);
        }
    }

    #[tokio::test]
    async fn prepared_input_epd_failure_is_marked_non_retryable() {
        use smg_worker::identity::basic::WorkerLoadGuard;

        use crate::routers::grpc::{
            context::RequestContext, regular::stages::testing::mock_backend_client,
        };

        let (client, engine) = mock_backend_client("m").await;
        let mut clients = ClientSelection::Disaggregated {
            prefill: client.clone(),
            decode: client,
        };
        let side = |url, worker_type| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(worker_type)
                    .runtime_type(RuntimeType::Vllm)
                    .connection_mode(ConnectionMode::Grpc)
                    .build(),
            )
        };
        let prefill = side("grpc://p:1", WorkerType::Prefill);
        let workers = WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill: Arc::clone(&prefill),
            decode: side("grpc://d:1", WorkerType::Decode).into(),
            runtime_type: RuntimeType::Vllm,
        };
        let ahead = PrefillAhead::classic(PrefillLoadGuard::Unbounded {
            _guard: WorkerLoadGuard::with_key(prefill, None),
        });
        let ledger = AttemptLedger::default();
        let mut watch = None;
        let req = Arc::new(
            serde_json::from_value(serde_json::json!({
                "model": "m",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]}]
            }))
            .unwrap(),
        );
        let ctx = RequestContext::for_chat(req, None, "m".into(), encode::test_components());
        let prepared = encode::plan_prepared_input(&ctx)
            .expect("valid image ref prepares")
            .expect("image produces PreparedInput");
        let Err(resp) = execute_epd_dispatch(
            ProtoGenerateRequest::Vllm(Box::default()),
            &mut clients,
            &workers,
            "m",
            Some(EncodeOutputs::PreparedInput(Box::new(prepared))),
            &mut watch,
            ahead,
            &ledger,
            None,
            false,
            &WorkerRegistry::new(),
        )
        .await
        else {
            panic!("non-SGLang request with PreparedInput must fail");
        };
        assert!(!is_retryable_response(&resp));
        engine.abort();
    }

    mod prepared_layout {
        use prost::Message as _;
        use smg_grpc_client::{
            sglang_managed::{proto, Limits},
            sglang_proto,
        };
        use tonic::Status;

        use super::super::*;

        fn base_gen_request() -> sglang_proto::GenerateRequest {
            sglang_proto::GenerateRequest {
                request_id: "client".into(),
                disaggregated_params: Some(sglang_proto::DisaggregatedParams {
                    bootstrap_host: "prefill.service".into(),
                    bootstrap_port: 8998,
                    bootstrap_room: 17,
                }),
                ..Default::default()
            }
        }

        #[tokio::test]
        async fn relay_takes_the_layout_of_a_control_item_and_refuses_the_rest() {
            type First = Option<Result<ProtoGenerateResponse, Status>>;
            fn item(response: sglang_proto::GenerateResponse) -> ProtoGenerateResponse {
                ProtoGenerateResponse::Sglang(Box::new(response))
            }
            async fn refused(first: First) -> (tonic::Code, String) {
                let (tx, _rx) = oneshot::channel();
                let status = relay_prefill_layout(std::future::ready(first), tx)
                    .await
                    .unwrap_err();
                (status.code(), status.message().to_owned())
            }
            let layout = sglang_proto::GenerateResponse {
                prepared_input: vec![7, 8, 9],
                ..Default::default()
            };

            let (tx, rx) = oneshot::channel();
            relay_prefill_layout(std::future::ready(Some(Ok(item(layout.clone())))), tx)
                .await
                .unwrap();
            assert_eq!(rx.await.unwrap(), vec![7, 8, 9]);

            let no_export = (
                tonic::Code::DataLoss,
                "P did not export prepared input".to_owned(),
            );
            let empty = sglang_proto::GenerateResponse::default();
            assert_eq!(refused(Some(Ok(item(empty)))).await, no_export);
            let output = sglang_proto::GenerateResponse {
                response: Some(sglang_proto::generate_response::Response::Chunk(
                    sglang_proto::GenerateStreamChunk::default(),
                )),
                ..layout
            };
            assert_eq!(refused(Some(Ok(item(output)))).await, no_export);
            let other_wire = Some(Ok(ProtoGenerateResponse::Vllm(Box::default())));
            assert_eq!(refused(other_wire).await, no_export);
            assert_eq!(refused(None).await, no_export);
            assert_eq!(
                refused(Some(Err(Status::unavailable("prefill left")))).await,
                (tonic::Code::Unavailable, "prefill left".to_owned())
            );

            let (tx, rx) = oneshot::channel();
            let retired = relay_prefill_layout(std::future::pending::<First>(), tx);
            tokio::pin!(retired);
            assert!(futures::poll!(&mut retired).is_pending());
            drop(rx);
            assert!(
                matches!(futures::poll!(retired), std::task::Poll::Ready(Err(s)) if s.code() == tonic::Code::Cancelled)
            );
        }

        fn decode_with_control(timeout_ms: u64) -> sglang_proto::GenerateRequest {
            let mut decode = base_gen_request();
            decode.prepared_control = proto::PrefillStart {
                version: 1,
                timeout_ms,
                binding: Some(proto::InputBinding {
                    prefill_rid: "attempt-p".into(),
                    decode_rid: "attempt-d".into(),
                    ..Default::default()
                }),
                ..Default::default()
            }
            .encode_to_vec();
            decode
        }

        fn wrapped(decode: sglang_proto::GenerateRequest) -> ProtoGenerateRequest {
            ProtoGenerateRequest::Sglang(Box::new(decode))
        }

        #[tokio::test]
        async fn attach_lays_the_layout_on_the_decode_request_and_refuses_the_rest() {
            fn soon() -> tokio::time::Instant {
                tokio::time::Instant::now() + Duration::from_secs(5)
            }
            async fn refused(
                deadline: tokio::time::Instant,
                layout: Option<Vec<u8>>,
                decode: sglang_proto::GenerateRequest,
            ) -> (tonic::Code, String) {
                let (tx, rx) = oneshot::channel();
                let _held = match layout {
                    Some(layout) => {
                        tx.send(layout).unwrap();
                        None
                    }
                    None => Some(tx),
                };
                let status = attach_decode_layout(deadline, rx, &mut wrapped(decode))
                    .await
                    .unwrap_err();
                (status.code(), status.message().to_owned())
            }

            let mut decode = wrapped(decode_with_control(90_000));
            let (tx, rx) = oneshot::channel();
            tx.send(vec![7, 8, 9]).unwrap();
            attach_decode_layout(soon(), rx, &mut decode).await.unwrap();
            let decode = decode.as_sglang();
            assert_eq!(decode.prepared_input, vec![7, 8, 9]);
            let control = proto::PrefillStart::decode(decode.prepared_control.as_slice()).unwrap();
            assert!((1..=5_000).contains(&control.timeout_ms));
            assert_eq!(control.binding.unwrap().decode_rid, "attempt-d");

            let over = vec![0; Limits::default().manifest_bytes + 1];
            assert_eq!(
                refused(soon(), Some(over), decode_with_control(90_000)).await,
                (
                    tonic::Code::ResourceExhausted,
                    "prepared input exceeds limit".to_owned()
                )
            );
            let (tx, rx) = oneshot::channel::<Vec<u8>>();
            drop(tx);
            let left = attach_decode_layout(soon(), rx, &mut wrapped(decode_with_control(90_000)))
                .await
                .unwrap_err();
            assert_eq!(
                (left.code(), left.message()),
                (tonic::Code::Cancelled, "P layout export failed")
            );
            assert_eq!(
                refused(
                    tokio::time::Instant::now(),
                    None,
                    decode_with_control(90_000)
                )
                .await,
                (
                    tonic::Code::DeadlineExceeded,
                    "prepared layout expired".to_owned()
                )
            );
            let mut garbled = decode_with_control(90_000);
            garbled.prepared_control = vec![0xff];
            assert_eq!(
                refused(soon(), Some(vec![7]), garbled).await,
                (
                    tonic::Code::InvalidArgument,
                    "invalid prepared control".to_owned()
                )
            );
        }
    }
}

#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheet went")]
mod classic_sticky_rank_rows;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/request_execution/batch_decode_sent.rs"]
mod batch_decode_sent;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/request_execution/transport_cooldown.rs"]
mod transport_cooldown;
