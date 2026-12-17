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
            pd_failure::{PdSide, SidePhase},
            placement::{CountAtSend, Placed, RequestEnd},
            prefill_admission::{PrefillAhead, PrefillLoadGuard},
            retry::mark_non_retryable,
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
            },
            sequential_pd::{execute_sequential_pd, DecodeBehindPrefill, SequentialPlan},
            utils::{
                account_pd_side_failure,
                stream_failure::UpstreamClass,
                tonic_ext::{is_receive_bound_refusal, TonicResultExt, TonicStatusExt},
            },
            zmq_client::CacheSessionHeaders,
        },
        inference_pool::{backend_tls_unsupported, pool_unavailable, scope_of_meta},
    },
};

pub(crate) type StreamResult = Result<ProtoStream, tonic::Status>;

/// One side's owned dispatch. Owned (rather than borrowed from the client
/// selection) so the side still in flight when its partner fails can be moved
/// off the request path — see [`retire_pd_side`].
pub(crate) type SideDispatch = Pin<Box<dyn Future<Output = StreamResult> + Send>>;

/// How the two parallel sides resolved.
enum PdDispatchOutcome {
    /// Both sides answered; either or both may carry an error.
    Both(StreamResult, StreamResult),
    /// One side failed while its partner was still dispatching. The partner is
    /// handed back so the caller can retire it instead of waiting it out.
    FailedFirst {
        side: PdSide,
        error: tonic::Status,
        partner: SideDispatch,
    },
}

/// Backend requests one plan dispatches — one per batched prompt, times the
/// PD fan-out width where a parallel PD request asks for n>1 samples.
///
/// This is both the load-guard scale and the number of PD bootstrap rooms the
/// plan will post, which is why admission and the guards read the same count.
fn plan_sub_requests(plan: &ExecutionPlan, workers: Option<&WorkerSelection>) -> usize {
    plan_sub_requests_on(
        plan,
        workers
            .and_then(WorkerSelection::disaggregated_runtime_type)
            .copied(),
    )
}

/// [`plan_sub_requests`] for a pair of `runtime`, whichever pair was picked.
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

/// Fan-out width for a parallel PD dispatch: `n` when the request asks for
/// more than one sample of a text-only prompt, else `None`.
///
/// A rendezvous room serves one sample. The engines that rendezvous on a
/// room broadcast the request's single room to every sample of an n>1
/// request: each of the decode's children then pre-allocates against the
/// same room, and the prefill either rejects the repeats (TokenSpeed) or
/// serves one child while the rest wait on KV that never comes. So each
/// sample becomes its own single-sample PD dispatch with its own room, and
/// the merged streams stamp every child's position as the choice index. A
/// multimodal payload travels as one SHM segment that the prefill unlinks on
/// read, so it cannot be handed to n prefills; those requests keep the
/// single dispatch.
fn pd_fanout_width(request: &ProtoGenerateRequest, protocol: PdProtocol) -> Option<u32> {
    if protocol.dispatch != PdDispatch::Parallel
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

/// Split an n>1 request into `n` single-sample sub-requests. Sub `i` carries
/// engine id `{id}-{i}`, `n = 1`, a seed offset of `i` when the request
/// pinned a seed, and whatever rendezvous `remint` stamps on it.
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

/// The sub-requests [`execute_fanout_pd`] dispatches for an n>1 request: each
/// gets the PD metadata and a room of its own, moved into `room_residue`'s
/// class when the request's sticky key pinned its prefill rank (see
/// [`pin_grouped_dp_prefill_room`]), so every sample runs on the key's
/// prefill engine.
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

/// Metric connection labels for the PD sides (a side can be gRPC or ZMQ).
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

/// Dispatch one attempt of the retained plan: create the attempt's load
/// guards, fan out encode jobs on the first EPD dispatch, and store the
/// execution result on the context for response processing.
///
/// `last_attempt` says whether a plan is still retained for a replay, which
/// is what decides when the media bytes stop counting against the in-flight
/// budget. `request_timeout` is `--grpc-request-timeout-secs`: the attempt's
/// deadline, counted from its dispatch (after the admission gate below,
/// which has a bound of its own) over the calls that open the streams and
/// over every message on them (see [`RequestDeadline`]); `None` leaves the
/// attempt unbounded. `grouped_dp_sticky` is `--grouped-dp-sticky`: whether,
/// and how, a sticky request to a grouped data-parallel worker is pinned to
/// one of its engines (see [`pin_grouped_dp_rank`]), and a disaggregated
/// one's bootstrap room to its grouped prefill rank (see
/// [`pin_grouped_dp_prefill_room`]). `selection` is the selection stage,
/// which states a pair's request again where its decode is asked again
/// behind its prefill (see [`DecodeBehindPrefill`]).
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
    // Always in line: the pipeline's `run_attempt` is the one caller and
    // awaits this on every request's path. The optimizer leaves a body of
    // this size out of its caller, and each poll then pays an entry and an
    // exit.
    #[inline(always)]
    async move {
        // Post-selection backstop for Gateway API InferencePool scopes:
        // gRPC execution never runs under a BackendTLSPolicy and never dispatches
        // to a worker outside the scoped pool.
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
        // One bootstrap room per backend request the plan will post: a batched
        // completion fans out one PD dispatch per sub-request, so admission has
        // to claim for all of them or the siblings walk past a gate that only
        // ever asked about one.
        let sub_requests = plan_sub_requests(&execution_plan, ctx.workers.as_ref());

        // Admission runs before this attempt claims anything else. The decode
        // side's engine window is what clears the prefill's bootstrap deadline, so
        // a request the decode cannot admit yet waits here rather than in the
        // engine's queue — where it would burn the prefill's deadline and strand
        // both rooms. Waiting ahead of the encode take below also keeps the
        // encode jobs' SHM unclaimed for the duration: under the burst this gate
        // targets, holding it would queue a second scarce resource behind the
        // decode window and throw the finished encode work away on a shed. The
        // gate abstains when the engine reports no window.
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
                pd_admission::admit_decode(decode, never_fits, &ctx.model_id, sub_requests).await?
            }
            None => None,
        };

        // `None` for non-EPD, text-only EPD, or an EPD retry (the first dispatch
        // consumed it). Taking it transfers a rendezvous plan's encode jobs and
        // their SHM Drop guards here: dispatch consumes them, while an early
        // error before dispatch drops them and reclaims the SHM.
        let encode = ctx.encode_outputs.take();
        // The watch on a rendezvous plan's encode dispatch: made by the first
        // attempt's launch, read by its replays (see `prepare_epd_attempt`).
        let encode_watch = &mut ctx.encode_watch;

        let clients = stage_output(ctx.clients.as_mut(), "execute_plan")?;

        // Create load guards for worker load tracking (increment load when created)
        // They will be automatically dropped (and decrement load) when the
        // dispatch context (or the streaming body they are attached to) drops.
        let workers = stage_output(ctx.workers.as_ref(), "execute_plan")?;
        // Every breaker sample of this attempt goes through the request's
        // ledger, which charges a worker once per request however often the
        // request retried on it.
        let ledger = &ctx.ledger;

        // A pair's decode goes out with the dispatch, and its guard says so
        // where it is made. A decode Grand Central placed is the exception
        // where its dispatch may refuse the request, or wait for the
        // prefill, ahead of the decode's send
        // ([`decode_guard_is_made_ahead`]): the guard is made ahead of that
        // send, and the dispatch says the send where the decode goes out. A
        // classic pair is owed nothing there and takes the rule.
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
        // The selection that names the decode the dispatch sent, where a second
        // ask moved it.
        let mut moved = None;
        // The dispatch below borrows this slot and a pair arm takes the hold out
        // of it: moved in, the hold would sit in every request's dispatch future.
        // A batch's dispatch is handed the slot, and says its decode's send
        // from the hold.
        let mut behind = ahead.then(|| DecodeBehindPrefill {
            stage: selection,
            model_id: ctx.model_id.as_str(),
            routing: &ctx.routing,
            headers: ctx.headers.as_ref(),
            wire: ctx.wire,
            tried: &ctx.tried,
            guards,
            moved: &mut moved,
        });
        // A sticky request to a grouped data-parallel worker goes to its key's
        // engine.
        pin_grouped_dp_rank(
            &mut execution_plan,
            workers,
            || clients.single().and_then(BackendClient::pinnable_ranks),
            ctx.sticky_key.as_deref(),
            grouped_dp_sticky,
        );
        // A sticky disaggregated request's room carries its key's prefill rank
        // on a grouped prefill worker; an n>1 request's samples, which get rooms
        // of their own at dispatch, take the same residue.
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
        // The Prefill admission slot worker selection took for this attempt. It
        // is released when the Prefill phase ends, not with the load guards.
        let prefill_guard = ctx.pd_prefill_guard.take();

        // Extract dispatch metadata for the tracing span and PD metric labels.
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

        // The upstream span: the dispatch, then the response stream (it closes
        // with the load guards, which the response body holds to its last frame;
        // see `LoadGuards::traced`). A failed dispatch sets its status to ERROR;
        // success is left unset, as the RPC conventions have it.
        let span = info_span!(
            target: "smg::otel-trace",
            "grpc_execute",
            request_type,
            request_id = %request_id,
            model = %model,
            mode = %mode,
            otel.status_code = tracing::field::Empty,
        );

        // The deadline runs from here: the admission wait above is the gateway's
        // own queueing, bounded by its own setting, not time the worker had. The
        // instant is read once: the single dispatch's booking and its stream's
        // generation duration run from the same one.
        let dispatched_at = tokio::time::Instant::now();
        let deadline =
            request_timeout.map(|timeout| RequestDeadline::after_from(dispatched_at, timeout));
        // The decode form of a grid-bearing request on a disaggregated pair
        // turns on the model's answer the snapshot keeps.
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
                // The two disaggregated arms are boxed: their futures are over ten
                // times the single arm's, and by value they would size every
                // attempt's dispatch future (and the run's one box) for a path the
                // request does not take.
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
                    ))
                    .await
                }
                ExecutionPlan::EncodePrefillDecode { request } => {
                    // A rendezvous plan's bootstrap info went into the prefill
                    // request at request building and its encode jobs go with the
                    // prefill/decode pair; a push plan runs its encode call first.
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
                    )
                    .await
                }
            }
        }
        .instrument(span.clone());
        // The deadline bounds the dispatch itself: a call the worker has not
        // answered when it passes is dropped, which cancels it on the worker as a
        // client's leaving does (see `dispatch_timed_out`).
        let mut result = match deadline {
            Some(deadline) => match tokio::time::timeout_at(deadline.at(), dispatch).await {
                Ok(result) => result,
                Err(_) => {
                    // The timeout is the decode's that was waited on: the one a
                    // second ask moved the pair to, where it moved.
                    let waited_on = moved.as_ref().unwrap_or(workers);
                    Err(dispatch_timed_out(deadline, waited_on, ledger, request_id))
                }
            },
            None => dispatch.await,
        };
        // Grand Central hears a single request's end and a pair's decode from
        // here: the plan holds the guards their handle is asked of. A pair's
        // prefill is told inside its dispatch, through its load. No await
        // lies between the dispatch's return and this. So a stream takes its
        // layer ahead of any reader's watch for its client (see
        // `ProtoStream::put_report_layer`), and a failed call is told ahead
        // of its retry's backoff. The selection's test stands here in line: a
        // request the classic policies placed pays it and no more.
        match workers {
            WorkerSelection::Single { worker } => {
                if worker.tells_end() {
                    tell_end(&mut result, workers.end(ctx.load_guards.as_ref()));
                }
            }
            // A pair's decode is told through its own handle, by a test and a
            // teller of its own. A single request reads one worker's word here
            // and nothing of a pair. The hint lays the pair's arm out of the
            // single request's line, which then runs no jump past it. A pair
            // pays the jump to its arm and nothing else for the hint.
            WorkerSelection::Disaggregated { decode, .. } => {
                std::hint::cold_path();
                if decode.tells_end() {
                    tell_decode_end(&mut result, workers, ctx.load_guards.as_ref());
                }
            }
        }
        // A pair's decode that moved behind its prefill: the attempt's selection
        // names the decode that was sent, for the response's stages and for a
        // retry.
        if let Some(moved) = moved {
            // The response states the weight version of the decode that answers
            // it: the metadata was prepared for the decode named first.
            if let Some(dispatch) = ctx.dispatch.as_mut() {
                dispatch.weight_version = Some(weight_version_of(Some(&moved)));
            }
            ctx.workers = Some(moved);
        }
        // The engines hold the request bodies now. An earlier attempt keeps its
        // share of the budget: the retained plan still owns the same media, and a
        // replay would send it again.
        if last_attempt {
            ctx.multimodal_inflight.take();
        }
        let result = match result {
            Ok(result) => result,
            Err(response) => {
                span.record("otel.status_code", "ERROR");
                return Err(response);
            }
        };
        // The same deadline bounds every stream the dispatch opened (see
        // `ProtoStream::apply_deadline`).
        let mut result = result;
        if let Some(deadline) = deadline {
            result.apply_deadline(deadline);
        }
        if let Some(guards) = ctx.load_guards.take() {
            ctx.load_guards = Some(LoadGuards::traced(span, guards));
        }

        // Store result in context for response processing
        ctx.response.execution_result = Some(result);
        Ok(())
    }
}

/// What one attempt's dispatch tells Grand Central of its request's
/// end, through `end`, the handle the plan asked of the attempt's guards
/// ([`WorkerSelection::end`]). The plan calls it once, behind the dispatch's
/// return, for a request that tells its end
/// ([`WorkerSelection::tells_end`]): a classic request never comes here, so
/// it stands out of line. A pair comes here with its decode's handle
/// ([`tell_decode_end`]).
///
/// A dispatch that answered hands the handle to its result, which tells its
/// own end from here on ([`ExecutionResult::report_through`]). A dispatch
/// that failed opened no stream to tell it: its answer bears the end it
/// owes ([`UntoldEnd`]), which is taken off the answer and told. The
/// deadline's answer bears its timeout the same way
/// ([`dispatch_timed_out`]).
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

/// [`tell_end`] for a pair: its decode's end, through the decode's handle
/// ([`WorkerSelection::decode_end`]). The plan calls it for a pair whose
/// decode tells its end. It is a teller of its own, out of line: the plan's
/// code for a single request holds nothing of a pair's.
#[inline(never)]
fn tell_decode_end(
    result: &mut Result<ExecutionResult, Response>,
    workers: &WorkerSelection,
    guards: Option<&LoadGuards>,
) {
    tell_end(result, workers.decode_end(guards));
}

/// A request's end that its dispatch owes Grand Central and cannot
/// tell: a dispatch holds no guard to ask the handle of. A dispatch that
/// fails puts the end on the client's answer it makes ([`Self::mark`]), and
/// the plan, which holds the guards, takes it off that answer and tells it
/// ([`tell_end`]). No answer leaves the stage with it.
///
/// It holds the status the circuit breaker sampled for the request and
/// whether the worker itself answered it: the two words of
/// `RequestEnd::report`.
#[derive(Clone, Copy)]
struct UntoldEnd {
    status: u16,
    answered: bool,
}

impl UntoldEnd {
    /// The end a dispatch under `workers` owes where it fails, as `read`
    /// answers it: the status and whether the worker answered. `read` is
    /// asked only for a request that tells its end
    /// ([`WorkerSelection::tells_end`]): a request the classic policies
    /// placed pays that test, and its answer takes no mark. `None` from
    /// `read` is a failure that says nothing about its worker: nobody tells
    /// it.
    #[inline]
    fn owed(workers: &WorkerSelection, read: impl FnOnce() -> Option<(u16, bool)>) -> Option<Self> {
        if !workers.tells_end() {
            return None;
        }
        read().map(|(status, answered)| Self { status, answered })
    }

    /// Mark `response`, the client's answer for the failed dispatch, with
    /// this end.
    fn mark(self, response: &mut Response) {
        response.extensions_mut().insert(self);
    }

    /// The end `response` bears, taken off it.
    fn take(response: &mut Response) -> Option<Self> {
        response.extensions_mut().remove::<Self>()
    }
}

/// Mark `response`, the client's answer for a pair's decode that failed,
/// with the end that decode owes Grand Central ([`UntoldEnd`]). `read`
/// answers it as the circuit breaker samples the failure on the decode.
/// The mark follows the side the breaker charges, not the name the failure
/// arrives under. A pair's answers are made in this file and in the
/// sequential dispatch's: this is the one maker of their mark. `read` is
/// asked only for a pair whose decode tells its end
/// ([`WorkerSelection::decode_tells_end`]): a single request's answer takes
/// no mark here.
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

/// Tell Grand Central a pair's prefill that failed, through its load where the
/// dispatch holds it. It is told the status the circuit breaker samples for the
/// failure, and whether the worker answered it. A failure the breaker takes no
/// sample of is told by nobody. A load the classic policies placed keeps no
/// side, and the failure is not read for it.
pub(in crate::routers::grpc) fn tell_prefill_failure(guard: &PrefillLoadGuard, e: &tonic::Status) {
    let end = guard.end();
    if !end.is_empty() {
        if let Some((status, answered)) = e.end_status() {
            end.report(status, || answered);
        }
    }
}

/// [`tell_prefill_failure`] for a prefill sent beside its decode, where the
/// circuit breaker sampled the failure on the prefill. A dispatch that ended
/// with its request's failed encode dispatch, or with the verdict on its
/// stalled decode, is no sample of the prefill: nobody is told through its
/// load. Answers whether the failure was the prefill's own sample. Cold and
/// out of line: a dispatch whose prefill answers well never comes here.
#[cold]
#[inline(never)]
fn tell_sampled_prefill_failure(guard: &PrefillLoadGuard, e: &tonic::Status) -> bool {
    let sampled = !is_encode_dispatch_failure(e) && !is_decode_silence(e);
    if sampled {
        tell_prefill_failure(guard, e);
    }
    sampled
}

/// The client's answer where both dispatches of a pair failed: the prefill's.
/// It takes the end the decode's answer owed where the prefill's failure was
/// its own sample (`sampled_apart`). Beside a prefill dispatch that was no
/// sample of the prefill, the decode's failure is none either: the answer
/// keeps what it bears. Cold and out of line: a pair with a side that
/// answers never comes here.
#[cold]
#[inline(never)]
fn both_sides_failed(mut prefill: Response, mut decode: Response, sampled_apart: bool) -> Response {
    if let Some(untold) = UntoldEnd::take(&mut decode).filter(|_| sampled_apart) {
        untold.mark(&mut prefill);
    }
    prefill
}

/// The client's answer for an attempt whose deadline passed before the
/// worker answered the call that opens the stream (a worker that took the
/// request and never spoke; on a disaggregated pair, a side the pair's own
/// silence bounds did not cover): the HTTP path's 504 for its client
/// timeout. The timeout is charged, as a failed dispatch of the status is
/// (the breaker sample and the worker-error count), to the one worker the
/// attempt waited on: the single worker, or the decode side of a pair. The
/// decode side is the one a pair's answer waits on in every shape: on the
/// sequential one the prefill side has answered and recorded its outcome
/// before the decode side is dispatched, and on the parallel one the
/// prefill side's first response waits for the decode side; a prefill side
/// that is itself silent is the prefill silence bound's to charge, which
/// fires before this deadline when it is on. The dropped call is what
/// cancels the request on the worker(s). The answer bears the end the
/// request owes Grand Central, the timeout as the breaker samples it
/// ([`UntoldEnd`]): the plan takes it off the answer and tells it. A
/// pair's is its decode's, told through the decode's guard once its send
/// was said: a decode still behind its prefill is told nothing.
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
    // A pair's timeout is its decode's.
    owe_decode_end(&mut response, workers, || status.end_status());
    response
}

/// A disaggregated dispatch without the Prefill admission slot worker
/// selection took for it is a pipeline bug, not a routable request. The
/// slot is the load not yet sent, or a batch sub-request's replica of it.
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

/// What a pair's dispatch is handed for its prefill's load. One request's
/// dispatch is handed the load not yet sent ([`PrefillAhead`]): it says the
/// send where the prefill goes out, by the one test of the prefill's
/// answer. A sub-request of a batch is handed a replica of a load whose
/// send the batch said ahead of its replicas ([`PrefillLoadGuard`]): it has
/// nothing to say and makes no test.
pub(super) trait PrefillSend {
    /// The load as the request holds it through its Prefill phase, with
    /// the prefill's send said, and the count the prefill's send makes.
    fn sent(self) -> (PrefillLoadGuard, CountAtSend);

    /// Shared time-to-first-token origin for a batch sub-request on one
    /// decode lease: the instant read just after the decode's send was said
    /// where Grand Central placed the batch behind prefill, or the plan's
    /// dispatch instant otherwise; `None` for a standalone pair.
    fn batch_dispatched_at(&self) -> Option<Instant> {
        None
    }
}

impl PrefillSend for PrefillAhead {
    #[inline]
    fn sent(self) -> (PrefillLoadGuard, CountAtSend) {
        PrefillAhead::sent(self)
    }
}

/// A batch sub-request's prefill load, its share of the count its batch owes
/// the first sub-request that goes out ([`CountAtSend::legs`]), and the
/// batch's shared time-to-first-token origin (the instant read just after
/// [`batch_decode_sent`] said the decode's send, or the plan's dispatch
/// instant where none was owed).
struct SubRequestLoad(PrefillLoadGuard, CountAtSend, Instant);

impl PrefillSend for SubRequestLoad {
    #[inline]
    fn sent(self) -> (PrefillLoadGuard, CountAtSend) {
        (self.0, self.1)
    }

    #[inline]
    fn batch_dispatched_at(&self) -> Option<Instant> {
        Some(self.2)
    }
}

/// Whether the plan's decode guards are made ahead of the decode's send
/// ([`LoadGuards::behind_prefill`]), which the dispatch then says from what
/// the plan holds for it ([`DecodeBehindPrefill`]): a pair Grand Central
/// placed ([`Placed::owed_behind_prefill`]) whose dispatch may refuse the
/// request, or wait for the prefill, ahead of that send. That is a pair's
/// request or batch under a runtime whose protocol sends the two sides one
/// behind the other, and under a runtime with no pair protocol. One request
/// of the first is asked its decode again once the prefill has answered and
/// says the send there, and a batch says it once, behind what refuses a
/// sub-request ahead of its send ([`pd_batch_refusal`]). The second's
/// dispatch refuses the request and says nothing. Both sides of the
/// parallel shape go out with the dispatch, which refuses nothing ahead of
/// them: that guard says its send where it is made. A decode the classic
/// policies picked, and a request with no decode, leave at the answer's
/// test: the guard is whole where it is made, and the dispatch holds
/// nothing for it.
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

/// What answers a pair's request whose selection is no pair's, which is
/// the pipeline's own fault.
// Always in line: these words stood in one request's dispatch, on every
// pair request's path, before a batch's ask said them too. The log line
// keeps the dispatch's name.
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

/// What answers a pair's request under a runtime that speaks no
/// disaggregated mode.
// Always in line, as the answer above.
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

/// What the dispatch of a pair's sub-request refuses ahead of its prefill's
/// send ([`execute_pd_dispatch`]), asked of every sub-request of a batch:
/// the runtime's refusals and, where the two sides go out one behind the
/// other, the sequential plan's, by the check that builds no plan
/// ([`SequentialPlan::refuses`]). A batch asks this ahead of its words of
/// its two sends, where those words say anything
/// ([`PrefillAhead::ahead_of_its_send`]). `language_model_reads_grids` is
/// the model's answer the routing snapshot keeps, as the dispatch asks it
/// ([`execute_pd_dispatch`]).
// Out of line: a batch of a classic answer never comes here, and its
// dispatch keeps the body it had.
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

/// A batch that goes out says its decode's send, once, where its decode
/// guards were made ahead of that send: `behind` is the plan's slot for
/// what it holds of them, empty where the guards said the send as they were
/// made. The first decode guard takes the answer's side
/// ([`LoadGuards::map_decode`]), as the first guard made of an answer does.
/// A batch asks this behind its refusals ([`pd_batch_refusal`]): a batch
/// refused there leaves the slot as it is, and its guards are dropped
/// unsent.
///
/// Answers the instant read just after `map_decode` says that send, which
/// the batch's shared time to a first token runs from, or `None` where it
/// said nothing. Reading the clock after the send keeps the stated time
/// within the decode outcome's span when a failed batch's end moves to a
/// sibling's first-token read.
// Out of line: a batch of a classic answer never comes here.
#[inline(never)]
fn batch_decode_sent(
    behind: &mut Option<DecodeBehindPrefill<'_>>,
    workers: &WorkerSelection,
) -> Option<Instant> {
    let (Some(behind), Some(decode)) = (behind.take(), workers.decode()) else {
        return None;
    };
    behind.guards.map_decode(|ahead| decode.sent(ahead));
    Some(Instant::now())
}

/// Dispatch one disaggregated request in its runtime's shape.
/// `room_residue` is the prefill rank the request's sticky key pinned its
/// room to ([`pin_grouped_dp_prefill_room`]), which the rooms of an n>1
/// request's samples take too.
/// `encode` is the watch on an EPD request's encode dispatch (see
/// [`launch_encode_dispatch`]), `None` for every other request.
/// `behind` is what one request holds for its decode where the decode's
/// guard was made ahead of its send (see [`DecodeBehindPrefill`]): the
/// sequential shape asks the decode again and says the send behind its
/// prefill, and a request refused here drops what it holds unsent. `None`
/// for every dispatch whose decode's send is said already: by the guard
/// where it was made, or by the batch for its sub-requests.
/// `prefill` is the prefill's load as the dispatch was handed it
/// ([`PrefillSend`]): one request's send is said here, where the shape is
/// dispatched.
/// `language_model_reads_grids` is the model's answer the routing snapshot
/// keeps (`RoutingSnapshot::language_model_reads_grids`), read where the
/// sequential shape's plan is decided.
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
) -> Result<ExecutionResult, Response> {
    let Some(runtime_type) = workers.disaggregated_runtime_type() else {
        return Err(pd_selection_missing());
    };
    let Some(protocol) = PdProtocol::for_runtime(*runtime_type) else {
        return Err(pd_runtime_unsupported(runtime_type));
    };
    let streaming = proto_request.stream();
    let batch_dispatched_at = prefill.batch_dispatched_at();
    // Dispatch shape comes from the per-runtime PD protocol table (see
    // `PdProtocol::for_runtime`): sequential sides relay the KV handoff
    // through the router, parallel sides rendezvous on bootstrap info
    // carried in the request.
    //
    // The prefill goes out with the shape's dispatch, so one request's
    // send is said here ([`PrefillSend::sent`]), behind every refusal of
    // the request: the runtime's above, and the sequential plan's. What
    // still stands between that word and the client's call is the
    // pipeline's own fault alone, a client selection that is no pair's. A
    // batch said its send once, ahead of its sub-requests' dispatches
    // ([`execute_batch_dispatch`]): for one of those the word is said
    // already. Where that word says anything, the batch asked these
    // refusals ahead of it ([`pd_batch_refusal`]), so none comes behind it.
    let result = match protocol.dispatch {
        PdDispatch::Sequential => {
            let plan = SequentialPlan::decide(&proto_request, workers, language_model_reads_grids)?;
            execute_sequential_pd(
                plan,
                proto_request,
                clients,
                workers,
                model,
                prefill.sent(),
                ledger,
                behind,
                batch_dispatched_at,
            )
            .await
        }
        PdDispatch::Parallel => {
            let (prefill_guard, count) = prefill.sent();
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

/// Pair each side's stream of a disaggregated dispatch with the worker it was
/// sent to, so a failure of the stream can be charged to that worker wherever
/// the stream is read: the streamed answer knows its sides from the request's
/// selection, the buffered one reads the streams alone and had no worker to
/// charge. Each response then counts as that worker's token progress for the
/// liveness monitor, as a regular dispatch's does. The sides join no tracked
/// pile and add no prefill backlog: those are the regular dispatch's rules,
/// and a disaggregated request is admitted through its prefill guard. The
/// decode side's dispatch success is sampled on its worker's breaker at the
/// side's first response (see [`ProtoStream::tracked_decode_side`]). The
/// sequential dispatch's prefill stream is drained already; the wrapper is a
/// no-op on it. A `streaming` request's decode side times its first output
/// token from `batch_dispatched_at` (for a batch sharing one decode lease) or
/// the decode's dispatch.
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
    // The sequential path tracks its decode side itself, at the dispatch,
    // so it can wait for the side's first token under the side's bound: a side
    // already on a worker is left as it is (a second layer would sample its
    // success twice).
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

/// Build per-sample native encoder jobs from an n>1 fan-out's sub-requests.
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

/// Dispatch an n>1 request as `n` concurrent single-sample PD pairs, each
/// with its own rendezvous room ([`pd_fanout_requests`]), and merge their
/// sides into one PD result whose responses carry the sample index.
/// Fail-fast: the first pair that fails to start fails the request, and
/// dropping the others aborts them.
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
            build_fanout_prepared_encodes(&mut subs, input, workers)?
                .into_iter()
                .map(|job| {
                    let deadline = job.deadline();
                    let send = job.dispatch(count.share());
                    (Some(launch_prepared_encode(send)), Some(deadline))
                })
                .collect()
        } else {
            vec![(encode, None); subs.len()]
        };
    // The samples share the one admission slot; each pair's Prefill phase
    // ends on its own, so each carries its own handle.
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
        // The earliest prefill start anchors the merged request's TTFT.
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
        // Fan-out children keep live prefill streams; the streaming layer
        // drains them for input logprobs.
        prefill_input_logprobs: None,
    })
}

/// Dispatch an EPD request by the encode stage's plan: a push plan's encoder
/// completes before the prefill/decode pair is sent; a rendezvous plan's
/// encode jobs launch beside the pair, and a failure of their dispatch ends
/// the prefill side's wait (see [`launch_encode_dispatch`]) on this attempt
/// and on a replay (see [`prepare_epd_attempt`]). `encode_watch` is the
/// dispatch context's slot for the watch on that dispatch.
/// `language_model_reads_grids` is the model's answer the routing snapshot
/// keeps, for the pair's decode side ([`execute_pd_dispatch`]).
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
) -> Result<ExecutionResult, Response> {
    let non_retryable_encode = matches!(
        encode,
        Some(EncodeOutputs::Push(_) | EncodeOutputs::PreparedInput(_))
    );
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
        )
        .await?;
        // An EPD request's room is left as minted: no sticky prefill rank.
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
        )
        .await;
        if result.is_ok() {
            if let Some(cleanups) = cleanup.as_mut() {
                for cleanup in cleanups {
                    cleanup.disarm();
                }
            }
        }
        result
    }
    .await;
    outcome.map_err(|mut response| {
        // A push or prepared-input handoff already bound encoder work to this
        // attempt and consumed `encode_outputs`, so a retry cannot replay it.
        if non_retryable_encode {
            mark_non_retryable(&mut response);
        }
        response
    })
}

/// Ready an EPD attempt's prefill request for its encode handoff, and leave
/// the watch its prefill side races on `carried`, the dispatch context's
/// slot. A push plan's encoder answers first: its completion has replaced
/// the pixels by the time the prefill side sees the prompt, and its
/// cleanups come back armed until the pair's dispatch is in. A rendezvous
/// plan's first attempt launches the encode jobs beside the pair and makes
/// the watch; the prefill side drops its pixels, its embeddings come from
/// the encode workers. A replay gets `None` (the first attempt took the
/// plan) and waits at the same rooms on the same jobs, so the watch the
/// first attempt left stands: a send that fails after the first attempt
/// returned ends the replay's wait as it would have the first attempt's.
/// Text-only leaves nothing. The encoders' sends share the count the
/// request owes with `prefill`'s: the first leg handed to its client makes
/// it.
async fn prepare_epd_attempt(
    proto_request: &mut ProtoGenerateRequest,
    workers: &WorkerSelection,
    encode: Option<EncodeOutputs>,
    carried: &mut Option<EncodeWatch>,
    prefill: &mut PrefillAhead,
) -> Result<(Option<Vec<PushCleanup>>, Option<tokio::time::Instant>), Response> {
    match encode {
        Some(EncodeOutputs::PreparedInput(input)) => {
            let ProtoGenerateRequest::Sglang(request) = proto_request else {
                return Err(error::internal_error(
                    "prepared_input",
                    "expected SGLang request",
                ));
            };
            let job = input
                .job(request, workers)
                .map_err(|s| s.to_http_error("prepared_input", s.message().to_owned()))?;
            let deadline = job.deadline();
            let send = job.dispatch(prefill.share_count());
            *carried = Some(launch_prepared_encode(send));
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

/// The watch on an EPD request's encode dispatch: `None` until a send has
/// failed, then the first failure (see [`launch_encode_dispatch`] and
/// [`launch_prepared_encode`]).
pub(crate) type EncodeWatch = watch::Receiver<Option<EncodeDispatchFailure>>;

/// Short grace window to let an already-failing encode RPC publish its typed
/// status before surfacing a cascading prefill or layout-export failure.
const ENCODE_FAILURE_GRACE: Duration = Duration::from_millis(150);

/// Status message emitted locally by [`attach_decode_layout`] when the prefill
/// side fails before exporting a prepared layout.
const PREPARED_LAYOUT_EXPORT_FAILED: &str = "P layout export failed";

/// The watch on an EPD request's encode dispatch as the parallel dispatch
/// races it beside both sides (see [`dispatch_pd_sides`]), with what the
/// prefill side's verdict needs: the worker the side was sent to, its
/// connection label and the request.
struct EncodeRace {
    watch: EncodeWatch,
    worker: Arc<dyn Worker>,
    connection: &'static str,
    request_id: String,
}

impl EncodeRace {
    /// Build the prefill side's verdict for an encode failure in the dispatch phase.
    fn verdict(&self, failure: &EncodeDispatchFailure) -> tonic::Status {
        encode_failure_verdict(&self.worker, &self.request_id, failure, "dispatch")
    }

    /// Wait briefly for an already-failing encode dispatch and return its
    /// dispatch-phase verdict when one lands.
    async fn failed_verdict(&mut self) -> Option<tonic::Status> {
        await_encode_failure_grace(&mut self.watch)
            .await
            .map(|failure| self.verdict(&failure))
    }
}

/// Launch a rendezvous plan's encode jobs beside the prefill/decode pair and
/// supervise them in the background. The prefill side blocks on the
/// embedding receive; a job the encoder never took (the connection failed,
/// the RPC was refused, the request was not accepted) leaves nothing at the
/// rendezvous, so the first such failure is published on the returned watch
/// the moment it lands and the prefill side's wait ends on it (the dispatch
/// phase in [`dispatch_pd_sides`], the first-response phase in
/// [`first_prefill_response_within`]) instead of running to its silence
/// bound. `None` for an empty plan. The jobs end with their request, as its
/// generate streams do: a send still in flight is dropped once nothing of
/// the request holds the watch (see [`supervise_encode_sends`]). The first
/// job handed to its encoder's client makes `count`.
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
    let counts = count.legs(jobs.len());
    let sends: FuturesUnordered<_> = jobs
        .into_iter()
        .zip(counts)
        .map(|(job, count)| {
            AbortOnDropHandle::new(tokio::spawn(async move { job.dispatch(count).await }))
        })
        .collect();

    debug!(
        num_encode_items,
        "EPD encode dispatch issued with prefill/decode"
    );

    // Each send's outcome as it lands, a panicked task counted as a failed
    // send: one refused encoder is published while its siblings still run.
    let outcomes = sends.map(|join_res| match join_res {
        Ok(outcome) => outcome.map_err(EncodeDispatchFailure::Transport),
        Err(join_err) => {
            error!(
                function = "execute_epd_dispatch",
                error = %join_err,
                "Encode dispatch task panicked after EPD dispatch"
            );
            Err(EncodeDispatchFailure::Transport(join_err.to_string()))
        }
    });
    let (failed_tx, failed_rx) = watch::channel(None);
    tokio::spawn(supervise_encode_sends(outcomes, failed_tx));
    Some(failed_rx)
}

/// Observe the single native encoder RPC until it answers or the last request
/// watch leaves. Its native owner retains the transfer through cleanup.
#[expect(
    clippy::disallowed_methods,
    reason = "the request watches own the encoder RPC"
)]
fn launch_prepared_encode(
    send: impl Future<Output = Result<(), EncodeDispatchFailure>> + Send + 'static,
) -> EncodeWatch {
    let (failed, watch) = watch::channel(None);
    tokio::spawn(async move {
        tokio::select! {
            () = failed.closed() => {},
            () = supervise_encode_sends(Box::pin(futures::stream::once(send)), failed.clone()) => {},
        }
    });
    watch
}

/// Supervise an EPD request's encode sends: the first failure among
/// `outcomes` goes on `failed` the moment it lands, a sibling still in
/// flight notwithstanding; later failures are logged. Nobody listening (the
/// side answered, or failed on its own) is fine while the request holds the
/// watch. Once nothing holds it the request is over: the supervisor goes,
/// and the sends still in flight are dropped with `outcomes`.
async fn supervise_encode_sends(
    mut outcomes: impl Stream<Item = Result<(), EncodeDispatchFailure>> + Unpin,
    failed: watch::Sender<Option<EncodeDispatchFailure>>,
) {
    while let Some(outcome) = tokio::select! {
        () = failed.closed() => None,
        outcome = outcomes.next() => outcome,
    } {
        let Err(failure) = outcome else {
            continue;
        };
        error!(
            function = "execute_epd_dispatch",
            error = %failure,
            "Backend encode dispatch failed after EPD dispatch; the prefill side's wait ends on it"
        );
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

/// Wait for the encode dispatch `watch` to report a failure, returning `None`
/// once the supervisor finishes without a failure.
async fn next_encode_failure(watch: &mut EncodeWatch) -> Option<EncodeDispatchFailure> {
    loop {
        if let Some(failure) = watch.borrow_and_update().clone() {
            return Some(failure);
        }
        if watch.changed().await.is_err() {
            return None;
        }
    }
}

/// Wait for the encode dispatch `watch` to report a failure, and return it.
/// Pending for good without a watch, and once the supervisor has gone without
/// a failure (every job was taken).
async fn encode_dispatch_failed(watch: Option<&mut EncodeWatch>) -> EncodeDispatchFailure {
    let Some(watch) = watch else {
        return std::future::pending().await;
    };
    match next_encode_failure(watch).await {
        Some(failure) => failure,
        None => std::future::pending().await,
    }
}

/// Check if `watch` already holds an encode failure; if not and the encoder
/// supervisor is still running, wait up to [`ENCODE_FAILURE_GRACE`] for an
/// in-flight encode failure (such as one that triggered `notify_forget` on P).
/// Returns `None` immediately once the supervisor finishes without a failure.
async fn await_encode_failure_grace(watch: &mut EncodeWatch) -> Option<EncodeDispatchFailure> {
    tokio::time::timeout(ENCODE_FAILURE_GRACE, next_encode_failure(watch))
        .await
        .ok()
        .flatten()
}

/// Whether a decode failure is the local cascade from [`attach_decode_layout`]
/// observing that the prefill side failed before exporting a prepared layout.
fn is_prepared_layout_export_cancelled(status: &tonic::Status) -> bool {
    status.code() == tonic::Code::Cancelled && status.message() == PREPARED_LAYOUT_EXPORT_FAILED
}

/// Dispatch one backend request per batched prompt concurrently, preserving
/// prompt order. Fail-fast: the first failed dispatch fails the batch and
/// drops the remaining streams (abort-on-drop reclaims them backend-side).
/// `behind` is the plan's slot for what it holds of a pair's decode guards
/// made ahead of their send (see [`DecodeBehindPrefill`]): a batch that
/// goes out says that send from it. The slot is empty for every other
/// batch. `language_model_reads_grids` is the model's answer the routing
/// snapshot keeps, for every pair sub-request's decode side
/// ([`execute_pd_dispatch`]).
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
) -> Result<ExecutionResult, Response> {
    // One Prefill handle per PD sub-request, all on the one admission slot.
    // The batch's prefills go out with the dispatches below: the send is
    // said here, once, ahead of the handles made of the load. Where that
    // word says anything, for an answer of Grand Central, what a
    // sub-request's dispatch refuses ahead of its send is asked first
    // ([`pd_batch_refusal`]): a batch refused there sent nothing, and its
    // load and its decode guards are dropped as they were acquired. Behind
    // the refusals the decode's send is said too, where its guards were
    // made ahead of it ([`batch_decode_sent`]). A classic answer's send
    // says nothing and asks nothing here: its sub-requests make their
    // refusals as before.
    let mut decode_dispatched_at = dispatched_at;
    let (prefill_guards, count): (Vec<Option<PrefillLoadGuard>>, _) = match kind {
        ExecutionPlanKind::Single => (
            requests.iter().map(|_| None).collect(),
            workers.take_count(),
        ),
        ExecutionPlanKind::PrefillDecode | ExecutionPlanKind::EncodePrefillDecode => {
            // The load is asked where it lies: one that is moved into a
            // name, or handed through an answer, ahead of its send is
            // carried to another place on a classic answer's path too.
            if let Some(load) = prefill_guard.as_ref() {
                load.ahead_of_its_send(|| -> Result<(), Response> {
                    pd_batch_refusal(&requests, workers, language_model_reads_grids)?;
                    if let Some(sent_at) = batch_decode_sent(behind, workers) {
                        decode_dispatched_at = sent_at;
                    }
                    Ok(())
                })?;
            }
            // Both answers of a pair are one placement's ([`PlacedPair`]):
            // decode guards made ahead of their send lie beside a prefill's
            // load that asks here, and the ask takes what the plan holds of
            // them.
            debug_assert!(
                prefill_guard.is_none() || behind.is_none(),
                "a prefill's load whose send says nothing lies beside decode guards made ahead of their send"
            );
            // The count goes to the first sub-request that is sent.
            let (load, count) = require_prefill_guard(prefill_guard)?.sent();
            let loads = load.replicate_to(requests.len());
            (loads.into_iter().map(Some).collect(), count)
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
                    // Completion EPD carries no encode jobs; sub-requests dispatch as PD,
                    // each with the room it was minted (no sticky prefill rank).
                    ExecutionPlanKind::PrefillDecode | ExecutionPlanKind::EncodePrefillDecode => {
                        let load = require_prefill_guard(prefill_guard)?;
                        execute_pd_dispatch(
                            request,
                            &mut clients,
                            workers,
                            model,
                            SubRequestLoad(load, count, decode_dispatched_at),
                            ledger,
                            None, // the room as minted: no sticky prefill rank
                            None, // no encode dispatch on this path
                            None, // no prepared-input handoff on batch completion path
                            None, // the decode's send is said: by its guard, or by the batch above
                            language_model_reads_grids,
                        )
                        .await
                    }
                }
            }
        });

    let results = try_join_all(dispatches).await?;
    Ok(ExecutionResult::Batch { results })
}

/// A grouped data-parallel worker (one ZMQ socket set that several engines
/// dial, no `dp_rank`) leaves each request to the connector's least-loaded
/// pick, which scatters one conversation's turns over the ranks' separate
/// prefix caches. With a sticky key, pin the plan's single generate request
/// to the key's rank instead, stable per key as dp-aware expansion pins gRPC
/// and HTTP rank workers: under `sticky`, the key's hash rank. A batch's
/// prompts, an embedding and a disaggregated request (on TokenSpeed, its
/// bootstrap room carries its prefill rank instead; see
/// [`pin_grouped_dp_prefill_room`]) are left as they are. The ranks are the worker's `dp_size`, or, for a
/// worker given no count (its engines declare the group at the handshake),
/// the ranks its connection places a pin on, fixed for the connection's
/// life: `pinnable_ranks` reads them, when the connection says (see
/// [`BackendClient::pinnable_ranks`]), and only for a request that may be
/// pinned. A key whose rank is not below `pinnable_ranks` (on vLLM, one at
/// or past the first index the group's engines lack) is left to the
/// connector's pick, which takes any engine, rather than pinned where the
/// connector may refuse it; each such request is logged at debug.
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

/// A sticky key's prefill rank as a disaggregated request's bootstrap room
/// carries it: the room's residue modulo the prefill side's `ranks` engines
/// is `rank` (see [`pin_grouped_dp_prefill_room`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RoomResidue {
    rank: usize,
    ranks: usize,
}

impl RoomResidue {
    /// Move `request`'s bootstrap room into this residue class, its other
    /// bits kept as minted; false, and nothing changed, for a request
    /// without a room.
    fn apply(self, request: &mut ProtoGenerateRequest) -> bool {
        request.set_kv_bootstrap_room_residue(self.rank, self.ranks)
    }
}

/// The disaggregated counterpart of [`pin_grouped_dp_rank`]. A grouped
/// data-parallel prefill worker (a ZMQ worker several engines dial, no
/// `dp_rank`) runs a TokenSpeed request on the rank its bootstrap room's
/// residue names, modulo the engines its connection connected: on the
/// prefill side a rank pin yields to the room, and the decode side reads the
/// KV from that rank. The room is minted at random, which scatters one
/// conversation's turns over the prefill engines' separate prefix caches.
/// With a sticky key, the room moves into the residue class of the key's
/// rank under `sticky` instead. This runs on every attempt, over the room
/// the attempt minted for its own prefill worker. The ranks are
/// `prefill_engines`, the engines the prefill side's connection connected
/// (the modulus the engine places by), or, where the connection does not
/// say, the worker's `dp_size`. The decode side gets the same room and,
/// unpinned, places the request on its residue modulo its own engines, so a
/// decode group the size of the prefill group follows the prefill rank.
///
/// Returns the residue, for the rooms of an n>1 request's samples (see
/// [`pd_fanout_requests`]). Nothing is pinned for a dp-aware prefill worker,
/// whose minted room already carries its rank, or for one with a single
/// engine. A batched or EPD request, or one on a runtime other than
/// TokenSpeed, keeps its random room, which is logged once.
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

/// Log, once per gateway process, that `--grouped-dp-sticky` left a sticky
/// disaggregated request on its random bootstrap room although its prefill
/// worker has several engines to choose from; `request` says which kind.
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

/// Dispatch one generation to the selection's one worker. The dispatch
/// tells Grand Central nothing of the request's end: the plan does
/// ([`tell_end`]). A call that answers returns its stream unread, for the
/// plan to hand the handle to. A call that fails marks its answer with the
/// end it owes, the status the breaker samples here ([`UntoldEnd`]).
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
    // The call's future is boxed, as the disaggregated sides' are: it is the
    // large part of the dispatch, and inlined in the pipeline's future it
    // put that future over the size bound.
    let result = dispatch_single_booked(
        Box::pin(client.generate_with_cache_session(proto_request, Some(session_headers), count)),
        worker,
        prompt_tokens,
        streaming,
        dispatched_at,
    )
    .await;
    // A call the worker took is no success yet: the stream samples it at its
    // first response (see `ProtoStream::tracked_single_booked`).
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

/// Dispatch one generation to `worker` (the `call`), booked on the worker
/// before the call is polled; the call's stream takes the booking over.
/// Every generation to one worker is tracked: each response on it is
/// progress for the worker (liveness), the one answer of a non-streaming
/// generation included, and its prompt is pending prefill there from the
/// dispatch until the first response. Only a streaming generation joins the
/// worker's pile: a non-streaming one shows nothing between dispatch and
/// completion, and the pile rule never judges a worker by requests it cannot
/// see progress on. The booking comes first because the gRPC servicers
/// answer the call together with the first message: booked at the call's
/// return, the prompt was never pending while its prefill ran, every busy
/// span was about zero, the worker learned a prefill rate many times its
/// real one and the wedge bound never covered a prefill in progress (see
/// `PrefillTicket::book`). A call that fails gives the booking back.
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
    let stream = call.await?;
    Ok(stream.tracked_single_booked(Arc::clone(worker), booking))
}

/// Client answer for a request the worker did not start; an engine rejection (4xx) is not a fault.
pub(crate) fn start_failure_response(
    e: &tonic::Status,
    function: &'static str,
    description: &str,
    code: &str,
) -> Response {
    // The request's media failed, not the worker (see `TonicStatusExt::media_fault`):
    // the answer is for the media, under the code the worker names (see
    // `TonicStatusExt::media_code`), and another worker fetching the same URL
    // would meet the same host, so the request is not replayed. The client
    // reads the gateway's sentence for a fetch that failed (see
    // `TonicStatusExt::media_message`); the worker's own words are on this line.
    if let Some(fault) = e.media_fault() {
        warn!(function = function, error = %e, ?fault, "{}: the request's media failed", description);
        let mut response = e.to_http_error(e.media_code().as_str(), e.media_message(fault));
        mark_non_retryable(&mut response);
        return response;
    }
    // The engine could not continue the request under its constraint (see
    // `TonicStatusExt::constraint_failure_response`): the request's outcome,
    // not the worker's failure, and final (a replay runs the same tokens into
    // the same grammar).
    if let Some(response) = e.constraint_failure_response() {
        warn!(
            function = function,
            error = %e,
            "{}: the engine could not continue the request under its constraint",
            description
        );
        return response;
    }
    // The worker refused the request's constraint as one its engine cannot
    // enforce (see `TonicStatusExt::constraint_refusal_response`): the
    // request's 400, in the worker's words, under no side's code.
    if let Some(response) = e.constraint_refusal_response() {
        warn!(
            function = function,
            error = %e,
            "{}: the worker refused the request's constraint",
            description
        );
        return response;
    }
    if e.http_status().is_client_error() {
        warn!(function = function, error = %e, "{}: engine rejected the request", description);
    } else {
        error!(function = function, error = %e, "{}", description);
    }
    // The status of a dial that failed names the worker's address, for the
    // line above; the client's answer is the same failure without it.
    let detail = e.client_message();
    let mut response = e.to_http_error(code, format!("{description}: {detail}"));
    // INTERNAL is the servicers' code for a request the engine took and failed
    // on: the worker's own answer for this payload, which the retry layer does
    // not replay on it (see `routers::common::attempt_ledger`). tonic gives
    // the same code to an HTTP/2 protocol fault under the call, which is no
    // answer of the worker's (see `TonicStatusExt::http_status`).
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

/// The embed calls a request holds open on its worker at once. A batch of
/// this many inputs or fewer goes out whole; a longer one keeps this many in
/// flight, wide enough that the engine still fills its own batches from
/// them, and the worker's queue is no longer one request's to fill.
pub(crate) const MAX_IN_FLIGHT_EMBED_CALLS: usize = 256;

/// The calls of a batch past the window, at most the window of them in
/// flight, their answers in the inputs' order. Unordered, so a slow call
/// does not hold the window's other slots: each answer is put back at its
/// input's place. The index rides the call's own future: an async block
/// around the call would hold that future twice and double every call's
/// task.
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

/// The embed calls of a request, one per input, at most
/// [`MAX_IN_FLIGHT_EMBED_CALLS`] of them in flight together on the one worker
/// and answered in the inputs' order (the wire takes one input per call). The
/// first failure fails the request as a failed single call does, once every
/// call has answered: a sibling in flight is never dropped mid-way, so the
/// worker's own account of the calls it admitted stays whole.
/// The worker's request count takes one per call, as the batched completions
/// route counts its sub-requests.
/// The circuit breaker takes one sample for the request, the worst answer by
/// the worker's reading ([`batch_breaker_status`]). The request opens no
/// stream, so that sample is the end Grand Central hears, and the plan
/// tells it ([`tell_end`]): a request that fails marks its answer with it
/// ([`embed_end_owed`]), on its failure path alone, and one whose answers
/// are all good is told as the worker's 200, which is its sample.
async fn execute_embed(
    requests: Vec<ProtoEmbedRequest>,
    clients: &mut ClientSelection,
    workers: &WorkerSelection,
    ledger: &AttemptLedger,
) -> Result<ExecutionResult, Response> {
    // The file's own `join_all` import goes with the last other call that
    // uses it; this one names the function here, so the call stands whether
    // or not that import remains.
    use futures::future::join_all;

    let client = &*clients.single_or_mismatch("execute_embed")?;

    let worker = workers.single();
    // The first input handed to the worker's client makes the count.
    let mut counts = workers.take_count().legs(requests.len());
    let calls = requests.into_iter().map(|request| {
        if let Some(worker) = worker {
            WorkerMetrics::record_worker_request(worker.as_ref());
        }
        client.embed(request, counts.next().unwrap_or_default())
    });
    // A batch within the window is one plain join, as a single input is. The
    // window's queue is a future of its own, boxed: only the batch that
    // needs the window pays for it, in its calls and in this future's size.
    let answers = if calls.len() <= MAX_IN_FLIGHT_EMBED_CALLS {
        join_all(calls).await
    } else {
        Box::pin(embed_in_window(calls)).await
    };
    // One breaker sample for the request, read from every answer: a worker
    // failure on any input counts whatever its place in the batch.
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

/// The end a failed embedding owes Grand Central. Its status is
/// `sample`, the breaker's one sample for the request: a sample of 200 is
/// the good answers' alone, and it or none owes nothing. Who answered is
/// the word of `first`, the failure the client's answer is made of. Where
/// the inputs of one request fail in different ways and the first failure
/// is not the sample's, the class told is the first failure's.
fn embed_end_owed(sample: Option<u16>, first: &tonic::Status) -> Option<(u16, bool)> {
    let status = sample.filter(|&status| status != 200)?;
    Some((status, !first.is_no_answer()))
}

/// The circuit breaker's one sample for a request the gateway dispatched as
/// several calls, one per input: the worst answer by the worker's own
/// reading, a failure it charges over its capacity pushback over the
/// request's own fault (a rejection of one input) over the successes, so a
/// worker failure counts whatever its place in the batch and a rejection
/// ahead of it hides nothing; `None` when no answer says anything about the
/// worker (a media fault, a constraint the engine could not continue under).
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

/// What addresses both sides of a disaggregated dispatch: the pair and the
/// request's ledger, each side's transport label, the request id both sides
/// carry, the prompt's size, which bounds each side's silence, and whether
/// the client's request streams, which gives the decode side a first token
/// to watch for (the caller's flag: the sequential shape sends its prefill
/// request unstreamed whatever the client asked, so the prefill request
/// cannot say), and whether the prefill side waits on encode workers.
pub(crate) struct PdSides<'a> {
    pub(crate) workers: &'a WorkerSelection,
    pub(crate) ledger: &'a AttemptLedger,
    pub(crate) prefill_label: &'static str,
    pub(crate) decode_label: &'static str,
    pub(crate) request_id: String,
    pub(crate) prompt_tokens: u64,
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

/// Bound the optional media optimization before Decode processes its original references.
const SGLANG_MEDIA_IDENTITY_TIMEOUT: Duration = Duration::from_secs(5);

/// Execute a parallel PD dispatch: both sides are sent together and rendezvous
/// on the bootstrap info the request carries; the first failure answers, and
/// the pair that answered is handed to the response with the decode's abort
/// deferred until its first item proves the handoff finished.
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
            let relative_deadline = tokio::time::Instant::now() + timeout;
            let deadline =
                prepared_deadline.map_or(relative_deadline, |abs| abs.min(relative_deadline));
            let (tx, rx) = oneshot::channel();
            ((deadline, tx), (deadline, rx))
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

    // `generate` only establishes the prefill stream here (SMG does not drain
    // it on this path), so prefill duration cannot be measured — only TTFT,
    // recorded at the first decode token in streaming. prefill_start anchors it.
    let prefill_start = Instant::now();
    let sides = PdSides::of(workers, ledger, &prefill_request, streaming);
    // The prefill side's silence is bounded from its dispatch: a call that
    // returns no stream, or a stream with nothing on it, within the bound
    // fails the attempt instead of holding the request (and the decode room
    // the admission gate claimed for it) until its own timeout. A side whose
    // embeddings come from an encode worker has the encoder's forward and
    // the transfer in front of its first response as well.
    let prefill_worker = workers.prefill_worker();
    let bound = prefill_worker.and_then(|worker| {
        if prefill_request.awaits_encode() {
            PrefillBound::behind_encode(worker, sides.prompt_tokens, prefill_start)
        } else {
            PrefillBound::at(worker, sides.prompt_tokens, prefill_start)
        }
    });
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
    // The side is booked on its worker here, before its call is polled: a
    // servicer that sends its headers with the first message answers the
    // call only once the prefill is done, so a booking at the call's return
    // would time nothing (see `PrefillTicket::book`). The bound above was
    // read before the booking, so the side's own prompt is not counted twice.
    let prefill_ticket =
        prefill_worker.and_then(|worker| PrefillTicket::book(worker, sides.prompt_tokens));
    // Either side may go out first: the first call makes the count.
    let mut counts = count.legs(2);
    let (prefill_count, decode_count) = (counts.next(), counts.next());
    let prefill_dispatch: SideDispatch = Box::pin(dispatch_prefill_within(
        PrefillWait {
            bound: bound.clone(),
            encode: encode.clone(),
        },
        Box::pin(async move {
            let count = prefill_count.unwrap_or_default();
            let sent = prefill_client.generate_with_cache_session(prefill_request, None, count);
            let mut stream = sent.await?;
            if let Some((deadline, tx)) = prepared_prefill {
                relay_prefill_layout(deadline, stream.next(), tx).await?;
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
    let decode_dispatch: SideDispatch = Box::pin(async move {
        if let Some((deadline, prepared_rx)) = prepared_decode {
            attach_decode_layout(deadline, prepared_rx, &mut decode_request).await?;
        }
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
        sent.await
    });

    // The prefill worker's handoffs are watched for only where its side has a bound.
    let handoff_to = bound.as_ref().and(prefill_worker);
    // The request's encode dispatch is raced beside both sides' dispatches,
    // bound or not (the prefill's first-response wait races it again).
    let encode_race = encode
        .clone()
        .zip(prefill_worker.cloned())
        .map(|(watch, worker)| EncodeRace {
            watch,
            worker,
            connection: sides.prefill_label,
            request_id: sides.request_id.clone(),
        });
    match dispatch_pd_sides(prefill_dispatch, decode_dispatch, handoff_to, encode_race).await {
        PdDispatchOutcome::Both(prefill_result, decode_result) => {
            parallel_sides_answered(
                &sides,
                prefill_result,
                decode_result,
                PrefillWait { bound, encode },
                prefill_ticket,
                prefill_guard,
                // Both sides were dispatched together, so the decode side's
                // time to first token is the end-to-end one.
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
            // The side that answered is told, as it is recorded: a prefill
            // through its load here, a decode by the end its answer owes.
            // The partner is dropped or retired, and nobody tells it.
            if side == PdSide::Prefill {
                tell_sampled_prefill_failure(&prefill_guard, &error);
            }
            Err(parallel_side_failed_first(&sides, side, &error, partner))
        }
    }
}

/// Receive P's prepared layout bytes before `deadline` and forward them to D.
pub(crate) async fn relay_prefill_layout(
    deadline: tokio::time::Instant,
    first: impl Future<Output = Option<Result<ProtoGenerateResponse, tonic::Status>>>,
    tx: oneshot::Sender<Vec<u8>>,
) -> Result<(), tonic::Status> {
    let item = tokio::time::timeout_at(deadline, first)
        .await
        .map_err(|_| tonic::Status::deadline_exceeded("prepared layout expired"))?;
    let input = match item {
        Some(Ok(response)) => response.into_prepared_layout(),
        Some(Err(error)) => return Err(error),
        None => None,
    }
    .ok_or_else(|| tonic::Status::data_loss("P did not export prepared input"))?;
    let _ = tx.send(input);
    Ok(())
}

/// Wait for P's exported layout before `deadline`, validate its size, and attach it to D.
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

/// Both sides explicitly advertise the same supported processor contract.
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

/// The parallel dispatch's two requests from the client's: the prefill side is
/// the request itself, the decode side its pixel-free clone, each pinned to its
/// worker's selected DP rank.
fn parallel_pd_requests(
    proto_request: ProtoGenerateRequest,
    workers: &WorkerSelection,
) -> (ProtoGenerateRequest, ProtoGenerateRequest) {
    // Decode consumes the KV handoff from prefill, but TokenSpeed still
    // needs multimodal metadata to pad placeholders and compute MRoPE in
    // the same way as prefill. Drop raw pixels and prefill-only encode
    // rooms, but keep the per-item metadata. The pixel-free side is the
    // clone, so pixel tensors are never duplicated, nor the prompt a
    // prepared decode side never sends.
    let mut prefill_request = proto_request;
    let mut decode_request = prefill_request.clone_without_mm_pixels_or_prepared_prompt();
    decode_request.clear_encode_bootstrap_info();
    if let Some(rank) = workers.prefill_worker().and_then(|w| w.dp_rank()) {
        prefill_request.set_data_parallel_rank(rank as i32);
    }
    if let Some(rank) = workers.decode_worker().and_then(|w| w.dp_rank()) {
        decode_request.set_data_parallel_rank(rank as i32);
    }
    (prefill_request, decode_request)
}

/// Both sides answered their dispatch: each verdict is translated before either
/// is propagated, the prefill side's first response is waited for within what is
/// left of its bound, and the pair goes to the response with the decode's abort
/// deferred until its first item.
async fn parallel_sides_answered(
    sides: &PdSides<'_>,
    prefill_result: StreamResult,
    decode_result: StreamResult,
    wait: PrefillWait,
    prefill_ticket: Option<PrefillTicket>,
    prefill_guard: PrefillLoadGuard,
    pd_timing: PdTiming,
) -> Result<ExecutionResult, Response> {
    let workers = sides.workers;
    record_pd_dispatch_outcomes(workers, sides.ledger, &prefill_result, &decode_result);
    // A non-streaming request's decode side has no first-token signal (its
    // one response is its whole answer), so the wait its deferred abort
    // makes for that response is bounded by the pair's decode bound (see
    // below).
    let plain_decode_bound = wait
        .bound
        .as_ref()
        .filter(|_| !sides.streaming)
        .map(|bound| bound.partner_bound);

    // Both sides are translated before either is propagated: a
    // decode-side failure is logged and counted even when the prefill
    // error is the one the client sees.
    let prefill_silence = prefill_result.as_ref().is_err_and(|e| {
        is_prefill_silence(e) || is_decode_silence(e) || is_encode_dispatch_failure(e)
    });
    // Grand Central hears each side as the breaker sampled it above. A
    // prefill dispatch that ended with the encode's failure or with the
    // decode's verdict is no sample of the prefill, and the decode's own
    // failure beside it is none either.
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
        // A prefill given up on for a verdict (its own silence, its
        // stalled decode partner's, or its request's failed encode
        // dispatch) may yet start the handoff into the decode's
        // room: the decode's abort is deferred until its first item,
        // as the other two paths of the verdict defer it (30 s at
        // most), not fired by the drop.
        (Err(response), Ok(decode)) if prefill_silence => {
            drop(decode.defer_abort_until_first_item());
            return Err(response);
        }
        // Both sides failed: the client sees the prefill's answer, which
        // takes the end the decode's answer owed. The dispatch hands on its
        // first failure alone today, so no request reaches this arm: it
        // keeps the rule for a join that hands on both.
        (Err(response), Err(decode)) => {
            return Err(both_sides_failed(response, decode, sampled_apart));
        }
        // Any other failure: the surviving side's stream drops here,
        // which aborts its room on the worker.
        (Err(response), Ok(_)) | (Ok(_), Err(response)) => return Err(response),
    };

    // The prefill side's prompt has been pending prefill on its worker
    // since its dispatch, until its first response (which teaches the
    // worker's rate); the stream takes the booking over. What is left
    // of the side's bound is spent waiting for that response here,
    // before the response to the client begins, so a silent prefill
    // fails the attempt where the retry layer can still take the
    // request to another prefill worker.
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
            // Dropping the prefill stream aborts its room. The
            // decode's abort waits for its first response (30 s at
            // most): a handoff the silent prefill may yet start must
            // not be torn down mid-write.
            drop(prefill_stream);
            drop(decode_stream.defer_abort_until_first_item());
            record_silence_outcome(workers, sides.ledger, &e);
            // A verdict on the prefill is told through its load. One that
            // charges the decode is owed on the answer (`pd_side_error`).
            tell_sampled_prefill_failure(&prefill_guard, &e);
            return Err(pd_side_error(
                PdSide::Prefill,
                sides.prefill_label,
                &e,
                workers,
            ));
        }
        // The side answered: the success its dispatch's sample waited
        // for. A side whose first item is a failure is charged once,
        // where its reader meets it (the streaming layer's
        // accounting); a stream that ended with nothing on it is no
        // success of the side either.
        Ok(FirstItem::Response) => {
            workers.record_outcome_prefill(sides.ledger, 200);
            // The one place a prefill sent beside its decode is told its
            // good answer. Its reader tells a failure it meets later. With
            // the silence bound off nothing is read here: the side counts
            // as answered where its call returned, and is told there.
            prefill_guard.end().report(200, || true);
        }
        Ok(FirstItem::Failure | FirstItem::End) => {}
    }

    // A client disconnect drops both side streams, which normally fires an
    // immediate abort to each worker. The decode side must not be aborted
    // while it is still receiving the KV handoff from prefill — tearing
    // the request down mid-transfer can crash or leak on the engine — so
    // its abort is deferred until the first decode response (the proof
    // the handoff completed). A non-streaming request's first decode
    // response is its whole answer, so a client that left would hold the
    // decode engine for the answer's length (the house cap at most); its
    // wait is bounded instead by the pair's decode bound, taken as the
    // estimate of the handoff's length (set once the prefill side answered,
    // after the transfer on this shape): a shorter protection window than
    // the cap, by design. A plain side has no silence verdict of its own,
    // and a streaming side keeps the cap. The prefill side keeps the
    // immediate abort: if prefill is still running there is nothing to
    // hand off yet, and stopping it promptly frees capacity.
    let decode_stream = match plain_decode_bound {
        Some(bound) => decode_stream.defer_abort_within(bound),
        None => decode_stream.defer_abort_until_first_item(),
    };

    Ok(ExecutionResult::PrefillDecode {
        prefill: prefill_stream,
        decode: Box::new(decode_stream),
        prefill_guards: vec![Some(prefill_guard)],
        pd_timing,
        // The streaming layer drains the live prefill stream itself.
        prefill_input_logprobs: None,
    })
}

/// One side failed while its partner was still dispatching: the verdict is
/// recorded against the side that answered and becomes the response, and the
/// partner is retired off the request path, or dropped when it is a prefill
/// side behind its request's encode watch.
fn parallel_side_failed_first(
    sides: &PdSides<'_>,
    side: PdSide,
    error: &tonic::Status,
    partner: SideDispatch,
) -> Response {
    let workers = sides.workers;
    let status = error.breaker_status();
    // Only the side that answered is recorded: the abandoned one has
    // said nothing about its worker yet, and `retire_pd_side` records
    // it when it finally does. A prefill partner behind an encode watch
    // is dropped and records nothing.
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
        // The partner of a prefill that fell silent is retired with
        // its abort deferred (that prefill may yet start the handoff
        // the decode is waiting for) and uncharged: a late failure
        // of a handoff that never came is not the decode's fault.
        // The decode partner the verdict charged for stalling is
        // retired the same way: charged once, at the verdict. A
        // prefill given up on for its request's failed encode
        // dispatch leaves its partner the same way: a job the
        // encoder took after all could still start the handoff.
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

/// Dispatch both sides together and answer with the first failure.
///
/// The sides rendezvous on one bootstrap room, so a side that cannot start
/// leaves its partner's room unreachable — and the engine holding that room
/// for the whole of its own deadline. Waiting for the second verdict before
/// reporting the first failure is what turned a 120 s prefill bootstrap
/// timeout into a 300 s decode transfer timeout for the client, with the
/// pair's slot held throughout. A side that has already answered is never
/// discarded, so the success path is byte-for-byte what a join produced.
///
/// While the prefill side is still dispatching, the decode side's first item
/// is pulled ahead and held for its reader as it was: output is a handoff of
/// `handoff_to`'s, the prefill worker the side's silence rule judges (see
/// [`liveness::prefill_side_reprieve`]). While the decode side is still
/// dispatching, the prefill stream's first item is pulled ahead the same
/// way: a failure there is the side's answer at once
/// ([`PdDispatchOutcome::FailedFirst`]), anything else is held for its
/// reader.
async fn dispatch_pd_sides(
    mut prefill: SideDispatch,
    mut decode: SideDispatch,
    handoff_to: Option<&Arc<dyn Worker>>,
    mut encode: Option<EncodeRace>,
) -> PdDispatchOutcome {
    /// One turn of the dispatch loop. The `select!` handlers may only
    /// classify — moving a still-pending side out happens after the macro's
    /// borrows end.
    enum DispatchStep {
        /// The prefill side answered; a failure here was beaten to the finish
        /// by its partner, so both verdicts are in.
        Prefill(StreamResult),
        Decode(StreamResult),
        /// This side failed while its partner was still dispatching.
        Alone(PdSide, tonic::Status),
        /// The decode side's first item came while the prefill side was
        /// still dispatching: whether it was output, a handoff.
        Witnessed(bool),
        /// The request's encode dispatch failed: the prefill side is given
        /// up on, whatever either side has answered.
        EncodeFailed(EncodeDispatchFailure),
    }

    // At most one of these is `Some` at the top of the loop: the second
    // answer returns rather than being stored, which is also what keeps both
    // `select!` branches from being disabled at once.
    let mut prefill_result: Option<StreamResult> = None;
    let mut decode_result: Option<StreamResult> = None;
    let mut watching = handoff_to.is_some();

    loop {
        let witnessing = watching && prefill_result.is_none() && decode_result.is_some();
        // Biased: the request's encode failure first (the embedding is not
        // coming, whatever the sides have answered), then the decode side's
        // first item, then the decode side, then the prefill side, so a
        // decode answer (and the item a servicer that holds its headers
        // sends with it) landing in the wakeup of the prefill side's
        // deadline is credited before the side is judged. Each comes once,
        // so neither starves the prefill side. Last, the first item of a
        // prefill stream that is held: a decode answer landing in the
        // wakeup of its failure is still taken first.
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
            // A held prefill stream means the decode call is still pending.
            error = prefill_failed_ahead(prefill_result.as_mut().and_then(|r| r.as_mut().ok())),
                if matches!(prefill_result, Some(Ok(_))) =>
                    DispatchStep::Alone(PdSide::Prefill, error),
        };

        match step {
            DispatchStep::EncodeFailed(failure) => {
                // The arm exists only with a race: take it for the verdict.
                let Some(race) = encode.take() else {
                    continue;
                };
                let error = race.verdict(&failure);
                // The prefill side is given up on: a call still pending is
                // retired off the request path (its clock stops with the
                // watch, see `dispatch_prefill_within`; its room is aborted
                // when it lands), a stream it returned is dropped (its room
                // is aborted now). The decode side is its partner either way:
                // still dispatching, it is handed back; answered, its
                // stream goes up with the verdict for its deferred abort.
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
                // When Prefill fails (or Decode fails locally because Prefill did
                // not export a prepared layout), an encoder failure that triggered
                // `notify_forget` may still be racing in flight. Give it a short
                // grace window so the encoder's typed client/media status wins
                // deterministically over Prefill/Decode's cascading abort.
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
                    // When Prefill opened its stream headers (`Ok`) and then
                    // failed without exporting a layout, Decode's local
                    // cancellation may arrive before `prefill_failed_ahead`.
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

/// The failure a prefill side's first item is, pulled ahead of its reader
/// (see [`ProtoStream::first_item_ahead`]) while the decode call is still
/// pending: the side's answer at once, as its call's failure is. Never
/// completes on a response, on the end, or without a stream.
async fn prefill_failed_ahead(prefill: Option<&mut ProtoStream>) -> tonic::Status {
    if let Some(prefill) = prefill {
        if let Some(Err(status)) = prefill.first_item_ahead().await {
            return status.clone();
        }
    }
    std::future::pending().await
}

/// Whether the parallel decode side's first item, pulled ahead of its reader
/// (see [`ProtoStream::first_item_ahead`]), is output: the decode engine
/// producing from the KV its prefill worker handed off. Never completes
/// without a stream.
async fn decode_handed_off(decode: Option<&mut ProtoStream>) -> bool {
    match decode {
        Some(decode) => {
            matches!(decode.first_item_ahead().await, Some(Ok(response)) if response.is_output())
        }
        None => std::future::pending().await,
    }
}

/// Log, count and translate one side's dispatch failure into the client answer.
/// A failure that names the rendezvous counts under the rendezvous family too.
/// A prefill side's silence verdict was logged and counted where its bound
/// passed, and answers under its own code (see [`prefill_silence_response`]).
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
            // The verdict arrives under the prefill's name and charges the
            // decode: the answer bears the decode's end.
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
    // A prefill's own failure is told through the prefill's load, where the
    // dispatch holds it. The decode's is owed to the plan.
    if side == PdSide::Decode {
        owe_decode_end(&mut response, workers, || error.end_status());
    }
    response
}

/// The client answer for a disaggregated side that failed to start, under the
/// side's start code (see [`start_failure_response`]). A status the side's
/// worker answered for the payload itself (its own `INTERNAL`, definitive for
/// the retry layer) names that worker as the failed side, so the retry window
/// closes on it alone and the answer stands when no other worker of its kind
/// is available (see `attempt_ledger::FailedSide`): one side's own 500 is not
/// its partner's, and a free worker of the side's kind still takes the
/// request. Left unnamed, the definitive answer closed the window on both
/// workers of the pair while a worker of the other kind still counted as an
/// alternative, so the retry found no pair to admit and the client read a
/// `no_available_workers` refusal in place of the worker's own answer. Any
/// other status names no side and is replayed as before.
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

/// Why a PD side still dispatching is retired off the request path (see
/// [`retire_pd_side`]), and what its late result is worth to its worker's
/// record.
#[derive(Clone, Debug)]
pub(crate) enum Retirement {
    /// Its partner failed to start, and the request with it. The side's own
    /// late failure is still this request's one word on its worker: sampled
    /// on the breaker through the request's charges, so the attempts of one
    /// request charge the worker once, and counted as a dispatch's is. A late
    /// stream is aborted and earns no success: the side never produced
    /// anything.
    PartnerFailed(Charges),
    /// Its partner, the prefill, fell silent: the request charged that
    /// prefill where its bound passed, and this side's late result is not its
    /// worker's fault (the handoff it waited for never came), so it is
    /// neither sampled nor counted. Its abort is deferred: the prefill may
    /// yet start the handoff, which must not be torn down mid-write.
    PartnerSilent,
    /// Its own silence bound passed. The request charged a worker once,
    /// where the bound passed (the breaker sample through the ledger, the
    /// `timeout` worker error): this side's, or its decode partner's when
    /// the partner had stalled mid-stream (see [`decode_partner_silent`]).
    /// Its late result is neither sampled nor counted, whatever it is. A
    /// late stream is aborted, a late error noted.
    Silent,
    /// Its own first-token bound passed while a KV handoff may still be
    /// written into it (the decode side of the sequential dispatch): charged
    /// as [`Self::Silent`] is, and its abort deferred as
    /// [`Self::PartnerSilent`]'s, since the handoff must not be torn down
    /// mid-write.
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

    /// The request's charges, where the late result is its word on the worker.
    fn charges(&self) -> Option<&Charges> {
        match self {
            Self::PartnerFailed(charges) => Some(charges),
            Self::PartnerSilent | Self::Silent | Self::HandoffSilent => None,
        }
    }
}

/// Finish off a side that was still dispatching when its request gave up on
/// it: its partner failed, or its own silence bound passed
/// ([`Retirement`]).
///
/// The request is already answered; what is left is the engine-side room,
/// which the abandoned side will allocate the moment its dispatch lands and
/// then hold for its own deadline. Dropping the side's stream as soon as it
/// arrives is the abort path the router already uses on a client disconnect,
/// and it is the only thing that releases that room early. The abort is
/// deferred only when a KV handoff may still be written into the side: the
/// decode partner of a prefill that fell silent rather than failed; a peer
/// that failed to start writes nothing. A late failure is sampled and
/// counted only when it is the request's one word on the worker; a side
/// given up on for its silence charged its worker when the bound passed.
/// A late stream earns no success either way: the side is aborted before it
/// produced anything.
#[expect(
    clippy::disallowed_methods,
    reason = "the abandoned PD side is retired off the request path; its dispatch is bounded by the engine's own deadline"
)]
pub(crate) fn retire_pd_side(
    side: PdSide,
    connection: &'static str,
    worker: Arc<dyn Worker>,
    dispatch: SideDispatch,
    retirement: Retirement,
) {
    tokio::spawn(async move {
        let result = dispatch.await;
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
                    error = %error,
                    "Abandoned PD side failed after its request had given up on it"
                );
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
    });
}

/// The message a prefill side's silence verdict starts with (see
/// [`prefill_side_silent`]); it tells the verdict from an engine's own
/// `DEADLINE_EXCEEDED`.
const PREFILL_SILENCE_MESSAGE: &str = "prefill side produced nothing within";

/// The message of the verdict that puts a prefill side's silence on its
/// stalled decode partner (see [`decode_partner_silent`]).
const DECODE_SILENCE_MESSAGE: &str = "decode worker produced nothing within";

/// The bound on one prefill side's silence, counted from its dispatch (see
/// [`liveness::prefill_side_bound`]); the dispatch instant stays with it,
/// as a reprieve past the deadline may count from there, and so does the
/// worker's backlog once a reprieve has read it, for both phases of the
/// side (see [`liveness::prefill_side_reprieve`]).
#[derive(Clone, Debug)]
pub(crate) struct PrefillBound {
    dispatched: Instant,
    deadline: Instant,
    bound: Duration,
    /// The silence a stalled decode partner is judged by (see
    /// [`stalled_decode_partner`]): a decode side's bound for the same
    /// prompt, which counts its prefill time once where `bound` counts it
    /// twice (see [`liveness::decode_side_bound`]).
    partner_bound: Duration,
    backlog: Arc<OnceLock<Duration>>,
}

impl PrefillBound {
    /// The bound for a side of `prompt_tokens` dispatched to `worker` at
    /// `dispatched`; `None` when the rule is off.
    pub(crate) fn at(
        worker: &Arc<dyn Worker>,
        prompt_tokens: u64,
        dispatched: Instant,
    ) -> Option<Self> {
        let bound = liveness::prefill_side_bound(worker, prompt_tokens)?;
        Self::on(worker, prompt_tokens, bound, dispatched)
    }

    /// [`Self::at`] for a side whose embeddings come from an encode worker:
    /// a worker that has answered nothing gets what is left of the
    /// cold-shape grace, its first prompt being the encoder's first as well
    /// (see [`liveness::prefill_side_bound_behind_encode`]). A stalled
    /// decode partner is read once the side's bound has passed, as under
    /// the cold-shape grace: at the grace while it is in force.
    pub(crate) fn behind_encode(
        worker: &Arc<dyn Worker>,
        prompt_tokens: u64,
        dispatched: Instant,
    ) -> Option<Self> {
        let bound = liveness::prefill_side_bound_behind_encode(worker, prompt_tokens)?;
        Self::on(worker, prompt_tokens, bound, dispatched)
    }

    /// A bound of `bound` from `dispatched` on a side of `prompt_tokens` to
    /// `worker`, a stalled decode partner judged by a decode side's bound
    /// for the same prompt.
    fn on(
        worker: &Arc<dyn Worker>,
        prompt_tokens: u64,
        bound: Duration,
        dispatched: Instant,
    ) -> Option<Self> {
        let partner_bound = liveness::decode_side_bound(worker, prompt_tokens)?;
        Self::of(bound, dispatched).map(|bound| Self {
            partner_bound,
            ..bound
        })
    }

    /// A bound of `bound` from `dispatched`, a stalled decode partner judged
    /// by the same. A bound past the clock's range never expires: `None`,
    /// and the side stays unbounded.
    fn of(bound: Duration, dispatched: Instant) -> Option<Self> {
        let deadline = dispatched.checked_add(bound)?;
        Some(Self {
            dispatched,
            deadline,
            bound,
            partner_bound: bound,
            backlog: Arc::default(),
        })
    }
}

/// What a prefill side's dispatch and first response are awaited under (see
/// [`dispatch_prefill_within`] and [`first_prefill_response_within`]): the
/// side's bound while the silence
/// rule is on, and the watch on its request's encode dispatch for the
/// prefill side of an EPD request (see [`launch_encode_dispatch`]).
pub(crate) struct PrefillWait {
    pub(crate) bound: Option<PrefillBound>,
    pub(crate) encode: Option<EncodeWatch>,
}

/// What a prefill side's silence verdict was judged on (see
/// [`liveness::SideReprieve::Silent`]).
#[derive(Clone, Copy, Debug)]
struct PrefillSilence {
    /// The side's own bound.
    bound: Duration,
    /// How long the side had waited since its dispatch.
    waited: Duration,
    /// How long its worker had answered nothing (`None`: never).
    silent: Option<Duration>,
    /// What that silence was judged against: the bound, or the time the
    /// backlog of a run that had not answered takes.
    window: Duration,
}

/// The verdict on a prefill side that produced nothing within its bound, in
/// `phase` (`dispatch`: the call returned no stream; `first_response`: the
/// stream yielded nothing), while its worker answered no other side for its
/// window either: the bound, or the time the backlog of a run that had not
/// answered takes (see [`liveness::prefill_side_reprieve`]). One WARN naming
/// the worker, the request, how long the side waited, how long the worker
/// had answered nothing against which window and how long ago it last
/// answered anything or showed a decode side a handoff (a handoff only
/// reprieves, so the silence a verdict names is the worker's own), the
/// worker-error counter under the timeout class, and
/// the status the side's failure is reported with. Nothing else bounds this
/// wait below the request's own timeout: the engine's health probes keep
/// passing, the queue timeout ended at worker selection, and the admission
/// gate only gates the dispatch. The attempt fails here; the retry layer
/// takes the request to another prefill worker when one is available (see
/// [`prefill_silence_response`]).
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

/// Whether `status` is a prefill side's silence verdict.
pub(crate) fn is_prefill_silence(status: &tonic::Status) -> bool {
    status.code() == tonic::Code::DeadlineExceeded
        && status.message().starts_with(PREFILL_SILENCE_MESSAGE)
}

/// The words a prefill side's verdict for a failed encode dispatch begins with.
const ENCODE_DISPATCH_FAILED_MESSAGE: &str = "the request's encode dispatch failed";

/// Internal trailer attached to a typed encoder `tonic::Status` when it is
/// surfaced as the prefill side's encode-dispatch verdict. Keeps the encoder's
/// status code, message, and media trailers intact while marking the verdict
/// for [`is_encode_dispatch_failure`] so neither prefill nor decode is charged.
const ENCODE_VERDICT_METADATA_KEY: &str = "x-smg-encode-verdict";

/// Whether an encoder worker's gRPC status represents a request/media fault
/// that should be surfaced to the client with its own HTTP status and error
/// code rather than collapsed into a generic 502 `encode_dispatch_failed`.
fn is_client_media_encode_status(status: &tonic::Status) -> bool {
    if status.media_fault().is_some() {
        return true;
    }
    !is_transport_failure(status)
        && !is_receive_bound_refusal(status)
        && status.http_status() == http::StatusCode::BAD_REQUEST
}

/// The verdict on a prefill side whose request's encode dispatch failed, in
/// `phase` (the phases of [`prefill_side_silent`]): the embedding the side
/// waits for at its rendezvous is not coming, so the side is given up on
/// at once instead of at its silence bound. One WARN naming the worker,
/// the request and the encode's failure; nothing is charged to the prefill
/// worker, which never got to answer (see [`record_pd_dispatch_outcomes`]).
///
/// When the encoder returned a typed client/media gRPC status (such as
/// `smg-media-fault`, `media_too_large`, `invalid_multimodal_request`, or
/// `INVALID_ARGUMENT`), that status and its trailers are preserved with
/// [`ENCODE_VERDICT_METADATA_KEY`] so [`encode_dispatch_failure_response_for`]
/// answers with the media/client error instead of a generic 502.
/// Genuine encoder transport/infra/internal failures keep the generic
/// [`ENCODE_DISPATCH_FAILED_MESSAGE`] verdict (502).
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
        error = %failure,
        "PD prefill side given up on: the request's encode dispatch failed, so its embedding is not coming"
    );
    if let EncodeDispatchFailure::Status(status) = failure {
        if is_client_media_encode_status(status) {
            let mut verdict = (**status).clone();
            verdict.metadata_mut().insert(
                ENCODE_VERDICT_METADATA_KEY,
                tonic::metadata::MetadataValue::from_static("1"),
            );
            return verdict;
        }
    }
    tonic::Status::failed_precondition(format!(
        "{ENCODE_DISPATCH_FAILED_MESSAGE} ({phase}): {failure}"
    ))
}

/// Whether `status` is a prefill side's verdict for a failed encode dispatch.
pub(crate) fn is_encode_dispatch_failure(status: &tonic::Status) -> bool {
    status.metadata().contains_key(ENCODE_VERDICT_METADATA_KEY)
        || (status.code() == tonic::Code::FailedPrecondition
            && status.message().starts_with(ENCODE_DISPATCH_FAILED_MESSAGE))
}

/// The client answer for a failed encode dispatch: when `status` carries a
/// typed client/media verdict preserved from the encoder worker (marked by
/// [`ENCODE_VERDICT_METADATA_KEY`]), answer with that media/client HTTP status
/// and error code instead of collapsing it into a generic 502; otherwise answer
/// with the fixed 502 `encode_dispatch_failed` response. All encode-dispatch
/// answers are final for the retry layer.
fn encode_dispatch_failure_response_for(status: &tonic::Status) -> Response {
    if status.metadata().contains_key(ENCODE_VERDICT_METADATA_KEY) {
        let mut response = if let Some(fault) = status.media_fault() {
            status.to_http_error(status.media_code().as_str(), status.media_message(fault))
        } else {
            status.to_http_error("invalid_request", status.client_message().to_string())
        };
        mark_non_retryable(&mut response);
        return response;
    }
    encode_dispatch_failure_response()
}

/// The client answer for a failed encode dispatch: a 502 under its own
/// error code with one fixed message, final for the retry layer. The
/// failure's own words name the encode worker's address as registered, so
/// they stay in the log, where the dispatch was supervised and the verdict
/// was logged; the client learns that the embedding is not coming and
/// nothing about the worker. The plan's encode jobs are spent (their items
/// and SHM went with them), so a replay on another prefill worker would
/// wait for the same embedding; the client retries with the request.
pub(crate) fn encode_dispatch_failure_response() -> Response {
    let mut response = error::bad_gateway(
        "encode_dispatch_failed",
        "Encode dispatch failed: the request's encode dispatch was not taken, so its embedding is not coming; the request can be retried",
    );
    mark_non_retryable(&mut response);
    response
}

/// The decode partner of a prefill side whose silence bound passed, when the
/// silence is the partner's: on the parallel dispatch shape the prefill
/// side's first response waits for the decode side, so a decode worker that
/// stopped producing makes every prefill side look silent and the prefill
/// worker answer no side at all. A decode worker that still holds streams it
/// had been producing for and has produced nothing for `bound` (a decode
/// side's bound for the prompt, see [`PrefillBound`]) has stalled
/// ([`Worker::output_silence`]); one that is still producing, or
/// holds no such stream (its streams ended, or its in-flight work has shown
/// nothing yet: a frozen prefill in front of an idle decode looks like that,
/// and the prefill keeps the verdict as before), is not read as the cause.
/// `None` without a partner (the sequential shape sends the decode side
/// after the prefill answered, so a silent prefill there is its own).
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

/// The verdict on a prefill side that produced nothing within its bound
/// while its decode partner had stalled mid-stream (see
/// [`stalled_decode_partner`]): one WARN naming the decode worker, the
/// prefill worker and the request, the worker-error counter under the
/// timeout class for the DECODE worker, and the status the attempt fails
/// with, which the retry layer may take to another decode worker (see
/// [`decode_silence_response`]). Nothing is charged to the prefill worker,
/// which was waiting on its partner.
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

/// Whether `status` is the verdict of [`decode_partner_silent`].
fn is_decode_silence(status: &tonic::Status) -> bool {
    status.code() == tonic::Code::DeadlineExceeded
        && status.message().starts_with(DECODE_SILENCE_MESSAGE)
}

/// The client answer for a pair given up on for its stalled decode partner:
/// a 504 under its own code, replayable on another decode worker. The
/// decode worker is marked on the response so the retry window closes on it
/// alone (the prefill stays selectable) and the answer stands when no other
/// decode worker is available.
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

/// The breaker samples of a parallel dispatch whose two sides both answered
/// (client errors don't count as failures). A dispatch that succeeded is
/// sampled once the side's first response is in: the prefill's where its
/// first response is awaited, as the sequential path samples it after the
/// drain; the decode's by the tracked side (`attribute_pd_sides`), since its
/// first response waits for the handoff. A side that was accepted into
/// silence, or whose stream fails at once, is one failure of its worker,
/// not a success and then a failure, which would reset the breaker's streak
/// every time. A prefill dispatch that ended with the decode verdict (its
/// partner had stalled while the decode's own call had already returned its
/// stream) is charged where the verdict put it, the decode.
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

/// The breaker sample of a prefill side's silence verdict: on the worker the
/// verdict charged (the decode partner that stalled, else the prefill).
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

/// The client answer for a prefill side's silence: a 504 under its own error
/// code, replayable on another prefill worker. The side's worker is marked on
/// the response so the retry window closes on it alone (its decode partner
/// stays selectable) and the answer stands when no other prefill worker is
/// available (see `attempt_ledger::FailedSide`).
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

/// How late the timer of a side's silence bound may be polled before the
/// round it ended is void (see [`void_round`]).
const LATE_POLL_TOLERANCE: Duration = Duration::from_millis(250);

/// Until when a side waits on, unjudged, when the timer of its silence
/// bound was polled later than `deadline` by more than
/// [`LATE_POLL_TOLERANCE`]: the router itself did not run across the
/// deadline, so the round says nothing about the worker, whose answer may
/// sit unread. Nothing is judged and nothing is charged: the side waits on
/// for the lateness, where an answer that sat unread ends the wait at once.
/// `voided` is what the void rounds of this wait have added so far: they add
/// up to one `bound` at most, so a worker that is silent gets its verdict
/// at most one `bound` later, however late the router's timers stay. `None`
/// when the timer was polled on time, or the wait has spent that `bound`:
/// the round is judged. The clock is read behind an elapsed timer alone; a
/// void round is told in one DEBUG line with the request, the worker and
/// the lateness.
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

/// One check of a prefill side past its deadline, in `phase`: how much
/// longer it waits (see [`liveness::prefill_side_reprieve`]), or the
/// verdict that takes its place. Once its worker has answered nothing
/// within the side's bound, a decode `partner` that had stalled mid-stream
/// takes the verdict at once (see [`stalled_decode_partner`]; the parallel
/// shape passes the decode worker, the sequential shape none), whatever the
/// worker's backlog; otherwise the prefill's verdict, once the worker has
/// been silent for its window.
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
    let standing = liveness::prefill_side_reprieve(worker, bound.bound, waited, &bound.backlog);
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

/// Await a prefill side's dispatch within its bound. Past the deadline the
/// side waits on while its worker keeps answering other sides, or while the
/// worker's current run of prompts has not answered yet and has not gone
/// unanswered for the time its backlog takes (see [`judge_prefill_side`]);
/// once it is judged silent, the still-pending call is retired off the
/// request path (its room is aborted when it lands) and the silence verdict
/// takes its place: the prefill's, or its decode `partner`'s when the
/// partner had stalled mid-stream. Without a bound or a worker to charge,
/// the call is awaited as it is. The request's encode dispatch, when one is
/// watched (`wait`), is raced beside both sides' dispatches by the caller
/// ([`dispatch_pd_sides`]), bound or not, and here beside the call: once it
/// has failed the caller has given the side up and retired it off the
/// request path, so from then on the call is awaited as it is, with no
/// silence verdict to charge the worker for the embedding that is not
/// coming, and without the watch: held by a retired call it would keep the
/// request's other encode sends alive past the request (see
/// [`supervise_encode_sends`]). The first-response phase races the watch
/// again ([`first_prefill_response_within`], through its own
/// [`PrefillWait`]). In both phases a round whose timer was polled late is
/// void and judges nothing (see [`void_round`]).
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
            // The request's encode dispatch failed: the caller gives this
            // side up and retires it off the request path, where the call
            // is awaited as it is. A silence verdict here would charge the
            // worker with the embedding that is not coming.
            drop(encode);
            return dispatch.await;
        };
        if let Ok(result) = timed {
            return result;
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

/// Wait for a prefill side's first item within what is left of its bound,
/// with the same reprieves as [`dispatch_prefill_within`], and say what it
/// was. The item stays on the stream for its reader; past the bound, with
/// the worker silent, the silence verdict (the caller drops the side, which
/// aborts its room). Beside the clock the request's encode watch is raced
/// (`wait`; the prefill side of an EPD request): a failure reported on it
/// ends the wait at once, bound or not. Without a bound and without a watch
/// nothing is pulled ahead and the side counts as answered, as its dispatch
/// did. The decode `partner` comes with its stream: its first output, pulled
/// ahead once, is a handoff of the prefill worker's (see
/// [`dispatch_pd_sides`]); an item its dispatch already pulled was credited
/// then, not again.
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
        // The rule off: no clock judges the side, but an embedding that is
        // not coming still ends its wait here, where the retry layer can
        // take the request elsewhere.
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
                // The embedding is not coming: the verdict names the
                // encode; the caller drops the side, which aborts its room.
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

    /// A boxed encode send, as the supervisor's tests build them.
    type EncodeSend = Pin<Box<dyn Future<Output = Result<(), EncodeDispatchFailure>> + Send>>;

    /// The void rounds of one wait add up to one bound at most: late polls
    /// are void until the wait has spent it, and the late poll after that is
    /// judged, as a poll on time is.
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

    /// A decode side retired because its prefill fell silent is not charged
    /// for failing late: the handoff it waited for never came, and the
    /// request charged the prefill where the bound passed. A partner that
    /// failed to start still charges, as before.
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

    /// A side retired because its partner failed to start samples only a late
    /// failure on its worker: its late stream is aborted and earns no success
    /// (the side never produced anything), so a failure before it stands and
    /// the next one opens a breaker set to two.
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

    /// Two attempts of one request each retire the decode side after the
    /// prefill failed to start: the side's late failures are that request's
    /// one word on its worker, so a breaker set to two stays closed and the
    /// next request's failure opens it.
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
    /// Require matching worker contracts and preserve Decode references for failed reuse.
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

    /// A classic prefill's load on `workers`' prefill: it owes no count.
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

    /// A side whose dispatch fails with the engine's rendezvous verdict is
    /// counted under the rendezvous family, by side and phase; any other
    /// dispatch failure of a side is not.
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

    /// A worker's refusal of a constraint its engine cannot enforce is the
    /// request's 400 under `unsupported_constraint`, in the worker's words
    /// alone: on a single worker it is not `start_generation_failed`, on a
    /// disaggregated pair not the prefill's `prefill_worker_failed_to_start`,
    /// and no other worker is tried. On `/v1/messages` it leaves in the
    /// messages envelope, the code in the header alone.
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

            // The same words without the worker's trailer keep the side's
            // code.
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

        // On `/v1/messages` the same answer leaves in the messages envelope:
        // the request's `invalid_request_error` in the worker's words, the
        // code in the header alone.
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

    /// A side's start the worker cancelled (its connection closed under
    /// the call) is the worker's failure, not a rejection of the request: a
    /// 502 under the side's code, which the retry layer replays on another
    /// worker, never a 400 the client would read as its own mistake.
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

    /// A side start that failed in the HTTP/2 layer (the connection to the
    /// worker went away under the call) is the worker's transport failure: a
    /// retryable 502, not the worker's own answer for the payload, whatever
    /// code tonic picked from the frame's reason.
    #[test]
    fn a_side_start_lost_to_an_http2_fault_is_a_retryable_502_not_the_workers_answer() {
        use smg_grpc_client::h2::{Error, Reason};

        use crate::routers::common::{
            attempt_ledger::is_definitive_failure, retry::is_retryable_response,
        };

        for reason in [Reason::ENHANCE_YOUR_CALM, Reason::PROTOCOL_ERROR] {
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

    /// A side's own `INTERNAL` before its first byte is the worker's
    /// definitive answer for the payload, and names the side's worker as the
    /// failed side: the retry window closes on that worker alone, its partner
    /// stays selectable, the request moves to another worker of the side's
    /// kind when one is available, and the answer stands when none is. A
    /// status that is not the worker's own answer names no side and is
    /// replayed as before.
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

        // The sole prefill worker's own 500: its answer stands.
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

        // One decode worker's own 500 with another decode worker available
        // (ready, as the pool holds one: the ledger's alternative must be
        // available): the request moves there, with the same prefill.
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

        // A status that is not the worker's own answer names no side.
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

        // The prefix is the worker's; the same words under another code mean something else.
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

        // A multimodal payload cannot be handed to n prefills.
        let mut multimodal = tokenspeed_request(3, None);
        if let ProtoGenerateRequest::TokenSpeed(req) = &mut multimodal {
            req.mm_inputs = Some(ts::MultimodalInputs::default());
        }
        assert_eq!(pd_fanout_width(&multimodal, tokenspeed), None);

        // The sequential (vLLM) path relays one KV handoff and already
        // skips it for n>1; no fan-out there.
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
        // The original still asks for its three samples.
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
        // Without a disaggregated selection there is no PD protocol to fan out on.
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

    /// A side that never answers — the decode side stuck behind the engine's
    /// transfer deadline while the prefill side has already given up.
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

    /// A prefill that times out must be reported without waiting for the
    /// decode side, and the decode's dispatch must come back so its room can
    /// be released instead of being left to the engine's own deadline.
    #[tokio::test(start_paused = true)]
    async fn a_failed_prefill_answers_without_waiting_for_the_decode_side() {
        let started = tokio::time::Instant::now();
        let outcome =
            dispatch_pd_sides(fails_now("bootstrap timeout"), never_answers(), None, None).await;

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

    /// A prefill whose call returned a stream that fails at its first item
    /// (the call's status, or an engine's error finish) is answered the same
    /// way: the decode call is not waited for. A first item that is a
    /// response fails nothing: it stays held for its reader.
    #[tokio::test]
    async fn a_prefill_stream_that_fails_at_once_answers_without_waiting_for_the_decode_call() {
        for (first, status) in [(Vec::new(), "13"), (vec![complete(0, "error")], "0")] {
            let (stream, _server) = scripted_stream(first, status).await;
            let prefill: SideDispatch = Box::pin(async { Ok(stream) });
            let outcome = tokio::time::timeout(
                Duration::from_secs(5),
                dispatch_pd_sides(prefill, never_answers(), None, None),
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
        match dispatch_pd_sides(prefill, decode, None, None).await {
            PdDispatchOutcome::Both(Ok(mut prefill), _) => {
                assert!(prefill.holds_item_ahead(), "the response stays held");
                assert!(matches!(prefill.next().await, Some(Ok(_))));
            }
            _ => panic!("a response must not fail the dispatch"),
        }
    }

    /// The mirror case: a decode side that cannot start is answered without
    /// waiting out the prefill's bootstrap deadline.
    #[tokio::test(start_paused = true)]
    async fn a_failed_decode_answers_without_waiting_for_the_prefill_side() {
        let outcome = dispatch_pd_sides(
            answers_after(Duration::from_secs(120)),
            fails_now("decode refused"),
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

    /// While the prefill side dispatches, the decode side's first item is
    /// pulled ahead and held for its reader, booked on nothing; only output
    /// is a handoff of the prefill worker's (an end is not).
    #[tokio::test(start_paused = true)]
    async fn the_decode_sides_first_item_is_pulled_ahead_while_the_prefill_dispatches() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let ends: SideDispatch =
            Box::pin(async { Ok(ProtoStream::Fanout(FanoutStream::new(Vec::new()))) });
        let prefill_dispatch = answers_after(Duration::from_secs(1));
        match dispatch_pd_sides(prefill_dispatch, ends, Some(&prefill), None).await {
            PdDispatchOutcome::Both(_, Ok(decode)) => assert!(decode.holds_item_ahead()),
            _ => panic!("both sides answered"),
        }
        assert_eq!(
            prefill.prefill_handed_off_ago(),
            None,
            "an end is no handoff"
        );
    }

    /// The failure a dispatch ended with (a stream has no `Debug`).
    pub(crate) fn failure(result: StreamResult) -> tonic::Status {
        match result {
            Err(status) => status,
            Ok(_) => panic!("expected the dispatch to fail"),
        }
    }

    fn three_second_bound() -> PrefillBound {
        bound_from(Instant::now(), Duration::from_secs(3))
    }

    /// A prefill side's bound of `bound` from `dispatched`.
    fn bound_from(dispatched: Instant, bound: Duration) -> PrefillBound {
        PrefillBound::of(bound, dispatched).expect("a bound within the clock's range")
    }

    /// The encode race of a dispatch test: the watch's receiver, the prefill
    /// worker and the request.
    fn encode_race(prefill: &Arc<dyn Worker>, watch: EncodeWatch) -> EncodeRace {
        EncodeRace {
            watch,
            worker: Arc::clone(prefill),
            connection: metrics_labels::CONNECTION_GRPC,
            request_id: "chatcmpl-encode-failed".to_string(),
        }
    }

    /// A watch on an encode dispatch, with the sender its failure is
    /// published on.
    fn encode_watch() -> (EncodeWatch, watch::Sender<Option<EncodeDispatchFailure>>) {
        let (failed_tx, failed_rx) = watch::channel(None);
        (failed_rx, failed_tx)
    }

    /// The encode dispatch failing `after` a while: its failure published on
    /// `failed_tx` (joined with the wait under test; nothing is spawned).
    async fn encode_fails_after(
        after: Duration,
        failed_tx: watch::Sender<Option<EncodeDispatchFailure>>,
    ) {
        tokio::time::sleep(after).await;
        let _ = failed_tx.send(Some(EncodeDispatchFailure::Transport(
            "connect to encode worker grpc://encode:30002 failed: connection refused".to_string(),
        )));
    }

    /// The request's encode dispatch fails while both sides still dispatch,
    /// no bound on either (the silence rule off): the prefill side is given
    /// up on the moment the failure is known, the decode dispatch comes
    /// back as its partner, and the attempt answers a 502 under its own
    /// code that the retry layer does not replay (the plan's encode jobs
    /// are spent), names no failed side and carries neither the encode
    /// worker's address nor the failure's words.
    #[tokio::test(start_paused = true)]
    async fn a_pd_dispatch_whose_encode_dispatch_failed_is_given_up_on_at_once() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let (failed_tx, failed_rx) = watch::channel(None);
        let started = tokio::time::Instant::now();
        let (outcome, ()) = tokio::join!(
            dispatch_pd_sides(
                never_answers(),
                never_answers(),
                None,
                Some(encode_race(&prefill, failed_rx)),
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
        // The failure's words name the worker as registered: the log has
        // them (the verdict's WARN), the client body does not.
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

    /// The prefill side answered its dispatch first (a servicer that returns
    /// on submission) and the decode side still dispatches (one that holds
    /// its headers until the KV arrives): the encode's failure still ends
    /// the dispatch, the answered prefill stream dropped, the decode
    /// dispatch handed back as the partner.
    #[tokio::test(start_paused = true)]
    async fn an_encode_dispatch_failure_after_the_prefill_answered_still_ends_the_dispatch() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let (failed_tx, failed_rx) = watch::channel(None);
        let answered: SideDispatch =
            Box::pin(async { Ok(ProtoStream::Fanout(FanoutStream::new(Vec::new()))) });
        let started = tokio::time::Instant::now();
        let (outcome, ()) = tokio::join!(
            dispatch_pd_sides(
                answered,
                never_answers(),
                Some(&prefill),
                Some(encode_race(&prefill, failed_rx)),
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

    /// The decode side answered first and the prefill still dispatches: the
    /// encode's failure ends the dispatch with both verdicts in, the
    /// prefill's being the encode verdict and the decode's answer kept for
    /// its deferred abort.
    #[tokio::test(start_paused = true)]
    async fn an_encode_dispatch_failure_after_the_decode_answered_ends_the_dispatch_with_both_in() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let (failed_tx, failed_rx) = watch::channel(None);
        let answered: SideDispatch =
            Box::pin(async { Ok(ProtoStream::Fanout(FanoutStream::new(Vec::new()))) });
        let (outcome, ()) = tokio::join!(
            dispatch_pd_sides(
                never_answers(),
                answered,
                None,
                Some(encode_race(&prefill, failed_rx)),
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

    /// One refused send is published while a sibling send is still in
    /// flight: the supervisor reads the outcomes as they land, not after
    /// the last one.
    #[tokio::test(start_paused = true)]
    async fn the_first_failed_encode_send_is_published_while_a_sibling_is_still_pending() {
        let (failed_tx, mut failed_rx) = watch::channel(None);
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
                encode_dispatch_failed(Some(&mut failed_rx))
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

    /// An encode dispatch that was taken (the supervisor goes without a
    /// failure) changes nothing: the side is judged by its bound as before.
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

    /// A prefill dispatch whose request's encode dispatch failed is retired
    /// by the caller ([`dispatch_pd_sides`]) and awaited off the request
    /// path as it is: past its bound it is not judged silent, so the
    /// embedding that is not coming charges its worker neither the timeout
    /// error nor the warning.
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
        // Without a bound the retired call lets go of the watch the same way.
        let mut unbound = Box::pin(dispatch_prefill_within(
            PrefillWait {
                bound: None,
                encode: Some(supervisor.subscribe()),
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

    /// The decode side fails to start while the prefill side still
    /// dispatches behind its request's encode watch: the prefill side is
    /// dropped, not retired. Its call is cancelled, its worker is neither
    /// sampled nor counted for it, and the request's encode sends end once
    /// the request lets go of the watch. With no encode stage the prefill
    /// side is retired as before.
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
                // The prefill request carries its encode rooms.
                let request = ProtoGenerateRequest::TokenSpeed(Box::new(ts::GenerateRequest {
                    request_id: "chatcmpl-decode-failed-first".to_string(),
                    encode_bootstrap_info: Some(ts::EncodeBootstrapInfo {
                        items: vec![ts::EncodeItemBootstrapInfo::default()],
                    }),
                    ..Default::default()
                }));
                let sides = PdSides::of(&workers, &ledger, &request, false);
                // The request's encode dispatch: one send in flight.
                let (watch, supervisor) = encode_watch();
                let (send, mut send_ended) = oneshot::channel::<()>();
                let mut supervised = Box::pin(supervise_encode_sends(
                    Box::pin(futures::stream::once(async move {
                        let _send = send;
                        std::future::pending().await
                    })),
                    supervisor.clone(),
                ));
                // The prefill call: it fails late for whoever still awaits it.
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

                // The request is over.
                drop(watch);
                tokio::time::timeout(Duration::from_secs(5), supervised)
                    .await
                    .expect("the supervisor ends with the request");
                assert_eq!(
                    send_ended.try_recv(),
                    Err(oneshot::error::TryRecvError::Closed),
                    "the send in flight is dropped with the supervisor"
                );

                // A request with no encode stage keeps the retirement.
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

    /// The encode verdict is its own kind: neither a prefill nor a decode
    /// silence, so no silence accounting applies to it, and its client
    /// answer is a final 502 under its own code. Its breaker accounting is
    /// `the_encode_verdict_charges_neither_sides_breaker`.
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

    /// The first-response phase races the watch too, ahead of the stream:
    /// a failure already reported ends the wait at the first poll with the
    /// `first_response` phase named, before the stream is read. (No engine
    /// stream can be held open in a unit test without its transport, so the
    /// stream here would end at once; the timing of the race is the
    /// dispatch test's and the bed's.)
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

    /// With the rule off there is no bound, and still a prefill side behind
    /// an encode worker does not wait for an embedding that is not coming:
    /// its first response is awaited beside the watch alone, and a failure
    /// reported on it ends the wait with the `first_response` phase named.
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

    /// With the rule off and no encode worker (plain PD) nothing is pulled
    /// ahead: the side counts as answered without its stream being read.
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

    /// A replay gets `None` (the first attempt took the plan) and races the
    /// watch the first attempt left on the context: an encode send that
    /// fails after the first attempt returned ends the replay's wait as it
    /// would have the first attempt's.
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

    /// Build a typed client media fault status from an encoder worker.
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

    /// Typed client/media gRPC statuses returned by a managed encoder worker are
    /// surfaced with their own HTTP status and error code (non-retryable, uncharged
    /// to P/D), while genuine encoder internal/unavailable/transport failures stay
    /// 502 `encode_dispatch_failed`.
    #[tokio::test]
    async fn encoder_client_media_verdicts_preserve_status_while_infra_stays_502() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));

        // 1. Client media fault -> 400 with the media error code.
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

        // 2. Transient media origin fault -> 502 with `media_fetch_failed` and
        // clean remote-host message (never `encode_dispatch_failed` or internal URL).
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

        // 3. Plain INVALID_ARGUMENT (e.g. item count/budget validation) -> 400.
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

        // 4. Genuine encoder server/infra error -> 502 `encode_dispatch_failed`.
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

    /// When Prefill fails first with a cascading abort (e.g. 500 from encoder
    /// `notify_forget`), the grace window lets the encoder's in-flight typed
    /// client/media error win deterministically instead of surfacing a 500.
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

    /// When Decode fails locally with `P layout export failed` (either before or
    /// after Prefill opened stream headers), the grace window lets the encoder's
    /// typed media fault win so neither Decode nor Prefill surfaces a spurious 502/500.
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

    /// When Prefill fails on its own after the encoder supervisor already
    /// finished cleanly, the grace helper returns immediately without waiting
    /// out `ENCODE_FAILURE_GRACE`.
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

    /// When Prefill's first stream item is `FirstItem::Failure` while the
    /// encoder's typed client/media fault is arriving, `first_prefill_response_within`
    /// surfaces the encoder's verdict (with or without a silence bound) rather than
    /// leaving Prefill's cascading 500.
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

    /// A text-only EPD request has no encode dispatch to watch, on its first
    /// attempt or a replay: both are judged by their bounds as before.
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
            )
            .await
            .expect("nothing to encode");
            assert!(cleanups.is_none());
            assert!(deadline.is_none());
            assert!(carried.is_none());
        }
    }

    #[test]
    fn pd_fanout_splits_prepared_epd_samples_with_unique_rooms_and_rids() {
        use std::collections::HashSet;

        use prost::Message as _;
        use smg_grpc_client::sglang_managed::{proto as managed_proto, LAYOUT, VERSION};
        use smg_worker::pd::prepared_input::CAPABILITY_LABEL;

        use crate::routers::grpc::context::{EncodeWorkerAssignment, RequestContext};

        let make_worker = |role: WorkerType| -> Arc<dyn Worker> {
            let mut cap = encode::test_capability(role, 1);
            cap.bootstrap_host = "10.0.0.8".into();
            cap.bootstrap_port = 8998;
            cap.receive_endpoint = "10.0.0.9:5000".into();
            cap.ready = true;
            let url = format!("grpc://{}:30000", cap.role);
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .runtime_type(RuntimeType::Sglang)
                    .connection_mode(ConnectionMode::Grpc)
                    .worker_type(role)
                    .label(CAPABILITY_LABEL, serde_json::to_string(&cap).unwrap())
                    .build(),
            )
        };
        let workers = WorkerSelection::Disaggregated {
            encode_assignments: Some(vec![EncodeWorkerAssignment {
                item_index: 0,
                worker: make_worker(WorkerType::Encode),
            }]),
            prefill: make_worker(WorkerType::Prefill),
            decode: make_worker(WorkerType::Decode).into(),
            runtime_type: RuntimeType::Sglang,
        };
        let req = Arc::new(
            serde_json::from_value(serde_json::json!({
                "model": "qwen3-vl",
                "n": 3,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
                ]}]
            }))
            .unwrap(),
        );
        let ctx = RequestContext::for_chat(req, None, "qwen3-vl".into(), encode::test_components());
        let prepared = encode::plan_prepared_input(&ctx).unwrap().unwrap();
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
    /// Prepared encode observers must terminate after their final request owner disappears.
    async fn prepared_encode_observers_end_when_the_last_request_watch_leaves() {
        let (owner, mut released) = oneshot::channel::<()>();
        let watch = launch_prepared_encode(async move {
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

    /// The encode verdict charges neither side's breaker: the prefill worker
    /// never got to answer and its decode partner waited for a handoff that
    /// could not come. The verdict's 400 would count as a breaker success if
    /// it were sampled, so each breaker starts one failure short of opening:
    /// a sampled success would reset that streak, and the one failure after
    /// the recorders would not open it.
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

    /// A prefill call that has returned no stream by its bound is given up on
    /// at the bound, not at the request's timeout: the verdict names the
    /// silence, and the attempt answers a 504 under its own code that the
    /// retry layer may take to another prefill worker, this one excluded.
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

    /// The first media prompt of a fresh deployment (95 tokens) dispatched to
    /// a prefill worker that has answered nothing, with the encoder's first
    /// forward in front of its answer: the side as `dispatch_prefill_within`
    /// drives it under `bound`, answering as `side` does (the stubs answer
    /// with a failure of their own, which passes through as a late side's
    /// does, or never).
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

    /// The first media request of a fresh encode-prefill-decode deployment:
    /// the prefill side's first response waits on the encoder's first
    /// forward and the transfer before the prefill worker's own, and its
    /// worker has answered nothing. A plain side's bound (a request that
    /// carries no encode rooms) gives it up at the threshold while the
    /// encoder still runs.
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

    /// The same first media request behind an encode worker: the side's
    /// bound is the cold-shape grace, so the answer that comes at 3.5 s
    /// passes through, and a stalled decode partner is still judged by a
    /// decode side's bound.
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

    /// A first media request behind an encode worker whose prefill side
    /// never answers is still given up on, at the grace and not later, with
    /// the verdict naming the window it was judged against.
    #[tokio::test(start_paused = true)]
    async fn a_first_prefill_dispatch_behind_an_encode_worker_that_never_answers_is_given_up_on_at_the_grace(
    ) {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        let started = tokio::time::Instant::now();
        let behind =
            PrefillBound::behind_encode(&prefill, 95, Instant::now()).expect("the rule is on");
        let status = failure(first_media_prompt(&prefill, behind, never_answers()).await);
        assert!(is_prefill_silence(&status), "{status:?}");
        assert!(
            status
                .message()
                .contains("never answered (a 120.0s window)"),
            "the verdict names the grace it was judged against: {status:?}"
        );
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_secs(120) && elapsed < Duration::from_secs(121),
            "given up on at the grace, not later: {elapsed:?}"
        );
        // The grace is spent: a run released without an answer leaves its
        // silence on the worker's book, and the next side reads the
        // threshold. The side given up on above still holds its prompt (its
        // stream never ends here; the late failure would release it), so the
        // test releases it, then banks a run the grace long, stamped forward
        // (the gateway clock is young in a test).
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_ended(95, true, None);
        let t0 = liveness::now_ms().max(1);
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_started_at(95, true, t0);
        prefill
            .runtime_state()
            .unwrap()
            .note_prefill_ended_at(95, true, None, t0 + 120_000);
        let spent =
            PrefillBound::behind_encode(&prefill, 95, Instant::now()).expect("the rule is on");
        assert_eq!(
            spent.bound,
            Duration::from_secs(3),
            "the grace spent: the threshold until the worker answers"
        );
    }

    /// A prefill that answers, or fails on its own, within its bound passes
    /// through as it is; an engine's own deadline is not the verdict; without
    /// a bound the call is awaited as before.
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

    /// A prefill stream that answers (here: ends) within its bound is left
    /// for its reader as it was, and what came is named: the end is not a
    /// response the breaker would sample a success for.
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

    /// A prefill call past its bound waits on while its worker answers other
    /// sides: the verdict is on the worker, not the side. The worker answers
    /// another side half a second in, so the call is given up on a bound
    /// after that answer, not at its own bound. (Real time: the worker's
    /// stamps are on the gateway clock, which a paused runtime does not
    /// move.)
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

    /// A side's bound is read at its dispatch. The longest prompt yet landing
    /// on the worker behind it blocks the engine for the side too while it
    /// builds, so the side is not given up on at its own bound: it waits out
    /// the cold-shape grace a bound at a time, and once the shape is shown
    /// (the longer prompt's first token) it is judged by the worker's
    /// answers as before, a bound after that answer. (Real time, as above.)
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

    /// A worker that answered its last prompt and then sat idle, longer
    /// than the backlog of its next run takes, gets that run: two 10k
    /// prompts (two seconds at the cold prior), no longer than it has
    /// answered (no cold shape). The first side was dispatched to an empty
    /// book, so its bound is short, and the engine need not answer it first.
    /// The idle spell is no silence: the run has gone unanswered for one
    /// second at the side's bound, short of its backlog's two, so the side
    /// waits on and its call lands (here with a failure of its own, which
    /// passes through) instead of the silence verdict at its bound. Counted
    /// from the answer before the idle spell, the worker would have been
    /// silent past both. (Real time, as above.)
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

    /// A burst on a worker that has answered nothing yet (a gateway that
    /// just started, or a fresh worker): its run waits for its first answer
    /// from the burst, and the side waits on while the burst has the time
    /// it needs. (Real time, as above.)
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

    /// A frozen worker is still given up on: with 20k prompt tokens pending
    /// (two seconds at the cold prior) and nothing ever answered, a side
    /// bounded at one second waits until the run has gone unanswered for the
    /// time that backlog takes, and no longer: prompts that go on arriving
    /// once the backlog was read at the side's bound do not extend it.
    /// (Real time, as above.)
    #[tokio::test]
    async fn a_prefill_dispatch_on_a_frozen_worker_is_given_up_on_once_its_backlog_had_its_time() {
        let workers = tokenspeed_pair();
        let prefill = Arc::clone(workers.prefill_worker().expect("a pair"));
        // Taken before the run's first prompt is booked: the rule counts
        // its window on the worker's clock, in whole milliseconds from
        // that booking, so real time since here reads up to a millisecond
        // short of the window when the verdict is given.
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
        // The run's silence as the rule read it, on the worker's clock;
        // real time since before the first booking bounds the verdict from
        // below, a millisecond of the worker's clock allowed, and from
        // above.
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

    /// A worker that was answering, then froze in the middle of a run while
    /// prompts go on arriving faster than it ever prefilled: its run has
    /// answered, so the side is judged by the worker's latest answer alone,
    /// and given up on a bound after it whatever the backlog, as before the
    /// run's first answer was allowed for. (Real time, as above.)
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

    /// The same freeze at the start of a run (the answer that emptied the
    /// worker's book was its last), prompts arriving at 40k tokens/s on a
    /// worker that prefilled 18k/s: the run has not answered, so the side
    /// waits for the backlog the worker held at its bound, read once, and
    /// is given up on then; the backlog that keeps growing does not extend
    /// the wait. (Real time, as above.)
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

    /// Parallel shape: the decode partner stalls mid-stream, so the prefill
    /// worker answers nothing while its prompts pile up, here at the start
    /// of a run. Once the worker has answered nothing within the side's
    /// bound, the stalled decode takes the verdict at once (504
    /// `decode_worker_silent`), as it did, instead of waiting out the
    /// growing backlog. (Real time, as above.)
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

    /// The partner is judged by a decode side's bound for the prompt, which
    /// counts its prefill time once, not by the prefill side's, which counts
    /// it twice (see `PrefillBound`): past the prefill side's bound, a
    /// decode quiet for the one and not the other takes the verdict. (Real
    /// time, as above.)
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

    /// On the parallel shape a prefill side's first response waits for the
    /// decode side, so a decode worker that stopped producing mid-stream
    /// makes the prefill look silent. At the prefill's exhausted reprieve
    /// the decode partner is read: holding a stream it had been producing
    /// for and quiet for the bound, it takes the verdict (504
    /// `decode_worker_silent`, the retry window closing on the decode
    /// worker, one `timeout` on the decode's worker-error family and none on
    /// the prefill's); a decode still producing, or one with no open
    /// producing stream, leaves the verdict on the prefill as before. (Real
    /// time: the workers' clocks are the gateway's.)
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

                // The decode holds a stream it had been producing for, and
                // has produced nothing since: stalled mid-stream.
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

                // The same decode still producing while the prefill side
                // waits: the prefill's verdict, as before. (The producer runs
                // beside the dispatch and ends with it.)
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

                // The decode's producing stream ended (quiet since, but with
                // nothing in flight it had shown output on): the prefill's
                // verdict.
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

    /// When the decode's call returned its stream before the prefill's
    /// dispatch ended with a verdict, both sides answered and the dispatch's
    /// samples are taken together: a decode verdict is the decode worker's
    /// breaker failure and no success for its dispatch, the prefill
    /// untouched; a prefill verdict stays the prefill's, with the decode's
    /// dispatch sampled as before.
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

    /// Admission and the load guards read the same count, so a batched plan
    /// claims one room per prompt instead of walking past a gate that only
    /// asked about one.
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

    /// A pair's dispatch holds something for its decode where Grand Central
    /// placed the pair and the dispatch may refuse the request, or wait for
    /// the prefill, ahead of the decode's send: one request and a batch of
    /// the sequential shape, and of a runtime with no pair protocol. A pair
    /// the classic policies picked is owed nothing there, so its dispatch
    /// holds nothing and makes the guard it made with no engine. The
    /// parallel shape holds nothing for either.
    #[test]
    fn a_sequential_dispatch_holds_nothing_for_a_classic_pairs_decode() {
        use crate::{
            config::types::PolicyConfig,
            policies::PolicyRegistry,
            routers::common::placement::{
                select_pair,
                tests::{hearing_pairs_on, one_pair, pairs_of, MODEL},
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

        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        assert!(!decode_guard_is_made_ahead(
            &plan,
            &selected(&classic, RuntimeType::Vllm)
        ));

        let by_engine = PolicyRegistry::new(PolicyConfig::RoundRobin);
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

        // A batch over the engine's pair, under the runtime that sends one
        // request's sides one behind the other.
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
            &selected(&classic, RuntimeType::Vllm)
        ));
    }

    /// A batch's ask reads the selection and every sub-request: a batch
    /// whose second sub-request alone the sequential plan refuses is
    /// refused by that sub-request's code, and a selection that is no
    /// pair's is the pipeline's own fault.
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
        // Media references, which a decode that takes text alone cannot
        // expand: the sequential plan refuses such a request for the pair.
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
    /// Preserve vLLM reference requests when constructing the pixel-free decode request.
    fn clone_without_mm_pixels_keeps_vllm_media_refs() {
        // The clone keeps the references: an identity-only decode side falls
        // back to them when the prefill side returns no identity.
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

    /// The clone for a side whose references another side's answer replaces
    /// leaves them, and the pixels, on the original: the clone has neither,
    /// and keeps the rest of the request (its prompt ids and the batch's
    /// identity among it).
    #[test]
    fn clone_without_mm_pixels_or_media_refs_leaves_both_on_the_original() {
        let mut request = media_refs_request("pd-refs-out", 1);
        // A hashed batch, so the clone keeps its identity and the check of
        // the pixels reads that batch rather than its absence.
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

    /// Build a reference request for the PD clone and routing regression tests.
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

    /// A media_refs request under parallel PD dispatch would otherwise become
    /// n pairs, each processing the media on both sides.
    #[test]
    fn media_refs_request_never_fans_out() {
        let sglang = PdProtocol::for_runtime(RuntimeType::Sglang).unwrap();
        assert_eq!(sglang.dispatch, PdDispatch::Parallel);
        assert_eq!(pd_fanout_width(&media_refs_request("fan", 3), sglang), None);
    }

    #[test]
    fn clone_without_mm_pixels_keeps_vllm_identity_and_grid_tensors() {
        // The decode side drops the pixel tensors but keeps the per-image
        // identity and the inline M-RoPE grid tensors.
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
                    // Payload-less grids and non-grid tensors are dropped.
                    ("video_grid_thw".to_string(), vllm::TensorData::default()),
                    ("aspect_ratios".to_string(), grid.clone()),
                    // Flat-classified grid keys keep their sizes tensor.
                    ("second_per_grid_ts".to_string(), grid.clone()),
                    ("ts_sizes".to_string(), grid.clone()),
                    // The Omni family's and the router's own spelling of the
                    // video timing.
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

    /// A full vLLM multimodal request: expanded token ids, pixels, grids,
    /// an extra video batch, media refs and a relayed KV handoff.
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

        // The original (prefill side) is untouched.
        let original_mm = original
            .mm_inputs
            .as_ref()
            .expect("prefill keeps mm_inputs");
        assert!(original_mm.pixel_values.is_some());
        assert!(original.media_refs.is_some());

        // The expanded placeholder-token run survives: it names the sequence
        // whose KV the decode worker pulls from prefill.
        let Some(vllm::generate_request::Input::Tokenized(tokenized)) = &decode.input else {
            panic!("decode side stays tokenized");
        };
        assert_eq!(tokenized.input_ids, vec![1, 2, 151_655, 151_655, 3]);

        // The KV handoff survives verbatim.
        assert_eq!(
            decode.kv_transfer_params_json.as_deref(),
            Some("{\"do_remote_prefill\":true}")
        );

        // Media references never reach a language-model-only decode worker.
        assert!(decode.media_refs.is_none());

        // Each batch keeps exactly its content hashes (the servicer folds
        // them into cache_salt) and modality; pixels, placeholders, grids and
        // the placeholder token id are gone.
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

        // Grids hiding in a non-primary batch (mixed-modality request) count.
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

        // Non-vLLM backends carry no connector handoff field.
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

    /// The prefill side's transfer parameters reach the decode side moved,
    /// not copied: taking them allocates nothing.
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

    /// The regular dispatch books the request on its worker before its call
    /// is polled: the gRPC servicers answer the call together with the first
    /// message, so a prefill in progress on the worker sees the prompt
    /// pending and a streaming request in the pile the whole time; the
    /// stream takes the booking over, a failed call gives it back.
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

    /// A grouped ZMQ worker: `size` engines behind one socket set, no rank.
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

    /// One attempt of a single generate request (sticky `key`) to `workers`,
    /// pinned as `execute_plan` pins it under `sticky`: the rank the request
    /// carries. The worker's connection does not say which ranks it places a
    /// pin on.
    fn attempt(
        sticky: GroupedDpSticky,
        workers: &WorkerSelection,
        key: Option<&str>,
    ) -> Option<i32> {
        attempt_on(sticky, workers, None, key)
    }

    /// [`attempt`] through a connection that places a pin on its first
    /// `pinnable_ranks` ranks.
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

    /// Under `--grouped-dp-sticky off` (the default) a sticky request to a
    /// grouped worker is left to the connector's pick.
    #[test]
    fn with_pinning_off_no_request_is_pinned() {
        let workers = grouped_worker("ipc:///tmp/unpinned.ipc", 2);
        assert_eq!(attempt(GroupedDpSticky::Off, &workers, Some("conv")), None);
    }

    /// Under hash placement a sticky key is pinned to `xxh3(key) % dp_size`,
    /// the same rank for every request of the key.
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

    /// A key whose rank the worker's connection places no pin on (on vLLM, one
    /// at or past the first index the group's engines lack) is left to the
    /// connector's pick, which takes any engine, rather than pinned where the
    /// connector may refuse it, and each such request is logged at debug; a
    /// key whose rank the connection places keeps it.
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
        // One debug line per request left to the connector, naming the
        // worker, its size and the ranks its connection places.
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

    /// A worker given no count has no `dp_size`: its ranks are the ones its
    /// connection places a pin on (on TokenSpeed, every engine of the group
    /// its engines declared at the handshake), and a sticky key is pinned to
    /// its hash rank among them. A connection with one engine has none to
    /// choose.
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

    /// Only a grouped worker is pinned: a rank-expanded worker carries its
    /// own rank (set at dispatch), a worker without a group or with one
    /// engine has none to choose, and a disaggregated pair's ranks are its
    /// protocol's.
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

    /// Only a single generate request with a sticky key is pinned: one
    /// without a key and a batch's prompts are left to the connector's pick.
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

    /// A TokenSpeed pair on the ZMQ lane: its prefill worker grouped with
    /// `prefill` engines (`None`: given no count), its decode worker with
    /// `decode`.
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

    /// The PD room a request carries: `None` on one without (not TokenSpeed,
    /// or not disaggregated).
    fn room_of(request: &ProtoGenerateRequest) -> Option<i64> {
        match request {
            ProtoGenerateRequest::TokenSpeed(request) => request
                .kv_bootstrap_info
                .as_ref()
                .map(|info| info.bootstrap_room),
            _ => None,
        }
    }

    /// One attempt of a single PD request (sticky `key`) to `workers`, its
    /// room minted as request building and a retry's re-stamp mint it, then
    /// pinned as `execute_plan` pins it under `sticky`, through a prefill
    /// connection that connected `engines` (when it says): the residue the
    /// pin returned, which the room is checked to carry, and the room.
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

    /// A grouped prefill worker of a PD pair runs a request on the engine
    /// `room % engines`: with hash placement the room carries the key's hash
    /// rank on every attempt, a fresh room each time, and with pinning off it
    /// is left as minted.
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
            // Unpinned: residues follow the random rooms (all of them seen).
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

    /// A prefill worker given no count (no `dp_size`: a gateway whose decode
    /// engines are TP, where no one `--engine-count` fits both pools) is
    /// pinned by the engines its connection connected. That count, the
    /// modulus the engine places by, also wins over a `dp_size`, which sizes
    /// the ranks only where the connection does not say; with neither, the
    /// room stays random.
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

    /// Each sample of a sticky n>1 PD request is dispatched with a room of
    /// its own, every one in the residue class of the key's prefill rank, so
    /// all the samples prefill on the key's engine; unpinned, the samples'
    /// rooms stay random.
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

    /// Only a single TokenSpeed PD request with a sticky key to a grouped
    /// prefill worker has its room pinned: a dp-aware prefill worker's room
    /// carries the worker's own rank already, a prefill worker of one engine
    /// has none to choose, and a batched, an EPD or another runtime's request
    /// keeps the room it was minted.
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

    /// The batch's one breaker sample is the worst answer by the worker's own
    /// reading, whatever the answers' order: a failure the worker charges over
    /// its capacity pushback over the request's own fault over a success; an
    /// answer that says nothing about the worker (a media fault) is not in
    /// the running, so a success beside it is credited; an operator's
    /// capacity set moves a status out of the failure rank.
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

    /// Whether `response` bears the end its dispatch owes Grand Central
    /// ([`UntoldEnd`]). For the pipeline's cases: the mark is this file's
    /// own, and no answer leaves the stage with it.
    pub(crate) fn bears_untold_end(response: &Response) -> bool {
        response.extensions().get::<UntoldEnd>().is_some()
    }

    /// What the stage of a hearing engine heard of one request.
    fn heard_of(heard: &Heard) -> Vec<String> {
        heard.lock().expect("the stage heard").clone()
    }

    /// The plan's one telling behind a failed dispatch. The answer bears
    /// the end its dispatch owes: the plan takes it off the answer and tells
    /// it, with the status and with who answered as the mark says them. An
    /// answer that bears none tells nothing. A request the classic policies
    /// placed owes no end, single or pair, and its failure is not read for
    /// one.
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

    /// A pair a hearing engine placed, as its dispatch holds it. Answers what
    /// the stage hears, the selection, the prefill's load with its send said,
    /// and the attempt's guards, which hold the decode's.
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

    /// What a stage that names sides heard of each side's end, sorted.
    fn ends_of(heard: &Heard) -> Vec<String> {
        let mut ends = heard_of(heard);
        ends.retain(|word| word.starts_with("completed") || word.starts_with("released"));
        ends.sort();
        ends
    }

    /// A silence verdict is told to the side the circuit breaker charges with
    /// it, whichever name it arrives under. The prefill's own silence is told
    /// through the prefill's load, and its answer bears no end for the decode.
    /// A prefill given up on for its decode's stall arrives under the prefill's
    /// name and charges the decode. Its answer bears the decode's end, the plan
    /// tells it, and the prefill is told nothing.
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

    /// Two dispatches that both answered with a failure tell each side its own,
    /// as the circuit breaker samples each. The prefill is told through its
    /// load. The decode is told by the end the client's answer bears, which is
    /// the prefill's answer here. A prefill dispatch that ended with its
    /// request's failed encode dispatch is no sample of either side, and nobody
    /// is told. One that ended with the verdict on its decode charges the
    /// decode once, with the verdict. The case takes the steps the dispatch
    /// takes with two failures in hand.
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

    /// A batch the classic policies placed is handed the empty handle, and
    /// its streams are left as they are: none takes the layer.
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

    /// A batch's streams tell one end, its one placement's. The first
    /// failure one of them meets stands against a sibling's good end behind
    /// it: a streaming reader waits on its flush behind a failure, and a
    /// sibling may reach its end meanwhile. The worker's 200 is told once
    /// every stream ended well, so a batch whose client left one of them
    /// unread is told by nobody.
    #[tokio::test]
    async fn a_batchs_streams_tell_one_end_and_its_first_failure_stands() {
        // Each stream's gRPC status (13: the engine's own report), the
        // streams read to their end, in that order, and the end heard.
        let orders: [([&'static str; 2], &[usize], &str); 4] = [
            (["13", "0"], &[0, 1], "completed ServerError 500"),
            (
                ["0", "13"],
                &[0, 1],
                "completed ServerError 500 in 1 out 12",
            ),
            (["0", "0"], &[0, 1], "completed Ok 200 in 2 out 24"),
            (["0", "0"], &[1], "completed Cancelled"),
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

    /// A batch's stream may hold its end before its layer is put: a decode
    /// sent behind its prefill is waited for, and may end with nothing on
    /// it. The layer meets that end where it is put. Every reader has its
    /// share by then, so that end is no good end of the batch, and a
    /// sibling that fails behind it is told.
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
            ["issued", "dispatched Single", "completed ServerError 500"]
        );
    }

    /// A sequential PD batch anchors its shared outcome's TTFT at the batch's
    /// dispatch while each sub-request keeps its own per-RPC `decode_sent`.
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

        use crate::{
            config::types::PolicyConfig,
            policies::PolicyRegistry,
            routers::{
                common::{
                    placement::{
                        hold::placed_or_limited, tests::engine_on, PlacementInputs, RequestEnd,
                        Stated,
                    },
                    snapshot::WorkerRegistry,
                },
                grpc::{backend_client::BackendClient, client::GrpcClient},
            },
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
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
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
        let workers = WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill: Arc::clone(&prefill),
            decode: side("grpc://d:1", WorkerType::Decode).into(),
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

    /// A behind-prefill sequential PD batch placed by Grand Central anchors shared TTFT
    /// at or after `batch_decode_sent` (so `ttft_micros <= duration_micros`) and before
    /// each prompt's per-RPC `decode_sent` (covering the prefill delay).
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

        use crate::{
            config::types::PolicyConfig,
            policies::PolicyRegistry,
            routers::{
                common::{
                    pair_index::PdWire,
                    placement::{
                        select_pair, tests::engine_on, PipelinePin, PlacementInputs, Stated,
                        WireConstraint,
                    },
                    prefill_admission::hold_unbounded,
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
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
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
        // Simulate plan dispatch taken ahead of `batch_decode_sent`.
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

    /// A failed embedding owes Grand Central the breaker's one sample,
    /// and for who answered the word of its first failure, the one the
    /// client's answer is made of. Where a request's inputs fail in
    /// different ways and the first failure is not the sample's, the class
    /// told is the first failure's: a failed connection's 502 reads as the
    /// server's error behind an input the worker refused itself. A sample
    /// of 200 or none owes nothing.
    #[test]
    fn a_failed_embedding_owes_its_sample_and_its_first_failures_word() {
        let engine = tonic::Status::internal("the engine failed");
        assert_eq!(embed_end_owed(Some(500), &engine), Some((500, true)));
        let ended = tonic::Status::cancelled("the worker's side ended the call");
        assert_eq!(embed_end_owed(Some(502), &ended), Some((502, false)));
        // The worker refused the first input itself, and a later input's
        // connection failed: that failure is the sample.
        let refused = tonic::Status::invalid_argument("a bad input");
        assert_eq!(embed_end_owed(Some(502), &refused), Some((502, true)));
        assert_eq!(embed_end_owed(Some(200), &refused), None);
        assert_eq!(embed_end_owed(None, &refused), None);
    }

    /// What a result in hand tells once the plan hands it the handle. An
    /// embedding's answers are all good, so the worker's 200 is told at
    /// once, behind their prompt counts summed: an embedding has no output.
    /// A classification's answers are the same message. An embedding of no
    /// answer tells nothing, as the breaker takes no sample of it.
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
        )
        .await
        else {
            panic!("non-SGLang request with PreparedInput must fail");
        };
        assert!(!is_retryable_response(&resp));
        engine.abort();
    }

    /// The layout relay of the prepared-input handoff.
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

        /// The first answer of the prefill side gives the relay the layout bytes
        /// of a control item; every other first answer is refused with its code
        /// and words, and the side's own error passes as it is.
        #[tokio::test]
        async fn relay_takes_the_layout_of_a_control_item_and_refuses_the_rest() {
            type First = Option<Result<ProtoGenerateResponse, Status>>;
            fn soon() -> tokio::time::Instant {
                tokio::time::Instant::now() + Duration::from_secs(5)
            }
            fn item(response: sglang_proto::GenerateResponse) -> ProtoGenerateResponse {
                ProtoGenerateResponse::Sglang(Box::new(response))
            }
            async fn refused(first: First) -> (tonic::Code, String) {
                let (tx, _rx) = oneshot::channel();
                let status = relay_prefill_layout(soon(), std::future::ready(first), tx)
                    .await
                    .unwrap_err();
                (status.code(), status.message().to_owned())
            }
            let layout = sglang_proto::GenerateResponse {
                prepared_input: vec![7, 8, 9],
                ..Default::default()
            };

            let (tx, rx) = oneshot::channel();
            relay_prefill_layout(
                soon(),
                std::future::ready(Some(Ok(item(layout.clone())))),
                tx,
            )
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

            let (tx, _rx) = oneshot::channel();
            let late = relay_prefill_layout(
                tokio::time::Instant::now(),
                std::future::pending::<First>(),
                tx,
            )
            .await
            .unwrap_err();
            assert_eq!(
                (late.code(), late.message()),
                (tonic::Code::DeadlineExceeded, "prepared layout expired")
            );
        }

        /// A decode request that carries the control of one prepared attempt
        /// whose time left reads `timeout_ms`.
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

        /// The decode side takes the layout the prefill side exported and a
        /// fresh time left; a layout over the size bound, a prefill side that
        /// left, a wait past the deadline and a control that does not parse are
        /// each refused with their code and words.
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
