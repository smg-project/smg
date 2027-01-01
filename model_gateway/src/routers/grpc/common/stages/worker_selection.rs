//! Worker selection stage: Select appropriate worker(s) based on routing mode

use std::{
    borrow::Cow,
    future::Future,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use axum::{
    http::{header::RETRY_AFTER, HeaderMap, HeaderValue},
    response::Response,
};
use futures::{future::Either, FutureExt};
use openai_protocol::common::CachePartition;
use parking_lot::Mutex;
use smg_grand_central::{
    engine::{Demands, EncodeItems, Identity, InProcess, MediaCounts, References, UnmetDemand},
    store,
};
use smg_worker::{
    health::overload::{BRANCH_ALL_OVERLOADED_FALLBACK, STAGE_SELECTION},
    identity::{
        basic::{ConnectionMode, RuntimeType, Worker, WorkerLoadGuard, WorkerType},
        sampling_defaults::DEFAULT_SAMPLING_PARAMS_LABEL,
    },
    pd::{encode, prepared_input},
    runtime::RoutingState,
};
use tracing::{debug, error, warn};

use super::{
    cache_partition::{self, CachePartitionDemand},
    context_length::{context_window_refused, output_budget, pair_context_length},
    helpers,
    pd_protocol::{EncodeHandoff, PdProtocol},
    ContextRequirements,
};
#[cfg(test)]
use crate::observability::log_throttle::KeyedLogThrottle;
use crate::{
    engine_host::hash_ring::HashRing,
    middleware::{tenant_resolution::AcceptedAt, SHED_RETRY_AFTER_SECS},
    observability::{
        metrics::{metrics_labels, Metrics},
        selection_tag,
    },
    policies::{
        policy_reads_hash_ring, with_prefill_image_prefix, LoadBalancingPolicy, PolicyRegistry,
        SelectWorkerInfo, Side,
    },
    routers::{
        common::{
            attempt_ledger::AttemptLedger,
            cache_namespace::{CacheNamespace, PrefillImagePrefix},
            kv_transfer::is_moriio_worker,
            overload,
            pair_index::{PdPairIndex, PdWire},
            pd_admission::{self, PdAdmissionGuard, Tried},
            place_request::seeds,
            placement::{
                self, CandidateFilter, EngineMiss, OneDecodeRoom, PairFailure, PipelinePin, Placed,
                PlacementFailure, PlacementInputs, RefusalSite, WorkerRole,
            },
            prefill_admission::{
                acquire_prefill, PrefillAcquireError, PrefillAdmission, PrefillAdmissionRejection,
                PrefillCandidateError, PrefillSelectionContext,
            },
            prefill_load::PrefillAhead,
            retry::mark_non_retryable,
            snapshot::{ModelWorkerSnapshot, RoutingPool, WorkerRegistry, WorkerRegistryExt},
        },
        error,
        grpc::{
            backend_client::{connected_backend_client, BackendClient},
            context::{
                stage_output, DispatchContext, EncodeOutputs, EncodeWorkerAssignment,
                ExecutionPlan, PreparationOutput, RequestContext, RequestInput, RequestType,
                RoutingSnapshot, WireConstraint, WorkerSelection,
            },
            multimodal::{self, pipeline_admits},
            proto_wrapper::ProtoGenerateRequest,
        },
        http::router::take_paid_admission,
        inference_pool::{
            backend_tls_unsupported, pool_unavailable, pool_unsupported_mode, scope_of_meta,
            InferencePoolScope,
        },
        prefill_queue_full, prefill_queue_timeout,
    },
};

#[cfg(any(test, feature = "test-util"))]
type PdWorkerPair = (Arc<dyn Worker>, Arc<dyn Worker>, RuntimeType);

type PlacedPdPair = (Placed, Placed, RuntimeType);

type AdmittedPdPair = (Arc<dyn Worker>, Placed, RuntimeType);

#[cfg(test)]
const ACCEPTS_MEDIA_REFS: CandidateFilter<'static> = &accepts_media_refs;

/// Why an EPD selection produced nothing: a full Prefill pool, unsupported
/// media references, or a failure judged per role afterwards by
/// [`WorkerSelectionStage::selection_failure`].
enum EpdSelectionFailure {
    Unavailable,
    Placement(Box<PairFailure>),
    EcIncompatible,
    DecodeVisionUnsupported,
    EncodeNotSupported,
    EncodeVisionUnsupported,
    HintsNotApplied,
    DetailNotApplied,
    CachePartitionUnsupported(CachePartitionDemand),
}

impl PrefillCandidateError for EpdSelectionFailure {
    fn is_at_capacity(&self) -> bool {
        matches!(self, Self::Placement(failure) if failure.is_at_capacity())
    }
}

#[derive(Debug)]
enum PdSelectionFailure {
    Placement(Box<PairFailure>),
    NoVisionCapablePrefill,
    /// No pair gives the request's cache partition fields to its engines.
    CachePartitionUnsupported(CachePartitionDemand),
    Context(Box<Response>),
}

impl From<Box<PairFailure>> for PdSelectionFailure {
    fn from(failure: Box<PairFailure>) -> Self {
        Self::Placement(failure)
    }
}

impl PrefillCandidateError for PdSelectionFailure {
    fn is_at_capacity(&self) -> bool {
        matches!(self, Self::Placement(failure) if failure.is_at_capacity())
    }
}

#[cfg(any(test, feature = "test-util"))]
type EncodePrefillDecodeWorkerSelection = (
    Vec<EncodeWorkerAssignment>,
    Arc<dyn Worker>,
    Arc<dyn Worker>,
    RuntimeType,
);

type PlacedEpdSelection = (Vec<EncodeWorkerAssignment>, Placed, Placed, RuntimeType);

type AskedAgain<'a> =
    &'a dyn for<'f> Fn(CandidateFilter<'f>) -> Result<PlacedEpdSelection, Box<PairFailure>>;

type AdmittedEpdSelection = (
    Vec<EncodeWorkerAssignment>,
    Arc<dyn Worker>,
    Placed,
    RuntimeType,
);

/// Client-visible, gateway-owned code for a request refused at worker selection because it
/// waited longer than the queue timeout inside the gateway.
pub(crate) const SELECTION_QUEUE_TIMEOUT_ERROR_CODE: &str = "selection_queue_timeout";

#[derive(Clone, Copy, Default)]
struct EncodeStated<'a> {
    retained: Option<[&'a Arc<dyn Worker>; 2]>,
    stated: placement::Stated,
    media: MediaCounts,
}

#[derive(Default)]
struct EncodeKeys<'a> {
    texts: Vec<String>,
    keys: Vec<Identity<'a>>,
    one: Option<String>,
}

pub(crate) struct WorkerSelectionStage {
    worker_registry: Arc<WorkerRegistry>,
    policy_registry: Arc<PolicyRegistry>,
    mode: WorkerSelectionMode,
    prefill_admission: Option<Arc<PrefillAdmission>>,
    queue_timeout: Option<Duration>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorkerSelectionMode {
    Regular,
    PrefillDecode,
    EncodePrefillDecode,
}

impl WorkerSelectionStage {
    pub fn new(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
        mode: WorkerSelectionMode,
        prefill_admission: Option<Arc<PrefillAdmission>>,
    ) -> Self {
        Self {
            worker_registry,
            policy_registry,
            mode,
            prefill_admission,
            queue_timeout: None,
        }
    }

    pub(crate) fn reference_candidates<'a>(
        snapshot: &'a ModelWorkerSnapshot,
        pairs: &'a PdPairIndex,
        shed: bool,
    ) -> impl Fn(bool) -> std::collections::HashSet<&'a str> + 'a {
        // A retry narrows the first pass. Reading a different set of encoder
        // vetoes on the retry can leave two viable passes with no overlap.
        let states: Vec<_> = snapshot
            .pool(RoutingPool::GrpcEncode)
            .iter()
            .map(|w| w.routing_state())
            .collect();
        move |engine| Self::candidates_for_pass(snapshot, &states, pairs, engine, shed)
    }

    fn candidates_for_pass<'a>(
        snapshot: &ModelWorkerSnapshot,
        states: &[RoutingState],
        pairs: &'a PdPairIndex,
        engine: bool,
        shed: bool,
    ) -> std::collections::HashSet<&'a str> {
        let serving = snapshot.pool(RoutingPool::GrpcEncode);
        let mut registered = Vec::new();
        let columns = engine.then(|| snapshot.encode_columns(false, false, encode_offer));
        let mut open = Vec::new();
        let mut overloaded = Vec::new();
        for (i, worker) in serving.iter().enumerate() {
            let w = worker.as_ref();
            let capable = match columns {
                Some(c) => c.facts[i].class != 0 && c.facts[i].references,
                None => {
                    accepts_media_refs(w)
                        && match PdProtocol::encode_handoff(w.metadata().spec.runtime_type) {
                            Some(EncodeHandoff::PreparedInput) => w.prepared_input().is_some(),
                            Some(EncodeHandoff::Push) => ec_role(w, "ec_producer"),
                            _ => false,
                        }
                }
            };
            if !capable || !vision_capable(w) {
                continue;
            }
            registered.push(w);
            let state = states[i];
            if state.eligible() {
                open.push(w);
            } else if !shed && state.eligible_ignoring_overload() {
                overloaded.push(w);
            }
        }
        // Resolve compatibility per worker, never inside the pair walk.
        let candidates = |encoders: &[&dyn Worker], vision: bool| {
            pairs
                .prefill
                .iter()
                .chain(pairs.decode_pool.iter())
                .filter(|worker| {
                    let w = worker.as_ref();
                    if vision && !decode_vision(w) {
                        return false;
                    }
                    if engine && w.worker_type() == &WorkerType::Decode {
                        states_runtime(w) && prepared_decode_is_served(serving, w)
                    } else {
                        encoders.iter().any(|e| encoder_feeds(*e, w))
                    }
                })
                .map(|w| w.url())
                .collect::<std::collections::HashSet<_>>()
        };
        if open.is_empty() {
            open = std::mem::take(&mut overloaded);
        }
        if open.is_empty() {
            return std::collections::HashSet::new();
        }
        let prefer_vision = pairs.decode_pool.iter().any(|d| !decode_vision(d.as_ref())) && {
            let all = candidates(&registered, true);
            pair_admitted_by(pairs, None, &|w| all.contains(w.url()))
        };
        let mut served = candidates(&open, prefer_vision);
        if !engine
            && !overloaded.is_empty()
            && !pair_admitted_by(pairs, None, &|w| {
                served.contains(w.url())
                    && (w.is_available() || overload::vetoed_by_overload_alone(w))
            })
        {
            served.extend(candidates(&overloaded, prefer_vision));
        }
        served
    }

    pub(crate) fn widest_decode_short_of(
        &self,
        model_id: &str,
        pin: Option<WireConstraint>,
        rooms_on: impl Fn(RuntimeType) -> usize,
    ) -> Option<(usize, usize)> {
        if pd_admission::is_disabled() {
            return None;
        }
        let snapshot = self.canonical_snapshot(model_id);
        let routing = snapshot.routing();
        let mode = self.policy_registry.pd_pairing_mode();
        if routing.has_http_pd_pairs(mode)
            || !routing.pool(RoutingPool::GrpcPipelineRegular).is_empty()
            || !routing.pool(RoutingPool::HttpRegular).is_empty()
        {
            return None;
        }
        match pin {
            Some(wire) => {
                let window = usize::from(
                    routing
                        .grpc_decode_window_on(mode, wire.runtime, wire.connection)?
                        .bounded()?,
                );
                let rooms = rooms_on(wire.runtime);
                (rooms > window).then_some((rooms, window))
            }
            None => {
                let mut widest: Option<(usize, usize)> = None;
                for (runtime, bound) in
                    routing.grpc_decode_windows(mode, |rt| PdProtocol::for_runtime(rt).is_some())?
                {
                    let window = usize::from(bound.bounded()?);
                    let rooms = rooms_on(runtime);
                    if rooms <= window {
                        return None;
                    }
                    if widest.is_none_or(|(n, w)| window > w || (window == w && rooms < n)) {
                        widest = Some((rooms, window));
                    }
                }
                widest
            }
        }
    }

    pub(crate) fn with_queue_timeout(mut self, timeout: Duration) -> Self {
        self.queue_timeout = (!timeout.is_zero()).then_some(timeout);
        self
    }

    /// The first selection of a request takes the stamp; a later pipeline run of the same request
    /// (same meta) finds it spent and runs unbounded.
    fn acceptance_for_selection(&self, ctx: &RequestContext) -> Option<Instant> {
        self.queue_timeout?;
        ctx.input
            .tenant_request_meta
            .as_ref()?
            .extension::<AcceptedAt>()?
            .take_for_selection()
    }

    /// The admission bound caps how many requests the gateway holds, not for how long; checked
    /// again after a wait cut at the bound, since an admission or an answer can land right at it.
    fn refuse_if_expired(&self, ctx: &RequestContext, accepted: Instant) -> Option<Response> {
        let timeout = self.queue_timeout?;
        let waited = waited_past_timeout(accepted, AcceptedAt::clock_now(), timeout)?;
        Some(Self::queue_timeout_refusal(ctx, waited, timeout))
    }

    fn queue_timeout_refusal(
        ctx: &RequestContext,
        waited: Duration,
        timeout: Duration,
    ) -> Response {
        Metrics::record_admission_rejected(metrics_labels::ADMISSION_REJECTED_SELECTION_TIMEOUT);
        debug!(
            model_id = %ctx.input.model_id,
            waited_secs = waited.as_secs_f64(),
            timeout_secs = timeout.as_secs_f64(),
            "Refused ahead of worker selection: waited longer than the queue timeout"
        );
        let mut response = error::service_unavailable(
            SELECTION_QUEUE_TIMEOUT_ERROR_CODE,
            format!(
                "The request waited {:.1} s inside the gateway before worker selection, longer \
                 than the queue timeout of {} s",
                waited.as_secs_f64(),
                timeout.as_secs()
            ),
        );
        response
            .headers_mut()
            .insert(RETRY_AFTER, HeaderValue::from(SHED_RETRY_AFTER_SECS));
        mark_non_retryable(&mut response);
        response
    }

    /// Returned as a future rather than an `async fn`: an async body keeps the slot of a moved
    /// parameter, so the large admission future would be stored twice.
    fn admit_within_budget<'a, T, F>(
        &'a self,
        ctx: &'a RequestContext,
        accepted: Option<Instant>,
        admission: F,
    ) -> impl Future<Output = Result<T, Response>> + 'a
    where
        T: 'a,
        F: Future<Output = Result<T, Response>> + 'a,
    {
        let (Some(timeout), Some(accepted)) = (self.queue_timeout, accepted) else {
            return Either::Left(admission);
        };
        let budget =
            timeout.saturating_sub(AcceptedAt::clock_now().saturating_duration_since(accepted));
        Either::Right(
            tokio::time::timeout(budget, admission).map(move |held| match held {
                Ok(result) => result,
                Err(_) => Err(Self::queue_timeout_refusal(
                    ctx,
                    AcceptedAt::clock_now().saturating_duration_since(accepted),
                    timeout,
                )),
            }),
        )
    }

    fn admit_selection_within_budget<'a, T, F>(
        &'a self,
        ctx: &'a RequestContext,
        accepted: Option<Instant>,
        admission: F,
    ) -> impl Future<Output = Result<(T, PrefillAhead), Response>> + 'a
    where
        T: 'a,
        F: Future<Output = Result<(T, PrefillAhead), Response>> + 'a,
    {
        self.admit_within_budget(ctx, accepted, admission)
            .map(move |admitted| {
                let (selected, guard) = admitted?;
                if let Some(refused) =
                    accepted.and_then(|accepted| self.refuse_if_expired(ctx, accepted))
                {
                    drop(guard);
                    return Err(refused);
                }
                Ok((selected, guard))
            })
    }
}

pub(crate) fn waited_past_timeout(
    accepted: Instant,
    now: Instant,
    timeout: Duration,
) -> Option<Duration> {
    let waited = now.saturating_duration_since(accepted);
    (waited > timeout).then_some(waited)
}

/// A ticket's time is no part of the queue bound: the acceptance stamp moves on by it.
async fn held_turn(
    turn: placement::Turning,
    accepted: Option<Instant>,
) -> Result<(placement::RequestHold, Option<Instant>), Response> {
    let held = AcceptedAt::clock_now();
    let hold = turn.await?;
    let waited = AcceptedAt::clock_now().saturating_duration_since(held);
    Ok((hold, accepted.map(|at| at + waited)))
}

fn disaggregated((prefill, decode, runtime_type): AdmittedPdPair) -> WorkerSelection {
    WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill,
        decode,
        runtime_type,
    }
}

impl WorkerSelectionStage {
    pub(crate) fn dispatch_shed(&self) -> bool {
        self.policy_registry.dispatch_shed(&self.worker_registry)
    }

    /// Names on each request of `plan` the peer that its worker, a pair's prefill, reads a cached
    /// prefix from. Only a gRPC worker streams its cache events, so no other's own share is known.
    /// A batch starts no lookup past `within`, but its first prompt always asks: a send waits for
    /// `within` and one lookup more at most.
    pub(crate) fn name_peers(
        &self,
        plan: &mut ExecutionPlan,
        workers: &WorkerSelection,
        model: &str,
        namespace: Option<CacheNamespace>,
        within: Duration,
    ) {
        let reader = workers.prefill_worker().or_else(|| workers.single());
        let Some(reader) = reader.filter(|worker| {
            worker.metadata().peer_prefix.is_some()
                && *worker.connection_mode() == ConnectionMode::Grpc
        }) else {
            return;
        };
        let Some(engine) = self.policy_registry.engine() else {
            return;
        };
        let started = Instant::now();
        for (asked, request) in plan.generate_requests_mut().enumerate() {
            if asked > 0 && started.elapsed() >= within {
                break;
            }
            let tokens = request.token_ids();
            let at = |address: &str| self.worker_registry.get_by_url(address);
            let source = engine.peer_source(reader.as_ref(), model, tokens, seeds(namespace), at);
            let Some(source) = source else {
                continue;
            };
            let held = source.tokens;
            if request.set_peer_source(Some(source)) {
                Metrics::record_peer_source(held);
            }
        }
    }

    /// Not a `PipelineStage` impl: that trait boxes the future of every call, one allocation per
    /// request.
    pub(crate) async fn execute(&self, ctx: &mut RequestContext) -> Result<(), Response> {
        self.select(ctx).await.map_err(|refusal| {
            let request_id = helpers::middleware_request_id(ctx.input.tenant_request_meta.as_ref());
            self.report_refusal(
                "WorkerSelectionStage::execute",
                request_id,
                &ctx.input.model_id,
                refusal,
            )
        })
    }
}

struct SelectionInputs<'a> {
    intermediate: Option<&'a multimodal::MultimodalIntermediate>,
    media_refs: bool,
    needs_vision: bool,
    language_model_reads_grids: bool,
    context_requirements: ContextRequirements,
    demand: PairDemands,
    text: Option<&'a str>,
    ids: &'a [u32],
    headers: Option<&'a HeaderMap>,
    rid_key: Option<String>,
    rid: Option<&'a str>,
    keep_text: bool,
    cache_namespace: Option<CacheNamespace>,
    media: MediaDemands,
    partition: CachePartitionDemand,
    wire: Option<WireConstraint>,
    model_id: &'a str,
    paid_admission: Option<Arc<str>>,
    compiled_reading: bool,
    one_decode_room: OneDecodeRoom,
}

/// Refuses every pair that a check after the pick would refuse: a refusal added to
/// `enforce_context_length`, `enforce_output_budget`, `ensure_backend_supports_modalities`,
/// `vllm_batch_dtype` or `sequential_pd_decode_form` is added here.
fn wait_admits(
    model: &str,
    req: ContextRequirements,
    mm: Option<&multimodal::MultimodalIntermediate>,
    dv: bool,
    (p, d): (&dyn Worker, &dyn Worker),
) -> bool {
    let rt = p.metadata().spec.runtime_type;
    req.admits_pair(pair_context_length(p, d, model), d.context_length(model))
        && mm.is_none_or(|m| multimodal::worker_accepts_intermediate(p, m))
        && !(rt.decode_held_to_vision() && dv && multimodal::worker_language_model_only(d))
}

fn one_decode_room(
    mode: WorkerSelectionMode,
    one_text_prompt: bool,
    (excluded, mm_inputs): (bool, bool),
    compiled_reading: bool,
    sampling_n: u32,
) -> OneDecodeRoom {
    use OneDecodeRoom as R;
    use WorkerSelectionMode as W;
    if !one_text_prompt || excluded || compiled_reading {
        return R::Never;
    }
    match (mode, mm_inputs, sampling_n) {
        (W::PrefillDecode | W::EncodePrefillDecode, false, 0 | 1) => R::Always,
        (W::PrefillDecode | W::EncodePrefillDecode, false, _) => R::Sequential,
        (W::PrefillDecode, true, _) => R::Always,
        (W::EncodePrefillDecode, true, _) => R::RendezvousEncode,
        _ => R::Never,
    }
}

fn first_one_decode_room(
    mode: WorkerSelectionMode,
    request_type: &RequestType,
    prep: &PreparationOutput,
    media: (bool, bool),
    compiled_reading: bool,
) -> OneDecodeRoom {
    let one_text_prompt = match prep {
        PreparationOutput::Chat { .. }
        | PreparationOutput::Messages { .. }
        | PreparationOutput::Generate { .. } => true,
        PreparationOutput::Completion { items, .. } => items.len() == 1,
        PreparationOutput::Transcription { .. }
        | PreparationOutput::Decisions { .. }
        | PreparationOutput::Embedding { .. } => false,
    };
    one_decode_room(
        mode,
        one_text_prompt,
        media,
        compiled_reading,
        request_type.sampling_n(),
    )
}

fn plan_one_decode_room(
    mode: WorkerSelectionMode,
    plan: &ExecutionPlan,
    refs: bool,
    prepared: bool,
    compiled: bool,
) -> OneDecodeRoom {
    use ExecutionPlan as P;
    use WorkerSelectionMode as W;
    match (mode, plan) {
        (W::PrefillDecode, P::PrefillDecode(r))
        | (W::EncodePrefillDecode, P::EncodePrefillDecode { request: r }) => one_decode_room(
            mode,
            true,
            (
                prepared || refs || r.has_vllm_media_refs(),
                r.has_mm_inputs(),
            ),
            compiled,
            r.sampling_n(),
        ),
        _ => OneDecodeRoom::Never,
    }
}

#[derive(Clone, Copy, Debug)]
struct MediaRefSelection {
    pipeline: PipelinePin,
    hints: bool,
    detail: bool,
}

impl<'a> SelectionInputs<'a> {
    fn gather(
        stage: &WorkerSelectionStage,
        input: &'a RequestInput,
        prep: &'a PreparationOutput,
        intermediate: Option<&'a multimodal::MultimodalIntermediate>,
        refs: Option<&'a multimodal::MediaPlan>,
        media_refs_selection: MediaRefSelection,
        compiled_reading: bool,
    ) -> Self {
        let MediaRefSelection {
            pipeline: media_refs_pipeline,
            hints: media_refs_hints,
            detail: media_refs_detail,
        } = media_refs_selection;
        let media_refs = refs.is_some();
        let needs_vision = multimodal::request_needs_vision(intermediate, refs);
        let context_requirements = if stage.mode == WorkerSelectionMode::EncodePrefillDecode {
            ContextRequirements::default()
        } else {
            ContextRequirements::new(prep, &input.request_type)
        };
        // Every request but these keeps `true`, the answer that keeps the refusal.
        let language_model_reads_grids = match (intermediate, refs) {
            (Some(intermediate), _) => intermediate.language_model_reads_grids(),
            (None, Some(plan))
                if stage.mode == WorkerSelectionMode::PrefillDecode
                    && input.request_type.sampling_n() <= 1 =>
            {
                plan.language_model_reads_grids()
            }
            _ => true,
        };
        let refs_stripped_decode =
            stage.refs_stripped_decode(media_refs, language_model_reads_grids);
        // The fields that the gRPC wire forwards split affinity, as on the
        // HTTP path. Names match the engine's KV-event namespace. Internal
        // LoRA IDs stay isolated too, but cannot match name-keyed events
        // without a name mapping.
        let forwarded = cache_partition::request_partition(&input.request_type);
        let partition = CachePartitionDemand::of(&forwarded);
        let demand = PairDemands::new(
            stage.prefill_side_needs_vision(needs_vision),
            stage.decode_side_needs_vision(&input.request_type, intermediate, media_refs),
        )
        .with_media_refs(media_refs, media_refs_pipeline, media_refs_hints)
        .with_media_ref_detail(media_refs_detail)
        .with_refs_stripped_decode(refs_stripped_decode)
        .with_context(context_requirements)
        .with_partition(partition);

        let text = prep.routing_text();

        let ids = prep.token_ids();

        let headers = input.headers.as_ref();
        let rid = input.request_type.rid();
        let rid_key = stage
            .policy_registry
            .derive_rid_key(rid)
            .map(str::to_string);

        let keep_text = ids.is_empty()
            || stage
                .policy_registry
                .any_policy_needs_request_text_with_tokens(headers);
        let cache_namespace = CacheNamespace::derive(&forwarded);
        let media = MediaDemands {
            media_refs,
            vision: needs_vision,
            pipeline: if media_refs {
                media_refs_pipeline
            } else {
                PipelinePin::Any
            },
            refs_stripped_decode,
            hints: media_refs && media_refs_hints,
            detail: media_refs && media_refs_detail,
        };

        let model_id = input.model_id.as_str();
        // Selected-token scoring and LoRA selection are supported only by SGLang gRPC; pin so a
        // mixed-runtime pool cannot run a LoRA request on the base model.
        let wire = input.request_type.pins_sglang().then_some(WireConstraint {
            runtime: RuntimeType::Sglang,
            connection: ConnectionMode::Grpc,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
            detail: false,
        });
        let paid_admission = input
            .tenant_request_meta
            .as_ref()
            .and_then(take_paid_admission);
        let one_decode_room = first_one_decode_room(
            stage.mode,
            &input.request_type,
            prep,
            (media_refs, intermediate.is_some()),
            compiled_reading,
        );
        Self {
            intermediate,
            media_refs,
            needs_vision,
            language_model_reads_grids,
            context_requirements,
            demand,
            text,
            ids,
            headers,
            rid_key,
            rid,
            keep_text,
            cache_namespace,
            media,
            partition,
            wire,
            model_id,
            paid_admission,
            compiled_reading,
            one_decode_room,
        }
    }

    fn tokens(&self) -> Option<&'a [u32]> {
        if self.ids.is_empty() {
            None
        } else {
            Some(self.ids)
        }
    }

    fn snapshot(
        &self,
        asked_again: impl FnOnce() -> bool,
        prefill_image_prefix: Option<PrefillImagePrefix>,
    ) -> RoutingSnapshot {
        RoutingSnapshot {
            context_requirements: self.context_requirements,
            prefill_image_prefix,
            routing_text: self
                .keep_text
                .then(|| self.text.map(str::to_string))
                .flatten(),
            rid: self
                .rid
                .filter(|_| self.rid_key.is_some() || asked_again())
                .map(str::to_string),
            cache_namespace: self.cache_namespace,
            needs_vision: self.needs_vision,
            decode_needs_vision: self.demand.decode,
            language_model_reads_grids: self.language_model_reads_grids,
            cache_partition: self.partition,
            runtime_pin: self.wire,
            compiled_reading: self.compiled_reading,
        }
    }

    fn placement<'b>(
        &'b self,
        candidate_filter: Option<CandidateFilter<'b>>,
    ) -> PlacementInputs<'b> {
        PlacementInputs {
            text: self.text,
            tokens: self.tokens(),
            headers: self.headers,
            rid_key: self.rid_key.as_deref(),
            rid: self.rid,
            cache_namespace: self.cache_namespace,
            prefill_image_prefix: None,
            candidate_filter,
            tried: &[],
            attempt: None,
            hold: None,
            asked_again: false,
            missed: None,
            paid_admission: self.paid_admission.as_ref(),
            paid_admission_kept: None,
            one_decode_room: self.one_decode_room,
            pair_wait_filter: None,
        }
    }

    fn pd_wait_admits(&self, p: &dyn Worker, d: &dyn Worker) -> bool {
        wait_admits(
            self.model_id,
            self.context_requirements,
            self.intermediate,
            self.demand.decode,
            (p, d),
        )
    }

    fn epd_wait_admits(&self, ctx: &RequestContext, p: &dyn Worker, d: &dyn Worker) -> bool {
        !matches!(
            ctx.state.encode_outputs,
            Some(EncodeOutputs::PreparedInput(_))
        ) && ctx.state.preparation.as_ref().is_some_and(|prep| {
            wait_admits(
                self.model_id,
                ContextRequirements::new(prep, &ctx.input.request_type),
                self.intermediate,
                self.demand.decode,
                (p, d),
            )
        })
    }
}

#[inline]
fn state_caller(
    policies: &PolicyRegistry,
    meta: Option<&crate::middleware::TenantRequestMeta>,
    charged: bool,
    tokens: impl FnOnce() -> usize,
) -> placement::Stated {
    let stated = placement::Stated::nothing();
    let callers = policies.callers();
    if !charged || meta.is_none() {
        return callers.states(stated, meta);
    }
    let size = || u32::try_from(tokens()).unwrap_or(u32::MAX);
    callers.states_sized(stated, meta, size)
}

impl WorkerSelectionStage {
    async fn select(&self, ctx: &mut RequestContext) -> Result<(), Response> {
        if let Some(scope) = scope_of_meta(ctx.input.tenant_request_meta.as_ref()) {
            if self.mode != WorkerSelectionMode::Regular {
                return Err(pool_unsupported_mode(format!(
                    "Disaggregated gRPC routing is not supported for InferencePool {scope}"
                )));
            }
            if scope.has_tls() {
                return Err(backend_tls_unsupported(format!(
                    "BackendTLSPolicy on InferencePool {scope} is not supported for gRPC workers"
                )));
            }
        }
        let mut accepted = self.acceptance_for_selection(ctx);
        if let Some(refused) = accepted.and_then(|accepted| self.refuse_if_expired(ctx, accepted)) {
            return Err(refused);
        }
        let prep = stage_output(
            ctx.state.preparation.as_ref(),
            "WorkerSelectionStage::execute",
        )?;
        let compiled_reading = ctx.state.reading.as_ref().is_some_and(|reading| reading.1);
        let inputs = SelectionInputs::gather(
            self,
            &ctx.input,
            prep,
            ctx.state.multimodal_intermediate.as_ref(),
            ctx.state.multimodal_refs.as_ref(),
            MediaRefSelection {
                pipeline: ctx.state.media_refs_pipeline,
                hints: ctx.state.media_refs_hints,
                detail: ctx.state.media_refs_detail,
            },
            compiled_reading,
        );
        ctx.state.sticky_key = self
            .policy_registry
            .sticky_key(inputs.headers, inputs.rid_key.as_deref())
            .map(str::to_string);
        ctx.state.routing_snapshot = Some(
            inputs.snapshot(
                || self.keeps_the_id_for_a_decode_call(),
                inputs
                    .intermediate
                    .filter(|_| {
                        self.mode == WorkerSelectionMode::PrefillDecode
                            && (self.policy_registry.engine().is_some()
                                || self.policy_registry.get_prefill_policy().name()
                                    == "cache_aware")
                    })
                    .and_then(|media| multimodal::prefill_image_prefix(inputs.ids, media)),
            ),
        );

        // Read fields straight off `inputs` rather than binding copies that stay live alongside
        // `inputs` across `.await` points.
        let (policies, input) = (&self.policy_registry, &ctx.input);
        let caller = move || {
            state_caller(
                policies,
                input.tenant_request_meta.as_ref(),
                input.rate_limit_cell.is_some(),
                || prep.total_input_token_count(),
            )
        };
        let (workers, prefill_guard) = match self.mode {
            WorkerSelectionMode::Regular => {
                let meets_partition = |worker: &dyn Worker| inputs.partition.met_by(worker);
                let admits = inputs
                    .partition
                    .any()
                    .then_some(&meets_partition as CandidateFilter<'_>);
                let own = placement::OwnPlacer(self.policy_registry.engine());
                let selected = if own.0.is_none() {
                    self.select_regular(
                        inputs.model_id,
                        inputs.context_requirements,
                        inputs.media,
                        admits,
                        scope_of_meta(ctx.input.tenant_request_meta.as_ref()),
                        inputs.text,
                        inputs.tokens(),
                        inputs.headers,
                        inputs.rid_key.as_deref(),
                        inputs.rid,
                        inputs.cache_namespace,
                        inputs.wire,
                        &[],
                        caller,
                        own,
                        None,
                        None,
                        None,
                    )
                } else {
                    let decider = own.decider(&self.policy_registry).requiring(|| {
                        inputs
                            .media
                            .demands(inputs.context_requirements, inputs.partition)
                    });
                    let mut answer = match &decider {
                        placement::Decider::Controller(asking) => {
                            let snapshot = self.canonical_snapshot(inputs.model_id);
                            let ask = asking.ask_of(
                                inputs.model_id,
                                &snapshot,
                                RoutingPool::GrpcPipelineRegular,
                                inputs.wire,
                                &inputs.placement(None),
                                caller().limited(inputs.context_requirements.output_tokens()),
                            );
                            let asked = self.admit_within_budget(ctx, accepted, ask.map(Ok));
                            let answer = asked.await?;
                            let expired = accepted.and_then(|at| self.refuse_if_expired(ctx, at));
                            if let Some(refused) = expired {
                                return Err(refused);
                            }
                            Some(answer)
                        }
                        placement::Decider::Here(_) => None,
                    };
                    let mut hold = placement::RequestHold::default();
                    loop {
                        let selected = self.select_regular(
                            inputs.model_id,
                            inputs.context_requirements,
                            inputs.media,
                            admits,
                            scope_of_meta(ctx.input.tenant_request_meta.as_ref()),
                            inputs.text,
                            inputs.tokens(),
                            inputs.headers,
                            inputs.rid_key.as_deref(),
                            inputs.rid,
                            inputs.cache_namespace,
                            inputs.wire,
                            &[],
                            caller,
                            own,
                            answer.take(),
                            Some(&hold),
                            inputs.paid_admission.as_ref(),
                        );
                        let Some(turn) = placement::turn(hold, &self.policy_registry) else {
                            break selected;
                        };
                        drop(selected);
                        let turned = Box::pin(async {
                            let (hold, accepted) = held_turn(turn, accepted).await?;
                            let placement::Decider::Controller(asking) = &decider else {
                                return Ok((hold, accepted, None));
                            };
                            let snapshot = self.canonical_snapshot(inputs.model_id);
                            let ask = asking.ask_of(
                                inputs.model_id,
                                &snapshot,
                                RoutingPool::GrpcPipelineRegular,
                                inputs.wire,
                                &PlacementInputs {
                                    hold: Some(&hold),
                                    ..inputs.placement(None)
                                },
                                caller().limited(inputs.context_requirements.output_tokens()),
                            );
                            let asked = self.admit_within_budget(ctx, accepted, ask.map(Ok));
                            let answer = asked.await?;
                            let expired = accepted.and_then(|at| self.refuse_if_expired(ctx, at));
                            if let Some(refused) = expired {
                                return Err(refused);
                            }
                            Ok((hold, accepted, Some(answer)))
                        });
                        (hold, accepted, answer) = turned.await?;
                    }
                };
                match selected {
                    Ok(w) => {
                        if let Some(pool) = scope_of_meta(ctx.input.tenant_request_meta.as_ref()) {
                            if !pool.accepts(w.worker().as_ref()) {
                                return Err(pool_unavailable(format!(
                                    "Selected worker is outside InferencePool {pool}"
                                )));
                            }
                        }
                        (WorkerSelection::Single { worker: w }, None)
                    }
                    Err(miss) => {
                        let scope = scope_of_meta(ctx.input.tenant_request_meta.as_ref());
                        if let Some(pool) = scope {
                            let snapshot = self.canonical_snapshot(inputs.model_id);
                            let counts = snapshot.routing().inference_pool(pool.key());
                            if counts.is_none_or(|counts| counts.grpc() == 0) {
                                return Err(pool_unavailable(format!(
                                    "No eligible workers in InferencePool {pool} for model '{}'",
                                    inputs.model_id
                                )));
                            }
                        }
                        return Err(self.context_selection_failure(
                            inputs.model_id,
                            inputs.wire,
                            inputs.media,
                            inputs.partition,
                            inputs.context_requirements,
                            miss,
                            scope,
                        ));
                    }
                }
            }
            WorkerSelectionMode::PrefillDecode => {
                let mut hold = placement::RequestHold::default();
                let (pair, guard) = loop {
                    let lent = self.lends_a_pair_hold().then_some(&hold);
                    let accepts_refs = |worker: &dyn Worker| inputs.media.accepts_refs(worker);
                    let wait_filter = |p: &dyn Worker, d: &dyn Worker| inputs.pd_wait_admits(p, d);
                    let placement = || PlacementInputs {
                        hold: lent,
                        pair_wait_filter: Some(&wait_filter),
                        ..inputs.placement(inputs.media_refs.then_some(&accepts_refs))
                    };
                    let admitted = self
                        .admit_selection_within_budget(
                            ctx,
                            accepted,
                            self.admit_pd_pair(
                                inputs.model_id,
                                placement,
                                ctx.state.sticky_key.as_deref(),
                                inputs.wire,
                                inputs.media,
                                inputs.demand,
                                ctx.state
                                    .routing_snapshot
                                    .as_ref()
                                    .and_then(|routing| routing.prefill_image_prefix.as_ref()),
                                &caller,
                            ),
                        )
                        .await;
                    let Some(turn) = placement::turn(hold, &self.policy_registry) else {
                        break admitted?;
                    };
                    drop(admitted);
                    (hold, accepted) = held_turn(turn, accepted).await?;
                };
                (disaggregated(pair), Some(guard))
            }
            WorkerSelectionMode::EncodePrefillDecode => {
                let hashes = if let Some(EncodeOutputs::PreparedInput(input)) =
                    ctx.state.encode_outputs.as_ref()
                {
                    Ok(Cow::Borrowed(input.hashes()))
                } else if let Some(plan) = ctx.state.multimodal_refs.as_ref() {
                    let refs = multimodal::assemble_media_refs(plan)
                        .map_err(multimodal::MmRefsError::into_response)?;
                    // Kept for request building, which sets this assembly on the wire.
                    let refs = ctx.state.assembled_media_refs.insert(refs);
                    Ok(Cow::Owned(
                        refs.items.iter().map(media_ref_routing_hash).collect(),
                    ))
                } else {
                    encode_item_hashes(inputs.intermediate).map(Cow::Owned)
                };
                let encode_item_hashes = match hashes {
                    Ok(hashes) => hashes,
                    Err(err) => {
                        error!(
                            function = "WorkerSelectionStage::execute",
                            error = %err,
                            "Failed to derive encode item routing hashes"
                        );
                        return Err(error::internal_error(
                            "encode_routing_hash_failed",
                            format!("Failed to derive encode routing hashes: {err}"),
                        ));
                    }
                };
                let mut hold = placement::RequestHold::default();
                let ((encode_assignments, prefill, decode, runtime_type), guard) = loop {
                    let request: &RequestContext = ctx;
                    let lent = self.lends_a_pair_hold().then_some(&hold);
                    let accepts_refs = |worker: &dyn Worker| inputs.media.accepts_refs(worker);
                    let wait_filter =
                        |p: &dyn Worker, d: &dyn Worker| inputs.epd_wait_admits(ctx, p, d);
                    let placement = || PlacementInputs {
                        hold: lent,
                        pair_wait_filter: Some(&wait_filter),
                        ..inputs.placement(inputs.media_refs.then_some(&accepts_refs))
                    };
                    let admitting = self.admit_selection_within_budget(
                        ctx,
                        accepted,
                        self.admit_encode_prefill_decode_workers(
                            inputs.model_id,
                            placement,
                            ctx.state.sticky_key.as_deref(),
                            &encode_item_hashes,
                            EpdDemands {
                                wire: inputs.wire,
                                encode: inputs.media,
                                decode_vision: inputs.demand.decode,
                                image_fanout: ctx.state.image_anchor.is_some(),
                                partition: inputs.partition,
                            },
                            move || EncodeStated {
                                retained: None,
                                stated: caller()
                                    .limited(output_budget(&request.input.request_type)),
                                media: multimodal::media_counts(
                                    request.state.multimodal_intermediate.as_ref(),
                                    request.state.multimodal_refs.as_ref(),
                                ),
                            },
                        ),
                    );
                    let admitted = admitting.await;
                    let Some(turn) = placement::turn(hold, &self.policy_registry) else {
                        break admitted?;
                    };
                    drop(admitted);
                    (hold, accepted) = held_turn(turn, accepted).await?;
                };
                (
                    WorkerSelection::Disaggregated {
                        encode_assignments: if encode_assignments.is_empty() {
                            None
                        } else {
                            Some(encode_assignments)
                        },
                        prefill,
                        decode,
                        runtime_type,
                    },
                    Some(guard),
                )
            }
        };
        if let Some(guard) = prefill_guard {
            ctx.state.pd_prefill_guard = Some(guard);
        }
        // Push and prepared-input encoders process media references themselves;
        // rendezvous encoders require router-processed items.
        if self.mode == WorkerSelectionMode::EncodePrefillDecode
            && inputs.media_refs
            && !matches!(
                workers.encode_handoff(),
                Some(EncodeHandoff::Push | EncodeHandoff::PreparedInput)
            )
        {
            return Err(multimodal::MmRefsError::EncodeNotSupported.into_response());
        }

        // In disaggregated mode the prefill side builds the request, so its runtime is the one that
        // must support the request's modalities.
        if let Some(intermediate) = inputs.intermediate {
            if let Err(err) = multimodal::ensure_backend_supports_modalities(
                selection_runtime(&workers),
                intermediate,
            ) {
                return Err(error::bad_request(
                    "multimodal_not_supported",
                    format!("{err}"),
                ));
            }
        }

        if let Some(plan) = ctx.state.multimodal_refs.as_ref() {
            if let Err(err) = multimodal::ensure_selection_supports_media_refs(
                &workers,
                plan,
                ctx.state.media_refs_pipeline,
                inputs.demand.refs_stripped_decode,
            ) {
                return Err(err.into_response());
            }
        }
        ensure_selection_meets_partition(&workers, inputs.partition, inputs.model_id)?;

        ctx.state.workers = Some(workers);
        Ok(())
    }
}

impl WorkerSelectionStage {
    #[cfg(test)]
    pub(crate) fn signature(&self) -> String {
        format!("WorkerSelectionStage({:?})", self.mode)
    }

    /// SGLang prepared retries keep their P/D pair and replace the refusing encoder.
    /// vLLM EC handoffs are replica-bound and cannot replay the pre-encode plan; TokenSpeed EPD
    /// re-selects only the P/D pair, as the first dispatch already launched the encode jobs.
    pub(crate) async fn reselect(
        &self,
        ctx: &mut DispatchContext,
        plan: &ExecutionPlan,
    ) -> Result<(), Response> {
        // The failed attempt's pick is never the retry's: a reselection that notes no pick of its
        // own leaves its attempt untagged.
        selection_tag::clear();
        self.reselect_workers(ctx, plan).await.map_err(|refusal| {
            self.report_refusal(
                "WorkerSelectionStage::reselect",
                ctx.request_id.as_deref(),
                &ctx.model_id,
                refusal,
            )
        })
    }

    async fn reselect_workers(
        &self,
        ctx: &mut DispatchContext,
        plan: &ExecutionPlan,
    ) -> Result<(), Response> {
        if let Some(scope) = scope_of_meta(ctx.caller.as_ref()) {
            if self.mode != WorkerSelectionMode::Regular {
                return Err(pool_unsupported_mode(format!(
                    "Disaggregated gRPC routing is not supported for InferencePool {scope}"
                )));
            }
            if scope.has_tls() {
                return Err(backend_tls_unsupported(format!(
                    "BackendTLSPolicy on InferencePool {scope} is not supported for gRPC workers"
                )));
            }
        }
        if plan.replays_replica_bound_handoff(PdProtocol::encode_handoff(ctx.wire.runtime)) {
            let mut response = error::bad_gateway(
                "ec_retry_unsupported",
                "Cannot replay a replica-bound EC handoff from the pre-encode request",
            );
            mark_non_retryable(&mut response);
            return Err(response);
        }
        let text = ctx.routing.routing_text.as_deref();
        let tokens = Some(plan.routing_token_ids()).filter(|ids| !ids.is_empty());
        let rid_key = self
            .policy_registry
            .derive_rid_key(ctx.routing.rid.as_deref());
        let cache_namespace = ctx.routing.cache_namespace;
        let headers = ctx.headers.as_ref();
        let model_id = ctx.model_id.as_str();
        let context_requirements = ctx.routing.context_requirements;
        let wire = Some(ctx.wire);
        let media_refs = ctx.wire.requires_media_refs;
        let media = retry_media(ctx).with_refs_stripped_decode(
            self.refs_stripped_decode(media_refs, ctx.routing.language_model_reads_grids),
        );
        let ledger = &ctx.ledger;
        let decided_on = ctx.constraint_decided_on;
        let partition = ctx.routing.cache_partition;
        let admits = |worker: &dyn Worker| {
            ledger.admits(worker)
                && decided_on.is_none_or(|decoding| decoding.decides_alike(worker))
                && partition.met_by(worker)
        };

        let workers = match self.mode {
            WorkerSelectionMode::Regular => {
                let (policies, caller, charged) = (
                    &self.policy_registry,
                    ctx.caller.as_ref(),
                    ctx.rate_limit_cell.is_some(),
                );
                let restated = move || {
                    state_caller(policies, caller, charged, || plan.total_input_token_count())
                };
                let own = placement::OwnPlacer(self.policy_registry.engine());
                let rid = ctx.routing.rid.as_deref();
                let decider = own.0.is_some().then(|| {
                    own.decider(&self.policy_registry)
                        .requiring(|| media.demands(context_requirements, partition))
                });
                let answer = match &decider {
                    Some(placement::Decider::Controller(asking)) => {
                        let asked = PlacementInputs {
                            text,
                            tokens,
                            headers,
                            rid_key,
                            rid,
                            cache_namespace,
                            prefill_image_prefix: None,
                            candidate_filter: None,
                            tried: &ctx.tried,
                            hold: None,
                            asked_again: false,
                            missed: None,
                            ..Default::default()
                        };
                        let snapshot = self.canonical_snapshot(model_id);
                        let ask = asking.ask_of(
                            model_id,
                            &snapshot,
                            RoutingPool::GrpcPipelineRegular,
                            wire,
                            &asked,
                            restated().limited(context_requirements.output_tokens()),
                        );
                        Some(ask.await)
                    }
                    Some(placement::Decider::Here(_)) | None => None,
                };
                let scope = scope_of_meta(ctx.caller.as_ref());
                match self.select_regular(
                    model_id,
                    context_requirements,
                    media,
                    Some(&admits),
                    scope,
                    text,
                    tokens,
                    headers,
                    rid_key,
                    rid,
                    cache_namespace,
                    wire,
                    &ctx.tried,
                    restated,
                    own,
                    answer,
                    None,
                    None,
                ) {
                    Ok(w) => {
                        if let Some(pool) = scope {
                            if !pool.accepts(w.worker().as_ref()) {
                                return Err(pool_unavailable(format!(
                                    "Selected worker is outside InferencePool {pool}"
                                )));
                            }
                        }
                        WorkerSelection::Single { worker: w }
                    }
                    Err(miss) => {
                        if let Some(pool) = scope {
                            let snapshot = self.canonical_snapshot(model_id);
                            let counts = snapshot.routing().inference_pool(pool.key());
                            if counts.is_none_or(|counts| counts.grpc() == 0) {
                                return Err(pool_unavailable(format!(
                                    "No eligible workers in InferencePool {pool} for model '{model_id}'"
                                )));
                            }
                        }
                        return Err(self.context_selection_failure(
                            model_id,
                            wire,
                            media,
                            partition,
                            context_requirements,
                            miss,
                            scope,
                        ));
                    }
                }
            }
            WorkerSelectionMode::PrefillDecode | WorkerSelectionMode::EncodePrefillDecode => {
                // A retry drops a `rid` kept only for a decode's call: its placement states none of
                // it, and neither does its decode's call, which reads this snapshot.
                let rid_key = if ctx.routing.rid.is_none() {
                    None
                } else if let Some(key) = rid_key {
                    Some(key)
                } else {
                    ctx.routing.rid = None;
                    None
                };
                let pinned = |worker: &dyn Worker| media.accepts_refs(worker) && admits(worker);
                let prepared = matches!(ctx.encode_outputs, Some(EncodeOutputs::PreparedInput(_)));
                let one_decode_room = plan_one_decode_room(
                    self.mode,
                    plan,
                    media_refs,
                    prepared,
                    ctx.routing.compiled_reading,
                );
                let kept = ctx.workers.as_ref().and_then(WorkerSelection::decode);
                let max_out = kept.map_or(ctx.pd_stated, Placed::stated).max_output_tokens;
                let out = context_requirements
                    .output_tokens()
                    .or_else(|| (max_out > 0).then_some(max_out));
                let (len, dv) = match plan {
                    ExecutionPlan::PrefillDecode(r)
                    | ExecutionPlan::EncodePrefillDecode { request: r } => (
                        r.prompt_len(),
                        ctx.routing.decode_needs_vision
                            || (r.has_mm_inputs() && r.sampling_n() > 1)
                            || (ctx.routing.language_model_reads_grids && r.has_vllm_mrope_grids()),
                    ),
                    _ => (0, false),
                };
                let req = ContextRequirements::of_demand(len, false, out);
                let wait_filter =
                    |p: &dyn Worker, d: &dyn Worker| wait_admits(model_id, req, None, dv, (p, d));
                let inputs = PlacementInputs {
                    text,
                    tokens,
                    headers,
                    rid_key,
                    rid: ctx.routing.rid.as_deref(),
                    cache_namespace,
                    prefill_image_prefix: None,
                    candidate_filter: Some(&pinned),
                    tried: &ctx.tried,
                    attempt: Some(ctx.attempt),
                    hold: None,
                    asked_again: false,
                    missed: None,
                    one_decode_room,
                    pair_wait_filter: Some(&wait_filter),
                    ..Default::default()
                };
                let pd_stated = ctx.pd_stated;
                let before = &ctx.workers;
                let policies = &self.policy_registry;
                let caller = ctx.caller.as_ref();
                let restated = move || {
                    let kept = before
                        .as_ref()
                        .and_then(WorkerSelection::decode)
                        .map_or(pd_stated, Placed::stated);
                    policies.callers().states(kept, caller)
                };
                if let Some(EncodeOutputs::PreparedInput(input)) = &ctx.encode_outputs {
                    let Some(WorkerSelection::Disaggregated {
                        prefill, decode, ..
                    }) = before
                    else {
                        return Err(Self::workers_unavailable(model_id));
                    };
                    // Classic indexes the filtered list. The original target already picked this pair.
                    let resolved = headers
                        .filter(|h| {
                            self.policy_registry.engine().is_none()
                                && h.contains_key("x-smg-target-worker")
                        })
                        .cloned()
                        .map(|mut h| {
                            h.remove("x-smg-target-worker");
                            h
                        });
                    let retained = |worker: &dyn Worker| {
                        same_worker(prefill, worker) || same_worker(decode.worker(), worker)
                    };
                    let stated = EncodeStated {
                        retained: Some([prefill, decode.worker()]),
                        stated: self.policy_registry.callers().states(pd_stated, caller),
                        media: input.media_counts(),
                    };
                    let ((assignments, p, d, runtime_type), guard) = self
                        .admit_encode_prefill_decode_workers(
                            model_id,
                            || PlacementInputs {
                                headers: resolved.as_ref().or(headers),
                                candidate_filter: Some(&retained),
                                ..inputs
                            },
                            ctx.sticky_key.as_deref(),
                            input.hashes(),
                            EpdDemands {
                                wire,
                                encode: media,
                                decode_vision: false,
                                image_fanout: false,
                                partition,
                            },
                            || stated,
                        )
                        .await?;
                    if !Arc::ptr_eq(prefill, &p)
                        || !Arc::ptr_eq(decode.worker(), d.worker())
                        || assignments.is_empty()
                        || assignments
                            .iter()
                            .any(|a| ctx.tried.iter().any(|url| url == a.worker.base_url()))
                    {
                        return Err(Self::workers_unavailable(model_id));
                    }
                    ctx.pd_prefill_guard = Some(guard);
                    ctx.workers = Some(WorkerSelection::Disaggregated {
                        encode_assignments: Some(assignments),
                        prefill: p,
                        decode: d,
                        runtime_type,
                    });
                    return Ok(());
                }
                let (pair, guard) = self
                    .admit_pd_pair(
                        model_id,
                        || inputs,
                        ctx.sticky_key.as_deref(),
                        wire,
                        media,
                        PairDemands::new(
                            self.prefill_side_needs_vision(ctx.routing.needs_vision),
                            // Under a push handoff the decode side still reads the identity's
                            // grids; a rendezvous embedding reaches it without a vision encoder.
                            ctx.routing.decode_needs_vision
                                && (self.mode != WorkerSelectionMode::EncodePrefillDecode
                                    || PdProtocol::encode_handoff(ctx.wire.runtime)
                                        == Some(EncodeHandoff::Push)),
                        )
                        .with_media_refs(media_refs, ctx.wire.pipeline, ctx.wire.hints)
                        .with_media_ref_detail(ctx.wire.detail)
                        .with_refs_stripped_decode(media.refs_stripped_decode)
                        .with_context(context_requirements)
                        .with_partition(partition),
                        ctx.routing.prefill_image_prefix.as_ref(),
                        restated,
                    )
                    .await?;
                ctx.pd_prefill_guard = Some(guard);
                disaggregated(pair)
            }
        };
        ensure_selection_meets_partition(&workers, partition, model_id)?;

        ctx.workers = Some(workers);
        Ok(())
    }

    pub(crate) fn decode_again(
        &self,
        request: &RequestAgain<'_>,
        first: &Placed,
        ahead: WorkerLoadGuard,
    ) -> (Option<MovedDecode>, WorkerLoadGuard) {
        let ((moved, guard), brought) = self.decode_call(request, first, |call| {
            placement::decode_again(
                call.registry,
                call.policies,
                call.model_id,
                call.pairs,
                call.wire,
                call.inputs,
                first,
                ahead,
                request.claimed,
            )
        });
        (moved_decode(moved, brought), guard)
    }

    pub(crate) fn decode_decider(&self) -> placement::Decider {
        placement::OwnPlacer(self.policy_registry.engine()).decider(&self.policy_registry)
    }

    pub(crate) fn worker_registry(&self) -> &WorkerRegistry {
        &self.worker_registry
    }

    fn keeps_the_id_for_a_decode_call(&self) -> bool {
        self.mode != WorkerSelectionMode::Regular && self.policy_registry.engine().is_some()
    }

    pub(crate) fn ask_decode<'k>(
        &self,
        asking: &'k placement::Asking,
        request: &RequestAgain<'_>,
        first: &Placed,
    ) -> Option<placement::AskDecode<'k>> {
        let (wait, _) = self.decode_call(request, first, |call| {
            let call = placement::DecodeCall { wire: None, ..call };
            asking.ask_decode(call, first, self.decode_demands(request, first))
        });
        wait
    }

    fn decode_demands(&self, request: &RequestAgain<'_>, first: &Placed) -> Demands {
        let stripped = self.refs_stripped_decode(
            request.wire.requires_media_refs,
            request.routing.language_model_reads_grids,
        );
        let media = MediaDemands::NONE
            .with_wire(Some(request.wire))
            .with_refs_stripped_decode(stripped);
        let mut demands = media.demands(
            request.routing.context_requirements,
            request.routing.cache_partition,
        );
        demands.vision = request.routing.decode_needs_vision && vision_capable(&**first);
        // An encode request states no bounds at selection, and the first's
        // card may state no window: the request's prompt and budget still bind.
        let first_window = first.context_length(request.model_id).unwrap_or(0);
        let prompt = u32::try_from(request.tokens.len()).unwrap_or(u32::MAX);
        let prompt = prompt.max(request.prefill_prompt_tokens);
        demands.input_window = demands.input_window.max(first_window).max(prompt);
        let budget = first.stated().max_output_tokens;
        demands.output_window = demands.output_window.max(budget);
        demands
    }

    pub(crate) fn decode_placed(
        &self,
        asking: &placement::Asking,
        request: &RequestAgain<'_>,
        first: &Placed,
        ahead: WorkerLoadGuard,
        asked: placement::AskedDecode<'_>,
    ) -> (Option<MovedDecode>, WorkerLoadGuard) {
        let ((moved, guard), brought) = self.decode_call(request, first, |call| {
            asking.decode_placed(call, first, ahead, request.claimed, asked)
        });
        (moved_decode(moved, brought), guard)
    }

    fn decode_call<R>(
        &self,
        request: &RequestAgain<'_>,
        first: &Placed,
        call: impl FnOnce(placement::DecodeCall<'_>) -> R,
    ) -> (R, Option<Brought>) {
        let model_id = request.model_id;
        let read: OnceLock<Arc<PdPairIndex>> = OnceLock::new();
        let pairs = || {
            let snapshot = self.canonical_snapshot(model_id);
            let mode = self.policy_registry.pd_pairing_mode();
            Arc::clone(read.get_or_init(|| snapshot.pd_pairs(PdWire::Grpc, mode)))
        };
        // The engine asks the rule once a decode, best first, and takes the first it says yes to
        // that is ready: that last yes is the decode the request moves to.
        let brought: Mutex<Option<Brought>> = Mutex::new(None);
        let refs_stripped_decode = self.refs_stripped_decode(
            request.wire.requires_media_refs,
            request.routing.language_model_reads_grids,
        );
        let takes_the_request = |worker: &dyn Worker| {
            let mut brought = brought.lock();
            *brought = None;
            let alike = takes_the_built_request(
                &**first,
                worker,
                model_id,
                request.wire,
                refs_stripped_decode,
            );
            if !alike
                || !request.ledger.admits(worker)
                || !request.routing.cache_partition.met_by(worker)
            {
                return false;
            }
            if same_worker(first.worker(), worker) {
                return true;
            }
            let mut held = read
                .get()
                .into_iter()
                .flat_map(|pairs| pairs.decode_pool.iter());
            let Some(decode) = held.find(|held| same_worker(held, worker)) else {
                return false;
            };
            // Only a connected decode: a connect after the prefill's answer could fail a request
            // the first decode would serve.
            let Some(client) = connected_backend_client(worker) else {
                return false;
            };
            let claim = match pd_admission::try_admit_decode(decode, 1) {
                Tried::NoWindow => None,
                Tried::Claimed(claim) => Some(claim),
                Tried::Full => return false,
            };
            *brought = Some(Brought {
                decode: Arc::clone(decode),
                client: (*client).clone(),
                claim,
            });
            true
        };
        let rid = request.routing.rid.as_deref();
        let inputs = PlacementInputs {
            text: request.routing.routing_text.as_deref(),
            tokens: Some(request.tokens).filter(|ids| !ids.is_empty()),
            headers: request.headers,
            rid_key: self.policy_registry.derive_rid_key(rid),
            rid,
            cache_namespace: request.routing.cache_namespace,
            prefill_image_prefix: None,
            candidate_filter: Some(&takes_the_request),
            tried: request.tried,
            attempt: request.attempt,
            hold: None,
            asked_again: false,
            missed: None,
            ..Default::default()
        };
        let answer = call(placement::DecodeCall {
            registry: &self.worker_registry,
            policies: &self.policy_registry,
            model_id,
            pairs: &pairs,
            wire: Some(request.wire),
            inputs,
        });
        (answer, brought.into_inner())
    }

    fn decode_side_needs_vision(
        &self,
        request: &RequestType,
        intermediate: Option<&multimodal::MultimodalIntermediate>,
        media_refs: bool,
    ) -> bool {
        match self.mode {
            WorkerSelectionMode::PrefillDecode => {
                decode_needs_vision(request, intermediate, media_refs)
            }
            WorkerSelectionMode::EncodePrefillDecode => intermediate
                .is_some_and(multimodal::MultimodalIntermediate::decode_side_needs_grids),
            WorkerSelectionMode::Regular => false,
        }
    }

    fn refs_stripped_decode(&self, media_refs: bool, language_model_reads_grids: bool) -> bool {
        self.mode == WorkerSelectionMode::PrefillDecode && media_refs && !language_model_reads_grids
    }

    fn prefill_side_needs_vision(&self, needs_vision: bool) -> bool {
        self.mode == WorkerSelectionMode::PrefillDecode && needs_vision
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the pair selection's own arguments, and a retry's call"
    )]
    async fn admit_pd_pair<'a>(
        &self,
        model_id: &str,
        inputs: impl Fn() -> PlacementInputs<'a> + Send + Sync,
        sticky_key: Option<&str>,
        wire: Option<WireConstraint>,
        media: MediaDemands,
        demand: PairDemands,
        prefill_image_prefix: Option<&'a PrefillImagePrefix>,
        restated: impl Fn() -> placement::Stated + Send + Copy,
    ) -> Result<(AdmittedPdPair, PrefillAhead), Response> {
        // Who decides is read ahead of the admission and held to its end:
        // an answer borrows its asking.
        let mut decider = self.pair_decider();
        let mut ran = placement::Runs::default();
        let demand = match decider {
            Some(placement::Decider::Controller(_)) => PairDemands {
                windows: Windows::Known,
                ..demand
            },
            _ => demand,
        };
        let asked = if let Some(placement::Decider::Controller(asking)) = &mut decider {
            let stated = demand.stated(restated);
            let inputs = inputs().at_ask(&ran);
            let ask = self.ask_pd_pair(asking, model_id, inputs, wire, stated, |pairs| {
                let mut demands = media.demands(demand.context, demand.partition);
                let decode = demand.decode_vision(model_id, pairs, wire, inputs.candidate_filter);
                demands.vision = demand.prefill && decode.required;
                demands.prefill_vision = demand.prefill && !decode.required;
                demands
            });
            match ask {
                Some(ask) => Some((ask.await, stated)),
                None => None,
            }
        } else {
            None
        };
        let (stage, model, inputs, wire, demand) = (self, &model_id, &inputs, &wire, &demand);
        // Only the first pass can use the controller's answer. At the
        // queue head the gateway selects again under the first miss.
        let mut held = asked;
        let admitted = acquire_prefill(
            self.prefill_admission.as_deref(),
            sticky_key,
            |(prefill, _, _): &PlacedPdPair| prefill,
            move |capacity| {
                let mut inputs = inputs().at_run(&mut ran);
                inputs.prefill_image_prefix = prefill_image_prefix;
                match held.take() {
                    Some((answer, stated)) => stage.placed_pd_pair_asked(
                        model, inputs, *wire, capacity, *demand, stated, answer,
                    ),
                    None => with_prefill_image_prefix(prefill_image_prefix, || {
                        stage.placed_pd_pair(model, inputs, *wire, capacity, *demand, restated)
                    }),
                }
            },
            |(prefill, decode, runtime)| {
                let (prefill, unsent, count) = prefill.unsent();
                ((prefill, decode, runtime), unsent, count)
            },
        )
        .await;
        admitted.map_err(|error| {
            if inputs().hold.is_some_and(placement::RequestHold::waits) {
                return placement::decision_failed(model_id);
            }
            Self::acquire_failure(model_id, error, |failure| {
                self.pd_selection_failure(model_id, failure, media)
            })
        })
    }

    #[inline(always)]
    fn pair_decider(&self) -> Option<placement::Decider> {
        let own = placement::OwnPlacer(self.policy_registry.engine());
        own.0.is_some().then(|| own.decider(&self.policy_registry))
    }

    #[inline]
    fn lends_a_pair_hold(&self) -> bool {
        self.policy_registry.engine().is_some()
    }

    #[cold]
    #[inline(never)]
    fn ask_pd_pair<'k>(
        &self,
        asking: &'k mut placement::Asking,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        wire: Option<WireConstraint>,
        stated: placement::Stated,
        demands: impl FnOnce(&PdPairIndex) -> Demands,
    ) -> Option<placement::AskPair<'k>> {
        let snapshot = self.canonical_snapshot(model_id);
        let pairs = snapshot.pd_pairs(PdWire::Grpc, self.policy_registry.pd_pairing_mode());
        asking.require(demands(&pairs));
        asking.ask_pair(
            &self.worker_registry,
            &self.policy_registry,
            model_id,
            &pairs,
            wire,
            inputs,
            stated,
            None::<placement::NoEncode>,
        )
    }

    async fn admit_encode_prefill_decode_workers<'a>(
        &self,
        model_id: &str,
        inputs: impl Fn() -> PlacementInputs<'a> + Send + Sync,
        sticky_key: Option<&str>,
        encode_item_hashes: &[Vec<u8>],
        demand: EpdDemands,
        stated: impl Fn() -> EncodeStated<'a> + Sync,
    ) -> Result<(AdmittedEpdSelection, PrefillAhead), Response> {
        let mut decider;
        let mut answer = None;
        let mut ran = placement::Runs::default();
        let own = placement::OwnPlacer(self.policy_registry.engine());
        // The controller cannot express an encoder-only retry with a retained pair.
        if (demand.wire.is_none() || own.0.is_some()) && inputs().tried.is_empty() {
            decider = own.decider(&self.policy_registry);
            if let placement::Decider::Controller(asking) = &mut decider {
                let asked = inputs().at_ask(&ran);
                let ask = if encode_item_hashes.is_empty() {
                    let stated = stated().stated;
                    self.ask_pd_pair(asking, model_id, asked, demand.wire, stated, |_| {
                        demand.partition.demands()
                    })
                } else {
                    let mut demands = demand.partition.demands();
                    if demand.encode.hints || demand.encode.detail {
                        demands.references = References::Any;
                        demands.media_hints = demand.encode.hints;
                        demands.media_detail = demand.encode.detail;
                    }
                    asking.require(demands);
                    let items = encode_item_hashes;
                    self.ask_encode(asking, model_id, asked, items, demand, stated())
                };
                if let Some(ask) = ask {
                    answer = Some(ask.await);
                }
            }
        }
        let asked_evidence = answer.as_ref().map(placement::AskedPair::evidence);
        acquire_prefill(
            self.prefill_admission.as_deref(),
            sticky_key,
            |(_, prefill, _, _): &PlacedEpdSelection| prefill,
            |capacity| {
                if !inputs().tried.is_empty() && stated().retained.is_none_or(|pair| {
                    pair.iter().any(|w| !w.is_healthy() || !w.circuit_breaker_can_execute())
                }) {
                    return Err(EpdSelectionFailure::Unavailable);
                }
                self.placed_encode_prefill_decode_workers(
                    model_id,
                    inputs().at_run(&mut ran),
                    encode_item_hashes,
                    demand,
                    capacity,
                    &stated,
                    answer.take(),
                )
            },
            |(assignments, prefill, decode, runtime)| {
                let (prefill, unsent, count) = prefill.unsent();
                ((assignments, prefill, decode, runtime), unsent, count)
            },
        )
        .await
        .map_err(|error| {
            Self::acquire_failure(model_id, error, |failure| {
                match failure {
                    EpdSelectionFailure::EncodeNotSupported => {
                        return multimodal::MmRefsError::EncodeNotSupported.into_response()
                    }
                    EpdSelectionFailure::EncodeVisionUnsupported => {
                        return self.vision_refusal(model_id, "encode workers")
                    }
                    EpdSelectionFailure::HintsNotApplied => {
                        return multimodal::MmRefsError::HintsNotAppliedBySelection
                            .into_response()
                    }
                    EpdSelectionFailure::DetailNotApplied => {
                        return multimodal::MmRefsError::DetailNotAppliedBySelection
                            .into_response()
                    }
                    EpdSelectionFailure::Placement(failure) => {
                        return self.pair_failure(model_id, *failure)
                    }
                    EpdSelectionFailure::EcIncompatible => {
                        warn!(model_id, "No compatible EC producer/consumer pair; check EC connector and role metadata");
                        let mut response = error::service_unavailable("ec_incompatible_pair", "No compatible EC producer/consumer pair; check E/P connector and role configuration and update servicer/proto metadata");
                        mark_non_retryable(&mut response);
                        return response
                    }
                    EpdSelectionFailure::DecodeVisionUnsupported => {
                        return self.vision_refusal(model_id, "decode workers")
                    }
                    EpdSelectionFailure::CachePartitionUnsupported(partition) => {
                        return partition.refusal(model_id, "prefill/decode pairs that meet the other demands")
                    }
                    EpdSelectionFailure::Unavailable => {
                        let snap = self.canonical_snapshot(model_id);
                        let empty = snap.pool(RoutingPool::GrpcPrefill).is_empty()
                            && snap.pool(RoutingPool::GrpcDecode).is_empty();
                        if empty
                            && placement::lost_pool_after_wait(
                                inputs().hold,
                                asked_evidence,
                                placement::controller_session(&self.policy_registry),
                            )
                        {
                            return Self::workers_unavailable(model_id);
                        }
                    }
                }
                // Encode is a demanded role only when the request carries encode items; an
                // idle-but-vetoed encode pool must not shed a text-only request.
                let roles: &[WorkerType] = if encode_item_hashes.is_empty() {
                    &[WorkerType::Prefill, WorkerType::Decode]
                } else {
                    &[WorkerType::Prefill, WorkerType::Decode, WorkerType::Encode]
                };
                self.selection_failure(model_id, roles, None, MediaDemands::NONE)
            })
        })
    }

    #[cold]
    #[inline(never)]
    fn ask_encode<'k>(
        &self,
        asking: &'k placement::Asking,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        encode_item_hashes: &[Vec<u8>],
        demand: EpdDemands,
        stated: EncodeStated<'_>,
    ) -> Option<placement::AskPair<'k>> {
        let snapshot = self.canonical_snapshot(model_id);
        let pairs = snapshot.pd_pairs(PdWire::Grpc, self.policy_registry.pd_pairing_mode());
        let mut kept = EncodeKeys::default();
        let encode = Self::encode_ask(&snapshot, encode_item_hashes, demand, stated, &mut kept);
        asking.ask_pair(
            &self.worker_registry,
            &self.policy_registry,
            model_id,
            &pairs,
            demand.wire,
            inputs,
            stated.stated,
            Some(encode),
        )
    }

    fn acquire_failure<E>(
        model_id: &str,
        error: PrefillAcquireError<E>,
        candidate: impl FnOnce(E) -> Response,
    ) -> Response {
        match error {
            PrefillAcquireError::Candidate(error) => candidate(error),
            PrefillAcquireError::Rejected(PrefillAdmissionRejection::QueueFull) => {
                prefill_queue_full()
            }
            PrefillAcquireError::Rejected(PrefillAdmissionRejection::QueueTimeout) => {
                prefill_queue_timeout()
            }
            PrefillAcquireError::Rejected(PrefillAdmissionRejection::Unavailable) => {
                Self::workers_unavailable(model_id)
            }
        }
    }
}

pub(crate) struct RequestAgain<'a> {
    pub model_id: &'a str,
    pub routing: &'a RoutingSnapshot,
    pub headers: Option<&'a HeaderMap>,
    pub tokens: &'a [u32],
    /// The prompt's length as the prefill reported it, media expanded; zero where it reported none.
    pub prefill_prompt_tokens: u32,
    pub wire: WireConstraint,
    pub tried: &'a [String],
    pub attempt: Option<u32>,
    pub ledger: &'a AttemptLedger,
    pub claimed: bool,
}

pub(crate) struct MovedDecode {
    pub decode: Placed,
    pub client: BackendClient,
    pub claim: Option<PdAdmissionGuard>,
}

struct Brought {
    decode: Arc<dyn Worker>,
    client: BackendClient,
    claim: Option<PdAdmissionGuard>,
}

fn moved_decode(moved: Option<Placed>, brought: Option<Brought>) -> Option<MovedDecode> {
    let decode = moved?;
    debug_assert!(
        brought
            .as_ref()
            .is_some_and(|brought| Arc::ptr_eq(&brought.decode, decode.worker())),
        "the rule's last yes was to the decode the call took"
    );
    let Brought { client, claim, .. } = brought?;
    Some(MovedDecode {
        decode,
        client,
        claim,
    })
}

fn same_worker(held: &Arc<dyn Worker>, worker: &dyn Worker) -> bool {
    std::ptr::addr_eq(Arc::as_ptr(held), std::ptr::from_ref(worker))
}

/// The decode request is built whole for the first decode before the prefill goes out, and
/// nothing rebuilds it for a moved one; a MoRI-IO prefill was told its decode.
fn takes_the_built_request(
    first: &dyn Worker,
    worker: &dyn Worker,
    model: &str,
    wire: WireConstraint,
    refs_stripped_decode: bool,
) -> bool {
    reads_the_request_alike(first, worker)
        && holds_what_the_first_holds(first, worker, model)
        && MediaDemands::NONE
            .with_wire(Some(wire))
            .with_refs_stripped_decode(refs_stripped_decode)
            .accepts_refs(worker)
}

fn reads_the_request_alike(first: &dyn Worker, worker: &dyn Worker) -> bool {
    worker.connection_mode() == first.connection_mode()
        && worker.metadata().spec.runtime_type == first.metadata().spec.runtime_type
        && worker.metadata().decoding == first.metadata().decoding
        && sampling_defaults(worker) == sampling_defaults(first)
        && multimodal::worker_language_model_only(worker)
            == multimodal::worker_language_model_only(first)
        && !is_moriio_worker(worker)
}

fn holds_what_the_first_holds(first: &dyn Worker, worker: &dyn Worker, model: &str) -> bool {
    match (first.context_length(model), worker.context_length(model)) {
        (_, None) => true,
        (Some(first), Some(window)) => window >= first,
        (None, Some(_)) => false,
    }
}

fn sampling_defaults(worker: &dyn Worker) -> Option<&String> {
    let labels = &worker.metadata().spec.labels;
    labels.get(DEFAULT_SAMPLING_PARAMS_LABEL)
}

fn accepts_media_refs(worker: &dyn Worker) -> bool {
    multimodal::worker_accepts_media_refs(worker)
}

fn decode_vision(worker: &dyn Worker) -> bool {
    !worker.metadata().spec.runtime_type.decode_held_to_vision()
        || worker.worker_type() != &WorkerType::Decode
        || vision_capable(worker)
}

/// A worker without the `supports_vision` label reads as capable.
fn vision_capable(worker: &dyn Worker) -> bool {
    !multimodal::worker_language_model_only(worker)
}

fn decode_needs_vision(
    request: &RequestType,
    intermediate: Option<&multimodal::MultimodalIntermediate>,
    media_refs: bool,
) -> bool {
    media_refs
        || intermediate.is_some_and(|intermediate| {
            request.sampling_n() > 1 || intermediate.decode_side_needs_grids()
        })
}

fn stripped_side_exempts(refs_stripped_decode: bool, worker: &dyn Worker) -> bool {
    refs_stripped_decode
        && matches!(worker.worker_type(), WorkerType::Decode)
        && multimodal::worker_takes_stripped_refs_side(worker)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PairDemands {
    context: ContextRequirements,
    /// A prefill without a vision encoder admits pixel media and never schedules it, and no
    /// dispatch check catches that.
    prefill: bool,
    decode: bool,
    /// The request forwards media references, which only a worker that
    /// processes them can take: the prefill side's refusal check then wants
    /// a worker with the encoder among those, or the request could never
    /// pair and a retryable 503 would send the client back for ever.
    refs: bool,
    pipeline: PipelinePin,
    refs_stripped_decode: bool,
    hints: bool,
    detail: bool,
    partition: CachePartitionDemand,
    windows: Windows,
}

impl PairDemands {
    #[inline(always)]
    fn stated(&self, restated: impl FnOnce() -> placement::Stated) -> placement::Stated {
        restated().limited(self.context.output_tokens())
    }

    fn new(pixel_media: bool, decode: bool) -> Self {
        Self {
            context: ContextRequirements::default(),
            prefill: pixel_media || decode,
            decode,
            refs: false,
            pipeline: PipelinePin::Any,
            refs_stripped_decode: false,
            hints: false,
            detail: false,
            partition: CachePartitionDemand::default(),
            windows: Windows::UnknownHolds,
        }
    }

    fn with_media_refs(self, refs: bool, pipeline: PipelinePin, hints: bool) -> Self {
        Self {
            refs,
            pipeline: if refs { pipeline } else { PipelinePin::Any },
            hints: refs && hints,
            detail: refs && self.detail,
            ..self
        }
    }

    fn with_media_ref_detail(self, detail: bool) -> Self {
        Self {
            detail: self.refs && detail,
            ..self
        }
    }

    fn with_refs_stripped_decode(self, refs_stripped_decode: bool) -> Self {
        Self {
            refs_stripped_decode,
            ..self
        }
    }

    fn takes_refs(self, worker: &dyn Worker) -> bool {
        !self.refs
            || stripped_side_exempts(self.refs_stripped_decode, worker)
            || (accepts_media_refs(worker)
                && pipeline_admits(self.pipeline, worker)
                && (!self.hints || multimodal::worker_applies_hints(worker))
                && (!self.detail || multimodal::worker_takes_item_detail(worker)))
    }

    fn with_context(self, context: ContextRequirements) -> Self {
        Self { context, ..self }
    }

    /// The cache partition fields of the request, for both sides.
    fn with_partition(self, partition: CachePartitionDemand) -> Self {
        Self { partition, ..self }
    }

    fn vision_met_by(self, worker: &dyn Worker) -> bool {
        let needs_vision = match worker.worker_type() {
            WorkerType::Prefill => self.prefill,
            _ => self.decode,
        };
        !needs_vision || vision_capable(worker)
    }

    fn admits(self, worker: &dyn Worker, caller: Option<CandidateFilter<'_>>) -> bool {
        caller.is_none_or(|accepts| accepts(worker)) && self.partition.met_by(worker)
    }

    fn decode_vision(
        self,
        model_id: &str,
        pairs: &PdPairIndex,
        wire: Option<WireConstraint>,
        caller: Option<CandidateFilter<'_>>,
    ) -> DecodeVision {
        let fallback_side = |worker: &dyn Worker| {
            self.takes_refs(worker)
                && self.partition.met_by(worker)
                && match worker.worker_type() {
                    WorkerType::Prefill => {
                        vision_capable(worker) && multimodal::prefill_returns_media_identity(worker)
                    }
                    _ => {
                        multimodal::decode_takes_media_identity(worker) && !is_moriio_worker(worker)
                    }
                }
        };
        let fallback_paired =
            self.refs_stripped_decode && pair_admitted_by(pairs, wire, &fallback_side);
        let ready = |worker: &dyn Worker| {
            worker.routing_state().eligible_ignoring_overload()
                && self.context.admits(worker, model_id)
        };
        let fallback_ready = fallback_paired
            && pair_admitted_by(pairs, wire, &|worker| {
                fallback_side(worker) && self.admits(worker, caller) && ready(worker)
            });
        let fits = |worker: &dyn Worker| match self.windows {
            Windows::UnknownHolds => ready(worker),
            Windows::Known => ready(worker) && self.context.known_to_admit(worker, model_id),
        };
        let preferred = |worker: &dyn Worker| {
            self.vision_met_by(worker)
                && self.admits(worker, caller)
                && (!fallback_ready || fits(worker))
        };
        DecodeVision {
            required: self.decode && pair_admitted_by(pairs, wire, &preferred),
            fallback_paired,
        }
    }
}

struct DecodeVision {
    required: bool,
    fallback_paired: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Windows {
    #[default]
    UnknownHolds,
    Known,
}

fn prefill_vision_capable(worker: &dyn Worker) -> bool {
    !matches!(worker.worker_type(), WorkerType::Prefill) || vision_capable(worker)
}

fn unheld_by(
    capable: &[Arc<dyn Worker>],
    context: ContextRequirements,
    model_id: &str,
) -> Option<Response> {
    if capable
        .iter()
        .any(|worker| context.admits(worker.as_ref(), model_id))
    {
        return None;
    }
    let limit = capable
        .iter()
        .filter_map(|worker| worker.context_length(model_id))
        .max()?;
    context.enforce(limit, model_id).err()
}

fn pair_unheld_by(
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    context: ContextRequirements,
    model_id: &str,
    takes_media: &dyn Fn(&dyn Worker, &dyn Worker) -> bool,
) -> Result<(), Response> {
    if context.binds_nobody() {
        return Ok(());
    }
    let mut largest = None;
    let mut widest_decode = None;
    for (prefill, partners) in pairs.prefill.iter().zip(&pairs.partners) {
        if !WireConstraint::admits(wire, prefill.as_ref()) {
            continue;
        }
        let runtime = prefill.metadata().spec.runtime_type;
        for decode in partners.iter().filter(|decode| {
            WireConstraint::admits(wire, decode.as_ref())
                && decode.metadata().spec.runtime_type == runtime
                && takes_media(prefill.as_ref(), decode.as_ref())
        }) {
            if context.admits(prefill.as_ref(), model_id)
                && context.admits(decode.as_ref(), model_id)
            {
                return Ok(());
            }
            let limit = pair_context_length(prefill.as_ref(), decode.as_ref(), model_id);
            largest = largest.max(limit);
            // The budget is judged among the pairs that hold the input: two maxima from different
            // pairs would pass a request no single pair holds.
            if limit.is_none_or(|limit| context.input_fits(limit)) {
                widest_decode = widest_decode.max(decode.context_length(model_id));
            }
        }
    }
    context.enforce_for_pair(largest, widest_decode, model_id)
}

/// Read from the index, not the pools, so a worker that pairs with nothing cannot shut the pool.
fn pair_admitted_by(
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    accepts: &dyn Fn(&dyn Worker) -> bool,
) -> bool {
    #[cfg(test)]
    encode_callers::PAIR_CHECKS.set(encode_callers::PAIR_CHECKS.get() + 1);
    let admitted = |worker: &Arc<dyn Worker>| {
        WireConstraint::admits(wire, worker.as_ref()) && accepts(worker.as_ref())
    };
    pairs
        .prefill
        .iter()
        .zip(&pairs.partners)
        .filter(|(prefill, _)| admitted(prefill))
        .any(|(prefill, partners)| {
            let runtime = prefill.metadata().spec.runtime_type;
            partners
                .iter()
                .any(|decode| admitted(decode) && decode.metadata().spec.runtime_type == runtime)
        })
}

/// What a retry's media demands of a candidate. The retained wire carries
/// the media-refs pin, the pipeline pin and the hint demand, the routing
/// snapshot the pixel-media fact.
fn retry_media(ctx: &DispatchContext) -> MediaDemands {
    MediaDemands {
        media_refs: ctx.wire.requires_media_refs,
        vision: ctx.routing.needs_vision,
        pipeline: ctx.wire.pipeline,
        // The stage adds the decode side's exemption for its mode
        // (`WorkerSelectionStage::refs_stripped_decode`).
        refs_stripped_decode: false,
        hints: ctx.wire.hints,
        detail: ctx.wire.detail,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MediaDemands {
    media_refs: bool,
    vision: bool,
    pipeline: PipelinePin,
    refs_stripped_decode: bool,
    hints: bool,
    detail: bool,
}

impl MediaDemands {
    const NONE: Self = Self {
        media_refs: false,
        vision: false,
        pipeline: PipelinePin::Any,
        refs_stripped_decode: false,
        hints: false,
        detail: false,
    };

    fn demands(self, context: ContextRequirements, partition: CachePartitionDemand) -> Demands {
        let mut demands = partition.demands();
        context.require_windows(&mut demands);
        demands.vision = self.vision;
        if self.media_refs {
            demands.media_hints = self.hints;
            demands.media_detail = self.detail;
            let references = match self.pipeline {
                PipelinePin::Any => References::Any,
                PipelinePin::Only => References::Caller,
                PipelinePin::Never => References::Worker,
            };
            if self.refs_stripped_decode {
                demands.references_unless_stripped = references;
            } else {
                demands.references = references;
            }
        }
        demands
    }

    fn with_wire(self, wire: Option<WireConstraint>) -> Self {
        Self {
            media_refs: self.media_refs || wire.is_some_and(|w| w.requires_media_refs),
            vision: self.vision,
            pipeline: match self.pipeline {
                PipelinePin::Any => wire.map_or(PipelinePin::Any, |w| w.pipeline),
                pin => pin,
            },
            refs_stripped_decode: self.refs_stripped_decode,
            hints: self.hints || wire.is_some_and(|w| w.hints),
            detail: self.detail || wire.is_some_and(|w| w.detail),
        }
    }

    fn with_refs_stripped_decode(self, refs_stripped_decode: bool) -> Self {
        Self {
            refs_stripped_decode,
            ..self
        }
    }

    fn exempts(self, worker: &dyn Worker) -> bool {
        self.media_refs && stripped_side_exempts(self.refs_stripped_decode, worker)
    }

    fn accepts_refs(self, worker: &dyn Worker) -> bool {
        self.exempts(worker)
            || ((!self.media_refs || accepts_media_refs(worker))
                && pipeline_admits(self.pipeline, worker)
                && (!self.hints || multimodal::worker_applies_hints(worker))
                && (!self.detail || multimodal::worker_takes_item_detail(worker)))
    }

    fn any(self) -> bool {
        self.media_refs || self.vision
    }

    fn accepts(self, worker: &dyn Worker) -> bool {
        self.accepts_refs(worker) && (!self.vision || vision_capable(worker))
    }
}

/// Returns a candidate filter enforcing cache-partition, vision, wire media/pipeline, and
/// context-window checks for a gRPC copy, or `None` when none bind any candidate in `list`.
pub(crate) fn copy_filter<'a>(
    req: &ProtoGenerateRequest,
    wire: WireConstraint,
    vision: bool,
    context: ContextRequirements,
    list: &ModelWorkerSnapshot,
    model_id: &'a str,
) -> Option<impl Fn(&dyn Worker) -> bool + 'a> {
    let (s, k) = match req {
        ProtoGenerateRequest::Vllm(r) => (r.cache_salt.as_deref(), None),
        ProtoGenerateRequest::Sglang(r) => r.cache_partition.as_deref().map_or((None, None), |p| {
            (p.cache_salt.as_deref(), p.extra_key.as_deref())
        }),
        _ => (None, None),
    };
    let part = CachePartitionDemand::of(&CachePartition {
        cache_salt: s,
        extra_key: k,
        lora_path: None,
    });
    let media = MediaDemands {
        vision,
        ..MediaDemands::NONE
    }
    .with_wire(Some(wire));
    let left = context.left_by(list, &[RoutingPool::GrpcPipelineRegular], model_id);
    (part.any() || media != MediaDemands::NONE || !left.binds_nobody()).then_some(
        move |w: &dyn Worker| part.met_by(w) && media.accepts(w) && left.admits(w, model_id),
    )
}

const fn role_entry(role: WorkerType) -> (&'static str, RoutingPool) {
    match role {
        WorkerType::Regular => ("regular", RoutingPool::GrpcPipelineRegular),
        WorkerType::Prefill => ("prefill", RoutingPool::GrpcPrefill),
        WorkerType::Decode => ("decode", RoutingPool::GrpcDecode),
        WorkerType::Encode => ("encode", RoutingPool::GrpcEncode),
    }
}

fn role_name(role: WorkerType) -> &'static str {
    role_entry(role).0
}

fn role_pool(role: WorkerType) -> RoutingPool {
    role_entry(role).1
}

fn pair_role(role: WorkerRole) -> Option<WorkerType> {
    match role {
        WorkerRole::Prefill => Some(WorkerType::Prefill),
        WorkerRole::Decode => Some(WorkerType::Decode),
        WorkerRole::Single => None,
    }
}

const REGULAR_ROLES: [(&str, RoutingPool); 1] = [role_entry(WorkerType::Regular)];
const PREFILL_DECODE_ROLES: [(&str, RoutingPool); 2] = [
    role_entry(WorkerType::Prefill),
    role_entry(WorkerType::Decode),
];
const ENCODE_PREFILL_DECODE_ROLES: [(&str, RoutingPool); 3] = [
    role_entry(WorkerType::Encode),
    role_entry(WorkerType::Prefill),
    role_entry(WorkerType::Decode),
];

fn selection_runtime(workers: &WorkerSelection) -> RuntimeType {
    match workers {
        WorkerSelection::Single { worker } => worker.metadata().spec.runtime_type,
        WorkerSelection::Disaggregated { runtime_type, .. } => *runtime_type,
    }
}

/// Each selection path filters by the same rule; this check is a backstop for a later path that
/// skips the filter: a field must never reach a worker that drops it.
fn ensure_selection_meets_partition(
    workers: &WorkerSelection,
    partition: CachePartitionDemand,
    model_id: &str,
) -> Result<(), Response> {
    if workers
        .workers()
        .all(|worker| partition.met_by(worker.as_ref()))
    {
        Ok(())
    } else {
        Err(partition.refusal(model_id, "selected workers"))
    }
}

impl WorkerSelectionStage {
    fn canonical_snapshot(&self, model_id: &str) -> Arc<ModelWorkerSnapshot> {
        self.worker_registry
            .get_canonical_routing_snapshot(model_id)
    }

    fn capable_regular(
        &self,
        model_id: &str,
        wire: Option<WireConstraint>,
        media: MediaDemands,
        scope: Option<&InferencePoolScope>,
    ) -> Vec<Arc<dyn Worker>> {
        placement::Candidates::of(
            &self.canonical_snapshot(model_id),
            RoutingPool::GrpcPipelineRegular,
            wire,
        )
        .as_slice()
        .iter()
        .filter(|worker| {
            scope.is_none_or(|pool| pool.accepts(worker.as_ref())) && media.accepts(worker.as_ref())
        })
        .cloned()
        .collect()
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "propagates the same selection demand parameters plus optional InferencePoolScope without allocating a wrapper"
    )]
    fn context_selection_failure(
        &self,
        model_id: &str,
        wire: Option<WireConstraint>,
        media: MediaDemands,
        partition: CachePartitionDemand,
        context: ContextRequirements,
        miss: placement::SingleMiss,
        scope: Option<&InferencePoolScope>,
    ) -> Response {
        let media = media.with_wire(wire);
        if media == MediaDemands::NONE && scope.is_none() && !partition.any() {
            let snapshot = self.canonical_snapshot(model_id);
            let pool = RoutingPool::GrpcPipelineRegular;
            let drawn = placement::Candidates::of(&snapshot, pool, wire);
            if !drawn.as_slice().is_empty() && context.held_by_floor(&snapshot, pool, model_id) {
                let shed = self.worker_registry.overload_shed_enabled();
                return Self::regular_miss_response(drawn.failure(miss, model_id, shed), model_id);
            }
        }
        // Membership, not health: a large worker that is down must not turn a 503 into a 400.
        let mut capable = self.capable_regular(model_id, wire, media, scope);
        if capable.is_empty() {
            if let Some(name) = miss.shed_after_controller_wait() {
                let reason = placement::shed_under(name, None);
                return Self::workers_unavailable_because(model_id, reason);
            }
            return self.selection_failure_scoped(
                model_id,
                &[WorkerType::Regular],
                wire,
                media,
                scope,
            );
        }
        capable.retain(|worker| partition.met_by(worker.as_ref()));
        if capable.is_empty() {
            return partition.refusal(model_id, "workers");
        }
        if let Some(refusal) = unheld_by(&capable, context, model_id) {
            return refusal;
        }
        let fitting: Vec<_> = capable
            .iter()
            .filter(|worker| context.admits(worker.as_ref(), model_id))
            .cloned()
            .collect();
        let verdict = placement::miss_failure(
            miss,
            &fitting,
            None,
            model_id,
            self.worker_registry.overload_shed_enabled(),
        );
        Self::regular_miss_response(verdict, model_id)
    }

    fn regular_miss_response(verdict: PlacementFailure, model_id: &str) -> Response {
        match verdict {
            PlacementFailure::AllOverloaded(refusal)
            | PlacementFailure::NoPlanBound(refusal)
            | PlacementFailure::DecisionFailed(refusal)
            | PlacementFailure::Refused(refusal) => refusal,
            PlacementFailure::ShedUnder(name) if name == UnmetDemand::Window.stage() => {
                context_window_refused(model_id)
            }
            PlacementFailure::ShedUnder(name) => {
                Self::workers_unavailable_because(model_id, placement::shed_under(name, None))
            }
            _ => Self::workers_unavailable(model_id),
        }
    }

    /// `roles` must be exactly the roles this selection demanded: an undemanded role (EPD without
    /// encode items) must not shed a request that never needed it.
    fn selection_failure(
        &self,
        model_id: &str,
        roles: &[WorkerType],
        wire: Option<WireConstraint>,
        media: MediaDemands,
    ) -> Response {
        self.selection_failure_scoped(model_id, roles, wire, media, None)
    }

    fn selection_failure_scoped(
        &self,
        model_id: &str,
        roles: &[WorkerType],
        wire: Option<WireConstraint>,
        media: MediaDemands,
        scope: Option<&InferencePoolScope>,
    ) -> Response {
        let media = media.with_wire(wire);
        if media.any() {
            return self.media_failure_scoped(model_id, roles, wire, media, scope);
        }
        let snapshot = self.canonical_snapshot(model_id);
        let mut unavailable = false;
        let mut missing: Vec<&'static str> = Vec::new();
        for role in roles {
            let verdict = match role {
                WorkerType::Regular => {
                    let drawn =
                        placement::Candidates::of(&snapshot, role_pool(WorkerType::Regular), wire);
                    if let Some(pool) = scope {
                        let scoped: Vec<Arc<dyn Worker>> = drawn
                            .as_slice()
                            .iter()
                            .filter(|w| pool.accepts(w.as_ref()))
                            .cloned()
                            .collect();
                        placement::failure_from(
                            &scoped,
                            model_id,
                            self.worker_registry.overload_shed_enabled(),
                        )
                    } else {
                        let shed = self.worker_registry.overload_shed_enabled();
                        drawn.failure(placement::SingleMiss::UNSAID, model_id, shed)
                    }
                }
                WorkerType::Prefill | WorkerType::Decode | WorkerType::Encode => {
                    self.disaggregated_role_verdict(model_id, role_pool(*role), wire)
                }
            };
            match verdict {
                PlacementFailure::AllOverloaded(refusal)
                | PlacementFailure::NoPlanBound(refusal)
                | PlacementFailure::DecisionFailed(refusal)
                | PlacementFailure::Refused(refusal) => return refusal,
                PlacementFailure::Unavailable
                | PlacementFailure::ShedUnder(_)
                | PlacementFailure::PolicyDeclined(_)
                | PlacementFailure::NoCompatiblePair { .. }
                | PlacementFailure::PrefillAtCapacity => {
                    unavailable = true;
                }
                PlacementFailure::NoCandidates => missing.push(role_name(*role)),
            }
        }
        if unavailable {
            if !missing.is_empty() {
                return Self::role_missing(model_id, &missing);
            }
            return Self::workers_unavailable(model_id);
        }
        error::model_not_found(model_id)
    }

    /// A rejected Chat request never reaches selection. Check only the required roles,
    /// not worker health, admission or policy, against a single canonical snapshot.
    pub(crate) fn check_chat_roles(
        &self,
        model_id: &str,
        request_id: Option<&str>,
        needs_encode: impl FnOnce() -> bool,
    ) -> Result<(), Response> {
        let roles: &[(&str, RoutingPool)] = match self.mode {
            WorkerSelectionMode::Regular => &REGULAR_ROLES,
            WorkerSelectionMode::PrefillDecode => &PREFILL_DECODE_ROLES,
            WorkerSelectionMode::EncodePrefillDecode if needs_encode() => {
                &ENCODE_PREFILL_DECODE_ROLES
            }
            WorkerSelectionMode::EncodePrefillDecode => &PREFILL_DECODE_ROLES,
        };
        let snapshot = self.canonical_snapshot(model_id);
        let missing: Vec<_> = roles
            .iter()
            .filter_map(|&(role, pool)| snapshot.pool(pool).is_empty().then_some(role))
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let refusal = if missing.len() == roles.len() {
            error::model_not_found(model_id)
        } else {
            Self::role_missing(model_id, &missing)
        };
        Err(placement::report_role_refusal(
            &self.worker_registry,
            RefusalSite {
                pools: roles,
                ..self.refusal_site("WorkerSelectionStage::check_chat_roles")
            },
            request_id,
            model_id,
            refusal,
        ))
    }

    fn role_missing(model_id: &str, missing: &[&'static str]) -> Response {
        placement::no_available_workers(format!(
            "No {} worker is registered for model '{model_id}' at the moment (its other side \
             is): the pair is incomplete",
            missing.join(" or ")
        ))
    }

    fn media_failure_scoped(
        &self,
        model_id: &str,
        roles: &[WorkerType],
        wire: Option<WireConstraint>,
        media: MediaDemands,
        scope: Option<&InferencePoolScope>,
    ) -> Response {
        let snapshot = self.canonical_snapshot(model_id);
        let mut unavailable = false;
        for role in roles {
            let candidates = placement::Candidates::of(&snapshot, role_pool(*role), wire);
            let scoped_candidates: Option<Vec<Arc<dyn Worker>>> = scope.map(|pool| {
                candidates
                    .as_slice()
                    .iter()
                    .filter(|w| pool.accepts(w.as_ref()))
                    .cloned()
                    .collect()
            });
            let candidates = scoped_candidates
                .as_deref()
                .unwrap_or_else(|| candidates.as_slice());
            if candidates.is_empty() {
                continue;
            }
            let vision_capable: Vec<Arc<dyn Worker>> = candidates
                .iter()
                .filter(|w| !media.vision || vision_capable(w.as_ref()))
                .cloned()
                .collect();
            if vision_capable.is_empty() {
                return self.vision_refusal(model_id, "workers");
            }
            let capable: Vec<Arc<dyn Worker>> = vision_capable
                .into_iter()
                .filter(|w| !media.media_refs || accepts_media_refs(w.as_ref()))
                .collect();
            if capable.is_empty() {
                return Self::media_refs_shed(model_id);
            }
            let capable: Vec<Arc<dyn Worker>> = capable
                .into_iter()
                .filter(|w| pipeline_admits(media.pipeline, w.as_ref()))
                .collect();
            if capable.is_empty() {
                return match media.pipeline {
                    PipelinePin::Only => Self::pipeline_worker_required(model_id),
                    PipelinePin::Never => Self::pipeline_takes_no_audio(model_id),
                    PipelinePin::Any => Self::media_refs_shed(model_id),
                };
            }
            let capable: Vec<Arc<dyn Worker>> = capable
                .into_iter()
                .filter(|w| !media.hints || multimodal::worker_applies_hints(w.as_ref()))
                .collect();
            if capable.is_empty() {
                return multimodal::MmRefsError::HintsNotAppliedBySelection.into_response();
            }
            let capable: Vec<Arc<dyn Worker>> = capable
                .into_iter()
                .filter(|w| !media.detail || multimodal::worker_takes_item_detail(w.as_ref()))
                .collect();
            if capable.is_empty() {
                return multimodal::MmRefsError::DetailNotAppliedBySelection.into_response();
            }
            match placement::failure_from(
                &capable,
                model_id,
                self.worker_registry.overload_shed_enabled(),
            ) {
                PlacementFailure::AllOverloaded(refusal)
                | PlacementFailure::NoPlanBound(refusal)
                | PlacementFailure::DecisionFailed(refusal)
                | PlacementFailure::Refused(refusal) => return refusal,
                PlacementFailure::Unavailable
                | PlacementFailure::ShedUnder(_)
                | PlacementFailure::PolicyDeclined(_)
                | PlacementFailure::NoCompatiblePair { .. }
                | PlacementFailure::PrefillAtCapacity => unavailable = true,
                PlacementFailure::NoCandidates => {}
            }
        }
        if unavailable {
            return Self::workers_unavailable(model_id);
        }
        error::model_not_found(model_id)
    }

    fn pipeline_worker_required(model_id: &str) -> Response {
        let mut response = error::bad_request(
            "multimodal_worker_processing_unsupported_model",
            format!(
                "model {model_id} has workers processing media references, but none runs the \
                 gateway's own pipeline (mm_processor={}), the only processor that expands this \
                 model's placeholders; start the workers with --mm-processor {} or the router \
                 with --mm-processing router",
                multimodal::GATEWAY_PIPELINE_PROCESSOR,
                multimodal::GATEWAY_PIPELINE_PROCESSOR
            ),
        );
        mark_non_retryable(&mut response);
        response
    }

    fn pipeline_takes_no_audio(model_id: &str) -> Response {
        let mut response = error::bad_request(
            "multimodal_not_supported",
            format!(
                "the workers processing media references for model {model_id} all run the \
                 gateway's own pipeline (mm_processor={}), which takes image and video \
                 references, not audio; a worker with --mm-processor inprocess or redis \
                 processes audio with the engine's own processor",
                multimodal::GATEWAY_PIPELINE_PROCESSOR
            ),
        );
        mark_non_retryable(&mut response);
        response
    }

    fn media_refs_shed(model_id: &str) -> Response {
        placement::no_media_ref_capable_worker(format!(
            "no worker of model '{model_id}' processes media references (none advertises an \
             mm_processor), so a request whose media is forwarded to the worker cannot be \
             served: start the workers with worker-side media processing, or run the router \
             with --mm-processing auto or router"
        ))
    }

    fn workers_unavailable(model_id: &str) -> Response {
        placement::no_available_workers(Self::workers_unavailable_message(model_id))
    }

    fn workers_unavailable_because(model_id: &str, reason: String) -> Response {
        placement::no_available_workers_because(Self::workers_unavailable_message(model_id), reason)
    }

    fn workers_unavailable_message(model_id: &str) -> String {
        format!(
            "All workers for model '{model_id}' are unavailable (unhealthy or circuit breaker open)"
        )
    }

    pub(crate) fn report_refusal(
        &self,
        function: &'static str,
        request_id: Option<&str>,
        model_id: &str,
        refusal: Response,
    ) -> Response {
        placement::report_refusal(
            &self.worker_registry,
            self.refusal_site(function),
            request_id,
            model_id,
            refusal,
        )
    }

    #[cfg(test)]
    fn report_refusal_with(
        &self,
        throttle: &KeyedLogThrottle,
        function: &'static str,
        request_id: Option<&str>,
        model_id: &str,
        refusal: Response,
    ) -> Response {
        placement::report_refusal_under(
            throttle,
            &self.worker_registry,
            self.refusal_site(function),
            request_id,
            model_id,
            refusal,
        )
    }

    fn refusal_site(&self, function: &'static str) -> RefusalSite<'static> {
        let (mode, pools): (&'static str, &'static [(&'static str, RoutingPool)]) = match self.mode
        {
            WorkerSelectionMode::Regular => ("Regular", &REGULAR_ROLES),
            WorkerSelectionMode::PrefillDecode => ("PrefillDecode", &PREFILL_DECODE_ROLES),
            WorkerSelectionMode::EncodePrefillDecode => {
                ("EncodePrefillDecode", &ENCODE_PREFILL_DECODE_ROLES)
            }
        };
        RefusalSite {
            function,
            mode,
            pools,
            canonical: true,
        }
    }

    fn pd_selection_failure(
        &self,
        model_id: &str,
        failure: PdSelectionFailure,
        media: MediaDemands,
    ) -> Response {
        match failure {
            PdSelectionFailure::Placement(failure) => {
                self.pd_pair_failure(model_id, *failure, media)
            }
            PdSelectionFailure::Context(response) => *response,
            PdSelectionFailure::NoVisionCapablePrefill => {
                self.vision_refusal(model_id, "prefill workers")
            }
            PdSelectionFailure::CachePartitionUnsupported(partition) => {
                partition.refusal(model_id, "prefill/decode pairs that meet the other demands")
            }
        }
    }

    fn vision_refusal(&self, model_id: &str, workers: &str) -> Response {
        warn!(
            function = "WorkerSelectionStage::execute",
            mode = ?self.mode,
            model_id = %model_id,
            workers,
            "No worker that accepts vision input for a request carrying pixel media"
        );
        error::bad_request(
            "multimodal_not_supported",
            format!(
                "image or video input is not supported by model '{model_id}': none of its \
                 {workers} accept vision input (the engine runs as a language model only, or \
                 its servicer does not carry media to it)"
            ),
        )
    }

    fn pair_failure(&self, model_id: &str, failure: PairFailure) -> Response {
        let side = pair_role(failure.role).map(role_name);
        let role = side.unwrap_or("worker");
        match failure.verdict {
            PlacementFailure::AllOverloaded(refusal)
            | PlacementFailure::NoPlanBound(refusal)
            | PlacementFailure::DecisionFailed(refusal)
            | PlacementFailure::Refused(refusal) => refusal,
            PlacementFailure::Unavailable => Self::workers_unavailable(model_id),
            PlacementFailure::ShedUnder(name) if name == UnmetDemand::Window.stage() => {
                context_window_refused(model_id)
            }
            PlacementFailure::ShedUnder(name) => {
                Self::workers_unavailable_because(model_id, placement::shed_under(name, side))
            }
            PlacementFailure::PolicyDeclined(policy) => {
                let reason = match failure.role {
                    WorkerRole::Single => format!("Policy {policy} failed to select a pair"),
                    WorkerRole::Prefill | WorkerRole::Decode => {
                        format!("Policy {policy} failed to select a {role} worker")
                    }
                };
                Self::workers_unavailable_because(model_id, reason)
            }
            // Admission turns a capacity verdict into a wait before it gets here.
            PlacementFailure::PrefillAtCapacity => Self::workers_unavailable_because(
                model_id,
                format!("No {role} workers below their Prefill admission limit"),
            ),
            PlacementFailure::NoCompatiblePair {
                prefill,
                decode,
                mismatches,
            } => {
                error!(
                    function = "WorkerSelectionStage::execute",
                    mode = ?self.mode,
                    model_id = %model_id,
                    ?mismatches,
                    ?prefill,
                    ?decode,
                    "No prefill/decode pair shares a KV transfer protocol"
                );
                placement::no_compatible_pair(model_id, &mismatches, &prefill, &decode)
            }
            PlacementFailure::NoCandidates => {
                let partner = match failure.role {
                    WorkerRole::Prefill => Some(role_pool(WorkerType::Decode)),
                    WorkerRole::Decode => Some(role_pool(WorkerType::Prefill)),
                    WorkerRole::Single => None,
                };
                let partner_registered = partner
                    .is_some_and(|pool| !self.canonical_snapshot(model_id).pool(pool).is_empty());
                if partner_registered {
                    Self::role_missing(model_id, &[role])
                } else {
                    error::model_not_found(model_id)
                }
            }
        }
    }

    fn disaggregated_role_verdict(
        &self,
        model_id: &str,
        pool: RoutingPool,
        wire: Option<WireConstraint>,
    ) -> PlacementFailure {
        if wire.is_none() {
            let snap = self.canonical_snapshot(model_id);
            let shed = self.worker_registry.overload_shed_enabled();
            return placement::Candidates::of(&snap, pool, None).failure(
                placement::SingleMiss::UNSAID,
                model_id,
                shed,
            );
        }
        let candidates: Vec<Arc<dyn Worker>> = self
            .canonical_snapshot(model_id)
            .pool(pool)
            .iter()
            .filter(|w| wire.is_none_or(|c| w.metadata().spec.runtime_type == c.runtime))
            .cloned()
            .collect();
        placement::failure_from(
            &candidates,
            model_id,
            self.worker_registry.overload_shed_enabled(),
        )
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "selection threads every routing input the policy consumes"
    )]
    fn select_regular(
        &self,
        model_id: &str,
        context: ContextRequirements,
        media: MediaDemands,
        admits: Option<CandidateFilter<'_>>,
        scope: Option<&InferencePoolScope>,
        text: Option<&str>,
        tokens: Option<&[u32]>,
        headers: Option<&HeaderMap>,
        rid_key: Option<&str>,
        rid: Option<&str>,
        cache_namespace: Option<CacheNamespace>,
        wire: Option<WireConstraint>,
        tried: &[String],
        restated: impl FnOnce() -> placement::Stated,
        own: placement::OwnPlacer,
        answer: Option<placement::AskedSingle<'_>>,
        hold: Option<&placement::RequestHold>,
        paid_admission: Option<&Arc<str>>,
    ) -> Result<Placed, placement::SingleMiss> {
        let _pool_hold = placement::arm_pool_hold(
            hold,
            &self.policy_registry,
            model_id,
            RoutingPool::GrpcPipelineRegular,
        );
        let snapshot = self.canonical_snapshot(model_id);
        // The demand as the request states it, not what the pool's windows leave, keeps the budget
        // Grand Central is told.
        let left = context.left_by(&snapshot, &[RoutingPool::GrpcPipelineRegular], model_id);
        let accepts = |worker: &dyn Worker| {
            scope.is_none_or(|pool| pool.accepts(worker))
                && admits.is_none_or(|admits| admits(worker))
                && media.accepts(worker)
                && left.admits(worker, model_id)
        };
        let candidate_filter: Option<CandidateFilter<'_>> = if scope.is_none()
            && admits.is_none()
            && media == MediaDemands::NONE
            && left.binds_nobody()
        {
            None
        } else {
            Some(&accepts)
        };
        self.select_single_worker_for_attempt(
            &snapshot,
            model_id,
            text,
            tokens,
            headers,
            rid_key,
            rid,
            cache_namespace,
            wire,
            candidate_filter,
            tried,
            move || restated().limited(context.output_tokens()),
            own,
            answer,
            hold,
            paid_admission,
        )
    }

    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "selection threads every routing input the policy consumes"
    )]
    fn select_single_worker(
        &self,
        model_id: &str,
        text: Option<&str>,
        tokens: Option<&[u32]>,
        headers: Option<&HeaderMap>,
        rid_key: Option<&str>,
        cache_namespace: Option<CacheNamespace>,
        wire: Option<WireConstraint>,
        candidate_filter: Option<CandidateFilter<'_>>,
    ) -> Option<Arc<dyn Worker>> {
        self.select_single_worker_for_attempt(
            &self.worker_registry.get_routing_snapshot(model_id),
            model_id,
            text,
            tokens,
            headers,
            rid_key,
            None,
            cache_namespace,
            wire,
            candidate_filter,
            &[],
            placement::Stated::nothing,
            placement::OwnPlacer(self.policy_registry.engine()),
            None,
            None,
            None,
        )
        .ok()
        .map(Placed::into_worker)
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "selection threads every routing input the policy consumes"
    )]
    fn select_single_worker_for_attempt(
        &self,
        snapshot: &ModelWorkerSnapshot,
        model_id: &str,
        text: Option<&str>,
        tokens: Option<&[u32]>,
        headers: Option<&HeaderMap>,
        rid_key: Option<&str>,
        rid: Option<&str>,
        cache_namespace: Option<CacheNamespace>,
        wire: Option<WireConstraint>,
        candidate_filter: Option<CandidateFilter<'_>>,
        tried: &[String],
        stated: impl FnOnce() -> placement::Stated,
        own: placement::OwnPlacer,
        answer: Option<placement::AskedSingle<'_>>,
        hold: Option<&placement::RequestHold>,
        paid_admission: Option<&Arc<str>>,
    ) -> Result<Placed, placement::SingleMiss> {
        let media = MediaDemands::NONE.with_wire(wire);
        let pinned = |worker: &dyn Worker| {
            media.accepts_refs(worker) && candidate_filter.is_none_or(|accepts| accepts(worker))
        };
        let candidate_filter: Option<CandidateFilter<'_>> =
            if wire.is_some_and(|w| w.requires_media_refs) {
                Some(&pinned)
            } else {
                candidate_filter
            };
        // The gRPC router serves both gRPC and direct-ZMQ workers, so the pool accepts either
        // transport (not HTTP).
        own.select_single_of(
            &self.worker_registry,
            &self.policy_registry,
            model_id,
            snapshot,
            RoutingPool::GrpcPipelineRegular,
            wire,
            PlacementInputs {
                text,
                tokens,
                headers,
                rid_key,
                rid,
                cache_namespace,
                prefill_image_prefix: None,
                candidate_filter,
                tried,
                attempt: None,
                hold,
                asked_again: false,
                missed: None,
                paid_admission,
                paid_admission_kept: None,
                one_decode_room: OneDecodeRoom::Never,
                pair_wait_filter: None,
            },
            stated,
            answer,
        )
    }

    fn available_workers(
        snapshot: &ModelWorkerSnapshot,
        pool: RoutingPool,
    ) -> Vec<Arc<dyn Worker>> {
        snapshot
            .pool(pool)
            .iter()
            .filter(|w| w.is_available())
            .cloned()
            .collect()
    }

    fn pd_pair_failure(
        &self,
        model_id: &str,
        failure: PairFailure,
        media: MediaDemands,
    ) -> Response {
        if media.media_refs && failure.role != WorkerRole::Single {
            let snapshot = self.canonical_snapshot(model_id);
            let pairs = snapshot.pd_pairs(PdWire::Grpc, self.policy_registry.pd_pairing_mode());
            let pool = match failure.role {
                WorkerRole::Prefill => &pairs.prefill_pool,
                _ => &pairs.decode_pool,
            };
            if !pool.is_empty() {
                let processing: Vec<&Arc<dyn Worker>> = pool
                    .iter()
                    .filter(|w| accepts_media_refs(w.as_ref()) || media.exempts(w.as_ref()))
                    .collect();
                if processing.is_empty() {
                    return Self::media_refs_shed(model_id);
                }
                let pinned: Vec<&Arc<dyn Worker>> = processing
                    .into_iter()
                    .filter(|w| {
                        media.exempts(w.as_ref()) || pipeline_admits(media.pipeline, w.as_ref())
                    })
                    .collect();
                if pinned.is_empty() {
                    match media.pipeline {
                        PipelinePin::Only => return Self::pipeline_worker_required(model_id),
                        PipelinePin::Never => return Self::pipeline_takes_no_audio(model_id),
                        PipelinePin::Any => {}
                    }
                } else {
                    let hinted: Vec<&Arc<dyn Worker>> = if media.hints {
                        pinned
                            .into_iter()
                            .filter(|w| {
                                media.exempts(w.as_ref())
                                    || multimodal::worker_applies_hints(w.as_ref())
                            })
                            .collect()
                    } else {
                        pinned
                    };
                    if hinted.is_empty() {
                        return multimodal::MmRefsError::HintsNotAppliedBySelection.into_response();
                    }
                    if media.detail
                        && !hinted.iter().any(|w| {
                            media.exempts(w.as_ref())
                                || multimodal::worker_takes_item_detail(w.as_ref())
                        })
                    {
                        return multimodal::MmRefsError::DetailNotAppliedBySelection
                            .into_response();
                    }
                }
            }
        }
        self.pair_failure(model_id, failure)
    }

    #[inline(never)]
    fn placed_pd_pair(
        &self,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        wire: Option<WireConstraint>,
        prefill_capacity: Option<&PrefillSelectionContext<'_>>,
        demand: PairDemands,
        restated: impl FnOnce() -> placement::Stated,
    ) -> Result<PlacedPdPair, PdSelectionFailure> {
        self.pd_pair_placed(
            model_id,
            inputs,
            wire,
            prefill_capacity,
            demand,
            || demand.stated(restated),
            || None,
        )
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the pair selection's own arguments, and the controller's answer"
    )]
    fn placed_pd_pair_asked(
        &self,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        wire: Option<WireConstraint>,
        prefill_capacity: Option<&PrefillSelectionContext<'_>>,
        demand: PairDemands,
        stated: placement::Stated,
        answer: placement::AskedPair<'_>,
    ) -> Result<PlacedPdPair, PdSelectionFailure> {
        self.pd_pair_placed(
            model_id,
            inputs,
            wire,
            prefill_capacity,
            demand,
            move || stated,
            move || Some(answer),
        )
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the pair selection's own arguments, its stated call and the controller's answer"
    )]
    fn pd_pair_placed<'k>(
        &self,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        wire: Option<WireConstraint>,
        prefill_capacity: Option<&PrefillSelectionContext<'_>>,
        demand: PairDemands,
        stated: impl FnOnce() -> placement::Stated,
        answer: impl FnOnce() -> Option<placement::AskedPair<'k>>,
    ) -> Result<PlacedPdPair, PdSelectionFailure> {
        // Both pools come from one membership snapshot: separate lookups could straddle a
        // concurrent replacement and pair workers that never coexisted.
        let snapshot = self.canonical_snapshot(model_id);
        let pairs = snapshot.pd_pairs(PdWire::Grpc, self.policy_registry.pd_pairing_mode());
        let (prefill_pool, decode_pool) = PdWire::Grpc.pools();
        let left = demand.with_context(demand.context.left_by(
            &snapshot,
            &[prefill_pool, decode_pool],
            model_id,
        ));
        let pair = Self::with_pd_pair_inputs(model_id, inputs, wire, left, &pairs, |inputs| {
            placement::select_pair(
                &self.worker_registry,
                &self.policy_registry,
                model_id,
                &pairs,
                wire,
                prefill_capacity,
                inputs,
                stated,
                answer(),
            )
        })?;
        Ok((pair.prefill, pair.decode, pair.runtime))
    }

    #[cfg(any(test, feature = "test-util"))]
    fn select_pd_pair(
        &self,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        wire: Option<WireConstraint>,
        prefill_capacity: Option<&PrefillSelectionContext<'_>>,
        demand: PairDemands,
    ) -> Result<PdWorkerPair, PdSelectionFailure> {
        self.placed_pd_pair(
            model_id,
            inputs,
            wire,
            prefill_capacity,
            demand,
            placement::Stated::nothing,
        )
        .map(|(prefill, decode, runtime)| (prefill.into_worker(), decode.into_worker(), runtime))
    }

    fn with_pd_pair_inputs<R>(
        model_id: &str,
        inputs: PlacementInputs<'_>,
        wire: Option<WireConstraint>,
        demand: PairDemands,
        pairs: &PdPairIndex,
        select: impl FnOnce(PlacementInputs<'_>) -> Result<R, Box<PairFailure>>,
    ) -> Result<R, PdSelectionFailure> {
        let takes_refs = |worker: &dyn Worker| demand.takes_refs(worker);
        if demand.prefill
            && !pairs.prefill_pool.is_empty()
            && !pairs.decode_pool.is_empty()
            && pairs.refusal.is_none()
            && pair_admitted_by(pairs, wire, &takes_refs)
            && !pair_admitted_by(pairs, wire, &|worker: &dyn Worker| {
                prefill_vision_capable(worker) && takes_refs(worker)
            })
        {
            return Err(PdSelectionFailure::NoVisionCapablePrefill);
        }
        let partition = demand.partition;
        let takes_refs_and_vision = |worker: &dyn Worker| {
            takes_refs(worker) && (!demand.prefill || prefill_vision_capable(worker))
        };
        if partition.any()
            && pair_admitted_by(pairs, wire, &takes_refs_and_vision)
            && !pair_admitted_by(pairs, wire, &|worker: &dyn Worker| {
                takes_refs_and_vision(worker) && partition.met_by(worker)
            })
        {
            return Err(PdSelectionFailure::CachePartitionUnsupported(partition));
        }
        let caller = inputs.candidate_filter;
        let admitted = move |worker: &dyn Worker| demand.admits(worker, caller);
        let with_vision =
            move |worker: &dyn Worker| demand.vision_met_by(worker) && admitted(worker);
        let prefill_with_vision =
            move |worker: &dyn Worker| prefill_vision_capable(worker) && admitted(worker);
        let DecodeVision {
            required: require_decode_vision,
            fallback_paired,
        } = demand.decode_vision(model_id, pairs, wire, caller);
        let returns_identity = |worker: &dyn Worker| {
            !matches!(worker.worker_type(), WorkerType::Prefill)
                || multimodal::prefill_returns_media_identity(worker)
        };
        let fallback_candidate = move |worker: &dyn Worker| {
            prefill_with_vision(worker)
                && match worker.worker_type() {
                    WorkerType::Prefill => returns_identity(worker),
                    _ => !is_moriio_worker(worker),
                }
        };
        let identity_pinned = fallback_paired && !require_decode_vision;
        let candidate_filter: Option<CandidateFilter<'_>> = if require_decode_vision {
            Some(&with_vision)
        } else if identity_pinned {
            Some(&fallback_candidate)
        } else if demand.prefill {
            Some(&prefill_with_vision)
        } else if partition.any() {
            Some(&admitted)
        } else {
            inputs.candidate_filter
        };
        // Capacity refusal ignores attempt-local exclusions (the ledger): a failed large worker
        // does not make the client's prompt oversized.
        let side_takes_media = |worker: &dyn Worker| {
            takes_refs(worker)
                && partition.met_by(worker)
                && (!demand.prefill || prefill_vision_capable(worker))
                && (fallback_paired || !require_decode_vision || demand.vision_met_by(worker))
        };
        let takes_media = |prefill: &dyn Worker, decode: &dyn Worker| {
            side_takes_media(prefill)
                && side_takes_media(decode)
                && (!fallback_paired
                    || (!is_moriio_worker(decode)
                        && (!multimodal::decode_takes_media_identity(decode)
                            || returns_identity(prefill))))
        };
        let fits = |worker: &dyn Worker| {
            candidate_filter.is_none_or(|accepts| accepts(worker))
                && demand.context.admits(worker, model_id)
        };
        // A request no pair holds is refused here, by membership. A demand
        // that binds nobody fits every pair there is.
        let binds = !demand.context.binds_nobody();
        pair_unheld_by(pairs, wire, demand.context, model_id, &takes_media)
            .map_err(|response| PdSelectionFailure::Context(Box::new(response)))?;
        // The context demand adds its filter only while a window can refuse
        // it: otherwise the candidates reach the placement as they were.
        let inputs = PlacementInputs {
            candidate_filter: if binds { Some(&fits) } else { candidate_filter },
            ..inputs
        };
        select(inputs).map_err(PdSelectionFailure::from)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the encode selection's own arguments, and the answer it is handed"
    )]
    fn placed_encode_prefill_decode_workers<'p>(
        &self,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        encode_item_hashes: &[Vec<u8>],
        demand: EpdDemands,
        prefill_capacity: Option<&PrefillSelectionContext<'_>>,
        stated: impl FnOnce() -> EncodeStated<'p>,
        answer: Option<placement::AskedPair<'_>>,
    ) -> Result<PlacedEpdSelection, EpdSelectionFailure> {
        let snapshot = self.canonical_snapshot(model_id);
        self.encode_selection_over(
            snapshot,
            model_id,
            inputs,
            encode_item_hashes,
            demand,
            prefill_capacity,
            stated,
            None,
            answer,
        )
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the encode selection's own arguments, and the engine it asks"
    )]
    fn encode_by_engine(
        &self,
        engine: &'static InProcess,
        snapshot: Arc<ModelWorkerSnapshot>,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        encode_item_hashes: &[Vec<u8>],
        demand: EpdDemands,
        prefill_capacity: Option<&PrefillSelectionContext<'_>>,
        stated: EncodeStated<'_>,
        answer: Option<placement::AskedPair<'_>>,
    ) -> Result<PlacedEpdSelection, EpdSelectionFailure> {
        let pairs = snapshot.pd_pairs(PdWire::Grpc, self.policy_registry.pd_pairing_mode());
        let local = OnceLock::new();
        let inputs = PlacementInputs {
            missed: Some(inputs.missed.unwrap_or(&local)),
            ..inputs
        };
        let serving = snapshot.pool(RoutingPool::GrpcEncode);
        let partition = demand.partition;
        // Its word is kept a generation and a partition demand
        // (`encode_rule` below): every clause reads a worker's
        // construction, this generation and `partition` alone. A clause
        // that reads anything else needs a cell of its own, or none.
        let ruled = |worker: &dyn Worker| {
            states_runtime(worker)
                && prepared_decode_is_served(serving, worker)
                && partition.met_by(worker)
        };
        let mut kept = EncodeKeys::default();
        let encode = Self::encode_ask(&snapshot, encode_item_hashes, demand, stated, &mut kept);
        // A controller's refusal is read ahead of the placing, which takes the answer whole.
        let refused = answer.as_ref().is_some_and(placement::AskedPair::refused);
        let answer = std::cell::Cell::new(answer);
        let ask_with = {
            #[inline(never)]
            |rule: CandidateFilter<'_>,
             encode: placement::EncodeAsk<'_>,
             again: bool|
             -> Result<PlacedEpdSelection, EngineMiss> {
                let mut encoders = Vec::new();
                let asked = PlacementInputs {
                    candidate_filter: Some(rule),
                    asked_again: again || inputs.asked_again,
                    ..inputs
                };
                let pair = placement::pair_and_encoders_by_engine(
                    engine,
                    &self.worker_registry,
                    &self.policy_registry,
                    model_id,
                    &pairs,
                    demand.wire,
                    prefill_capacity,
                    asked,
                    || stated.stated,
                    Some(encode),
                    |placement| encoders.extend_from_slice(placement.encoders.workers()),
                    answer.take(),
                )
                .map(|picked| placement::accept_pair(picked, prefill_capacity))?;
                let counted_under = self.policy_registry.side_policy_name(Side::Encode);
                let assigned = |(item_index, worker)| {
                    Metrics::record_worker_selection(
                        metrics_labels::WORKER_ENCODE,
                        metrics_labels::CONNECTION_GRPC,
                        model_id,
                        counted_under,
                    );
                    EncodeWorkerAssignment { item_index, worker }
                };
                let assignments = encoders.into_iter().enumerate().map(assigned).collect();
                Ok((assignments, pair.prefill, pair.decode, pair.runtime))
            }
        };
        let ask = |rule: CandidateFilter<'_>| {
            ask_with(rule, encode, true).map_err(|miss| miss.into_failure(model_id))
        };
        // The three rules read what a worker holds from its construction,
        // the generation's encoders and the request's partition demand: the
        // generation keeps their word of its two lists a demand.
        if let Some([prefill, decode]) = stated.retained {
            let position = |pool, worker: &Arc<dyn Worker>| {
                let index = snapshot.routing().pool_member_index(pool)?;
                u32::try_from(index.position_of(snapshot.pool(pool), worker)?).ok()
            };
            let (Some(p), Some(d)) = (
                position(RoutingPool::GrpcPrefill, prefill),
                position(RoutingPool::GrpcDecode, decode),
            ) else {
                return Err(EpdSelectionFailure::Unavailable);
            };
            return ask_with(
                &ruled,
                placement::EncodeAsk {
                    retained: Some([p, d]),
                    ..encode
                },
                false,
            )
            .map_err(|miss| EpdSelectionFailure::Placement(miss.into_failure(model_id)));
        }
        let cell = snapshot.encode_rule(partition.number());
        match ask_with(
            &ruled,
            placement::EncodeAsk {
                kept: cell,
                ..encode
            },
            false,
        ) {
            Ok(placed) => Ok(placed),
            Err(EngineMiss::Pair(failure))
                if placement_answers(&failure)
                    || inputs.hold.is_some_and(placement::RequestHold::waits) =>
            {
                Err(EpdSelectionFailure::Placement(failure))
            }
            Err(miss) => self.encode_selection_over(
                Arc::clone(&snapshot),
                model_id,
                inputs,
                encode_item_hashes,
                demand,
                prefill_capacity,
                || stated,
                Some(if refused || matches!(miss, EngineMiss::Saturated(_)) {
                    Err(miss)
                } else {
                    Ok(&ask)
                }),
                None,
            ),
        }
    }

    #[inline(always)]
    fn encode_ask<'a>(
        snapshot: &'a ModelWorkerSnapshot,
        encode_item_hashes: &[Vec<u8>],
        demand: EpdDemands,
        stated: EncodeStated<'_>,
        kept: &'a mut EncodeKeys<'a>,
    ) -> placement::EncodeAsk<'a> {
        let columns =
            snapshot.encode_columns(demand.encode.hints, demand.encode.detail, |worker| {
                media_ref_encode_offer(worker, demand.encode.hints, demand.encode.detail)
            });
        let EncodeKeys { texts, keys, one } = kept;
        *texts = encode_item_hashes
            .iter()
            .map(|hash| hex_encode(hash))
            .collect();
        *keys = texts
            .iter()
            .map(|text| Identity::plain(text.as_str()))
            .collect();
        *one = (columns.pushes && !demand.image_fanout)
            .then(|| hex_encode(&one_key(encode_item_hashes)));
        let mut items = EncodeItems::default();
        items.keys = keys;
        items.one = one.as_deref().map(Identity::plain);
        items.references = demand.encode.media_refs;
        items.decode_images = demand.decode_vision;
        placement::EncodeAsk {
            retained: None,
            generation: snapshot,
            columns,
            items,
            media: stated.media,
            references: match demand.encode.pipeline {
                PipelinePin::Any => References::None,
                PipelinePin::Only => References::Caller,
                PipelinePin::Never => References::Worker,
            },
            kept: None,
        }
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the encode selection's own arguments, and its caller's word"
    )]
    fn encode_selection_over<'p>(
        &self,
        snapshot: Arc<ModelWorkerSnapshot>,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        encode_item_hashes: &[Vec<u8>],
        demand: EpdDemands,
        prefill_capacity: Option<&PrefillSelectionContext<'_>>,
        stated: impl FnOnce() -> EncodeStated<'p>,
        again: Option<Result<AskedAgain<'_>, EngineMiss>>,
        answer: Option<placement::AskedPair<'_>>,
    ) -> Result<PlacedEpdSelection, EpdSelectionFailure> {
        let needs_encode = !encode_item_hashes.is_empty();
        if needs_encode && again.is_none() {
            if let Some(engine) = self.policy_registry.engine() {
                return self.encode_by_engine(
                    engine,
                    snapshot,
                    model_id,
                    inputs,
                    encode_item_hashes,
                    demand,
                    prefill_capacity,
                    stated(),
                    answer,
                );
            }
        }
        let check_availability =
            needs_encode && !matches!(again, Some(Err(EngineMiss::Saturated(_))));
        let mut available_encode = if check_availability {
            Self::available_workers(&snapshot, RoutingPool::GrpcEncode)
        } else {
            Vec::new()
        };
        let capable_for = |worker: &Arc<dyn Worker>, media: MediaDemands| {
            WireConstraint::admits(demand.wire, worker.as_ref())
                && media.accepts(worker.as_ref())
                && match PdProtocol::encode_handoff(worker.metadata().spec.runtime_type) {
                    Some(EncodeHandoff::PreparedInput) => worker.prepared_input().is_some(),
                    Some(EncodeHandoff::Push) => ec_role(worker.as_ref(), "ec_producer"),
                    Some(EncodeHandoff::Rendezvous) => !media.media_refs,
                    None => false,
                }
        };
        let capable = |worker: &Arc<dyn Worker>| {
            capable_for(worker, demand.encode)
                && !inputs.tried.iter().any(|url| url == worker.base_url())
        };
        if check_availability {
            available_encode.retain(capable);
        }
        let registered_encode = snapshot.pool(RoutingPool::GrpcEncode);
        let shedding = self.worker_registry.overload_shed_enabled();
        let mut encode_overload_lifted = false;
        if check_availability && available_encode.is_empty() && !shedding {
            // Without `--worker-overload-shed`, overload is steering-only, so an all-overloaded
            // capable encode pool falls back to its overloaded workers instead of returning 503.
            available_encode = registered_encode
                .iter()
                .filter(|worker| {
                    capable(worker) && overload::vetoed_by_overload_alone(worker.as_ref())
                })
                .cloned()
                .collect();
            encode_overload_lifted = !available_encode.is_empty();
        }
        let compatible = |encoder: &Arc<dyn Worker>, worker: &dyn Worker| {
            encoder_feeds(encoder.as_ref(), worker)
        };
        let fed = |worker: &dyn Worker| {
            !needs_encode
                || registered_encode.is_empty()
                || registered_encode
                    .iter()
                    .any(|e| capable(e) && compatible(e, worker))
        };
        let pairs = snapshot.pd_pairs(PdWire::Grpc, self.policy_registry.pd_pairing_mode());
        let partition = demand.partition;
        let no_encoder = needs_encode && available_encode.is_empty();
        let has_fed_pair =
            (!no_encoder || partition.any()) && pair_admitted_by(&pairs, demand.wire, &fed);
        let applies = |worker: &dyn Worker| partition.met_by(worker) && fed(worker);
        let missing_partition = partition.any()
            && has_fed_pair
            && !pair_admitted_by(&pairs, demand.wire, &|worker| {
                (!demand.decode_vision || decode_vision(worker)) && applies(worker)
            });
        let missing_vision = demand.decode_vision
            && has_fed_pair
            && (!partition.any() || missing_partition)
            && !pair_admitted_by(&pairs, demand.wire, &|worker| {
                decode_vision(worker) && fed(worker)
            });
        if missing_partition && !missing_vision {
            return Err(EpdSelectionFailure::CachePartitionUnsupported(partition));
        }
        if no_encoder {
            if let Some(Err(miss @ EngineMiss::Saturated(_))) = again {
                return Err(EpdSelectionFailure::Placement(miss.into_failure(model_id)));
            }
            if !inputs.tried.is_empty() {
                return Err(EpdSelectionFailure::Unavailable);
            }
            return Err(if registered_encode.iter().any(capable) {
                EpdSelectionFailure::Unavailable
            } else if demand.encode.vision
                && registered_encode.iter().any(|worker| {
                    capable_for(
                        worker,
                        MediaDemands {
                            vision: false,
                            ..demand.encode
                        },
                    )
                })
            {
                EpdSelectionFailure::EncodeVisionUnsupported
            } else if demand.encode.hints
                && registered_encode.iter().any(|worker| {
                    capable_for(
                        worker,
                        MediaDemands {
                            hints: false,
                            ..demand.encode
                        },
                    )
                })
            {
                EpdSelectionFailure::HintsNotApplied
            } else if demand.encode.detail
                && registered_encode.iter().any(|worker| {
                    capable_for(
                        worker,
                        MediaDemands {
                            detail: false,
                            ..demand.encode
                        },
                    )
                })
            {
                EpdSelectionFailure::DetailNotApplied
            } else if registered_encode.iter().any(|worker| {
                PdProtocol::encode_handoff(worker.metadata().spec.runtime_type)
                    == Some(EncodeHandoff::Push)
                    && demand.encode.accepts(worker.as_ref())
            }) {
                EpdSelectionFailure::EcIncompatible
            } else if !registered_encode.is_empty() && demand.encode.any() {
                EpdSelectionFailure::EncodeNotSupported
            } else {
                EpdSelectionFailure::Unavailable
            });
        }
        if !has_fed_pair && pair_admitted_by(&pairs, demand.wire, &|_| true) {
            let unhinted = MediaDemands {
                hints: false,
                ..demand.encode
            };
            if demand.encode.hints
                && pair_admitted_by(&pairs, demand.wire, &|worker| {
                    registered_encode
                        .iter()
                        .any(|e| capable_for(e, unhinted) && compatible(e, worker))
                })
            {
                return Err(EpdSelectionFailure::HintsNotApplied);
            }
            let without_detail = MediaDemands {
                detail: false,
                ..demand.encode
            };
            if demand.encode.detail
                && pair_admitted_by(&pairs, demand.wire, &|worker| {
                    registered_encode
                        .iter()
                        .any(|e| capable_for(e, without_detail) && compatible(e, worker))
                })
            {
                return Err(EpdSelectionFailure::DetailNotApplied);
            }
            return Err(EpdSelectionFailure::EcIncompatible);
        }
        if missing_vision {
            return Err(EpdSelectionFailure::DecodeVisionUnsupported);
        }
        let again = again
            .transpose()
            .map_err(|miss| EpdSelectionFailure::Placement(miss.into_failure(model_id)))?;
        // Unknown reference identities may be grid-free. Prefer a vision D
        // when registered, but retain the stripped-hash path otherwise; the
        // post-encode dispatch check rejects actual grids before sending P/D.
        // Only a pair that applies the request's fields counts.
        let prefer_vision = demand.decode_vision
            || (demand.encode.media_refs
                && demand.encode.vision
                && pair_admitted_by(&pairs, demand.wire, &|worker| {
                    applies(worker) && decode_vision(worker)
                }));
        let eligible_for = |encoders: &[Arc<dyn Worker>], worker: &dyn Worker| {
            (inputs.tried.is_empty() || inputs.candidate_filter.is_some_and(|keep| keep(worker)))
                && (!prefer_vision || decode_vision(worker))
                && partition.met_by(worker)
                && (!needs_encode || encoders.iter().any(|e| compatible(e, worker)))
        };
        let mut fallback_encode = Vec::new();
        if needs_encode
            && !shedding
            && !encode_overload_lifted
            && !pair_admitted_by(&pairs, demand.wire, &|worker| {
                (worker.is_available() || overload::vetoed_by_overload_alone(worker))
                    && eligible_for(&available_encode, worker)
            })
        {
            // Keep healthy encoders intact: a liveness-stalled P/D pair can still pair with them
            // via `relaxed_pair`.
            fallback_encode = registered_encode
                .iter()
                .filter(|worker| {
                    capable(worker) && overload::vetoed_by_overload_alone(worker.as_ref())
                })
                .cloned()
                .collect();
        }
        // A request that asks no vision decoder, no encoder and no cache
        // partition field admits every worker: that is read once here, not
        // once a worker.
        let any_worker = !prefer_vision && !needs_encode && !partition.any();
        let eligible = |worker: &dyn Worker| {
            any_worker
                || eligible_for(&available_encode, worker)
                || (!fallback_encode.is_empty() && eligible_for(&fallback_encode, worker))
        };
        if let Some(ask) = again {
            match ask(&eligible) {
                Ok(placed) => return Ok(placed),
                Err(failure) if placement_answers(&failure) && !failure.is_at_capacity() => {
                    return Err(EpdSelectionFailure::Placement(failure));
                }
                Err(_) => {}
            }
        }
        let picked = placement::select_pair_with_veto(
            &self.worker_registry,
            &self.policy_registry,
            model_id,
            &pairs,
            demand.wire,
            prefill_capacity,
            PlacementInputs {
                candidate_filter: Some(&eligible),
                asked_again: again.is_some() || inputs.asked_again,
                ..inputs
            },
            || stated().stated,
            answer,
        )
        .map_err(EpdSelectionFailure::Placement)?;
        if again.is_some() {
            // The engine placed nobody for the items, and no policy of
            // these lines places them: the pair is let go.
            return Err(EpdSelectionFailure::Unavailable);
        }
        let pair = placement::accept_pair(picked, prefill_capacity);
        let handoff = PdProtocol::encode_handoff(pair.runtime);
        let pairs_with_prefill = |worker: &Arc<dyn Worker>| compatible(worker, &*pair.prefill);
        // Only image-only reference requests can merge a push encoder's prompt updates.
        let prompt_hash;
        let hashes = if handoff == Some(EncodeHandoff::Push) && needs_encode && !demand.image_fanout
        {
            prompt_hash = [one_key(encode_item_hashes)];
            &prompt_hash[..]
        } else {
            encode_item_hashes
        };
        available_encode.retain(pairs_with_prefill);
        if needs_encode && available_encode.is_empty() && !fallback_encode.is_empty() {
            fallback_encode.retain(pairs_with_prefill);
            if !fallback_encode.is_empty() {
                available_encode = fallback_encode;
                encode_overload_lifted = true;
            }
        }
        let encode_policy = self.policy_registry.get_encode_policy();
        let hash_ring = (!hashes.is_empty() && policy_reads_hash_ring(encode_policy.as_ref()))
            .then(|| self.policy_registry.hash_ring_of(model_id, &snapshot))
            .flatten();
        let is_prepared = handoff == Some(EncodeHandoff::PreparedInput);
        let assignments = if is_prepared && hashes.len() > 1 {
            assign_prepared_encode_workers(
                &available_encode,
                hashes,
                model_id,
                encode_policy.as_ref(),
                hash_ring,
                encode_overload_lifted,
            )
        } else {
            assign_encode_workers(
                &available_encode,
                hashes,
                model_id,
                encode_policy.as_ref(),
                hash_ring,
                encode_overload_lifted,
                is_prepared,
            )
        }
        .ok_or(EpdSelectionFailure::Unavailable)?;
        if encode_overload_lifted {
            Metrics::record_worker_overload_fallback(STAGE_SELECTION);
            debug!(
                branch = BRANCH_ALL_OVERLOADED_FALLBACK,
                model_id, "Veto fallback: encode pool over overload thresholds"
            );
        }
        Ok((assignments, pair.prefill, pair.decode, pair.runtime))
    }

    #[cfg(any(test, feature = "test-util"))]
    fn select_encode_prefill_decode_workers(
        &self,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        encode_item_hashes: &[Vec<u8>],
        demand: EpdDemands,
        prefill_capacity: Option<&PrefillSelectionContext<'_>>,
    ) -> Result<EncodePrefillDecodeWorkerSelection, EpdSelectionFailure> {
        let images = if demand.encode.vision {
            u16::try_from(encode_item_hashes.len()).unwrap_or(u16::MAX)
        } else {
            0
        };
        let stated = move || {
            let mut stated = EncodeStated::default();
            stated.media.images = images;
            stated
        };
        self.placed_encode_prefill_decode_workers(
            model_id,
            inputs,
            encode_item_hashes,
            demand,
            prefill_capacity,
            stated,
            None,
        )
        .map(|(assignments, prefill, decode, runtime)| {
            (
                assignments,
                prefill.into_worker(),
                decode.into_worker(),
                runtime,
            )
        })
    }
}

/// E consumes the media; D may still need grids for positional embeddings.
#[derive(Clone, Copy)]
struct EpdDemands {
    wire: Option<WireConstraint>,
    encode: MediaDemands,
    decode_vision: bool,
    image_fanout: bool,
    partition: CachePartitionDemand,
}

fn ec_role(worker: &dyn Worker, role: &str) -> bool {
    encode::ec_role(&worker.metadata().spec.labels, role)
}

fn ec_pair(encoder: &dyn Worker, prefill: &dyn Worker) -> bool {
    ec_role(encoder, "ec_producer")
        && ec_role(prefill, "ec_consumer")
        && encoder.metadata().spec.labels.get("ec_connector")
            == prefill.metadata().spec.labels.get("ec_connector")
}

pub(crate) fn encoder_feeds(encoder: &dyn Worker, worker: &dyn Worker) -> bool {
    let runtime = worker.metadata().spec.runtime_type;
    encoder.metadata().spec.runtime_type == runtime
        && (PdProtocol::encode_handoff(runtime) != Some(EncodeHandoff::PreparedInput)
            || prepared_input::compatible(encoder, worker))
        && (PdProtocol::encode_handoff(runtime) != Some(EncodeHandoff::Push)
            || *worker.worker_type() != WorkerType::Prefill
            || ec_pair(encoder, worker))
}

fn encode_item_hashes(
    intermediate: Option<&multimodal::MultimodalIntermediate>,
) -> anyhow::Result<Vec<Vec<u8>>> {
    let Some(intermediate) = intermediate else {
        return Ok(Vec::new());
    };
    multimodal::encode_routing_hashes(intermediate)
}

/// An encoder makes different output of one URL under different hints or detail tiers, so copies
/// with distinct overrides never share a key.
fn media_ref_routing_hash(item: &smg_grpc_client::vllm_proto::MediaRef) -> Vec<u8> {
    let mut hash = blake3::Hasher::new();
    hash.update(&item.modality.to_le_bytes());
    hash.update(item.url.as_bytes());
    if let Some(cap) = item.max_long_side_pixel {
        hash.update(b"\0max_long_side_pixel");
        hash.update(&cap.to_le_bytes());
    }
    if let Some(fps) = item.fps {
        hash.update(b"\0fps");
        hash.update(&fps.to_bits().to_le_bytes());
    }
    if let Some(detail) = item.detail.as_deref().filter(|d| !d.is_empty()) {
        hash.update(b"\0detail");
        hash.update(detail.as_bytes());
    }
    hash.finalize().as_bytes().to_vec()
}

/// Per-encoder in-flight load below which multi-image prompts fan out across distinct encoders; at
/// or above it they collapse onto one encoder.
const FANOUT_MAX_ENCODER_LOAD: usize = 2;

fn chunk_anchor_indices(num_items: usize, num_chunks: usize) -> Vec<usize> {
    if num_items == 0 || num_chunks == 0 {
        return Vec::new();
    }
    let chunks = num_chunks.min(num_items);
    let base = num_items / chunks;
    let rem = num_items % chunks;
    (0..chunks).map(|c| c * base + c.min(rem)).collect()
}

fn assign_prepared_encode_workers(
    encode_workers: &[Arc<dyn Worker>],
    item_hashes: &[Vec<u8>],
    model_id: &str,
    policy: &dyn LoadBalancingPolicy,
    hash_ring: Option<Arc<HashRing>>,
    overload_lifted: bool,
) -> Option<Vec<EncodeWorkerAssignment>> {
    let max_load = FANOUT_MAX_ENCODER_LOAD;
    let mut candidates: Vec<Arc<dyn Worker>> = encode_workers
        .iter()
        .filter(|worker| {
            let load = worker.load();
            load < max_load
                && worker
                    .max_running_requests()
                    .is_none_or(|limit| load < usize::from(limit))
        })
        .cloned()
        .collect();
    if candidates.len() == 1 {
        return assign_encode_workers(
            &candidates,
            &item_hashes[..1],
            model_id,
            policy,
            hash_ring,
            overload_lifted,
            true,
        );
    }
    if candidates.is_empty() {
        return assign_encode_workers(
            encode_workers,
            &item_hashes[..1],
            model_id,
            policy,
            hash_ring,
            overload_lifted,
            true,
        );
    }

    let num_chunks = item_hashes.len().min(candidates.len());
    let anchors = chunk_anchor_indices(item_hashes.len(), num_chunks);
    let mut assignments = Vec::with_capacity(num_chunks);
    for (part_index, anchor_idx) in anchors.into_iter().enumerate() {
        let routing_headers = encode_routing_headers(&item_hashes[anchor_idx]);
        let info = SelectWorkerInfo {
            request_text: None,
            tokens: None,
            headers: Some(&routing_headers),
            routing_key: None,
            rid_key: None,
            cache_namespace: None,
            hash_ring: hash_ring.clone(),
            role: WorkerRole::Single,
            overload_lifted,
            named: None,
        };
        let Some(worker_idx) =
            selection_tag::kept(|| policy.select_worker_bounded(&candidates, &info))
        else {
            // A concurrent status change made the remaining fan-out candidates unselectable;
            // discard provisional assignments and fall back to one encoder from the full pool.
            return assign_encode_workers(
                encode_workers,
                &item_hashes[..1],
                model_id,
                policy,
                hash_ring,
                overload_lifted,
                true,
            );
        };
        let worker = candidates.remove(worker_idx);
        assignments.push(EncodeWorkerAssignment {
            item_index: part_index,
            worker,
        });
    }
    for _ in &assignments {
        Metrics::record_worker_selection(
            metrics_labels::WORKER_ENCODE,
            metrics_labels::CONNECTION_GRPC,
            model_id,
            policy.name(),
        );
    }
    Some(assignments)
}

fn assign_encode_workers(
    encode_workers: &[Arc<dyn Worker>],
    item_hashes: &[Vec<u8>],
    model_id: &str,
    policy: &dyn LoadBalancingPolicy,
    hash_ring: Option<Arc<HashRing>>,
    overload_lifted: bool,
    bounded_ch: bool,
) -> Option<Vec<EncodeWorkerAssignment>> {
    if item_hashes.is_empty() {
        return Some(Vec::new());
    }

    item_hashes
        .iter()
        .enumerate()
        .map(|(item_index, content_hash)| {
            let routing_headers = encode_routing_headers(content_hash);
            let info = SelectWorkerInfo {
                request_text: None,
                tokens: None,
                headers: Some(&routing_headers),
                routing_key: None,
                // Encode items key by media-content hash; a conversation key
                // here would defeat per-item encode reuse.
                rid_key: None,
                cache_namespace: None,
                hash_ring: hash_ring.clone(),
                role: WorkerRole::Single,
                overload_lifted,
                named: None,
            };
            // An encoder never answers the prompt: its pick is never the request's selection tag.
            let worker_idx = selection_tag::kept(|| {
                if bounded_ch {
                    policy.select_worker_bounded(encode_workers, &info)
                } else {
                    policy.select_worker(encode_workers, &info)
                }
            })?;
            let worker = encode_workers[worker_idx].clone();
            Metrics::record_worker_selection(
                metrics_labels::WORKER_ENCODE,
                metrics_labels::CONNECTION_GRPC,
                model_id,
                policy.name(),
            );
            Some(EncodeWorkerAssignment { item_index, worker })
        })
        .collect()
}

#[inline(always)]
fn one_key(item_hashes: &[Vec<u8>]) -> Vec<u8> {
    let mut hash = blake3::Hasher::new();
    for item in item_hashes {
        hash.update(&(item.len() as u64).to_le_bytes());
        hash.update(item);
    }
    hash.finalize().as_bytes().to_vec()
}

/// Retrying an overload refusal would count the shed twice.
fn placement_answers(failure: &PairFailure) -> bool {
    matches!(
        failure.verdict,
        PlacementFailure::PrefillAtCapacity
            | PlacementFailure::AllOverloaded(_)
            | PlacementFailure::NoPlanBound(_)
            | PlacementFailure::DecisionFailed(_)
            | PlacementFailure::Refused(_)
    )
}

fn states_runtime(worker: &dyn Worker) -> bool {
    worker.worker_type() != &WorkerType::Decode
        || worker.metadata().spec.runtime_type.is_specified()
}

fn prepared_decode_is_served(encoders: &[Arc<dyn Worker>], worker: &dyn Worker) -> bool {
    worker.worker_type() != &WorkerType::Decode
        || PdProtocol::encode_handoff(worker.metadata().spec.runtime_type)
            != Some(EncodeHandoff::PreparedInput)
        || encoders
            .iter()
            .any(|encoder| prepared_input::compatible(encoder.as_ref(), worker))
}

fn prepared_contract(worker: &dyn Worker) -> Option<String> {
    let stated = worker.prepared_input()?;
    encode::prepared_contract(stated, *worker.worker_type())
}

fn encode_offer(worker: &dyn Worker) -> store::EncodeOffer {
    let handoff = match PdProtocol::encode_handoff(worker.metadata().spec.runtime_type) {
        Some(EncodeHandoff::Push) => store::EncodeHandoff::Push,
        Some(EncodeHandoff::Rendezvous) => store::EncodeHandoff::Rendezvous,
        Some(EncodeHandoff::PreparedInput) => store::EncodeHandoff::PreparedInput,
        None => store::EncodeHandoff::None,
    };
    let connector = worker.metadata().spec.labels.get("ec_connector");
    let mut offer = store::EncodeOffer::default();
    offer.handoff = handoff;
    offer.producer = ec_role(worker, "ec_producer");
    offer.consumer = ec_role(worker, "ec_consumer");
    offer.connector = connector.filter(|name| !name.is_empty()).cloned();
    let refers = matches!(
        handoff,
        store::EncodeHandoff::Push | store::EncodeHandoff::PreparedInput
    );
    offer.references = refers && accepts_media_refs(worker);
    if handoff == store::EncodeHandoff::PreparedInput {
        offer.contract = prepared_contract(worker);
    }
    offer
}

fn media_ref_encode_offer(worker: &dyn Worker, hints: bool, detail: bool) -> store::EncodeOffer {
    if *worker.worker_type() == WorkerType::Encode
        && ((hints && !multimodal::worker_applies_hints(worker))
            || (detail && !multimodal::worker_takes_item_detail(worker)))
    {
        return store::EncodeOffer::default();
    }
    encode_offer(worker)
}

fn encode_routing_headers(content_hash: &[u8]) -> HeaderMap {
    let mut headers = HeaderMap::new();
    let key = hex_encode(content_hash);
    if let Ok(value) = HeaderValue::from_str(&key) {
        headers.insert("x-smg-routing-key", value);
    }
    headers
}

/// Lowercase hex is the key a classic encode policy is handed in its header, and the key the
/// engine's arm states for an item.
#[inline(always)]
fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// The stage's own selections under a benchmark: regular, pair and encode placement, each as a
/// request's first attempt runs it.
#[cfg(any(test, feature = "test-util"))]
pub struct SelectionBench {
    stage: WorkerSelectionStage,
    model: String,
    context: ContextRequirements,
}

#[cfg(any(test, feature = "test-util"))]
impl SelectionBench {
    /// The regular stage over `registry` and `policies`, for requests of `input_tokens` tokens with
    /// a completion budget of `budget`.
    pub fn regular(
        registry: Arc<WorkerRegistry>,
        policies: Arc<PolicyRegistry>,
        model: &str,
        input_tokens: usize,
        budget: u32,
    ) -> Self {
        Self::of(
            WorkerSelectionMode::Regular,
            registry,
            policies,
            model,
            ContextRequirements::of_counts(input_tokens, budget),
        )
    }

    /// The prefill-decode stage over `registry` and `policies`, with no admission window, for
    /// requests of `input_tokens` tokens with a completion budget of `budget`.
    pub fn pair(
        registry: Arc<WorkerRegistry>,
        policies: Arc<PolicyRegistry>,
        model: &str,
        input_tokens: usize,
        budget: u32,
    ) -> Self {
        Self::of(
            WorkerSelectionMode::PrefillDecode,
            registry,
            policies,
            model,
            ContextRequirements::of_counts(input_tokens, budget),
        )
    }

    /// The encode stage over `registry` and `policies`, with no admission window, for requests that
    /// carry images.
    pub fn encode(
        registry: Arc<WorkerRegistry>,
        policies: Arc<PolicyRegistry>,
        model: &str,
    ) -> Self {
        let (mode, context) = (
            WorkerSelectionMode::EncodePrefillDecode,
            ContextRequirements::default(),
        );
        Self::of(mode, registry, policies, model, context)
    }

    fn of(
        mode: WorkerSelectionMode,
        registry: Arc<WorkerRegistry>,
        policies: Arc<PolicyRegistry>,
        model: &str,
        context: ContextRequirements,
    ) -> Self {
        Self {
            stage: WorkerSelectionStage::new(registry, policies, mode, None),
            model: model.to_string(),
            context,
        }
    }

    /// One regular placement of a request carrying `tokens`, as the stage runs a first attempt's.
    pub fn place(&self, tokens: Option<&[u32]>) -> Option<Arc<dyn Worker>> {
        let (media, admits, wire) = std::hint::black_box((MediaDemands::NONE, None, None));
        self.stage
            .select_regular(
                &self.model,
                self.context,
                media,
                admits,
                None,
                None,
                tokens,
                None,
                None,
                None,
                None,
                wire,
                &[],
                placement::Stated::nothing,
                placement::OwnPlacer(self.stage.policy_registry.engine()),
                None,
                None,
                None,
            )
            .ok()
            .map(Placed::into_worker)
    }

    /// One pair placement of a request carrying `tokens`, as the stage runs a first attempt's: the
    /// prefill and the decode paired with it.
    pub fn place_pair(&self, tokens: Option<&[u32]>) -> Option<(Arc<dyn Worker>, Arc<dyn Worker>)> {
        let inputs = PlacementInputs {
            tokens,
            ..Default::default()
        };
        let demand = PairDemands::default().with_context(self.context);
        let decider = self.stage.pair_decider();
        if let Some(placement::Decider::Controller(_)) = decider {
            return None;
        }
        self.stage
            .select_pd_pair(&self.model, inputs, None, None, demand)
            .ok()
            .map(|(prefill, decode, _)| (prefill, decode))
    }

    /// One encode selection of a request that carries `items`, the hash of
    /// one image each, as the stage runs a first attempt's: the prefill of
    /// the pair, and how many assignments the items took. An assignment is
    /// counted an item: four images placed on one encoder count four.
    pub fn place_encode(&self, items: &[Vec<u8>]) -> Option<(Arc<dyn Worker>, usize)> {
        let demand = EpdDemands {
            wire: None,
            encode: MediaDemands {
                vision: true,
                ..MediaDemands::NONE
            },
            decode_vision: false,
            image_fanout: true,
            partition: CachePartitionDemand::default(),
        };
        self.stage
            .select_encode_prefill_decode_workers(
                &self.model,
                PlacementInputs::default(),
                items,
                demand,
                None,
            )
            .ok()
            .map(|(encoders, prefill, ..)| (prefill, encoders.len()))
    }

    /// [`Self::place_encode`] through the stage's admission, as a request
    /// takes it: the stage reads who decides the request ahead of the
    /// admission, and the admission's own selection takes the prefill's
    /// load, which is let go here. A bench's stage is under no controller
    /// and holds no admission queue: nobody is asked, nothing waits, and the
    /// one poll answers.
    pub fn admit_encode(&self, items: &[Vec<u8>]) -> Option<(Arc<dyn Worker>, usize)> {
        let demand = EpdDemands {
            wire: None,
            encode: MediaDemands {
                vision: true,
                ..MediaDemands::NONE
            },
            decode_vision: false,
            image_fanout: true,
            partition: CachePartitionDemand::default(),
        };
        let admitted = self.stage.admit_encode_prefill_decode_workers(
            &self.model,
            PlacementInputs::default,
            None,
            items,
            demand,
            EncodeStated::default,
        );
        let mut admitted = std::pin::pin!(admitted);
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        let std::task::Poll::Ready(Ok(((encoders, prefill, ..), _ahead))) =
            admitted.as_mut().poll(&mut context)
        else {
            return None;
        };
        Some((prefill, encoders.len()))
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/worker_selection/callers.rs"]
mod callers;

#[cfg(all(test, feature = "gateway-api"))]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/worker_selection/inference_pool.rs"]
mod inference_pool;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/worker_selection/holds.rs"]
mod holds;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/worker_selection/holds_by_tokens.rs"]
mod holds_by_tokens;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/worker_selection/pair_callers.rs"]
mod pair_callers;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/worker_selection/peer_names.rs"]
mod peer_names;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/worker_selection/selection_tags.rs"]
mod selection_tags;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/worker_selection/encode_callers.rs"]
mod encode_callers;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/worker_selection/image_prefix.rs"]
mod image_prefix;

#[cfg(test)]
mod tests {
    pub(super) mod by_settings;
    mod counted_at_send;
    mod decode_window;
    mod hints;
    mod lora;
    mod partition;
    mod rank;

    use std::{
        collections::HashMap,
        sync::atomic::{AtomicUsize, Ordering},
        time::Duration,
    };

    use axum::http::{header::RETRY_AFTER, StatusCode};
    use by_settings::{cache_aware, in_turns, keyed, shedding};
    use llm_tokenizer::TokenizerRegistry;
    use openai_protocol::{
        generate::GenerateRequest, model_card::ModelCard, worker::HealthCheckConfig,
    };
    use smg_grpc_client::vllm_proto as vllm;
    use smg_worker::{
        identity::basic::{ConnectionMode, WorkerLoadGuard, MOONCAKE_CONNECTOR, NIXL_CONNECTOR},
        test_support::no_health_check,
    };

    use super::*;
    use crate::{
        config::types::{GroupedDpSticky, PolicyConfig},
        mesh::adapters::tree_sync::RepairEntry,
        middleware::{ReportedRefusal, TenantRequestMeta},
        observability::logging::test_support::{test_subscriber, RefusalLineCounter},
        policies::{CacheAwareConfig, CacheAwarePolicy, PolicyFactory, TreeHandle, TreeKind},
        routers::{
            common::{
                attempt_ledger::{mark_upstream_answer, AttemptLedger},
                placement::tests::{
                    engine_registry, overload_fallbacks, placing, stock_engine_on, Refusing,
                    UNDER_BOTH,
                },
                prefill_admission::{test_support::select_worker, PrefillReservation},
                prefill_load::PrefillLoadGuard,
                retry::is_retryable_response,
            },
            grpc::{
                backend_client::BasicWorkerBuilder,
                common::stages::execute_plan,
                context::{ExecutionPlanKind, PreparationOutput, SharedComponents},
                proto_wrapper::{ProtoGenerateRequest, ProtoRequest},
                regular::symphony::template::Templates,
                utils,
            },
            PD_PREFILL_QUEUE_FULL,
        },
        tenant::TenantKey,
    };

    fn retry_after(response: &Response) -> Option<&str> {
        response
            .headers()
            .get(RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
    }

    pub(super) fn register_pd_workers(
        registry: &WorkerRegistry,
        model_id: &str,
        n: usize,
    ) -> (Vec<String>, Vec<String>) {
        let mut prefill_urls = Vec::with_capacity(n);
        let mut decode_urls = Vec::with_capacity(n);

        for i in 0..n {
            let url = format!("grpc://127.0.0.1:{}", 8000 + i);
            prefill_urls.push(url.clone());
            registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(url)
                        .model(ModelCard::new(model_id))
                        .worker_type(WorkerType::Prefill)
                        .connection_mode(ConnectionMode::Grpc)
                        .health_config(no_health_check())
                        .build(),
                ))
                .unwrap();
        }

        for i in 0..n {
            let url = format!("grpc://127.0.0.1:{}", 8100 + i);
            decode_urls.push(url.clone());
            registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(url)
                        .model(ModelCard::new(model_id))
                        .worker_type(WorkerType::Decode)
                        .connection_mode(ConnectionMode::Grpc)
                        .health_config(no_health_check())
                        .build(),
                ))
                .unwrap();
        }

        (prefill_urls, decode_urls)
    }

    fn worker(url: &str, worker_type: WorkerType) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("test-model"))
                .worker_type(worker_type)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        )
    }

    fn pd_stage(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
        prefill_admission: Arc<PrefillAdmission>,
    ) -> WorkerSelectionStage {
        WorkerSelectionStage::new(
            worker_registry,
            policy_registry,
            WorkerSelectionMode::PrefillDecode,
            Some(prefill_admission),
        )
    }

    /// Occupy one of `worker`'s admission slots.
    async fn occupy(admission: &PrefillAdmission, worker: &Arc<dyn Worker>) -> PrefillReservation {
        admission
            .admit(None, select_worker(worker))
            .await
            .map(|admitted| admitted.reservation)
            .unwrap_or_else(|_| panic!("admission of an idle worker should succeed"))
    }

    fn token_tree_has_tenant(policy: &CacheAwarePolicy, tokens: &[u32], worker_url: &str) -> bool {
        policy
            .open_repair_stream("test-model", TreeKind::Token)
            .expect("token tree should be initialized")
            .any(|(entry, _)| {
                matches!(
                    entry,
                    RepairEntry::Token {
                        tokens: path,
                        tenants,
                    } if path == tokens
                        && tenants
                            .iter()
                            .any(|(tenant, _)| tenant.as_ref() == worker_url)
                )
            })
    }

    async fn wait_for_queued(admission: &PrefillAdmission, expected: usize) {
        for _ in 0..1_000 {
            if admission.queued_requests() == expected {
                return;
            }
            tokio::task::yield_now().await;
        }
        panic!("admission queue never reached {expected} requests");
    }

    #[tokio::test]
    async fn admission_filters_full_prefill_before_policy_selection() {
        let model_id = "test-model";
        let registry = Arc::new(WorkerRegistry::new());
        let full = worker("grpc://prefill-full:30000", WorkerType::Prefill);
        let available = worker("grpc://prefill-available:30000", WorkerType::Prefill);
        let decode = worker("grpc://decode:30000", WorkerType::Decode);
        for worker in [&full, &available, &decode] {
            registry.register(Arc::clone(worker)).unwrap();
        }

        let admission = Arc::new(PrefillAdmission::new(1, 0, Duration::from_secs(1)));
        let occupied = occupy(&admission, &full).await;
        let stage = pd_stage(
            registry,
            Arc::new(placing("round_robin")),
            Arc::clone(&admission),
        );

        let ((prefill, selected_decode, _), guard) = stage
            .admit_pd_pair(
                model_id,
                PlacementInputs::default,
                None,
                None,
                MediaDemands::NONE,
                PairDemands::default(),
                None,
                placement::Stated::nothing,
            )
            .await
            .unwrap_or_else(|_| panic!("admission should select the non-full prefill worker"));

        assert_eq!(prefill.url(), available.url());
        assert_eq!(selected_decode.url(), decode.url());
        assert_eq!(full.load(), 1);
        assert_eq!(available.load(), 1);
        assert_eq!(decode.load(), 0);
        drop(guard);
        drop(occupied);
        assert_eq!(full.load(), 0);
        assert_eq!(available.load(), 0);
    }

    #[tokio::test]
    async fn classic_queued_cache_aware_request_commits_only_after_final_worker_selection() {
        let model_id = "test-model";
        let registry = Arc::new(WorkerRegistry::new());
        let first = worker("grpc://prefill-cache-1:30000", WorkerType::Prefill);
        let second = worker("grpc://prefill-cache-2:30000", WorkerType::Prefill);
        let decode = worker("grpc://decode-cache:30000", WorkerType::Decode);
        for worker in [&first, &second, &decode] {
            registry.register(Arc::clone(worker)).unwrap();
        }

        let cache_policy = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        }));
        cache_policy.init_workers(&[Arc::clone(&first), Arc::clone(&second)]);
        let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        policy_registry.set_prefill_policy(cache_policy.clone());

        let admission = Arc::new(PrefillAdmission::new(1, 1, Duration::from_secs(5)));
        let occupied_first = occupy(&admission, &first).await;
        let occupied_second = occupy(&admission, &second).await;
        let stage = Arc::new(pd_stage(registry, policy_registry, Arc::clone(&admission)));
        let tokens: Vec<u32> = (1..=16).collect();

        #[expect(
            clippy::disallowed_methods,
            reason = "test waiter task is joined before the test ends"
        )]
        let queued = tokio::spawn({
            let stage = Arc::clone(&stage);
            let tokens = tokens.clone();
            async move {
                let inputs = PlacementInputs {
                    tokens: Some(&tokens),
                    ..PlacementInputs::default()
                };
                stage
                    .admit_pd_pair(
                        model_id,
                        || inputs,
                        None,
                        None,
                        MediaDemands::NONE,
                        PairDemands::default(),
                        None,
                        placement::Stated::nothing,
                    )
                    .await
            }
        });
        wait_for_queued(&admission, 1).await;
        assert_eq!(first.processed_requests(), 0);
        assert_eq!(second.processed_requests(), 0);
        assert!(!token_tree_has_tenant(&cache_policy, &tokens, first.url()));
        assert!(!token_tree_has_tenant(&cache_policy, &tokens, second.url()));

        drop(occupied_second);
        let ((selected_prefill, _, _), guard) = queued
            .await
            .expect("waiter should join")
            .unwrap_or_else(|_| panic!("queued admission should complete after capacity frees"));

        assert_eq!(selected_prefill.url(), second.url());
        assert_eq!(first.processed_requests(), 0);
        assert_eq!(second.processed_requests(), 1);
        assert!(!token_tree_has_tenant(&cache_policy, &tokens, first.url()));
        assert!(token_tree_has_tenant(&cache_policy, &tokens, second.url()));

        drop(guard);
        drop(occupied_first);
    }

    #[tokio::test]
    async fn admission_does_not_reassign_a_full_explicit_target() {
        let model_id = "test-model";
        let registry = Arc::new(WorkerRegistry::new());
        let first = worker("grpc://prefill-1:30000", WorkerType::Prefill);
        let second = worker("grpc://prefill-2:30000", WorkerType::Prefill);
        let decode = worker("grpc://decode:30000", WorkerType::Decode);
        for worker in [&first, &second, &decode] {
            registry.register(Arc::clone(worker)).unwrap();
        }

        let ordered_prefill = registry.get_routing_pool(model_id, RoutingPool::GrpcPrefill);
        assert_eq!(ordered_prefill.len(), 2);
        let target = Arc::clone(&ordered_prefill[0]);
        let alternative = Arc::clone(&ordered_prefill[1]);

        let admission = Arc::new(PrefillAdmission::new(1, 0, Duration::from_secs(1)));
        let occupied = occupy(&admission, &target).await;
        let stage = pd_stage(
            registry,
            Arc::new(placing("consistent_hashing")),
            Arc::clone(&admission),
        );
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-target-worker", "0".parse().unwrap());
        let inputs = PlacementInputs {
            headers: Some(&headers),
            ..PlacementInputs::default()
        };

        let response = stage
            .admit_pd_pair(
                model_id,
                || inputs,
                None,
                None,
                MediaDemands::NONE,
                PairDemands::default(),
                None,
                placement::Stated::nothing,
            )
            .await
            .err()
            .expect("full explicit target must wait or reject, not reassign");

        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            PD_PREFILL_QUEUE_FULL
        );
        assert_eq!(target.load(), 1);
        assert_eq!(alternative.load(), 0);
        assert_eq!(decode.load(), 0);
        drop(occupied);
    }

    fn hit_counts_in_order(urls: &[String], hits: &HashMap<String, usize>) -> Vec<usize> {
        urls.iter()
            .map(|url| hits.get(url).copied().unwrap_or(0))
            .collect()
    }

    fn assert_even_pd_round_robin_coverage(
        prefill_urls: &[String],
        decode_urls: &[String],
        prefill_hits: &HashMap<String, usize>,
        decode_hits: &HashMap<String, usize>,
    ) {
        assert_eq!(
            hit_counts_in_order(prefill_urls, prefill_hits),
            vec![10, 10, 10, 10],
            "even PD round-robin coverage: every prefill worker should get 10/40"
        );
        assert_eq!(
            hit_counts_in_order(decode_urls, decode_hits),
            vec![10, 10, 10, 10],
            "even PD round-robin coverage: every decode worker should get 10/40"
        );
    }

    fn count_select_pd_pair_hits(
        stage: &WorkerSelectionStage,
        model_id: &str,
        iterations: usize,
    ) -> (HashMap<String, usize>, HashMap<String, usize>) {
        let mut prefill_hits = HashMap::new();
        let mut decode_hits = HashMap::new();
        for _ in 0..iterations {
            let (prefill, decode, _) = stage
                .select_pd_pair(
                    model_id,
                    PlacementInputs::default(),
                    None,
                    None,
                    PairDemands::default(),
                )
                .expect("select_pd_pair should return a pair");
            *prefill_hits.entry(prefill.url().to_string()).or_default() += 1;
            *decode_hits.entry(decode.url().to_string()).or_default() += 1;
        }
        (prefill_hits, decode_hits)
    }

    #[test]
    fn a_fully_vetoed_prefill_pool_sheds_rather_than_404s() {
        let model_id = "test-model-prefill-veto";
        let worker_registry = Arc::new(WorkerRegistry::new());
        worker_registry.set_overload_shed(true);
        let (prefill_urls, _) = register_pd_workers(&worker_registry, model_id, 4);

        let stage = WorkerSelectionStage::new(
            Arc::clone(&worker_registry),
            Arc::new(shedding(
                WorkerSelectionMode::PrefillDecode,
                PolicyConfig::RoundRobin,
                true,
            )),
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        assert!(stage
            .select_pd_pair(
                model_id,
                PlacementInputs::default(),
                None,
                None,
                PairDemands::default()
            )
            .is_ok());

        for url in &prefill_urls {
            let worker = worker_registry.get_by_url(url).expect("registered");
            worker_registry.set_worker_overloaded(&worker, true);
        }

        assert!(
            stage
                .select_pd_pair(
                    model_id,
                    PlacementInputs::default(),
                    None,
                    None,
                    PairDemands::default()
                )
                .is_err(),
            "the veto empties the prefill pool"
        );
        let response = stage.selection_failure(
            model_id,
            &[WorkerType::Prefill, WorkerType::Decode],
            None,
            TEXT,
        );
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "worker_overload_protection_shed"
        );
        assert!(
            !is_retryable_response(&response),
            "a shed must be terminal for the retry layer"
        );
    }

    #[test]
    fn an_undemanded_encode_pool_cannot_shed() {
        let model_id = "test-model-encode-veto";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let encode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:8460")
                .model(ModelCard::new(model_id))
                .worker_type(WorkerType::Encode)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        worker_registry.register(Arc::clone(&encode)).unwrap();
        worker_registry.set_worker_overloaded(&encode, true);

        let stage = WorkerSelectionStage::new(
            Arc::clone(&worker_registry),
            Arc::new(epd_policies(None, true, false)),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );

        let text_only = stage.selection_failure(
            model_id,
            &[WorkerType::Prefill, WorkerType::Decode],
            None,
            TEXT,
        );
        assert_eq!(text_only.status(), StatusCode::NOT_FOUND);

        let with_encode = stage.selection_failure(
            model_id,
            &[WorkerType::Prefill, WorkerType::Decode, WorkerType::Encode],
            None,
            TEXT,
        );
        assert_eq!(with_encode.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[test]
    fn an_unserved_model_still_reports_not_found() {
        let stage = WorkerSelectionStage::new(
            Arc::new(WorkerRegistry::new()),
            Arc::new(placing("round_robin")),
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        assert_eq!(
            stage
                .selection_failure(
                    "nobody",
                    &[WorkerType::Prefill, WorkerType::Decode],
                    None,
                    TEXT
                )
                .status(),
            StatusCode::NOT_FOUND
        );
    }

    #[test]
    fn classic_select_pd_pair_shared_round_robin_keeps_each_pool_even() {
        let model_id = "test-model-shared";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let (prefill_urls, decode_urls) = register_pd_workers(&worker_registry, model_id, 4);

        let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let shared = PolicyFactory::create_from_config(&PolicyConfig::RoundRobin);
        policy_registry.set_prefill_policy(Arc::clone(&shared));
        policy_registry.set_decode_policy(shared);
        assert!(Arc::ptr_eq(
            &policy_registry.get_prefill_policy(),
            &policy_registry.get_decode_policy()
        ));

        let stage = WorkerSelectionStage::new(
            worker_registry,
            policy_registry,
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        let (prefill_hits, decode_hits) = count_select_pd_pair_hits(&stage, model_id, 40);
        assert_even_pd_round_robin_coverage(
            &prefill_urls,
            &decode_urls,
            &prefill_hits,
            &decode_hits,
        );
    }

    #[test]
    fn classic_select_pd_pair_independent_round_robin_passes_even_coverage() {
        let model_id = "test-model-independent";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let (prefill_urls, decode_urls) = register_pd_workers(&worker_registry, model_id, 4);

        let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        policy_registry
            .set_prefill_policy(PolicyFactory::create_from_config(&PolicyConfig::RoundRobin));
        policy_registry
            .set_decode_policy(PolicyFactory::create_from_config(&PolicyConfig::RoundRobin));
        assert!(!Arc::ptr_eq(
            &policy_registry.get_prefill_policy(),
            &policy_registry.get_decode_policy()
        ));

        let stage = WorkerSelectionStage::new(
            worker_registry,
            policy_registry,
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        let (prefill_hits, decode_hits) = count_select_pd_pair_hits(&stage, model_id, 40);
        assert_even_pd_round_robin_coverage(
            &prefill_urls,
            &decode_urls,
            &prefill_hits,
            &decode_hits,
        );
    }

    #[test]
    fn select_pd_pair_in_turns_keeps_each_pool_even() {
        let model_id = "test-model-in-turns";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let (prefills, decodes) = register_pd_workers(&worker_registry, model_id, 4);
        let stage = round_robin_pd_stage(worker_registry);
        let (prefill_hits, decode_hits) = count_select_pd_pair_hits(&stage, model_id, 40);
        assert_even_pd_round_robin_coverage(&prefills, &decodes, &prefill_hits, &decode_hits);
    }

    fn register_zmq_pd_workers(
        registry: &WorkerRegistry,
        model_id: &str,
        runtime: RuntimeType,
        port: u16,
    ) -> (String, String) {
        let url = |port: u16| format!("ipc:///tmp/smg-zmq/{port}.ipc");
        for (port, worker_type) in [
            (port, WorkerType::Prefill),
            (port + 100, WorkerType::Decode),
        ] {
            registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(url(port))
                        .model(ModelCard::new(model_id))
                        .worker_type(worker_type)
                        .connection_mode(ConnectionMode::Zmq)
                        .runtime_type(runtime)
                        .health_config(no_health_check())
                        .build(),
                ))
                .unwrap();
        }
        (url(port), url(port + 100))
    }

    #[test]
    fn select_pd_pair_ignores_zmq_workers() {
        let model_id = "test-model-zmq";
        let worker_registry = Arc::new(WorkerRegistry::new());
        register_zmq_pd_workers(&worker_registry, model_id, RuntimeType::Sglang, 9000);

        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));

        assert!(
            stage
                .select_pd_pair(
                    model_id,
                    PlacementInputs::default(),
                    None,
                    None,
                    PairDemands::default()
                )
                .is_err(),
            "ZMQ-only PD pools must not yield a pair"
        );

        let (prefill_urls, decode_urls) = register_pd_workers(&worker_registry, model_id, 4);
        let (prefill, decode, _) = stage
            .select_pd_pair(
                model_id,
                PlacementInputs::default(),
                None,
                None,
                PairDemands::default(),
            )
            .expect("gRPC PD pair should be selected");
        assert!(prefill_urls.contains(&prefill.url().to_string()));
        assert!(decode_urls.contains(&decode.url().to_string()));
    }

    #[test]
    fn select_pd_pair_refuses_a_request_no_island_holds_with_a_400() {
        use crate::routers::grpc::context::{PreparationOutput, RequestType};

        let model_id = "test-model-islands";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let register = |url: &str, worker_type: WorkerType, runtime: RuntimeType, window: u32| {
            worker_registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(url)
                        .model(ModelCard::new(model_id).with_context_length(window))
                        .worker_type(worker_type)
                        .connection_mode(ConnectionMode::Grpc)
                        .runtime_type(runtime)
                        .health_config(no_health_check())
                        .build(),
                ))
                .unwrap();
        };
        register(
            "grpc://127.0.0.1:8300",
            WorkerType::Prefill,
            RuntimeType::Sglang,
            32768,
        );
        register(
            "grpc://127.0.0.1:8301",
            WorkerType::Decode,
            RuntimeType::Sglang,
            4096,
        );
        register(
            "grpc://127.0.0.1:8302",
            WorkerType::Prefill,
            RuntimeType::Vllm,
            2048,
        );
        register(
            "grpc://127.0.0.1:8303",
            WorkerType::Decode,
            RuntimeType::Vllm,
            32768,
        );
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));
        let demands = |input_tokens: usize, budget: u32| PairDemands {
            context: ContextRequirements::new(
                &PreparationOutput::Generate {
                    original_text: None,
                    token_ids: vec![7; input_tokens],
                },
                &RequestType::Completion(Arc::new(
                    serde_json::from_value(serde_json::json!({
                        "model": model_id,
                        "prompt": "hi",
                        "max_tokens": budget,
                    }))
                    .expect("a completion request"),
                )),
            ),
            ..PairDemands::default()
        };

        match stage.select_pd_pair(
            model_id,
            PlacementInputs::default(),
            None,
            None,
            demands(3072, 8192),
        ) {
            Err(PdSelectionFailure::Context(response)) => {
                assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            }
            Ok(_) => panic!("a request no island holds must not pair"),
            Err(PdSelectionFailure::Placement(_)) => {
                panic!("a request no island holds is a 400 at selection, not a placement failure")
            }
            Err(PdSelectionFailure::NoVisionCapablePrefill) => {
                panic!("a request no island holds is a 400 at selection, not a vision refusal")
            }
            Err(PdSelectionFailure::CachePartitionUnsupported(_)) => {
                panic!("a request with no cache partition field is not refused for one")
            }
        }

        let (prefill, decode, _) = stage
            .select_pd_pair(
                model_id,
                PlacementInputs::default(),
                None,
                None,
                demands(1024, 8192),
            )
            .expect("island B holds the small input and the budget");
        assert_eq!(prefill.url(), "grpc://127.0.0.1:8302");
        assert_eq!(decode.url(), "grpc://127.0.0.1:8303");
    }

    #[test]
    fn a_pair_request_is_checked_against_the_window_floors_of_both_pools() {
        use crate::routers::grpc::context::{PreparationOutput, RequestType};

        let model_id = "test-model-floors";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let card = |window: u32| vec![ModelCard::new(model_id).with_context_length(window)];
        let register = |url: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .models(card(32_768))
                    .worker_type(worker_type)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .health_config(no_health_check())
                    .build(),
            );
            worker_registry.register(Arc::clone(&worker)).unwrap();
            worker
        };
        const PREFILLS: [&str; 2] = ["grpc://127.0.0.1:8851", "grpc://127.0.0.1:8852"];
        const DECODES: [&str; 2] = ["grpc://127.0.0.1:8853", "grpc://127.0.0.1:8854"];
        let prefills = PREFILLS.map(|url| register(url, WorkerType::Prefill));
        let decodes = DECODES.map(|url| register(url, WorkerType::Decode));
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));
        let demand = PairDemands {
            context: ContextRequirements::new(
                &PreparationOutput::Generate {
                    original_text: None,
                    token_ids: vec![7; 1024],
                },
                &RequestType::Completion(Arc::new(
                    serde_json::from_value(serde_json::json!({
                        "model": model_id,
                        "prompt": "hi",
                        "max_tokens": 8192,
                    }))
                    .expect("a completion request"),
                )),
            ),
            ..PairDemands::default()
        };
        let sides = || -> Result<(Vec<String>, Vec<String>), PdSelectionFailure> {
            let (mut prefill_urls, mut decode_urls) = (Vec::new(), Vec::new());
            for _ in 0..8 {
                let (prefill, decode, _) = stage.select_pd_pair(
                    model_id,
                    PlacementInputs::default(),
                    None,
                    None,
                    demand,
                )?;
                prefill_urls.push(prefill.url().to_string());
                decode_urls.push(decode.url().to_string());
            }
            for urls in [&mut prefill_urls, &mut decode_urls] {
                urls.sort();
                urls.dedup();
            }
            Ok((prefill_urls, decode_urls))
        };
        let both = |urls: [&str; 2]| urls.map(str::to_string).to_vec();
        let first = |urls: [&str; 2]| vec![urls[0].to_string()];

        assert_eq!(sides().ok(), Some((both(PREFILLS), both(DECODES))));

        decodes[1].set_models(card(4_096));
        assert_eq!(sides().ok(), Some((both(PREFILLS), both(DECODES))));

        assert!(worker_registry.refresh_models(&decodes[1], card(2_048)));
        assert_eq!(sides().ok(), Some((both(PREFILLS), first(DECODES))));

        assert!(worker_registry.refresh_models(&decodes[1], card(32_768)));
        assert!(worker_registry.refresh_models(&prefills[1], card(512)));
        assert_eq!(sides().ok(), Some((first(PREFILLS), both(DECODES))));

        assert!(worker_registry.refresh_models(&prefills[0], card(512)));
        match sides() {
            Err(PdSelectionFailure::Context(response)) => {
                assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            }
            Err(_) => panic!("a request no pair holds is the context refusal"),
            Ok(_) => panic!("a request no pair holds must not pair"),
        }
    }

    #[test]
    fn select_pd_pair_pairs_tokenspeed_zmq_engines() {
        let model_id = "test-model-tokenspeed-zmq";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let (prefill_url, decode_url) =
            register_zmq_pd_workers(&worker_registry, model_id, RuntimeType::TokenSpeed, 9200);
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));

        let (prefill, decode, _) = stage
            .select_pd_pair(
                model_id,
                PlacementInputs::default(),
                None,
                None,
                PairDemands::default(),
            )
            .expect("a TokenSpeed ZMQ PD pair should be selected");
        assert_eq!(prefill.url(), prefill_url);
        assert_eq!(decode.url(), decode_url);
    }

    #[test]
    fn grpc_selection_pins_by_header_key_under_override() {
        use crate::config::types::ManualAssignmentMode;

        let model_id = "test-model-rid-sticky";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for i in 0..2 {
            worker_registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", 8300 + i))
                        .model(ModelCard::new(model_id))
                        .worker_type(WorkerType::Regular)
                        .connection_mode(ConnectionMode::Grpc)
                        .health_config(no_health_check())
                        .build(),
                ))
                .unwrap();
        }
        let stage = WorkerSelectionStage::new(
            worker_registry,
            Arc::new(keyed(ManualAssignmentMode::Delegate)),
            WorkerSelectionMode::Regular,
            None,
        );

        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", "conversation-42".parse().unwrap());
        let pick = |headers: Option<&HeaderMap>, rid: &str| {
            let placed = regular_pick_under(&stage, model_id, headers, Some(rid));
            placed.worker().url().to_owned()
        };
        let first = pick(Some(&headers), "conv7_t1");
        for rid in ["request-2", "request-3", "request-4"] {
            let again = pick(Some(&headers), rid);
            assert_eq!(again, first, "follow-up must pin by header key");
        }
        let unkeyed = ["request-5", "request-6"].map(|rid| pick(None, rid));
        assert_ne!(unkeyed[0], unkeyed[1], "with no header, each id is a key");
        assert_eq!(pick(None, "request-6_t2"), unkeyed[1]);
    }

    #[test]
    fn classic_the_regular_selection_names_its_pool_to_the_policy() {
        use crate::policies::{as_cache_aware, test_support::hold_prompt};

        let model_id = "test-model-named-pool";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for i in 0..3 {
            worker_registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", 8350 + i))
                        .model(ModelCard::new(model_id))
                        .worker_type(WorkerType::Regular)
                        .connection_mode(ConnectionMode::Grpc)
                        .health_config(no_health_check())
                        .build(),
                ))
                .unwrap();
        }
        let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::cache_aware(
            0.5, 32, 1.1, 0, 4096,
        )));
        let pool = worker_registry.get_routing_pool(model_id, RoutingPool::GrpcPipelineRegular);
        assert_eq!(pool.len(), 3);
        let tokens = hold_prompt(&policy_registry, pool[0].as_ref());
        let default_policy = policy_registry.get_default_policy();
        let cache_aware = as_cache_aware(default_policy.as_ref()).expect("cache-aware by default");
        let stage = WorkerSelectionStage::new(
            worker_registry,
            policy_registry,
            WorkerSelectionMode::Regular,
            None,
        );
        let place = |filter: Option<CandidateFilter<'_>>| {
            stage
                .select_single_worker(
                    model_id,
                    None,
                    Some(&tokens),
                    None,
                    None,
                    None,
                    None,
                    filter,
                )
                .expect("a worker")
        };
        assert_eq!(place(None).url(), pool[0].url(), "the holder");
        place(None);
        assert_eq!(
            cache_aware.kept_tables(),
            (1, 0),
            "the pool's one table, by the list's name"
        );
        let anyone = |_: &dyn Worker| true;
        place(Some(&anyone));
        assert_eq!(
            cache_aware.kept_tables(),
            (1, 0),
            "a filter nobody fails narrows nothing"
        );
        let holder_url = pool[0].url().to_string();
        let not_the_holder = |worker: &dyn Worker| worker.url() != holder_url;
        place(Some(&not_the_holder));
        assert_eq!(
            cache_aware.kept_tables(),
            (1, 1),
            "a filtered list is nobody's"
        );
    }

    fn stage_and_policies(
        model_id: &str,
        workers: u16,
    ) -> (WorkerSelectionStage, Arc<PolicyRegistry>) {
        let worker_registry = Arc::new(WorkerRegistry::new());
        for i in 0..workers {
            worker_registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", 8360 + i))
                        .model(ModelCard::new(model_id))
                        .worker_type(WorkerType::Regular)
                        .connection_mode(ConnectionMode::Grpc)
                        .health_config(no_health_check())
                        .build(),
                ))
                .unwrap();
        }
        let policy_registry = Arc::new(engine_registry());
        let stage = WorkerSelectionStage::new(
            worker_registry,
            Arc::clone(&policy_registry),
            WorkerSelectionMode::Regular,
            None,
        );
        (stage, policy_registry)
    }

    fn regular_pick(stage: &WorkerSelectionStage, model_id: &str, rid: Option<&str>) -> Placed {
        regular_pick_under(stage, model_id, None, rid)
    }

    fn regular_pick_under(
        stage: &WorkerSelectionStage,
        model_id: &str,
        headers: Option<&HeaderMap>,
        rid: Option<&str>,
    ) -> Placed {
        stage
            .select_regular(
                model_id,
                ContextRequirements::default(),
                MediaDemands::NONE,
                None,
                None,
                None,
                None,
                headers,
                None,
                rid,
                None,
                None,
                &[],
                placement::Stated::nothing,
                placement::OwnPlacer(stage.policy_registry.engine()),
                None,
                None,
                None,
            )
            .expect("a worker")
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    mod under_controller {
        use smg_grand_central::{
            document::{DecodePick, PolicySpec, ProfileNames},
            engine::{fingerprint, Role, WireModes, WorkerId},
            service::{
                client::KEEPALIVE,
                controller::{Controller, Scope, State},
            },
            store::{GatewayId, HealthPolicy, LeaseState, MemoryStore, Registrant, WorkerFacts},
            tracking::ReleaseReason,
            worker_host::{Members, Objects},
        };
        use tokio::sync::oneshot;

        use super::*;
        use crate::{
            app_context::{
                worker_follower_tests::{
                    after_answer_wait, binding_the_tenant_alone, controller_config,
                    controller_shutdown, gateway_following, link, placed_without_controller,
                    proven_from_its_first_lead, tell_over, until, until_one_waits, Apart,
                    ANSWER_WAIT_MS, MODEL, PUSHED,
                },
                AppContext,
            },
            middleware::TenantRequestMeta,
            routers::{
                common::pd_admission::{self, Tried},
                grpc::context::LoadGuards,
            },
            tenant::TenantKey,
        };

        async fn controller_with_a_spec() -> (Controller, tempfile::NamedTempFile) {
            controller_holding(PUSHED[1]).await
        }

        async fn controller_holding(spec: &str) -> (Controller, tempfile::NamedTempFile) {
            let file = tempfile::NamedTempFile::new().expect("a spec file");
            std::fs::write(file.path(), spec).expect("the spec is written");
            let mut controller = Controller::bind(controller_config())
                .await
                .expect("the controller binds");
            controller
                .identity_as_told("gateway")
                .expect("a listener of the configuration");
            controller
                .spec_file(file.path())
                .await
                .expect("the controller takes the file's spec");
            (controller, file)
        }

        fn stage_of(app: &AppContext) -> WorkerSelectionStage {
            WorkerSelectionStage::new(
                Arc::clone(&app.worker_registry),
                Arc::clone(&app.policy_registry),
                WorkerSelectionMode::Regular,
                None,
            )
        }

        fn ctx_of(app: &AppContext, body: serde_json::Value) -> RequestContext {
            let mut ctx = prepared_ctx_of(Arc::clone(&app.worker_registry), None, body);
            ctx.input.model_id = MODEL.to_string();
            ctx
        }

        fn generate_ctx(app: &AppContext) -> RequestContext {
            ctx_of(app, serde_json::json!({"model": MODEL, "text": "Hello"}))
        }

        fn tell_engine(
            holder: &Objects<Members>,
            store: &Arc<MemoryStore>,
            url: &str,
            engine_kind: &str,
        ) {
            tell_side(holder, store, url, Role::Single, engine_kind);
        }

        fn tell_side(
            holder: &Objects<Members>,
            store: &Arc<MemoryStore>,
            url: &str,
            role: Role,
            engine_kind: &str,
        ) {
            tell_stated(holder, store, url, role, engine_kind, 0);
        }

        fn tell_numbered(
            holder: &Objects<Members>,
            store: &Arc<MemoryStore>,
            url: &str,
            role: Role,
            number: u32,
        ) {
            tell_stated(holder, store, url, role, "", number);
        }

        fn tell_stated(
            holder: &Objects<Members>,
            store: &Arc<MemoryStore>,
            url: &str,
            role: Role,
            engine_kind: &str,
            number: u32,
        ) {
            tell_labelled(holder, store, url, role, (engine_kind, number), None);
        }

        fn tell_labelled(
            holder: &Objects<Members>,
            store: &Arc<MemoryStore>,
            url: &str,
            role: Role,
            (engine_kind, number): (&str, u32),
            label: Option<(&str, &str)>,
        ) {
            let label = label.map(|(key, value)| (key.to_owned(), value.to_owned()));
            let mut stated = WorkerFacts {
                key: url.to_owned(),
                engine: url.to_owned(),
                incarnation: 1,
                role,
                models: vec![MODEL.to_owned()],
                dp_size: 1,
                wire_modes: WireModes::GRPC,
                engine_kind: engine_kind.to_owned(),
                labels: label.into_iter().collect(),
                health: HealthPolicy {
                    probes: false,
                    ..HealthPolicy::default()
                },
                ..WorkerFacts::default()
            };
            stated.demand_facts.runtime = number;
            let id = holder
                .upsert(store, stated, Registrant::Control)
                .expect("the controller's store takes the row")
                .id();
            let revision = holder.read_row(id).expect("the row stands").revision;
            holder.connect_row(store, id, revision);
        }

        fn selected(workers: Option<WorkerSelection>) -> Placed {
            match workers {
                Some(WorkerSelection::Single { worker }) => worker,
                _ => panic!("a single worker"),
            }
        }

        fn counted_for_the_controller(
            counted: &metrics_exporter_prometheus::PrometheusHandle,
        ) -> bool {
            let counted = counted.render();
            let mut selections = counted
                .lines()
                .filter(|line| line.starts_with("smg_worker_selection_total{"));
            selections.any(|line| line.contains("policy=\"controller\""))
        }

        async fn first_controller_pick<F: Future>(
            counted: &metrics_exporter_prometheus::PrometheusHandle,
            turn: &impl Fn() -> F,
        ) -> F::Output {
            tokio::time::timeout(Duration::from_secs(10), async {
                loop {
                    let pick = turn().await;
                    if counted_for_the_controller(counted) {
                        return pick;
                    }
                    drop(pick);
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("the controller places a request")
        }

        fn asks_timed(
            counted: &metrics_exporter_prometheus::PrometheusHandle,
            kind: &str,
        ) -> [u64; 2] {
            let page = counted.render();
            let kind = format!("kind=\"{kind}\"");
            let name = "smg_router_controller_ask_duration_seconds_count{";
            ["answered", "unanswered"].map(|outcome| {
                let label = format!("outcome=\"{outcome}\"");
                page.lines()
                    .filter(|line| line.starts_with(name) && line.contains(&kind))
                    .filter(|line| line.contains(&label))
                    .filter_map(|line| line.rsplit(' ').next()?.parse::<u64>().ok())
                    .sum()
            })
        }

        #[test]
        fn a_gateway_under_a_controller_asks_it_for_a_grpc_single_requests_worker() {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let counted = recorder.handle();
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("a runtime of one thread");
            metrics::with_local_recorder(&recorder, || {
                runtime.block_on(asked_then_left_alone(&counted));
            });
        }

        async fn asked_then_left_alone(counted: &metrics_exporter_prometheus::PrometheusHandle) {
            const URL: &str = "grpc://127.0.0.1:8391";
            let (controller, _spec) = controller_with_a_spec().await;
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                tell_over(&store, &holder, URL, Role::Single, MODEL, WireModes::GRPC);
                let app = gateway_following(address, URL).await;
                let stage = stage_of(&app);
                let turn = || async {
                    let mut ctx = generate_ctx(&app);
                    stage
                        .execute(&mut ctx)
                        .await
                        .expect("a worker for the model");
                    let placed = selected(ctx.state.workers.take());
                    assert_eq!(placed.url(), URL);
                    placed
                };
                let timed_turn = || async {
                    let [answered, unanswered] = asks_timed(counted, "single");
                    let pick = turn().await;
                    if counted_for_the_controller(counted) {
                        let after = asks_timed(counted, "single");
                        assert_eq!(after, [answered + 1, unanswered], "one single ask");
                    }
                    pick
                };
                let placed = first_controller_pick(counted, &timed_turn).await;
                placed.take_count().count();
                drop(placed);
                assert_eq!(placed_without_controller(&app, &[]), 0);

                stop.send(()).expect("the controller still serves");
                until("the session's end", || !link(&app).stands()).await;
                let before = asks_timed(counted, "single");
                let placed = turn().await;
                assert!(!placed.tells_end());
                placed.take_count().count();
                assert_eq!(placed_without_controller(&app, &[]), 1);
                assert_eq!(asks_timed(counted, "single"), before, "no ask leaves");
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        #[test]
        fn one_cancelled_single_ask_records_one_unanswered_round_trip() {
            counted_alone(|counted| {
                over_two_wires(move |app, stage| async move {
                    let asking = asking(&stage);
                    let ask = || {
                        let inputs = PlacementInputs::default();
                        let pool = RoutingPool::GrpcPipelineRegular;
                        let stated = placement::Stated::nothing();
                        asking.ask(&app.worker_registry, MODEL, pool, None, &inputs, stated)
                    };
                    drop(ask());
                    assert_eq!(asks_timed(&counted, "single"), [0, 0], "never polled");
                    assert!(ask().now_or_never().is_none(), "waiting for the answer");
                    assert_eq!(asks_timed(&counted, "single"), [0, 1]);
                })
            });
        }

        #[test]
        fn a_grpc_single_request_asked_of_a_controller_states_its_caller() {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let counted = recorder.handle();
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("a runtime of one thread");
            metrics::with_local_recorder(&recorder, || {
                runtime.block_on(asked_as_its_caller(&counted));
            });
        }

        async fn asked_as_its_caller(counted: &metrics_exporter_prometheus::PrometheusHandle) {
            const URL: &str = "grpc://127.0.0.1:8396";
            let spec = binding_the_tenant_alone("auth:acme");
            let (controller, _spec) = controller_holding(&spec).await;
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                tell_over(&store, &holder, URL, Role::Single, MODEL, WireModes::GRPC);
                let app = gateway_following(address, URL).await;
                let stage = stage_of(&app);
                let caller = |tenant: &str| TenantRequestMeta::new(TenantKey::new(tenant));
                let ctx_of = |tenant: &str| {
                    let mut ctx = generate_ctx(&app);
                    ctx.input.tenant_request_meta = Some(caller(tenant));
                    ctx
                };
                let acme = caller("auth:acme");
                until("the spec that binds the tenant", || {
                    let callers = app.policy_registry.callers();
                    let stated = callers.states(placement::Stated::nothing(), Some(&acme));
                    stated.tenant != 0
                })
                .await;

                let asked = async {
                    loop {
                        let mut ctx = ctx_of("auth:acme");
                        stage
                            .execute(&mut ctx)
                            .await
                            .expect("a worker for the tenant's request");
                        assert_eq!(selected(ctx.state.workers.take()).url(), URL);
                        if counted_for_the_controller(counted) {
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                };
                tokio::time::timeout(Duration::from_secs(10), asked)
                    .await
                    .expect("a placement of the controller's");

                let mut ctx = ctx_of("auth:other");
                let unbound = stage
                    .execute(&mut ctx)
                    .await
                    .expect_err("no binding takes another tenant's request");
                assert_eq!(unbound.status(), StatusCode::NOT_IMPLEMENTED);
                assert!(ctx.state.workers.is_none());
                stop.send(()).expect("the controller still serves");
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        const ON_WIRE: &str = "grpc://127.0.0.1:8393";
        const OFF_WIRE: &str = "grpc://127.0.0.1:8394";

        fn counted_alone<F: Future<Output = ()>>(
            turns: impl FnOnce(metrics_exporter_prometheus::PrometheusHandle) -> F,
        ) {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let counted = recorder.handle();
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("a runtime of one thread");
            metrics::with_local_recorder(&recorder, || runtime.block_on(turns(counted)));
        }

        async fn over_two_wires<F: Future<Output = ()>>(
            turns: impl FnOnce(Arc<AppContext>, WorkerSelectionStage) -> F,
        ) {
            let (controller, _spec) = controller_with_a_spec().await;
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                tell_engine(&holder, &store, ON_WIRE, "sglang");
                let app = gateway_following(address, ON_WIRE).await;
                tell_engine(&holder, &store, OFF_WIRE, "vllm");
                let both = || {
                    let workers = app.worker_registry.get_all();
                    workers.len() == 2 && workers.iter().all(|worker| worker.is_healthy())
                };
                until("the second worker the controller told", both).await;
                let stage = stage_of(&app);
                turns(app, stage).await;
                stop.send(()).expect("the controller still serves");
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        #[test]
        fn a_grpc_retry_pinned_to_its_wire_is_asked_of_its_controller() {
            counted_alone(|counted| {
                over_two_wires(move |app, stage| async move {
                    let _following = app;
                    let wire = grpc_wire(RuntimeType::Sglang);
                    let asked = async {
                        loop {
                            let mut ctx = dispatch_ctx(MODEL, wire);
                            stage
                                .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                                .await
                                .expect("a worker for the retry");
                            let placed = selected(ctx.workers.take());
                            assert_eq!(placed.url(), ON_WIRE, "on the retry's wire");
                            if counted_for_the_controller(&counted) {
                                break;
                            }
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                    };
                    tokio::time::timeout(Duration::from_secs(10), asked)
                        .await
                        .expect("a placement of the controller's");
                })
            });
        }

        #[test]
        fn a_grpc_first_attempt_pinned_to_a_wire_is_asked_of_its_controller() {
            counted_alone(|counted| {
                over_two_wires(move |app, stage| async move {
                    let asked = async {
                        loop {
                            let body = serde_json::json!({
                                "model": MODEL,
                                "text": "Hello",
                                "lora_path": "an-adapter",
                            });
                            let mut ctx = ctx_of(&app, body);
                            stage
                                .execute(&mut ctx)
                                .await
                                .expect("a worker for the pinned request");
                            let placed = selected(ctx.state.workers.take());
                            assert_eq!(placed.url(), ON_WIRE, "on the adapter's wire");
                            if counted_for_the_controller(&counted) {
                                break;
                            }
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                    };
                    tokio::time::timeout(Duration::from_secs(10), asked)
                        .await
                        .expect("a placement of the controller's");
                })
            });
        }

        #[tokio::test]
        async fn a_controllers_shed_is_a_grpc_single_requests_answer() {
            const OWN: &str = "grpc://127.0.0.1:8392";
            let (controller, _spec) = controller_with_a_spec().await;
            proven_from_its_first_lead(&controller);
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                let config = crate::config::RouterConfig {
                    grand_central: true,
                    grand_central_address: Some(address.to_string()),
                    ..crate::config::RouterConfig::default()
                };
                let app = AppContext::from_config(config, 60, None, None)
                    .await
                    .expect("the gateway starts");
                until("the session with the controller", || link(&app).stands()).await;
                let own = regular_worker(OWN, MODEL, UNLABELED);
                own.set_status(openai_protocol::worker::WorkerStatus::Ready);
                app.worker_registry
                    .register(own)
                    .expect("the gateway's registry takes the worker");
                let stage = stage_of(&app);

                let shed = async {
                    for _ in 0..1_000 {
                        let mut ctx = generate_ctx(&app);
                        match stage.execute(&mut ctx).await {
                            Err(refusal) => {
                                assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
                                return;
                            }
                            Ok(()) => {
                                assert_eq!(selected(ctx.state.workers.take()).url(), OWN);
                            }
                        }
                    }
                    panic!("the controller shed none of a thousand requests");
                };
                tokio::time::timeout(Duration::from_secs(10), shed)
                    .await
                    .expect("a shed of the controller's");

                stop.send(()).expect("the controller still serves");
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        #[tokio::test]
        async fn a_controllers_shed_is_the_answer_of_a_grpc_request_pinned_to_a_wire() {
            // Boxed: the turns below and the controller they run beside
            // make a future past the lint's bound.
            Box::pin(over_two_wires(|app, stage| async move {
                let workers = app.worker_registry.get_all();
                let on_wire = workers.iter().find(|worker| worker.url() == ON_WIRE);
                let on_wire = on_wire.expect("the gateway's own object of the wire's worker");
                let naming_an_adapter = || {
                    let body = serde_json::json!({
                        "model": MODEL,
                        "text": "Hello",
                        "lora_path": "an-adapter",
                    });
                    ctx_of(&app, body)
                };

                let first = async {
                    for _ in 0..64 {
                        let mut failures = 0;
                        while on_wire.circuit_breaker_can_execute() {
                            assert!(failures < 64, "the breaker opens");
                            on_wire.record_circuit_breaker_outcome(false);
                            failures += 1;
                        }
                        let mut ctx = naming_an_adapter();
                        let refused = stage.execute(&mut ctx).await;
                        let refused = refused.expect_err("the breaker refuses the wire's worker");
                        assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);

                        on_wire.reset_circuit_breaker();
                        let mut ctx = naming_an_adapter();
                        match stage.execute(&mut ctx).await {
                            Err(refusal) => return refusal,
                            Ok(()) => {
                                assert_eq!(selected(ctx.state.workers.take()).url(), ON_WIRE);
                            }
                        }
                    }
                    panic!("the controller shed none of sixty-four pinned requests");
                };
                let first = tokio::time::timeout(Duration::from_secs(10), first)
                    .await
                    .expect("a shed of the controller's");

                let wire = grpc_wire(RuntimeType::Sglang);
                let retry = async {
                    for _ in 0..1_000 {
                        let mut ctx = dispatch_ctx(MODEL, wire);
                        match stage.reselect(&mut ctx, &retained_plan(&[1, 2, 3])).await {
                            Err(refusal) => return refusal,
                            Ok(()) => {
                                assert_eq!(selected(ctx.workers.take()).url(), ON_WIRE);
                            }
                        }
                    }
                    panic!("the controller shed none of a thousand retries");
                };
                let retry = tokio::time::timeout(Duration::from_secs(10), retry)
                    .await
                    .expect("a shed of the controller's");

                for refusal in [first, retry] {
                    assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
                    assert_eq!(
                        error::extract_error_code_from_response(&refusal),
                        placement::NO_AVAILABLE_WORKERS_CODE
                    );
                }
            }))
            .await;
        }

        const QUEUE_BOUND_MS: u64 = 25;

        async fn refused_at_queue_bound(stage: &WorkerSelectionStage, body: serde_json::Value) {
            let turn = async {
                let accepted = Some(AcceptedAt::clock_now());
                let registry = Arc::clone(&stage.worker_registry);
                let mut ctx = prepared_ctx_of(registry, accepted, body);
                ctx.input.model_id = MODEL.to_string();
                let refused = stage
                    .execute(&mut ctx)
                    .await
                    .expect_err("the queue deadline precedes the controller wait");
                assert!(ctx.state.workers.is_none());
                assert!(ctx.state.pd_prefill_guard.is_none());
                refused
            };
            let refused = after_answer_wait(QUEUE_BOUND_MS, turn).await;
            assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                error::extract_error_code_from_response(&refused),
                SELECTION_QUEUE_TIMEOUT_ERROR_CODE
            );
        }

        #[tokio::test]
        async fn a_request_the_controllers_wait_carries_past_the_queue_bound_is_refused() {
            const URL: &str = "grpc://127.0.0.1:8395";
            carried_past_the_queue_bound(
                URL,
                |holder, store| tell_over(store, holder, URL, Role::Single, MODEL, WireModes::GRPC),
                serde_json::json!({"model": MODEL, "text": "Hello"}),
            )
            .await;
        }

        #[tokio::test]
        async fn a_pinned_first_attempt_the_wait_carries_past_the_queue_bound_is_refused() {
            const URL: &str = "grpc://127.0.0.1:8397";
            carried_past_the_queue_bound(
                URL,
                |holder, store| tell_engine(holder, store, URL, "sglang"),
                serde_json::json!({"model": MODEL, "text": "Hello", "lora_path": "an-adapter"}),
            )
            .await;
        }

        async fn carried_past_the_queue_bound(
            url: &str,
            tell: impl FnOnce(&Objects<Members>, &Arc<MemoryStore>),
            body: serde_json::Value,
        ) {
            let apart = Apart::serving(PUSHED[1].as_bytes().to_vec()).await;
            tell(&apart.holder, &apart.store);
            let app = gateway_following(apart.address, url).await;
            let stage = stage_of(&app).with_queue_timeout(Duration::from_millis(QUEUE_BOUND_MS));

            let let_go = apart.held().await;
            assert!(link(&app).stands());
            refused_at_queue_bound(&stage, body).await;

            let_go.send(()).expect("the controller's thread waits");
            apart.stopped().await;
        }

        #[tokio::test]
        async fn a_held_request_past_its_queue_bound_is_refused_with_its_tickets_wait_left() {
            const URL: &str = "grpc://127.0.0.1:8398";
            let spec = placement::hold::holding_spec(60_000, false);
            let pushed = spec.digest().expect("the spec's digest");
            let written = serde_json::to_vec(&spec).expect("the spec's text");
            let apart = Apart::serving(written).await;
            let (store, holder) = (&apart.store, &apart.holder);
            tell_over(store, holder, URL, Role::Single, MODEL, WireModes::GRPC);
            let app = gateway_following(apart.address, URL).await;
            let engine = app.policy_registry.engine().expect("the engine runs");
            let taken = || engine.spec().digest() == Some(pushed);
            until("the controller's spec in force", taken).await;
            let stage = stage_of(&app).with_queue_timeout(Duration::from_secs(1));
            let let_go = apart.held().await;
            assert!(link(&app).stands());

            let turn = || {
                Box::pin(async {
                    let accepted = Some(AcceptedAt::clock_now());
                    let body = serde_json::json!({"model": MODEL, "text": "Hello"});
                    let mut ctx = prepared_ctx_of(Arc::clone(&app.worker_registry), accepted, body);
                    ctx.input.model_id = MODEL.to_string();
                    let answered = stage.execute(&mut ctx).await;
                    (answered, ctx.state.workers.is_none())
                })
            };
            let (_refused_ahead, held) = until_one_waits(turn).await;
            // Half the time the link takes to drop a silent session, so a late refusal fails here.
            let at_the_bound = tokio::time::timeout(KEEPALIVE, held).await;
            let (refused, unplaced) = at_the_bound.expect("the bound's refusal, in time");
            let refused = refused.expect_err("a request held past the queue bound is refused");
            assert!(unplaced);
            assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                error::extract_error_code_from_response(&refused),
                SELECTION_QUEUE_TIMEOUT_ERROR_CODE
            );

            let_go.send(()).expect("the controller's thread waits");
            apart.stopped().await;
        }

        fn pair_spec() -> PolicySpec {
            PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets")
        }

        async fn controller_with_a_pair_spec() -> (Controller, tempfile::NamedTempFile) {
            controller_with_pair_spec(&pair_spec()).await
        }

        async fn controller_with_pair_spec(
            spec: &PolicySpec,
        ) -> (Controller, tempfile::NamedTempFile) {
            let written = serde_json::to_vec(spec);
            let file = tempfile::NamedTempFile::new().expect("a spec file");
            std::fs::write(file.path(), written.expect("the spec's text"))
                .expect("the spec is written");
            let mut controller = Controller::bind(controller_config())
                .await
                .expect("the controller binds");
            controller
                .identity_as_told("gateway")
                .expect("a listener of the configuration");
            controller
                .spec_file(file.path())
                .await
                .expect("the controller takes the file's spec");
            (controller, file)
        }

        fn tell_pair(store: &MemoryStore, holder: &Objects<Members>, pair: [&str; 2]) {
            tell_over(
                store,
                holder,
                pair[0],
                Role::Prefill,
                MODEL,
                WireModes::GRPC,
            );
            tell_over(store, holder, pair[1], Role::Decode, MODEL, WireModes::GRPC);
        }

        fn pair_stage_of(app: &AppContext) -> WorkerSelectionStage {
            WorkerSelectionStage::new(
                Arc::clone(&app.worker_registry),
                Arc::clone(&app.policy_registry),
                WorkerSelectionMode::PrefillDecode,
                None,
            )
        }

        async fn gateway_following_a_pair(
            address: std::net::SocketAddr,
            pair: [&str; 2],
        ) -> Arc<AppContext> {
            let config = crate::config::RouterConfig {
                grand_central: true,
                grand_central_address: Some(address.to_string()),
                grand_central_answer_wait_ms: ANSWER_WAIT_MS,
                ..crate::config::RouterConfig::default()
            };
            let app = AppContext::from_config(config, 60, None, None)
                .await
                .expect("the gateway starts");
            let app = Arc::new(app);
            let followed = || {
                let workers = app.worker_registry.get_all();
                let stands = |url: &&str| workers.iter().any(|w| w.url() == *url && w.is_healthy());
                workers.len() == 2 && pair.iter().all(stands)
            };
            until("the pair the controller told", followed).await;
            until("the session with the controller", || link(&app).stands()).await;
            app
        }

        async fn pair_spec_in_force(app: &AppContext) {
            pair_spec_in_force_for(app, &pair_spec()).await;
        }

        async fn pair_spec_in_force_for(app: &AppContext, spec: &PolicySpec) {
            let pushed = Some(spec.digest().expect("the presets' digest"));
            let engine = app.policy_registry.engine().expect("the engine runs");
            let in_force = || engine.spec().digest();
            let reached = async {
                while in_force() != pushed {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            };
            let waited = tokio::time::timeout(Duration::from_secs(20), reached).await;
            assert!(
                waited.is_ok(),
                "the controller's pair spec is {pushed:?}, the one in force {:?}, a session stands: {}",
                in_force(),
                link(app).stands()
            );
        }

        fn selected_pair(workers: Option<WorkerSelection>) -> (String, Placed) {
            match workers {
                Some(WorkerSelection::Disaggregated {
                    prefill, decode, ..
                }) => (prefill.url().to_owned(), decode),
                _ => panic!("a pair of workers"),
            }
        }

        #[test]
        fn a_gateway_under_a_controller_asks_it_for_a_grpc_pairs_workers() {
            counted_alone(a_pair_asked_then_left_alone);
        }

        async fn a_pair_asked_then_left_alone(
            counted: metrics_exporter_prometheus::PrometheusHandle,
        ) {
            const PAIR: [&str; 2] = ["grpc://127.0.0.1:8401", "grpc://127.0.0.1:8402"];
            let (controller, _spec) = controller_with_a_pair_spec().await;
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                tell_pair(&store, &holder, PAIR);
                let app = gateway_following_a_pair(address, PAIR).await;
                pair_spec_in_force(&app).await;
                let stage = pair_stage_of(&app);
                let turn = || async {
                    let mut ctx = generate_ctx(&app);
                    stage.execute(&mut ctx).await.expect("a pair for the model");
                    let ahead = ctx
                        .state
                        .pd_prefill_guard
                        .take()
                        .expect("the prefill's load");
                    let (prefill, decode) = selected_pair(ctx.state.workers.take());
                    assert_eq!([prefill.as_str(), decode.url()], PAIR);
                    (ahead, decode)
                };
                let timed_turn = || async {
                    let [answered, unanswered] = asks_timed(&counted, "pair");
                    let pick = turn().await;
                    if counted_for_the_controller(&counted) {
                        let after = asks_timed(&counted, "pair");
                        assert_eq!(after, [answered + 1, unanswered], "one pair ask");
                    }
                    pick
                };
                let (ahead, decode) = first_controller_pick(&counted, &timed_turn).await;
                let (load, count) = ahead.sent();
                count.count();
                drop((load, decode));
                assert_eq!(placed_without_controller(&app, &[]), 0);

                stop.send(()).expect("the controller still serves");
                until("the session's end", || !link(&app).stands()).await;
                let before = asks_timed(&counted, "pair");
                let (ahead, decode) = turn().await;
                assert!(!decode.tells_end());
                let (_load, count) = ahead.sent();
                count.count();
                assert_eq!(placed_without_controller(&app, &[]), 1);
                assert_eq!(asks_timed(&counted, "pair"), before, "no ask leaves");
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        #[test]
        fn one_cancelled_pair_ask_records_one_unanswered_round_trip() {
            counted_alone(|counted| {
                over_two_pairs(move |app, stage| async move {
                    let _following = app;
                    let mut asking = asking(&stage);
                    let inputs = PlacementInputs::default;
                    let stated = placement::Stated::nothing;
                    let none = |_: &PdPairIndex| Demands::default();
                    let ask = stage.ask_pd_pair(&mut asking, MODEL, inputs(), None, stated(), none);
                    drop(ask.expect("a pair"));
                    assert_eq!(asks_timed(&counted, "pair"), [0, 0], "never polled");
                    let ask = stage.ask_pd_pair(&mut asking, MODEL, inputs(), None, stated(), none);
                    assert!(
                        ask.expect("a pair").now_or_never().is_none(),
                        "waiting for the answer"
                    );
                    assert_eq!(asks_timed(&counted, "pair"), [0, 1]);
                })
            });
        }

        const ON_PAIR: [&str; 2] = ["grpc://127.0.0.1:8421", "grpc://127.0.0.1:8422"];
        const OFF_PAIR: [&str; 2] = ["grpc://127.0.0.1:8423", "grpc://127.0.0.1:8424"];

        async fn over_two_pairs<F: Future<Output = ()>>(
            turns: impl FnOnce(Arc<AppContext>, WorkerSelectionStage) -> F,
        ) {
            let (controller, _spec) = controller_with_a_pair_spec().await;
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                tell_side(&holder, &store, ON_PAIR[0], Role::Prefill, "sglang");
                tell_side(&holder, &store, ON_PAIR[1], Role::Decode, "sglang");
                let app = gateway_following_a_pair(address, ON_PAIR).await;
                tell_side(&holder, &store, OFF_PAIR[0], Role::Prefill, "vllm");
                tell_side(&holder, &store, OFF_PAIR[1], Role::Decode, "vllm");
                let all = || {
                    let workers = app.worker_registry.get_all();
                    workers.len() == 4 && workers.iter().all(|worker| worker.is_healthy())
                };
                until("the second pair the controller told", all).await;
                pair_spec_in_force(&app).await;
                let stage = pair_stage_of(&app);
                turns(app, stage).await;
                stop.send(()).expect("the controller still serves");
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        #[test]
        fn a_grpc_pairs_retry_pinned_to_its_wire_is_asked_of_its_controller() {
            counted_alone(|counted| {
                over_two_pairs(move |app, stage| async move {
                    let _following = app;
                    let wire = grpc_wire(RuntimeType::Sglang);
                    let asked = async {
                        loop {
                            let mut ctx = dispatch_ctx(MODEL, wire);
                            stage
                                .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                                .await
                                .expect("a pair for the retry");
                            let (prefill, decode) = selected_pair(ctx.workers.take());
                            assert_eq!(
                                [prefill.as_str(), decode.url()],
                                ON_PAIR,
                                "on the retry's wire"
                            );
                            if counted_for_the_controller(&counted) {
                                break;
                            }
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                    };
                    tokio::time::timeout(Duration::from_secs(10), asked)
                        .await
                        .expect("a placement of the controller's");
                })
            });
        }

        #[test]
        fn a_grpc_pairs_first_attempt_pinned_to_a_wire_is_asked_of_its_controller() {
            counted_alone(|counted| {
                over_two_pairs(move |app, stage| async move {
                    let asked = async {
                        loop {
                            let body = serde_json::json!({
                                "model": MODEL,
                                "text": "Hello",
                                "lora_path": "an-adapter",
                            });
                            let mut ctx = ctx_of(&app, body);
                            stage
                                .execute(&mut ctx)
                                .await
                                .expect("a pair for the pinned request");
                            let (prefill, decode) = selected_pair(ctx.state.workers.take());
                            assert_eq!(
                                [prefill.as_str(), decode.url()],
                                ON_PAIR,
                                "on the adapter's wire"
                            );
                            if counted_for_the_controller(&counted) {
                                break;
                            }
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                    };
                    tokio::time::timeout(Duration::from_secs(10), asked)
                        .await
                        .expect("a placement of the controller's");
                })
            });
        }

        #[tokio::test]
        async fn a_grpc_pairs_retry_read_by_two_numbers_is_the_gateways_own() {
            const PAIR: [&str; 2] = ["grpc://127.0.0.1:8403", "grpc://127.0.0.1:8404"];
            let (controller, _spec) = controller_with_a_pair_spec().await;
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                tell_numbered(&holder, &store, PAIR[0], Role::Prefill, 7);
                tell_numbered(&holder, &store, PAIR[1], Role::Decode, 0);
                let app = gateway_following_a_pair(address, PAIR).await;
                pair_spec_in_force(&app).await;
                let stage = pair_stage_of(&app);
                let pool = app
                    .worker_registry
                    .get_routing_pool(MODEL, RoutingPool::GrpcPrefill);
                let followed = pool.iter().next().expect("the followed prefill");
                let wire = grpc_wire(followed.metadata().spec.runtime_type);

                let plan = retained_plan(&[1, 2, 3]);
                for _ in 0..20 {
                    let mut ctx = dispatch_ctx(MODEL, wire);
                    let mut polls = 0;
                    {
                        let mut retried = std::pin::pin!(stage.reselect(&mut ctx, &plan));
                        let polled = std::future::poll_fn(|context| {
                            polls += 1;
                            retried.as_mut().poll(context)
                        });
                        polled.await.expect("a pair for the retry");
                    }
                    assert_eq!(polls, 1, "the retry waited for nobody");
                    let (prefill, decode) = selected_pair(ctx.workers.take());
                    assert_eq!([prefill.as_str(), decode.url()], PAIR);
                    assert!(
                        decode.tells_end(),
                        "the own engine's pair tells its end under the session"
                    );
                }

                stop.send(()).expect("the controller still serves");
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        #[tokio::test]
        async fn a_controllers_shed_is_a_grpc_pairs_answer() {
            let (controller, _spec) = controller_with_a_pair_spec().await;
            proven_from_its_first_lead(&controller);
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                let config = crate::config::RouterConfig {
                    grand_central: true,
                    grand_central_address: Some(address.to_string()),
                    ..crate::config::RouterConfig::default()
                };
                let app = AppContext::from_config(config, 60, None, None)
                    .await
                    .expect("the gateway starts");
                until("the session with the controller", || link(&app).stands()).await;
                // Where an answer is late the gateway decides by its spec: its own binds no pair.
                pair_spec_in_force(&app).await;
                let (prefills, decodes) = register_pd_workers(&app.worker_registry, MODEL, 1);
                let own = [prefills[0].as_str(), decodes[0].as_str()];
                let pool = app
                    .worker_registry
                    .get_routing_pool(MODEL, RoutingPool::GrpcPrefill);
                let prefill = pool.iter().next().expect("the gateway's own prefill");
                let stage = pd_stage(
                    Arc::clone(&app.worker_registry),
                    Arc::clone(&app.policy_registry),
                    Arc::new(PrefillAdmission::new(1, 0, Duration::from_secs(1))),
                );

                let shed = async {
                    for _ in 0..1_000 {
                        let mut ctx = generate_ctx(&app);
                        match stage.execute(&mut ctx).await {
                            Err(refusal) => {
                                assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
                                assert_eq!(
                                    error::extract_error_code_from_response(&refusal),
                                    placement::NO_AVAILABLE_WORKERS_CODE
                                );
                                assert!(ctx.state.workers.is_none());
                                assert!(ctx.state.pd_prefill_guard.is_none());
                                assert_eq!(prefill.load(), 0);
                                return;
                            }
                            Ok(()) => {
                                let (placed, decode) = selected_pair(ctx.state.workers.take());
                                assert_eq!([placed.as_str(), decode.url()], own);
                            }
                        }
                    }
                    panic!("the controller shed none of a thousand pairs");
                };
                tokio::time::timeout(Duration::from_secs(10), shed)
                    .await
                    .expect("a shed of the controller's");

                stop.send(()).expect("the controller still serves");
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        fn counted_as_new(app: &AppContext) -> u64 {
            let mut page = String::new();
            let engine = app.policy_registry.engine().expect("the engine runs");
            engine.render_series(&mut page);
            let rows = r#"smg_policy_admission_rate_limit_requests_total{admission="batch","#;
            let counts = page.lines().filter(|line| line.starts_with(rows));
            counts
                .filter_map(|line| line.rsplit(' ').next()?.parse::<u64>().ok())
                .sum()
        }

        fn selections_counted(
            recorder: &metrics_exporter_prometheus::PrometheusRecorder,
        ) -> (u64, u64) {
            let counted = recorder.handle().render();
            let selections = counted
                .lines()
                .filter(|line| line.starts_with("smg_worker_selection_total{"));
            let mut placed = (0, 0);
            for line in selections {
                let count = line.rsplit(' ').next().and_then(|count| count.parse().ok());
                let count: u64 = count.expect("a series line ends in its count");
                if line.contains("policy=\"controller\"") {
                    placed.0 += count;
                } else {
                    placed.1 += count;
                }
            }
            placed
        }

        fn judging_pair_spec() -> (PolicySpec, String) {
            let spec = PolicySpec::pair_presets("round_robin", "round_robin");
            let mut spec = spec.expect("the pair presets");
            let judging = serde_json::json!({
                "rate_limits": [{
                    "by": "admission",
                    "requests_per_minute": 600,
                    "mode": "count-only",
                }],
            });
            let judging = serde_json::from_value(judging).expect("an admission");
            spec.admissions.insert("batch".to_owned(), judging);
            spec.bindings[0].admission = Some("batch".to_owned());
            let written = serde_json::to_string(&spec).expect("the spec's text");
            (spec, written)
        }

        async fn one_pair_at_a_time(
            app: &AppContext,
            spec: &PolicySpec,
        ) -> (WorkerSelectionStage, Arc<PrefillAdmission>) {
            let pushed = spec.digest().expect("the spec's digest");
            let engine = app.policy_registry.engine().expect("the engine runs");
            let held = || engine.spec().digest() == Some(pushed);
            until("the controller's spec in force", held).await;
            let admission = Arc::new(PrefillAdmission::new(1, 1, Duration::from_secs(60)));
            let stage = pd_stage(
                Arc::clone(&app.worker_registry),
                Arc::clone(&app.policy_registry),
                Arc::clone(&admission),
            );
            (stage, admission)
        }

        async fn judged_behind(
            app: &AppContext,
            stage: &WorkerSelectionStage,
            admission: &PrefillAdmission,
            first: RequestContext,
            pair: [&str; 2],
        ) -> u64 {
            let before = counted_as_new(app);
            let mut second = generate_ctx(app);
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let arrived = {
                let turn = stage.execute(&mut second);
                let mut turn = std::pin::pin!(turn);
                let mut polled = std::future::poll_fn(|context| {
                    metrics::with_local_recorder(&recorder, || Future::poll(turn.as_mut(), context))
                });
                // Wait for the queued state and no clock: on a starved host a pair stands ahead of
                // its ask for longer than any wait.
                let queued = async {
                    while admission.queued_requests() == 0 {
                        let waits = tokio::time::timeout(Duration::from_millis(5), &mut polled);
                        assert!(
                            waits.await.is_err(),
                            "the next pair waits for the prefill's place"
                        );
                    }
                };
                tokio::time::timeout(Duration::from_secs(10), queued)
                    .await
                    .expect("the next pair in the admission's queue");
                let arrived = counted_as_new(app);

                drop(first);
                let placed = tokio::time::timeout(Duration::from_secs(10), &mut polled);
                let placed = placed.await.expect("the queued pair is decided");
                placed.expect("the queued pair is placed, not shed");
                assert_eq!(
                    counted_as_new(app),
                    arrived,
                    "the selection at the queue's head says that it asks again"
                );
                arrived
            };
            let (asked, own) = selections_counted(&recorder);
            assert!(
                asked == 0 && own > 0,
                "the selection at the queue's head is the gateway's own"
            );
            let (prefill, decode) = selected_pair(second.state.workers.take());
            assert_eq!([prefill.as_str(), decode.url()], pair);
            arrived - before
        }

        const ROUNDS: usize = 32;

        #[tokio::test]
        async fn a_controllers_answer_for_a_grpc_pair_behind_a_full_prefill_is_given_up() {
            const PAIR: [&str; 2] = ["grpc://127.0.0.1:8407", "grpc://127.0.0.1:8408"];
            let (spec, written) = judging_pair_spec();
            let (controller, _spec) = controller_holding(&written).await;
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                tell_pair(&store, &holder, PAIR);
                let app = gateway_following_a_pair(address, PAIR).await;
                let (stage, admission) = one_pair_at_a_time(&app, &spec).await;

                let mut in_time = false;
                for _ in 0..ROUNDS {
                    let the_controllers = async {
                        loop {
                            let mut ctx = generate_ctx(&app);
                            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new()
                                .build_recorder();
                            {
                                let turn = stage.execute(&mut ctx);
                                let mut turn = std::pin::pin!(turn);
                                let polled = std::future::poll_fn(|context| {
                                    metrics::with_local_recorder(&recorder, || {
                                        Future::poll(turn.as_mut(), context)
                                    })
                                });
                                polled.await.expect("a pair for the model");
                            }
                            let (asked, own) = selections_counted(&recorder);
                            if asked > 0 && own == 0 {
                                break ctx;
                            }
                            drop(ctx);
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                    };
                    let first = tokio::time::timeout(Duration::from_secs(10), the_controllers)
                        .await
                        .expect("a pair of the controller's");

                    let judged = judged_behind(&app, &stage, &admission, first, PAIR).await;
                    if judged == 0 {
                        in_time = true;
                        break;
                    }
                    assert_eq!(judged, 1, "a pair no answer reached in time");
                }
                assert!(in_time, "a round whose answer came in time");

                stop.send(()).expect("the controller still serves");
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        #[tokio::test]
        async fn a_grpc_pair_behind_a_full_prefill_no_answer_reaches_is_judged_once() {
            const PAIR: [&str; 2] = ["grpc://127.0.0.1:8419", "grpc://127.0.0.1:8420"];
            let (spec, written) = judging_pair_spec();
            let apart = Apart::serving(written.into_bytes()).await;
            tell_pair(&apart.store, &apart.holder, PAIR);
            let app = gateway_following_a_pair(apart.address, PAIR).await;
            let (stage, admission) = one_pair_at_a_time(&app, &spec).await;

            let let_go = apart.held().await;
            assert!(link(&app).stands());
            let mut first = generate_ctx(&app);
            stage
                .execute(&mut first)
                .await
                .expect("a pair for the model");
            let judged = judged_behind(&app, &stage, &admission, first, PAIR).await;
            assert_eq!(judged, 1, "the pair is judged once, as it arrives");

            let_go.send(()).expect("the controller's thread waits");
            apart.stopped().await;
        }

        fn decodes_counted_under(
            recorder: &metrics_exporter_prometheus::PrometheusRecorder,
        ) -> Vec<String> {
            let counted = recorder.handle().render();
            let decodes = counted.lines().filter(|line| {
                line.starts_with("smg_worker_selection_total{")
                    && line.contains("worker_type=\"decode\"")
            });
            let policy = |line: &str| {
                let (_, value) = line.split_once("policy=\"")?;
                Some(value.split_once('"')?.0.to_owned())
            };
            decodes.filter_map(policy).collect()
        }

        async fn sized_turn(
            app: &AppContext,
            stage: &WorkerSelectionStage,
            tokens: usize,
        ) -> ([String; 2], Vec<String>) {
            let mut ctx = generate_ctx(app);
            ctx.state.preparation = Some(PreparationOutput::Generate {
                original_text: None,
                token_ids: vec![7; tokens],
            });
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            {
                let turn = stage.execute(&mut ctx);
                let mut turn = std::pin::pin!(turn);
                let polled = std::future::poll_fn(|context| {
                    metrics::with_local_recorder(&recorder, || Future::poll(turn.as_mut(), context))
                });
                polled.await.expect("a pair for the model");
            }
            let (prefill, decode) = selected_pair(ctx.state.workers.take());
            let pair = [prefill, decode.url().to_owned()];
            (pair, decodes_counted_under(&recorder))
        }

        #[tokio::test]
        async fn a_pushed_spec_of_two_decode_profiles_beside_a_canary_decides_here_too() {
            const PAIR: [&str; 2] = ["grpc://127.0.0.1:8409", "grpc://127.0.0.1:8410"];
            let mut spec = pair_spec();
            let twin = spec.profiles["decode"].clone();
            for name in ["long-d", "next-d"] {
                spec.profiles.insert(name.into(), twin.clone());
            }
            let mut long = spec.bindings[0].clone();
            let sized = serde_json::json!({ "min": 8 });
            long.matcher.prompt_tokens = serde_json::from_value(sized).expect("a size's bounds");
            let Some(ProfileNames::Sides(sides)) = &mut long.profile else {
                panic!("a pair binding names its profiles by side");
            };
            sides.insert("decode".to_owned(), "long-d".to_owned());
            let canary = serde_json::json!({ "profile": { "decode": "next-d" }, "percent": 100 });
            long.canary = Some(serde_json::from_value(canary).expect("a canary"));
            spec.bindings.insert(0, long);
            let written = serde_json::to_string(&spec).expect("the spec's text");
            let (controller, _spec) = controller_holding(&written).await;
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                tell_pair(&store, &holder, PAIR);
                let app = gateway_following_a_pair(address, PAIR).await;
                let pushed = spec.digest().expect("the spec's digest");
                let engine = app.policy_registry.engine().expect("the engine runs");
                let held = || engine.spec().digest() == Some(pushed);
                until("the controller's spec in force", held).await;
                let stage = pair_stage_of(&app);
                let turn = |tokens: usize| {
                    let (app, stage) = (&app, &stage);
                    async move {
                        let (pair, counted) = sized_turn(app, stage, tokens).await;
                        assert_eq!(pair, PAIR);
                        counted
                    }
                };

                for tokens in [8, 7] {
                    let asked = async {
                        while turn(tokens).await != ["controller"] {
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                    };
                    tokio::time::timeout(Duration::from_secs(10), asked)
                        .await
                        .expect("a placement of the controller's");
                }

                stop.send(()).expect("the controller still serves");
                until("the session's end", || !link(&app).stands()).await;
                assert_eq!(turn(8).await, ["next-d"], "a long prompt is the canary's");
                assert_eq!(turn(7).await, ["decode"], "a short prompt is its binding's");
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        #[tokio::test]
        async fn a_controller_holds_a_long_prompts_pair_to_the_labels_of_its_binding() {
            const GOLD: [&str; 2] = ["grpc://127.0.0.1:8431", "grpc://127.0.0.1:8432"];
            const PLAIN: [&str; 2] = ["grpc://127.0.0.1:8433", "grpc://127.0.0.1:8434"];
            let mut spec = pair_spec();
            let gold = vec!["tier=gold".to_owned()];
            spec.view.labels.clone_from(&gold);
            let mut long = spec.bindings[0].clone();
            let sized = serde_json::json!({ "min": 8 });
            long.matcher.prompt_tokens = serde_json::from_value(sized).expect("a size's bounds");
            long.labels = gold;
            spec.bindings.insert(0, long);
            let written = serde_json::to_string(&spec).expect("the spec's text");
            let (controller, _spec) = controller_holding(&written).await;
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                tell_pair(&store, &holder, PLAIN);
                let app = gateway_following_a_pair(address, PLAIN).await;
                for (url, role) in GOLD.into_iter().zip([Role::Prefill, Role::Decode]) {
                    tell_labelled(&holder, &store, url, role, ("", 0), Some(("tier", "gold")));
                }
                let all = || {
                    let workers = app.worker_registry.get_all();
                    workers.len() == 4 && workers.iter().all(|worker| worker.is_healthy())
                };
                until("the labelled pair the controller told", all).await;
                let pushed = spec.digest().expect("the spec's digest");
                let engine = app.policy_registry.engine().expect("the engine runs");
                let held = || engine.spec().digest() == Some(pushed);
                until("the controller's spec in force", held).await;
                let stage = pair_stage_of(&app);

                let long = async {
                    let mut answered = 0;
                    while answered < 4 {
                        let (pair, counted) = sized_turn(&app, &stage, 8).await;
                        assert_eq!(pair, GOLD, "a long prompt's pair");
                        if counted == ["controller"] {
                            answered += 1;
                        } else {
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                    }
                };
                tokio::time::timeout(Duration::from_secs(10), long)
                    .await
                    .expect("four long pairs of the controller's");

                let short = async {
                    let mut sides: [Vec<String>; 2] = Default::default();
                    while sides.iter().any(|side| side.len() < 2) {
                        let (pair, counted) = sized_turn(&app, &stage, 7).await;
                        if counted != ["controller"] {
                            tokio::time::sleep(Duration::from_millis(5)).await;
                            continue;
                        }
                        for (side, url) in sides.iter_mut().zip(pair) {
                            if !side.contains(&url) {
                                side.push(url);
                            }
                        }
                    }
                };
                tokio::time::timeout(Duration::from_secs(10), short)
                    .await
                    .expect("short pairs of the controller's on both workers of each side");

                stop.send(()).expect("the controller still serves");
                until("the session's end", || !link(&app).stands()).await;
                for turn in 0..4 {
                    let (pair, counted) = sized_turn(&app, &stage, 8).await;
                    assert_eq!(pair, GOLD, "the gateway's own engine, turn {turn}");
                    assert_eq!(counted, ["decode"], "turn {turn}");
                }
                let mut sides: [Vec<String>; 2] = Default::default();
                for _ in 0..4 {
                    let (pair, _) = sized_turn(&app, &stage, 7).await;
                    for (side, url) in sides.iter_mut().zip(pair) {
                        side.push(url);
                    }
                }
                for mut side in sides {
                    side.sort_unstable();
                    side.dedup();
                    assert_eq!(side.len(), 2, "a short prompt takes both in turn");
                }
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        #[tokio::test]
        async fn a_pair_the_controllers_wait_carries_past_the_queue_bound_is_refused() {
            const PAIR: [&str; 2] = ["grpc://127.0.0.1:8405", "grpc://127.0.0.1:8406"];
            let spec = serde_json::to_vec(&pair_spec()).expect("the pair spec");
            let apart = Apart::serving(spec).await;
            tell_pair(&apart.store, &apart.holder, PAIR);
            let app = gateway_following_a_pair(apart.address, PAIR).await;
            pair_spec_in_force(&app).await;
            let stage = pd_stage(
                Arc::clone(&app.worker_registry),
                Arc::clone(&app.policy_registry),
                Arc::new(PrefillAdmission::new(1, 0, Duration::from_secs(1))),
            )
            .with_queue_timeout(Duration::from_millis(QUEUE_BOUND_MS));
            let pool = app
                .worker_registry
                .get_routing_pool(MODEL, RoutingPool::GrpcPrefill);
            let prefill = pool.iter().next().expect("the followed prefill");

            let let_go = apart.held().await;
            assert!(link(&app).stands());
            let body = serde_json::json!({"model": MODEL, "text": "Hello"});
            refused_at_queue_bound(&stage, body).await;
            assert_eq!(prefill.load(), 0);

            let_go.send(()).expect("the controller's thread waits");
            let mut ctx = generate_ctx(&app);
            stage
                .execute(&mut ctx)
                .await
                .expect("the next pair can take the only prefill slot");
            let (admitted, decode) = selected_pair(ctx.state.workers.take());
            assert_eq!([admitted.as_str(), decode.url()], PAIR);

            apart.stopped().await;
        }

        async fn controller_picking_the_decode_later() -> (Controller, tempfile::NamedTempFile) {
            let spec = PolicySpec::pair_presets("round_robin", "round_robin");
            let mut spec = spec.expect("the pair presets");
            spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
            spec.explain.sample = 1;
            let written = serde_json::to_string(&spec).expect("the spec's text");
            controller_holding(&written).await
        }

        fn tell_row(
            holder: &Objects<Members>,
            store: &Arc<MemoryStore>,
            url: &str,
            role: Role,
        ) -> WorkerId {
            let stated = WorkerFacts {
                key: url.to_owned(),
                engine: url.to_owned(),
                incarnation: 1,
                role,
                models: vec![MODEL.to_owned()],
                dp_size: 1,
                wire_modes: WireModes::GRPC,
                health: HealthPolicy {
                    probes: false,
                    ..HealthPolicy::default()
                },
                ..WorkerFacts::default()
            };
            let id = holder
                .upsert(store, stated, Registrant::Control)
                .expect("the controller's store takes the row")
                .id();
            let revision = holder.read_row(id).expect("the row stands").revision;
            holder.connect_row(store, id, revision);
            id
        }

        fn counted_on(holder: &Objects<Members>, row: WorkerId) -> usize {
            let object = holder.object(row);
            let object = object.expect("the controller holds the row's object");
            let worker = holder.registry().get(&object);
            worker.expect("the object stands").load()
        }

        async fn later_in_force(app: &AppContext) {
            let engine = app.policy_registry.engine().expect("the engine runs");
            let later = || engine.spec().decode_pick() == DecodePick::AfterPrefill;
            until("the controller's spec in force", later).await;
        }

        fn asking(stage: &WorkerSelectionStage) -> placement::Asking {
            match stage.decode_decider() {
                placement::Decider::Controller(asking) => asking,
                placement::Decider::Here(_) => panic!("the gateway is under a controller"),
            }
        }

        fn followed_wire(app: &AppContext) -> WireConstraint {
            let pool = app
                .worker_registry
                .get_routing_pool(MODEL, RoutingPool::GrpcPrefill);
            let followed = pool.iter().next().expect("the followed prefill");
            grpc_wire(followed.metadata().spec.runtime_type)
        }

        struct Turn {
            workers: WorkerSelection,
            prefill: PrefillAhead,
            routing: RoutingSnapshot,
        }

        async fn turn_of(
            stage: &WorkerSelectionStage,
            app: &AppContext,
            rid: Option<&str>,
        ) -> Turn {
            let mut ctx = generate_ctx(app);
            states_rid(&mut ctx, rid);
            stage.execute(&mut ctx).await.expect("a pair for the model");
            Turn {
                workers: ctx.state.workers.take().expect("the selection"),
                prefill: ctx
                    .state
                    .pd_prefill_guard
                    .take()
                    .expect("the prefill's load"),
                routing: ctx.state.routing_snapshot.take().expect("the snapshot"),
            }
        }

        fn states_rid(ctx: &mut RequestContext, rid: Option<&str>) {
            let RequestType::Generate(request) = &mut ctx.input.request_type else {
                panic!("a generate request");
            };
            Arc::make_mut(request).rid = rid.map(str::to_owned);
        }

        fn request_again<'a>(
            routing: &'a RoutingSnapshot,
            ledger: &'a AttemptLedger,
            wire: WireConstraint,
        ) -> RequestAgain<'a> {
            RequestAgain {
                model_id: MODEL,
                routing,
                headers: None,
                tokens: &[1, 2, 3],
                prefill_prompt_tokens: 0,
                wire,
                tried: &[],
                attempt: None,
                ledger,
                claimed: false,
            }
        }

        #[test]
        fn a_grpc_pairs_later_decode_is_asked_of_its_controller() {
            counted_alone(a_later_decode_asked);
        }

        async fn a_later_decode_asked(counted: metrics_exporter_prometheus::PrometheusHandle) {
            const PAIR: [&str; 2] = ["grpc://127.0.0.1:8411", "grpc://127.0.0.1:8412"];
            let (controller, _spec) = controller_picking_the_decode_later().await;
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                let rows = [
                    tell_row(&holder, &store, PAIR[0], Role::Prefill),
                    tell_row(&holder, &store, PAIR[1], Role::Decode),
                ];
                let app = gateway_following_a_pair(address, PAIR).await;
                later_in_force(&app).await;
                let stage = pair_stage_of(&app);
                let asking = asking(&stage);
                let encode_stage = WorkerSelectionStage::new(
                    Arc::clone(&app.worker_registry),
                    Arc::clone(&app.policy_registry),
                    WorkerSelectionMode::EncodePrefillDecode,
                    None,
                );
                let asked = matches!(
                    encode_stage.decode_decider(),
                    placement::Decider::Controller(_)
                );
                assert!(asked, "the encode stage names the controller too");
                let wire = followed_wire(&app);
                let ledger = AttemptLedger::default();
                let read = || rows.map(|row| counted_on(&holder, row));

                let kept = async {
                    let mut placed = 0;
                    while placed < 4 {
                        until("the controller's counts to stand at none", || {
                            read() == [0, 0]
                        })
                        .await;
                        let Turn {
                            workers,
                            prefill,
                            routing,
                        } = turn_of(&stage, &app, None).await;
                        let decode = workers.decode().expect("a pair's decode");
                        assert_eq!(decode.url(), PAIR[1]);
                        let _sent = prefill.sent();
                        let mut guards = LoadGuards::behind_prefill(&workers, None, 1);
                        let request = request_again(&routing, &ledger, wire);
                        let [answered, unanswered] = asks_timed(&counted, "decode");
                        let Some(wait) = stage.ask_decode(&asking, &request, decode) else {
                            continue;
                        };
                        let asked = wait.await;
                        let after = asks_timed(&counted, "decode");
                        // A late booking can still be visible until its release arrives.
                        if after == [answered, unanswered + 1] || read() != [1, 1] {
                            continue;
                        }
                        assert_eq!(after, [answered + 1, unanswered], "one decode ask");
                        let mut moved = None;
                        guards.map_decode(|ahead| {
                            let (decode, guard) =
                                stage.decode_placed(&asking, &request, decode, ahead, asked);
                            moved = decode;
                            guard
                        });
                        assert!(moved.is_none(), "the decode named again stands");
                        assert_eq!(read(), [1, 1], "the answer placed keeps its issue");
                        guards.map_decode(|ahead| decode.sent(ahead));
                        assert_eq!(read(), [1, 1], "the decode's send books nothing more");
                        placed += 1;
                    }
                };
                tokio::time::timeout(Duration::from_secs(20), kept)
                    .await
                    .expect("the controller names the pair's decode again");
                until("the pairs' ends to leave the controller's counts", || {
                    read() == [0, 0]
                })
                .await;
                stop.send(()).expect("the controller still serves");
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        #[tokio::test]
        async fn a_decode_the_attempt_ledger_excludes_is_given_back_to_the_controller() {
            const PAIR: [&str; 2] = ["grpc://127.0.0.1:8417", "grpc://127.0.0.1:8418"];
            let (controller, _spec) = controller_picking_the_decode_later().await;
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                let rows = [
                    tell_row(&holder, &store, PAIR[0], Role::Prefill),
                    tell_row(&holder, &store, PAIR[1], Role::Decode),
                ];
                let app = gateway_following_a_pair(address, PAIR).await;
                later_in_force(&app).await;
                let stage = pair_stage_of(&app);
                let asking = asking(&stage);
                let wire = followed_wire(&app);
                let read = || rows.map(|row| counted_on(&holder, row));

                let released = async {
                    loop {
                        until("the controller's counts to stand at none", || {
                            read() == [0, 0]
                        })
                        .await;
                        let Turn {
                            workers,
                            prefill,
                            routing,
                        } = turn_of(&stage, &app, None).await;
                        let decode = workers.decode().expect("a pair's decode");
                        let _sent = prefill.sent();
                        let mut guards = LoadGuards::behind_prefill(&workers, None, 1);
                        let ledger = AttemptLedger::default();
                        let mut failure = error::internal_error("engine_failure", "engine failure");
                        mark_upstream_answer(&mut failure);
                        ledger.settle(&mut failure, [decode.worker()], []);
                        let request = request_again(&routing, &ledger, wire);
                        let Some(wait) = stage.ask_decode(&asking, &request, decode) else {
                            continue;
                        };
                        let asked = wait.await;
                        if read() != [1, 1] {
                            continue;
                        }
                        let mut moved = None;
                        guards.map_decode(|ahead| {
                            let (decode, guard) =
                                stage.decode_placed(&asking, &request, decode, ahead, asked);
                            moved = decode;
                            guard
                        });
                        assert!(moved.is_none(), "the first decode stands");
                        until("the release of what the answer issued", || read() == [1, 0]).await;
                        break;
                    }
                };
                tokio::time::timeout(Duration::from_secs(20), released)
                    .await
                    .expect("the controller answers a decode call");
                until("the pair let go to leave the controller's counts", || {
                    read() == [0, 0]
                })
                .await;
                stop.send(()).expect("the controller still serves");
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        #[tokio::test]
        async fn a_grpc_pair_that_leaves_inside_the_wait_leaves_nothing_at_its_controller() {
            const PAIR: [&str; 2] = ["grpc://127.0.0.1:8413", "grpc://127.0.0.1:8414"];
            let (controller, _spec) = controller_picking_the_decode_later().await;
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                let rows = [
                    tell_row(&holder, &store, PAIR[0], Role::Prefill),
                    tell_row(&holder, &store, PAIR[1], Role::Decode),
                ];
                let app = gateway_following_a_pair(address, PAIR).await;
                later_in_force(&app).await;
                let stage = pair_stage_of(&app);
                let asking = asking(&stage);
                let wire = followed_wire(&app);
                let ledger = AttemptLedger::default();
                let read = || rows.map(|row| counted_on(&holder, row));
                let own = PAIR.map(|url| {
                    let own = app.worker_registry.get_by_url(url);
                    own.expect("the gateway follows the worker")
                });

                let left = async {
                    loop {
                        until("the controller's counts to stand at none", || {
                            read() == [0, 0]
                        })
                        .await;
                        let Turn {
                            workers,
                            prefill,
                            routing,
                        } = turn_of(&stage, &app, None).await;
                        let decode = workers.decode().expect("a pair's decode");
                        let sent = prefill.sent();
                        let guards = LoadGuards::behind_prefill(&workers, None, 1);
                        let request = request_again(&routing, &ledger, wire);
                        let Some(mut wait) = stage.ask_decode(&asking, &request, decode) else {
                            continue;
                        };
                        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
                        if Future::poll(wait.as_mut(), &mut context).is_ready() {
                            continue;
                        }
                        drop(wait);
                        drop((guards, sent));
                        drop(workers);
                        break;
                    }
                };
                tokio::time::timeout(Duration::from_secs(20), left)
                    .await
                    .expect("a pair of the controller's waits for its decode's answer");
                until(
                    "the pair's leaving to clear the controller's counts",
                    || read() == [0, 0],
                )
                .await;
                assert_eq!(own.each_ref().map(|worker| worker.load()), [0, 0]);
                stop.send(()).expect("the controller still serves");
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        #[tokio::test]
        async fn a_grpc_pairs_decode_call_states_the_id_its_pairs_ask_stated() {
            const PAIR: [&str; 2] = ["grpc://127.0.0.1:8415", "grpc://127.0.0.1:8416"];
            const OWN_ID: &str = "conversation-1_t2";
            const KEPT: &str = "conversation-2_t1";
            const STATED: &str = "conversation-3_t1";
            const ALONE: &str = "conversation-4_t1";
            fn id_stated(call: placement::DecodeCall<'_>) -> (Option<String>, bool) {
                let inputs = call.inputs;
                (inputs.rid.map(str::to_owned), inputs.rid_key.is_some())
            }
            let (controller, _spec) = controller_picking_the_decode_later().await;
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                tell_pair(&store, &holder, PAIR);
                let app = gateway_following_a_pair(address, PAIR).await;
                later_in_force(&app).await;
                let engine = app.policy_registry.engine().expect("the engine runs");
                let stage = pair_stage_of(&app);
                let wire = followed_wire(&app);
                let ledger = AttemptLedger::default();
                let no_key = app.policy_registry.derive_rid_key(Some(OWN_ID)).is_none();
                assert!(no_key, "the sticky override is off");

                let Turn {
                    workers,
                    prefill,
                    routing,
                } = turn_of(&stage, &app, Some(OWN_ID)).await;
                assert_eq!(routing.rid.as_deref(), Some(OWN_ID));
                let decode = workers.decode().expect("a pair's decode");
                let request = request_again(&routing, &ledger, wire);
                let (stated, _) = stage.decode_call(&request, decode, id_stated);
                assert_eq!(stated, (Some(OWN_ID.to_owned()), false));
                drop((prefill, workers));
                let mut ctx = generate_ctx(&app);
                states_rid(&mut ctx, Some(OWN_ID));
                let refused = stage_of(&app).execute(&mut ctx).await;
                assert!(refused.is_err(), "the gateway follows a pair alone");
                let kept = ctx.state.routing_snapshot.take().expect("the snapshot");
                assert_eq!(kept.rid, None, "the regular stage keeps no id");

                let states = PlacementInputs {
                    rid: Some(STATED),
                    ..PlacementInputs::default()
                };
                let demand = PairDemands::new(false, false);
                let nothing = placement::Stated::nothing;
                let placed = stage.placed_pd_pair(MODEL, states, Some(wire), None, demand, nothing);
                drop(placed.expect("the gateway's own engine places the pair"));
                assert!(engine.explained(STATED.as_bytes()).is_some());
                let mut ctx = dispatch_ctx(MODEL, wire);
                ctx.routing.rid = Some(KEPT.to_owned());
                stage
                    .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                    .await
                    .expect("a pair for the retry");
                assert!(
                    engine.explained(KEPT.as_bytes()).is_none(),
                    "a retry states none of an id kept for a decode's call"
                );
                assert_eq!(ctx.routing.rid, None, "the retry drops that id");
                let retried = ctx.workers.as_ref().expect("the retry's pair");
                let decode = retried.decode().expect("a pair's decode");
                let request = request_again(&ctx.routing, &ledger, wire);
                let (stated, _) = stage.decode_call(&request, decode, id_stated);
                assert_eq!(stated, (None, false), "nor does its decode's call");
                drop(ctx);

                stop.send(()).expect("the controller still serves");
                until("the session's end", || !link(&app).stands()).await;
                let Turn {
                    workers,
                    prefill,
                    routing,
                } = turn_of(&stage, &app, Some(ALONE)).await;
                assert_eq!(routing.rid.as_deref(), Some(ALONE));
                assert!(engine.explained(ALONE.as_bytes()).is_some());
                let decode = workers.decode().expect("a pair's decode");
                assert!(decode.owed_behind_prefill(), "the decode stands chosen");
                let _sent = prefill.sent();
                let mut guards = LoadGuards::behind_prefill(&workers, None, 1);
                let request = request_again(&routing, &ledger, wire);
                let (stated, _) = stage.decode_call(&request, decode, id_stated);
                let own = (Some(ALONE.to_owned()), false);
                assert_eq!(stated, own, "its decode's call states that id too");
                let asking = asking(&stage);
                let wait = stage.ask_decode(&asking, &request, decode);
                let mut wait = wait.expect("the decode stands chosen");
                let mut context = std::task::Context::from_waker(std::task::Waker::noop());
                let asked = Future::poll(wait.as_mut(), &mut context);
                let std::task::Poll::Ready(asked) = asked else {
                    panic!("the first half of the engine's own pair asks nothing");
                };
                let mut moved = None;
                guards.map_decode(|ahead| {
                    let (decode, guard) =
                        stage.decode_placed(&asking, &request, decode, ahead, asked);
                    moved = decode;
                    guard
                });
                assert!(
                    moved.is_none(),
                    "the engine's own call keeps the first decode"
                );
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        fn tell_decode_window(
            holder: &Objects<Members>,
            store: &Arc<MemoryStore>,
            url: &str,
            window: &str,
        ) {
            tell_labelled(
                holder,
                store,
                url,
                Role::Decode,
                ("sglang", 0),
                Some(("max_running_requests", window)),
            );
        }

        fn gateway_id(app: &AppContext) -> GatewayId {
            let name = app.stated_name.as_deref().expect("stated gateway name");
            GatewayId(fingerprint(name.as_bytes()))
        }

        const TEST_ANSWER_WAIT: Duration = Duration::from_secs(5);

        async fn execute_recorded(
            stage: &WorkerSelectionStage,
            ctx: &mut RequestContext,
        ) -> Result<(u64, u64), Response> {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let turn = placement::controller_answers_within(TEST_ANSWER_WAIT, stage.execute(ctx));
            let mut turn = std::pin::pin!(turn);
            let outcome = std::future::poll_fn(|cx| {
                metrics::with_local_recorder(&recorder, || Future::poll(turn.as_mut(), cx))
            })
            .await;
            outcome.map(|()| selections_counted(&recorder))
        }

        async fn reselect_recorded(
            stage: &WorkerSelectionStage,
            ctx: &mut DispatchContext,
            plan: &ExecutionPlan,
        ) -> Result<(u64, u64), Response> {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let turn =
                placement::controller_answers_within(TEST_ANSWER_WAIT, stage.reselect(ctx, plan));
            let mut turn = std::pin::pin!(turn);
            let outcome = std::future::poll_fn(|cx| {
                metrics::with_local_recorder(&recorder, || Future::poll(turn.as_mut(), cx))
            })
            .await;
            outcome.map(|()| selections_counted(&recorder))
        }

        async fn poll_pending<F: Future>(future: &mut std::pin::Pin<&mut F>) -> bool {
            use std::task::Poll;
            std::future::poll_fn(|cx| Poll::Ready(future.as_mut().poll(cx).is_pending())).await
        }

        const DISPATCH_TTL: Duration = Duration::from_secs(5);

        async fn released_before_ttl(
            what: &str,
            store: &MemoryStore,
            gw: GatewayId,
            issued_at: Instant,
        ) {
            const BEFORE_TTL: Duration = Duration::from_secs(2);
            tokio::time::timeout(BEFORE_TTL, until(what, || store.live(gw) == 0))
                .await
                .unwrap_or_else(|_| panic!("{what}: did not release within {BEFORE_TTL:?}"));
            assert!(
                issued_at.elapsed() < DISPATCH_TTL,
                "{what}: elapsed {:?} reached DISPATCH_TTL",
                issued_at.elapsed()
            );
        }

        #[test]
        fn a_grpc_pair_keeps_its_controller_decision_when_local_decode_window_is_full() {
            counted_alone(|counted| async move {
                const PAIR: [&str; 2] = ["grpc://127.0.0.1:8441", "grpc://127.0.0.1:8442"];
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let (controller, _spec) = controller_with_a_pair_spec().await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_side(&holder, &store, PAIR[0], Role::Prefill, "sglang");
                    tell_decode_window(&holder, &store, PAIR[1], "1");
                    let app = gateway_following_a_pair(address, PAIR).await;
                    pair_spec_in_force(&app).await;
                    let stage = pair_stage_of(&app);
                    let decode_worker = app.worker_registry.get_by_url(PAIR[1]).expect("decode");
                    assert_eq!(
                        pd_admission::admission_window(decode_worker.as_ref()),
                        Some(1)
                    );

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm pair");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;
                    let before_any = placed_without_controller(&app, &[]);

                    let Tried::Claimed(occupying) =
                        pd_admission::try_admit_decode(&decode_worker, 1)
                    else {
                        panic!("occupying decode slot");
                    };
                    assert!(!pd_admission::has_free_room(decode_worker.as_ref()));

                    let mut ctx = generate_ctx(&app);
                    let (asked, own) = execute_recorded(&stage, &mut ctx)
                        .await
                        .expect("pair kept while decode window full");
                    assert!(
                        asked > 0 && own == 0,
                        "kept controller pick: ({asked}, {own})"
                    );
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""]),
                        0
                    );
                    assert_eq!(placed_without_controller(&app, &[]), before_any);
                    assert_eq!(store.live(gw), 1);

                    let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                    let (prefill, decode) = selected_pair(ctx.state.workers.take());
                    assert_eq!([prefill.as_str(), decode.url()], PAIR);
                    assert!(decode.tells_end());

                    let claim = {
                        let mut wait = std::pin::pin!(pd_admission::admit_decode(
                            decode.worker(),
                            || None,
                            MODEL,
                            1
                        ));
                        assert!(poll_pending(&mut wait).await);
                        assert_eq!(decode.worker().pd_waiting_rooms(), 1);
                        assert_eq!(store.live(gw), 1);

                        drop(occupying);
                        tokio::time::timeout(Duration::from_secs(5), wait)
                            .await
                            .expect("wakes when decode slot frees")
                            .expect("admitted")
                            .expect("claim")
                    };
                    assert_eq!(decode.worker().pd_admitted(), 1);
                    assert_eq!(decode.worker().pd_waiting_rooms(), 0);

                    let (prefill_guard, count) = ahead.sent();
                    count.count();
                    let decode_guard = decode.guard(None);
                    drop((prefill_guard, decode_guard, claim, decode));
                    until("controller lease released after completion", || {
                        store.live(gw) == 0
                    })
                    .await;
                    assert_eq!(decode_worker.pd_admitted(), 0);
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""]),
                        0
                    );

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn a_cancelled_or_timed_out_pd_admission_wait_releases_the_controller_lease() {
            counted_alone(|counted| async move {
                const PAIR: [&str; 2] = ["grpc://127.0.0.1:8443", "grpc://127.0.0.1:8444"];
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let (controller, _spec) = controller_with_a_pair_spec().await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_side(&holder, &store, PAIR[0], Role::Prefill, "sglang");
                    tell_decode_window(&holder, &store, PAIR[1], "1");
                    let app = gateway_following_a_pair(address, PAIR).await;
                    pair_spec_in_force(&app).await;
                    let stage = pair_stage_of(&app);
                    let decode_worker = app.worker_registry.get_by_url(PAIR[1]).expect("decode");

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm pair");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let Tried::Claimed(_occupying) =
                        pd_admission::try_admit_decode(&decode_worker, 1)
                    else {
                        panic!("occupying decode slot");
                    };

                    let cancel_issued = Instant::now();
                    {
                        let mut ctx = generate_ctx(&app);
                        let (asked, own) =
                            execute_recorded(&stage, &mut ctx).await.expect("pair kept");
                        assert!(asked > 0 && own == 0);
                        assert_eq!(store.live(gw), 1);

                        let decode = Arc::clone(
                            ctx.state
                                .workers
                                .as_ref()
                                .and_then(WorkerSelection::decode_worker)
                                .expect("decode worker"),
                        );
                        let mut wait =
                            std::pin::pin!(pd_admission::admit_decode(&decode, || None, MODEL, 1));
                        assert!(poll_pending(&mut wait).await);
                        assert_eq!(decode.pd_waiting_rooms(), 1);
                    }
                    assert_eq!(decode_worker.pd_waiting_rooms(), 0);
                    released_before_ttl("cancelled wait releases lease", &store, gw, cancel_issued)
                        .await;

                    let timeout_issued = Instant::now();
                    {
                        let _short_wait = pd_admission::wait_for_thread(Duration::from_millis(25));
                        let mut ctx = generate_ctx(&app);
                        let (asked, own) =
                            execute_recorded(&stage, &mut ctx).await.expect("pair kept");
                        assert!(asked > 0 && own == 0);
                        assert_eq!(store.live(gw), 1);

                        let decode = Arc::clone(
                            ctx.state
                                .workers
                                .as_ref()
                                .and_then(WorkerSelection::decode_worker)
                                .expect("decode worker"),
                        );
                        let err = pd_admission::admit_decode(&decode, || None, MODEL, 1)
                            .await
                            .expect_err("timed out");
                        assert_eq!(err.status(), StatusCode::SERVICE_UNAVAILABLE);
                        assert_eq!(decode.pd_waiting_rooms(), 0);
                    }
                    released_before_ttl(
                        "timed-out wait releases lease",
                        &store,
                        gw,
                        timeout_issued,
                    )
                    .await;
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""]),
                        0
                    );

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn a_tripped_or_removed_full_decode_still_rejects_under_controller() {
            counted_alone(|counted| async move {
                const PREFILL: &str = "grpc://127.0.0.1:8445";
                const FIRST: &str = "grpc://127.0.0.1:8446";
                const SECOND: &str = "grpc://127.0.0.1:8447";
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let (controller, _spec) = controller_with_a_pair_spec().await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_side(&holder, &store, PREFILL, Role::Prefill, "sglang");
                    tell_decode_window(&holder, &store, FIRST, "1");
                    let app = gateway_following_a_pair(address, [PREFILL, FIRST]).await;
                    tell_decode_window(&holder, &store, SECOND, "1");
                    until("all three workers followed", || {
                        let workers = app.worker_registry.get_all();
                        workers.len() == 3 && workers.iter().all(|w| w.is_healthy())
                    })
                    .await;
                    pair_spec_in_force(&app).await;
                    let stage = pair_stage_of(&app);

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm pair");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let first = app.worker_registry.get_by_url(FIRST).expect("first");
                    let second = app.worker_registry.get_by_url(SECOND).expect("second");
                    let Tried::Claimed(_first_slot) = pd_admission::try_admit_decode(&first, 1)
                    else {
                        panic!("occupying first slot");
                    };
                    let Tried::Claimed(_second_slot) = pd_admission::try_admit_decode(&second, 1)
                    else {
                        panic!("occupying second slot");
                    };

                    let trip_local = |worker: &Arc<dyn Worker>| {
                        let mut failures = 0;
                        while worker.circuit_breaker_can_execute() {
                            assert!(failures < 64, "the breaker opens");
                            worker.record_circuit_breaker_outcome(false);
                            failures += 1;
                        }
                    };
                    trip_local(&first);

                    for _ in 0..4 {
                        let mut ctx = generate_ctx(&app);
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("healthy full alternate kept");
                        assert!(asked > 0 && own == 0);
                        let (prefill, decode) = selected_pair(ctx.state.workers.take());
                        assert_eq!(prefill, PREFILL);
                        assert_eq!(decode.url(), SECOND);
                        drop((ctx, decode));
                    }
                    until("all leases released", || store.live(gw) == 0).await;

                    trip_local(&second);
                    let tripped_at = Instant::now();
                    let mut ctx = generate_ctx(&app);
                    assert!(placement::controller_answers_within(
                        TEST_ANSWER_WAIT,
                        stage.execute(&mut ctx)
                    )
                    .await
                    .is_err());
                    drop(ctx);
                    released_before_ttl("tripped decode lease released", &store, gw, tripped_at)
                        .await;

                    second.reset_circuit_breaker();
                    let _ = app.worker_registry.remove_by_url(SECOND);
                    let removed_at = Instant::now();
                    let mut ctx = generate_ctx(&app);
                    assert!(placement::controller_answers_within(
                        TEST_ANSWER_WAIT,
                        stage.execute(&mut ctx)
                    )
                    .await
                    .is_err());
                    drop(ctx);
                    released_before_ttl("removed decode lease released", &store, gw, removed_at)
                        .await;

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        fn decode_first_recovers_past_dispatch_ttl(
            pair: [&'static str; 2],
            decode: DecodePick,
            filed: LeaseState,
        ) {
            counted_alone(|counted| async move {
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let mut spec = pair_spec();
                spec.plans.pd_pair.decode = decode;
                let (controller, _spec) = controller_with_pair_spec(&spec).await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_side(&holder, &store, pair[0], Role::Prefill, "sglang");
                    tell_decode_window(&holder, &store, pair[1], "1");
                    let app = gateway_following_a_pair(address, pair).await;
                    pair_spec_in_force_for(&app, &spec).await;
                    let stage = pair_stage_of(&app);
                    let decode_worker = app.worker_registry.get_by_url(pair[1]).expect("decode");

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm pair");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let Tried::Claimed(occupying) =
                        pd_admission::try_admit_decode(&decode_worker, 1)
                    else {
                        panic!("occupying decode slot");
                    };

                    let mut ctx = generate_ctx(&app);
                    let (asked, own) = execute_recorded(&stage, &mut ctx)
                        .await
                        .expect("pair kept while decode window full");
                    assert!(asked > 0 && own == 0);
                    assert_eq!(store.live(gw), 1);

                    let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                    let (_, decode) = selected_pair(ctx.state.workers.take());

                    let (claim, lease_id) = {
                        let mut wait = std::pin::pin!(pd_admission::admit_decode(
                            decode.worker(),
                            || None,
                            MODEL,
                            1
                        ));
                        assert!(poll_pending(&mut wait).await);
                        assert_eq!(decode.worker().pd_waiting_rooms(), 1);

                        let t_expire = Instant::now() + DISPATCH_TTL + Duration::from_secs(1);
                        let mut expired = Vec::new();
                        until("unsent pair expires at DISPATCH_TTL", || {
                            expired = store.expire(t_expire);
                            !expired.is_empty()
                        })
                        .await;
                        assert_eq!(expired.len(), 1);
                        assert_eq!(expired[0].decode.map(|d| d.state), Some(filed));
                        let lease_id = expired[0].record.lease.id;
                        assert_eq!(store.live(gw), 0);

                        drop(occupying);
                        let claim = tokio::time::timeout(Duration::from_secs(5), wait)
                            .await
                            .expect("wakes when decode slot frees")
                            .expect("admitted")
                            .expect("claim");
                        (claim, lease_id)
                    };

                    // Production parallel PD reports decode dispatch before prefill.
                    let decode_guard = decode.guard(None);
                    let (prefill_guard, count) = ahead.sent();
                    count.count();

                    until("prefill dispatch reached controller", || {
                        store.sides(gw, lease_id).is_some_and(|s| {
                            matches!(s.record.state, LeaseState::Dispatched { .. })
                        })
                    })
                    .await;
                    let sides = store
                        .sides(gw, lease_id)
                        .expect("pair re-filed on controller");
                    assert!(matches!(
                        sides.decode.map(|d| d.state),
                        Some(LeaseState::Dispatched { .. })
                    ));

                    drop(prefill_guard);
                    until("prefill completion reached controller", || {
                        store
                            .sides(gw, lease_id)
                            .is_some_and(|s| s.record.state == LeaseState::Completed)
                    })
                    .await;
                    let sweep1 = Instant::now() + DISPATCH_TTL + Duration::from_secs(2);
                    let sweep2 = sweep1 + DISPATCH_TTL + Duration::from_secs(2);
                    assert!(store.expire(sweep1).is_empty());
                    assert!(store.expire(sweep2).is_empty());
                    assert_eq!(store.live(gw), 1);

                    drop((decode_guard, claim, decode));
                    until("controller lease released after decode completes", || {
                        store.live(gw) == 0
                    })
                    .await;
                    assert_eq!(decode_worker.pd_admitted(), 0);

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn a_grpc_pair_waiting_past_dispatch_ttl_recovers_in_parallel_decode_first_order() {
            decode_first_recovers_past_dispatch_ttl(
                ["grpc://127.0.0.1:8448", "grpc://127.0.0.1:8449"],
                DecodePick::WithPrefill,
                LeaseState::Released(ReleaseReason::Abandoned),
            );
        }

        #[test]
        fn a_grpc_after_prefill_pair_waiting_past_dispatch_ttl_recovers_in_parallel_decode_first_order(
        ) {
            decode_first_recovers_past_dispatch_ttl(
                ["grpc://127.0.0.1:8468", "grpc://127.0.0.1:8469"],
                DecodePick::AfterPrefill,
                LeaseState::Chosen,
            );
        }

        #[test]
        fn a_zero_wait_grpc_pair_gives_up_full_controller_targets_and_spills_to_open_decode() {
            counted_alone(|counted| async move {
                const PREFILL: &str = "grpc://127.0.0.1:8480";
                const DECODES: [&str; 5] = [
                    "grpc://127.0.0.1:8481",
                    "grpc://127.0.0.1:8482",
                    "grpc://127.0.0.1:8483",
                    "grpc://127.0.0.1:8484",
                    "grpc://127.0.0.1:8485",
                ];
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::ZERO);
                let (controller, _spec) = controller_with_a_pair_spec().await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_side(&holder, &store, PREFILL, Role::Prefill, "sglang");
                    tell_decode_window(&holder, &store, DECODES[0], "1");
                    let app = gateway_following_a_pair(address, [PREFILL, DECODES[0]]).await;
                    for url in &DECODES[1..] {
                        tell_decode_window(&holder, &store, url, "1");
                    }
                    until("all six workers followed", || {
                        let workers = app.worker_registry.get_all();
                        workers.len() == 6 && workers.iter().all(|w| w.is_healthy())
                    })
                    .await;
                    pair_spec_in_force(&app).await;
                    let stage = pair_stage_of(&app);

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm pair");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let _occupied: Vec<_> = DECODES[..4]
                        .iter()
                        .map(|url| {
                            let worker = app.worker_registry.get_by_url(url).expect("decode");
                            let Tried::Claimed(claim) = pd_admission::try_admit_decode(&worker, 1)
                            else {
                                panic!("occupying {url}");
                            };
                            claim
                        })
                        .collect();

                    let before_no_target =
                        placed_without_controller(&app, &["reason=\"no-target-held\""]);
                    let mut no_target_fallbacks = 0usize;
                    let started = Instant::now();
                    for turn in 0..DECODES.len() {
                        let turn_no_target =
                            placed_without_controller(&app, &["reason=\"no-target-held\""]);
                        let mut ctx = generate_ctx(&app);
                        let (_, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("placed on open decode");
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill, decode) = selected_pair(ctx.state.workers.take());
                        assert_eq!(prefill, PREFILL);
                        assert_eq!(
                            decode.url(),
                            DECODES[4],
                            "turn {turn}: zero-wait must land on the open decode"
                        );
                        let claim = pd_admission::admit_decode(decode.worker(), || None, MODEL, 1)
                            .await
                            .expect("immediate claim succeeds on open decode")
                            .expect("claim");
                        let decode_guard = decode.guard(None);
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        if placed_without_controller(&app, &["reason=\"no-target-held\""])
                            > turn_no_target
                        {
                            assert!(
                                own > 0,
                                "turn {turn}: no-target-held must fall back locally"
                            );
                            no_target_fallbacks += 1;
                        }
                        drop((prefill_guard, decode_guard, ctx, decode, claim));
                    }
                    assert_eq!(no_target_fallbacks, 1);
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        1
                    );
                    released_before_ttl("zero-wait leases released", &store, gw, started).await;

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn a_multi_sample_grpc_pair_gives_up_full_one_slot_targets_and_spills_to_wider_decode() {
            counted_alone(|counted| async move {
                const PREFILL: &str = "grpc://127.0.0.1:8490";
                const DECODES: [&str; 5] = [
                    "grpc://127.0.0.1:8491",
                    "grpc://127.0.0.1:8492",
                    "grpc://127.0.0.1:8493",
                    "grpc://127.0.0.1:8494",
                    "grpc://127.0.0.1:8495",
                ];
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let (controller, _spec) = controller_with_a_pair_spec().await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_side(&holder, &store, PREFILL, Role::Prefill, "sglang");
                    tell_decode_window(&holder, &store, DECODES[0], "1");
                    let app = gateway_following_a_pair(address, [PREFILL, DECODES[0]]).await;
                    for url in &DECODES[1..4] {
                        tell_decode_window(&holder, &store, url, "1");
                    }
                    tell_decode_window(&holder, &store, DECODES[4], "2");
                    until("all six workers followed", || {
                        let workers = app.worker_registry.get_all();
                        workers.len() == 6 && workers.iter().all(|w| w.is_healthy())
                    })
                    .await;
                    pair_spec_in_force(&app).await;
                    let stage = pair_stage_of(&app);

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm pair");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let _occupied: Vec<_> = DECODES[..4]
                        .iter()
                        .map(|url| {
                            let worker = app.worker_registry.get_by_url(url).expect("decode");
                            let Tried::Claimed(claim) = pd_admission::try_admit_decode(&worker, 1)
                            else {
                                panic!("occupying {url}");
                            };
                            claim
                        })
                        .collect();

                    let before_no_target =
                        placed_without_controller(&app, &["reason=\"no-target-held\""]);
                    let mut no_target_fallbacks = 0usize;
                    let started = Instant::now();
                    for turn in 0..DECODES.len() {
                        let turn_no_target =
                            placed_without_controller(&app, &["reason=\"no-target-held\""]);
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        assert_eq!(ctx.input.request_type.sampling_n(), 2);
                        let (_, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("placed on wider decode");
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill, decode) = selected_pair(ctx.state.workers.take());
                        assert_eq!(prefill, PREFILL);
                        let admitted =
                            pd_admission::admit_decode(decode.worker(), || None, MODEL, 2).await;
                        assert!(
                            admitted.is_ok(),
                            "turn {turn}: 2-room admission on {} failed with status {:?}",
                            decode.url(),
                            admitted.as_ref().err().map(Response::status)
                        );
                        let claim = admitted.expect("admitted").expect("claim");
                        assert_eq!(
                            decode.url(),
                            DECODES[4],
                            "turn {turn}: multi-sample must spill to the 2-slot decode"
                        );
                        let decode_guard = decode.guard(None);
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        if placed_without_controller(&app, &["reason=\"no-target-held\""])
                            > turn_no_target
                        {
                            assert!(
                                own > 0,
                                "turn {turn}: no-target-held must fall back locally"
                            );
                            no_target_fallbacks += 1;
                        }
                        drop((prefill_guard, decode_guard, ctx, decode, claim));
                    }
                    assert_eq!(no_target_fallbacks, 1);
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        1
                    );
                    released_before_ttl("multi-sample leases released", &store, gw, started).await;

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn a_sequential_pd_pair_with_two_samples_keeps_its_full_target_on_first_attempt_and_retry()
        {
            counted_alone(|counted| async move {
                const PAIR: [&str; 2] = ["grpc://127.0.0.1:8496", "grpc://127.0.0.1:8497"];
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let (controller, _spec) = controller_with_a_pair_spec().await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_side(&holder, &store, PAIR[0], Role::Prefill, "vllm");
                    tell_labelled(
                        &holder,
                        &store,
                        PAIR[1],
                        Role::Decode,
                        ("vllm", 0),
                        Some(("max_running_requests", "1")),
                    );
                    let app = gateway_following_a_pair(address, PAIR).await;
                    pair_spec_in_force(&app).await;
                    let stage = pair_stage_of(&app);
                    let decode_worker = app.worker_registry.get_by_url(PAIR[1]).expect("decode");
                    assert_eq!(
                        decode_worker.metadata().spec.runtime_type,
                        RuntimeType::Vllm
                    );
                    assert_eq!(
                        pd_admission::admission_window(decode_worker.as_ref()),
                        Some(1)
                    );

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm pair");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let Tried::Claimed(_occupying) =
                        pd_admission::try_admit_decode(&decode_worker, 1)
                    else {
                        panic!("occupying decode slot");
                    };

                    let one_retry_started = Instant::now();
                    {
                        let plan = ExecutionPlan::PrefillDecode(ProtoGenerateRequest::Vllm(
                            Box::new(vllm::GenerateRequest {
                                sampling_params: Some(vllm::SamplingParams {
                                    n: 1,
                                    ..Default::default()
                                }),
                                ..Default::default()
                            }),
                        ));
                        let mut retry_ctx = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Vllm));
                        let (asked, own) = reselect_recorded(&stage, &mut retry_ctx, &plan)
                            .await
                            .expect("vllm n=1 retry kept on full decode");
                        assert!(
                            asked > 0 && own == 0,
                            "n=1 retry kept controller pick: ({asked}, {own})"
                        );
                        assert_eq!(store.live(gw), 1);
                    }
                    released_before_ttl("n=1 retry lease released", &store, gw, one_retry_started)
                        .await;
                    let before_no_target =
                        placed_without_controller(&app, &["reason=\"no-target-held\""]);

                    let first_started = Instant::now();
                    {
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        assert_eq!(ctx.input.request_type.sampling_n(), 2);
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("vllm n=2 first attempt kept on full decode");
                        assert!(
                            asked > 0 && own == 0,
                            "vllm n=2 first attempt keeps the controller's pick: ({asked}, {own})"
                        );
                        assert_eq!(store.live(gw), 1);
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("first attempt lease released", &store, gw, first_started)
                        .await;

                    let retry_started = Instant::now();
                    {
                        let plan = ExecutionPlan::PrefillDecode(ProtoGenerateRequest::Vllm(
                            Box::new(vllm::GenerateRequest {
                                sampling_params: Some(vllm::SamplingParams {
                                    n: 2,
                                    ..Default::default()
                                }),
                                ..Default::default()
                            }),
                        ));
                        let mut retry_ctx = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Vllm));
                        let (asked, own) = reselect_recorded(&stage, &mut retry_ctx, &plan)
                            .await
                            .expect("vllm n=2 retry kept on full decode");
                        assert!(
                            asked > 0 && own == 0,
                            "vllm n=2 retry keeps the controller's pick: ({asked}, {own})"
                        );
                        assert_eq!(store.live(gw), 1);
                        let ahead = retry_ctx.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("retry lease released", &store, gw, retry_started).await;
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        0
                    );

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn an_epd_request_gives_up_full_target_for_single_and_two_samples() {
            use smg_grand_central::store::EncodeHandoff as StoreHandoff;

            counted_alone(|counted| async move {
                const ENCODE: &str = "grpc://127.0.0.1:8501";
                const PREFILL: &str = "grpc://127.0.0.1:8502";
                const DECODE: &str = "grpc://127.0.0.1:8503";
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let spec = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin")
                    .expect("epd spec");
                let (controller, _spec) = controller_with_pair_spec(&spec).await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let tell_push = |url: &str, role: Role, labels: &[(&str, &str)]| {
                    let mut stated = WorkerFacts {
                        key: url.to_owned(),
                        engine: url.to_owned(),
                        incarnation: 1,
                        role,
                        models: vec![MODEL.to_owned()],
                        dp_size: 1,
                        wire_modes: WireModes::GRPC,
                        engine_kind: "vllm".to_owned(),
                        vision: true,
                        labels: labels
                            .iter()
                            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                            .collect(),
                        health: HealthPolicy {
                            probes: false,
                            ..HealthPolicy::default()
                        },
                        ..WorkerFacts::default()
                    };
                    if role != Role::Decode {
                        stated.encode.handoff = StoreHandoff::Push;
                        stated.encode.producer = role == Role::Encode;
                        stated.encode.consumer = role == Role::Prefill;
                        stated.encode.connector = Some("ECCPUConnector".to_owned());
                    }
                    let id = holder
                        .upsert(&store, stated, Registrant::Control)
                        .expect("store takes row")
                        .id();
                    let revision = holder.read_row(id).expect("row stands").revision;
                    holder.connect_row(&store, id, revision);
                };

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_push(
                        PREFILL,
                        Role::Prefill,
                        &[
                            ("supports_ec_transfer", "true"),
                            ("ec_connector", "ECCPUConnector"),
                            ("ec_role", "ec_consumer"),
                        ],
                    );
                    tell_push(DECODE, Role::Decode, &[("max_running_requests", "1")]);
                    let app = gateway_following_a_pair(address, [PREFILL, DECODE]).await;
                    tell_push(
                        ENCODE,
                        Role::Encode,
                        &[
                            ("supports_ec_transfer", "true"),
                            ("ec_connector", "ECCPUConnector"),
                            ("ec_role", "ec_producer"),
                        ],
                    );
                    until("all three epd workers followed", || {
                        let workers = app.worker_registry.get_all();
                        workers.len() == 3 && workers.iter().all(|w| w.is_healthy())
                    })
                    .await;
                    pair_spec_in_force_for(&app, &spec).await;
                    let stage = WorkerSelectionStage::new(
                        Arc::clone(&app.worker_registry),
                        Arc::clone(&app.policy_registry),
                        WorkerSelectionMode::EncodePrefillDecode,
                        None,
                    );
                    let decode_worker = app.worker_registry.get_by_url(DECODE).expect("decode");

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                        stage.execute(&mut ctx).await.expect("warm epd");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let Tried::Claimed(_occupying) =
                        pd_admission::try_admit_decode(&decode_worker, 1)
                    else {
                        panic!("occupying decode slot");
                    };
                    let before_no_target =
                        placed_without_controller(&app, &["reason=\"no-target-held\""]);

                    let one_started = Instant::now();
                    {
                        let mut ctx = generate_ctx(&app);
                        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("local fallback places n=1 push epd");
                        assert!(
                            asked == 0 && own > 0,
                            "vllm push epd n=1 must give up full target: ({asked}, {own})"
                        );
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("n=1 epd lease released", &store, gw, one_started).await;
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        1
                    );

                    let two_started = Instant::now();
                    {
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("local fallback places vllm push epd n=2");
                        assert!(
                            asked == 0 && own > 0,
                            "vllm push epd n=2 must give up full target: ({asked}, {own})"
                        );
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("n=2 epd lease released", &store, gw, two_started).await;
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        2
                    );

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn an_epd_text_request_gives_up_full_short_context_targets_and_spills_to_wider_decode() {
            use crate::routers::grpc::common::stages::context_length::enforce_context_length;

            counted_alone(|counted| async move {
                const PREFILL: &str = "grpc://127.0.0.1:8510";
                const DECODES: [&str; 5] = [
                    "grpc://127.0.0.1:8511",
                    "grpc://127.0.0.1:8512",
                    "grpc://127.0.0.1:8513",
                    "grpc://127.0.0.1:8514",
                    "grpc://127.0.0.1:8515",
                ];
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let spec = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin")
                    .expect("epd spec");
                let (controller, _spec) = controller_with_pair_spec(&spec).await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let tell_ctx = |url: &str, role: Role, labels: &[(&str, &str)]| {
                    let stated = WorkerFacts {
                        key: url.to_owned(),
                        engine: url.to_owned(),
                        incarnation: 1,
                        role,
                        models: vec![MODEL.to_owned()],
                        dp_size: 1,
                        wire_modes: WireModes::GRPC,
                        engine_kind: "sglang".to_owned(),
                        labels: labels
                            .iter()
                            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                            .collect(),
                        health: HealthPolicy {
                            probes: false,
                            ..HealthPolicy::default()
                        },
                        ..WorkerFacts::default()
                    };
                    let id = holder
                        .upsert(&store, stated, Registrant::Control)
                        .expect("store takes row")
                        .id();
                    let revision = holder.read_row(id).expect("row stands").revision;
                    holder.connect_row(&store, id, revision);
                };

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_ctx(PREFILL, Role::Prefill, &[("context_length", "8192")]);
                    tell_ctx(
                        DECODES[0],
                        Role::Decode,
                        &[("max_running_requests", "1"), ("context_length", "2048")],
                    );
                    let app = gateway_following_a_pair(address, [PREFILL, DECODES[0]]).await;
                    for url in &DECODES[1..4] {
                        tell_ctx(
                            url,
                            Role::Decode,
                            &[("max_running_requests", "1"), ("context_length", "2048")],
                        );
                    }
                    tell_ctx(
                        DECODES[4],
                        Role::Decode,
                        &[("max_running_requests", "1"), ("context_length", "8192")],
                    );
                    until("all six epd workers followed", || {
                        let workers = app.worker_registry.get_all();
                        workers.len() == 6 && workers.iter().all(|w| w.is_healthy())
                    })
                    .await;
                    pair_spec_in_force_for(&app, &spec).await;
                    let stage = WorkerSelectionStage::new(
                        Arc::clone(&app.worker_registry),
                        Arc::clone(&app.policy_registry),
                        WorkerSelectionMode::EncodePrefillDecode,
                        None,
                    );

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm epd");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let _occupied: Vec<_> = DECODES[..4]
                        .iter()
                        .map(|url| {
                            let worker = app.worker_registry.get_by_url(url).expect("decode");
                            assert_eq!(worker.context_length(MODEL), Some(2048));
                            let Tried::Claimed(claim) = pd_admission::try_admit_decode(&worker, 1)
                            else {
                                panic!("occupying {url}");
                            };
                            claim
                        })
                        .collect();
                    let wide = app.worker_registry.get_by_url(DECODES[4]).expect("wide");
                    assert_eq!(wide.context_length(MODEL), Some(8192));

                    let before_no_target =
                        placed_without_controller(&app, &["reason=\"no-target-held\""]);
                    let mut no_target_fallbacks = 0usize;
                    let started = Instant::now();
                    for turn in 0..DECODES.len() {
                        let turn_no_target =
                            placed_without_controller(&app, &["reason=\"no-target-held\""]);
                        let mut ctx = generate_ctx(&app);
                        ctx.state.preparation = Some(PreparationOutput::Generate {
                            original_text: Some("long prompt".to_owned()),
                            token_ids: vec![1; 4096],
                        });
                        let (_, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("placed on wide epd decode");
                        let prep = ctx.state.preparation.as_ref().expect("prep");
                        let workers = ctx.state.workers.as_ref().expect("workers");
                        assert!(
                            enforce_context_length(prep, workers, MODEL).is_ok(),
                            "turn {turn}: epd text request must not keep a 2K decode"
                        );
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (_, decode) = selected_pair(ctx.state.workers.take());
                        assert_eq!(decode.url(), DECODES[4]);
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        if placed_without_controller(&app, &["reason=\"no-target-held\""])
                            > turn_no_target
                        {
                            assert!(own > 0);
                            no_target_fallbacks += 1;
                        }
                        drop((prefill_guard, ctx, decode));
                    }
                    assert_eq!(no_target_fallbacks, 1);
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        1
                    );
                    released_before_ttl("epd text leases released", &store, gw, started).await;

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn a_vllm_pd_media_ref_request_gives_up_full_targets_and_spills_to_file_scheme_decode() {
            use llm_multimodal::MediaContentPart;

            counted_alone(|counted| async move {
                const PREFILL: &str = "grpc://127.0.0.1:8520";
                const DECODES: [&str; 5] = [
                    "grpc://127.0.0.1:8521",
                    "grpc://127.0.0.1:8522",
                    "grpc://127.0.0.1:8523",
                    "grpc://127.0.0.1:8524",
                    "grpc://127.0.0.1:8525",
                ];
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let (controller, _spec) = controller_with_a_pair_spec().await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let tell_ref_worker = |url: &str, role: Role, labels: &[(&str, &str)]| {
                    let mut stated = WorkerFacts {
                        key: url.to_owned(),
                        engine: url.to_owned(),
                        incarnation: 1,
                        role,
                        models: vec![MODEL.to_owned()],
                        dp_size: 1,
                        wire_modes: WireModes::GRPC,
                        engine_kind: "vllm".to_owned(),
                        vision: true,
                        labels: labels
                            .iter()
                            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                            .collect(),
                        health: HealthPolicy {
                            probes: false,
                            ..HealthPolicy::default()
                        },
                        ..WorkerFacts::default()
                    };
                    stated.demand_facts.references = true;
                    let id = holder
                        .upsert(&store, stated, Registrant::Control)
                        .expect("store takes row")
                        .id();
                    let revision = holder.read_row(id).expect("row stands").revision;
                    holder.connect_row(&store, id, revision);
                };

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_ref_worker(
                        PREFILL,
                        Role::Prefill,
                        &[
                            ("mm_processor", "inprocess"),
                            ("mm_media_ref_schemes", "http,https,data,file"),
                        ],
                    );
                    tell_ref_worker(
                        DECODES[0],
                        Role::Decode,
                        &[
                            ("max_running_requests", "1"),
                            ("mm_processor", "inprocess"),
                            ("mm_media_ref_schemes", "http,https,data"),
                        ],
                    );
                    let app = gateway_following_a_pair(address, [PREFILL, DECODES[0]]).await;
                    for url in &DECODES[1..4] {
                        tell_ref_worker(
                            url,
                            Role::Decode,
                            &[
                                ("max_running_requests", "1"),
                                ("mm_processor", "inprocess"),
                                ("mm_media_ref_schemes", "http,https,data"),
                            ],
                        );
                    }
                    tell_ref_worker(
                        DECODES[4],
                        Role::Decode,
                        &[
                            ("max_running_requests", "1"),
                            ("mm_processor", "inprocess"),
                            ("mm_media_ref_schemes", "http,https,data,file"),
                        ],
                    );
                    until("all six media-ref workers followed", || {
                        let workers = app.worker_registry.get_all();
                        workers.len() == 6 && workers.iter().all(|w| w.is_healthy())
                    })
                    .await;
                    pair_spec_in_force(&app).await;
                    let stage = pair_stage_of(&app);

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm pair");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let _occupied: Vec<_> = DECODES[..4]
                        .iter()
                        .map(|url| {
                            let worker = app.worker_registry.get_by_url(url).expect("decode");
                            let Tried::Claimed(claim) = pd_admission::try_admit_decode(&worker, 1)
                            else {
                                panic!("occupying {url}");
                            };
                            claim
                        })
                        .collect();

                    let before_no_target =
                        placed_without_controller(&app, &["reason=\"no-target-held\""]);
                    let mut no_target_fallbacks = 0usize;
                    let started = Instant::now();
                    for turn in 0..DECODES.len() {
                        let turn_no_target =
                            placed_without_controller(&app, &["reason=\"no-target-held\""]);
                        let mut ctx = generate_ctx(&app);
                        ctx.state.multimodal_refs =
                            Some(multimodal::MediaPlan::new([MediaContentPart::ImageUrl {
                                url: "file:///image.png".to_owned().into(),
                                detail: None,
                                max_long_side_pixel: None,
                                uuid: None,
                            }]));
                        let outcome = execute_recorded(&stage, &mut ctx).await;
                        assert!(
                            outcome.is_ok(),
                            "turn {turn}: file:// media ref must spill to open file-capable decode, got {:?}",
                            outcome.as_ref().err().map(Response::status)
                        );
                        let (_, own) = outcome.expect("placed");
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (_, decode) = selected_pair(ctx.state.workers.take());
                        assert_eq!(decode.url(), DECODES[4]);
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        if placed_without_controller(&app, &["reason=\"no-target-held\""])
                            > turn_no_target
                        {
                            assert!(own > 0);
                            no_target_fallbacks += 1;
                        }
                        drop((prefill_guard, ctx, decode));
                    }
                    assert_eq!(no_target_fallbacks, 1);
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        1
                    );
                    released_before_ttl("media-ref leases released", &store, gw, started).await;

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        fn audio_intermediate() -> multimodal::MultimodalIntermediate {
            use llm_multimodal::{
                audio::DecodedAudio, AudioClip, AudioSource, EncoderFieldLayouts, PlaceholderRange,
                PreprocessedEncoderInputs,
            };
            use ndarray::{ArrayD, IxDyn};

            use crate::routers::grpc::multimodal::{
                MediaBatch, MultimodalIntermediate, PrecomputedMultimodalIntermediate,
                PromptBinding,
            };

            MultimodalIntermediate::try_new(vec![PrecomputedMultimodalIntermediate {
                preprocessed: PreprocessedEncoderInputs {
                    encoder_input: ArrayD::from_shape_vec(IxDyn(&[1, 1]), vec![1.0])
                        .unwrap()
                        .into(),
                    feature_token_counts: vec![1],
                    item_sizes: vec![(1, 1)],
                    model_specific: HashMap::new(),
                },
                media: MediaBatch::Audios(vec![Arc::new(AudioClip::new(
                    bytes::Bytes::from_static(b"audio"),
                    DecodedAudio {
                        samples: vec![0.1; 16],
                        sample_rate: 16_000,
                    },
                    AudioSource::InlineBytes,
                    "audio-hash".to_string(),
                ))]),
                bindings: vec![PromptBinding {
                    item_index: 0,
                    prompt_ordinal: 0,
                    structural: PlaceholderRange {
                        offset: 0,
                        length: 1,
                    },
                    patches: vec![],
                }],
                placeholder_token_id: Some(10),
                field_layouts: EncoderFieldLayouts::default(),
                keep_on_cpu_keys: vec![],
                encoder_input_key: None,
                video_timestamps: None,
            }])
            .unwrap()
        }

        #[test]
        fn a_pd_multimodal_intermediate_request_keeps_full_target_when_runtime_supports_modality() {
            use smg_grpc_client::sglang_proto as sglang;

            counted_alone(|counted| async move {
                const PAIR: [&str; 2] = ["grpc://127.0.0.1:8526", "grpc://127.0.0.1:8527"];
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let (controller, _spec) = controller_with_a_pair_spec().await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let tell_vision = |url: &str, role: Role, window: Option<&str>| {
                    let stated = WorkerFacts {
                        key: url.to_owned(),
                        engine: url.to_owned(),
                        incarnation: 1,
                        role,
                        models: vec![MODEL.to_owned()],
                        dp_size: 1,
                        wire_modes: WireModes::GRPC,
                        engine_kind: "sglang".to_owned(),
                        vision: true,
                        labels: window
                            .into_iter()
                            .map(|w| ("max_running_requests".to_owned(), w.to_owned()))
                            .collect(),
                        health: HealthPolicy {
                            probes: false,
                            ..HealthPolicy::default()
                        },
                        ..WorkerFacts::default()
                    };
                    let id = holder
                        .upsert(&store, stated, Registrant::Control)
                        .expect("store takes row")
                        .id();
                    let revision = holder.read_row(id).expect("row stands").revision;
                    holder.connect_row(&store, id, revision);
                };

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_vision(PAIR[0], Role::Prefill, None);
                    tell_vision(PAIR[1], Role::Decode, Some("1"));
                    let app = gateway_following_a_pair(address, PAIR).await;
                    pair_spec_in_force(&app).await;
                    let stage = pair_stage_of(&app);
                    let decode_worker = app.worker_registry.get_by_url(PAIR[1]).expect("decode");

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm pair");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let Tried::Claimed(_occupying) =
                        pd_admission::try_admit_decode(&decode_worker, 1)
                    else {
                        panic!("occupying decode slot");
                    };
                    let before_no_target =
                        placed_without_controller(&app, &["reason=\"no-target-held\""]);

                    for n in [1u32, 2] {
                        let first_started = Instant::now();
                        {
                            let body = serde_json::json!({
                                "model": MODEL,
                                "text": "Hello",
                                "sampling_params": { "n": n }
                            });
                            let mut ctx = ctx_of(&app, body);
                            ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                            let (asked, own) = execute_recorded(&stage, &mut ctx)
                                .await
                                .expect("sglang image intermediate kept on full decode");
                            assert!(
                                asked > 0 && own == 0,
                                "sglang n={n} image intermediate keeps controller pick: ({asked}, {own})"
                            );
                            assert_eq!(store.live(gw), 1);
                            let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                            let (prefill_guard, count) = ahead.sent();
                            count.count();
                            drop(prefill_guard);
                        }
                        released_before_ttl(
                            "image first lease released",
                            &store,
                            gw,
                            first_started,
                        )
                        .await;

                        let retry_started = Instant::now();
                        {
                            let plan = ExecutionPlan::PrefillDecode(ProtoGenerateRequest::Sglang(
                                Box::new(sglang::GenerateRequest {
                                    sampling_params: Some(sglang::SamplingParams {
                                        n,
                                        ..Default::default()
                                    }),
                                    mm_inputs: Some(Box::default()),
                                    ..Default::default()
                                }),
                            ));
                            let mut retry_ctx = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Sglang));
                            let (asked, own) = reselect_recorded(&stage, &mut retry_ctx, &plan)
                                .await
                                .expect("sglang image intermediate retry kept on full decode");
                            assert!(
                                asked > 0 && own == 0,
                                "sglang n={n} image retry keeps controller pick: ({asked}, {own})"
                            );
                            assert_eq!(store.live(gw), 1);
                            let ahead = retry_ctx.pd_prefill_guard.take().expect("prefill guard");
                            let (prefill_guard, count) = ahead.sent();
                            count.count();
                            drop(prefill_guard);
                        }
                        released_before_ttl(
                            "image retry lease released",
                            &store,
                            gw,
                            retry_started,
                        )
                        .await;
                    }
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        0
                    );

                    let audio_started = Instant::now();
                    {
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        ctx.state.multimodal_intermediate = Some(audio_intermediate());
                        let err = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect_err("sglang rejects audio intermediate");
                        assert_eq!(err.status(), StatusCode::BAD_REQUEST);
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("audio lease released", &store, gw, audio_started).await;
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        1
                    );

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn a_compiled_template_transcription_and_batched_pd_request_give_up_full_target() {
            use llm_multimodal::registry::transcription::FAMILIES;
            use openai_protocol::chat::ChatCompletionRequest;
            use smg_grpc_client::sglang_proto as sglang;
            use symphony::formats::Table;

            use crate::routers::grpc::{
                context::CompletionItem, regular::symphony::Reading,
                spec::TranscriptionResponseFormat, ProcessedMessages,
            };

            counted_alone(|counted| async move {
                const PAIR: [&str; 2] = ["grpc://127.0.0.1:8528", "grpc://127.0.0.1:8529"];
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let (controller, _spec) = controller_with_a_pair_spec().await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_side(&holder, &store, PAIR[0], Role::Prefill, "sglang");
                    tell_decode_window(&holder, &store, PAIR[1], "1");
                    let app = gateway_following_a_pair(address, PAIR).await;
                    pair_spec_in_force(&app).await;
                    let stage = pair_stage_of(&app);
                    let decode_worker = app.worker_registry.get_by_url(PAIR[1]).expect("decode");

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm pair");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let Tried::Claimed(_occupying) =
                        pd_admission::try_admit_decode(&decode_worker, 1)
                    else {
                        panic!("occupying decode slot");
                    };
                    let before_no_target =
                        placed_without_controller(&app, &["reason=\"no-target-held\""]);

                    let t1 = Instant::now();
                    {
                        let mut ctx = generate_ctx(&app);
                        ctx.state.reading = Some(Reading(Table::Plain.shared(), true));
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("local fallback places compiled template");
                        assert!(
                            asked == 0 && own > 0,
                            "compiled template first attempt must give up full target: ({asked}, {own})"
                        );
                        let kept = ctx.state.routing_snapshot.as_ref().expect("a snapshot");
                        assert!(kept.compiled_reading, "a retry reads the template's fact");
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("compiled template first released", &store, gw, t1).await;

                    let t2 = Instant::now();
                    {
                        let plan = ExecutionPlan::PrefillDecode(ProtoGenerateRequest::Sglang(
                            Box::new(sglang::GenerateRequest {
                                sampling_params: Some(sglang::SamplingParams {
                                    n: 1,
                                    ..Default::default()
                                }),
                                ..Default::default()
                            }),
                        ));
                        let mut retry_ctx = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Sglang));
                        retry_ctx.routing.compiled_reading = true;
                        let (asked, own) = reselect_recorded(&stage, &mut retry_ctx, &plan)
                            .await
                            .expect("local fallback places compiled template retry");
                        assert!(
                            asked == 0 && own > 0,
                            "compiled template retry must give up full target: ({asked}, {own})"
                        );
                        let ahead = retry_ctx.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("compiled template retry released", &store, gw, t2).await;

                    let t3 = Instant::now();
                    {
                        let mut ctx = generate_ctx(&app);
                        let chat: ChatCompletionRequest =
                            serde_json::from_value(serde_json::json!({
                                "model": MODEL,
                                "messages": [{"role": "user", "content": "hi"}]
                            }))
                            .expect("chat");
                        ctx.state.preparation = Some(PreparationOutput::Transcription {
                            token_ids: vec![1],
                            processed_messages: ProcessedMessages {
                                text: "hi".to_owned(),
                                unbilled_prompt_tokens: 0,
                                continued_final_message: false,
                                generation_prompt: true,
                            },
                            chat_request: Arc::new(chat),
                            format: TranscriptionResponseFormat::Json,
                            family: FAMILIES[0],
                        });
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("local fallback places transcription");
                        assert!(
                            asked == 0 && own > 0,
                            "transcription must give up full target: ({asked}, {own})"
                        );
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("transcription lease released", &store, gw, t3).await;

                    let t4 = Instant::now();
                    {
                        let mut ctx = generate_ctx(&app);
                        let item = || CompletionItem {
                            text: "Hi".to_owned(),
                            token_ids: vec![1],
                        };
                        ctx.state.preparation = Some(PreparationOutput::Completion {
                            items: vec![item(), item()],
                            joined_routing_text: None,
                        });
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("local fallback places batched completion");
                        assert!(
                            asked == 0 && own > 0,
                            "batched completion must give up full target: ({asked}, {own})"
                        );
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("batched completion lease released", &store, gw, t4).await;
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        4
                    );

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn a_tokenspeed_multimodal_pair_with_two_samples_keeps_full_target_on_first_attempt_and_retry(
        ) {
            use smg_grpc_client::tokenspeed_proto as ts;

            counted_alone(|counted| async move {
                const PAIR: [&str; 2] = ["grpc://127.0.0.1:8504", "grpc://127.0.0.1:8505"];
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let (controller, _spec) = controller_with_a_pair_spec().await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let tell_ts = |url: &str, role: Role, window: Option<&str>| {
                    let mut stated = WorkerFacts {
                        key: url.to_owned(),
                        engine: url.to_owned(),
                        incarnation: 1,
                        role,
                        models: vec![MODEL.to_owned()],
                        dp_size: 1,
                        wire_modes: WireModes::GRPC,
                        engine_kind: "tokenspeed".to_owned(),
                        vision: true,
                        labels: window
                            .into_iter()
                            .map(|w| ("max_running_requests".to_owned(), w.to_owned()))
                            .collect(),
                        health: HealthPolicy {
                            probes: false,
                            ..HealthPolicy::default()
                        },
                        ..WorkerFacts::default()
                    };
                    stated.demand_facts.runtime = 0;
                    let id = holder
                        .upsert(&store, stated, Registrant::Control)
                        .expect("store takes row")
                        .id();
                    let revision = holder.read_row(id).expect("row stands").revision;
                    holder.connect_row(&store, id, revision);
                };

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_ts(PAIR[0], Role::Prefill, None);
                    tell_ts(PAIR[1], Role::Decode, Some("1"));
                    let app = gateway_following_a_pair(address, PAIR).await;
                    pair_spec_in_force(&app).await;
                    let stage = pair_stage_of(&app);
                    let decode_worker = app.worker_registry.get_by_url(PAIR[1]).expect("decode");
                    assert_eq!(
                        decode_worker.metadata().spec.runtime_type,
                        RuntimeType::TokenSpeed
                    );

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm pair");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let Tried::Claimed(_occupying) =
                        pd_admission::try_admit_decode(&decode_worker, 1)
                    else {
                        panic!("occupying decode slot");
                    };
                    let before_no_target =
                        placed_without_controller(&app, &["reason=\"no-target-held\""]);

                    let first_started = Instant::now();
                    {
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("tokenspeed multimodal n=2 kept on full decode");
                        assert!(
                            asked > 0 && own == 0,
                            "tokenspeed multimodal n=2 first attempt keeps controller pick: ({asked}, {own})"
                        );
                        assert_eq!(store.live(gw), 1);
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("first attempt lease released", &store, gw, first_started)
                        .await;

                    let retry_started = Instant::now();
                    {
                        let plan = ExecutionPlan::PrefillDecode(ProtoGenerateRequest::TokenSpeed(
                            Box::new(ts::GenerateRequest {
                                sampling_params: Some(ts::SamplingParams {
                                    n: 2,
                                    ..Default::default()
                                }),
                                mm_inputs: Some(ts::MultimodalInputs::default()),
                                ..Default::default()
                            }),
                        ));
                        let mut retry_ctx = dispatch_ctx(MODEL, grpc_wire(RuntimeType::TokenSpeed));
                        let (asked, own) = reselect_recorded(&stage, &mut retry_ctx, &plan)
                            .await
                            .expect("tokenspeed multimodal n=2 retry kept on full decode");
                        assert!(
                            asked > 0 && own == 0,
                            "tokenspeed multimodal n=2 retry keeps controller pick: ({asked}, {own})"
                        );
                        assert_eq!(store.live(gw), 1);
                        let ahead = retry_ctx.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("retry lease released", &store, gw, retry_started).await;
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        0
                    );

                    let text_started = Instant::now();
                    {
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("tokenspeed text n=2 falls back locally");
                        assert!(
                            asked == 0 && own > 0,
                            "tokenspeed text n=2 must give up full target: ({asked}, {own})"
                        );
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("text lease released", &store, gw, text_started).await;
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        1
                    );

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn a_tokenspeed_epd_multimodal_request_with_two_samples_keeps_full_target_and_text_gives_up(
        ) {
            use smg_grand_central::store::EncodeHandoff as StoreHandoff;
            use smg_grpc_client::tokenspeed_proto as ts;

            counted_alone(|counted| async move {
                const ENCODE: &str = "grpc://127.0.0.1:8530";
                const PREFILL: &str = "grpc://127.0.0.1:8531";
                const DECODE: &str = "grpc://127.0.0.1:8532";
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let spec = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin")
                    .expect("epd spec");
                let (controller, _spec) = controller_with_pair_spec(&spec).await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let tell_ts = |url: &str, role: Role, labels: &[(&str, &str)]| {
                    let mut stated = WorkerFacts {
                        key: url.to_owned(),
                        engine: url.to_owned(),
                        incarnation: 1,
                        role,
                        models: vec![MODEL.to_owned()],
                        dp_size: 1,
                        wire_modes: WireModes::GRPC,
                        engine_kind: "tokenspeed".to_owned(),
                        vision: true,
                        labels: labels
                            .iter()
                            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                            .collect(),
                        health: HealthPolicy {
                            probes: false,
                            ..HealthPolicy::default()
                        },
                        ..WorkerFacts::default()
                    };
                    stated.demand_facts.runtime = 0;
                    if role != Role::Decode {
                        stated.encode.handoff = StoreHandoff::Rendezvous;
                    }
                    let id = holder
                        .upsert(&store, stated, Registrant::Control)
                        .expect("store takes row")
                        .id();
                    let revision = holder.read_row(id).expect("row stands").revision;
                    holder.connect_row(&store, id, revision);
                };

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_ts(PREFILL, Role::Prefill, &[("context_length", "4096")]);
                    tell_ts(
                        DECODE,
                        Role::Decode,
                        &[("max_running_requests", "1"), ("context_length", "4096")],
                    );
                    let app = gateway_following_a_pair(address, [PREFILL, DECODE]).await;
                    tell_ts(ENCODE, Role::Encode, &[]);
                    until("all three tokenspeed epd workers followed", || {
                        let workers = app.worker_registry.get_all();
                        workers.len() == 3 && workers.iter().all(|w| w.is_healthy())
                    })
                    .await;
                    pair_spec_in_force_for(&app, &spec).await;
                    let stage = WorkerSelectionStage::new(
                        Arc::clone(&app.worker_registry),
                        Arc::clone(&app.policy_registry),
                        WorkerSelectionMode::EncodePrefillDecode,
                        None,
                    );
                    let decode_worker = app.worker_registry.get_by_url(DECODE).expect("decode");

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                        stage.execute(&mut ctx).await.expect("warm epd");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let Tried::Claimed(_occupying) =
                        pd_admission::try_admit_decode(&decode_worker, 1)
                    else {
                        panic!("occupying decode slot");
                    };
                    let before_no_target =
                        placed_without_controller(&app, &["reason=\"no-target-held\""]);

                    let first_started = Instant::now();
                    {
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("tokenspeed epd mm n=2 kept on full decode");
                        assert_eq!(
                            (asked, own),
                            (2, 1),
                            "tokenspeed epd mm n=2 keeps controller pair: ({asked}, {own})"
                        );
                        assert_eq!(store.live(gw), 1);
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("epd mm first lease released", &store, gw, first_started)
                        .await;

                    let retry_started = Instant::now();
                    {
                        let plan = ExecutionPlan::EncodePrefillDecode {
                            request: ProtoGenerateRequest::TokenSpeed(Box::new(
                                ts::GenerateRequest {
                                    sampling_params: Some(ts::SamplingParams {
                                        n: 2,
                                        ..Default::default()
                                    }),
                                    mm_inputs: Some(ts::MultimodalInputs::default()),
                                    ..Default::default()
                                },
                            )),
                        };
                        let mut retry_ctx = dispatch_ctx(MODEL, grpc_wire(RuntimeType::TokenSpeed));
                        let (asked, own) = reselect_recorded(&stage, &mut retry_ctx, &plan)
                            .await
                            .expect("tokenspeed epd mm n=2 retry kept on full decode");
                        assert!(
                            asked > 0 && own == 0,
                            "tokenspeed epd mm n=2 retry keeps controller pick: ({asked}, {own})"
                        );
                        assert_eq!(store.live(gw), 1);
                        let ahead = retry_ctx.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("epd mm retry lease released", &store, gw, retry_started)
                        .await;
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        0
                    );

                    let text_started = Instant::now();
                    {
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("tokenspeed epd text n=2 falls back locally");
                        assert!(
                            asked == 0 && own > 0,
                            "tokenspeed epd text n=2 must give up full target: ({asked}, {own})"
                        );
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("epd text lease released", &store, gw, text_started).await;

                    let wide_started = Instant::now();
                    {
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        ctx.state.preparation = Some(PreparationOutput::Generate {
                            original_text: Some("long".to_owned()),
                            token_ids: vec![1; 5000],
                        });
                        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("oversized epd mm falls back locally");
                        assert!(
                            asked == 0 && own > 0,
                            "oversized epd mm must give up narrow full target: ({asked}, {own})"
                        );
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("epd wide lease released", &store, gw, wide_started).await;
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        2
                    );

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn a_vllm_pd_media_and_epd_text_with_two_samples_keep_compatible_full_targets() {
            use llm_multimodal::MediaContentPart;

            counted_alone(|counted| async move {
                const PAIR: [&str; 2] = ["grpc://127.0.0.1:8534", "grpc://127.0.0.1:8535"];
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let spec = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin")
                    .expect("epd spec");
                let (controller, _spec) = controller_with_pair_spec(&spec).await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let tell_vllm = |url: &str, role: Role, labels: &[(&str, &str)]| {
                    let mut stated = WorkerFacts {
                        key: url.to_owned(),
                        engine: url.to_owned(),
                        incarnation: 1,
                        role,
                        models: vec![MODEL.to_owned()],
                        dp_size: 1,
                        wire_modes: WireModes::GRPC,
                        engine_kind: "vllm".to_owned(),
                        vision: true,
                        labels: labels
                            .iter()
                            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                            .collect(),
                        health: HealthPolicy {
                            probes: false,
                            ..HealthPolicy::default()
                        },
                        ..WorkerFacts::default()
                    };
                    stated.demand_facts.references = true;
                    let id = holder
                        .upsert(&store, stated, Registrant::Control)
                        .expect("store takes row")
                        .id();
                    let revision = holder.read_row(id).expect("row stands").revision;
                    holder.connect_row(&store, id, revision);
                };

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_vllm(
                        PAIR[0],
                        Role::Prefill,
                        &[
                            ("context_length", "4096"),
                            ("mm_processor", "inprocess"),
                            ("mm_media_ref_schemes", "http,https,data"),
                        ],
                    );
                    tell_vllm(
                        PAIR[1],
                        Role::Decode,
                        &[
                            ("max_running_requests", "1"),
                            ("context_length", "4096"),
                            ("mm_processor", "inprocess"),
                            ("mm_media_ref_schemes", "http,https,data"),
                        ],
                    );
                    let app = gateway_following_a_pair(address, PAIR).await;
                    pair_spec_in_force_for(&app, &spec).await;
                    let pd_stage = pair_stage_of(&app);
                    let epd_stage = WorkerSelectionStage::new(
                        Arc::clone(&app.worker_registry),
                        Arc::clone(&app.policy_registry),
                        WorkerSelectionMode::EncodePrefillDecode,
                        None,
                    );
                    let decode_worker = app.worker_registry.get_by_url(PAIR[1]).expect("decode");

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        pd_stage.execute(&mut ctx).await.expect("warm pair");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let Tried::Claimed(_occupying) =
                        pd_admission::try_admit_decode(&decode_worker, 1)
                    else {
                        panic!("occupying decode slot");
                    };
                    let before_no_target =
                        placed_without_controller(&app, &["reason=\"no-target-held\""]);

                    let t1 = Instant::now();
                    {
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                        let (asked, own) = execute_recorded(&pd_stage, &mut ctx)
                            .await
                            .expect("vllm pd mm n=2 kept on full decode");
                        assert!(
                            asked > 0 && own == 0,
                            "vllm pd mm n=2 first: ({asked}, {own})"
                        );
                        assert_eq!(store.live(gw), 1);
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("vllm pd mm first released", &store, gw, t1).await;

                    let t2 = Instant::now();
                    {
                        let plan = ExecutionPlan::PrefillDecode(ProtoGenerateRequest::Vllm(
                            Box::new(vllm::GenerateRequest {
                                sampling_params: Some(vllm::SamplingParams {
                                    n: 2,
                                    ..Default::default()
                                }),
                                mm_inputs: Some(vllm::MultimodalInputs::default()),
                                ..Default::default()
                            }),
                        ));
                        let mut retry_ctx = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Vllm));
                        let (asked, own) = reselect_recorded(&pd_stage, &mut retry_ctx, &plan)
                            .await
                            .expect("vllm pd mm n=2 retry kept on full decode");
                        assert!(
                            asked > 0 && own == 0,
                            "vllm pd mm n=2 retry: ({asked}, {own})"
                        );
                        assert_eq!(store.live(gw), 1);
                        let ahead = retry_ctx.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("vllm pd mm retry released", &store, gw, t2).await;

                    let t3 = Instant::now();
                    {
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        let (asked, own) = execute_recorded(&epd_stage, &mut ctx)
                            .await
                            .expect("vllm epd text n=2 kept on full decode");
                        assert!(
                            asked > 0 && own == 0,
                            "vllm epd text n=2 first: ({asked}, {own})"
                        );
                        assert_eq!(store.live(gw), 1);
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("vllm epd text first released", &store, gw, t3).await;

                    let t4 = Instant::now();
                    {
                        let plan = ExecutionPlan::EncodePrefillDecode {
                            request: ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
                                sampling_params: Some(vllm::SamplingParams {
                                    n: 2,
                                    ..Default::default()
                                }),
                                ..Default::default()
                            })),
                        };
                        let mut retry_ctx = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Vllm));
                        let (asked, own) = reselect_recorded(&epd_stage, &mut retry_ctx, &plan)
                            .await
                            .expect("vllm epd text n=2 retry kept on full decode");
                        assert!(
                            asked > 0 && own == 0,
                            "vllm epd text n=2 retry: ({asked}, {own})"
                        );
                        assert_eq!(store.live(gw), 1);
                        let ahead = retry_ctx.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("vllm epd text retry released", &store, gw, t4).await;
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        0
                    );

                    let t5 = Instant::now();
                    {
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        ctx.state.preparation = Some(PreparationOutput::Generate {
                            original_text: Some("long".to_owned()),
                            token_ids: vec![1; 5000],
                        });
                        let (asked, own) = execute_recorded(&epd_stage, &mut ctx)
                            .await
                            .expect("oversized vllm epd text falls back locally");
                        assert!(
                            asked == 0 && own > 0,
                            "oversized vllm epd text must give up full target: ({asked}, {own})"
                        );
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("vllm epd wide released", &store, gw, t5).await;

                    let t6 = Instant::now();
                    {
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        ctx.state.multimodal_refs =
                            Some(multimodal::MediaPlan::new([MediaContentPart::ImageUrl {
                                url: "https://example.com/a.png".to_owned().into(),
                                detail: None,
                                max_long_side_pixel: None,
                                uuid: None,
                            }]));
                        let (asked, own) = execute_recorded(&pd_stage, &mut ctx)
                            .await
                            .expect("vllm pd refs n=2 falls back locally");
                        assert!(
                            asked == 0 && own > 0,
                            "vllm pd refs n=2 must give up full target: ({asked}, {own})"
                        );
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("vllm pd refs released", &store, gw, t6).await;
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        2
                    );

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn a_vllm_lm_only_decode_and_sglang_epd_give_up_full_targets() {
            use llm_multimodal::MediaContentPart;
            use smg_grand_central::store::EncodeHandoff as StoreHandoff;
            use smg_grpc_client::common_proto::Modality as ProtoModality;

            use crate::routers::grpc::common::stages::{
                encode::test_capability, request_execution::tests::prepared_image_plan,
            };

            counted_alone(|counted| async move {
                const VLLM_PAIR: [&str; 2] = ["grpc://127.0.0.1:8542", "grpc://127.0.0.1:8543"];
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                {
                    let (controller, _spec) = controller_with_a_pair_spec().await;
                    let address = controller
                        .addresses()
                        .of(Scope::Gateway)
                        .expect("the gateway scope is mounted");
                    let mut readiness = controller.readiness();
                    let (store, holder) = (controller.store(), controller.workers());
                    let (stop, stopped) = oneshot::channel::<()>();
                    let served = controller.serve(controller_shutdown(stopped));

                    let tell_vllm =
                        |url: &str, role: Role, vision: bool, labels: &[(&str, &str)]| {
                            let mut stated = WorkerFacts {
                                key: url.to_owned(),
                                engine: url.to_owned(),
                                incarnation: 1,
                                role,
                                models: vec![MODEL.to_owned()],
                                dp_size: 1,
                                wire_modes: WireModes::GRPC,
                                engine_kind: "vllm".to_owned(),
                                vision,
                                labels: labels
                                    .iter()
                                    .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                                    .collect(),
                                health: HealthPolicy {
                                    probes: false,
                                    ..HealthPolicy::default()
                                },
                                ..WorkerFacts::default()
                            };
                            stated.demand_facts.references = true;
                            let id = holder
                                .upsert(&store, stated, Registrant::Control)
                                .expect("store takes row")
                                .id();
                            let revision = holder.read_row(id).expect("row stands").revision;
                            holder.connect_row(&store, id, revision);
                        };

                    let gateway = async {
                        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                        tell_vllm(
                            VLLM_PAIR[0],
                            Role::Prefill,
                            true,
                            &[
                                ("mm_processor", "inprocess"),
                                ("mm_media_ref_schemes", "http,https,data"),
                            ],
                        );
                        tell_vllm(
                            VLLM_PAIR[1],
                            Role::Decode,
                            false,
                            &[
                                ("max_running_requests", "1"),
                                ("supports_vision", "false"),
                                ("mm_processor", "inprocess"),
                                ("mm_media_ref_schemes", "http,https,data"),
                            ],
                        );
                        let app = gateway_following_a_pair(address, VLLM_PAIR).await;
                        pair_spec_in_force(&app).await;
                        let stage = pair_stage_of(&app);
                        let decode = app
                            .worker_registry
                            .get_by_url(VLLM_PAIR[1])
                            .expect("decode");
                        let warmup = || async {
                            let mut ctx = generate_ctx(&app);
                            stage.execute(&mut ctx).await.expect("warm pair");
                            ctx
                        };
                        drop(first_controller_pick(&counted, &warmup).await);
                        let gw = gateway_id(&app);
                        until("warmup lease released", || store.live(gw) == 0).await;
                        let Tried::Claimed(_occupying) = pd_admission::try_admit_decode(&decode, 1)
                        else {
                            panic!("occupying decode slot");
                        };
                        let before =
                            placed_without_controller(&app, &["reason=\"no-target-held\""]);

                        let t1 = Instant::now();
                        {
                            let body = serde_json::json!({
                                "model": MODEL,
                                "text": "Hello",
                                "sampling_params": { "n": 2 }
                            });
                            let mut ctx = ctx_of(&app, body);
                            ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                            let (asked, own) = execute_recorded(&stage, &mut ctx)
                                .await
                                .expect("lm-only mm n=2 falls back locally");
                            assert!(asked == 0 && own > 0, "lm-only mm n=2: ({asked}, {own})");
                            let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                            let (prefill_guard, count) = ahead.sent();
                            count.count();
                            drop(prefill_guard);
                        }
                        released_before_ttl("lm-only mm released", &store, gw, t1).await;

                        let t2 = Instant::now();
                        {
                            let body = serde_json::json!({
                                "model": MODEL,
                                "text": "Hello",
                                "sampling_params": { "n": 2 }
                            });
                            let mut ctx = ctx_of(&app, body);
                            ctx.state.multimodal_refs =
                                Some(multimodal::MediaPlan::new([MediaContentPart::ImageUrl {
                                    url: "https://example.com/a.png".to_owned().into(),
                                    detail: None,
                                    max_long_side_pixel: None,
                                    uuid: None,
                                }]));
                            let (asked, own) = execute_recorded(&stage, &mut ctx)
                                .await
                                .expect("lm-only refs n=2 falls back locally");
                            assert!(asked == 0 && own > 0, "lm-only refs n=2: ({asked}, {own})");
                            let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                            let (prefill_guard, count) = ahead.sent();
                            count.count();
                            drop(prefill_guard);
                        }
                        released_before_ttl("lm-only refs released", &store, gw, t2).await;

                        let t3 = Instant::now();
                        {
                            let plan = ExecutionPlan::PrefillDecode(ProtoGenerateRequest::Vllm(
                                Box::new(vllm::GenerateRequest {
                                    sampling_params: Some(vllm::SamplingParams {
                                        n: 2,
                                        ..Default::default()
                                    }),
                                    media_refs: Some(vllm::MediaRefs {
                                        items: vec![vllm::MediaRef {
                                            modality: ProtoModality::Image as i32,
                                            url: "https://example.com/a.png".to_owned(),
                                            ..Default::default()
                                        }],
                                    }),
                                    ..Default::default()
                                }),
                            ));
                            let mut wire = grpc_wire(RuntimeType::Vllm);
                            wire.requires_media_refs = true;
                            let mut retry_ctx = dispatch_ctx(MODEL, wire);
                            let (asked, own) = reselect_recorded(&stage, &mut retry_ctx, &plan)
                                .await
                                .expect("lm-only refs retry falls back locally");
                            assert!(
                                asked == 0 && own > 0,
                                "lm-only refs retry: ({asked}, {own})"
                            );
                            let ahead = retry_ctx.pd_prefill_guard.take().expect("prefill guard");
                            let (prefill_guard, count) = ahead.sent();
                            count.count();
                            drop(prefill_guard);
                        }
                        released_before_ttl("lm-only refs retry released", &store, gw, t3).await;
                        assert_eq!(
                            placed_without_controller(&app, &["reason=\"no-target-held\""])
                                - before,
                            3
                        );
                        stop.send(()).expect("the controller still serves");
                    };
                    let (served, ()) = tokio::join!(served, gateway);
                    served.expect("the controller stops clean");
                }
            });

            counted_alone(|counted| async move {
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                const SG_ENCODE: &str = "grpc://127.0.0.1:8545";
                const SG_PREFILL: &str = "grpc://127.0.0.1:8546";
                const SG_DECODE: &str = "grpc://127.0.0.1:8547";
                let spec = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin")
                    .expect("epd spec");
                let (controller, _spec) = controller_with_pair_spec(&spec).await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let tell_sg = |url: &str, role: Role, wt: WorkerType, window: Option<&str>| {
                    let cap_json = serde_json::to_string(&test_capability(wt, 2)).unwrap();
                    let parsed: prepared_input::PreparedInputCapability =
                        serde_json::from_str(&cap_json).unwrap();
                    let mut labels = std::collections::BTreeMap::from([
                        ("sglang_prepared".to_owned(), cap_json),
                        (
                            "sglang_prepared_key".to_owned(),
                            "same-pd-contract".to_owned(),
                        ),
                        (
                            "mm_processor".to_owned(),
                            if role == Role::Encode { "smg" } else { "" }.to_owned(),
                        ),
                        (
                            "mm_media_ref_schemes".to_owned(),
                            "http,https,data".to_owned(),
                        ),
                    ]);
                    if let Some(w) = window {
                        labels.insert("max_running_requests".to_owned(), w.to_owned());
                    }
                    let mut stated = WorkerFacts {
                        key: url.to_owned(),
                        engine: url.to_owned(),
                        incarnation: 1,
                        role,
                        models: vec![MODEL.to_owned()],
                        dp_size: 1,
                        wire_modes: WireModes::GRPC,
                        engine_kind: "sglang".to_owned(),
                        vision: true,
                        labels,
                        health: HealthPolicy {
                            probes: false,
                            ..HealthPolicy::default()
                        },
                        ..WorkerFacts::default()
                    };
                    if role != Role::Decode {
                        stated.encode.handoff = StoreHandoff::PreparedInput;
                        stated.encode.contract = encode::prepared_contract(&parsed, wt);
                        stated.encode.references = role == Role::Encode;
                    }
                    let id = holder
                        .upsert(&store, stated, Registrant::Control)
                        .expect("store takes row")
                        .id();
                    let revision = holder.read_row(id).expect("row stands").revision;
                    holder.connect_row(&store, id, revision);
                };

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_sg(SG_PREFILL, Role::Prefill, WorkerType::Prefill, None);
                    tell_sg(SG_DECODE, Role::Decode, WorkerType::Decode, Some("1"));
                    let app = gateway_following_a_pair(address, [SG_PREFILL, SG_DECODE]).await;
                    tell_sg(SG_ENCODE, Role::Encode, WorkerType::Encode, None);
                    until("all three sglang epd workers followed", || {
                        let workers = app.worker_registry.get_all();
                        workers.len() == 3 && workers.iter().all(|w| w.is_healthy())
                    })
                    .await;
                    pair_spec_in_force_for(&app, &spec).await;
                    let stage = WorkerSelectionStage::new(
                        Arc::clone(&app.worker_registry),
                        Arc::clone(&app.policy_registry),
                        WorkerSelectionMode::EncodePrefillDecode,
                        None,
                    );
                    let decode = app.worker_registry.get_by_url(SG_DECODE).expect("decode");
                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm epd");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;
                    let Tried::Claimed(_occupying) = pd_admission::try_admit_decode(&decode, 1)
                    else {
                        panic!("occupying decode slot");
                    };
                    let before = placed_without_controller(&app, &["reason=\"no-target-held\""]);

                    let t1 = Instant::now();
                    {
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("sglang epd intermediate falls back locally");
                        assert!(
                            asked == 0 && own > 0,
                            "sglang epd intermediate must give up full target: ({asked}, {own})"
                        );
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("sglang epd mm released", &store, gw, t1).await;

                    let t2 = Instant::now();
                    {
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        ctx.state.encode_outputs = Some(EncodeOutputs::PreparedInput(Box::new(
                            prepared_image_plan(1),
                        )));
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("sglang prepared epd n=2 falls back locally");
                        assert!(
                            asked == 0 && own > 0,
                            "sglang prepared epd n=2 must give up full target: ({asked}, {own})"
                        );
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("sglang prepared epd released", &store, gw, t2).await;

                    let t3 = Instant::now();
                    {
                        let body = serde_json::json!({
                            "model": MODEL,
                            "text": "Hello",
                            "sampling_params": { "n": 2 }
                        });
                        let mut ctx = ctx_of(&app, body);
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("sglang epd text n=2 falls back locally");
                        assert!(
                            asked == 0 && own > 0,
                            "sglang epd text n=2 must give up full target: ({asked}, {own})"
                        );
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("sglang epd text released", &store, gw, t3).await;
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""]) - before,
                        3
                    );

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        fn u8_image_intermediate() -> multimodal::MultimodalIntermediate {
            use llm_multimodal::{
                EncoderFieldLayouts, EncoderInput, ImageDetail, ImageFrame, ImageSource, PixelNorm,
                PlaceholderRange, PreprocessedEncoderInputs,
            };
            use ndarray::{ArrayD, IxDyn};

            use crate::routers::grpc::multimodal::{
                MediaBatch, MultimodalIntermediate, PrecomputedMultimodalIntermediate,
                PromptBinding,
            };

            MultimodalIntermediate::try_new(vec![PrecomputedMultimodalIntermediate {
                preprocessed: PreprocessedEncoderInputs {
                    encoder_input: EncoderInput::U8 {
                        patches: ArrayD::from_shape_vec(IxDyn(&[1, 3]), vec![10, 20, 30]).unwrap(),
                        norm: PixelNorm {
                            scale: 1.0 / 255.0,
                            offset: [0.0; 3],
                            divisor: [1.0; 3],
                            channel_block: 1,
                        },
                    },
                    feature_token_counts: vec![1],
                    item_sizes: vec![(1, 1)],
                    model_specific: HashMap::new(),
                },
                media: MediaBatch::Images(vec![Arc::new(ImageFrame::new(
                    image::DynamicImage::new_rgb8(1, 1),
                    bytes::Bytes::from_static(b"image"),
                    ImageDetail::Auto,
                    ImageSource::InlineBytes,
                    "u8-image-hash".to_string(),
                ))]),
                bindings: vec![PromptBinding {
                    item_index: 0,
                    prompt_ordinal: 0,
                    structural: PlaceholderRange {
                        offset: 0,
                        length: 1,
                    },
                    patches: vec![],
                }],
                placeholder_token_id: Some(10),
                field_layouts: EncoderFieldLayouts::default(),
                keep_on_cpu_keys: vec![],
                encoder_input_key: None,
                video_timestamps: None,
            }])
            .unwrap()
        }

        #[test]
        fn a_device_normalizing_vllm_prefill_gives_up_full_target_for_float_pixels_in_a_mixed_pool()
        {
            counted_alone(|counted| async move {
                const P_DEV: &str = "grpc://127.0.0.1:8550";
                const P_HOST: &str = "grpc://127.0.0.1:8551";
                const D1: &str = "grpc://127.0.0.1:8552";
                const D2: &str = "grpc://127.0.0.1:8553";
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let (controller, _spec) = controller_with_a_pair_spec().await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let tell_vllm = |url: &str, role: Role, labels: &[(&str, &str)]| {
                    let stated = WorkerFacts {
                        key: url.to_owned(),
                        engine: url.to_owned(),
                        incarnation: 1,
                        role,
                        models: vec![MODEL.to_owned()],
                        dp_size: 1,
                        wire_modes: WireModes::GRPC,
                        engine_kind: "vllm".to_owned(),
                        vision: true,
                        labels: labels
                            .iter()
                            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                            .collect(),
                        health: HealthPolicy {
                            probes: false,
                            ..HealthPolicy::default()
                        },
                        ..WorkerFacts::default()
                    };
                    let id = holder
                        .upsert(&store, stated, Registrant::Control)
                        .expect("store takes row")
                        .id();
                    let revision = holder.read_row(id).expect("row stands").revision;
                    holder.connect_row(&store, id, revision);
                };

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_vllm(P_DEV, Role::Prefill, &[("mm_device_do_normalize", "true")]);
                    tell_vllm(D1, Role::Decode, &[("max_running_requests", "1")]);
                    let app = gateway_following_a_pair(address, [P_DEV, D1]).await;
                    tell_vllm(P_HOST, Role::Prefill, &[]);
                    tell_vllm(D2, Role::Decode, &[("max_running_requests", "1")]);
                    until("all four vllm workers followed", || {
                        let workers = app.worker_registry.get_all();
                        workers.len() == 4 && workers.iter().all(|w| w.is_healthy())
                    })
                    .await;
                    pair_spec_in_force(&app).await;
                    let stage = pair_stage_of(&app);
                    let d1 = app.worker_registry.get_by_url(D1).expect("d1");
                    let d2 = app.worker_registry.get_by_url(D2).expect("d2");

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm pair");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let Tried::Claimed(claim_d1) = pd_admission::try_admit_decode(&d1, 1) else {
                        panic!("occupying d1");
                    };
                    let Tried::Claimed(claim_d2) = pd_admission::try_admit_decode(&d2, 1) else {
                        panic!("occupying d2");
                    };
                    let _claims = (claim_d1, claim_d2);
                    let before = placed_without_controller(&app, &["reason=\"no-target-held\""]);

                    let mut kept_host = 0usize;
                    let mut fell_back = 0usize;
                    for _ in 0..2 {
                        let started = Instant::now();
                        {
                            let body = serde_json::json!({
                                "model": MODEL,
                                "text": "Hello",
                                "sampling_params": { "n": 2 }
                            });
                            let mut ctx = ctx_of(&app, body);
                            ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                            let (asked, own) = execute_recorded(&stage, &mut ctx)
                                .await
                                .expect("float image request placed");
                            let p_url = ctx
                                .state
                                .workers
                                .as_ref()
                                .expect("workers")
                                .prefill_worker()
                                .expect("p")
                                .url()
                                .to_owned();
                            if asked > 0 && own == 0 {
                                assert_eq!(
                                    p_url, P_HOST,
                                    "device-normalizing vLLM prefill must not keep full target for float pixels"
                                );
                                kept_host += 1;
                            } else {
                                assert!(
                                    asked == 0 && own > 0,
                                    "expected local fallback: ({asked}, {own})"
                                );
                                fell_back += 1;
                            }
                            let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                            let (prefill_guard, count) = ahead.sent();
                            count.count();
                            drop(prefill_guard);
                        }
                        released_before_ttl("float image lease released", &store, gw, started)
                            .await;
                    }
                    assert_eq!((kept_host, fell_back), (1, 1));
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""]) - before,
                        1
                    );

                    for (label, make_mm) in [
                        (
                            "u8 image",
                            u8_image_intermediate as fn() -> multimodal::MultimodalIntermediate,
                        ),
                        (
                            "audio",
                            audio_intermediate as fn() -> multimodal::MultimodalIntermediate,
                        ),
                    ] {
                        let mut kept = std::collections::HashSet::new();
                        for _ in 0..2 {
                            let started = Instant::now();
                            {
                                let body = serde_json::json!({
                                    "model": MODEL,
                                    "text": "Hello",
                                    "sampling_params": { "n": 2 }
                                });
                                let mut ctx = ctx_of(&app, body);
                                ctx.state.multimodal_intermediate = Some(make_mm());
                                let (asked, own) = execute_recorded(&stage, &mut ctx)
                                    .await
                                    .expect("compatible batch kept");
                                assert!(
                                    asked > 0 && own == 0,
                                    "{label} must keep controller full target: ({asked}, {own})"
                                );
                                let p_url = ctx
                                    .state
                                    .workers
                                    .as_ref()
                                    .expect("workers")
                                    .prefill_worker()
                                    .expect("p")
                                    .url()
                                    .to_owned();
                                kept.insert(p_url);
                                let ahead =
                                    ctx.state.pd_prefill_guard.take().expect("prefill guard");
                                let (prefill_guard, count) = ahead.sent();
                                count.count();
                                drop(prefill_guard);
                            }
                            released_before_ttl("compatible lease released", &store, gw, started)
                                .await;
                        }
                        assert!(
                            kept.contains(P_DEV) && kept.contains(P_HOST),
                            "{label}: {kept:?}"
                        );
                    }
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""]) - before,
                        1
                    );
                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn a_runtime_without_pd_protocol_gives_up_full_target() {
            counted_alone(|counted| async move {
                const PAIR: [&str; 2] = ["grpc://127.0.0.1:8506", "grpc://127.0.0.1:8507"];
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let (controller, _spec) = controller_with_a_pair_spec().await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_side(&holder, &store, PAIR[0], Role::Prefill, "trtllm");
                    tell_labelled(
                        &holder,
                        &store,
                        PAIR[1],
                        Role::Decode,
                        ("trtllm", 0),
                        Some(("max_running_requests", "1")),
                    );
                    let app = gateway_following_a_pair(address, PAIR).await;
                    pair_spec_in_force(&app).await;
                    let stage = pair_stage_of(&app);
                    let decode_worker = app.worker_registry.get_by_url(PAIR[1]).expect("decode");
                    assert_eq!(
                        decode_worker.metadata().spec.runtime_type,
                        RuntimeType::Trtllm
                    );
                    assert!(PdProtocol::for_runtime(RuntimeType::Trtllm).is_none());

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm pair");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let Tried::Claimed(_occupying) =
                        pd_admission::try_admit_decode(&decode_worker, 1)
                    else {
                        panic!("occupying decode slot");
                    };
                    let before_no_target =
                        placed_without_controller(&app, &["reason=\"no-target-held\""]);

                    let started = Instant::now();
                    {
                        let mut ctx = generate_ctx(&app);
                        let (asked, own) = execute_recorded(&stage, &mut ctx)
                            .await
                            .expect("local fallback places unsupported pd runtime");
                        assert!(
                            asked == 0 && own > 0,
                            "runtime without PD protocol must give up full target: ({asked}, {own})"
                        );
                        let ahead = ctx.state.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    released_before_ttl("trtllm lease released", &store, gw, started).await;
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        1
                    );

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn a_parallel_pd_pair_retry_with_two_samples_gives_up_full_one_slot_target() {
            use smg_grpc_client::sglang_proto as sglang;

            counted_alone(|counted| async move {
                const PAIR: [&str; 2] = ["grpc://127.0.0.1:8498", "grpc://127.0.0.1:8499"];
                let _on = pd_admission::disable_for_thread(false);
                let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
                let (controller, _spec) = controller_with_a_pair_spec().await;
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (store, holder) = (controller.store(), controller.workers());
                let (stop, stopped) = oneshot::channel::<()>();
                let served = controller.serve(controller_shutdown(stopped));

                let gateway = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    tell_side(&holder, &store, PAIR[0], Role::Prefill, "sglang");
                    tell_decode_window(&holder, &store, PAIR[1], "1");
                    let app = gateway_following_a_pair(address, PAIR).await;
                    pair_spec_in_force(&app).await;
                    let stage = pair_stage_of(&app);
                    let decode_worker = app.worker_registry.get_by_url(PAIR[1]).expect("decode");

                    let warmup = || async {
                        let mut ctx = generate_ctx(&app);
                        stage.execute(&mut ctx).await.expect("warm pair");
                        ctx
                    };
                    drop(first_controller_pick(&counted, &warmup).await);
                    let gw = gateway_id(&app);
                    until("warmup lease released", || store.live(gw) == 0).await;

                    let Tried::Claimed(_occupying) =
                        pd_admission::try_admit_decode(&decode_worker, 1)
                    else {
                        panic!("occupying decode slot");
                    };

                    let before_no_target =
                        placed_without_controller(&app, &["reason=\"no-target-held\""]);
                    let retry_started = Instant::now();
                    {
                        let plan = ExecutionPlan::PrefillDecode(ProtoGenerateRequest::Sglang(
                            Box::new(sglang::GenerateRequest {
                                sampling_params: Some(sglang::SamplingParams {
                                    n: 2,
                                    ..Default::default()
                                }),
                                ..Default::default()
                            }),
                        ));
                        let mut retry_ctx = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Sglang));
                        let (asked, own) = reselect_recorded(&stage, &mut retry_ctx, &plan)
                            .await
                            .expect("local fallback places retry");
                        assert!(
                            asked == 0 && own > 0,
                            "parallel n=2 retry must fall back locally: ({asked}, {own})"
                        );
                        let ahead = retry_ctx.pd_prefill_guard.take().expect("prefill guard");
                        let (prefill_guard, count) = ahead.sent();
                        count.count();
                        drop(prefill_guard);
                    }
                    assert_eq!(
                        placed_without_controller(&app, &["reason=\"no-target-held\""])
                            - before_no_target,
                        1
                    );
                    released_before_ttl("retry lease released", &store, gw, retry_started).await;

                    stop.send(()).expect("the controller still serves");
                };
                let (served, ()) = tokio::join!(served, gateway);
                served.expect("the controller stops clean");
            });
        }

        #[test]
        fn first_placement_and_retry_agree_on_one_decode_room() {
            use llm_multimodal::registry::transcription::FAMILIES;
            use openai_protocol::{chat::ChatCompletionRequest, completion::CompletionRequest};
            use smg_grpc_client::{sglang_proto as sglang, tokenspeed_proto as ts};

            use crate::routers::grpc::{
                context::{CompletionItem, EmbeddingInput, ExecutionPlanKind},
                proto_wrapper::ProtoRequest,
                spec::TranscriptionResponseFormat,
                ProcessedMessages,
            };

            let gen_req = |n: u32| -> RequestType {
                let req: GenerateRequest = serde_json::from_value(serde_json::json!({
                    "model": MODEL,
                    "text": "Hi",
                    "sampling_params": { "n": n }
                }))
                .unwrap();
                RequestType::Generate(Arc::new(req))
            };
            let gen_prep = PreparationOutput::Generate {
                original_text: Some("Hi".to_owned()),
                token_ids: vec![1],
            };
            let vllm_proto = |n: u32, mm: bool, refs: bool| {
                ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
                    sampling_params: Some(vllm::SamplingParams {
                        n,
                        ..Default::default()
                    }),
                    mm_inputs: mm.then(vllm::MultimodalInputs::default),
                    media_refs: refs.then(vllm::MediaRefs::default),
                    ..Default::default()
                }))
            };
            let sglang_proto = |n: u32, mm: bool| {
                ProtoGenerateRequest::Sglang(Box::new(sglang::GenerateRequest {
                    sampling_params: Some(sglang::SamplingParams {
                        n,
                        ..Default::default()
                    }),
                    mm_inputs: mm.then(Box::default),
                    ..Default::default()
                }))
            };
            let ts_proto = |n: u32, mm: bool| {
                ProtoGenerateRequest::TokenSpeed(Box::new(ts::GenerateRequest {
                    sampling_params: Some(ts::SamplingParams {
                        n,
                        ..Default::default()
                    }),
                    mm_inputs: mm.then(ts::MultimodalInputs::default),
                    ..Default::default()
                }))
            };

            let pd = WorkerSelectionMode::PrefillDecode;
            let epd = WorkerSelectionMode::EncodePrefillDecode;
            let cases = [
                (
                    "pd n=1 vllm text",
                    pd,
                    1,
                    (false, false),
                    false,
                    false,
                    false,
                    ExecutionPlan::PrefillDecode(vllm_proto(1, false, false)),
                    OneDecodeRoom::Always,
                ),
                (
                    "pd n=1 sglang text",
                    pd,
                    1,
                    (false, false),
                    false,
                    false,
                    false,
                    ExecutionPlan::PrefillDecode(sglang_proto(1, false)),
                    OneDecodeRoom::Always,
                ),
                (
                    "pd n=1 tokenspeed text",
                    pd,
                    1,
                    (false, false),
                    false,
                    false,
                    false,
                    ExecutionPlan::PrefillDecode(ts_proto(1, false)),
                    OneDecodeRoom::Always,
                ),
                (
                    "pd n=1 compiled template",
                    pd,
                    1,
                    (false, false),
                    false,
                    false,
                    true,
                    ExecutionPlan::PrefillDecode(sglang_proto(1, false)),
                    OneDecodeRoom::Never,
                ),
                (
                    "pd n=1 tokenspeed mm",
                    pd,
                    1,
                    (false, true),
                    false,
                    false,
                    false,
                    ExecutionPlan::PrefillDecode(ts_proto(1, true)),
                    OneDecodeRoom::Always,
                ),
                (
                    "pd n=1 vllm media refs",
                    pd,
                    1,
                    (true, false),
                    true,
                    false,
                    false,
                    ExecutionPlan::PrefillDecode(vllm_proto(1, false, true)),
                    OneDecodeRoom::Never,
                ),
                (
                    "pd n=2 sglang media refs",
                    pd,
                    2,
                    (true, false),
                    true,
                    false,
                    false,
                    ExecutionPlan::PrefillDecode(sglang_proto(2, true)),
                    OneDecodeRoom::Never,
                ),
                (
                    "pd n=2 vllm text",
                    pd,
                    2,
                    (false, false),
                    false,
                    false,
                    false,
                    ExecutionPlan::PrefillDecode(vllm_proto(2, false, false)),
                    OneDecodeRoom::Sequential,
                ),
                (
                    "pd n=2 vllm compiled template",
                    pd,
                    2,
                    (false, false),
                    false,
                    false,
                    true,
                    ExecutionPlan::PrefillDecode(vllm_proto(2, false, false)),
                    OneDecodeRoom::Never,
                ),
                (
                    "pd n=2 sglang text",
                    pd,
                    2,
                    (false, false),
                    false,
                    false,
                    false,
                    ExecutionPlan::PrefillDecode(sglang_proto(2, false)),
                    OneDecodeRoom::Sequential,
                ),
                (
                    "pd n=2 tokenspeed mm",
                    pd,
                    2,
                    (false, true),
                    false,
                    false,
                    false,
                    ExecutionPlan::PrefillDecode(ts_proto(2, true)),
                    OneDecodeRoom::Always,
                ),
                (
                    "pd n=2 sglang mm",
                    pd,
                    2,
                    (false, true),
                    false,
                    false,
                    false,
                    ExecutionPlan::PrefillDecode(sglang_proto(2, true)),
                    OneDecodeRoom::Always,
                ),
                (
                    "epd n=1 text",
                    epd,
                    1,
                    (false, false),
                    false,
                    false,
                    false,
                    ExecutionPlan::EncodePrefillDecode {
                        request: sglang_proto(1, false),
                    },
                    OneDecodeRoom::Always,
                ),
                (
                    "epd n=2 text",
                    epd,
                    2,
                    (false, false),
                    false,
                    false,
                    false,
                    ExecutionPlan::EncodePrefillDecode {
                        request: vllm_proto(2, false, false),
                    },
                    OneDecodeRoom::Sequential,
                ),
                (
                    "epd n=1 vllm push mm",
                    epd,
                    1,
                    (false, true),
                    false,
                    false,
                    false,
                    ExecutionPlan::EncodePrefillDecode {
                        request: vllm_proto(1, true, false),
                    },
                    OneDecodeRoom::RendezvousEncode,
                ),
                (
                    "epd n=2 tokenspeed rendezvous mm",
                    epd,
                    2,
                    (false, true),
                    false,
                    false,
                    false,
                    ExecutionPlan::EncodePrefillDecode {
                        request: ts_proto(2, true),
                    },
                    OneDecodeRoom::RendezvousEncode,
                ),
                (
                    "epd n=2 sglang prepared",
                    epd,
                    2,
                    (true, false),
                    false,
                    true,
                    false,
                    ExecutionPlan::EncodePrefillDecode {
                        request: sglang_proto(2, false),
                    },
                    OneDecodeRoom::Never,
                ),
                (
                    "epd n=2 media refs",
                    epd,
                    2,
                    (true, false),
                    true,
                    false,
                    false,
                    ExecutionPlan::EncodePrefillDecode {
                        request: vllm_proto(2, false, true),
                    },
                    OneDecodeRoom::Never,
                ),
                (
                    "single n=1",
                    pd,
                    1,
                    (false, false),
                    false,
                    false,
                    false,
                    ExecutionPlan::Single(ProtoRequest::Generate(vllm_proto(1, false, false))),
                    OneDecodeRoom::Never,
                ),
            ];
            for (
                name,
                mode,
                n,
                media,
                requires_media_refs,
                has_prepared_input,
                compiled,
                plan,
                expected,
            ) in cases
            {
                let plan_one = plan_one_decode_room(
                    mode,
                    &plan,
                    requires_media_refs,
                    has_prepared_input,
                    compiled,
                );
                assert_eq!(plan_one, expected, "{name}: plan_one_decode_room");
                if !matches!(plan, ExecutionPlan::Single(_)) {
                    let first_one =
                        first_one_decode_room(mode, &gen_req(n), &gen_prep, media, compiled);
                    assert_eq!(first_one, expected, "{name}: first_one_decode_room");
                    assert_eq!(first_one, plan_one, "{name}: first/retry parity");
                }
            }
            let cmpl_one: CompletionRequest =
                serde_json::from_value(serde_json::json!({"model": MODEL, "prompt": "Hi"}))
                    .unwrap();
            let item = || CompletionItem {
                text: "Hi".to_owned(),
                token_ids: vec![1],
            };
            let single_cmpl = PreparationOutput::Completion {
                items: vec![item()],
                joined_routing_text: None,
            };
            let batch_cmpl = PreparationOutput::Completion {
                items: vec![item(), item()],
                joined_routing_text: None,
            };
            let empty_cmpl = PreparationOutput::Completion {
                items: Vec::new(),
                joined_routing_text: None,
            };
            let batch_plan = ExecutionPlan::Batch {
                kind: ExecutionPlanKind::PrefillDecode,
                shared_request_id: "batch".to_owned(),
                requests: vec![vllm_proto(1, false, false), vllm_proto(1, false, false)],
            };
            let chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .expect("chat");
            let transcription = PreparationOutput::Transcription {
                token_ids: vec![1],
                processed_messages: ProcessedMessages {
                    text: "hi".to_owned(),
                    unbilled_prompt_tokens: 0,
                    continued_final_message: false,
                    generation_prompt: true,
                },
                chat_request: Arc::new(chat),
                format: TranscriptionResponseFormat::Json,
                family: FAMILIES[0],
            };
            assert_eq!(
                first_one_decode_room(
                    pd,
                    &RequestType::Completion(Arc::new(cmpl_one.clone())),
                    &single_cmpl,
                    (false, false),
                    false
                ),
                OneDecodeRoom::Always
            );
            let cmpl_two = CompletionRequest {
                n: Some(2),
                ..cmpl_one.clone()
            };
            for request in [cmpl_one.clone(), cmpl_two] {
                assert_eq!(
                    first_one_decode_room(
                        pd,
                        &RequestType::Completion(Arc::new(request)),
                        &batch_cmpl,
                        (false, false),
                        false
                    ),
                    OneDecodeRoom::Never
                );
            }
            assert_eq!(
                plan_one_decode_room(pd, &batch_plan, false, false, false),
                OneDecodeRoom::Never
            );
            assert_eq!(
                first_one_decode_room(
                    pd,
                    &RequestType::Completion(Arc::new(cmpl_one.clone())),
                    &empty_cmpl,
                    (false, false),
                    false
                ),
                OneDecodeRoom::Never
            );
            assert_eq!(
                first_one_decode_room(
                    pd,
                    &RequestType::Completion(Arc::new(cmpl_one.clone())),
                    &transcription,
                    (false, false),
                    false
                ),
                OneDecodeRoom::Never
            );
            let embed = PreparationOutput::Embedding {
                inputs: vec![EmbeddingInput {
                    text: Some("Hi".to_owned()),
                    token_ids: vec![1],
                }],
            };
            assert_eq!(
                first_one_decode_room(
                    pd,
                    &RequestType::Completion(Arc::new(cmpl_one)),
                    &embed,
                    (false, false),
                    false
                ),
                OneDecodeRoom::Never
            );
        }
    }

    #[test]
    fn the_regular_stages_load_guards_tell_the_engine_the_dispatch_and_the_end() {
        use crate::routers::{
            common::placement::tests::hearing_engine_on, grpc::context::LoadGuards,
        };

        let model_id = "test-model-engine-guards";
        let (stage, policies) = stage_and_policies(model_id, 2);
        let heard = hearing_engine_on(&policies);
        let said = || heard.lock().expect("the stage heard").clone();

        let selection = WorkerSelection::Single {
            worker: regular_pick(&stage, model_id, None),
        };
        assert_eq!(said(), ["issued"]);
        let guards = LoadGuards::scaled(&selection, Some("the route's own key"), 3);
        assert_eq!(said(), ["issued", "dispatched Single"]);
        drop(selection);
        assert_eq!(said(), ["issued", "dispatched Single"]);
        drop(guards);
        assert_eq!(
            said(),
            ["issued", "dispatched Single", "completed Cancelled"]
        );

        drop(regular_pick(&stage, model_id, None));
        assert_eq!(said()[3..], ["issued", "released Abandoned"]);
    }

    #[tokio::test]
    async fn a_requests_stream_tells_the_engine_its_end_through_the_stages_guards() {
        use crate::routers::{
            common::placement::tests::hearing_engine_on,
            grpc::{
                context::LoadGuards,
                proto_wrapper::{FanoutStream, ProtoStream},
                regular::streaming::tests::eof::{chunk, scripted_stream},
            },
        };

        let model_id = "test-model-engine-stream-end";
        let nothing = || ProtoStream::Fanout(FanoutStream::new(Vec::new()));
        let tracked = |stream: ProtoStream, selection: &WorkerSelection, guards: &LoadGuards| {
            let worker = Arc::clone(selection.single().expect("a single worker"));
            let mut stream = stream.tracked(worker, 0, false);
            stream.report_through(selection.end(Some(guards)));
            stream
        };

        let (stage, policies) = stage_and_policies(model_id, 2);
        let heard = hearing_engine_on(&policies);
        let said = || heard.lock().expect("the stage heard").clone();
        let placed = || WorkerSelection::Single {
            worker: regular_pick(&stage, model_id, None),
        };

        let selection = placed();
        assert!(selection.tells_end());
        let guards = LoadGuards::scaled(&selection, None, 2);
        let mut stream = tracked(nothing(), &selection, &guards);
        assert!(stream.next().await.is_none());
        drop(guards);
        assert_eq!(said(), ["issued", "dispatched Single", "completed Ok 200"]);

        let selection = placed();
        let guards = LoadGuards::new(&selection, None);
        let (failing, _server) = scripted_stream(vec![chunk(0, "a")], "13").await;
        let mut stream = tracked(failing, &selection, &guards);
        assert!(matches!(stream.next().await, Some(Ok(_))));
        assert!(matches!(stream.next().await, Some(Err(_))));
        assert!(stream.next().await.is_none());
        drop((stream, guards));
        assert_eq!(
            said()[3..],
            [
                "issued",
                "dispatched Single",
                "completed ServerError 500 in 0 out 1"
            ]
        );

        let selection = placed();
        let guards = LoadGuards::new(&selection, None);
        let (open, _server) = scripted_stream(vec![chunk(0, "a")], "0").await;
        let mut stream = tracked(open, &selection, &guards);
        assert!(matches!(stream.next().await, Some(Ok(_))));
        drop((stream, guards));
        assert_eq!(
            said()[6..],
            [
                "issued",
                "dispatched Single",
                "completed Cancelled in 0 out 1"
            ]
        );

        let selection = placed();
        let guards = LoadGuards::new(&selection, None);
        let (open, _server) = scripted_stream(vec![chunk(0, "a")], "0").await;
        let mut stream = tracked(open, &selection, &guards);
        assert!(matches!(stream.next().await, Some(Ok(_))));
        stream.abort_past_stop(|| (0, 0, 0));
        drop(guards);
        assert_eq!(
            said()[9..],
            ["issued", "dispatched Single", "completed Ok 200"]
        );
    }

    #[test]
    fn classic_a_requests_stream_has_no_end_to_tell() {
        use crate::routers::{
            common::placement::RequestEnd,
            grpc::{
                context::LoadGuards,
                proto_wrapper::{FanoutStream, ProtoStream},
            },
        };

        let model_id = "test-model-classic-stream-end";
        let (stage, _policies) = stage_and_policies(model_id, 2);
        let stage = WorkerSelectionStage {
            policy_registry: Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
            ..stage
        };
        let selection = WorkerSelection::Single {
            worker: regular_pick(&stage, model_id, None),
        };
        let guards = LoadGuards::new(&selection, None);
        assert!(!selection.tells_end());
        assert!(selection.end(Some(&guards)).is_empty());
        assert!(selection.end(None).is_empty());
        let mut unreported = ProtoStream::Fanout(FanoutStream::new(Vec::new()));
        unreported.report_through(RequestEnd::default());
        assert!(matches!(unreported, ProtoStream::Fanout(_)));
    }

    #[test]
    fn the_stage_states_the_requests_budget_to_the_engine() {
        use crate::routers::common::placement::tests::{hearing_engine_on, hearing_pairs_on};

        let budget = ContextRequirements::of_demand(8, false, Some(64));

        let model_id = "test-model-engine-limit";
        let (stage, policies) = stage_and_policies(model_id, 2);
        let heard = hearing_engine_on(&policies);
        let pick = |context: ContextRequirements| {
            stage
                .select_regular(
                    model_id,
                    context,
                    MediaDemands::NONE,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    &[],
                    placement::Stated::nothing,
                    placement::OwnPlacer(stage.policy_registry.engine()),
                    None,
                    None,
                    None,
                )
                .expect("a worker")
        };
        drop(pick(budget));
        drop(pick(ContextRequirements::default()));
        let released = "released Abandoned";
        assert_eq!(
            *heard.lock().expect("the stage heard"),
            ["limit 64", "issued", released, "issued", released]
        );

        let model_id = "test-model-engine-pair-limit";
        let registry = Arc::new(WorkerRegistry::new());
        register_pd_workers(&registry, model_id, 1);
        let mode = WorkerSelectionMode::PrefillDecode;
        let stage = stage_without_engine(Arc::clone(&registry), mode);
        let heard = hearing_pairs_on(&stage.policy_registry, false);
        let demand = PairDemands::default().with_context(budget);
        let placed = stage.placed_pd_pair(
            model_id,
            PlacementInputs::default(),
            None,
            None,
            demand,
            placement::Stated::nothing,
        );
        drop(placed.unwrap_or_else(|_| panic!("the engine places the pair")));
        assert_eq!(
            heard.lock().expect("the stage heard")[..2],
            ["limit 64", "issued"]
        );
    }

    #[test]
    fn the_regular_stage_hands_the_engine_the_bodys_id() {
        use smg_grand_central::document::{AppliedSpec, KeySourceSpec, PolicySpec, RoutingKeySpec};

        use crate::routers::{common::placement::tests::engine_on, grpc::context::LoadGuards};

        let model_id = "test-model-engine-rid";
        let (stage, policies) = stage_and_policies(model_id, 3);
        let mut document = PolicySpec::preset("consistent_hashing").expect("a stock preset");
        let mut source = KeySourceSpec::default();
        source.rid = true;
        document.view.routing_key = Some(RoutingKeySpec::of(vec![source]));
        let spec = AppliedSpec::validate(&document);
        engine_on(&policies, spec.expect("a valid document"));

        let keyed = WorkerSelection::Single {
            worker: regular_pick(&stage, model_id, Some("conversation-1")),
        };
        let worker = Arc::clone(keyed.single().expect("a single selection"));
        let guards = LoadGuards::new(&keyed, None);
        assert_eq!((worker.load(), worker.routing_key_load()), (1, 1));
        for _ in 0..4 {
            let again = regular_pick(&stage, model_id, Some("conversation-1"));
            assert_eq!(again.url(), worker.url());
        }
        drop(guards);
        assert_eq!((worker.load(), worker.routing_key_load()), (0, 0));

        let plain = WorkerSelection::Single {
            worker: regular_pick(&stage, model_id, None),
        };
        let worker = Arc::clone(plain.single().expect("a single selection"));
        let guards = LoadGuards::new(&plain, None);
        assert_eq!((worker.load(), worker.routing_key_load()), (1, 0));
        drop(guards);
    }

    #[tokio::test]
    async fn a_pairs_stage_keeps_the_bodys_id_for_the_engines_own_decode_call() {
        const ID: &str = "conversation-1_t2";
        async fn turn(mode: WorkerSelectionMode, engine: bool) -> [Option<String>; 2] {
            let registry = Arc::new(WorkerRegistry::new());
            for (url, side) in [
                ("grpc://127.0.0.1:8000", WorkerType::Prefill),
                ("grpc://127.0.0.1:8100", WorkerType::Decode),
            ] {
                registry.register(worker(url, side)).unwrap();
            }
            let policies = Arc::new(epd_policies(None, engine, false));
            let no_key = policies.derive_rid_key(Some(ID)).is_none();
            assert!(no_key, "the sticky override is off");
            let stage = WorkerSelectionStage::new(Arc::clone(&registry), policies, mode, None);
            let body = serde_json::json!({"model": "test-model", "text": "Hello", "rid": ID});
            let mut ctx = prepared_ctx_of(registry, None, body);
            stage.execute(&mut ctx).await.expect("a pair for the model");
            let workers = ctx.state.workers.take().expect("the selection");
            let routing = ctx.state.routing_snapshot.take().expect("the snapshot");
            let ledger = AttemptLedger::default();
            let request = RequestAgain {
                model_id: "test-model",
                routing: &routing,
                headers: None,
                tokens: &[1, 2, 3],
                prefill_prompt_tokens: 0,
                wire: grpc_wire(RuntimeType::Sglang),
                tried: &[],
                attempt: None,
                ledger: &ledger,
                claimed: false,
            };
            let decode = workers.decode().expect("a pair's decode");
            let (stated, _) =
                stage.decode_call(&request, decode, |call| call.inputs.rid.map(str::to_owned));
            [routing.rid.clone(), stated]
        }

        let pair = WorkerSelectionMode::PrefillDecode;
        let encode = WorkerSelectionMode::EncodePrefillDecode;
        for mode in [pair, encode] {
            let id = Some(ID.to_owned());
            assert_eq!(turn(mode, true).await, [id.clone(), id], "{mode:?}");
            assert_eq!(turn(mode, false).await, [None, None], "{mode:?}, classic");
        }
    }

    #[test]
    fn grpc_all_overloaded_sheds_503_instead_of_404() {
        use crate::routers::error::extract_error_code_from_response;

        let model_id = "test-model-overload-shed";
        let worker_registry = Arc::new(WorkerRegistry::new());
        worker_registry.set_overload_shed(true);
        let mut workers = Vec::new();
        for i in 0..2 {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", 8400 + i))
                    .model(ModelCard::new(model_id))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            );
            worker_registry.register(Arc::clone(&worker)).unwrap();
            workers.push(worker);
        }
        let policy_registry = Arc::new(shedding(
            WorkerSelectionMode::Regular,
            PolicyConfig::RoundRobin,
            true,
        ));
        let stage = WorkerSelectionStage::new(
            Arc::clone(&worker_registry),
            policy_registry,
            WorkerSelectionMode::Regular,
            None,
        );

        assert!(stage
            .select_single_worker(model_id, None, None, None, None, None, None, None)
            .is_some());

        worker_registry.set_worker_overloaded(&workers[0], true);
        assert!(
            stage
                .select_single_worker(model_id, None, None, None, None, None, None, None)
                .is_some(),
            "one eligible worker left still serves"
        );

        worker_registry.set_worker_overloaded(&workers[1], true);
        assert!(
            stage
                .select_single_worker(model_id, None, None, None, None, None, None, None)
                .is_none(),
            "the veto empties the candidate pool"
        );

        let response = stage.selection_failure(model_id, &[WorkerType::Regular], None, TEXT);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            extract_error_code_from_response(&response),
            "worker_overload_protection_shed"
        );

        worker_registry.set_worker_overloaded(&workers[0], false);
        assert!(stage
            .select_single_worker(model_id, None, None, None, None, None, None, None)
            .is_some());
        assert_eq!(
            stage
                .selection_failure("no-such-model", &[WorkerType::Regular], None, TEXT)
                .status(),
            StatusCode::NOT_FOUND
        );
    }

    #[test]
    fn an_unavailable_regular_worker_answers_503_not_404() {
        use openai_protocol::worker::WorkerStatus;

        use crate::routers::error::extract_error_code_from_response;
        let model_id = "test-model-unavailable";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:8470")
                .model(ModelCard::new(model_id))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        worker_registry.register(Arc::clone(&worker)).unwrap();
        let stage = WorkerSelectionStage::new(
            Arc::clone(&worker_registry),
            Arc::new(placing("round_robin")),
            WorkerSelectionMode::Regular,
            None,
        );
        worker.set_status(WorkerStatus::NotReady);
        assert!(stage
            .select_single_worker(model_id, None, None, None, None, None, None, None)
            .is_none());

        let response = stage.selection_failure(model_id, &[WorkerType::Regular], None, TEXT);

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            extract_error_code_from_response(&response),
            "no_available_workers"
        );
        assert_eq!(retry_after(&response), Some("1"));
        assert_eq!(
            stage
                .selection_failure("no-such-model", &[WorkerType::Regular], None, TEXT)
                .status(),
            StatusCode::NOT_FOUND
        );
    }

    #[test]
    fn an_unavailable_decode_pool_answers_503_not_404() {
        use openai_protocol::worker::WorkerStatus;

        use crate::routers::{
            common::placement::WorkerRole, error::extract_error_code_from_response,
        };
        let model_id = "test-model-decode-down";
        let worker_registry = Arc::new(WorkerRegistry::new());
        register_pd_workers(&worker_registry, model_id, 1);
        let decode = worker_registry
            .get_routing_pool(model_id, RoutingPool::GrpcDecode)
            .first()
            .cloned()
            .expect("one decode worker registered");
        decode.set_status(WorkerStatus::NotReady);
        let stage = WorkerSelectionStage::new(
            Arc::clone(&worker_registry),
            Arc::new(placing("round_robin")),
            WorkerSelectionMode::PrefillDecode,
            None,
        );

        let fallback = stage.selection_failure(
            model_id,
            &[WorkerType::Prefill, WorkerType::Decode],
            None,
            TEXT,
        );
        let pair = stage.pair_failure(
            model_id,
            PairFailure {
                role: WorkerRole::Decode,
                verdict: PlacementFailure::Unavailable,
            },
        );

        for response in [fallback, pair] {
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                extract_error_code_from_response(&response),
                "no_available_workers"
            );
            assert_eq!(retry_after(&response), Some("1"));
        }
        let absent = stage.pair_failure(
            model_id,
            PairFailure {
                role: WorkerRole::Decode,
                verdict: PlacementFailure::NoCandidates,
            },
        );
        assert_eq!(absent.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            extract_error_code_from_response(&absent),
            "no_available_workers"
        );
        assert!(
            placement::refusal_reason(&absent)
                .is_some_and(|reason| reason.contains("No decode worker")),
            "the refusal names the missing role"
        );
    }

    pub(super) fn retained_plan(ids: &[u32]) -> ExecutionPlan {
        ExecutionPlan::Single(ProtoRequest::Generate(ProtoGenerateRequest::Vllm(
            Box::new(vllm::GenerateRequest {
                request_id: "retained".to_string(),
                input: Some(vllm::generate_request::Input::Tokenized(
                    vllm::TokenizedInput {
                        original_text: String::new(),
                        input_ids: ids.to_vec(),
                    },
                )),
                ..Default::default()
            }),
        )))
    }

    pub(super) fn grpc_wire(runtime: RuntimeType) -> WireConstraint {
        WireConstraint {
            runtime,
            connection: ConnectionMode::Grpc,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
            detail: false,
        }
    }

    pub(super) fn dispatch_ctx(model_id: &str, wire: WireConstraint) -> DispatchContext {
        DispatchContext {
            root_request_id: None,
            request_id: None,
            cache_trace: None,
            attempt: 0,
            ledger: AttemptLedger::default(),
            tried: Vec::new(),
            model_id: model_id.to_string(),
            dispatch_model: model_id.to_string(),
            streaming: false,
            created: 0,
            headers: None,
            caller: None,
            rate_limit_cell: None,
            routing: RoutingSnapshot {
                prefill_image_prefix: None,
                context_requirements: ContextRequirements::default(),
                routing_text: None,
                rid: None,
                cache_namespace: None,
                needs_vision: false,
                decode_needs_vision: false,
                language_model_reads_grids: true,
                cache_partition: CachePartitionDemand::default(),
                runtime_pin: None,
                compiled_reading: false,
            },
            wire,
            constraint_decided_on: None,
            tokenizer: None,
            workers: None,
            pd_stated: placement::Stated::nothing(),
            sticky_key: None,
            clients: None,
            encode_outputs: None,
            encode_watch: None,
            dispatch: None,
            load_guards: None,
            multimodal_inflight: None,
            pd_prefill_guard: None,
            response: Default::default(),
        }
    }

    #[tokio::test]
    async fn reselect_pins_regular_candidates_to_the_retained_wire() {
        let model_id = "wire-pin-model";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, runtime, connection) in [
            (
                "grpc://127.0.0.1:9300",
                RuntimeType::Sglang,
                ConnectionMode::Grpc,
            ),
            (
                "grpc://127.0.0.1:9301",
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
            ),
            (
                "ipc:///tmp/smg-wire-pin",
                RuntimeType::Vllm,
                ConnectionMode::Zmq,
            ),
        ] {
            worker_registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(url)
                        .model(ModelCard::new(model_id))
                        .worker_type(WorkerType::Regular)
                        .connection_mode(connection)
                        .runtime_type(runtime)
                        .health_config(no_health_check())
                        .build(),
                ))
                .unwrap();
        }
        let stage = WorkerSelectionStage::new(
            worker_registry,
            Arc::new(placing("round_robin")),
            WorkerSelectionMode::Regular,
            None,
        );

        let mut ctx = dispatch_ctx(model_id, grpc_wire(RuntimeType::Vllm));
        for _ in 0..8 {
            stage
                .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                .await
                .unwrap();
            match ctx.workers.as_ref().unwrap() {
                WorkerSelection::Single { worker } => {
                    assert_eq!(
                        worker.url(),
                        "grpc://127.0.0.1:9301",
                        "reselect must stay on the retained runtime and transport"
                    );
                }
                WorkerSelection::Disaggregated { .. } => panic!("expected single selection"),
            }
        }
    }

    #[tokio::test]
    async fn reselect_stays_on_workers_that_decide_the_constraint_alike() {
        let model_id = "decided-on-model";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let always = ("constrained_decoding", "always");
        let first_token = ("constrained_decoding_start", "first_token");
        let after_reasoning = ("constrained_decoding_start", "after_reasoning");
        let mut workers: Vec<Arc<dyn Worker>> = Vec::new();
        for (url, labels) in [
            ("grpc://127.0.0.1:9330", vec![always, first_token]),
            ("grpc://127.0.0.1:9331", vec![]),
            ("grpc://127.0.0.1:9332", vec![always, after_reasoning]),
            ("grpc://127.0.0.1:9333", vec![always, first_token]),
        ] {
            let mut builder = BasicWorkerBuilder::new(url)
                .model(ModelCard::new(model_id))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .health_config(no_health_check());
            for (key, value) in labels {
                builder = builder.label(key, value);
            }
            let worker: Arc<dyn Worker> = Arc::new(builder.build());
            worker_registry.register(Arc::clone(&worker)).unwrap();
            workers.push(worker);
        }
        let stage = WorkerSelectionStage::new(
            worker_registry,
            Arc::new(placing("round_robin")),
            WorkerSelectionMode::Regular,
            None,
        );
        let mut ctx = dispatch_ctx(model_id, grpc_wire(RuntimeType::TokenSpeed));
        let decided_on = |worker: &Arc<dyn Worker>| {
            utils::WorkerDecoding::of(Some(&WorkerSelection::Single {
                worker: Arc::clone(worker).into(),
            }))
        };
        let selected = |ctx: &DispatchContext| match ctx.workers.as_ref().unwrap() {
            WorkerSelection::Single { worker } => worker.url().to_string(),
            WorkerSelection::Disaggregated { .. } => panic!("expected single selection"),
        };

        ctx.constraint_decided_on = Some(decided_on(&workers[0]));
        ctx.tried.push(workers[0].base_url().to_string());
        for _ in 0..8 {
            stage
                .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                .await
                .unwrap();
            assert_eq!(selected(&ctx), "grpc://127.0.0.1:9333");
        }
        ctx.constraint_decided_on = Some(decided_on(&workers[2]));
        for _ in 0..8 {
            stage
                .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                .await
                .unwrap();
            assert_eq!(selected(&ctx), "grpc://127.0.0.1:9332");
        }
        ctx.constraint_decided_on = None;
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..8 {
            stage
                .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                .await
                .unwrap();
            seen.insert(selected(&ctx));
        }
        assert_eq!(seen.len(), 3, "{seen:?}");
    }

    #[tokio::test]
    async fn context_and_grammar_constraints_compose_on_retry() {
        for mode in [
            WorkerSelectionMode::Regular,
            WorkerSelectionMode::PrefillDecode,
        ] {
            let model_id = "context-and-grammar";
            let registry = Arc::new(WorkerRegistry::new());
            let role = if mode == WorkerSelectionMode::Regular {
                WorkerType::Regular
            } else {
                WorkerType::Decode
            };
            let mut workers: Vec<Arc<dyn Worker>> = Vec::new();
            for (port, window, start) in [
                (9950, 16, "first_token"),
                (9951, 64, "after_reasoning"),
                (9952, 64, "first_token"),
            ] {
                let worker: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                        .model(ModelCard::new(model_id).with_context_length(window))
                        .worker_type(role)
                        .connection_mode(ConnectionMode::Grpc)
                        .runtime_type(RuntimeType::TokenSpeed)
                        .label("constrained_decoding", "always")
                        .label("constrained_decoding_start", start)
                        .health_config(no_health_check())
                        .build(),
                );
                registry.register(Arc::clone(&worker)).unwrap();
                workers.push(worker);
            }
            if mode == WorkerSelectionMode::PrefillDecode {
                registry
                    .register(Arc::new(
                        BasicWorkerBuilder::new("grpc://127.0.0.1:9953")
                            .model(ModelCard::new(model_id).with_context_length(64))
                            .worker_type(WorkerType::Prefill)
                            .connection_mode(ConnectionMode::Grpc)
                            .runtime_type(RuntimeType::TokenSpeed)
                            .label("constrained_decoding", "requested")
                            .health_config(no_health_check())
                            .build(),
                    ))
                    .unwrap();
            }
            let stage = WorkerSelectionStage::new(registry, Arc::new(in_turns(mode)), mode, None);
            let mut ctx = dispatch_ctx(model_id, grpc_wire(RuntimeType::TokenSpeed));
            ctx.constraint_decided_on =
                Some(utils::WorkerDecoding::of(Some(&WorkerSelection::Single {
                    worker: Arc::clone(&workers[2]).into(),
                })));
            let request = RequestType::Generate(Arc::new(
                serde_json::from_value(serde_json::json!({"text":"Hello"})).unwrap(),
            ));
            ctx.routing.context_requirements = ContextRequirements::new(
                &PreparationOutput::Generate {
                    original_text: None,
                    token_ids: vec![1; 24],
                },
                &request,
            );
            for _ in 0..8 {
                stage
                    .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                    .await
                    .unwrap();
                let selected = match ctx.workers.as_ref().unwrap() {
                    WorkerSelection::Single { worker } => worker.worker(),
                    WorkerSelection::Disaggregated { decode, .. } => decode.worker(),
                };
                assert_eq!(selected.url(), workers[2].url());
            }
            workers[2].set_status(openai_protocol::worker::WorkerStatus::NotReady);
            let refusal = stage
                .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                .await
                .expect_err("eligible grammar worker is unavailable");
            assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
        }
    }

    #[tokio::test]
    async fn context_requirements_survive_retry_selection() {
        for mode in [
            WorkerSelectionMode::Regular,
            WorkerSelectionMode::PrefillDecode,
        ] {
            let model_id = "context-retry";
            let registry = Arc::new(WorkerRegistry::new());
            let roles = if mode == WorkerSelectionMode::Regular {
                vec![WorkerType::Regular]
            } else {
                vec![WorkerType::Prefill, WorkerType::Decode]
            };
            let mut port = 9900;
            for role in roles {
                for window in [16, 64] {
                    port += 1;
                    registry
                        .register(Arc::new(
                            BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                                .model(ModelCard::new(model_id).with_context_length(window))
                                .worker_type(role)
                                .connection_mode(ConnectionMode::Grpc)
                                .runtime_type(RuntimeType::TokenSpeed)
                                .health_config(HealthCheckConfig {
                                    disable_health_check: true,
                                    ..Default::default()
                                })
                                .build(),
                        ))
                        .unwrap();
                }
            }
            let stage = WorkerSelectionStage::new(registry, Arc::new(in_turns(mode)), mode, None);
            let mut ctx = dispatch_ctx(model_id, grpc_wire(RuntimeType::TokenSpeed));
            let prep = PreparationOutput::Generate {
                original_text: None,
                token_ids: vec![7; 24],
            };
            let request = RequestType::Generate(Arc::new(
                serde_json::from_value(serde_json::json!({
                    "text":"Hello", "sampling_params":{"max_new_tokens":1}
                }))
                .unwrap(),
            ));
            ctx.routing.context_requirements = ContextRequirements::new(&prep, &request);
            for _ in 0..8 {
                stage
                    .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                    .await
                    .unwrap();
                match ctx.workers.as_ref().unwrap() {
                    WorkerSelection::Single { worker } => {
                        assert_eq!(worker.context_length(model_id), Some(64));
                    }
                    WorkerSelection::Disaggregated {
                        prefill, decode, ..
                    } => {
                        assert_eq!(prefill.context_length(model_id), Some(64));
                        assert_eq!(decode.context_length(model_id), Some(64));
                    }
                }
            }
            let mut failure = error::internal_error("engine_failure", "engine failure");
            mark_upstream_answer(&mut failure);
            let pool = stage.worker_registry.get_by_model(model_id);
            ctx.ledger.settle(
                &mut failure,
                ctx.workers.as_ref().unwrap().workers(),
                pool.iter(),
            );
            let refusal = stage
                .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                .await
                .expect_err("no fitting untried worker");
            assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
        }
    }

    #[tokio::test]
    async fn reselect_skips_the_engines_the_failed_attempts_used() {
        let model_id = "tried-model";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for url in [
            "grpc://127.0.0.1:9310",
            "grpc://127.0.0.1:9311",
            "grpc://127.0.0.1:9312",
        ] {
            worker_registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(url)
                        .model(ModelCard::new(model_id))
                        .worker_type(WorkerType::Regular)
                        .connection_mode(ConnectionMode::Grpc)
                        .runtime_type(RuntimeType::Vllm)
                        .health_config(no_health_check())
                        .build(),
                ))
                .unwrap();
        }
        let stage = WorkerSelectionStage::new(
            worker_registry,
            Arc::new(placing("consistent_hashing")),
            WorkerSelectionMode::Regular,
            None,
        );
        let mut ctx = dispatch_ctx(model_id, grpc_wire(RuntimeType::Vllm));
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", "session-42".parse().unwrap());
        ctx.headers = Some(headers);
        let selected = |ctx: &DispatchContext| match ctx.workers.as_ref().unwrap() {
            WorkerSelection::Single { worker } => Arc::clone(worker.worker()),
            WorkerSelection::Disaggregated { .. } => panic!("expected single selection"),
        };

        stage
            .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
            .await
            .unwrap();
        let owner = selected(&ctx);
        stage
            .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
            .await
            .unwrap();
        assert_eq!(
            selected(&ctx).url(),
            owner.url(),
            "without a failed attempt the key re-selects its owner"
        );

        ctx.tried.push(owner.base_url().to_string());
        stage
            .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
            .await
            .unwrap();
        let second = selected(&ctx);
        assert_ne!(
            second.url(),
            owner.url(),
            "the retry leaves the tried engine"
        );

        ctx.tried.push(second.base_url().to_string());
        stage
            .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
            .await
            .unwrap();
        let third = selected(&ctx);
        assert!(
            third.url() != owner.url() && third.url() != second.url(),
            "the second retry leaves both tried engines"
        );

        ctx.tried.push(third.base_url().to_string());
        stage
            .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
            .await
            .unwrap();
        assert_eq!(
            selected(&ctx).url(),
            owner.url(),
            "with every engine tried the pool is used whole again"
        );
    }

    #[tokio::test]
    async fn reselect_pd_skips_the_prefill_engines_the_failed_attempts_used() {
        let model_id = "tried-pd-prefill-model";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type) in [
            ("grpc://127.0.0.1:9330", WorkerType::Prefill),
            ("grpc://127.0.0.1:9331", WorkerType::Prefill),
            ("grpc://127.0.0.1:9332", WorkerType::Prefill),
            ("grpc://127.0.0.1:9333", WorkerType::Decode),
        ] {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new(model_id))
                    .worker_type(worker_type)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .health_config(no_health_check())
                    .build(),
            );
            worker_registry.register(worker).unwrap();
        }
        let policies = cache_aware(WorkerSelectionMode::PrefillDecode, &worker_registry);
        let stage = WorkerSelectionStage::new(
            worker_registry,
            Arc::new(policies),
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        let mut ctx = dispatch_ctx(model_id, grpc_wire(RuntimeType::Vllm));
        // A handful of tokens never reaches the token tree.
        let prompt: Vec<u32> = (1..=16).collect();
        let plan = retained_plan(&prompt);
        let selected_prefill = |ctx: &DispatchContext| match ctx.workers.as_ref().unwrap() {
            WorkerSelection::Disaggregated { prefill, .. } => Arc::clone(prefill),
            WorkerSelection::Single { .. } => panic!("expected PD selection"),
        };

        stage.reselect(&mut ctx, &plan).await.unwrap();
        let owner = selected_prefill(&ctx);
        stage.reselect(&mut ctx, &plan).await.unwrap();
        assert_eq!(
            selected_prefill(&ctx).url(),
            owner.url(),
            "the prompt recorded on the first attempt's prefill re-selects it"
        );

        ctx.tried.push(owner.base_url().to_string());
        stage.reselect(&mut ctx, &plan).await.unwrap();
        let second = selected_prefill(&ctx);
        assert_ne!(
            second.url(),
            owner.url(),
            "the retry leaves the tried prefill engine"
        );

        ctx.tried.push(second.base_url().to_string());
        stage.reselect(&mut ctx, &plan).await.unwrap();
        let third = selected_prefill(&ctx);
        assert!(
            third.url() != owner.url() && third.url() != second.url(),
            "the second retry leaves both tried prefill engines"
        );

        ctx.tried.push(third.base_url().to_string());
        stage
            .reselect(&mut ctx, &plan)
            .await
            .expect("a pool whose every prefill was tried takes the retry");
    }

    #[tokio::test]
    async fn reselect_pd_skips_the_decode_engines_the_failed_attempts_used() {
        let model_id = "tried-pd-decode-model";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type) in [
            ("grpc://127.0.0.1:9340", WorkerType::Prefill),
            ("grpc://127.0.0.1:9341", WorkerType::Decode),
            ("grpc://127.0.0.1:9342", WorkerType::Decode),
        ] {
            worker_registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(url)
                        .model(ModelCard::new(model_id))
                        .worker_type(worker_type)
                        .connection_mode(ConnectionMode::Grpc)
                        .runtime_type(RuntimeType::Vllm)
                        .health_config(no_health_check())
                        .build(),
                ))
                .unwrap();
        }
        let stage = WorkerSelectionStage::new(
            worker_registry,
            Arc::new(placing("consistent_hashing")),
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        let mut ctx = dispatch_ctx(model_id, grpc_wire(RuntimeType::Vllm));
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", "session-42".parse().unwrap());
        ctx.headers = Some(headers);
        let plan = retained_plan(&[1, 2, 3]);
        let selected_decode = |ctx: &DispatchContext| match ctx.workers.as_ref().unwrap() {
            WorkerSelection::Disaggregated { decode, .. } => Arc::clone(decode.worker()),
            WorkerSelection::Single { .. } => panic!("expected PD selection"),
        };

        stage.reselect(&mut ctx, &plan).await.unwrap();
        let owner = selected_decode(&ctx);
        stage.reselect(&mut ctx, &plan).await.unwrap();
        assert_eq!(
            selected_decode(&ctx).url(),
            owner.url(),
            "without a failed attempt the key re-selects its decode owner"
        );

        ctx.tried.push(owner.base_url().to_string());
        stage.reselect(&mut ctx, &plan).await.unwrap();
        let second = selected_decode(&ctx);
        assert_ne!(
            second.url(),
            owner.url(),
            "the retry leaves the tried decode engine"
        );

        ctx.tried.push(second.base_url().to_string());
        stage.reselect(&mut ctx, &plan).await.unwrap();
        assert_eq!(
            selected_decode(&ctx).url(),
            owner.url(),
            "with every decode tried the pool is used whole again"
        );
    }

    #[tokio::test]
    async fn reselect_pins_pd_pair_to_the_retained_runtime() {
        let model_id = "wire-pin-pd-model";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, runtime) in [
            (
                "grpc://127.0.0.1:9310",
                WorkerType::Prefill,
                RuntimeType::Sglang,
            ),
            (
                "grpc://127.0.0.1:9311",
                WorkerType::Decode,
                RuntimeType::Sglang,
            ),
            (
                "grpc://127.0.0.1:9312",
                WorkerType::Prefill,
                RuntimeType::Vllm,
            ),
            (
                "grpc://127.0.0.1:9313",
                WorkerType::Decode,
                RuntimeType::Vllm,
            ),
        ] {
            worker_registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(url)
                        .model(ModelCard::new(model_id))
                        .worker_type(worker_type)
                        .connection_mode(ConnectionMode::Grpc)
                        .runtime_type(runtime)
                        .health_config(no_health_check())
                        .build(),
                ))
                .unwrap();
        }
        let stage = WorkerSelectionStage::new(
            worker_registry,
            Arc::new(placing("round_robin")),
            WorkerSelectionMode::PrefillDecode,
            None,
        );

        let mut ctx = dispatch_ctx(model_id, grpc_wire(RuntimeType::Vllm));
        for _ in 0..8 {
            stage
                .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                .await
                .unwrap();
            match ctx.workers.as_ref().unwrap() {
                WorkerSelection::Disaggregated {
                    prefill,
                    decode,
                    runtime_type,
                    ..
                } => {
                    assert_eq!(*runtime_type, RuntimeType::Vllm);
                    assert_eq!(prefill.url(), "grpc://127.0.0.1:9312");
                    assert_eq!(decode.url(), "grpc://127.0.0.1:9313");
                }
                WorkerSelection::Single { .. } => panic!("expected PD selection"),
            }
        }
    }

    #[tokio::test]
    async fn reselect_verdict_reflects_the_pinned_pool() {
        let model_id = "wire-verdict-model";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let mut pinned = None;
        for (url, runtime) in [
            ("grpc://127.0.0.1:9320", RuntimeType::Sglang),
            ("grpc://127.0.0.1:9321", RuntimeType::Vllm),
        ] {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new(model_id))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(runtime)
                    .health_config(no_health_check())
                    .build(),
            );
            worker_registry.register(worker.clone()).unwrap();
            if runtime == RuntimeType::Vllm {
                pinned = Some(worker);
            }
        }
        worker_registry.set_worker_overloaded(&pinned.expect("vllm worker registered"), true);
        worker_registry.set_overload_shed(true);

        let stage = WorkerSelectionStage::new(
            worker_registry,
            Arc::new(shedding(
                WorkerSelectionMode::Regular,
                PolicyConfig::RoundRobin,
                true,
            )),
            WorkerSelectionMode::Regular,
            None,
        );
        let mut ctx = dispatch_ctx(model_id, grpc_wire(RuntimeType::Vllm));

        let response = stage
            .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
            .await
            .expect_err("the pinned pool is fully vetoed");
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "verdict must reflect the pinned pool, not every runtime"
        );
    }

    #[tokio::test]
    async fn reselect_keys_affinity_under_the_retained_cache_namespace() {
        use openai_protocol::common::CachePartition;

        let model_id = "namespace-retry-model";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let workers: Vec<Arc<dyn Worker>> = ["grpc://127.0.0.1:9401", "grpc://127.0.0.1:9402"]
            .iter()
            .map(|url| {
                Arc::new(
                    BasicWorkerBuilder::new(*url)
                        .model(ModelCard::new(model_id))
                        .worker_type(WorkerType::Regular)
                        .connection_mode(ConnectionMode::Grpc)
                        .runtime_type(RuntimeType::Vllm)
                        .health_config(no_health_check())
                        .build(),
                ) as Arc<dyn Worker>
            })
            .collect();
        for worker in &workers {
            worker_registry.register(Arc::clone(worker)).unwrap();
        }
        let policies = cache_aware(WorkerSelectionMode::Regular, &worker_registry);
        let stage = WorkerSelectionStage::new(
            worker_registry,
            Arc::new(policies),
            WorkerSelectionMode::Regular,
            None,
        );
        let wire = grpc_wire(RuntimeType::Vllm);
        let namespace = |salt: &str| {
            CacheNamespace::derive(&CachePartition {
                cache_salt: Some(salt),
                extra_key: None,
                lora_path: None,
            })
        };
        let selected = |ctx: &DispatchContext| match ctx.workers.as_ref().unwrap() {
            WorkerSelection::Single { worker } => worker.url().to_string(),
            WorkerSelection::Disaggregated { .. } => panic!("expected single selection"),
        };
        let prompt: Vec<u32> = (1..33).collect();

        let plan = retained_plan(&prompt);
        workers[0].increment_load();
        let mut ctx = dispatch_ctx(model_id, wire);
        ctx.routing.cache_namespace = namespace("tenant-a");
        stage.reselect(&mut ctx, &plan).await.unwrap();
        assert_eq!(selected(&ctx), "grpc://127.0.0.1:9402");

        workers[1].increment_load();
        workers[1].increment_load();
        stage.reselect(&mut ctx, &plan).await.unwrap();
        assert_eq!(selected(&ctx), "grpc://127.0.0.1:9402");

        let mut other = dispatch_ctx(model_id, wire);
        other.routing.cache_namespace = namespace("tenant-b");
        stage.reselect(&mut other, &plan).await.unwrap();
        assert_eq!(selected(&other), "grpc://127.0.0.1:9401");
    }

    #[tokio::test]
    async fn vllm_epd_retries_do_not_replay_the_pre_encode_plan() {
        use smg_grpc_client::vllm_proto as vllm;
        for refs in [true, false] {
            for batch in [true, false] {
                let stage = WorkerSelectionStage::new(
                    Arc::new(WorkerRegistry::new()),
                    Arc::new(epd_policies(None, true, false)),
                    WorkerSelectionMode::EncodePrefillDecode,
                    None,
                );
                let mut ctx = dispatch_ctx(
                    "epd-retry",
                    WireConstraint {
                        requires_media_refs: refs,
                        ..grpc_wire(RuntimeType::Vllm)
                    },
                );
                let request = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
                    media_refs: refs.then(vllm::MediaRefs::default),
                    mm_inputs: (!refs).then(|| vllm::MultimodalInputs {
                        pixel_values: Some(vllm::TensorData::default()),
                        ..Default::default()
                    }),
                    ..Default::default()
                }));
                let plan = if batch {
                    ExecutionPlan::Batch {
                        kind: ExecutionPlanKind::EncodePrefillDecode,
                        requests: vec![request],
                        shared_request_id: "epd-retry".into(),
                    }
                } else {
                    ExecutionPlan::EncodePrefillDecode { request }
                };
                let refusal = stage.reselect(&mut ctx, &plan).await.unwrap_err();
                assert_eq!(
                    error::extract_error_code_from_response(&refusal),
                    "ec_retry_unsupported"
                );
                assert!(ctx.workers.is_none());
            }
        }
    }

    pub(super) fn ec_registry(
        model: &str,
        fleet: &[(u16, WorkerType, &str)],
    ) -> Arc<WorkerRegistry> {
        let registry = Arc::new(WorkerRegistry::new());
        for &(port, role, connector) in fleet {
            registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                        .model(ModelCard::new(model))
                        .worker_type(role)
                        .runtime_type(RuntimeType::Vllm)
                        .connection_mode(ConnectionMode::Grpc)
                        .health_config(no_health_check())
                        .label("supports_ec_transfer", "true")
                        .label("ec_connector", connector)
                        .label(
                            "ec_role",
                            if role == WorkerType::Encode {
                                "ec_producer"
                            } else {
                                "ec_consumer"
                            },
                        )
                        .label("kv_connector", "NixlConnector")
                        .label("mm_processor", "inprocess")
                        .label("mm_media_ref_schemes", "http,https,data")
                        .label("supports_vision", "true")
                        .build(),
                ))
                .unwrap();
        }
        registry
    }

    /// The policies of an encode gateway whose prefill and decode sides run
    /// under round robin, and whose encode side runs `encode`, or its own
    /// default where none is given. They are the classic ones, or under
    /// `engine` the registry Grand Central places for, with the engine
    /// started over the document those settings mean. `shed` is the
    /// gateway's `--worker-overload-shed`, which that document reads.
    fn epd_policies(encode: Option<PolicyConfig>, engine: bool, shed: bool) -> PolicyRegistry {
        use crate::config::{types::RoutingMode, RouterConfig};

        if !engine {
            let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
            if let Some(encode) = &encode {
                policies.set_encode_policy(PolicyFactory::create_from_config(encode));
            }
            return policies;
        }
        engine_policies(&RouterConfig {
            mode: RoutingMode::EncodePrefillDecode {
                encode_urls: vec![],
                prefill_urls: vec![],
                decode_urls: vec![],
                encode_policy: encode,
                prefill_policy: None,
                decode_policy: None,
            },
            policy: PolicyConfig::RoundRobin,
            connection_mode: ConnectionMode::Grpc,
            worker_overload_shed: shed,
            ..RouterConfig::default()
        })
    }

    fn engine_policies(config: &crate::config::RouterConfig) -> PolicyRegistry {
        use smg_grand_central::document::AppliedSpec;

        use crate::{
            config::types::RoutingKeyOverrideConfig, routers::common::placement::tests::engine_on,
        };

        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        let document = config
            .unreported()
            .policy_document()
            .expect("the settings' document");
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        engine_on(&policies, spec);
        policies
    }

    fn pictured(images: u16) -> EncodeStated<'static> {
        let mut stated = EncodeStated::default();
        stated.media.images = images;
        stated
    }

    #[test]
    fn a_gateway_of_many_routers_places_an_encode_request_in_every_mode() {
        use crate::config::{
            types::{ManualAssignmentMode, RoutingMode},
            RouterConfig,
        };

        let modes = || {
            [
                RoutingMode::Regular {
                    worker_urls: vec![],
                },
                RoutingMode::PrefillDecode {
                    prefill_urls: vec![],
                    decode_urls: vec![],
                    prefill_policy: None,
                    decode_policy: None,
                },
            ]
        };
        let policies = [
            PolicyConfig::RoundRobin,
            PolicyConfig::Manual {
                eviction_interval_secs: 60,
                max_idle_secs: 14_400,
                assignment_mode: ManualAssignmentMode::Random,
            },
        ];
        let demands = |items: bool| EpdDemands {
            wire: None,
            encode: MediaDemands {
                media_refs: false,
                vision: items,
                pipeline: PipelinePin::Any,
                refs_stripped_decode: false,
                hints: false,
                detail: false,
            },
            decode_vision: false,
            image_fanout: items,
            partition: CachePartitionDemand::default(),
        };
        let rows = policies
            .iter()
            .flat_map(|policy| modes().map(move |mode| (policy, mode, false)))
            .chain(modes().map(|mode| (&policies[0], mode, true)));
        for (policy, mode, sticky) in rows {
            let mut config = RouterConfig {
                mode,
                policy: policy.clone(),
                connection_mode: ConnectionMode::Grpc,
                enable_igw: true,
                ..RouterConfig::default()
            };
            config.routing_key_override.enabled = sticky;
            let said = format!(
                "the {} mode under {}{}",
                config.mode_type(),
                policy.name(),
                if sticky {
                    " and the sticky override"
                } else {
                    ""
                }
            );
            let model = "epd-pairing";
            let registry = ec_registry(
                model,
                &[
                    (8910, WorkerType::Encode, "ECCPUConnector"),
                    (8911, WorkerType::Encode, "ECOtherConnector"),
                    (8912, WorkerType::Prefill, "ECCPUConnector"),
                    (8913, WorkerType::Decode, "ECCPUConnector"),
                ],
            );
            let stage = WorkerSelectionStage::new(
                registry,
                Arc::new(engine_policies(&config)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            );
            let (encoders, prefill, _decode, _runtime) = stage
                .select_encode_prefill_decode_workers(
                    model,
                    PlacementInputs::default(),
                    &[vec![1], vec![2]],
                    demands(true),
                    None,
                )
                .unwrap_or_else(|_| panic!("the EPD set is selected in {said}"));
            assert_eq!(prefill.url(), "grpc://127.0.0.1:8912", "{said}");
            assert_eq!(encoders.len(), 2, "{said}");
            for assignment in &encoders {
                assert_eq!(
                    assignment.worker.url(),
                    "grpc://127.0.0.1:8910",
                    "only the encoder on the prefill's connector takes an item in {said}"
                );
            }
            let (encoders, prefill, decode, _runtime) = stage
                .select_encode_prefill_decode_workers(
                    model,
                    PlacementInputs::default(),
                    &[],
                    demands(false),
                    None,
                )
                .unwrap_or_else(|_| panic!("the pair is selected in {said}"));
            assert!(encoders.is_empty(), "{said}");
            assert_eq!(
                (prefill.url(), decode.url()),
                ("grpc://127.0.0.1:8912", "grpc://127.0.0.1:8913"),
                "{said}"
            );
            assert_eq!(stage.policy_registry.classic_made_or_asked(), 0, "{said}");
        }
    }

    #[test]
    fn the_encode_assignment_is_narrowed_to_encoders_that_pair_with_the_prefill() {
        for engine in UNDER_BOTH {
            narrowed_to_the_prefills_encoders(engine);
        }
    }

    fn narrowed_to_the_prefills_encoders(engine: bool) {
        let model = "epd-pairing";
        let registry = ec_registry(
            model,
            &[
                (8910, WorkerType::Encode, "ECCPUConnector"),
                (8911, WorkerType::Encode, "ECOtherConnector"),
                (8912, WorkerType::Prefill, "ECCPUConnector"),
                (8913, WorkerType::Decode, "ECCPUConnector"),
            ],
        );
        let policies = epd_policies(Some(PolicyConfig::RoundRobin), engine, false);
        let stage = WorkerSelectionStage::new(
            registry,
            Arc::new(policies),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        for _ in 0..3 {
            let (encoders, prefill, _decode, _runtime) = stage
                .select_encode_prefill_decode_workers(
                    model,
                    PlacementInputs::default(),
                    &[vec![1], vec![2]],
                    EpdDemands {
                        wire: None,
                        encode: MediaDemands {
                            media_refs: false,
                            vision: true,
                            pipeline: PipelinePin::Any,
                            refs_stripped_decode: false,
                            hints: false,
                            detail: false,
                        },
                        decode_vision: false,
                        image_fanout: true,
                        partition: CachePartitionDemand::default(),
                    },
                    None,
                )
                .unwrap_or_else(|_| panic!("the EPD set is selected"));
            assert_eq!(prefill.url(), "grpc://127.0.0.1:8912");
            assert_eq!(encoders.len(), 2);
            for assignment in &encoders {
                assert_eq!(
                    assignment.worker.url(),
                    "grpc://127.0.0.1:8910",
                    "only the encoder on the prefill's connector takes an item"
                );
            }
        }
    }

    #[test]
    fn classic_an_items_encoder_is_asked_of_the_encode_policy_once() {
        #[derive(Debug)]
        struct Counted {
            inner: Arc<dyn LoadBalancingPolicy>,
            asked: AtomicUsize,
        }

        impl LoadBalancingPolicy for Counted {
            fn select_worker(
                &self,
                workers: &[Arc<dyn Worker>],
                info: &SelectWorkerInfo,
            ) -> Option<usize> {
                self.asked.fetch_add(1, Ordering::Relaxed);
                self.inner.select_worker(workers, info)
            }

            fn select_worker_bounded(
                &self,
                workers: &[Arc<dyn Worker>],
                info: &SelectWorkerInfo,
            ) -> Option<usize> {
                self.asked.fetch_add(1, Ordering::Relaxed);
                self.inner.select_worker_bounded(workers, info)
            }

            fn name(&self) -> &'static str {
                self.inner.name()
            }

            fn as_any(&self) -> &dyn std::any::Any {
                self.inner.as_any()
            }
        }

        let model = "epd-counted";
        let item = [vec![1]];
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let counted = Arc::new(Counted {
            inner: PolicyFactory::create_from_config(&PolicyConfig::RoundRobin),
            asked: AtomicUsize::new(0),
        });
        policies.set_encode_policy(Arc::clone(&counted) as Arc<dyn LoadBalancingPolicy>);
        let stage = one_encoder_and_pair(model, policies);
        let (encoders, ..) = stage
            .select_encode_prefill_decode_workers(
                model,
                PlacementInputs::default(),
                &item,
                fanned_out(true),
                None,
            )
            .unwrap_or_else(|_| panic!("the EPD set is selected"));
        assert_eq!(encoders.len(), 1);
        assert_eq!(encoders[0].worker.url(), "grpc://127.0.0.1:8930");
        assert_eq!(counted.asked.load(Ordering::Relaxed), 1);
    }

    fn one_encoder_and_pair(model: &str, policies: PolicyRegistry) -> WorkerSelectionStage {
        let registry = ec_registry(
            model,
            &[
                (8930, WorkerType::Encode, "ECCPUConnector"),
                (8931, WorkerType::Prefill, "ECCPUConnector"),
                (8932, WorkerType::Decode, "ECCPUConnector"),
            ],
        );
        WorkerSelectionStage::new(
            registry,
            Arc::new(policies),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        )
    }

    fn fanned_out(items: bool) -> EpdDemands {
        EpdDemands {
            wire: None,
            encode: MediaDemands {
                media_refs: false,
                vision: items,
                pipeline: PipelinePin::Any,
                refs_stripped_decode: false,
                hints: false,
                detail: false,
            },
            decode_vision: false,
            image_fanout: items,
            partition: CachePartitionDemand::default(),
        }
    }

    #[tokio::test]
    async fn the_engine_places_an_encode_requests_pair_and_each_items_encoder() {
        let model = "epd-engine";
        let item = [vec![1]];

        let stage = one_encoder_and_pair(
            model,
            epd_policies(Some(PolicyConfig::RoundRobin), true, false),
        );
        let ((encoders, prefill, decode, _), _ahead) = stage
            .admit_encode_prefill_decode_workers(
                model,
                PlacementInputs::default,
                None,
                &item,
                fanned_out(true),
                || pictured(1),
            )
            .await
            .unwrap_or_else(|_| panic!("the engine places the item"));
        assert_eq!(encoders.len(), 1);
        assert_eq!(encoders[0].item_index, 0);
        assert_eq!(encoders[0].worker.url(), "grpc://127.0.0.1:8930");
        assert_eq!(
            (prefill.url(), decode.url()),
            ("grpc://127.0.0.1:8931", "grpc://127.0.0.1:8932")
        );
        assert_eq!(stage.policy_registry.classic_made_or_asked(), 0);
        let generation = stage.worker_registry.get_routing_snapshot(model);
        let kept = |demand: usize| format!("{:?}", generation.encode_rule(demand));
        let asked = "Some(RuleCell { prefills: Some(None), decodes: Some(None) })";
        assert_eq!(kept(CachePartitionDemand::default().number()), asked);
        assert_eq!(kept(3), "Some(RuleCell { prefills: None, decodes: None })");
        assert_eq!(kept(4), "None");

        let (encoders, prefill, decode, _) = stage
            .select_encode_prefill_decode_workers(
                model,
                PlacementInputs::default(),
                &[],
                fanned_out(false),
                None,
            )
            .unwrap_or_else(|_| panic!("the engine places the pair"));
        assert!(encoders.is_empty());
        assert_eq!(
            (prefill.url(), decode.url()),
            ("grpc://127.0.0.1:8931", "grpc://127.0.0.1:8932")
        );
        assert_eq!(stage.policy_registry.classic_made_or_asked(), 0);
    }

    #[tokio::test]
    async fn an_item_the_spec_binds_no_encode_plan_for_is_refused_as_that() {
        use crate::{
            config::types::RoutingKeyOverrideConfig,
            routers::common::placement::tests::hearing_pairs_on,
        };

        let errors = Arc::new(AtomicUsize::new(0));
        let refusal_lines = Arc::new(AtomicUsize::new(0));
        let _subscriber = test_subscriber(RefusalLineCounter {
            errors: Arc::clone(&errors),
            refusal_lines: Arc::clone(&refusal_lines),
        });
        let model = "epd-unbound";
        let registry = ec_registry(
            model,
            &[
                (8950, WorkerType::Encode, "ECCPUConnector"),
                (8951, WorkerType::Prefill, "ECCPUConnector"),
                (8952, WorkerType::Decode, "ECCPUConnector"),
            ],
        );
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        let heard = hearing_pairs_on(&policies, false);
        let stage = WorkerSelectionStage::new(
            registry,
            Arc::new(policies),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let demand = EpdDemands {
            wire: None,
            encode: MediaDemands {
                media_refs: false,
                vision: true,
                pipeline: PipelinePin::Any,
                refs_stripped_decode: false,
                hints: false,
                detail: false,
            },
            decode_vision: false,
            image_fanout: true,
            partition: CachePartitionDemand::default(),
        };
        let refusal = stage
            .admit_encode_prefill_decode_workers(
                model,
                PlacementInputs::default,
                None,
                &[vec![1]],
                demand,
                || pictured(1),
            )
            .await
            .err()
            .expect("the item is refused");
        assert_eq!(refusal.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            "no_policy_plan_for_model"
        );
        assert!(!is_retryable_response(&refusal));
        assert_eq!(retry_after(&refusal), None);
        assert_eq!(
            placement::refusal_reason(&refusal),
            Some("the policy spec in force binds no encode plan for model 'epd-unbound'. Where an epd binding of the model stands behind a single binding that matches it, write the epd binding first")
        );
        assert_eq!(refusal_lines.load(Ordering::Relaxed), 0);
        let throttle = KeyedLogThrottle::new(
            placement::REFUSAL_LINES_PER_SECOND,
            Duration::from_secs(60),
            placement::REFUSAL_LOG_MODELS,
        );
        let function = "WorkerSelectionStage::execute";
        let reported = stage.report_refusal_with(&throttle, function, None, model, refusal);
        assert!(reported.extensions().get::<ReportedRefusal>().is_some());
        assert_eq!(refusal_lines.load(Ordering::Relaxed), 1);
        assert_eq!(errors.load(Ordering::Relaxed), 0);
        let heard = heard.lock().expect("the stage heard").clone();
        assert!(heard.is_empty(), "the engine heard {heard:?}");
        assert_eq!(stage.policy_registry.classic_made_or_asked(), 0);
    }

    fn policies_refusing_at_the_encoders() -> PolicyRegistry {
        use smg_grand_central::{
            document::{AppliedSpec, PolicySpec},
            engine::{Candidate, RequestFacts, Scorer, TieBand},
            stages::{Lifecycle, StageRegistry},
            tracking::EventSet,
        };

        use crate::{
            config::types::RoutingKeyOverrideConfig, routers::common::placement::tests::engine_on,
        };

        #[derive(Debug)]
        struct Panics;

        impl Lifecycle for Panics {
            fn hears(&self) -> EventSet {
                EventSet::LEASE
            }
        }

        impl Scorer for Panics {
            fn name(&self) -> &'static str {
                "panics"
            }

            fn score(
                &self,
                _: &RequestFacts<'_>,
                _: &[Candidate],
                _: &[u32],
                _: &mut [f32],
            ) -> TieBand {
                panic!("the case's own stage fails")
            }
        }

        let mut stages = StageRegistry::builtin();
        let added = stages.scorer("panics", || Box::new(Panics));
        assert!(added.is_ok(), "the name is free");
        let document = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
        let mut document = document.expect("the three sides' presets");
        document.generation = 1;
        let encode = document.profiles.get_mut("encode");
        let encode = encode.expect("the encode side's profile");
        encode.score = vec!["panics".into()];
        encode.pick = "best".into();
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        engine_on(&policies, spec.expect("the stages hold the scorer"));
        policies
    }

    #[tokio::test]
    async fn an_item_requests_decision_the_engine_refuses_is_a_500_as_a_pairs_is() {
        let policies = policies_refusing_at_the_encoders();

        let model = "epd-refused";
        let registry = ec_registry(
            model,
            &[
                (9171, WorkerType::Encode, "ECCPUConnector"),
                (9172, WorkerType::Prefill, "ECCPUConnector"),
                (9173, WorkerType::Decode, "ECCPUConnector"),
            ],
        );
        let stage = WorkerSelectionStage::new(
            registry,
            Arc::new(policies),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let demand = |items: bool| EpdDemands {
            wire: None,
            encode: MediaDemands {
                media_refs: false,
                vision: items,
                pipeline: PipelinePin::Any,
                refs_stripped_decode: false,
                hints: false,
                detail: false,
            },
            decode_vision: false,
            image_fanout: items,
            partition: CachePartitionDemand::default(),
        };
        let typed = stage.select_encode_prefill_decode_workers(
            model,
            PlacementInputs::default(),
            &[vec![1]],
            demand(true),
            None,
        );
        let Err(EpdSelectionFailure::Placement(failure)) = typed else {
            panic!("the placement's own verdict");
        };
        assert!(matches!(
            failure.verdict,
            PlacementFailure::DecisionFailed(_)
        ));
        assert!(matches!(failure.role, WorkerRole::Single));
        let refusal = stage
            .admit_encode_prefill_decode_workers(
                model,
                PlacementInputs::default,
                None,
                &[vec![1]],
                demand(true),
                || pictured(1),
            )
            .await
            .err()
            .expect("the decision is refused");
        assert_eq!(refusal.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            placement::DECISION_FAILED_CODE
        );
        assert_eq!(retry_after(&refusal), None);
        assert!(!is_retryable_response(&refusal));
        assert_eq!(stage.policy_registry.classic_made_or_asked(), 0);
        let body = axum::body::to_bytes(refusal.into_body(), usize::MAX)
            .await
            .expect("the body is in memory");
        let body: serde_json::Value = serde_json::from_slice(&body).expect("a JSON error envelope");
        assert_eq!(
            body["error"]["message"],
            "Grand Central made no decision for model 'epd-refused'. The fault is the gateway's own."
        );

        let (encoders, prefill, decode, _) = stage
            .select_encode_prefill_decode_workers(
                model,
                PlacementInputs::default(),
                &[],
                demand(false),
                None,
            )
            .unwrap_or_else(|_| panic!("the engine places the pair"));
        assert!(encoders.is_empty());
        assert_eq!(
            (prefill.url(), decode.url()),
            ("grpc://127.0.0.1:9172", "grpc://127.0.0.1:9173")
        );
    }

    #[tokio::test]
    async fn a_request_the_engine_places_nobody_for_is_placed_by_no_classic_policy() {
        use smg_grand_central::{
            document::{AppliedSpec, PolicySpec},
            engine::{Candidate, Constraints, Filter, RequestFacts},
            stages::StageRegistry,
        };

        use crate::{
            config::types::RoutingKeyOverrideConfig, routers::common::placement::tests::engine_on,
        };

        #[derive(Debug)]
        struct KeepsNone;

        impl Filter for KeepsNone {
            fn name(&self) -> &'static str {
                "keeps-none"
            }

            fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
                false
            }
        }

        let mut stages = StageRegistry::builtin();
        let added = stages.filter("keeps-none", || Box::new(KeepsNone));
        assert!(added.is_ok(), "the name is free");
        let document = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
        let mut document = document.expect("the three sides' presets");
        document.generation = 1;
        let encode = document.profiles.get_mut("encode");
        let encode = encode.expect("the encode side's profile");
        encode.filter.push("keeps-none".into());
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        engine_on(&policies, spec.expect("the stages hold the filter"));

        let model = "epd-shed";
        let registry = ec_registry(
            model,
            &[
                (8924, WorkerType::Encode, "ECCPUConnector"),
                (8925, WorkerType::Prefill, "ECCPUConnector"),
                (8926, WorkerType::Decode, "ECCPUConnector"),
            ],
        );
        let stage = WorkerSelectionStage::new(
            registry,
            Arc::new(policies),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let demand = |items: bool| EpdDemands {
            wire: None,
            encode: MediaDemands {
                media_refs: false,
                vision: items,
                pipeline: PipelinePin::Any,
                refs_stripped_decode: false,
                hints: false,
                detail: false,
            },
            decode_vision: false,
            image_fanout: items,
            partition: CachePartitionDemand::default(),
        };
        let refusal = stage
            .admit_encode_prefill_decode_workers(
                model,
                PlacementInputs::default,
                None,
                &[vec![1]],
                demand(true),
                || pictured(1),
            )
            .await
            .err()
            .expect("nobody is placed");
        assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            placement::NO_AVAILABLE_WORKERS_CODE
        );
        assert!(retry_after(&refusal).is_some());
        assert_eq!(stage.policy_registry.classic_made_or_asked(), 0);

        let (encoders, prefill, decode, _) = stage
            .select_encode_prefill_decode_workers(
                model,
                PlacementInputs::default(),
                &[],
                demand(false),
                None,
            )
            .unwrap_or_else(|_| panic!("the engine places the pair"));
        assert!(encoders.is_empty());
        assert_eq!(
            (prefill.url(), decode.url()),
            ("grpc://127.0.0.1:8925", "grpc://127.0.0.1:8926")
        );
        assert_eq!(stage.policy_registry.classic_made_or_asked(), 0);
    }

    #[tokio::test]
    async fn a_decode_that_states_no_runtime_takes_no_item_request_under_both() {
        let model = "epd-unstated";
        let url = |at: usize| format!("grpc://127.0.0.1:{}", 9000 + at);
        let fleet = |decodes: &[RuntimeType]| {
            let registry = Arc::new(WorkerRegistry::new());
            let standing = [
                (WorkerType::Encode, RuntimeType::Vllm),
                (WorkerType::Prefill, RuntimeType::Vllm),
                (WorkerType::Prefill, RuntimeType::TokenSpeed),
                (WorkerType::Decode, RuntimeType::TokenSpeed),
            ];
            let decodes = decodes.iter().map(|runtime| (WorkerType::Decode, *runtime));
            for (at, (role, runtime)) in standing.into_iter().chain(decodes).enumerate() {
                let ec_role = if role == WorkerType::Encode {
                    "ec_producer"
                } else {
                    "ec_consumer"
                };
                let worker = BasicWorkerBuilder::new(url(at))
                    .model(ModelCard::new(model))
                    .worker_type(role)
                    .runtime_type(runtime)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .label("supports_ec_transfer", "true")
                    .label("ec_connector", "ECCPUConnector")
                    .label("ec_role", ec_role)
                    .label("kv_connector", "NixlConnector")
                    .label("mm_processor", "inprocess")
                    .build();
                registry.register(Arc::new(worker)).unwrap();
            }
            registry
        };
        let demand = EpdDemands {
            wire: None,
            encode: MediaDemands {
                vision: true,
                ..MediaDemands::NONE
            },
            decode_vision: false,
            image_fanout: true,
            partition: CachePartitionDemand::default(),
        };
        for engine in UNDER_BOTH {
            let stage = |decodes: &[RuntimeType]| {
                WorkerSelectionStage::new(
                    fleet(decodes),
                    Arc::new(epd_policies(None, engine, false)),
                    WorkerSelectionMode::EncodePrefillDecode,
                    None,
                )
            };
            let alone = stage(&[RuntimeType::Unspecified]);
            let refusal = alone
                .admit_encode_prefill_decode_workers(
                    model,
                    PlacementInputs::default,
                    None,
                    &[vec![1]],
                    demand,
                    || pictured(1),
                )
                .await
                .err()
                .expect("no decode states the encoder's runtime");
            assert_eq!(
                refusal.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "engine {engine}"
            );
            assert_eq!(
                error::extract_error_code_from_response(&refusal),
                "ec_incompatible_pair",
                "engine {engine}"
            );
            if engine {
                assert_eq!(alone.policy_registry.classic_made_or_asked(), 0);
            }
            let both = stage(&[RuntimeType::Unspecified, RuntimeType::Vllm]);
            for call in 0..4 {
                let (encoders, prefill, decode, _) = both
                    .select_encode_prefill_decode_workers(
                        model,
                        PlacementInputs::default(),
                        &[vec![1]],
                        demand,
                        None,
                    )
                    .unwrap_or_else(|_| panic!("the EPD set is selected, engine {engine}"));
                assert_eq!(encoders.len(), 1, "engine {engine}, call {call}");
                assert_eq!(
                    (prefill.url(), decode.url()),
                    (url(1).as_str(), url(5).as_str()),
                    "engine {engine}, call {call}"
                );
            }
        }
    }

    fn named_fleet(
        model: &str,
        port: u16,
        workers: &[(WorkerType, RuntimeType, &str, bool)],
    ) -> Arc<WorkerRegistry> {
        let registry = Arc::new(WorkerRegistry::new());
        for (&(role, runtime, connector, sees), port) in workers.iter().zip(port..) {
            let ec_role = if role == WorkerType::Encode {
                "ec_producer"
            } else {
                "ec_consumer"
            };
            let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                .model(ModelCard::new(model))
                .worker_type(role)
                .runtime_type(runtime)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .label("supports_ec_transfer", "true")
                .label("ec_connector", connector)
                .label("ec_role", ec_role)
                .label("kv_connector", "NixlConnector")
                .label("mm_processor", "inprocess")
                .label("supports_vision", if sees { "true" } else { "false" })
                .build();
            registry.register(Arc::new(worker)).unwrap();
        }
        registry
    }

    fn pair_side_policies(
        engine: bool,
        prefill: &PolicyConfig,
        decode: &PolicyConfig,
    ) -> PolicyRegistry {
        use crate::config::{types::RoutingMode, RouterConfig};

        if !engine {
            let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
            policies.set_prefill_policy(PolicyFactory::create_from_config(prefill));
            policies.set_decode_policy(PolicyFactory::create_from_config(decode));
            return policies;
        }
        engine_policies(&RouterConfig {
            mode: RoutingMode::EncodePrefillDecode {
                encode_urls: vec![],
                prefill_urls: vec![],
                decode_urls: vec![],
                encode_policy: None,
                prefill_policy: Some(prefill.clone()),
                decode_policy: Some(decode.clone()),
            },
            policy: PolicyConfig::RoundRobin,
            connection_mode: ConnectionMode::Grpc,
            ..RouterConfig::default()
        })
    }

    fn naming(number: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-target-worker", number.parse().unwrap());
        headers
    }

    /// One image, placed as an item, for a decode that is held to images or
    /// to none.
    pub(super) fn one_image(decode_vision: bool) -> EpdDemands {
        EpdDemands {
            wire: None,
            encode: MediaDemands {
                vision: true,
                ..MediaDemands::NONE
            },
            decode_vision,
            image_fanout: true,
            partition: CachePartitionDemand::default(),
        }
    }

    #[test]
    fn an_item_request_that_names_its_worker_goes_to_that_pair_under_both() {
        let model = "epd-named";
        let ring = PolicyConfig::ConsistentHashing;
        let (vllm, cpu) = (RuntimeType::Vllm, "ECCPUConnector");
        for engine in UNDER_BOTH {
            let stage = |port: u16, workers: &[(WorkerType, RuntimeType, &str, bool)]| {
                WorkerSelectionStage::new(
                    named_fleet(model, port, workers),
                    Arc::new(pair_side_policies(engine, &ring, &ring)),
                    WorkerSelectionMode::EncodePrefillDecode,
                    None,
                )
            };
            let pairs = stage(
                9500,
                &[
                    (WorkerType::Encode, vllm, cpu, true),
                    (WorkerType::Prefill, vllm, cpu, true),
                    (WorkerType::Prefill, vllm, cpu, true),
                    (WorkerType::Decode, vllm, cpu, true),
                    (WorkerType::Decode, vllm, cpu, true),
                ],
            );
            let order = |pool: RoutingPool| -> Vec<String> {
                let workers = pairs.worker_registry.get_routing_pool(model, pool);
                workers
                    .iter()
                    .map(|worker| worker.url().to_owned())
                    .collect()
            };
            let prefills = order(RoutingPool::GrpcPrefill);
            let decodes = order(RoutingPool::GrpcDecode);
            assert_eq!((prefills.len(), decodes.len()), (2, 2));
            for (at, number) in ["0", "1"].into_iter().enumerate() {
                let headers = naming(number);
                let inputs = PlacementInputs {
                    headers: Some(&headers),
                    ..PlacementInputs::default()
                };
                let (encoders, prefill, decode, _) = pairs
                    .select_encode_prefill_decode_workers(
                        model,
                        inputs,
                        &[vec![1]],
                        one_image(false),
                        None,
                    )
                    .unwrap_or_else(|_| panic!("the EPD set is selected, engine {engine}"));
                assert_eq!(encoders.len(), 1, "engine {engine}, number {number}");
                assert_eq!(
                    (prefill.url(), decode.url()),
                    (prefills[at].as_str(), decodes[at].as_str()),
                    "engine {engine}, number {number}"
                );
            }
        }
    }

    #[test]
    fn a_keyed_item_request_keeps_its_pair_under_the_sticky_override_and_the_engine() {
        use smg_grand_central::document::AppliedSpec;

        use crate::{
            config::{
                types::{RoutingKeyOverrideConfig, RoutingMode},
                RouterConfig,
            },
            routers::common::placement::tests::engine_on,
        };

        let model = "epd-sticky";
        let (vllm, cpu) = (RuntimeType::Vllm, "ECCPUConnector");
        let config = RouterConfig {
            mode: RoutingMode::EncodePrefillDecode {
                encode_urls: vec![],
                prefill_urls: vec![],
                decode_urls: vec![],
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            },
            policy: PolicyConfig::RoundRobin,
            connection_mode: ConnectionMode::Grpc,
            routing_key_override: RoutingKeyOverrideConfig {
                enabled: true,
                ..RoutingKeyOverrideConfig::default()
            },
            ..RouterConfig::default()
        };
        let policies =
            PolicyRegistry::for_engine(config.policy.clone(), config.routing_key_override.clone());
        let document = config
            .unreported()
            .policy_document()
            .expect("the encode mode's document under the override");
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        engine_on(&policies, spec);
        let fleet = [
            (WorkerType::Encode, vllm, cpu, true),
            (WorkerType::Prefill, vllm, cpu, true),
            (WorkerType::Prefill, vllm, cpu, true),
            (WorkerType::Prefill, vllm, cpu, true),
            (WorkerType::Decode, vllm, cpu, true),
            (WorkerType::Decode, vllm, cpu, true),
            (WorkerType::Decode, vllm, cpu, true),
        ];
        let stage = WorkerSelectionStage::new(
            named_fleet(model, 9520, &fleet),
            Arc::new(policies),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let pair_of = |key: &str| {
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-routing-key", key.parse().unwrap());
            let inputs = PlacementInputs {
                headers: Some(&headers),
                ..PlacementInputs::default()
            };
            let (encoders, prefill, decode, _) = stage
                .select_encode_prefill_decode_workers(
                    model,
                    inputs,
                    &[vec![1]],
                    one_image(false),
                    None,
                )
                .unwrap_or_else(|_| panic!("the EPD set is selected for {key}"));
            assert_eq!(encoders.len(), 1, "{key}");
            (prefill.url().to_owned(), decode.url().to_owned())
        };
        let first = pair_of("talk-1");
        for _ in 0..3 {
            assert_eq!(pair_of("talk-1"), first, "a key's requests keep its pair");
        }
        let second = pair_of("talk-2");
        assert_ne!(second.0, first.0, "another key's prefill");
        assert_ne!(second.1, first.1, "another key's decode");
        assert_eq!(pair_of("talk-2"), second, "the second key's pin");
        assert_eq!(pair_of("talk-1"), first, "the first key's pin stands");
        assert_eq!(stage.policy_registry.classic_made_or_asked(), 0);
    }

    #[tokio::test]
    async fn a_named_item_request_takes_no_decode_that_states_no_runtime_under_both() {
        let model = "epd-named-unstated";
        let ring = PolicyConfig::ConsistentHashing;
        let (vllm, cpu) = (RuntimeType::Vllm, "ECCPUConnector");
        let headers = naming("0");
        for engine in UNDER_BOTH {
            let stage = WorkerSelectionStage::new(
                named_fleet(
                    model,
                    9510,
                    &[
                        (WorkerType::Encode, vllm, cpu, true),
                        (WorkerType::Prefill, vllm, cpu, true),
                        (WorkerType::Decode, RuntimeType::Unspecified, cpu, true),
                    ],
                ),
                Arc::new(pair_side_policies(engine, &ring, &ring)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            );
            let inputs = PlacementInputs {
                headers: Some(&headers),
                ..PlacementInputs::default()
            };
            let refusal = stage
                .admit_encode_prefill_decode_workers(
                    model,
                    || inputs,
                    None,
                    &[vec![1]],
                    one_image(false),
                    || pictured(1),
                )
                .await
                .err()
                .expect("no decode states the encoder's runtime");
            assert_eq!(
                refusal.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "engine {engine}"
            );
            assert_eq!(
                error::extract_error_code_from_response(&refusal),
                "no_available_workers",
                "engine {engine}"
            );
        }
    }

    #[test]
    fn a_named_item_request_is_counted_as_the_classic_lines_count_it_behind_a_miss() {
        let model = "epd-named-apart";
        let ring = PolicyConfig::ConsistentHashing;
        let vllm = RuntimeType::Vllm;
        let (cpu, other) = ("ECCPUConnector", "ECOtherConnector");
        type Fleet<'a> = &'a [(WorkerType, RuntimeType, &'a str, bool)];
        let unserved_prefill: Fleet<'_> = &[
            (WorkerType::Encode, vllm, cpu, true),
            (WorkerType::Prefill, vllm, other, true),
            (WorkerType::Prefill, vllm, cpu, true),
            (WorkerType::Decode, vllm, cpu, true),
        ];
        let sightless_decode: Fleet<'_> = &[
            (WorkerType::Encode, vllm, cpu, true),
            (WorkerType::Prefill, vllm, cpu, true),
            (WorkerType::Decode, vllm, cpu, false),
            (WorkerType::Decode, vllm, cpu, true),
        ];
        let fleets = [
            (
                "the first prefill is on a connector no encoder is on",
                unserved_prefill,
                false,
                (2, 3),
            ),
            (
                "the first decode takes no images",
                sightless_decode,
                true,
                (1, 3),
            ),
        ];
        for (port, (what, workers, sees, classic)) in (9530u16..).step_by(10).zip(fleets) {
            let url = |at: u16| format!("grpc://127.0.0.1:{}", port + at);
            let headers = naming("0");
            let inputs = || PlacementInputs {
                headers: Some(&headers),
                ..PlacementInputs::default()
            };
            let stage = |engine: bool| {
                WorkerSelectionStage::new(
                    named_fleet(model, port, workers),
                    Arc::new(pair_side_policies(engine, &ring, &ring)),
                    WorkerSelectionMode::EncodePrefillDecode,
                    None,
                )
            };
            for engine in UNDER_BOTH {
                let (encoders, prefill, decode, _) = stage(engine)
                    .select_encode_prefill_decode_workers(
                        model,
                        inputs(),
                        &[vec![1]],
                        one_image(sees),
                        None,
                    )
                    .unwrap_or_else(|_| panic!("the request is placed, engine {engine}: {what}"));
                assert_eq!(encoders.len(), 1, "engine {engine}: {what}");
                assert_eq!(
                    (prefill.url(), decode.url()),
                    (url(classic.0).as_str(), url(classic.1).as_str()),
                    "engine {engine}: {what}"
                );
            }
            let (encoders, prefill, decode, _) = stage(true)
                .select_encode_prefill_decode_workers(
                    model,
                    PlacementInputs::default(),
                    &[vec![1]],
                    one_image(sees),
                    None,
                )
                .unwrap_or_else(|_| panic!("the engine places the request unnamed: {what}"));
            assert_eq!(encoders.len(), 1, "{what}");
            assert_eq!(
                (prefill.url(), decode.url()),
                (url(classic.0).as_str(), url(classic.1).as_str()),
                "{what}"
            );
        }
    }

    #[tokio::test]
    async fn a_named_item_request_goes_to_the_decode_at_its_number_behind_a_prefill_that_takes_turns(
    ) {
        async fn counts(
            stage: &WorkerSelectionStage,
            model: &str,
            asks: fn() -> EpdDemands,
            counted: &[String],
            what: &str,
        ) {
            let mut prefills = std::collections::HashSet::new();
            for (number, decode) in counted.iter().enumerate() {
                for _ in 0..2 {
                    let headers = naming(&number.to_string());
                    let inputs = PlacementInputs {
                        headers: Some(&headers),
                        ..PlacementInputs::default()
                    };
                    let (encoders, prefill, placed, _) = stage
                        .select_encode_prefill_decode_workers(
                            model,
                            inputs,
                            &[vec![1]],
                            asks(),
                            None,
                        )
                        .unwrap_or_else(|_| panic!("{what}: {number} reaches a decode"));
                    assert_eq!(encoders.len(), 1, "{what}: {number}");
                    assert_eq!(placed.url(), decode.as_str(), "{what}: {number}");
                    prefills.insert(prefill.url().to_owned());
                }
            }
            assert_eq!(prefills.len(), 2, "{what}: the prefill takes its turns");
            for number in [counted.len().to_string(), "one".to_owned()] {
                let headers = naming(&number);
                let inputs = PlacementInputs {
                    headers: Some(&headers),
                    ..PlacementInputs::default()
                };
                let refusal = stage
                    .admit_encode_prefill_decode_workers(
                        model,
                        || inputs,
                        None,
                        &[vec![1]],
                        asks(),
                        || pictured(1),
                    )
                    .await
                    .err()
                    .unwrap_or_else(|| panic!("{what}: {number} reaches nobody"));
                assert_eq!(
                    refusal.status(),
                    StatusCode::SERVICE_UNAVAILABLE,
                    "{what}: {number}"
                );
                assert_eq!(
                    error::extract_error_code_from_response(&refusal),
                    "no_available_workers",
                    "{what}: {number}"
                );
            }
        }

        fn decodes_of(
            stage: &WorkerSelectionStage,
            model: &str,
            passed: Option<&str>,
        ) -> Vec<String> {
            let pool = stage
                .worker_registry
                .get_routing_pool(model, RoutingPool::GrpcDecode);
            let decodes = pool.iter().map(|decode| decode.url().to_owned());
            decodes
                .filter(|decode| passed != Some(decode.as_str()))
                .collect()
        }

        use openai_protocol::worker::WorkerStatus;

        let model = "epd-named-decode";
        let (ring, turn) = (PolicyConfig::ConsistentHashing, PolicyConfig::RoundRobin);
        let (vllm, cpu) = (RuntimeType::Vllm, "ECCPUConnector");
        let (blind, unstated) = ((vllm, false), (RuntimeType::Unspecified, true));
        type Row = (
            &'static str,
            (RuntimeType, bool),
            bool,
            fn() -> EpdDemands,
            bool,
        );
        let rows: [Row; 4] = [
            (
                "a decode held to no images",
                blind,
                false,
                || one_image(false),
                false,
            ),
            (
                "a decode held to images",
                blind,
                false,
                || one_image(true),
                true,
            ),
            (
                "a first decode that is not ready",
                (vllm, true),
                true,
                || one_image(false),
                true,
            ),
            (
                "a first decode that states no runtime",
                unstated,
                false,
                || one_image(false),
                true,
            ),
        ];
        for (port, (what, first, down, asks, passes)) in (9700u16..).step_by(10).zip(rows) {
            let first_decode = format!("grpc://127.0.0.1:{}", port + 3);
            let workers = [
                (WorkerType::Encode, vllm, cpu, true),
                (WorkerType::Prefill, vllm, cpu, true),
                (WorkerType::Prefill, vllm, cpu, true),
                (WorkerType::Decode, first.0, cpu, first.1),
                (WorkerType::Decode, vllm, cpu, true),
                (WorkerType::Decode, vllm, cpu, true),
            ];
            for engine in UNDER_BOTH {
                let registry = named_fleet(model, port, &workers);
                if down {
                    let decode = registry.get_by_url(&first_decode);
                    decode
                        .expect("the first decode")
                        .set_status(WorkerStatus::NotReady);
                }
                let stage = WorkerSelectionStage::new(
                    registry,
                    Arc::new(pair_side_policies(engine, &turn, &ring)),
                    WorkerSelectionMode::EncodePrefillDecode,
                    None,
                );
                let passed = passes.then_some(first_decode.as_str());
                let counted = decodes_of(&stage, model, passed);
                let what = format!("engine {engine}, {what}");
                assert_eq!(counted.len(), 3 - usize::from(passes), "{what}");
                counts(&stage, model, asks, &counted, &what).await;
            }
        }

        let (model, one, port) = ("epd-named-decode-refs", "one", 9750u16);
        let fleet = [
            (port, WorkerType::Encode, cpu, one, false),
            (port + 1, WorkerType::Prefill, cpu, one, true),
            (port + 2, WorkerType::Prefill, cpu, one, true),
            (port + 3, WorkerType::Decode, cpu, one, false),
            (port + 4, WorkerType::Decode, cpu, one, true),
            (port + 5, WorkerType::Decode, cpu, one, true),
        ];
        let first_decode = format!("grpc://127.0.0.1:{}", port + 3);
        for engine in UNDER_BOTH {
            let stage = WorkerSelectionStage::new(
                hints_fleet(model, &fleet),
                Arc::new(pair_side_policies(engine, &turn, &ring)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            );
            let counted = decodes_of(&stage, model, Some(&first_decode));
            let what = format!("engine {engine}, an image forwarded as a reference");
            assert_eq!(counted.len(), 2, "{what}");
            counts(&stage, model, || image_reference(false), &counted, &what).await;
        }
    }

    #[tokio::test]
    async fn the_two_counts_reach_two_prefills_or_refuse_a_named_item_request_under_classic() {
        let model = "epd-named-counts";
        let (ring, turn) = (PolicyConfig::ConsistentHashing, PolicyConfig::RoundRobin);
        let vllm = RuntimeType::Vllm;
        let (cpu, other) = ("ECCPUConnector", "ECOtherConnector");
        let url = |at: u16| format!("grpc://127.0.0.1:{}", 9550 + at);
        let stage = |engine: bool| {
            WorkerSelectionStage::new(
                named_fleet(
                    model,
                    9550,
                    &[
                        (WorkerType::Encode, vllm, cpu, true),
                        (WorkerType::Prefill, vllm, other, true),
                        (WorkerType::Prefill, vllm, cpu, true),
                        (WorkerType::Prefill, vllm, cpu, true),
                        (WorkerType::Decode, vllm, cpu, true),
                    ],
                ),
                Arc::new(pair_side_policies(engine, &ring, &turn)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            )
        };
        let reached = |engine: bool, number: &str| {
            let headers = naming(number);
            let inputs = PlacementInputs {
                headers: Some(&headers),
                ..PlacementInputs::default()
            };
            let (encoders, prefill, decode, _) = stage(engine)
                .select_encode_prefill_decode_workers(
                    model,
                    inputs,
                    &[vec![1]],
                    one_image(false),
                    None,
                )
                .unwrap_or_else(|_| panic!("number {number} reaches a prefill, engine {engine}"));
            assert_eq!(encoders.len(), 1, "number {number}, engine {engine}");
            assert_eq!(decode.url(), url(4), "number {number}, engine {engine}");
            prefill.url().to_owned()
        };
        assert_eq!(reached(false, "1"), url(3));
        assert_eq!(reached(true, "1"), url(2));
        assert_eq!(reached(true, "2"), url(3));
        let headers = naming("2");
        let inputs = PlacementInputs {
            headers: Some(&headers),
            ..PlacementInputs::default()
        };
        let refusal = stage(false)
            .admit_encode_prefill_decode_workers(
                model,
                || inputs,
                None,
                &[vec![1]],
                one_image(false),
                || pictured(1),
            )
            .await
            .err()
            .expect("the classic number reaches nobody");
        assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            "no_available_workers"
        );
    }

    #[tokio::test]
    async fn items_the_engine_places_nobody_for_read_one_503_whatever_their_count() {
        use crate::{
            config::types::RoutingKeyOverrideConfig,
            routers::common::placement::tests::hearing_encode_on,
        };

        let model = "epd-overload-model";
        let classic = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        let (registry, classic, listed) = prepared_epd_overload_fixture(classic, false);
        let left = registry.remove_by_url(listed[1].url());
        assert!(left.is_some(), "the second encoder was registered");
        let demand = |items: bool| EpdDemands {
            wire: None,
            encode: MediaDemands {
                vision: items,
                ..MediaDemands::NONE
            },
            decode_vision: false,
            image_fanout: false,
            partition: CachePartitionDemand::default(),
        };
        let pair = ("grpc://127.0.0.1:8972", "grpc://127.0.0.1:8973");
        let encoder = "grpc://127.0.0.1:8970";
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        let heard = hearing_encode_on(&policies);
        let said = || heard.lock().expect("the stage heard").clone();
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(policies),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let (one, two) = (&[vec![1]][..], &[vec![1], vec![2]][..]);
        let placed = |arm: &WorkerSelectionStage, items: &[Vec<u8>]| {
            let (encoders, prefill, decode, runtime) = arm
                .select_encode_prefill_decode_workers(
                    model,
                    PlacementInputs::default(),
                    items,
                    demand(true),
                    None,
                )
                .unwrap_or_else(|_| panic!("{} items are placed", items.len()));
            assert_eq!(runtime, RuntimeType::Sglang);
            assert_eq!(encoders.len(), 1);
            assert_eq!(encoders[0].worker.url(), encoder);
            assert_eq!((prefill.url(), decode.url()), pair);
        };

        for arm in [&classic, &stage] {
            placed(arm, one);
            placed(arm, two);
        }

        registry.set_worker_overloaded(&listed[0], true);
        let serves_no_pair: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:8979")
                .model(ModelCard::new(model))
                .worker_type(WorkerType::Encode)
                .runtime_type(RuntimeType::Vllm)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .label("supports_vision", "true")
                .label("supports_ec_transfer", "true")
                .label("ec_role", "ec_producer")
                .label("ec_connector", "ECCPUConnector")
                .build(),
        );
        registry.register(serves_no_pair).unwrap();
        for items in [one, two] {
            placed(&classic, items);
            heard.lock().expect("the stage heard").clear();
            let refusal = stage
                .admit_encode_prefill_decode_workers(
                    model,
                    PlacementInputs::default,
                    None,
                    items,
                    demand(true),
                    || pictured(items.len() as u16),
                )
                .await
                .err()
                .expect("the engine steers no item past an open encoder");
            assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                error::extract_error_code_from_response(&refusal),
                "no_available_workers"
            );
            let released = "released Abandoned";
            assert_eq!(said(), ["issued", "issued", released, released]);
        }
        assert_eq!(stage.policy_registry.classic_made_or_asked(), 0);

        let (encoders, prefill, decode, _) = stage
            .select_encode_prefill_decode_workers(
                model,
                PlacementInputs::default(),
                &[],
                demand(false),
                None,
            )
            .unwrap_or_else(|_| panic!("the engine places the pair"));
        assert!(encoders.is_empty());
        assert_eq!((prefill.url(), decode.url()), pair);
    }

    fn prepared_worker(
        model: &str,
        port: u16,
        role: WorkerType,
        capability: Option<&serde_json::Value>,
        limit: Option<u16>,
    ) -> Arc<dyn Worker> {
        let mut made = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .model(ModelCard::new(model))
            .worker_type(role)
            .runtime_type(RuntimeType::Sglang)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .label("supports_vision", "true")
            .label("sglang_prepared_key", "same-pd-contract")
            .label(
                "mm_processor",
                if role == WorkerType::Encode {
                    "smg"
                } else {
                    ""
                },
            )
            .label("mm_media_ref_schemes", "http,https,data");
        if let Some(capability) = capability {
            made = made.label("sglang_prepared", capability.to_string());
        }
        if let Some(limit) = limit {
            made = made.label("max_running_requests", limit.to_string());
        }
        Arc::new(made.build())
    }

    fn sample_capability(role: WorkerType) -> serde_json::Value {
        use crate::routers::grpc::common::stages::encode::test_capability;

        serde_json::to_value(test_capability(role, 2)).expect("the capability as JSON")
    }

    #[test]
    fn a_prepared_input_class_is_the_classic_rules_answer_worker_by_worker() {
        use serde_json::json;

        let model = "epd-prepared-classes";
        let turned = [
            ("version", json!(2)),
            ("role", json!("decode")),
            ("topology_contract", json!("single-host-tp4")),
            ("layout_contract", json!("another-layout")),
            ("model_revision", json!("other-weights")),
            ("processor_contract", json!("other-processor")),
            ("embedding_dtype", json!("float32")),
            ("embedding_backend", json!("other-backend")),
            ("kv_backend", json!("other-kv")),
            ("receive_endpoint", json!("tcp://elsewhere")),
        ];
        let registry = WorkerRegistry::new();
        for (base, role) in [(9400, WorkerType::Encode), (9420, WorkerType::Prefill)] {
            let sample = sample_capability(role);
            let mut stated = vec![Some(sample.clone()), None];
            for (word, value) in &turned {
                let mut capability = sample.clone();
                capability[*word] = value.clone();
                stated.push(Some(capability));
            }
            for (port, capability) in (base..).zip(&stated) {
                let worker = prepared_worker(model, port, role, capability.as_ref(), None);
                registry.register(worker).unwrap();
            }
        }
        let snapshot = registry.get_routing_snapshot(model);
        let columns = snapshot.encode_columns(false, false, encode_offer);
        let encoders = snapshot.pool(RoutingPool::GrpcEncode);
        let prefills = snapshot.pool(RoutingPool::GrpcPrefill);
        assert_eq!((encoders.len(), prefills.len()), (12, 12));
        assert!(!columns.pushes);
        assert!(columns.prepared_input);
        let mut handed = 0;
        for (encoder, of) in encoders.iter().zip(&columns.facts) {
            assert_eq!(of.handoff, store::EncodeHandoff::PreparedInput);
            assert_eq!(of.references, accepts_media_refs(encoder.as_ref()));
            for (prefill, class) in prefills.iter().zip(&columns.prefill_classes) {
                let hands = of.class != 0 && of.class == *class;
                let serves = prepared_input::compatible(encoder.as_ref(), prefill.as_ref());
                assert_eq!(hands, serves, "{} to {}", encoder.url(), prefill.url());
                handed += usize::from(hands);
            }
        }
        assert_eq!(handed, 9 + 4);
        assert!(columns.facts.iter().any(|of| of.references));
    }

    #[test]
    fn two_contracts_that_differ_in_one_word_differ_in_their_text() {
        let text = |words: [&str; 4]| {
            let names = [
                "model_revision",
                "processor_contract",
                "embedding_dtype",
                "embedding_backend",
            ];
            let mut capability = sample_capability(WorkerType::Encode);
            for (name, word) in names.into_iter().zip(words) {
                capability[name] = word.into();
            }
            let encoder = prepared_worker(
                "epd-contract-text",
                9480,
                WorkerType::Encode,
                Some(&capability),
                None,
            );
            prepared_contract(encoder.as_ref()).expect("an encoder's contract")
        };
        let sample = ["weights", "processor", "bfloat16", "backend"];
        assert_eq!(text(sample), text(sample));
        for at in 0..4 {
            let mut other = sample;
            other[at] = "another";
            assert_ne!(text(other), text(sample), "the word {at}");
            other[at] = "";
            assert_ne!(text(other), text(sample), "the word {at}, left out");
        }
        assert_ne!(text(["ab", "c", "", ""]), text(["a", "bc", "", ""]));
        assert_ne!(text(["1:a;", "", "", ""]), text(["", "1:a;", "", ""]));
        assert_ne!(text(["a", "", "", ""]), text(["a;0:", "", "", ""]));
    }

    fn prepared_encoders_of(
        encode: &PolicyConfig,
        engine: bool,
        items: &[Vec<u8>],
        held: &[usize],
        limits: &[Option<u16>],
    ) -> Vec<usize> {
        let model = "epd-prepared-held";
        let url = |at: usize| format!("grpc://127.0.0.1:{}", 9440 + at);
        let registry = Arc::new(WorkerRegistry::new());
        for (at, (&held, &limit)) in held.iter().zip(limits).enumerate() {
            let capability = sample_capability(WorkerType::Encode);
            let port = 9440 + at as u16;
            let encoder =
                prepared_worker(model, port, WorkerType::Encode, Some(&capability), limit);
            for _ in 0..held {
                encoder.increment_load();
            }
            registry.register(encoder).unwrap();
        }
        let sides = [WorkerType::Prefill, WorkerType::Decode];
        for (port, role) in (9440 + held.len() as u16..).zip(sides) {
            let capability = sample_capability(role);
            let worker = prepared_worker(model, port, role, Some(&capability), None);
            registry.register(worker).unwrap();
        }
        let stage = WorkerSelectionStage::new(
            registry,
            Arc::new(epd_policies(Some(encode.clone()), engine, false)),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let demand = EpdDemands {
            wire: None,
            encode: MediaDemands {
                vision: true,
                ..MediaDemands::NONE
            },
            decode_vision: false,
            image_fanout: false,
            partition: CachePartitionDemand::default(),
        };
        let (encoders, ..) = stage
            .select_encode_prefill_decode_workers(
                model,
                PlacementInputs::default(),
                items,
                demand,
                None,
            )
            .unwrap_or_else(|_| panic!("the EPD set is selected"));
        let place = |assignment: &EncodeWorkerAssignment| {
            let place = (0..held.len()).position(|at| assignment.worker.url() == url(at));
            place.expect("an encoder of the fleet")
        };
        encoders.iter().map(place).collect()
    }

    #[test]
    fn one_item_of_a_prepared_input_pair_takes_the_encoder_classic_takes_under_the_bound() {
        let ring = PolicyConfig::ConsistentHashing;
        let none = [None; 4];
        let fleets = [
            ([0, 0, 0, 0], none),
            ([0, 0, 1, 0], none),
            ([4, 3, 3, 3], none),
            ([5, 3, 3, 3], none),
            ([2, 2, 2, 2], [Some(2), None, None, None]),
            ([2, 1, 1, 2], [Some(2), Some(1), Some(1), Some(2)]),
            ([9, 1, 1, 1], [None, Some(1), Some(1), Some(1)]),
            ([1, 1, 1, 1], [Some(1); 4]),
        ];
        let items: Vec<Vec<u8>> = (0u8..16)
            .map(|item| blake3::hash(&[item]).as_bytes().to_vec())
            .collect();
        let mut taken = vec![[0usize; 4]; fleets.len()];
        for ((held, limits), taken) in fleets.into_iter().zip(&mut taken) {
            for item in &items {
                let item = std::slice::from_ref(item);
                let placed =
                    |engine: bool| prepared_encoders_of(&ring, engine, item, &held, &limits);
                let (classic, engine) = (placed(false), placed(true));
                assert_eq!(classic, engine, "{held:?} under {limits:?}");
                let [encoder] = classic[..] else {
                    panic!("one encoder for one item, not {}", classic.len());
                };
                taken[encoder] += 1;
            }
        }
        let sharing = |taken: &[usize; 4]| taken.iter().filter(|&&keys| keys > 0).count();
        assert!(sharing(&taken[0]) > 2, "{:?}", taken[0]);
        assert_eq!(taken[1][2], 0);
        assert!(taken[2][0] > 0 && taken[3][0] == 0, "{taken:?}");
        assert_eq!(taken[4][0], 0);
        assert_eq!(taken[6], [16, 0, 0, 0]);
        assert!(sharing(&taken[7]) > 2, "{:?}", taken[7]);
    }

    #[test]
    fn a_decode_no_encoder_serves_takes_no_item_of_a_prepared_input_pair() {
        let model = "epd-prepared-decodes";
        let url = |port: u16| format!("grpc://127.0.0.1:{port}");
        for engine in UNDER_BOTH {
            let registry = Arc::new(WorkerRegistry::new());
            for (port, role, revision) in [
                (9450, WorkerType::Encode, None),
                (9451, WorkerType::Prefill, None),
                (9452, WorkerType::Decode, Some("other-weights")),
                (9453, WorkerType::Decode, None),
            ] {
                let mut capability = sample_capability(role);
                if let Some(revision) = revision {
                    capability["model_revision"] = revision.into();
                }
                let worker = prepared_worker(model, port, role, Some(&capability), None);
                registry.register(worker).unwrap();
            }
            let stage = WorkerSelectionStage::new(
                registry,
                Arc::new(epd_policies(None, engine, false)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            );
            let decodes = |items: &[Vec<u8>]| -> Vec<String> {
                let demand = EpdDemands {
                    wire: None,
                    encode: MediaDemands {
                        vision: !items.is_empty(),
                        ..MediaDemands::NONE
                    },
                    decode_vision: false,
                    image_fanout: false,
                    partition: CachePartitionDemand::default(),
                };
                let decode_of = |_| {
                    let (_, _, decode, _) = stage
                        .select_encode_prefill_decode_workers(
                            model,
                            PlacementInputs::default(),
                            items,
                            demand,
                            None,
                        )
                        .unwrap_or_else(|_| panic!("the EPD set is selected, engine {engine}"));
                    decode.url().to_owned()
                };
                (0..6).map(decode_of).collect()
            };
            assert_eq!(decodes(&[vec![1]]), vec![url(9453); 6], "engine {engine}");
            let either = decodes(&[]);
            assert!(either.contains(&url(9452)), "engine {engine}: {either:?}");
        }
    }

    #[test]
    fn several_items_of_a_prepared_input_pair_take_the_encoders_classic_takes() {
        let ring = PolicyConfig::ConsistentHashing;
        let none = [None; 4];
        let fleets = [
            ([0, 0, 0, 0], none),
            ([1, 0, 1, 0], none),
            ([1, 1, 1, 1], none),
            ([2, 0, 1, 5], none),
            ([1, 0, 0, 1], [Some(1), None, None, Some(2)]),
            ([2, 1, 2, 2], none),
            ([2, 2, 3, 2], none),
            ([2, 1, 1, 2], [Some(2), Some(1), Some(1), Some(2)]),
        ];
        let keys: Vec<Vec<u8>> = (0u8..12)
            .map(|item| blake3::hash(&[item]).as_bytes().to_vec())
            .collect();
        let mut answers = [0usize; 5];
        for (held, limits) in fleets {
            for first in 0..8 {
                for count in 2..=5 {
                    let items = &keys[first..first + count];
                    let placed =
                        |engine: bool| prepared_encoders_of(&ring, engine, items, &held, &limits);
                    let (classic, engine) = (placed(false), placed(true));
                    assert_eq!(
                        classic, engine,
                        "{held:?} under {limits:?}, {count} items from {first}"
                    );
                    answers[classic.len()] += 1;
                }
            }
        }
        assert!(answers[1..].iter().all(|&count| count > 0), "{answers:?}");
    }

    #[test]
    fn a_spread_is_cut_as_the_classic_lines_cut_it_for_every_count_to_sixteen() {
        let ring = PolicyConfig::ConsistentHashing;
        let keys: Vec<Vec<u8>> = (0u8..16)
            .map(|item| blake3::hash(&[item]).as_bytes().to_vec())
            .collect();
        for items in 2..=keys.len() {
            for encoders in 2..=items {
                let (held, limits) = (vec![0; encoders], vec![None; encoders]);
                let placed = |engine: bool| {
                    prepared_encoders_of(&ring, engine, &keys[..items], &held, &limits)
                };
                let (classic, engine) = (placed(false), placed(true));
                let what = format!("{items} items over {encoders} encoders");
                assert_eq!(classic.len(), encoders, "{what}");
                assert_eq!(classic, engine, "{what}");
            }
        }
    }

    #[test]
    fn several_items_take_either_pair_of_a_model_with_two_handoffs() {
        let model = "epd-two-handoffs";
        let connector = "ECCPUConnector";
        let runtimes = |engine: bool, items: &[Vec<u8>]| -> Vec<RuntimeType> {
            let registry = ec_registry(
                model,
                &[
                    (9460, WorkerType::Encode, connector),
                    (9461, WorkerType::Prefill, connector),
                    (9462, WorkerType::Decode, connector),
                ],
            );
            for (port, role) in [
                (9463, WorkerType::Encode),
                (9464, WorkerType::Prefill),
                (9465, WorkerType::Decode),
            ] {
                let capability = sample_capability(role);
                let worker = prepared_worker(model, port, role, Some(&capability), None);
                registry.register(worker).unwrap();
            }
            let stage = WorkerSelectionStage::new(
                registry,
                Arc::new(epd_policies(None, engine, false)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            );
            let runtime_of = |_| {
                let (_, _, _, runtime) = stage
                    .select_encode_prefill_decode_workers(
                        model,
                        PlacementInputs::default(),
                        items,
                        one_image(false),
                        None,
                    )
                    .unwrap_or_else(|_| panic!("placed, engine {engine}, {} items", items.len()));
                runtime
            };
            (0..8).map(runtime_of).collect()
        };
        let (one, two) = (&[vec![1]][..], &[vec![1], vec![2]][..]);
        let both = |taken: &[RuntimeType]| {
            taken.contains(&RuntimeType::Vllm) && taken.contains(&RuntimeType::Sglang)
        };
        assert!(both(&runtimes(false, one)), "the classic lines, one item");
        assert!(both(&runtimes(false, two)), "the classic lines, two items");
        assert!(both(&runtimes(true, one)), "the engine, one item");
        assert!(both(&runtimes(true, two)), "the engine, two items");
    }

    #[tokio::test]
    async fn an_encoder_over_its_thresholds_beside_a_healthy_one_is_taken_by_classic_alone() {
        use smg_worker::identity::basic::StallReason;

        let model = "epd-second-fallback";
        let (taken, healthy) = ("ECCPUConnector", "ECOtherConnector");
        let url = |port: u16| format!("grpc://127.0.0.1:{port}");
        let stage = |engine: bool, stalled: bool| {
            let mut fleet = vec![
                (8940, WorkerType::Encode, healthy),
                (8941, WorkerType::Encode, taken),
                (8942, WorkerType::Prefill, taken),
                (8943, WorkerType::Decode, taken),
            ];
            if stalled {
                fleet.push((8944, WorkerType::Prefill, healthy));
            }
            let registry = ec_registry(model, &fleet);
            let over = registry.get_by_url(&url(8941)).expect("registered");
            registry.set_worker_overloaded(&over, true);
            if stalled {
                let held = registry.get_by_url(&url(8944)).expect("registered");
                held.set_stall(Some(StallReason::Wedged));
            }
            WorkerSelectionStage::new(
                registry,
                Arc::new(epd_policies(None, engine, false)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            )
        };
        let placed = |engine: bool, stalled: bool| {
            let (encoders, prefill, decode, _) = stage(engine, stalled)
                .select_encode_prefill_decode_workers(
                    model,
                    PlacementInputs::default(),
                    &[vec![1]],
                    one_image(false),
                    None,
                )
                .unwrap_or_else(|_| panic!("placed, engine {engine}, stalled {stalled}"));
            assert_eq!(encoders.len(), 1, "engine {engine}, stalled {stalled}");
            assert_eq!(decode.url(), url(8943), "the one decode");
            let encoder = encoders[0].worker.url().to_owned();
            (encoder, prefill.url().to_owned())
        };
        assert_eq!(placed(false, false), (url(8941), url(8942)));
        let refusal = stage(true, false)
            .admit_encode_prefill_decode_workers(
                model,
                PlacementInputs::default,
                None,
                &[vec![1]],
                one_image(false),
                || pictured(1),
            )
            .await
            .err()
            .expect("the engine steers the item to no encoder over its thresholds");
        assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            "no_available_workers"
        );
        assert_eq!(placed(false, true), (url(8941), url(8942)));
        assert_eq!(placed(true, true), (url(8940), url(8944)));
    }

    fn hints_fleet(
        model: &str,
        fleet: &[(u16, WorkerType, &str, &str, bool)],
    ) -> Arc<WorkerRegistry> {
        let registry = Arc::new(WorkerRegistry::new());
        for &(port, role, connector, pairing, word) in fleet {
            let word = if word { "true" } else { "false" };
            let mut worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                .model(ModelCard::new(model))
                .worker_type(role)
                .runtime_type(RuntimeType::Vllm)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .label("kv_connector", "NixlConnector")
                .label("pairing_protocol", pairing);
            worker = match role {
                WorkerType::Encode => worker
                    .label("supports_ec_transfer", "true")
                    .label("ec_connector", connector)
                    .label("ec_role", "ec_producer")
                    .label("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR)
                    .label("mm_media_ref_schemes", "http,https,data")
                    .label("mm_item_hints", word),
                WorkerType::Decode => worker.label("supports_vision", word),
                _ => worker
                    .label("supports_ec_transfer", "true")
                    .label("ec_connector", connector)
                    .label("ec_role", "ec_consumer"),
            };
            registry.register(Arc::new(worker.build())).unwrap();
        }
        registry
    }

    /// An image forwarded as a reference, with per-item hints or with
    /// none, for a decode that is held to no images.
    fn image_reference(hints: bool) -> EpdDemands {
        EpdDemands {
            wire: None,
            encode: MediaDemands {
                vision: true,
                hints,
                ..REFS
            },
            decode_vision: false,
            image_fanout: false,
            partition: CachePartitionDemand::default(),
        }
    }

    #[test]
    fn hinted_references_go_to_an_encoder_that_applies_hints_under_both() {
        let url = |port: u16| format!("grpc://127.0.0.1:{port}");
        let (cpu, one) = ("ECCPUConnector", "one");
        for engine in UNDER_BOTH {
            let stage = |model: &str, applies: [bool; 2]| {
                let fleet = [
                    (9560, WorkerType::Encode, cpu, one, applies[0]),
                    (9561, WorkerType::Encode, cpu, one, applies[1]),
                    (9562, WorkerType::Prefill, cpu, one, true),
                    (9563, WorkerType::Decode, cpu, one, true),
                ];
                WorkerSelectionStage::new(
                    hints_fleet(model, &fleet),
                    Arc::new(epd_policies(None, engine, false)),
                    WorkerSelectionMode::EncodePrefillDecode,
                    None,
                )
            };
            let mixed = stage("epd-hints-mixed", [false, true]);
            let encoder = |hints: bool| {
                let (encoders, prefill, ..) = mixed
                    .select_encode_prefill_decode_workers(
                        "epd-hints-mixed",
                        PlacementInputs::default(),
                        &[vec![1]],
                        image_reference(hints),
                        None,
                    )
                    .unwrap_or_else(|_| panic!("placed, engine {engine}"));
                assert_eq!(encoders.len(), 1, "engine {engine}");
                assert_eq!(prefill.url(), url(9562), "the one prefill");
                encoders[0].worker.url().to_owned()
            };
            for call in 0..4 {
                assert_eq!(encoder(true), url(9561), "engine {engine}, call {call}");
            }
            assert_eq!(encoder(false), url(9560), "engine {engine}, no hints");
            let refused = stage("epd-hints-none", [false, false])
                .select_encode_prefill_decode_workers(
                    "epd-hints-none",
                    PlacementInputs::default(),
                    &[vec![1]],
                    image_reference(true),
                    None,
                );
            assert!(
                matches!(refused, Err(EpdSelectionFailure::HintsNotApplied)),
                "engine {engine}"
            );
        }
    }

    fn doubted_pair_fleet(model: &str, other_runtime: bool) -> Arc<WorkerRegistry> {
        use smg_worker::identity::basic::StallReason;

        let url = |port: u16| format!("grpc://127.0.0.1:{port}");
        let (cpu, one, two) = ("ECCPUConnector", "one", "two");
        let fleet = [
            (9590, WorkerType::Encode, cpu, one, false),
            (9591, WorkerType::Prefill, cpu, one, true),
            (9592, WorkerType::Decode, cpu, one, false),
            (9593, WorkerType::Prefill, cpu, two, true),
            (9594, WorkerType::Decode, cpu, two, true),
        ];
        let registry = hints_fleet(model, &fleet);
        registry.set_overload_shed(true);
        if other_runtime {
            let other: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url(9595))
                    .model(ModelCard::new(model))
                    .worker_type(WorkerType::Decode)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .label("supports_vision", "true")
                    .build(),
            );
            registry.register(other).unwrap();
        }
        let doubted: &[u16] = if other_runtime {
            &[9593, 9594]
        } else {
            &[9593]
        };
        for &port in doubted {
            let worker = registry.get_by_url(&url(port)).expect("registered");
            worker.set_stall(Some(StallReason::Wedged));
        }
        registry
    }

    fn doubted_pair_stage(model: &str, engine: bool, other_runtime: bool) -> WorkerSelectionStage {
        WorkerSelectionStage::new(
            doubted_pair_fleet(model, other_runtime),
            Arc::new(epd_policies(None, engine, true)),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        )
    }

    fn image_for_a_seeing_decode() -> EpdDemands {
        EpdDemands {
            image_fanout: false,
            ..one_image(true)
        }
    }

    #[test]
    fn a_fleet_of_two_runtimes_places_an_image_on_the_doubted_pair_under_both() {
        let url = |port: u16| format!("grpc://127.0.0.1:{port}");
        let model = "epd-two-runtimes";
        for engine in UNDER_BOTH {
            let (encoders, prefill, decode, _) = doubted_pair_stage(model, engine, true)
                .select_encode_prefill_decode_workers(
                    model,
                    PlacementInputs::default(),
                    &[vec![1]],
                    image_for_a_seeing_decode(),
                    None,
                )
                .unwrap_or_else(|_| panic!("placed, engine {engine}"));
            assert_eq!(encoders.len(), 1, "engine {engine}");
            let placed = [encoders[0].worker.url(), prefill.url(), decode.url()];
            assert_eq!(placed, [url(9590), url(9593), url(9594)], "engine {engine}");
        }
    }

    #[tokio::test]
    async fn a_standing_decode_behind_a_doubted_prefill_refuses_an_image_under_both() {
        let model = "epd-doubted-prefill";
        let mut answers = Vec::new();
        for engine in UNDER_BOTH {
            let refusal = doubted_pair_stage(model, engine, false)
                .admit_encode_prefill_decode_workers(
                    model,
                    PlacementInputs::default,
                    None,
                    &[vec![1]],
                    image_for_a_seeing_decode(),
                    || pictured(1),
                )
                .await
                .err()
                .unwrap_or_else(|| panic!("refused, engine {engine}"));
            let code = error::extract_error_code_from_response(&refusal).to_owned();
            answers.push((refusal.status(), code));
        }
        assert_eq!(answers[0].0, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            answers[0], answers[1],
            "classic's answer, then the engine's"
        );
    }

    #[tokio::test]
    async fn a_decision_the_engine_refuses_at_its_second_ask_is_a_500_too() {
        let model = "epd-refused-again";
        let stage = WorkerSelectionStage::new(
            doubted_pair_fleet(model, true),
            Arc::new(policies_refusing_at_the_encoders()),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let typed = stage.select_encode_prefill_decode_workers(
            model,
            PlacementInputs::default(),
            &[vec![1]],
            image_for_a_seeing_decode(),
            None,
        );
        let Err(EpdSelectionFailure::Placement(failure)) = typed else {
            panic!("the placement's own verdict");
        };
        assert!(matches!(
            failure.verdict,
            PlacementFailure::DecisionFailed(_)
        ));
        assert!(matches!(failure.role, WorkerRole::Single));
        let refusal = stage
            .admit_encode_prefill_decode_workers(
                model,
                PlacementInputs::default,
                None,
                &[vec![1]],
                image_for_a_seeing_decode(),
                || pictured(1),
            )
            .await
            .err()
            .expect("the decision is refused");
        assert_eq!(refusal.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            placement::DECISION_FAILED_CODE
        );
        assert_eq!(retry_after(&refusal), None);
        assert!(!is_retryable_response(&refusal));
    }

    #[test]
    fn an_encoder_that_applies_no_hints_serves_no_pair_of_a_hinted_request_under_both() {
        let model = "epd-hints-two-sets";
        let url = |port: u16| format!("grpc://127.0.0.1:{port}");
        let fleet = [
            (9570, WorkerType::Encode, "ECOne", "one", true),
            (9571, WorkerType::Encode, "ECTwo", "two", false),
            (9572, WorkerType::Prefill, "ECOne", "one", true),
            (9573, WorkerType::Prefill, "ECTwo", "two", true),
            (9574, WorkerType::Decode, "", "one", false),
            (9575, WorkerType::Decode, "", "two", true),
        ];
        for engine in UNDER_BOTH {
            let stage = WorkerSelectionStage::new(
                hints_fleet(model, &fleet),
                Arc::new(epd_policies(None, engine, false)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            );
            let placed = |hints: bool, image_fanout: bool| {
                let demands = EpdDemands {
                    image_fanout,
                    ..image_reference(hints)
                };
                let (encoders, prefill, decode, _) = stage
                    .select_encode_prefill_decode_workers(
                        model,
                        PlacementInputs::default(),
                        &[vec![1], vec![2]],
                        demands,
                        None,
                    )
                    .unwrap_or_else(|_| panic!("placed, engine {engine}, hints {hints}"));
                let assignments = if image_fanout { 2 } else { 1 };
                assert_eq!(
                    encoders.len(),
                    assignments,
                    "engine {engine}, hints {hints}"
                );
                let encoder = encoders[0].worker.url().to_owned();
                assert!(
                    encoders.iter().all(|item| item.worker.url() == encoder),
                    "engine {engine}, hints {hints}"
                );
                (encoder, prefill.url().to_owned(), decode.url().to_owned())
            };
            for fanout in [false, true] {
                assert_eq!(
                    placed(true, fanout),
                    (url(9570), url(9572), url(9574)),
                    "engine {engine}, fan-out {fanout}"
                );
                assert_eq!(
                    placed(false, fanout),
                    (url(9571), url(9573), url(9575)),
                    "engine {engine}, fan-out {fanout}"
                );
            }
        }
    }

    #[tokio::test]
    async fn the_two_counts_differ_over_an_encoder_that_applies_no_hints() {
        let model = "epd-named-hints";
        let (ring, turn) = (PolicyConfig::ConsistentHashing, PolicyConfig::RoundRobin);
        let url = |port: u16| format!("grpc://127.0.0.1:{port}");
        let fleet = [
            (9580, WorkerType::Encode, "ECOne", "one", true),
            (9581, WorkerType::Encode, "ECTwo", "two", false),
            (9582, WorkerType::Prefill, "ECTwo", "two", true),
            (9583, WorkerType::Prefill, "ECOne", "one", true),
            (9584, WorkerType::Prefill, "ECOne", "one", true),
            (9585, WorkerType::Decode, "", "one", false),
            (9586, WorkerType::Decode, "", "two", true),
        ];
        let stage = |engine: bool| {
            WorkerSelectionStage::new(
                hints_fleet(model, &fleet),
                Arc::new(pair_side_policies(engine, &ring, &turn)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            )
        };
        for (engine, number, reached) in [
            (true, "2", Some(9584)),
            (true, "0", Some(9583)),
            (false, "0", Some(9583)),
            (false, "2", None),
        ] {
            let headers = naming(number);
            let inputs = PlacementInputs {
                headers: Some(&headers),
                ..PlacementInputs::default()
            };
            let Some(prefill) = reached else {
                let refusal = stage(engine)
                    .admit_encode_prefill_decode_workers(
                        model,
                        || inputs,
                        None,
                        &[vec![1]],
                        image_reference(true),
                        || pictured(1),
                    )
                    .await
                    .err()
                    .unwrap_or_else(|| panic!("number {number} was placed, engine {engine}"));
                assert_eq!(
                    refusal.status(),
                    StatusCode::SERVICE_UNAVAILABLE,
                    "engine {engine}"
                );
                assert_eq!(
                    error::extract_error_code_from_response(&refusal),
                    "no_available_workers",
                    "engine {engine}"
                );
                continue;
            };
            let (encoders, placed, decode, _) = stage(engine)
                .select_encode_prefill_decode_workers(
                    model,
                    inputs,
                    &[vec![1]],
                    image_reference(true),
                    None,
                )
                .unwrap_or_else(|_| panic!("number {number} reaches a prefill, engine {engine}"));
            assert_eq!(encoders.len(), 1, "engine {engine}");
            let named = [encoders[0].worker.url(), placed.url(), decode.url()];
            let held = [url(9580), url(prefill), url(9585)];
            assert_eq!(named, held, "engine {engine}, number {number}");
        }
    }

    #[test]
    fn a_decode_that_states_no_runtime_is_no_decode_that_takes_images_under_both() {
        let model = "epd-unstated-sight";
        let url = |at: usize| format!("grpc://127.0.0.1:{}", 9040 + at);
        let fleet = || {
            let registry = Arc::new(WorkerRegistry::new());
            let workers = [
                (WorkerType::Encode, RuntimeType::Vllm, "true"),
                (WorkerType::Prefill, RuntimeType::Vllm, "true"),
                (WorkerType::Decode, RuntimeType::Unspecified, "true"),
                (WorkerType::Decode, RuntimeType::Vllm, "false"),
            ];
            for (at, (role, runtime, sees)) in workers.into_iter().enumerate() {
                let ec_role = if role == WorkerType::Encode {
                    "ec_producer"
                } else {
                    "ec_consumer"
                };
                let worker = BasicWorkerBuilder::new(url(at))
                    .model(ModelCard::new(model))
                    .worker_type(role)
                    .runtime_type(runtime)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .label("supports_ec_transfer", "true")
                    .label("ec_connector", "ECCPUConnector")
                    .label("ec_role", ec_role)
                    .label("kv_connector", "NixlConnector")
                    .label("mm_processor", "inprocess")
                    .label("mm_media_ref_schemes", "http,https,data")
                    .label("supports_vision", sees)
                    .build();
                registry.register(Arc::new(worker)).unwrap();
            }
            registry
        };
        // One forwarded image, and a decode held to no images.
        let demand = EpdDemands {
            wire: None,
            encode: MediaDemands {
                media_refs: true,
                vision: true,
                ..MediaDemands::NONE
            },
            decode_vision: false,
            image_fanout: true,
            partition: CachePartitionDemand::default(),
        };
        for engine in UNDER_BOTH {
            let stage = WorkerSelectionStage::new(
                fleet(),
                Arc::new(epd_policies(None, engine, false)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            );
            for call in 0..4 {
                let (encoders, prefill, decode, _) = stage
                    .select_encode_prefill_decode_workers(
                        model,
                        PlacementInputs::default(),
                        &[vec![1]],
                        demand,
                        None,
                    )
                    .unwrap_or_else(|_| panic!("the EPD set is selected, engine {engine}"));
                assert_eq!(encoders.len(), 1, "engine {engine}, call {call}");
                assert_eq!(
                    (prefill.url(), decode.url()),
                    (url(1).as_str(), url(3).as_str()),
                    "engine {engine}, call {call}"
                );
            }
            if engine {
                assert_eq!(stage.policy_registry.classic_made_or_asked(), 0);
            }
        }
    }

    #[tokio::test]
    async fn an_item_waits_for_its_prefills_slot_under_both() {
        let model = "epd-waits";
        let url = |port: u16| format!("grpc://127.0.0.1:{port}");
        for engine in UNDER_BOTH {
            let registry = ec_registry(
                model,
                &[
                    (9010, WorkerType::Encode, "ECCPUConnector"),
                    (9011, WorkerType::Prefill, "ECCPUConnector"),
                    (9012, WorkerType::Decode, "ECCPUConnector"),
                ],
            );
            let prefill = registry.get_by_url(&url(9011)).expect("registered");
            let admission = Arc::new(PrefillAdmission::new(1, 1, Duration::from_secs(5)));
            let occupied = occupy(&admission, &prefill).await;
            let stage = Arc::new(WorkerSelectionStage::new(
                registry,
                Arc::new(epd_policies(None, engine, false)),
                WorkerSelectionMode::EncodePrefillDecode,
                Some(Arc::clone(&admission)),
            ));
            #[expect(
                clippy::disallowed_methods,
                reason = "test waiter task is joined before the test ends"
            )]
            let queued = tokio::spawn({
                let stage = Arc::clone(&stage);
                async move {
                    let demand = EpdDemands {
                        wire: None,
                        encode: MediaDemands {
                            vision: true,
                            ..MediaDemands::NONE
                        },
                        decode_vision: false,
                        image_fanout: true,
                        partition: CachePartitionDemand::default(),
                    };
                    let admitted = stage
                        .admit_encode_prefill_decode_workers(
                            model,
                            PlacementInputs::default,
                            None,
                            &[vec![1]],
                            demand,
                            || pictured(1),
                        )
                        .await;
                    admitted.map(|((encoders, prefill, decode, _), _ahead)| {
                        let encoders = encoders.iter().map(|placed| placed.worker.url().to_owned());
                        let encoders: Vec<String> = encoders.collect();
                        (encoders, prefill.url().to_owned(), decode.url().to_owned())
                    })
                }
            });
            wait_for_queued(&admission, 1).await;
            drop(occupied);
            let placed = queued
                .await
                .expect("the waiter joins")
                .unwrap_or_else(|_| panic!("placed when the slot frees, engine {engine}"));
            assert_eq!(
                placed,
                (vec![url(9010)], url(9011), url(9012)),
                "engine {engine}"
            );
        }
    }

    #[tokio::test]
    async fn the_stage_states_an_image_by_count_through_its_entry_point() {
        let model = "test-model";
        let fleet = |sees: &str| {
            let registry = Arc::new(WorkerRegistry::new());
            for (port, role) in [
                (9030, WorkerType::Encode),
                (9031, WorkerType::Prefill),
                (9032, WorkerType::Decode),
            ] {
                let (ec_role, vision) = if role == WorkerType::Encode {
                    ("ec_producer", sees)
                } else {
                    ("ec_consumer", "true")
                };
                let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                    .model(ModelCard::new(model))
                    .worker_type(role)
                    .runtime_type(RuntimeType::Vllm)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .label("supports_ec_transfer", "true")
                    .label("ec_connector", "ECCPUConnector")
                    .label("ec_role", ec_role)
                    .label("kv_connector", "NixlConnector")
                    .label("mm_processor", "inprocess")
                    .label("mm_media_ref_schemes", "http,https,data")
                    .label("supports_vision", vision)
                    .build();
                registry.register(Arc::new(worker)).unwrap();
            }
            registry
        };
        for (engine, forwarded) in [(false, false), (false, true), (true, false), (true, true)] {
            let staged = |sees: &str| {
                let registry = fleet(sees);
                let stage = WorkerSelectionStage::new(
                    Arc::clone(&registry),
                    Arc::new(epd_policies(None, engine, false)),
                    WorkerSelectionMode::EncodePrefillDecode,
                    None,
                );
                let mut ctx = prepared_ctx(registry, None);
                if forwarded {
                    ctx.state.multimodal_refs = Some(refs_plan(false));
                } else {
                    ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                }
                (stage, ctx)
            };
            let (stage, mut ctx) = staged("false");
            let refusal = stage
                .execute(&mut ctx)
                .await
                .expect_err("no encoder takes the image");
            let shape = format!("engine {engine}, forwarded {forwarded}");
            assert_eq!(refusal.status(), StatusCode::BAD_REQUEST, "{shape}");
            assert_eq!(
                error::extract_error_code_from_response(&refusal),
                "multimodal_not_supported",
                "{shape}"
            );
            if engine {
                assert_eq!(stage.policy_registry.classic_made_or_asked(), 0);
            }

            let (stage, mut ctx) = staged("true");
            stage
                .execute(&mut ctx)
                .await
                .expect("the encoder takes the image");
            match ctx.state.workers.as_ref().expect("a selection") {
                WorkerSelection::Disaggregated {
                    encode_assignments: Some(encoders),
                    prefill,
                    ..
                } => {
                    assert_eq!(encoders.len(), 1, "{shape}");
                    assert_eq!(encoders[0].worker.url(), "grpc://127.0.0.1:9030");
                    assert_eq!(prefill.url(), "grpc://127.0.0.1:9031");
                }
                _ => panic!("an encode selection with its item, {shape}"),
            }
        }
    }

    #[tokio::test]
    async fn an_epd_request_keeps_the_references_it_keyed_its_encoders_by() {
        let registry = Arc::new(WorkerRegistry::new());
        for (port, role) in [
            (9030, WorkerType::Encode),
            (9031, WorkerType::Prefill),
            (9032, WorkerType::Decode),
        ] {
            let ec_role = if role == WorkerType::Encode {
                "ec_producer"
            } else {
                "ec_consumer"
            };
            let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                .model(ModelCard::new("test-model"))
                .worker_type(role)
                .runtime_type(RuntimeType::Vllm)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .label("supports_ec_transfer", "true")
                .label("ec_connector", "ECCPUConnector")
                .label("ec_role", ec_role)
                .label("kv_connector", "NixlConnector")
                .label("mm_processor", "inprocess")
                .label("mm_media_ref_schemes", "http,https,data")
                .label("supports_vision", "true")
                .build();
            registry.register(Arc::new(worker)).unwrap();
        }
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(epd_policies(None, true, false)),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let image = |url: &str| llm_multimodal::MediaContentPart::ImageUrl {
            url: url.to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        };
        let plan = multimodal::MediaPlan::new([image("https://a/1.png"), image("https://a/2.png")]);
        let assembly = multimodal::assemble_media_refs(&plan).unwrap();

        let mut ctx = prepared_ctx(Arc::clone(&registry), None);
        ctx.state.multimodal_refs = Some(plan);
        stage
            .execute(&mut ctx)
            .await
            .expect("the encoder takes the references");
        let kept = ctx
            .state
            .assembled_media_refs
            .as_ref()
            .expect("selection keeps the list it keyed the encoders by");
        assert_eq!(kept.items.len(), 2);
        assert_eq!(
            prost::Message::encode_to_vec(kept),
            prost::Message::encode_to_vec(&assembly)
        );
        assert!(
            ctx.state.multimodal_refs.is_some(),
            "request building takes the plan"
        );

        let mut ctx = prepared_ctx(registry, None);
        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
        stage
            .execute(&mut ctx)
            .await
            .expect("the encoder takes the image");
        assert!(ctx.state.assembled_media_refs.is_none());
    }

    #[test]
    fn the_one_key_of_two_items_is_the_digest_of_their_lengths_and_bytes() {
        let items = [vec![0xAA, 0xBB, 0xCC], vec![0x01]];
        let written: [u8; 20] = [
            3, 0, 0, 0, 0, 0, 0, 0, 0xAA, 0xBB, 0xCC, 1, 0, 0, 0, 0, 0, 0, 0, 0x01,
        ];
        let key = one_key(&items);
        assert_eq!(key, blake3::hash(&written).as_bytes().to_vec());
        assert_eq!(
            hex_encode(&key),
            "ffa2f2ec76527ab4e4267c5a4d1b87b3b36211fb10fec625782a6dfeca2c68c7"
        );
        let turned = [items[1].clone(), items[0].clone()];
        assert_ne!(one_key(&turned), key);
    }

    #[test]
    fn a_caller_that_states_no_request_states_an_image_an_item() {
        use smg_grand_central::{
            document::{AppliedSpec, PolicySpec},
            engine::{Candidate, Constraints, Filter, RequestFacts},
            stages::StageRegistry,
        };

        use crate::{
            config::types::RoutingKeyOverrideConfig, routers::common::placement::tests::engine_on,
        };

        #[derive(Debug)]
        struct CountsImages(Arc<AtomicUsize>);

        impl Filter for CountsImages {
            fn name(&self) -> &'static str {
                "counts-images"
            }

            fn keep(&self, facts: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
                let images = usize::from(facts.media.images);
                self.0.store(images, Ordering::Relaxed);
                true
            }
        }

        let read = Arc::new(AtomicUsize::new(usize::MAX));
        let mut stages = StageRegistry::builtin();
        let held = Arc::clone(&read);
        let build = move || -> Box<dyn Filter> { Box::new(CountsImages(Arc::clone(&held))) };
        let added = stages.filter("counts-images", build);
        assert!(added.is_ok(), "the name is free");
        let document = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
        let mut document = document.expect("the three sides' presets");
        document.generation = 1;
        let encode = document.profiles.get_mut("encode");
        let encode = encode.expect("the encode side's profile");
        encode.filter.push("counts-images".into());
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        engine_on(&policies, spec.expect("the stages hold the filter"));

        let model = "epd-counted";
        let registry = ec_registry(
            model,
            &[
                (9050, WorkerType::Encode, "ECCPUConnector"),
                (9051, WorkerType::Prefill, "ECCPUConnector"),
                (9052, WorkerType::Decode, "ECCPUConnector"),
            ],
        );
        let stage = WorkerSelectionStage::new(
            registry,
            Arc::new(policies),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let items = [vec![1], vec![2], vec![3], vec![4]];
        for (vision, images) in [(true, 4), (false, 0)] {
            read.store(usize::MAX, Ordering::Relaxed);
            let demand = EpdDemands {
                wire: None,
                encode: MediaDemands {
                    vision,
                    ..MediaDemands::NONE
                },
                decode_vision: false,
                image_fanout: true,
                partition: CachePartitionDemand::default(),
            };
            let placed = stage.select_encode_prefill_decode_workers(
                model,
                PlacementInputs::default(),
                &items,
                demand,
                None,
            );
            assert!(placed.is_ok(), "the engine places the items");
            assert_eq!(read.load(Ordering::Relaxed), images, "vision {vision}");
        }
    }

    #[tokio::test]
    async fn a_traced_encode_request_records_the_decode_booked_with_its_prefill() {
        use smg_grand_central::document::{AppliedSpec, DecodePick};

        use crate::{
            config::{
                types::{RoutingKeyOverrideConfig, RoutingMode},
                RouterConfig,
            },
            observability::cache_trace,
            routers::common::placement::tests::engine_on,
        };

        let model = "epd-traced";
        let config = RouterConfig {
            mode: RoutingMode::EncodePrefillDecode {
                encode_urls: vec![],
                prefill_urls: vec![],
                decode_urls: vec![],
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            },
            policy: PolicyConfig::RoundRobin,
            connection_mode: ConnectionMode::Grpc,
            ..RouterConfig::default()
        };
        let mut document = config
            .unreported()
            .policy_document()
            .expect("the settings' document");
        document.plans.pd_pair.decode = DecodePick::AfterPrefill;
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        let spec = AppliedSpec::validate(&document);
        engine_on(&policies, spec.expect("a valid document"));
        let registry = ec_registry(
            model,
            &[
                (9040, WorkerType::Encode, "ECCPUConnector"),
                (9041, WorkerType::Prefill, "ECCPUConnector"),
                (9042, WorkerType::Decode, "ECCPUConnector"),
            ],
        );
        let stage = WorkerSelectionStage::new(
            registry,
            Arc::new(policies),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let (prefill, decode) = ("grpc://127.0.0.1:9041", "grpc://127.0.0.1:9042");
        for (items, expected) in [
            (vec![vec![1]], vec![prefill, decode]),
            (vec![], vec![prefill]),
        ] {
            let carries = !items.is_empty();
            let demand = EpdDemands {
                wire: None,
                encode: MediaDemands {
                    vision: carries,
                    ..MediaDemands::NONE
                },
                decode_vision: carries,
                image_fanout: carries,
                partition: CachePartitionDemand::default(),
            };
            let rows = cache_trace::scope(true, async {
                let placed = stage.select_encode_prefill_decode_workers(
                    model,
                    PlacementInputs::default(),
                    &items,
                    demand,
                    None,
                );
                assert!(placed.is_ok(), "the engine places the request");
                cache_trace::captured_selections()
            })
            .await;
            let picked = rows.iter().map(|row| row["worker"].as_str());
            let picked: Vec<&str> = picked.map(Option::unwrap_or_default).collect();
            assert_eq!(picked, expected, "{} item(s)", items.len());
        }
    }

    #[tokio::test]
    async fn the_encode_mode_states_the_requests_budget_to_the_engine() {
        use crate::{
            config::types::RoutingKeyOverrideConfig,
            routers::common::placement::tests::hearing_pairs_on,
        };

        let registry = ec_registry(
            "test-model",
            &[
                (8940, WorkerType::Encode, "ECCPUConnector"),
                (8941, WorkerType::Prefill, "ECCPUConnector"),
                (8942, WorkerType::Decode, "ECCPUConnector"),
            ],
        );
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        let heard = hearing_pairs_on(&policies, false);
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(policies),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let body = serde_json::json!({
            "model": "test-model",
            "text": "Hello",
            "sampling_params": {"max_new_tokens": 64}
        });
        let mut ctx = prepared_ctx_of(registry, None, body);
        stage
            .execute(&mut ctx)
            .await
            .expect("the engine places the pair");
        assert_eq!(
            heard.lock().expect("the stage heard")[..2],
            ["limit 64", "issued"]
        );
    }

    #[tokio::test]
    async fn an_encode_request_is_placed_by_the_binding_its_size_or_its_header_names() {
        use smg_grand_central::document::PolicySpec;

        use crate::{
            config::{
                types::{RoutingKeyOverrideConfig, RoutingMode},
                RouterConfig,
            },
            observability::cache_trace,
            routers::common::placement::tests::engine_on,
        };

        let sides = |prefill: &str| {
            let profiles =
                format!(r#"{{"encode":"items","prefill":"{prefill}","decode":"later"}}"#);
            format!(r#""plan":"epd","profile":{profiles}"#)
        };
        let turns = r#"{"filter":["healthy"],"pick":"round-robin"}"#;
        let document = |first: &str| -> PolicySpec {
            let text = format!(
                r#"{{"apiVersion":"smg.policy/v1","view":{{"headers":["x-tier"]}},
                    "profiles":{{"gold":{turns},"items":{turns},"later":{turns},
                                 "long":{turns},"short":{turns}}},
                    "bindings":[
                      {{"match":{{{first}}},{long}}},
                      {{"match":{{"header":{{"name":"x-tier","values":["gold"]}}}},{gold}}},
                      {{{rest}}}]}}"#,
                long = sides("long"),
                gold = sides("gold"),
                rest = sides("short"),
            );
            serde_json::from_str(&text).expect("the spec parses")
        };
        let config = RouterConfig {
            mode: RoutingMode::EncodePrefillDecode {
                encode_urls: vec![],
                prefill_urls: vec![],
                decode_urls: vec![],
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            },
            policy: PolicyConfig::RoundRobin,
            connection_mode: ConnectionMode::Grpc,
            ..RouterConfig::default()
        };
        let stages = config.stage_table(None);
        let by_size = document(r#""prompt_tokens":{"min":8}"#);
        let spec = config.hosted_policy(&by_size, &stages);
        let spec = spec.expect("the gateway's check takes the epd plan beside a match");
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        engine_on(&policies, spec);
        let registry = ec_registry(
            "test-model",
            &[
                (9060, WorkerType::Encode, "ECCPUConnector"),
                (9061, WorkerType::Prefill, "ECCPUConnector"),
                (9062, WorkerType::Decode, "ECCPUConnector"),
            ],
        );
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(policies),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        for (tokens, tier, prefill) in [
            (8, None, "long"),
            (8, Some("gold"), "long"),
            (7, Some("gold"), "gold"),
            (7, Some("bronze"), "short"),
            (7, None, "short"),
        ] {
            for pictured in [true, false] {
                let mut ctx = prepared_ctx(Arc::clone(&registry), None);
                ctx.state.preparation = Some(PreparationOutput::Generate {
                    original_text: None,
                    token_ids: vec![7; tokens],
                });
                if let Some(tier) = tier {
                    let mut headers = HeaderMap::new();
                    headers.insert("x-tier", tier.parse().expect("a header value"));
                    ctx.input.headers = Some(headers);
                }
                if pictured {
                    ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                }
                let rows = cache_trace::scope(true, async {
                    let placed = stage.execute(&mut ctx).await;
                    assert!(placed.is_ok(), "the engine places the request");
                    cache_trace::captured_selections()
                })
                .await;
                let shape = format!("{tokens} token ids, {tier:?}, an image {pictured}");
                let first = rows.first().expect("the prefill's row");
                assert_eq!(first["policy"].as_str(), Some(prefill), "{shape}");
                assert_eq!(
                    first["worker"].as_str(),
                    Some("grpc://127.0.0.1:9061"),
                    "{shape}"
                );
                let encoders = match ctx.state.workers.as_ref().expect("a selection") {
                    WorkerSelection::Disaggregated {
                        encode_assignments: Some(encoders),
                        ..
                    } => encoders.len(),
                    WorkerSelection::Disaggregated { .. } => 0,
                    WorkerSelection::Single { .. } => panic!("a pair, {shape}"),
                };
                assert_eq!(encoders, usize::from(pictured), "{shape}");
            }
        }
    }

    #[tokio::test]
    async fn an_encode_request_is_placed_by_its_bindings_canary_by_a_header() {
        use smg_grand_central::document::PolicySpec;

        use crate::{
            config::{
                types::{RoutingKeyOverrideConfig, RoutingMode},
                RouterConfig,
            },
            observability::cache_trace,
            routers::common::placement::tests::engine_on,
        };

        let turns = r#"{"filter":["healthy"],"pick":"round-robin"}"#;
        let document = |by: &str| -> PolicySpec {
            let canary = format!(r#"{{"profile":{{"prefill":"next","decode":"after"}},{by}}}"#);
            let text = format!(
                r#"{{"apiVersion":"smg.policy/v1","view":{{"headers":["x-canary"]}},
                    "profiles":{{"after":{turns},"items":{turns},"later":{turns},
                                 "live":{turns},"next":{turns}}},
                    "bindings":[{{"plan":"epd","canary":{canary},
                      "profile":{{"encode":"items","prefill":"live","decode":"later"}}}}]}}"#
            );
            serde_json::from_str(&text).expect("the spec parses")
        };
        let config = RouterConfig {
            mode: RoutingMode::EncodePrefillDecode {
                encode_urls: vec![],
                prefill_urls: vec![],
                decode_urls: vec![],
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            },
            policy: PolicyConfig::RoundRobin,
            connection_mode: ConnectionMode::Grpc,
            ..RouterConfig::default()
        };
        let stages = config.stage_table(None);
        let by_header = document(r#""header":{"name":"x-canary","values":["on"]}"#);
        let spec = config.hosted_policy(&by_header, &stages);
        let spec = spec.expect("the gateway's check takes a canary under the epd plan");
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        engine_on(&policies, spec);
        let registry = ec_registry(
            "test-model",
            &[
                (9070, WorkerType::Encode, "ECCPUConnector"),
                (9071, WorkerType::Prefill, "ECCPUConnector"),
                (9072, WorkerType::Decode, "ECCPUConnector"),
            ],
        );
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(policies),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        for (carried, labels) in [
            (Some("on"), ["next", "after"]),
            (Some("off"), ["live", "later"]),
            (None, ["live", "later"]),
        ] {
            for pictured in [true, false] {
                let mut ctx = prepared_ctx(Arc::clone(&registry), None);
                if let Some(carried) = carried {
                    let mut headers = HeaderMap::new();
                    headers.insert("x-canary", carried.parse().expect("a header value"));
                    ctx.input.headers = Some(headers);
                }
                if pictured {
                    ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                }
                let rows = cache_trace::scope(true, async {
                    let placed = stage.execute(&mut ctx).await;
                    assert!(placed.is_ok(), "the engine places the request");
                    cache_trace::captured_selections()
                })
                .await;
                let shape = format!("{carried:?}, an image {pictured}");
                let traced = rows.iter().filter_map(|row| row["policy"].as_str());
                let traced: Vec<&str> = traced.collect();
                assert_eq!(traced, labels, "{shape}");
            }
        }
    }

    #[tokio::test]
    async fn a_grpc_request_states_its_bodys_size_under_a_limit_of_tokens_alone() {
        use crate::routers::common::{
            place_request::callers::limiting_tokens_on, placement::tests::hearing_pairs_on,
            rate_limit_cell::RateLimitCell,
        };

        let registry = Arc::new(WorkerRegistry::new());
        register_pd_workers(&registry, "test-model", 1);
        let mode = WorkerSelectionMode::PrefillDecode;
        let stage = stage_without_engine(Arc::clone(&registry), mode);
        let _heard = hearing_pairs_on(&stage.policy_registry, false);
        let mut sizes = Vec::new();
        for (limited, charged) in [(false, true), (true, true), (true, false)] {
            if limited {
                limiting_tokens_on(&stage.policy_registry);
            }
            let mut ctx = prepared_ctx(Arc::clone(&registry), None);
            ctx.input.rate_limit_cell = charged.then(|| Arc::new(RateLimitCell::new()));
            stage
                .execute(&mut ctx)
                .await
                .expect("the engine places the pair");
            let decode = ctx.state.workers.as_ref().and_then(WorkerSelection::decode);
            sizes.push(decode.expect("a pair").stated().body_tokens);
        }
        assert_eq!(sizes, [0, 3, 0]);
    }

    #[tokio::test]
    async fn a_retried_encode_mode_request_states_its_budget_again() {
        use crate::{
            config::types::RoutingKeyOverrideConfig,
            routers::common::placement::tests::hearing_pairs_on,
        };

        let registry = ec_registry(
            "test-model",
            &[
                (8943, WorkerType::Encode, "ECCPUConnector"),
                (8944, WorkerType::Prefill, "ECCPUConnector"),
                (8945, WorkerType::Decode, "ECCPUConnector"),
            ],
        );
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        let heard = hearing_pairs_on(&policies, false);
        let said = || heard.lock().expect("the stage heard").clone();
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(policies),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let body = serde_json::json!({
            "model": "test-model",
            "text": "Hello",
            "sampling_params": {"max_new_tokens": 64}
        });
        let mut first = prepared_ctx_of(registry, None, body);
        stage
            .execute(&mut first)
            .await
            .expect("the engine places the pair");
        assert_eq!(said()[..2], ["limit 64", "issued"]);

        let mut ctx = dispatch_ctx("test-model", grpc_wire(RuntimeType::Vllm));
        ctx.routing = first.state.routing_snapshot.take().expect("a snapshot");
        assert_eq!(ctx.routing.context_requirements.output_tokens(), None);
        ctx.workers = first.state.workers.take();
        for _ in 0..2 {
            let before = said().len();
            stage
                .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                .await
                .expect("the engine places the pair again");
            assert_eq!(said()[before..before + 2], ["limit 64", "issued"]);
        }
    }

    #[test]
    fn the_encode_stage_reads_the_hash_ring_for_a_policy_that_walks_it_alone() {
        for engine in UNDER_BOTH {
            reads_the_ring_for_a_policy_that_walks_it(engine);
        }
    }

    fn reads_the_ring_for_a_policy_that_walks_it(engine: bool) {
        let fills_the_ring = |encode: &PolicyConfig| {
            let model = "epd-ring";
            let registry = ec_registry(
                model,
                &[
                    (8920, WorkerType::Encode, "ECCPUConnector"),
                    (8921, WorkerType::Encode, "ECCPUConnector"),
                    (8922, WorkerType::Prefill, "ECCPUConnector"),
                    (8923, WorkerType::Decode, "ECCPUConnector"),
                ],
            );
            let policies = epd_policies(Some(encode.clone()), engine, false);
            let stage = WorkerSelectionStage::new(
                Arc::clone(&registry),
                Arc::new(policies),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            );
            let (encoders, ..) = stage
                .select_encode_prefill_decode_workers(
                    model,
                    PlacementInputs::default(),
                    &[vec![1], vec![2]],
                    EpdDemands {
                        wire: None,
                        encode: MediaDemands {
                            media_refs: false,
                            vision: true,
                            pipeline: PipelinePin::Any,
                            refs_stripped_decode: false,
                            hints: false,
                            detail: false,
                        },
                        decode_vision: false,
                        image_fanout: true,
                        partition: CachePartitionDemand::default(),
                    },
                    None,
                )
                .unwrap_or_else(|_| panic!("the EPD set is selected"));
            assert_eq!(encoders.len(), 2);
            registry.get_routing_snapshot(model).hash_ring_is_filled()
        };

        assert!(
            !fills_the_ring(&PolicyConfig::RoundRobin),
            "the encode policy walks no ring"
        );
        assert!(
            fills_the_ring(&PolicyConfig::ConsistentHashing),
            "the encode policy walks the ring"
        );
    }

    #[tokio::test]
    async fn prepared_epd_filters_encoder_contract_before_pair_selection() {
        use crate::{
            routers::grpc::common::stages::encode::test_capability,
            server::health::prepared_pipeline_ready,
        };

        let registry = Arc::new(WorkerRegistry::new());
        for (port, role, backend) in [
            (8960, WorkerType::Encode, "mooncake"),
            (8961, WorkerType::Prefill, "zmq_to_scheduler"),
            (8962, WorkerType::Prefill, "mooncake"),
            (8963, WorkerType::Decode, "mooncake"),
        ] {
            let mut capability = test_capability(role, 2);
            capability.embedding_backend = backend.into();
            registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                        .model(ModelCard::new("served-name"))
                        .worker_type(role)
                        .runtime_type(RuntimeType::Sglang)
                        .connection_mode(ConnectionMode::Grpc)
                        .health_config(no_health_check())
                        .label("supports_vision", "true")
                        .label(
                            "sglang_prepared",
                            serde_json::to_string(&capability).unwrap(),
                        )
                        .label("sglang_prepared_key", "same-pd-contract")
                        .label(
                            "mm_processor",
                            if role == WorkerType::Encode {
                                "smg"
                            } else {
                                ""
                            },
                        )
                        .label("mm_media_ref_schemes", "http,https,data")
                        .build(),
                ))
                .unwrap();
        }
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(epd_policies(None, true, false)),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        for _ in 0..4 {
            let (encoders, prefill, _, _) = stage
                .select_encode_prefill_decode_workers(
                    "served-name",
                    PlacementInputs::default(),
                    &[vec![1]],
                    EpdDemands {
                        wire: None,
                        encode: MediaDemands {
                            media_refs: false,
                            vision: true,
                            pipeline: PipelinePin::Any,
                            refs_stripped_decode: false,
                            hints: false,
                            detail: false,
                        },
                        decode_vision: false,
                        image_fanout: false,
                        partition: CachePartitionDemand::default(),
                    },
                    None,
                )
                .unwrap_or_else(|_| panic!("compatible native pipeline is available"));
            assert_eq!(prefill.url(), "grpc://127.0.0.1:8962");
            assert_eq!(encoders[0].worker.url(), "grpc://127.0.0.1:8960");
        }
        for (url, accepted) in [
            ("https://example.test/image.png", true),
            ("file:///image.png", false),
        ] {
            let mut ctx = prepared_ctx(Arc::clone(&registry), None);
            ctx.input.model_id = "served-name".into();
            ctx.state.multimodal_refs = Some(multimodal::MediaPlan::new([
                llm_multimodal::MediaContentPart::ImageUrl {
                    url: url.to_string().into(),
                    detail: None,
                    max_long_side_pixel: None,
                    uuid: None,
                },
            ]));
            let result = stage.execute(&mut ctx).await;
            if accepted {
                result.expect("prepared-input EPD must accept supported media references");
                assert_eq!(
                    ctx.state.workers.as_ref().unwrap().encode_handoff(),
                    Some(EncodeHandoff::PreparedInput)
                );
            } else {
                assert_eq!(
                    result
                        .expect_err("E scheme validation remains enforced")
                        .status(),
                    StatusCode::BAD_REQUEST
                );
            }
        }
        let workers = registry.get_all();
        assert!(prepared_pipeline_ready(&workers, Default::default(), false));
        let mismatched: Vec<_> = workers
            .into_iter()
            .filter(|w| !w.url().ends_with(":8962"))
            .collect();
        assert!(!prepared_pipeline_ready(
            &mismatched,
            Default::default(),
            false
        ));
    }

    #[tokio::test]
    async fn a_prepared_input_request_is_placed_by_the_digests_of_its_plan() {
        use crate::routers::grpc::common::stages::encode::{
            plan_prepared_input, test_capability, test_components,
        };

        let registry = Arc::new(WorkerRegistry::new());
        for (port, role) in [
            (8964, WorkerType::Encode),
            (8965, WorkerType::Encode),
            (8966, WorkerType::Encode),
            (8967, WorkerType::Encode),
            (8968, WorkerType::Prefill),
            (8969, WorkerType::Decode),
        ] {
            let mut capability = test_capability(role, 2);
            capability.embedding_backend = "mooncake".into();
            registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                        .model(ModelCard::new("served-name"))
                        .worker_type(role)
                        .runtime_type(RuntimeType::Sglang)
                        .connection_mode(ConnectionMode::Grpc)
                        .health_config(no_health_check())
                        .label("supports_vision", "true")
                        .label(
                            "sglang_prepared",
                            serde_json::to_string(&capability).unwrap(),
                        )
                        .label("sglang_prepared_key", "same-pd-contract")
                        .label(
                            "mm_processor",
                            if role == WorkerType::Encode {
                                "smg"
                            } else {
                                ""
                            },
                        )
                        .label("mm_media_ref_schemes", "http,https,data")
                        .build(),
                ))
                .unwrap();
        }
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(epd_policies(
                Some(PolicyConfig::ConsistentHashing),
                true,
                false,
            )),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let urls = |encoders: &[EncodeWorkerAssignment]| -> Vec<String> {
            encoders
                .iter()
                .map(|assignment| assignment.worker.url().to_owned())
                .collect()
        };
        let mut placed = Vec::new();
        for image in 0..8 {
            let url = format!("https://example.test/{image}.png");
            let request = serde_json::from_value(serde_json::json!({
                "model": "served-name",
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": url}}]
                }]
            }))
            .unwrap();
            let chat = RequestContext::for_chat(
                Arc::new(request),
                None,
                "served-name".into(),
                test_components(),
            );
            let plan = plan_prepared_input(&chat)
                .unwrap()
                .expect("an image request has a prepared-input plan");
            let digests = plan.hashes().to_vec();
            let (keyed, ..) = stage
                .select_encode_prefill_decode_workers(
                    "served-name",
                    PlacementInputs::default(),
                    &digests,
                    EpdDemands {
                        wire: None,
                        encode: MediaDemands {
                            media_refs: false,
                            vision: true,
                            pipeline: PipelinePin::Any,
                            refs_stripped_decode: false,
                            hints: false,
                            detail: false,
                        },
                        decode_vision: false,
                        image_fanout: false,
                        partition: CachePartitionDemand::default(),
                    },
                    None,
                )
                .unwrap_or_else(|_| panic!("the prepared pipeline is selected"));

            let mut ctx = prepared_ctx(Arc::clone(&registry), None);
            ctx.input.model_id = "served-name".into();
            ctx.state.multimodal_refs = Some(multimodal::MediaPlan::new([
                llm_multimodal::MediaContentPart::ImageUrl {
                    url: url.into(),
                    detail: None,
                    max_long_side_pixel: None,
                    uuid: None,
                },
            ]));
            ctx.state.encode_outputs = Some(EncodeOutputs::PreparedInput(Box::new(plan)));
            stage
                .execute(&mut ctx)
                .await
                .expect("the prepared-input request is placed");
            let Some(WorkerSelection::Disaggregated {
                encode_assignments: Some(executed),
                ..
            }) = ctx.state.workers.as_ref()
            else {
                panic!("image {image}: the request is placed on encoders");
            };
            assert_eq!(urls(executed), urls(&keyed), "image {image}");
            placed.extend(urls(executed));
        }
        placed.sort();
        placed.dedup();
        assert!(placed.len() > 1, "{placed:?}");
    }

    #[test]
    fn a_generations_encode_columns_follow_each_workers_end_of_the_handoff() {
        let model = "epd-columns";
        let registry = WorkerRegistry::new();
        for (port, role, runtime, ec_role, connector) in [
            (
                8980,
                WorkerType::Encode,
                RuntimeType::Vllm,
                "ec_producer",
                "c1",
            ),
            (
                8981,
                WorkerType::Encode,
                RuntimeType::Vllm,
                "ec_producer",
                "c2",
            ),
            (
                8982,
                WorkerType::Encode,
                RuntimeType::Vllm,
                "ec_consumer",
                "c1",
            ),
            (8983, WorkerType::Encode, RuntimeType::TokenSpeed, "", ""),
            (8984, WorkerType::Encode, RuntimeType::Sglang, "", ""),
            (
                8985,
                WorkerType::Prefill,
                RuntimeType::Vllm,
                "ec_consumer",
                "c2",
            ),
            (
                8986,
                WorkerType::Prefill,
                RuntimeType::Vllm,
                "ec_both",
                "c1",
            ),
            (
                8987,
                WorkerType::Prefill,
                RuntimeType::Vllm,
                "ec_consumer",
                "",
            ),
            (8988, WorkerType::Prefill, RuntimeType::TokenSpeed, "", ""),
            (8989, WorkerType::Prefill, RuntimeType::Sglang, "", ""),
        ] {
            let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                .model(ModelCard::new(model))
                .worker_type(role)
                .runtime_type(runtime)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .label("supports_ec_transfer", "true")
                .label("ec_role", ec_role)
                .label("ec_connector", connector)
                .label("mm_processor", "inprocess")
                .build();
            registry.register(Arc::new(worker)).unwrap();
        }
        let snapshot = registry.get_routing_snapshot(model);
        let columns = snapshot.encode_columns(false, false, encode_offer);
        let at = |pool: RoutingPool, port: u16| {
            let url = format!("grpc://127.0.0.1:{port}");
            let mut listed = snapshot.pool(pool).iter();
            listed
                .position(|worker| worker.url() == url)
                .expect("a worker of the pool")
        };
        let encoder = |port: u16| columns.facts[at(RoutingPool::GrpcEncode, port)];
        let prefill = |port: u16| columns.prefill_classes[at(RoutingPool::GrpcPrefill, port)];
        assert_eq!(columns.facts.len(), 5);
        assert_eq!(columns.prefill_classes.len(), 5);
        assert!(columns.pushes);
        assert!(columns.prepared_input);
        let pushes = |form: store::EncodeHandoff| form == store::EncodeHandoff::Push;

        let (first, second) = (encoder(8980), encoder(8981));
        assert!(first.class != 0 && second.class != 0 && first.class != second.class);
        assert_eq!((prefill(8986), prefill(8985)), (first.class, second.class));
        assert!(pushes(first.handoff) && first.references && pushes(second.handoff));
        let no_role = encoder(8982);
        let pushing = pushes(no_role.handoff);
        assert_eq!((no_role.class, pushing, prefill(8987)), (0, true, 0));
        let meets = encoder(8983);
        assert!(meets.class != 0 && meets.class != first.class && meets.class != second.class);
        assert_eq!(prefill(8988), meets.class);
        assert!(!pushes(meets.handoff) && !meets.references);
        assert_eq!((encoder(8984).class, prefill(8989)), (0, 0));

        let asked_once =
            |_: &dyn Worker| -> store::EncodeOffer { panic!("the rule is asked once for a set") };
        let again = snapshot.encode_columns(false, false, asked_once);
        assert!(std::ptr::eq(columns, again));

        let hinted = snapshot.encode_columns(true, false, |worker| {
            media_ref_encode_offer(worker, true, false)
        });
        assert!(!std::ptr::eq(columns, hinted));
        assert_eq!(hinted.facts.len(), 5);
        assert!(hinted.facts.iter().all(|of| *of == Default::default()));
        assert_eq!(hinted.prefill_classes[..], [0; 5]);
        assert!(!hinted.pushes);
        assert!(!hinted.prepared_input);
        let hinted_again = snapshot.encode_columns(true, false, asked_once);
        assert!(std::ptr::eq(hinted, hinted_again));

        let detailed = snapshot.encode_columns(false, true, |worker| {
            media_ref_encode_offer(worker, false, true)
        });
        assert!(!std::ptr::eq(columns, detailed));
        assert!(!std::ptr::eq(hinted, detailed));
        assert_eq!(detailed.facts.len(), 5);
        for port in [8980, 8981, 8982, 8983] {
            assert_eq!(
                detailed.facts[at(RoutingPool::GrpcEncode, port)],
                Default::default(),
                "encoder {port} without mm_item_detail states default facts"
            );
        }
        let sglang_detailed = detailed.facts[at(RoutingPool::GrpcEncode, 8984)];
        assert_eq!(sglang_detailed.handoff, store::EncodeHandoff::PreparedInput);
        assert_eq!(sglang_detailed.class, 0);
        assert_eq!(detailed.prefill_classes[..], [0; 5]);
        assert!(!detailed.pushes);
        assert!(detailed.prepared_input);
        let detailed_again = snapshot.encode_columns(false, true, asked_once);
        assert!(std::ptr::eq(detailed, detailed_again));

        let hinted_and_detailed = snapshot.encode_columns(true, true, |worker| {
            media_ref_encode_offer(worker, true, true)
        });
        assert!(!std::ptr::eq(columns, hinted_and_detailed));
        assert!(!std::ptr::eq(hinted, hinted_and_detailed));
        assert!(!std::ptr::eq(detailed, hinted_and_detailed));
        assert_eq!(hinted_and_detailed.facts.len(), 5);
        assert!(hinted_and_detailed
            .facts
            .iter()
            .all(|of| *of == Default::default()));
        assert_eq!(hinted_and_detailed.prefill_classes[..], [0; 5]);
        assert!(!hinted_and_detailed.pushes);
        assert!(!hinted_and_detailed.prepared_input);
        let hinted_and_detailed_again = snapshot.encode_columns(true, true, asked_once);
        assert!(std::ptr::eq(hinted_and_detailed, hinted_and_detailed_again));
    }

    fn encoders_of(
        fleet: &[(u16, WorkerType, &str)],
        encode: &PolicyConfig,
        engine: bool,
        items: &[Vec<u8>],
        image_fanout: bool,
        state: &dyn Fn(u16) -> (bool, usize),
    ) -> Vec<String> {
        let model = "epd-held";
        let registry = ec_registry(model, fleet);
        for &(port, ..) in fleet {
            let worker = registry
                .get_by_url(&format!("grpc://127.0.0.1:{port}"))
                .expect("registered");
            let (ready, load) = state(port);
            if !ready {
                worker.set_status(openai_protocol::worker::WorkerStatus::NotReady);
            }
            for _ in 0..load {
                worker.increment_load();
            }
        }
        let stage = WorkerSelectionStage::new(
            registry,
            Arc::new(epd_policies(Some(encode.clone()), engine, false)),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let demand = EpdDemands {
            wire: None,
            encode: MediaDemands {
                vision: true,
                ..MediaDemands::NONE
            },
            decode_vision: false,
            image_fanout,
            partition: CachePartitionDemand::default(),
        };
        let (encoders, ..) = stage
            .select_encode_prefill_decode_workers(
                model,
                PlacementInputs::default(),
                items,
                demand,
                None,
            )
            .unwrap_or_else(|_| panic!("the EPD set is selected"));
        for (at, assignment) in encoders.iter().enumerate() {
            assert_eq!(assignment.item_index, at, "the items' order");
        }
        let url = |assignment: &EncodeWorkerAssignment| assignment.worker.url().to_owned();
        encoders.iter().map(url).collect()
    }

    #[test]
    fn an_item_keeps_its_encoder_under_consistent_hashing_and_the_engine() {
        let fleet = [
            (8950, WorkerType::Encode, "ECCPUConnector"),
            (8951, WorkerType::Encode, "ECCPUConnector"),
            (8952, WorkerType::Encode, "ECCPUConnector"),
            (8953, WorkerType::Encode, "ECCPUConnector"),
            (8954, WorkerType::Prefill, "ECCPUConnector"),
            (8955, WorkerType::Decode, "ECCPUConnector"),
        ];
        let items: Vec<Vec<u8>> = (0u8..24)
            .map(|item| blake3::hash(&[item]).as_bytes().to_vec())
            .collect();
        let ring = PolicyConfig::ConsistentHashing;
        for image_fanout in [true, false] {
            let mut owners = Vec::new();
            for down in [None, Some(8950), Some(8952)] {
                let state = |port: u16| (Some(port) != down, 0);
                let placed =
                    |engine: bool| encoders_of(&fleet, &ring, engine, &items, image_fanout, &state);
                let (classic, engine) = (placed(false), placed(true));
                assert_eq!(classic, engine, "fan-out {image_fanout}, down {down:?}");
                let keys = if image_fanout { items.len() } else { 1 };
                assert_eq!(classic.len(), keys);
                owners.extend(classic);
            }
            owners.sort();
            owners.dedup();
            assert!(!image_fanout || owners.len() > 2, "{owners:?}");
        }
    }

    #[tokio::test]
    async fn an_item_takes_the_less_loaded_encoder_and_the_first_under_both() {
        let fleet = [
            (8956, WorkerType::Encode, "ECCPUConnector"),
            (8957, WorkerType::Encode, "ECCPUConnector"),
            (8958, WorkerType::Prefill, "ECCPUConnector"),
            (8959, WorkerType::Decode, "ECCPUConnector"),
        ];
        let of = |text: &str| -> PolicyConfig {
            serde_json::from_str(text).expect("the policy's configuration")
        };
        let url = |port: u16| format!("grpc://127.0.0.1:{port}");
        let items = [vec![1], vec![2], vec![3]];
        let by_load = [
            of(r#"{"type":"power_of_two","load_metric":"least_requests"}"#),
            of(r#"{"type":"least_load"}"#),
            PolicyConfig::cache_aware(0.3, 64, 1.5, 120, 67_108_864),
        ];
        for policy in &by_load {
            for busy in [8956, 8957] {
                let state = |port: u16| (true, if port == busy { 3 } else { 0 });
                for engine in UNDER_BOTH {
                    let placed = encoders_of(&fleet, policy, engine, &items, true, &state);
                    let idle = url(8956 + 8957 - busy);
                    let name = policy.name();
                    assert_eq!(
                        placed,
                        vec![idle; 3],
                        "{name}, engine {engine}, busy {busy}"
                    );
                }
            }
        }
        let first = of(r#"{"type":"passthrough"}"#);
        for (down, port) in [(None, 8956), (Some(8956), 8957)] {
            let state = |port: u16| (Some(port) != down, 0);
            for engine in UNDER_BOTH {
                let placed = encoders_of(&fleet, &first, engine, &items, true, &state);
                assert_eq!(placed, vec![url(port); 3], "engine {engine}, down {down:?}");
            }
        }
    }

    /// Random is unseeded: one encoder of two takes none of 32 items in 2 runs of 2^32, and the
    /// case then fails by chance.
    #[test]
    fn an_items_encoder_is_a_ready_one_under_round_robin_and_random_under_both() {
        let fleet = [
            (8964, WorkerType::Encode, "ECCPUConnector"),
            (8965, WorkerType::Encode, "ECCPUConnector"),
            (8966, WorkerType::Prefill, "ECCPUConnector"),
            (8967, WorkerType::Decode, "ECCPUConnector"),
        ];
        let url = |port: u16| format!("grpc://127.0.0.1:{port}");
        let items: Vec<Vec<u8>> = (0u8..32).map(|item| vec![item]).collect();
        for policy in [PolicyConfig::RoundRobin, PolicyConfig::Random] {
            for engine in UNDER_BOTH {
                let name = policy.name();
                let placed = encoders_of(&fleet, &policy, engine, &items, true, &|_| (true, 0));
                assert_eq!(placed.len(), items.len(), "{name}, engine {engine}");
                for port in [8964, 8965] {
                    let taken = placed.iter().filter(|placed| **placed == url(port)).count();
                    assert!(taken > 0, "{name}, engine {engine}: {port} takes an item");
                    if matches!(policy, PolicyConfig::RoundRobin) {
                        assert_eq!(taken, items.len() / 2, "{name}, engine {engine}");
                    }
                }
                let state = |port: u16| (port != 8964, 0);
                let placed = encoders_of(&fleet, &policy, engine, &items, true, &state);
                assert_eq!(placed, vec![url(8965); 32], "{name}, engine {engine}");
            }
        }
    }

    #[tokio::test]
    async fn encoders_all_over_their_thresholds_are_shed_alike_and_take_an_item_under_both() {
        let model = "epd-saturated";
        let demand = one_image(false);
        let mut shed_answers = Vec::new();
        let mut taken = [Vec::new(), Vec::new()];
        for (shed, engine) in [(true, false), (true, true), (false, false), (false, true)] {
            let registry = ec_registry(
                model,
                &[
                    (8960, WorkerType::Encode, "ECCPUConnector"),
                    (8961, WorkerType::Encode, "ECCPUConnector"),
                    (8962, WorkerType::Prefill, "ECCPUConnector"),
                    (8963, WorkerType::Decode, "ECCPUConnector"),
                ],
            );
            registry.set_overload_shed(shed);
            for port in [8960, 8961] {
                let encoder = registry
                    .get_by_url(&format!("grpc://127.0.0.1:{port}"))
                    .expect("registered");
                registry.set_worker_overloaded(&encoder, true);
            }
            let stage = WorkerSelectionStage::new(
                registry,
                Arc::new(epd_policies(None, engine, shed)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            );
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let _guard = metrics::set_default_local_recorder(&recorder);
            for item in 0u8..8 {
                let admitted = stage
                    .admit_encode_prefill_decode_workers(
                        model,
                        PlacementInputs::default,
                        None,
                        &[vec![item]],
                        demand,
                        || pictured(1),
                    )
                    .await;
                if engine {
                    assert_eq!(stage.policy_registry.classic_made_or_asked(), 0);
                }
                let refusal = match admitted {
                    Ok(((encoders, prefill, decode, _), _ahead)) => {
                        assert!(!shed, "placed: shed={shed}, engine={engine}");
                        assert_eq!(encoders.len(), 1, "one of the two over their thresholds");
                        assert_eq!(
                            (prefill.url(), decode.url()),
                            ("grpc://127.0.0.1:8962", "grpc://127.0.0.1:8963")
                        );
                        taken[usize::from(engine)].push(encoders[0].worker.url().to_owned());
                        continue;
                    }
                    Err(refusal) => refusal,
                };
                assert!(shed, "both place it where nothing sheds: engine={engine}");
                let answer = (
                    refusal.status(),
                    error::extract_error_code_from_response(&refusal).to_string(),
                    retry_after(&refusal).map(str::to_owned),
                );
                assert_eq!(answer.0, StatusCode::SERVICE_UNAVAILABLE, "engine={engine}");
                assert_eq!(
                    answer.1, "worker_overload_protection_shed",
                    "engine={engine}"
                );
                assert!(answer.2.is_some(), "a retry hint under the shed");
                if item == 0 {
                    shed_answers.push(answer);
                }
            }
            let count = overload_fallbacks(&recorder.handle().render());
            assert_eq!(count, if shed { 0 } else { 8 }, "engine={engine}");
        }
        assert_eq!(shed_answers.len(), 2);
        assert_eq!(shed_answers[0], shed_answers[1], "one answer under shed");
        let [classic, engine] = taken;
        assert_eq!(classic.len(), 8, "the classic lines place each item");
        assert_eq!(classic, engine, "each item on one encoder under both");
    }

    #[tokio::test]
    async fn a_side_of_the_pair_with_nobody_answers_alike_under_both() {
        let model = "epd-no-pair";
        let demand = EpdDemands {
            wire: None,
            encode: MediaDemands {
                vision: true,
                ..MediaDemands::NONE
            },
            decode_vision: false,
            image_fanout: true,
            partition: CachePartitionDemand::default(),
        };
        let whole = [
            (8990, WorkerType::Encode, "ECCPUConnector"),
            (8991, WorkerType::Prefill, "ECCPUConnector"),
            (8992, WorkerType::Decode, "ECCPUConnector"),
        ];
        for (name, registered, down) in [
            ("a prefill side not ready", 3, Some(8991)),
            ("a decode side not ready", 3, Some(8992)),
            ("no decode", 2, None),
        ] {
            let fleet = &whole[..registered];
            let mut answers = Vec::new();
            for engine in UNDER_BOTH {
                let registry = ec_registry(model, fleet);
                if let Some(port) = down {
                    registry
                        .get_by_url(&format!("grpc://127.0.0.1:{port}"))
                        .expect("registered")
                        .set_status(openai_protocol::worker::WorkerStatus::NotReady);
                }
                let stage = WorkerSelectionStage::new(
                    registry,
                    Arc::new(epd_policies(None, engine, false)),
                    WorkerSelectionMode::EncodePrefillDecode,
                    None,
                );
                let refusal = stage
                    .admit_encode_prefill_decode_workers(
                        model,
                        PlacementInputs::default,
                        None,
                        &[vec![1]],
                        demand,
                        || pictured(1),
                    )
                    .await
                    .err()
                    .expect("nobody takes the request");
                if engine {
                    assert_eq!(stage.policy_registry.classic_made_or_asked(), 0, "{name}");
                }
                answers.push((
                    refusal.status(),
                    error::extract_error_code_from_response(&refusal).to_string(),
                    retry_after(&refusal).map(str::to_owned),
                ));
            }
            assert_eq!(answers[0].0, StatusCode::SERVICE_UNAVAILABLE, "{name}");
            assert_eq!(answers[0], answers[1], "one answer for {name}");
        }
    }

    #[test]
    fn a_pinned_references_request_takes_an_encoder_of_its_pipeline_under_both() {
        let model = "epd-pinned";
        let fleet = |processors: &[&str]| {
            let registry = Arc::new(WorkerRegistry::new());
            let roles = [WorkerType::Prefill, WorkerType::Decode];
            let encoders = processors.iter().map(|name| (WorkerType::Encode, *name));
            let pair = roles.into_iter().map(|role| (role, "inprocess"));
            for (at, (role, processor)) in encoders.chain(pair).enumerate() {
                let ec_role = if role == WorkerType::Encode {
                    "ec_producer"
                } else {
                    "ec_consumer"
                };
                let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", 8970 + at))
                    .model(ModelCard::new(model))
                    .worker_type(role)
                    .runtime_type(RuntimeType::Vllm)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .label("supports_ec_transfer", "true")
                    .label("ec_connector", "ECCPUConnector")
                    .label("ec_role", ec_role)
                    .label("kv_connector", "NixlConnector")
                    .label("mm_processor", processor)
                    .label("mm_media_ref_schemes", "http,https,data")
                    .build();
                registry.register(Arc::new(worker)).unwrap();
            }
            registry
        };
        let own = multimodal::GATEWAY_PIPELINE_PROCESSOR;
        let pick = |processors: &[&str], pin: PipelinePin, engine: bool| {
            let stage = WorkerSelectionStage::new(
                fleet(processors),
                Arc::new(epd_policies(None, engine, false)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            );
            let demand = EpdDemands {
                wire: None,
                encode: MediaDemands {
                    media_refs: true,
                    vision: true,
                    pipeline: pin,
                    refs_stripped_decode: false,
                    hints: false,
                    detail: false,
                },
                decode_vision: false,
                image_fanout: false,
                partition: CachePartitionDemand::default(),
            };
            stage
                .select_encode_prefill_decode_workers(
                    model,
                    PlacementInputs::default(),
                    &[vec![1], vec![2]],
                    demand,
                    None,
                )
                .map(|(encoders, ..)| {
                    assert_eq!(encoders.len(), 1, "a pushing fleet places the items as one");
                    encoders[0].worker.url().to_owned()
                })
        };
        for engine in UNDER_BOTH {
            for (pin, port) in [(PipelinePin::Only, 8970), (PipelinePin::Never, 8971)] {
                let placed = pick(&[own, "inprocess"], pin, engine);
                let placed = placed.unwrap_or_else(|_| panic!("an encoder on the pin's side"));
                assert_eq!(
                    placed,
                    format!("grpc://127.0.0.1:{port}"),
                    "engine {engine}"
                );
            }
            assert!(matches!(
                pick(&["inprocess"], PipelinePin::Only, engine),
                Err(EpdSelectionFailure::EncodeNotSupported)
            ));
            assert!(matches!(
                pick(&[own], PipelinePin::Never, engine),
                Err(EpdSelectionFailure::EncodeNotSupported)
            ));
        }
    }

    #[test]
    fn prepared_input_fans_out_when_lightly_loaded_and_collapses_under_saturation() {
        use smg_worker::identity::basic::WorkerLoadGuard;

        let make = |url: &str| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Encode)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .health_config(no_health_check())
                    .build(),
            )
        };
        let encoders = vec![
            make("grpc://enc-0:30000"),
            make("grpc://enc-1:30000"),
            make("grpc://enc-2:30000"),
            make("grpc://enc-3:30000"),
        ];
        let ring = Arc::new(HashRing::new(encoders.iter().map(|w| w.url())));
        let policy = crate::policies::ConsistentHashingPolicy::new();

        let h0 = vec![0xAA; 32];
        let h1 = vec![0xAA; 32];
        let turn1 = assign_encode_workers(
            &encoders,
            std::slice::from_ref(&h0),
            "test-model",
            &policy,
            Some(Arc::clone(&ring)),
            false,
            true,
        )
        .unwrap();
        let two_items = assign_prepared_encode_workers(
            &encoders,
            &[h0.clone(), h1.clone()],
            "test-model",
            &policy,
            Some(Arc::clone(&ring)),
            false,
        )
        .unwrap();
        assert_eq!(two_items.len(), 2);
        assert_eq!(two_items[0].worker.url(), turn1[0].worker.url());
        assert_ne!(two_items[0].worker.url(), two_items[1].worker.url());

        let four_hashes = vec![vec![1; 32], vec![2; 32], vec![3; 32], vec![4; 32]];
        let four_items = assign_prepared_encode_workers(
            &encoders,
            &four_hashes,
            "test-model",
            &policy,
            Some(Arc::clone(&ring)),
            false,
        )
        .unwrap();
        assert_eq!(four_items.len(), 4);
        let unique_urls: std::collections::HashSet<&str> =
            four_items.iter().map(|a| a.worker.url()).collect();
        assert_eq!(unique_urls.len(), 4);

        let max_load = FANOUT_MAX_ENCODER_LOAD;
        let _sat_guards: Vec<_> = encoders
            .iter()
            .flat_map(|w| (0..max_load).map(|_| WorkerLoadGuard::with_key(Arc::clone(w), None)))
            .collect();
        let saturated = assign_prepared_encode_workers(
            &encoders,
            &four_hashes,
            "test-model",
            &policy,
            Some(Arc::clone(&ring)),
            false,
        )
        .unwrap();
        assert_eq!(saturated.len(), 1);

        let home_url = turn1[0].worker.url().to_string();
        let home_worker = encoders
            .iter()
            .find(|w| w.url() == home_url)
            .cloned()
            .unwrap();
        let _home_guards: Vec<_> = (0..4)
            .map(|_| WorkerLoadGuard::with_key(Arc::clone(&home_worker), None))
            .collect();
        let unbounded = assign_encode_workers(
            &encoders,
            std::slice::from_ref(&h0),
            "test-model",
            &policy,
            Some(Arc::clone(&ring)),
            false,
            false,
        )
        .unwrap();
        assert_eq!(unbounded[0].worker.url(), home_url);

        let capped_full: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://enc-cap-full:30000")
                .worker_type(WorkerType::Encode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .label("max_running_requests", "1")
                .health_config(no_health_check())
                .build(),
        );
        let capped_idle: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://enc-cap-idle:30000")
                .worker_type(WorkerType::Encode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .label("max_running_requests", "4")
                .health_config(no_health_check())
                .build(),
        );
        let _full_guard = WorkerLoadGuard::with_key(Arc::clone(&capped_full), None);
        let capped_pool = vec![Arc::clone(&capped_full), Arc::clone(&capped_idle)];
        let capped_ring = Arc::new(HashRing::new(capped_pool.iter().map(|w| w.url())));
        let capped_pick = assign_prepared_encode_workers(
            &capped_pool,
            &[h0.clone(), h1.clone()],
            "test-model",
            &policy,
            Some(Arc::clone(&capped_ring)),
            false,
        )
        .unwrap();
        assert_eq!(capped_pick.len(), 1);
        assert_eq!(capped_pick[0].worker.url(), capped_idle.url());

        let healthy_enc = make("grpc://enc-healthy:30000");
        let unhealthy_enc = make("grpc://enc-unhealthy:30000");
        unhealthy_enc.set_status(openai_protocol::worker::WorkerStatus::NotReady);
        let mixed_pool = vec![Arc::clone(&healthy_enc), Arc::clone(&unhealthy_enc)];
        let mixed_ring = Arc::new(HashRing::new(mixed_pool.iter().map(|w| w.url())));
        let fallback_pick = assign_prepared_encode_workers(
            &mixed_pool,
            &[h0.clone(), h1.clone()],
            "test-model",
            &policy,
            Some(mixed_ring),
            false,
        )
        .unwrap();
        assert_eq!(fallback_pick.len(), 1);
        assert_eq!(fallback_pick[0].worker.url(), healthy_enc.url());
    }

    #[test]
    fn a_policy_with_no_bound_of_its_own_places_encode_items_by_its_plain_pick() {
        #[derive(Debug)]
        struct LastWorker;

        impl LoadBalancingPolicy for LastWorker {
            fn select_worker(
                &self,
                workers: &[Arc<dyn Worker>],
                _info: &SelectWorkerInfo,
            ) -> Option<usize> {
                workers.len().checked_sub(1)
            }

            fn name(&self) -> &'static str {
                "last_worker"
            }

            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }

        let make = |url: &str| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Encode)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            )
        };
        let encoders = vec![
            make("grpc://enc-0:30000"),
            make("grpc://enc-1:30000"),
            make("grpc://enc-2:30000"),
        ];
        let hashes = vec![vec![1; 32], vec![2; 32]];

        let per_item = assign_encode_workers(
            &encoders,
            &hashes,
            "test-model",
            &LastWorker,
            None,
            false,
            true,
        )
        .unwrap();
        let picked: Vec<&str> = per_item.iter().map(|a| a.worker.url()).collect();
        assert_eq!(picked, ["grpc://enc-2:30000", "grpc://enc-2:30000"]);

        let fan_out = assign_prepared_encode_workers(
            &encoders,
            &hashes,
            "test-model",
            &LastWorker,
            None,
            false,
        )
        .unwrap();
        let picked: Vec<&str> = fan_out.iter().map(|a| a.worker.url()).collect();
        assert_eq!(picked, ["grpc://enc-2:30000", "grpc://enc-1:30000"]);
    }

    #[test]
    fn epd_filters_capabilities_and_pairs_before_encoding() {
        for engine in UNDER_BOTH {
            filters_capabilities_and_pairs_before_encoding(engine);
        }
    }

    fn filters_capabilities_and_pairs_before_encoding(engine: bool) {
        for media_refs in [true, false] {
            let registry = Arc::new(WorkerRegistry::new());
            let model = "epd-model";
            for (port, role, runtime, ec, connector) in [
                (8800, WorkerType::Encode, RuntimeType::TokenSpeed, false, ""),
                (
                    8801,
                    WorkerType::Prefill,
                    RuntimeType::TokenSpeed,
                    false,
                    "",
                ),
                (8802, WorkerType::Decode, RuntimeType::TokenSpeed, false, ""),
                (8803, WorkerType::Encode, RuntimeType::Vllm, true, ""),
                (
                    8804,
                    WorkerType::Prefill,
                    RuntimeType::Vllm,
                    false,
                    "NixlConnector",
                ),
                (
                    8805,
                    WorkerType::Prefill,
                    RuntimeType::Vllm,
                    true,
                    "MooncakeConnector",
                ),
                (
                    8806,
                    WorkerType::Decode,
                    RuntimeType::Vllm,
                    false,
                    "NixlConnector",
                ),
                (
                    8807,
                    WorkerType::Decode,
                    RuntimeType::Vllm,
                    false,
                    "MooncakeConnector",
                ),
            ] {
                if !media_refs && runtime == RuntimeType::TokenSpeed {
                    continue;
                }
                let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                    .model(ModelCard::new(model))
                    .worker_type(role)
                    .runtime_type(runtime)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .label("supports_ec_transfer", ec.to_string())
                    .label("ec_connector", if ec { "ECCPUConnector" } else { "" })
                    .label(
                        "ec_role",
                        if role == WorkerType::Encode {
                            "ec_producer"
                        } else {
                            "ec_consumer"
                        },
                    )
                    .label("kv_connector", connector)
                    .label(
                        "mm_processor",
                        if media_refs && role == WorkerType::Encode {
                            "inprocess"
                        } else {
                            ""
                        },
                    )
                    .label("mm_media_ref_schemes", "http,https,data")
                    .build();
                registry.register(Arc::new(worker)).unwrap();
            }
            let stage = WorkerSelectionStage::new(
                registry,
                Arc::new(epd_policies(None, engine, false)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            );
            for image_fanout in [false, true] {
                let (encoders, prefill, decode, runtime) = stage
                    .select_encode_prefill_decode_workers(
                        model,
                        PlacementInputs {
                            candidate_filter: Some(ACCEPTS_MEDIA_REFS),
                            ..Default::default()
                        },
                        &[vec![1], vec![2]],
                        EpdDemands {
                            wire: None,
                            encode: MediaDemands {
                                media_refs,
                                vision: true,
                                pipeline: PipelinePin::Any,
                                refs_stripped_decode: false,
                                hints: false,
                                detail: false,
                            },
                            decode_vision: true,
                            image_fanout,
                            partition: CachePartitionDemand::default(),
                        },
                        None,
                    )
                    .unwrap_or_else(|_| panic!("eligible EPD set must be selected"));
                assert_eq!(runtime, RuntimeType::Vllm);
                assert_eq!(encoders.len(), if image_fanout { 2 } else { 1 });
                assert_eq!(prefill.url(), "grpc://127.0.0.1:8805");
                assert_eq!(decode.url(), "grpc://127.0.0.1:8807");
                for assignment in &encoders {
                    let encoder = assignment.worker.as_ref();
                    assert_eq!(
                        encoder.metadata().spec.runtime_type,
                        runtime,
                        "an assigned encoder shares the pair's runtime: {}",
                        encoder.url()
                    );
                    if PdProtocol::encode_handoff(runtime) == Some(EncodeHandoff::Push) {
                        assert!(
                            ec_pair(encoder, prefill.as_ref()),
                            "an assigned encoder pairs with the prefill: {}",
                            encoder.url()
                        );
                    }
                }
            }
            let encoder = stage
                .worker_registry
                .get_by_url("grpc://127.0.0.1:8803")
                .unwrap();
            encoder.set_status(openai_protocol::worker::WorkerStatus::NotReady);
            let pick = || {
                stage.select_encode_prefill_decode_workers(
                    model,
                    PlacementInputs {
                        candidate_filter: Some(ACCEPTS_MEDIA_REFS),
                        ..Default::default()
                    },
                    &[vec![1]],
                    EpdDemands {
                        wire: None,
                        encode: MediaDemands {
                            media_refs,
                            vision: true,
                            pipeline: PipelinePin::Any,
                            refs_stripped_decode: false,
                            hints: false,
                            detail: false,
                        },
                        decode_vision: true,
                        image_fanout: false,
                        partition: CachePartitionDemand::default(),
                    },
                    None,
                )
            };
            assert!(matches!(pick(), Err(EpdSelectionFailure::Unavailable)));
            encoder.set_status(openai_protocol::worker::WorkerStatus::Ready);
            for port in [8800, 8801, 8802, 8804, 8807] {
                stage
                    .worker_registry
                    .remove_by_url(&format!("grpc://127.0.0.1:{port}"));
            }
            let failure = pick().err().expect("the remaining P/D cannot pair");
            let EpdSelectionFailure::Placement(failure) = failure else {
                panic!("pair verdict must be preserved")
            };
            let response = stage.pair_failure(model, *failure);
            assert_eq!(
                error::extract_error_code_from_response(&response),
                "no_compatible_pd_pair"
            );
        }
    }

    #[test]
    fn epd_refuses_and_prefers_by_the_vision_pair_over_the_three_demand_words() {
        const PLAIN: &str = "grpc://127.0.0.1:8832";
        const SEEING: &str = "grpc://127.0.0.1:8834";
        let model = "epd-vision-pair";
        let fleet = |decodes: &[(u16, bool)]| {
            let registry = Arc::new(WorkerRegistry::new());
            let ec = "ECCPUConnector";
            let mut workers = vec![
                (8830, WorkerType::Encode, ec, "ec_producer", true),
                (8831, WorkerType::Prefill, ec, "ec_consumer", true),
            ];
            workers.extend(
                decodes
                    .iter()
                    .map(|&(port, vision)| (port, WorkerType::Decode, "", "", vision)),
            );
            for (port, role, connector, ec_role, vision) in workers {
                registry
                    .register(Arc::new(
                        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                            .model(ModelCard::new(model))
                            .worker_type(role)
                            .runtime_type(RuntimeType::Vllm)
                            .connection_mode(ConnectionMode::Grpc)
                            .health_config(no_health_check())
                            .label("supports_ec_transfer", "true")
                            .label("mm_processor", "inprocess")
                            .label("mm_media_ref_schemes", "http,https,data")
                            .label("ec_connector", connector)
                            .label("ec_role", ec_role)
                            .label("supports_vision", vision.to_string())
                            .label("kv_connector", "NixlConnector")
                            .build(),
                    ))
                    .unwrap();
            }
            WorkerSelectionStage::new(
                registry,
                Arc::new(epd_policies(None, true, false)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            )
        };
        let decode_of = |stage: &WorkerSelectionStage, words: [bool; 3]| {
            let [decode_vision, media_refs, vision] = words;
            stage
                .select_encode_prefill_decode_workers(
                    model,
                    PlacementInputs::default(),
                    &[vec![1]],
                    EpdDemands {
                        wire: None,
                        encode: MediaDemands {
                            media_refs,
                            vision,
                            ..MediaDemands::NONE
                        },
                        decode_vision,
                        image_fanout: false,
                        partition: CachePartitionDemand::default(),
                    },
                    None,
                )
                .map(|(_, _, decode, _)| decode.url().to_string())
        };
        let no_vision_decode = fleet(&[(8832, false)]);
        let one_vision_decode = fleet(&[(8832, false), (8833, false), (8834, true)]);
        for words in [
            [false, false, false],
            [false, false, true],
            [false, true, false],
            [false, true, true],
            [true, false, false],
            [true, false, true],
            [true, true, false],
            [true, true, true],
        ] {
            let [decode_vision, media_refs, vision] = words;
            let row = format!("decode_vision={decode_vision} refs={media_refs} vision={vision}");

            let alone = decode_of(&no_vision_decode, words);
            if decode_vision {
                assert!(
                    matches!(alone, Err(EpdSelectionFailure::DecodeVisionUnsupported)),
                    "{row}"
                );
            } else {
                assert!(alone.is_ok_and(|decode| decode == PLAIN), "{row}");
            }

            let placed: Vec<Option<String>> = (0..6)
                .map(|_| decode_of(&one_vision_decode, words).ok())
                .collect();
            let seeing = placed
                .iter()
                .filter(|decode| decode.as_deref() == Some(SEEING))
                .count();
            if decode_vision || (media_refs && vision) {
                assert_eq!(seeing, placed.len(), "{row}: {placed:?}");
            } else {
                assert!(placed.iter().all(Option::is_some), "{row}: {placed:?}");
                assert!(seeing < placed.len(), "{row}: {placed:?}");
            }
        }
    }

    #[test]
    fn epd_enforces_ec_roles_connectors_and_media_demands() {
        for engine in UNDER_BOTH {
            enforces_ec_roles_connectors_and_media_demands(engine);
        }
    }

    fn enforces_ec_roles_connectors_and_media_demands(engine: bool) {
        for runtime in [RuntimeType::Vllm, RuntimeType::TokenSpeed] {
            for (
                e_connector,
                p_connector,
                e_role,
                p_role,
                e_vision,
                d_vision,
                needs_vision,
                grids,
                allowed,
            ) in [
                (
                    "ECCPUConnector",
                    "ECCPUConnector",
                    "ec_producer",
                    "ec_consumer",
                    true,
                    true,
                    true,
                    true,
                    true,
                ),
                (
                    "ECCPUConnector",
                    "ECMooncakeConnector",
                    "ec_producer",
                    "ec_consumer",
                    true,
                    true,
                    true,
                    true,
                    false,
                ),
                (
                    "ECCPUConnector",
                    "ECCPUConnector",
                    "ec_consumer",
                    "ec_consumer",
                    true,
                    true,
                    true,
                    true,
                    false,
                ),
                (
                    "ECCPUConnector",
                    "ECCPUConnector",
                    "ec_producer",
                    "ec_producer",
                    true,
                    true,
                    true,
                    true,
                    false,
                ),
                (
                    "ECCPUConnector",
                    "ECCPUConnector",
                    "ec_both",
                    "ec_both",
                    true,
                    true,
                    true,
                    true,
                    true,
                ),
                (
                    "",
                    "",
                    "ec_producer",
                    "ec_consumer",
                    true,
                    true,
                    true,
                    true,
                    false,
                ),
                (
                    "ECCPUConnector",
                    "ECCPUConnector",
                    "ec_producer",
                    "ec_consumer",
                    false,
                    true,
                    true,
                    false,
                    false,
                ),
                (
                    "ECCPUConnector",
                    "ECCPUConnector",
                    "ec_producer",
                    "ec_consumer",
                    false,
                    false,
                    false,
                    false,
                    true,
                ),
                (
                    "ECCPUConnector",
                    "ECCPUConnector",
                    "ec_producer",
                    "ec_consumer",
                    true,
                    false,
                    true,
                    true,
                    false,
                ),
                (
                    "ECCPUConnector",
                    "ECCPUConnector",
                    "ec_producer",
                    "ec_consumer",
                    true,
                    false,
                    true,
                    false,
                    true,
                ),
            ] {
                let registry = Arc::new(WorkerRegistry::new());
                let model = "epd-capabilities";
                for (port, role, connector, ec_role, vision) in [
                    (8810, WorkerType::Encode, e_connector, e_role, e_vision),
                    (8811, WorkerType::Prefill, p_connector, p_role, true),
                    (8812, WorkerType::Decode, "", "", d_vision),
                ] {
                    registry
                        .register(Arc::new(
                            BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                                .model(ModelCard::new(model))
                                .worker_type(role)
                                .runtime_type(runtime)
                                .connection_mode(ConnectionMode::Grpc)
                                .health_config(no_health_check())
                                .label("supports_ec_transfer", "true")
                                .label("mm_processor", "inprocess")
                                .label("mm_media_ref_schemes", "http,https,data")
                                .label("ec_connector", connector)
                                .label("ec_role", ec_role)
                                .label("supports_vision", vision.to_string())
                                .label("kv_connector", "NixlConnector")
                                .build(),
                        ))
                        .unwrap();
                }
                let stage = WorkerSelectionStage::new(
                    registry,
                    Arc::new(epd_policies(None, engine, false)),
                    WorkerSelectionMode::EncodePrefillDecode,
                    None,
                );
                let result = stage.select_encode_prefill_decode_workers(
                    model,
                    PlacementInputs::default(),
                    &[vec![1]],
                    EpdDemands {
                        wire: None,
                        encode: MediaDemands {
                            media_refs: false,
                            vision: needs_vision,
                            pipeline: PipelinePin::Any,
                            refs_stripped_decode: false,
                            hints: false,
                            detail: false,
                        },
                        decode_vision: grids,
                        image_fanout: false,
                        partition: CachePartitionDemand::default(),
                    },
                    None,
                );
                let allowed = if runtime == RuntimeType::Vllm {
                    allowed
                } else {
                    !needs_vision || e_vision
                };
                assert_eq!(result.is_ok(), allowed, "{e_connector}/{p_connector} {e_role}/{p_role} E vision={e_vision} D vision={d_vision} demand={needs_vision}/{grids}");
                if runtime == RuntimeType::Vllm && !allowed && e_vision {
                    assert!(matches!(
                        result,
                        Err(EpdSelectionFailure::EcIncompatible
                            | EpdSelectionFailure::DecodeVisionUnsupported)
                    ));
                }
                if runtime == RuntimeType::Vllm && needs_vision && !e_vision {
                    assert!(matches!(
                        result,
                        Err(EpdSelectionFailure::EncodeVisionUnsupported)
                    ));
                    stage
                        .worker_registry
                        .get_by_url("grpc://127.0.0.1:8810")
                        .unwrap()
                        .set_status(openai_protocol::worker::WorkerStatus::NotReady);
                    assert!(matches!(
                        stage.select_encode_prefill_decode_workers(
                            model,
                            PlacementInputs::default(),
                            &[vec![1]],
                            EpdDemands {
                                wire: None,
                                encode: MediaDemands {
                                    media_refs: false,
                                    vision: true,
                                    pipeline: PipelinePin::Any,
                                    refs_stripped_decode: false,
                                    hints: false,
                                    detail: false,
                                },
                                decode_vision: grids,
                                image_fanout: false,
                                partition: CachePartitionDemand::default(),
                            },
                            None
                        ),
                        Err(EpdSelectionFailure::EncodeVisionUnsupported)
                    ));
                }
                if runtime == RuntimeType::Vllm && allowed && !d_vision {
                    let refs = EpdDemands {
                        wire: None,
                        encode: MediaDemands {
                            media_refs: true,
                            vision: needs_vision,
                            pipeline: PipelinePin::Any,
                            refs_stripped_decode: false,
                            hints: false,
                            detail: false,
                        },
                        decode_vision: false,
                        image_fanout: false,
                        partition: CachePartitionDemand::default(),
                    };
                    assert!(
                        stage
                            .select_encode_prefill_decode_workers(
                                model,
                                PlacementInputs::default(),
                                &[vec![1]],
                                refs,
                                None
                            )
                            .is_ok(),
                        "unresolved refs may use a stripped decode request when no vision D exists"
                    );
                }
            }
        }
    }

    fn vllm_grpc_worker(
        url: &str,
        model_id: &str,
        worker_type: WorkerType,
        advertise_refs: bool,
    ) -> Arc<dyn Worker> {
        let mut builder = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model_id))
            .worker_type(worker_type)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check());
        if advertise_refs {
            builder = builder
                .label("mm_processor", "inprocess")
                .label("mm_media_ref_schemes", "http,https,data");
        }
        Arc::new(builder.build())
    }

    #[test]
    fn media_refs_selection_filters_to_advertising_workers() {
        let model_id = "test-model-media-refs";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let plain_url = "grpc://127.0.0.1:8700";
        let capable_url = "grpc://127.0.0.1:8701";
        for (url, advertise) in [(plain_url, false), (capable_url, true)] {
            worker_registry
                .register(vllm_grpc_worker(
                    url,
                    model_id,
                    WorkerType::Regular,
                    advertise,
                ))
                .unwrap();
        }
        let policy_registry = Arc::new(placing("round_robin"));
        let stage = WorkerSelectionStage::new(
            Arc::clone(&worker_registry),
            Arc::clone(&policy_registry),
            WorkerSelectionMode::Regular,
            None,
        );

        for _ in 0..4 {
            let worker = stage
                .select_single_worker(
                    model_id,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some(ACCEPTS_MEDIA_REFS),
                )
                .expect("advertising worker is selectable");
            assert_eq!(worker.url(), capable_url);
        }

        let wire = WireConstraint {
            requires_media_refs: true,
            ..grpc_wire(RuntimeType::Vllm)
        };
        let worker = stage
            .select_single_worker(model_id, None, None, None, None, None, Some(wire), None)
            .expect("retry re-selection stays on advertising workers");
        assert_eq!(worker.url(), capable_url);

        let mut seen = HashMap::new();
        for _ in 0..4 {
            let worker = stage
                .select_single_worker(model_id, None, None, None, None, None, None, None)
                .expect("any worker without refs");
            *seen.entry(worker.url().to_string()).or_insert(0) += 1;
        }
        assert_eq!(seen.len(), 2, "without refs both workers are eligible");
    }

    #[test]
    fn media_refs_selection_sheds_when_no_worker_advertises() {
        let model_id = "test-model-media-refs-none";
        let worker_registry = Arc::new(WorkerRegistry::new());
        worker_registry
            .register(vllm_grpc_worker(
                "grpc://127.0.0.1:8710",
                model_id,
                WorkerType::Regular,
                false,
            ))
            .unwrap();
        let policy_registry = Arc::new(placing("round_robin"));
        let stage = WorkerSelectionStage::new(
            Arc::clone(&worker_registry),
            Arc::clone(&policy_registry),
            WorkerSelectionMode::Regular,
            None,
        );

        assert!(stage
            .select_single_worker(
                model_id,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(ACCEPTS_MEDIA_REFS),
            )
            .is_none());
        let response = stage.selection_failure(model_id, &[WorkerType::Regular], None, REFS);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "no_media_ref_capable_worker"
        );
        assert!(
            !is_retryable_response(&response),
            "capability cannot change inside a retry window"
        );
        let wire = WireConstraint {
            requires_media_refs: true,
            ..grpc_wire(RuntimeType::Vllm)
        };
        assert!(stage
            .select_single_worker(model_id, None, None, None, None, None, Some(wire), None)
            .is_none());
        let response = stage.selection_failure(model_id, &[WorkerType::Regular], Some(wire), TEXT);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "no_media_ref_capable_worker"
        );

        let response = stage.selection_failure("no-such-model", &[WorkerType::Regular], None, REFS);
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    const TEXT: MediaDemands = MediaDemands::NONE;
    const REFS: MediaDemands = MediaDemands {
        media_refs: true,
        vision: false,
        pipeline: PipelinePin::Any,
        refs_stripped_decode: false,
        hints: false,
        detail: false,
    };
    const VISION: MediaDemands = MediaDemands {
        media_refs: false,
        vision: true,
        pipeline: PipelinePin::Any,
        refs_stripped_decode: false,
        hints: false,
        detail: false,
    };
    const PIPELINE_REFS: MediaDemands = MediaDemands {
        media_refs: true,
        vision: false,
        pipeline: PipelinePin::Only,
        refs_stripped_decode: false,
        hints: false,
        detail: false,
    };
    const AUDIO_REFS: MediaDemands = MediaDemands {
        media_refs: true,
        vision: false,
        pipeline: PipelinePin::Never,
        refs_stripped_decode: false,
        hints: false,
        detail: false,
    };

    fn regular_worker(url: &str, model_id: &str, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
        labeled_worker(url, model_id, WorkerType::Regular, labels)
    }

    fn urls_seen(stage: &WorkerSelectionStage, model_id: &str, media: MediaDemands) -> Vec<String> {
        let accepts = |worker: &dyn Worker| media.accepts(worker);
        let filter: Option<CandidateFilter<'_>> = media.any().then_some(&accepts);
        let mut seen = HashMap::new();
        for _ in 0..6 {
            let worker = stage
                .select_single_worker(model_id, None, None, None, None, None, None, filter)
                .expect("a worker is selectable");
            *seen.entry(worker.url().to_string()).or_insert(0) += 1;
        }
        let mut urls: Vec<String> = seen.into_keys().collect();
        urls.sort();
        urls
    }

    #[test]
    fn pinned_references_select_only_pipeline_workers() {
        let model_id = "test-model-pipeline-pinned";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let pipeline = [
            ("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR),
            ("mm_media_ref_schemes", "http,https,data"),
        ];
        let engine = [
            ("mm_processor", "inprocess"),
            ("mm_media_ref_schemes", "http,https,data"),
        ];
        for (url, labels) in [
            ("grpc://127.0.0.1:8770", &pipeline[..]),
            ("grpc://127.0.0.1:8771", &engine[..]),
            ("grpc://127.0.0.1:8772", UNLABELED),
        ] {
            worker_registry
                .register(regular_worker(url, model_id, labels))
                .unwrap();
        }
        let stage = regular_stage(Arc::clone(&worker_registry));

        assert_eq!(
            urls_seen(&stage, model_id, PIPELINE_REFS),
            ["grpc://127.0.0.1:8770"],
            "a pinned family goes to the pipeline worker only"
        );
        assert_eq!(
            urls_seen(&stage, model_id, REFS),
            ["grpc://127.0.0.1:8770", "grpc://127.0.0.1:8771"],
            "an opted-in family goes to every worker that processes references"
        );
        assert_eq!(
            urls_seen(&stage, model_id, AUDIO_REFS),
            ["grpc://127.0.0.1:8771"],
            "audio goes to the worker on the engine's own processor only"
        );

        let engine_only = "test-model-pipeline-pinned-engine-only";
        worker_registry
            .register(regular_worker(
                "grpc://127.0.0.1:8773",
                engine_only,
                &engine,
            ))
            .unwrap();
        let response =
            stage.selection_failure(engine_only, &[WorkerType::Regular], None, PIPELINE_REFS);
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);

        let pipeline_only = "test-model-pipeline-pinned-pipeline-only";
        worker_registry
            .register(regular_worker(
                "grpc://127.0.0.1:8774",
                pipeline_only,
                &pipeline,
            ))
            .unwrap();
        let response =
            stage.selection_failure(pipeline_only, &[WorkerType::Regular], None, AUDIO_REFS);
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn reselect_keeps_the_pipeline_pin_of_the_retained_plan() {
        let model_id = "pipeline-pin-retry-model";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let pipeline = [
            ("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR),
            ("mm_media_ref_schemes", "http,https,data"),
        ];
        let engine = [
            ("mm_processor", "inprocess"),
            ("mm_media_ref_schemes", "http,https,data"),
        ];
        for (url, labels) in [
            ("grpc://127.0.0.1:9340", &pipeline[..]),
            ("grpc://127.0.0.1:9341", &engine[..]),
        ] {
            worker_registry
                .register(regular_worker(url, model_id, labels))
                .unwrap();
        }
        let stage = WorkerSelectionStage::new(
            worker_registry,
            Arc::new(placing("round_robin")),
            WorkerSelectionMode::Regular,
            None,
        );
        for (pin, expected) in [
            (PipelinePin::Only, "grpc://127.0.0.1:9340"),
            (PipelinePin::Never, "grpc://127.0.0.1:9341"),
        ] {
            let mut ctx = dispatch_ctx(
                model_id,
                WireConstraint {
                    requires_media_refs: true,
                    pipeline: pin,
                    ..grpc_wire(RuntimeType::Vllm)
                },
            );
            for _ in 0..6 {
                stage
                    .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                    .await
                    .unwrap();
                match ctx.workers.as_ref().unwrap() {
                    WorkerSelection::Single { worker } => {
                        assert_eq!(worker.url(), expected, "{pin:?}");
                    }
                    WorkerSelection::Disaggregated { .. } => panic!("expected single selection"),
                }
            }
        }
    }

    const HINTED_REFS: MediaDemands = MediaDemands {
        hints: true,
        ..REFS
    };
    const APPLIES_HINTS: &[(&str, &str)] = &[
        ("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR),
        ("mm_media_ref_schemes", "http,https,data"),
        ("mm_item_hints", "true"),
    ];
    const APPLIES_NO_HINTS: &[(&str, &str)] = &[
        ("mm_processor", "inprocess"),
        ("mm_media_ref_schemes", "http,https,data"),
        ("mm_item_hints", "false"),
    ];

    fn references_wire(hints: bool) -> WireConstraint {
        WireConstraint {
            requires_media_refs: true,
            hints,
            ..grpc_wire(RuntimeType::Vllm)
        }
    }

    fn first_picks(
        stage: &WorkerSelectionStage,
        model_id: &str,
        media: MediaDemands,
    ) -> Vec<String> {
        let mut seen: Vec<String> = (0..6)
            .map(|_| {
                stage
                    .select_regular(
                        model_id,
                        ContextRequirements::default(),
                        media,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        &[],
                        placement::Stated::nothing,
                        placement::OwnPlacer(stage.policy_registry.engine()),
                        None,
                        None,
                        None,
                    )
                    .expect("a worker is selectable")
                    .into_worker()
                    .url()
                    .to_string()
            })
            .collect();
        seen.sort();
        seen.dedup();
        seen
    }

    #[tokio::test]
    async fn hinted_references_select_only_workers_that_apply_hints() {
        let model_id = "hinted-refs-model";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, labels) in [
            ("grpc://127.0.0.1:9350", APPLIES_HINTS),
            ("grpc://127.0.0.1:9351", APPLIES_NO_HINTS),
        ] {
            worker_registry
                .register(regular_worker(url, model_id, labels))
                .unwrap();
        }
        let stage = regular_stage(Arc::clone(&worker_registry));
        assert_eq!(
            first_picks(&stage, model_id, HINTED_REFS),
            ["grpc://127.0.0.1:9350"]
        );
        assert_eq!(
            first_picks(&stage, model_id, REFS),
            ["grpc://127.0.0.1:9350", "grpc://127.0.0.1:9351"]
        );

        for (hinted, expected) in [
            (true, &["grpc://127.0.0.1:9350"][..]),
            (
                false,
                &["grpc://127.0.0.1:9350", "grpc://127.0.0.1:9351"][..],
            ),
        ] {
            let mut ctx = dispatch_ctx(model_id, references_wire(hinted));
            let mut seen = Vec::new();
            for _ in 0..6 {
                stage
                    .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                    .await
                    .expect("re-selection succeeds");
                match ctx.workers.as_ref().unwrap() {
                    WorkerSelection::Single { worker } => seen.push(worker.url().to_string()),
                    WorkerSelection::Disaggregated { .. } => panic!("expected single selection"),
                }
            }
            seen.sort();
            seen.dedup();
            assert_eq!(seen, expected, "hinted: {hinted}");
        }

        let unhinted_only = "hinted-refs-model-without-the-capability";
        worker_registry
            .register(regular_worker(
                "grpc://127.0.0.1:9352",
                unhinted_only,
                APPLIES_NO_HINTS,
            ))
            .unwrap();
        let response =
            stage.selection_failure(unhinted_only, &[WorkerType::Regular], None, HINTED_REFS);
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "multimodal_hint_unsupported_in_worker_mode"
        );
        let response = stage.selection_failure(
            unhinted_only,
            &[WorkerType::Regular],
            Some(references_wire(true)),
            TEXT,
        );
        assert_eq!(
            response.status(),
            StatusCode::BAD_REQUEST,
            "the retained wire alone carries the hint demand on a retry"
        );
    }

    #[tokio::test]
    async fn detailed_references_select_only_workers_that_apply_detail() {
        const APPLIES_HINTS_AND_DETAIL: &[(&str, &str)] = &[
            ("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR),
            ("mm_media_ref_schemes", "http,https,data"),
            ("mm_item_hints", "true"),
            ("mm_item_detail", "true"),
        ];
        const DETAILED_REFS: MediaDemands = MediaDemands {
            detail: true,
            ..REFS
        };
        let detailed_wire = WireConstraint {
            requires_media_refs: true,
            detail: true,
            ..grpc_wire(RuntimeType::Vllm)
        };

        let model_id = "detailed-refs-model";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, labels) in [
            ("grpc://127.0.0.1:9355", APPLIES_HINTS),
            ("grpc://127.0.0.1:9356", APPLIES_HINTS_AND_DETAIL),
        ] {
            worker_registry
                .register(regular_worker(url, model_id, labels))
                .unwrap();
        }
        let stage = regular_stage(Arc::clone(&worker_registry));
        assert_eq!(
            first_picks(&stage, model_id, DETAILED_REFS),
            ["grpc://127.0.0.1:9356"]
        );
        assert_eq!(
            first_picks(&stage, model_id, REFS),
            ["grpc://127.0.0.1:9355", "grpc://127.0.0.1:9356"]
        );

        let mut ctx = dispatch_ctx(model_id, detailed_wire);
        for _ in 0..6 {
            stage
                .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                .await
                .expect("re-selection succeeds");
            match ctx.workers.as_ref().unwrap() {
                WorkerSelection::Single { worker } => {
                    assert_eq!(worker.url(), "grpc://127.0.0.1:9356");
                }
                WorkerSelection::Disaggregated { .. } => panic!("expected single selection"),
            }
        }

        let hints_only_model = "detailed-refs-model-without-detail";
        worker_registry
            .register(regular_worker(
                "grpc://127.0.0.1:9357",
                hints_only_model,
                APPLIES_HINTS,
            ))
            .unwrap();
        let response = stage.selection_failure(
            hints_only_model,
            &[WorkerType::Regular],
            None,
            DETAILED_REFS,
        );
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "multimodal_hint_unsupported_in_worker_mode"
        );
        let retry_response = stage.selection_failure(
            hints_only_model,
            &[WorkerType::Regular],
            Some(detailed_wire),
            TEXT,
        );
        assert_eq!(
            retry_response.status(),
            StatusCode::BAD_REQUEST,
            "retained wire detail flag refuses hints-only pool on retry"
        );
    }

    #[tokio::test]
    async fn a_pairs_hinted_references_stay_on_workers_that_apply_hints() {
        let model_id = "hinted-refs-pair-model";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            ("grpc://127.0.0.1:9360", WorkerType::Prefill, APPLIES_HINTS),
            (
                "grpc://127.0.0.1:9361",
                WorkerType::Prefill,
                APPLIES_NO_HINTS,
            ),
            ("grpc://127.0.0.1:9362", WorkerType::Decode, APPLIES_HINTS),
            (
                "grpc://127.0.0.1:9363",
                WorkerType::Decode,
                APPLIES_NO_HINTS,
            ),
        ] {
            worker_registry
                .register(labeled_worker(url, model_id, worker_type, labels))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));
        let only_appliers = ["grpc://127.0.0.1:9360", "grpc://127.0.0.1:9362"];
        let accepts_refs = |worker: &dyn Worker| HINTED_REFS.accepts_refs(worker);
        let mut first = std::collections::BTreeSet::new();
        for _ in 0..8 {
            let (prefill, decode, _) = stage
                .select_pd_pair(
                    model_id,
                    PlacementInputs {
                        candidate_filter: Some(&accepts_refs),
                        ..Default::default()
                    },
                    None,
                    None,
                    PairDemands::new(false, true).with_media_refs(true, PipelinePin::Any, true),
                )
                .expect("a pair that applies the hints");
            first.insert(prefill.url().to_string());
            first.insert(decode.url().to_string());
        }
        assert_eq!(first.into_iter().collect::<Vec<_>>(), only_appliers);

        for hinted in [true, false] {
            let mut sides = std::collections::BTreeSet::new();
            for _ in 0..8 {
                let mut ctx = dispatch_ctx(model_id, references_wire(hinted));
                stage
                    .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                    .await
                    .expect("re-selection succeeds");
                match ctx.workers.expect("a pair is selected") {
                    WorkerSelection::Disaggregated {
                        prefill, decode, ..
                    } => {
                        sides.insert(prefill.url().to_string());
                        sides.insert(decode.url().to_string());
                    }
                    WorkerSelection::Single { .. } => panic!("expected a PD selection"),
                }
            }
            if hinted {
                assert_eq!(sides.into_iter().collect::<Vec<_>>(), only_appliers);
            } else {
                assert_eq!(sides.len(), 4, "plain references pair on every worker");
            }
        }

        let unhinted_only = "hinted-refs-pair-model-without-the-capability";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type) in [
            ("grpc://127.0.0.1:9364", WorkerType::Prefill),
            ("grpc://127.0.0.1:9365", WorkerType::Decode),
        ] {
            worker_registry
                .register(labeled_worker(
                    url,
                    unhinted_only,
                    worker_type,
                    APPLIES_NO_HINTS,
                ))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));
        let response = stage
            .select_pd_pair(
                unhinted_only,
                PlacementInputs {
                    candidate_filter: Some(&accepts_refs),
                    ..Default::default()
                },
                None,
                None,
                PairDemands::new(false, true).with_media_refs(true, PipelinePin::Any, true),
            )
            .map_err(|failure| stage.pd_selection_failure(unhinted_only, failure, HINTED_REFS))
            .expect_err("no worker applies the hints");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "multimodal_hint_unsupported_in_worker_mode"
        );
    }

    #[tokio::test]
    async fn a_pairs_detailed_references_stay_on_workers_that_apply_detail() {
        const APPLIES_HINTS_AND_DETAIL: &[(&str, &str)] = &[
            ("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR),
            ("mm_media_ref_schemes", "http,https,data"),
            ("mm_item_hints", "true"),
            ("mm_item_detail", "true"),
        ];
        const DETAILED_REFS: MediaDemands = MediaDemands {
            detail: true,
            ..REFS
        };
        let detailed_wire = WireConstraint {
            requires_media_refs: true,
            detail: true,
            ..grpc_wire(RuntimeType::Vllm)
        };

        let model_id = "detailed-refs-pair-model";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            (
                "grpc://127.0.0.1:9460",
                WorkerType::Prefill,
                APPLIES_HINTS_AND_DETAIL,
            ),
            ("grpc://127.0.0.1:9461", WorkerType::Prefill, APPLIES_HINTS),
            (
                "grpc://127.0.0.1:9462",
                WorkerType::Decode,
                APPLIES_HINTS_AND_DETAIL,
            ),
            ("grpc://127.0.0.1:9463", WorkerType::Decode, APPLIES_HINTS),
        ] {
            worker_registry
                .register(labeled_worker(url, model_id, worker_type, labels))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));
        let only_detail = ["grpc://127.0.0.1:9460", "grpc://127.0.0.1:9462"];
        let accepts_refs = |worker: &dyn Worker| DETAILED_REFS.accepts_refs(worker);
        let mut first = std::collections::BTreeSet::new();
        for _ in 0..8 {
            let (prefill, decode, _) = stage
                .select_pd_pair(
                    model_id,
                    PlacementInputs {
                        candidate_filter: Some(&accepts_refs),
                        ..Default::default()
                    },
                    None,
                    None,
                    PairDemands::new(false, true)
                        .with_media_refs(true, PipelinePin::Any, false)
                        .with_media_ref_detail(true),
                )
                .expect("a pair that applies detail");
            first.insert(prefill.url().to_string());
            first.insert(decode.url().to_string());
        }
        assert_eq!(first.into_iter().collect::<Vec<_>>(), only_detail);

        for detailed in [true, false] {
            let wire = if detailed {
                detailed_wire
            } else {
                references_wire(false)
            };
            let mut sides = std::collections::BTreeSet::new();
            for _ in 0..8 {
                let mut ctx = dispatch_ctx(model_id, wire);
                stage
                    .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                    .await
                    .expect("re-selection succeeds");
                match ctx.workers.expect("a pair is selected") {
                    WorkerSelection::Disaggregated {
                        prefill, decode, ..
                    } => {
                        sides.insert(prefill.url().to_string());
                        sides.insert(decode.url().to_string());
                    }
                    WorkerSelection::Single { .. } => panic!("expected a PD selection"),
                }
            }
            if detailed {
                assert_eq!(sides.into_iter().collect::<Vec<_>>(), only_detail);
            } else {
                assert_eq!(sides.len(), 4, "plain references pair on every worker");
            }
        }

        let hints_only = "detailed-refs-pair-model-without-detail";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type) in [
            ("grpc://127.0.0.1:9464", WorkerType::Prefill),
            ("grpc://127.0.0.1:9465", WorkerType::Decode),
        ] {
            worker_registry
                .register(labeled_worker(url, hints_only, worker_type, APPLIES_HINTS))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));
        let response = stage
            .select_pd_pair(
                hints_only,
                PlacementInputs {
                    candidate_filter: Some(&accepts_refs),
                    ..Default::default()
                },
                None,
                None,
                PairDemands::new(false, true)
                    .with_media_refs(true, PipelinePin::Any, false)
                    .with_media_ref_detail(true),
            )
            .map_err(|failure| stage.pd_selection_failure(hints_only, failure, DETAILED_REFS))
            .expect_err("hints-only PD pool refuses detailed request");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "multimodal_hint_unsupported_in_worker_mode"
        );
    }

    #[test]
    fn the_pd_probes_count_only_the_pairs_that_apply_the_hints() {
        let model_id = "hinted-refs-pair-probe";
        let with = |labels: &[(&'static str, &'static str)], vision: &'static str| {
            let mut labels = labels.to_vec();
            labels.push((smg_worker::labels::SUPPORTS_VISION_LABEL, vision));
            labels
        };
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            (
                "grpc://127.0.0.1:9370",
                WorkerType::Prefill,
                with(APPLIES_HINTS, "false"),
            ),
            (
                "grpc://127.0.0.1:9371",
                WorkerType::Prefill,
                with(APPLIES_NO_HINTS, "true"),
            ),
            (
                "grpc://127.0.0.1:9372",
                WorkerType::Decode,
                with(APPLIES_HINTS, "true"),
            ),
        ] {
            worker_registry
                .register(labeled_worker(url, model_id, worker_type, &labels))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));
        let select = |media: MediaDemands| {
            let accepts_refs = |worker: &dyn Worker| media.accepts_refs(worker);
            stage.select_pd_pair(
                model_id,
                PlacementInputs {
                    candidate_filter: Some(&accepts_refs),
                    ..Default::default()
                },
                None,
                None,
                PairDemands::new(true, false).with_media_refs(true, PipelinePin::Any, media.hints),
            )
        };
        assert!(matches!(
            select(HINTED_REFS),
            Err(PdSelectionFailure::NoVisionCapablePrefill)
        ));
        let (prefill, _, _) = select(REFS).expect("plain references pair");
        assert_eq!(prefill.url(), "grpc://127.0.0.1:9371");
    }

    #[test]
    fn a_hinted_reference_keys_its_encoder_apart_from_the_unhinted_copy() {
        let reference = |max_long_side_pixel, fps, detail: Option<&str>| {
            let mut reference = vllm::MediaRef {
                modality: smg_grpc_client::common_proto::Modality::Video as i32,
                url: "https://a/1.mp4".to_string(),
                ..Default::default()
            };
            reference.set_item_hints(smg_grpc_client::MediaItemHints {
                max_long_side_pixel,
                fps,
                detail: detail.map(str::to_string),
            });
            reference
        };
        let plain = media_ref_routing_hash(&reference(None, None, None));
        let mut legacy = blake3::Hasher::new();
        legacy.update(&(smg_grpc_client::common_proto::Modality::Video as i32).to_le_bytes());
        legacy.update(b"https://a/1.mp4");
        assert_eq!(plain, legacy.finalize().as_bytes().to_vec());
        assert_eq!(
            plain,
            media_ref_routing_hash(&reference(None, None, Some(""))),
            "empty detail hashes identically to absent detail"
        );
        let keys = [
            plain,
            media_ref_routing_hash(&reference(Some(504), None, None)),
            media_ref_routing_hash(&reference(Some(1008), None, None)),
            media_ref_routing_hash(&reference(None, Some(2.0), None)),
            media_ref_routing_hash(&reference(Some(504), Some(2.0), None)),
            media_ref_routing_hash(&reference(None, None, Some("low"))),
            media_ref_routing_hash(&reference(None, None, Some("high"))),
            media_ref_routing_hash(&reference(Some(504), None, Some("low"))),
        ];
        let distinct: std::collections::HashSet<_> = keys.iter().collect();
        assert_eq!(distinct.len(), keys.len(), "every hint set keys apart");
    }

    #[test]
    fn hinted_references_reach_only_an_encoder_that_applies_hints() {
        for applies in [true, false] {
            let model = if applies {
                "hinted-refs-epd"
            } else {
                "hinted-refs-epd-without-the-capability"
            };
            let registry = Arc::new(WorkerRegistry::new());
            for (port, role) in [
                (9380, WorkerType::Encode),
                (9381, WorkerType::Prefill),
                (9382, WorkerType::Decode),
            ] {
                let mut worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                    .model(ModelCard::new(model))
                    .worker_type(role)
                    .runtime_type(RuntimeType::Vllm)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .label("kv_connector", "NixlConnector");
                if role != WorkerType::Decode {
                    worker = worker
                        .label("supports_ec_transfer", "true")
                        .label("ec_connector", "ECCPUConnector")
                        .label(
                            "ec_role",
                            if role == WorkerType::Encode {
                                "ec_producer"
                            } else {
                                "ec_consumer"
                            },
                        );
                }
                if role == WorkerType::Encode {
                    worker = worker
                        .label("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR)
                        .label("mm_media_ref_schemes", "http,https,data")
                        .label("mm_item_hints", if applies { "true" } else { "false" });
                }
                registry.register(Arc::new(worker.build())).unwrap();
            }
            let stage = WorkerSelectionStage::new(
                registry,
                Arc::new(epd_policies(None, true, false)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            );
            let picked = stage.select_encode_prefill_decode_workers(
                model,
                PlacementInputs::default(),
                &[vec![1]],
                EpdDemands {
                    wire: None,
                    encode: HINTED_REFS,
                    decode_vision: false,
                    image_fanout: false,
                    partition: CachePartitionDemand::default(),
                },
                None,
            );
            if applies {
                let (encoders, ..) = picked.unwrap_or_else(|_| panic!("the encoder applies hints"));
                assert_eq!(encoders[0].worker.url(), "grpc://127.0.0.1:9380");
            } else {
                assert!(matches!(picked, Err(EpdSelectionFailure::HintsNotApplied)));
            }
        }
    }

    #[test]
    fn a_route_only_the_hints_rule_out_is_refused_for_the_hints() {
        for (model, plain_applies) in [
            ("hinted-refs-epd-split", false),
            ("hinted-refs-epd-ok", true),
        ] {
            let registry = Arc::new(WorkerRegistry::new());
            for (port, role, ec_connector, hints) in [
                (9390, WorkerType::Encode, "ECConnectorA", "true"),
                (
                    9393,
                    WorkerType::Encode,
                    "ECConnectorB",
                    if plain_applies { "true" } else { "false" },
                ),
                (9391, WorkerType::Prefill, "ECConnectorB", ""),
                (9392, WorkerType::Decode, "", ""),
            ] {
                let mut worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                    .model(ModelCard::new(model))
                    .worker_type(role)
                    .runtime_type(RuntimeType::Vllm)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .label("kv_connector", "NixlConnector");
                if role != WorkerType::Decode {
                    worker = worker
                        .label("supports_ec_transfer", "true")
                        .label("ec_connector", ec_connector)
                        .label(
                            "ec_role",
                            if role == WorkerType::Encode {
                                "ec_producer"
                            } else {
                                "ec_consumer"
                            },
                        );
                }
                if role == WorkerType::Encode {
                    worker = worker
                        .label("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR)
                        .label("mm_media_ref_schemes", "http,https,data")
                        .label("mm_item_hints", hints);
                }
                registry.register(Arc::new(worker.build())).unwrap();
            }
            let stage = WorkerSelectionStage::new(
                registry,
                Arc::new(epd_policies(None, true, false)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            );
            let picked = stage.select_encode_prefill_decode_workers(
                model,
                PlacementInputs::default(),
                &[vec![1]],
                EpdDemands {
                    wire: None,
                    encode: HINTED_REFS,
                    decode_vision: false,
                    image_fanout: false,
                    partition: CachePartitionDemand::default(),
                },
                None,
            );
            if plain_applies {
                let (encoders, ..) = picked.unwrap_or_else(|_| {
                    panic!("the encoder on the prefill's connector applies hints")
                });
                assert_eq!(encoders[0].worker.url(), "grpc://127.0.0.1:9393");
            } else {
                assert!(
                    matches!(picked, Err(EpdSelectionFailure::HintsNotApplied)),
                    "the hints, not the connector, rule the route out"
                );
            }
        }
    }

    #[test]
    fn detailed_epd_references_select_detail_capable_encoders_and_diagnose_refusals() {
        const DETAILED_REFS: MediaDemands = MediaDemands {
            detail: true,
            ..REFS
        };

        for (model, applies_detail) in [
            ("detailed-refs-epd-none", false),
            ("detailed-refs-epd-applies", true),
        ] {
            let registry = Arc::new(WorkerRegistry::new());
            for (port, role) in [
                (9480, WorkerType::Encode),
                (9481, WorkerType::Prefill),
                (9482, WorkerType::Decode),
            ] {
                let mut worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                    .model(ModelCard::new(model))
                    .worker_type(role)
                    .runtime_type(RuntimeType::Vllm)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .label("kv_connector", "NixlConnector");
                if role != WorkerType::Decode {
                    worker = worker
                        .label("supports_ec_transfer", "true")
                        .label("ec_connector", "ECConnectorA")
                        .label(
                            "ec_role",
                            if role == WorkerType::Encode {
                                "ec_producer"
                            } else {
                                "ec_consumer"
                            },
                        );
                }
                if role == WorkerType::Encode {
                    worker = worker
                        .label("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR)
                        .label("mm_media_ref_schemes", "http,https,data")
                        .label("mm_item_hints", "true")
                        .label(
                            "mm_item_detail",
                            if applies_detail { "true" } else { "false" },
                        );
                }
                registry.register(Arc::new(worker.build())).unwrap();
            }
            let stage = WorkerSelectionStage::new(
                registry,
                Arc::new(epd_policies(None, true, false)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            );
            let picked = stage.select_encode_prefill_decode_workers(
                model,
                PlacementInputs::default(),
                &[vec![1]],
                EpdDemands {
                    wire: None,
                    encode: DETAILED_REFS,
                    decode_vision: false,
                    image_fanout: false,
                    partition: CachePartitionDemand::default(),
                },
                None,
            );
            if applies_detail {
                let (encoders, ..) = picked.unwrap_or_else(|_| panic!("encoder applies detail"));
                assert_eq!(encoders[0].worker.url(), "grpc://127.0.0.1:9480");
            } else {
                assert!(matches!(picked, Err(EpdSelectionFailure::DetailNotApplied)));
            }
        }

        for (model, shared_applies_detail) in [
            ("detailed-refs-epd-split", false),
            ("detailed-refs-epd-split-ok", true),
        ] {
            let registry = Arc::new(WorkerRegistry::new());
            for (port, role, ec_connector, detail) in [
                (9490, WorkerType::Encode, "ECConnectorA", "true"),
                (
                    9493,
                    WorkerType::Encode,
                    "ECConnectorB",
                    if shared_applies_detail {
                        "true"
                    } else {
                        "false"
                    },
                ),
                (9491, WorkerType::Prefill, "ECConnectorB", ""),
                (9492, WorkerType::Decode, "", ""),
            ] {
                let mut worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                    .model(ModelCard::new(model))
                    .worker_type(role)
                    .runtime_type(RuntimeType::Vllm)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .label("kv_connector", "NixlConnector");
                if role != WorkerType::Decode {
                    worker = worker
                        .label("supports_ec_transfer", "true")
                        .label("ec_connector", ec_connector)
                        .label(
                            "ec_role",
                            if role == WorkerType::Encode {
                                "ec_producer"
                            } else {
                                "ec_consumer"
                            },
                        );
                }
                if role == WorkerType::Encode {
                    worker = worker
                        .label("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR)
                        .label("mm_media_ref_schemes", "http,https,data")
                        .label("mm_item_hints", "true")
                        .label("mm_item_detail", detail);
                }
                registry.register(Arc::new(worker.build())).unwrap();
            }
            let stage = WorkerSelectionStage::new(
                registry,
                Arc::new(epd_policies(None, true, false)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            );
            let picked = stage.select_encode_prefill_decode_workers(
                model,
                PlacementInputs::default(),
                &[vec![1]],
                EpdDemands {
                    wire: None,
                    encode: DETAILED_REFS,
                    decode_vision: false,
                    image_fanout: false,
                    partition: CachePartitionDemand::default(),
                },
                None,
            );
            if shared_applies_detail {
                let (encoders, ..) = picked
                    .unwrap_or_else(|_| panic!("encoder on prefill's EC connector applies detail"));
                assert_eq!(encoders[0].worker.url(), "grpc://127.0.0.1:9493");
            } else {
                assert!(
                    matches!(picked, Err(EpdSelectionFailure::DetailNotApplied)),
                    "detail, not the EC connector, rules the route out"
                );
            }
        }
    }

    #[test]
    fn pixel_media_selection_skips_language_model_only_workers() {
        let model_id = "test-model-pixel-media-mixed";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, labels) in [
            ("grpc://127.0.0.1:8760", NO_VISION_ENCODER),
            ("grpc://127.0.0.1:8761", VISION_ENCODER),
            ("grpc://127.0.0.1:8762", UNLABELED),
        ] {
            worker_registry
                .register(regular_worker(url, model_id, labels))
                .unwrap();
        }
        let stage = regular_stage(Arc::clone(&worker_registry));

        assert_eq!(
            urls_seen(&stage, model_id, VISION),
            ["grpc://127.0.0.1:8761", "grpc://127.0.0.1:8762"],
            "an image goes to the worker with the encoder or without a verdict"
        );
        assert_eq!(
            urls_seen(&stage, model_id, TEXT),
            [
                "grpc://127.0.0.1:8760",
                "grpc://127.0.0.1:8761",
                "grpc://127.0.0.1:8762"
            ],
            "a text request uses the whole pool"
        );
    }

    #[test]
    fn pixel_media_selection_refuses_when_no_worker_has_a_vision_encoder() {
        let model_id = "test-model-pixel-media-none";
        let worker_registry = Arc::new(WorkerRegistry::new());
        worker_registry
            .register(regular_worker(
                "grpc://127.0.0.1:8770",
                model_id,
                NO_VISION_ENCODER,
            ))
            .unwrap();
        let stage = regular_stage(Arc::clone(&worker_registry));

        assert!(stage
            .select_single_worker(
                model_id,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(&vision_capable),
            )
            .is_none());
        let response = stage.selection_failure(model_id, &[WorkerType::Regular], None, VISION);
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "multimodal_not_supported"
        );
        assert!(
            !is_retryable_response(&response),
            "capability cannot change inside a retry window"
        );

        assert_eq!(
            urls_seen(&stage, model_id, TEXT),
            ["grpc://127.0.0.1:8770"],
            "text still goes to the language-model-only worker"
        );

        let response =
            stage.selection_failure("no-such-model", &[WorkerType::Regular], None, VISION);
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn pixel_media_overloaded_vision_workers_keep_the_overload_shed() {
        let model_id = "test-model-pixel-media-overload";
        let worker_registry = Arc::new(WorkerRegistry::new());
        worker_registry.set_overload_shed(true);
        worker_registry
            .register(regular_worker(
                "grpc://127.0.0.1:8780",
                model_id,
                NO_VISION_ENCODER,
            ))
            .unwrap();
        let capable = regular_worker("grpc://127.0.0.1:8781", model_id, VISION_ENCODER);
        worker_registry.register(Arc::clone(&capable)).unwrap();
        let mode = WorkerSelectionMode::Regular;
        let policies = Arc::new(shedding(mode, PolicyConfig::RoundRobin, true));
        let stage = WorkerSelectionStage::new(Arc::clone(&worker_registry), policies, mode, None);
        worker_registry.set_worker_overloaded(&capable, true);

        assert!(stage
            .select_single_worker(
                model_id,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(&vision_capable),
            )
            .is_none());
        let response = stage.selection_failure(model_id, &[WorkerType::Regular], None, VISION);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_ne!(
            error::extract_error_code_from_response(&response),
            "multimodal_not_supported"
        );
        assert!(response.headers().contains_key(RETRY_AFTER));
    }

    #[test]
    fn pixel_media_as_references_needs_both_capabilities() {
        let both = MediaDemands {
            media_refs: true,
            vision: true,
            pipeline: PipelinePin::Any,
            refs_stripped_decode: false,
            hints: false,
            detail: false,
        };
        let refs_with_vision = [
            ("mm_processor", "inprocess"),
            ("mm_media_ref_schemes", "http,https,data"),
            (smg_worker::labels::SUPPORTS_VISION_LABEL, "true"),
        ];
        let refs_without_vision = [
            ("mm_processor", "inprocess"),
            ("mm_media_ref_schemes", "http,https,data"),
            (smg_worker::labels::SUPPORTS_VISION_LABEL, "false"),
        ];
        let worker_registry = Arc::new(WorkerRegistry::new());
        let stage = regular_stage(Arc::clone(&worker_registry));

        let mixed = "test-model-pixel-refs-mixed";
        for (url, labels) in [
            ("grpc://127.0.0.1:8790", &refs_with_vision[..]),
            ("grpc://127.0.0.1:8791", &refs_without_vision[..]),
            ("grpc://127.0.0.1:8792", VISION_ENCODER),
        ] {
            worker_registry
                .register(regular_worker(url, mixed, labels))
                .unwrap();
        }
        assert_eq!(urls_seen(&stage, mixed, both), ["grpc://127.0.0.1:8790"]);

        let no_capable_refs = "test-model-pixel-refs-shed";
        for (url, labels) in [
            ("grpc://127.0.0.1:8793", &refs_without_vision[..]),
            ("grpc://127.0.0.1:8794", VISION_ENCODER),
        ] {
            worker_registry
                .register(regular_worker(url, no_capable_refs, labels))
                .unwrap();
        }
        let response = stage.selection_failure(no_capable_refs, &[WorkerType::Regular], None, both);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "no_media_ref_capable_worker"
        );

        let no_vision = "test-model-pixel-refs-refused";
        worker_registry
            .register(regular_worker(
                "grpc://127.0.0.1:8795",
                no_vision,
                &refs_without_vision,
            ))
            .unwrap();
        let response = stage.selection_failure(no_vision, &[WorkerType::Regular], None, both);
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "multimodal_not_supported"
        );
    }

    #[tokio::test]
    async fn reselect_keeps_pixel_media_off_language_model_only_workers() {
        let model_id = "test-model-pixel-media-reselect";
        let worker_registry = Arc::new(WorkerRegistry::new());
        worker_registry
            .register(regular_worker(
                "grpc://127.0.0.1:8800",
                model_id,
                NO_VISION_ENCODER,
            ))
            .unwrap();
        worker_registry
            .register(regular_worker(
                "grpc://127.0.0.1:8801",
                model_id,
                VISION_ENCODER,
            ))
            .unwrap();
        let stage = regular_stage(Arc::clone(&worker_registry));
        let wire = grpc_wire(RuntimeType::Vllm);

        let stage = &stage;
        let reselected = |needs_vision: bool| async move {
            let mut seen = HashMap::new();
            for _ in 0..4 {
                let mut ctx = dispatch_ctx(model_id, wire);
                ctx.routing.needs_vision = needs_vision;
                stage
                    .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                    .await
                    .expect("re-selection succeeds");
                match ctx.workers.expect("a worker is selected") {
                    WorkerSelection::Single { worker } => {
                        *seen.entry(worker.url().to_string()).or_insert(0) += 1;
                    }
                    WorkerSelection::Disaggregated { .. } => panic!("regular mode selects one"),
                }
            }
            let mut urls: Vec<String> = seen.into_keys().collect();
            urls.sort();
            urls
        };
        assert_eq!(reselected(true).await, ["grpc://127.0.0.1:8801"]);
        assert_eq!(
            reselected(false).await,
            ["grpc://127.0.0.1:8800", "grpc://127.0.0.1:8801"]
        );
    }

    #[tokio::test]
    async fn execute_keeps_an_image_request_off_language_model_only_workers() {
        use llm_multimodal::MediaContentPart;

        let registry = Arc::new(WorkerRegistry::new());
        for (url, verdict) in [
            ("grpc://127.0.0.1:8810", "false"),
            ("grpc://127.0.0.1:8811", "true"),
        ] {
            let labels = [
                ("mm_processor", "inprocess"),
                ("mm_media_ref_schemes", "http,https,data"),
                (smg_worker::labels::SUPPORTS_VISION_LABEL, verdict),
            ];
            registry
                .register(regular_worker(url, "test-model", &labels))
                .unwrap();
        }
        let stage = regular_stage(Arc::clone(&registry));
        let image = multimodal::MediaPlan::new([MediaContentPart::ImageUrl {
            url: "data:image/png;base64,AAAA".to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        }]);

        for _ in 0..4 {
            let mut ctx = prepared_ctx(Arc::clone(&registry), None);
            ctx.state.multimodal_refs = Some(image.clone());
            stage
                .execute(&mut ctx)
                .await
                .expect("an image request selects");
            match ctx.state.workers.as_ref().expect("a worker is selected") {
                WorkerSelection::Single { worker } => {
                    assert_eq!(worker.url(), "grpc://127.0.0.1:8811");
                }
                WorkerSelection::Disaggregated { .. } => panic!("regular mode selects one"),
            }
            let snapshot = ctx.state.routing_snapshot.as_ref().expect("snapshot");
            assert!(snapshot.needs_vision);
        }

        let mut seen = HashMap::new();
        for _ in 0..4 {
            let mut ctx = prepared_ctx(Arc::clone(&registry), None);
            stage
                .execute(&mut ctx)
                .await
                .expect("a text request selects");
            if let Some(WorkerSelection::Single { worker }) = ctx.state.workers.as_ref() {
                *seen.entry(worker.url().to_string()).or_insert(0) += 1;
            }
            let snapshot = ctx.state.routing_snapshot.as_ref().expect("snapshot");
            assert!(!snapshot.needs_vision);
        }
        assert_eq!(
            seen.len(),
            2,
            "a text request uses the whole pool: {seen:?}"
        );
    }

    #[tokio::test]
    async fn execute_keeps_a_hinted_request_on_workers_that_apply_hints_through_its_retry() {
        use llm_multimodal::MediaContentPart;

        let registry = Arc::new(WorkerRegistry::new());
        for (url, labels) in [
            ("grpc://127.0.0.1:9390", APPLIES_HINTS),
            ("grpc://127.0.0.1:9391", APPLIES_NO_HINTS),
        ] {
            registry
                .register(regular_worker(url, "test-model", labels))
                .unwrap();
        }
        let stage = regular_stage(Arc::clone(&registry));
        let image = |max_long_side_pixel| {
            multimodal::MediaPlan::new([MediaContentPart::ImageUrl {
                url: "data:image/png;base64,AAAA".to_string().into(),
                detail: None,
                uuid: None,
                max_long_side_pixel,
            }])
        };
        let picked = |ctx: &Option<WorkerSelection>| match ctx.as_ref().expect("a worker") {
            WorkerSelection::Single { worker } => worker.url().to_string(),
            WorkerSelection::Disaggregated { .. } => panic!("regular mode selects one"),
        };

        for (hinted, expected) in [
            (true, &["grpc://127.0.0.1:9390"][..]),
            (
                false,
                &["grpc://127.0.0.1:9390", "grpc://127.0.0.1:9391"][..],
            ),
        ] {
            let mut first = Vec::new();
            let mut dispatches = Vec::new();
            for _ in 0..4 {
                let mut ctx = prepared_ctx(Arc::clone(&registry), None);
                let plan = image(hinted.then_some(504));
                ctx.state.media_refs_hints = multimodal::plan_has_hints(&plan);
                ctx.state.multimodal_refs = Some(plan);
                stage.execute(&mut ctx).await.expect("the request selects");
                first.push(picked(&ctx.state.workers));
                ctx.state.multimodal_refs = None;
                ctx.state.media_refs_forwarded = true;
                let dispatch = Box::new(ctx).into_dispatch().unwrap();
                assert_eq!(dispatch.wire.hints, hinted);
                dispatches.push(dispatch);
            }
            // The retries follow as a batch: a first attempt and its retry share one rotation.
            let mut retried = Vec::new();
            for mut dispatch in dispatches {
                stage
                    .reselect(&mut dispatch, &retained_plan(&[1, 2, 3]))
                    .await
                    .expect("the retry selects");
                retried.push(picked(&dispatch.workers));
            }
            for seen in [&mut first, &mut retried] {
                seen.sort();
                seen.dedup();
                assert_eq!(seen.as_slice(), expected, "hinted: {hinted}");
            }
        }
    }

    #[test]
    fn classic_grpc_all_overloaded_steers_to_the_least_loaded_by_default() {
        let model_id = "test-model-overload-steer";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let mut workers = Vec::new();
        for i in 0..2 {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", 8450 + i))
                    .model(ModelCard::new(model_id))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            );
            worker_registry.register(Arc::clone(&worker)).unwrap();
            workers.push(worker);
        }
        workers[0].increment_load();
        workers[0].increment_load();
        workers[1].increment_load();
        let stage = WorkerSelectionStage::new(
            Arc::clone(&worker_registry),
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
            WorkerSelectionMode::Regular,
            None,
        );
        for worker in &workers {
            worker_registry.set_worker_overloaded(worker, true);
        }
        let selected = stage
            .select_single_worker(model_id, None, None, None, None, None, None, None)
            .expect("the all-overloaded pool is steered, not refused");
        assert_eq!(
            selected.url(),
            "grpc://127.0.0.1:8451",
            "the least-loaded serves"
        );

        let pd_model = "test-model-overload-steer-pd";
        let pd_registry = Arc::new(WorkerRegistry::new());
        let (prefill_urls, decode_urls) = register_pd_workers(&pd_registry, pd_model, 2);
        let pd_stage = WorkerSelectionStage::new(
            Arc::clone(&pd_registry),
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        for url in prefill_urls.iter().chain(decode_urls.iter()) {
            let worker = pd_registry.get_by_url(url).expect("registered");
            pd_registry.set_worker_overloaded(&worker, true);
        }
        let (prefill, decode, _) = pd_stage
            .select_pd_pair(
                pd_model,
                PlacementInputs::default(),
                None,
                None,
                PairDemands::default(),
            )
            .expect("both pools over the thresholds still pair");
        assert!(prefill_urls.contains(&prefill.url().to_string()));
        assert!(decode_urls.contains(&decode.url().to_string()));
    }

    #[test]
    fn media_refs_overloaded_capable_workers_keep_the_overload_shed() {
        let model_id = "test-model-media-refs-overload";
        let worker_registry = Arc::new(WorkerRegistry::new());
        worker_registry.set_overload_shed(true);
        let mut workers = Vec::new();
        for i in 0..2 {
            let worker = vllm_grpc_worker(
                &format!("grpc://127.0.0.1:{}", 8740 + i),
                model_id,
                WorkerType::Regular,
                true,
            );
            worker_registry.register(Arc::clone(&worker)).unwrap();
            workers.push(worker);
        }
        let policy_registry = Arc::new(shedding(
            WorkerSelectionMode::Regular,
            PolicyConfig::RoundRobin,
            true,
        ));
        let stage = WorkerSelectionStage::new(
            Arc::clone(&worker_registry),
            Arc::clone(&policy_registry),
            WorkerSelectionMode::Regular,
            None,
        );
        for worker in &workers {
            worker_registry.set_worker_overloaded(worker, true);
        }
        assert!(stage
            .select_single_worker(
                model_id,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(ACCEPTS_MEDIA_REFS),
            )
            .is_none());
        let response = stage.selection_failure(model_id, &[WorkerType::Regular], None, REFS);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_ne!(
            error::extract_error_code_from_response(&response),
            "no_media_ref_capable_worker"
        );
        assert!(response.headers().contains_key("retry-after"));
        assert!(!is_retryable_response(&response));
    }

    #[test]
    fn media_refs_pd_selection_empty_pool_keeps_its_own_verdict() {
        let model_id = "test-model-media-refs-pd-empty-pool";
        let worker_registry = Arc::new(WorkerRegistry::new());
        worker_registry
            .register(vllm_grpc_worker(
                "grpc://127.0.0.1:8740",
                model_id,
                WorkerType::Decode,
                true,
            ))
            .unwrap();
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));

        let response = stage
            .select_pd_pair(
                model_id,
                PlacementInputs {
                    candidate_filter: Some(ACCEPTS_MEDIA_REFS),
                    ..Default::default()
                },
                None,
                None,
                PairDemands::default(),
            )
            .map_err(|failure| stage.pd_selection_failure(model_id, failure, REFS))
            .expect_err("no prefill worker at all");
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "no_available_workers"
        );
        assert_ne!(
            error::extract_error_code_from_response(&response),
            "no_media_ref_capable_worker"
        );
    }

    #[test]
    fn an_unbound_pair_with_media_references_is_refused_as_unbound() {
        use smg_grand_central::document::{AppliedSpec, PolicySpec};

        use crate::routers::common::placement::tests::engine_on;

        let model_id = "test-model-media-refs-unbound";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, advertise_refs) in [
            ("grpc://127.0.0.1:8750", WorkerType::Prefill, true),
            ("grpc://127.0.0.1:8751", WorkerType::Decode, false),
        ] {
            worker_registry
                .register(vllm_grpc_worker(url, model_id, worker_type, advertise_refs))
                .unwrap();
        }
        let policies = engine_registry();
        let document = PolicySpec::preset("round_robin").expect("a stock preset");
        let spec = AppliedSpec::validate(&document);
        engine_on(&policies, spec.expect("a valid document"));
        let stage = WorkerSelectionStage::new(
            Arc::clone(&worker_registry),
            Arc::new(policies),
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        let response = stage
            .select_pd_pair(
                model_id,
                PlacementInputs {
                    candidate_filter: Some(ACCEPTS_MEDIA_REFS),
                    ..Default::default()
                },
                None,
                None,
                PairDemands::default(),
            )
            .map_err(|failure| stage.pd_selection_failure(model_id, failure, REFS))
            .expect_err("no pair plan binds the model");
        assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            placement::NO_PLAN_BOUND_CODE
        );
    }

    #[test]
    fn pd_selection_failure_reads_the_pipeline_pin() {
        let pipeline = [
            ("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR),
            ("mm_media_ref_schemes", "http,https,data"),
        ];
        let engine = [
            ("mm_processor", "inprocess"),
            ("mm_media_ref_schemes", "http,https,data"),
        ];
        for (model_id, labels, demands, code) in [
            (
                "test-model-pd-pin-audio",
                &pipeline[..],
                AUDIO_REFS,
                "multimodal_not_supported",
            ),
            (
                "test-model-pd-pin-only",
                &engine[..],
                PIPELINE_REFS,
                "multimodal_worker_processing_unsupported_model",
            ),
        ] {
            let worker_registry = Arc::new(WorkerRegistry::new());
            for (url, worker_type) in [
                ("grpc://127.0.0.1:8760", WorkerType::Prefill),
                ("grpc://127.0.0.1:8761", WorkerType::Decode),
            ] {
                worker_registry
                    .register(labeled_worker(url, model_id, worker_type, labels))
                    .unwrap();
            }
            let stage = round_robin_pd_stage(Arc::clone(&worker_registry));
            let accepts_refs = |worker: &dyn Worker| demands.accepts_refs(worker);
            let response = stage
                .select_pd_pair(
                    model_id,
                    PlacementInputs {
                        candidate_filter: Some(&accepts_refs),
                        ..Default::default()
                    },
                    None,
                    None,
                    PairDemands::default(),
                )
                .map_err(|failure| stage.pd_selection_failure(model_id, failure, demands))
                .expect_err("the pin empties the pool");
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{model_id}");
            assert_eq!(
                error::extract_error_code_from_response(&response),
                code,
                "{model_id}"
            );
        }
    }

    #[test]
    fn the_pd_probes_count_only_the_pairs_on_the_pins_side() {
        let model_id = "test-model-pd-pin-probe";
        let pipeline_without_vision = [
            ("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR),
            ("mm_media_ref_schemes", "http,https,data"),
            (smg_worker::labels::SUPPORTS_VISION_LABEL, "false"),
        ];
        let engine_with_vision = [
            ("mm_processor", "inprocess"),
            ("mm_media_ref_schemes", "http,https,data"),
            (smg_worker::labels::SUPPORTS_VISION_LABEL, "true"),
        ];
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            (
                "grpc://127.0.0.1:8780",
                WorkerType::Prefill,
                &pipeline_without_vision[..],
            ),
            (
                "grpc://127.0.0.1:8781",
                WorkerType::Prefill,
                &engine_with_vision[..],
            ),
            (
                "grpc://127.0.0.1:8782",
                WorkerType::Decode,
                &pipeline_without_vision[..],
            ),
            (
                "grpc://127.0.0.1:8783",
                WorkerType::Decode,
                &engine_with_vision[..],
            ),
        ] {
            worker_registry
                .register(labeled_worker(url, model_id, worker_type, labels))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));
        for (pin, pairs) in [
            (PipelinePin::Only, false),
            (PipelinePin::Never, true),
            (PipelinePin::Any, true),
        ] {
            let demands = MediaDemands {
                media_refs: true,
                vision: true,
                pipeline: pin,
                refs_stripped_decode: false,
                hints: false,
                detail: false,
            };
            let accepts_refs = |worker: &dyn Worker| demands.accepts_refs(worker);
            let selected = stage.select_pd_pair(
                model_id,
                PlacementInputs {
                    candidate_filter: Some(&accepts_refs),
                    ..Default::default()
                },
                None,
                None,
                PairDemands::new(true, false).with_media_refs(true, pin, false),
            );
            if pairs {
                assert!(
                    selected.is_ok(),
                    "{pin:?}: the engine's pair has the encoder"
                );
            } else {
                assert!(
                    matches!(selected, Err(PdSelectionFailure::NoVisionCapablePrefill)),
                    "{pin:?}: no pipeline prefill worker has the encoder"
                );
            }
        }
    }

    #[test]
    fn media_refs_with_no_pair_that_takes_them_keep_the_media_refs_verdict() {
        let model_id = "test-model-media-refs-pd-vision";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, refs) in [
            ("grpc://127.0.0.1:8740", WorkerType::Prefill, false),
            ("grpc://127.0.0.1:8741", WorkerType::Prefill, true),
            ("grpc://127.0.0.1:8750", WorkerType::Decode, false),
        ] {
            worker_registry
                .register(vllm_grpc_worker(url, model_id, worker_type, refs))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));

        let response = stage
            .select_pd_pair(
                model_id,
                PlacementInputs {
                    candidate_filter: Some(ACCEPTS_MEDIA_REFS),
                    ..Default::default()
                },
                None,
                None,
                PairDemands::new(true, true).with_media_refs(true, PipelinePin::Any, false),
            )
            .map_err(|failure| stage.pd_selection_failure(model_id, failure, REFS))
            .expect_err("no pair takes the references");
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "no_media_ref_capable_worker",
            "the media-references verdict, not the vision refusal"
        );
    }

    #[test]
    fn media_refs_pd_selection_requires_both_pools() {
        let model_id = "test-model-media-refs-pd";
        let worker_registry = Arc::new(WorkerRegistry::new());
        worker_registry
            .register(vllm_grpc_worker(
                "grpc://127.0.0.1:8720",
                model_id,
                WorkerType::Prefill,
                false,
            ))
            .unwrap();
        worker_registry
            .register(vllm_grpc_worker(
                "grpc://127.0.0.1:8721",
                model_id,
                WorkerType::Prefill,
                true,
            ))
            .unwrap();
        worker_registry
            .register(vllm_grpc_worker(
                "grpc://127.0.0.1:8730",
                model_id,
                WorkerType::Decode,
                false,
            ))
            .unwrap();
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));

        let response = stage
            .select_pd_pair(
                model_id,
                PlacementInputs {
                    candidate_filter: Some(ACCEPTS_MEDIA_REFS),
                    ..Default::default()
                },
                None,
                None,
                PairDemands::default(),
            )
            .map_err(|failure| stage.pd_selection_failure(model_id, failure, REFS))
            .expect_err("no advertising decode worker yet");
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "no_media_ref_capable_worker"
        );

        worker_registry
            .register(vllm_grpc_worker(
                "grpc://127.0.0.1:8731",
                model_id,
                WorkerType::Decode,
                true,
            ))
            .unwrap();
        for _ in 0..3 {
            let (prefill, decode, _) = stage
                .select_pd_pair(
                    model_id,
                    PlacementInputs {
                        candidate_filter: Some(ACCEPTS_MEDIA_REFS),
                        ..Default::default()
                    },
                    None,
                    None,
                    PairDemands::default(),
                )
                .map_err(|failure| stage.pd_selection_failure(model_id, failure, REFS))
                .expect("advertising pair");
            assert_eq!(prefill.url(), "grpc://127.0.0.1:8721");
            assert_eq!(decode.url(), "grpc://127.0.0.1:8731");
        }
    }

    fn prefill_workers(
        stage: &WorkerSelectionStage,
        model_id: &str,
        demand: PairDemands,
    ) -> Vec<String> {
        let mut seen = HashMap::new();
        for _ in 0..12 {
            let (prefill, _, _) = stage
                .select_pd_pair(model_id, PlacementInputs::default(), None, None, demand)
                .expect("a pair");
            *seen.entry(prefill.url().to_string()).or_insert(0) += 1;
        }
        let mut urls: Vec<String> = seen.into_keys().collect();
        urls.sort();
        urls
    }

    #[test]
    fn vision_demand_follows_the_request_s_media() {
        use llm_multimodal::MediaContentPart;

        assert!(!multimodal::request_needs_vision(None, None), "text");
        assert!(
            multimodal::request_needs_vision(Some(&image_intermediate(None)), None),
            "a processed image"
        );
        let image_refs = multimodal::MediaPlan::new([MediaContentPart::ImageUrl {
            url: "data:image/png;base64,AAAA".to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        }]);
        assert!(
            multimodal::request_needs_vision(None, Some(&image_refs)),
            "a referenced image"
        );
        assert!(
            !multimodal::request_needs_vision(None, Some(&multimodal::MediaPlan::default())),
            "an empty plan"
        );

        assert_eq!(PairDemands::new(false, false), PairDemands::default());
        assert_eq!(
            PairDemands::new(true, false),
            PairDemands {
                prefill: true,
                decode: false,
                refs: false,
                context: ContextRequirements::default(),
                pipeline: PipelinePin::Any,
                refs_stripped_decode: false,
                hints: false,
                detail: false,
                partition: CachePartitionDemand::default(),
                windows: Windows::UnknownHolds,
            },
            "a single-sample image: the prefill side takes the pixels, the decode side is stripped"
        );
        assert_eq!(
            PairDemands::new(false, true),
            PairDemands {
                prefill: true,
                decode: true,
                refs: false,
                context: ContextRequirements::default(),
                pipeline: PipelinePin::Any,
                refs_stripped_decode: false,
                hints: false,
                detail: false,
                partition: CachePartitionDemand::default(),
                windows: Windows::UnknownHolds,
            },
            "what the decode side cannot run without the encoder, the prefill side cannot either"
        );
        let stage = |mode| {
            WorkerSelectionStage::new(
                Arc::new(WorkerRegistry::new()),
                Arc::new(placing("round_robin")),
                mode,
                None,
            )
        };
        assert!(stage(WorkerSelectionMode::PrefillDecode).prefill_side_needs_vision(true));
        assert!(
            !stage(WorkerSelectionMode::EncodePrefillDecode).prefill_side_needs_vision(true),
            "the encode workers take the pixels"
        );
        assert!(!stage(WorkerSelectionMode::Regular).prefill_side_needs_vision(true));
        assert!(!stage(WorkerSelectionMode::PrefillDecode).prefill_side_needs_vision(false));

        let prefill = labeled_worker("grpc://127.0.0.1:9000", "m", WorkerType::Prefill, UNLABELED);
        let text_only = |url, role| labeled_worker(url, "m", role, NO_VISION_ENCODER);
        let decode = text_only("grpc://127.0.0.1:9001", WorkerType::Decode);
        let text_prefill = text_only("grpc://127.0.0.1:9002", WorkerType::Prefill);
        let image = PairDemands::new(true, false);
        assert!(image.vision_met_by(prefill.as_ref()));
        assert!(!image.vision_met_by(text_prefill.as_ref()));
        assert!(image.vision_met_by(decode.as_ref()));
        assert!(!PairDemands::new(true, true).vision_met_by(decode.as_ref()));
        assert!(prefill_vision_capable(decode.as_ref()));
        assert!(prefill_vision_capable(prefill.as_ref()));
        assert!(!prefill_vision_capable(text_prefill.as_ref()));
    }

    #[test]
    fn an_image_request_s_prefill_side_pairs_with_a_prefill_worker_with_a_vision_encoder() {
        let model_id = "test-model-vision-prefill-side";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            ("grpc://127.0.0.1:9010", WorkerType::Prefill, VISION_ENCODER),
            (
                "grpc://127.0.0.1:9011",
                WorkerType::Prefill,
                NO_VISION_ENCODER,
            ),
            ("grpc://127.0.0.1:9012", WorkerType::Prefill, UNLABELED),
            ("grpc://127.0.0.1:9020", WorkerType::Decode, VISION_ENCODER),
        ] {
            worker_registry
                .register(labeled_worker(url, model_id, worker_type, labels))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));
        let image = PairDemands::new(true, false);

        assert_eq!(
            prefill_workers(&stage, model_id, image),
            ["grpc://127.0.0.1:9010", "grpc://127.0.0.1:9012"],
            "the side goes to a prefill worker with the encoder or without a verdict"
        );
        assert_eq!(
            prefill_workers(&stage, model_id, PairDemands::default()),
            [
                "grpc://127.0.0.1:9010",
                "grpc://127.0.0.1:9011",
                "grpc://127.0.0.1:9012"
            ],
            "a text request uses every prefill worker"
        );

        let uniform = "test-model-vision-prefill-side-none";
        for (url, worker_type, labels) in [
            (
                "grpc://127.0.0.1:9030",
                WorkerType::Prefill,
                NO_VISION_ENCODER,
            ),
            ("grpc://127.0.0.1:9040", WorkerType::Decode, VISION_ENCODER),
        ] {
            worker_registry
                .register(labeled_worker(url, uniform, worker_type, labels))
                .unwrap();
        }
        let failure = stage
            .select_pd_pair(uniform, PlacementInputs::default(), None, None, image)
            .expect_err("no prefill worker with the encoder");
        assert!(
            matches!(failure, PdSelectionFailure::NoVisionCapablePrefill),
            "{failure:?}"
        );
        let response = stage.pd_selection_failure(uniform, failure, MediaDemands::NONE);
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "multimodal_not_supported"
        );
        assert_eq!(
            prefill_workers(&stage, uniform, PairDemands::default()),
            ["grpc://127.0.0.1:9030"]
        );

        let halved = "test-model-vision-prefill-side-no-decode";
        worker_registry
            .register(labeled_worker(
                "grpc://127.0.0.1:9050",
                halved,
                WorkerType::Prefill,
                NO_VISION_ENCODER,
            ))
            .unwrap();
        let failure = stage
            .select_pd_pair(halved, PlacementInputs::default(), None, None, image)
            .expect_err("no decode worker");
        assert!(
            matches!(
                &failure,
                PdSelectionFailure::Placement(failure)
                    if matches!(failure.verdict, PlacementFailure::NoCandidates)
            ),
            "{failure:?}"
        );
    }

    #[test]
    fn media_references_pair_with_a_vision_capable_prefill_worker() {
        const REFS: [(&str, &str); 2] = [
            ("mm_processor", "inprocess"),
            ("mm_media_ref_schemes", "http,https,data"),
        ];
        let refs_with = |verdict: &'static str| -> Vec<(&'static str, &'static str)> {
            let mut labels = REFS.to_vec();
            labels.push((smg_worker::labels::SUPPORTS_VISION_LABEL, verdict));
            labels
        };
        let model_id = "test-model-vision-prefill-refs";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            (
                "grpc://127.0.0.1:9060",
                WorkerType::Prefill,
                refs_with("true"),
            ),
            (
                "grpc://127.0.0.1:9061",
                WorkerType::Prefill,
                refs_with("false"),
            ),
            (
                "grpc://127.0.0.1:9062",
                WorkerType::Prefill,
                VISION_ENCODER.to_vec(),
            ),
            (
                "grpc://127.0.0.1:9070",
                WorkerType::Decode,
                refs_with("true"),
            ),
        ] {
            worker_registry
                .register(labeled_worker(url, model_id, worker_type, &labels))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));

        for _ in 0..6 {
            let (prefill, _, _) = stage
                .select_pd_pair(
                    model_id,
                    PlacementInputs {
                        candidate_filter: Some(ACCEPTS_MEDIA_REFS),
                        ..Default::default()
                    },
                    None,
                    None,
                    PairDemands::new(true, true),
                )
                .expect("a pair that processes references with the encoder");
            assert_eq!(prefill.url(), "grpc://127.0.0.1:9060");
        }
    }

    #[test]
    fn media_references_with_no_vision_capable_prefill_worker_that_takes_them_are_refused() {
        const REFS: [(&str, &str); 2] = [
            ("mm_processor", "inprocess"),
            ("mm_media_ref_schemes", "http,https,data"),
        ];
        let refs_with = |verdict: &'static str| -> Vec<(&'static str, &'static str)> {
            let mut labels = REFS.to_vec();
            labels.push((smg_worker::labels::SUPPORTS_VISION_LABEL, verdict));
            labels
        };
        let model_id = "test-model-vision-prefill-refs-refusal";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            (
                "grpc://127.0.0.1:9090",
                WorkerType::Prefill,
                refs_with("false"),
            ),
            (
                "grpc://127.0.0.1:9091",
                WorkerType::Prefill,
                VISION_ENCODER.to_vec(),
            ),
            (
                "grpc://127.0.0.1:9095",
                WorkerType::Decode,
                refs_with("true"),
            ),
        ] {
            worker_registry
                .register(labeled_worker(url, model_id, worker_type, &labels))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));

        let failure = stage
            .select_pd_pair(
                model_id,
                PlacementInputs {
                    candidate_filter: Some(ACCEPTS_MEDIA_REFS),
                    ..Default::default()
                },
                None,
                None,
                PairDemands::new(true, true).with_media_refs(true, PipelinePin::Any, false),
            )
            .expect_err("no prefill worker that takes references has the encoder");
        assert!(
            matches!(failure, PdSelectionFailure::NoVisionCapablePrefill),
            "the terminal refusal, not the unfiltered pool's verdict"
        );

        let (prefill, _, _) = stage
            .select_pd_pair(
                model_id,
                PlacementInputs::default(),
                None,
                None,
                PairDemands::new(true, true),
            )
            .expect("without references the prefill side pairs with the encoder");
        assert_eq!(prefill.url(), "grpc://127.0.0.1:9091");
    }

    #[tokio::test]
    async fn reselect_keeps_an_image_request_s_prefill_side_on_a_vision_capable_worker() {
        let model_id = "test-model-vision-prefill-reselect";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            ("grpc://127.0.0.1:9080", WorkerType::Prefill, VISION_ENCODER),
            (
                "grpc://127.0.0.1:9081",
                WorkerType::Prefill,
                NO_VISION_ENCODER,
            ),
            ("grpc://127.0.0.1:9090", WorkerType::Decode, VISION_ENCODER),
        ] {
            worker_registry
                .register(labeled_worker(url, model_id, worker_type, labels))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));
        let wire = grpc_wire(RuntimeType::Vllm);

        let stage = &stage;
        let prefill_workers = |needs_vision: bool| async move {
            let mut seen = HashMap::new();
            for _ in 0..8 {
                let mut ctx = dispatch_ctx(model_id, wire);
                ctx.routing.needs_vision = needs_vision;
                stage
                    .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                    .await
                    .expect("re-selection succeeds");
                match ctx.workers.expect("a pair is selected") {
                    WorkerSelection::Disaggregated { prefill, .. } => {
                        *seen.entry(prefill.url().to_string()).or_insert(0) += 1;
                    }
                    WorkerSelection::Single { .. } => panic!("expected a PD selection"),
                }
            }
            let mut urls: Vec<String> = seen.into_keys().collect();
            urls.sort();
            urls
        };
        assert_eq!(prefill_workers(true).await, ["grpc://127.0.0.1:9080"]);
        assert_eq!(
            prefill_workers(false).await,
            ["grpc://127.0.0.1:9080", "grpc://127.0.0.1:9081"]
        );
    }

    #[tokio::test]
    async fn execute_keeps_an_image_request_s_prefill_side_on_a_vision_capable_worker() {
        let registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            ("grpc://127.0.0.1:9100", WorkerType::Prefill, VISION_ENCODER),
            (
                "grpc://127.0.0.1:9101",
                WorkerType::Prefill,
                NO_VISION_ENCODER,
            ),
            ("grpc://127.0.0.1:9110", WorkerType::Decode, VISION_ENCODER),
        ] {
            registry
                .register(labeled_worker(url, "test-model", worker_type, labels))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&registry));

        let mut seen = HashMap::new();
        for _ in 0..4 {
            let mut ctx = prepared_ctx(Arc::clone(&registry), None);
            ctx.state.multimodal_intermediate = Some(image_intermediate(None));
            stage
                .execute(&mut ctx)
                .await
                .expect("a single-sample image request selects");
            match ctx.state.workers.as_ref().expect("a pair is selected") {
                WorkerSelection::Disaggregated { prefill, .. } => {
                    *seen.entry(prefill.url().to_string()).or_insert(0) += 1;
                }
                WorkerSelection::Single { .. } => panic!("expected a PD selection"),
            }
            let snapshot = ctx.state.routing_snapshot.as_ref().expect("snapshot");
            assert!(snapshot.needs_vision);
            assert!(!snapshot.decode_needs_vision);
        }
        assert_eq!(
            seen.into_keys().collect::<Vec<_>>(),
            ["grpc://127.0.0.1:9100"]
        );

        let mut seen = HashMap::new();
        for _ in 0..4 {
            let mut ctx = prepared_ctx(Arc::clone(&registry), None);
            stage
                .execute(&mut ctx)
                .await
                .expect("a text request selects");
            if let Some(WorkerSelection::Disaggregated { prefill, .. }) = ctx.state.workers.as_ref()
            {
                *seen.entry(prefill.url().to_string()).or_insert(0) += 1;
            }
            let snapshot = ctx.state.routing_snapshot.as_ref().expect("snapshot");
            assert!(!snapshot.needs_vision);
        }
        assert_eq!(
            seen.len(),
            2,
            "a text request uses the whole prefill pool: {seen:?}"
        );
    }

    #[tokio::test]
    async fn an_image_request_is_refused_when_no_prefill_worker_has_a_vision_encoder() {
        let registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            (
                "grpc://127.0.0.1:9120",
                WorkerType::Prefill,
                NO_VISION_ENCODER,
            ),
            ("grpc://127.0.0.1:9130", WorkerType::Decode, VISION_ENCODER),
        ] {
            registry
                .register(labeled_worker(url, "test-model", worker_type, labels))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&registry));

        let mut ctx = prepared_ctx(Arc::clone(&registry), None);
        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
        let response = stage
            .execute(&mut ctx)
            .await
            .expect_err("no prefill worker with the encoder");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "multimodal_not_supported"
        );

        let mut ctx = prepared_ctx(Arc::clone(&registry), None);
        stage
            .execute(&mut ctx)
            .await
            .expect("a text request selects");
        match ctx.state.workers.as_ref().expect("a pair is selected") {
            WorkerSelection::Disaggregated { prefill, .. } => {
                assert_eq!(prefill.url(), "grpc://127.0.0.1:9120");
            }
            WorkerSelection::Single { .. } => panic!("expected a PD selection"),
        }
    }

    #[tokio::test]
    async fn an_image_request_with_no_prefill_worker_is_unavailable_like_a_text_request() {
        let registry = Arc::new(WorkerRegistry::new());
        registry
            .register(labeled_worker(
                "grpc://127.0.0.1:9140",
                "test-model",
                WorkerType::Decode,
                NO_VISION_ENCODER,
            ))
            .unwrap();
        let stage = round_robin_pd_stage(Arc::clone(&registry));

        for image in [true, false] {
            let mut ctx = prepared_ctx(Arc::clone(&registry), None);
            if image {
                ctx.state.multimodal_intermediate = Some(image_intermediate(None));
            }
            let response = stage
                .execute(&mut ctx)
                .await
                .expect_err("no prefill worker is registered");
            assert_eq!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "image={image}"
            );
            assert_eq!(
                error::extract_error_code_from_response(&response),
                "no_available_workers",
                "image={image}"
            );
        }
    }

    #[test]
    fn an_overloaded_only_vision_capable_decode_worker_is_steered_to_not_refused() {
        let model_id = "test-model-vision-decode-overloaded";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            ("grpc://127.0.0.1:9200", WorkerType::Prefill, VISION_ENCODER),
            ("grpc://127.0.0.1:9210", WorkerType::Decode, VISION_ENCODER),
            (
                "grpc://127.0.0.1:9211",
                WorkerType::Decode,
                NO_VISION_ENCODER,
            ),
        ] {
            worker_registry
                .register(labeled_worker(url, model_id, worker_type, labels))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));
        let d1 = worker_registry
            .get_by_url("grpc://127.0.0.1:9210")
            .expect("registered");
        worker_registry.set_worker_overloaded(&d1, true);
        let demand = PairDemands::new(false, true);

        let (_, decode, _) = stage
            .select_pd_pair(model_id, PlacementInputs::default(), None, None, demand)
            .expect("steered to the only admitted decode worker");
        assert_eq!(decode.url(), "grpc://127.0.0.1:9210");
        let (_, decode, _) = stage
            .select_pd_pair(
                model_id,
                PlacementInputs::default(),
                None,
                None,
                PairDemands::default(),
            )
            .expect("a text request pairs with the idle decode worker");
        assert_eq!(decode.url(), "grpc://127.0.0.1:9211");

        worker_registry.set_overload_shed(true);
        let mode = WorkerSelectionMode::PrefillDecode;
        let policies = Arc::new(shedding(mode, PolicyConfig::RoundRobin, true));
        let stage = WorkerSelectionStage::new(worker_registry, policies, mode, None);
        let failure = stage
            .select_pd_pair(model_id, PlacementInputs::default(), None, None, demand)
            .expect_err("the admitted decode side is all-overloaded under shedding");
        let response = stage.pd_selection_failure(model_id, failure, MediaDemands::NONE);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "worker_overload_protection_shed"
        );
    }

    /// A stage for a test that sets its own engine: a registry keeps its first one.
    pub(super) fn stage_without_engine(
        registry: Arc<WorkerRegistry>,
        mode: WorkerSelectionMode,
    ) -> WorkerSelectionStage {
        WorkerSelectionStage::new(registry, Arc::new(engine_registry()), mode, None)
    }

    pub(super) fn regular_stage(registry: Arc<WorkerRegistry>) -> WorkerSelectionStage {
        WorkerSelectionStage::new(
            registry,
            Arc::new(placing("round_robin")),
            WorkerSelectionMode::Regular,
            None,
        )
    }

    pub(super) fn prepared_ctx(
        registry: Arc<WorkerRegistry>,
        accepted: Option<Instant>,
    ) -> RequestContext {
        let body = serde_json::json!({"model": "test-model", "text": "Hello"});
        prepared_ctx_of(registry, accepted, body)
    }

    pub(super) fn prepared_ctx_of(
        registry: Arc<WorkerRegistry>,
        accepted: Option<Instant>,
        body: serde_json::Value,
    ) -> RequestContext {
        let request: GenerateRequest = serde_json::from_value(body).unwrap();
        let components = Arc::new(SharedComponents {
            templates: Arc::new(Templates::new(Arc::new(TokenizerRegistry::new()))),
            tokenizer_registry: Arc::new(TokenizerRegistry::new()),
            worker_registry: registry,
            parser_resolver: utils::ParserResolver::disabled(),
            multimodal: None,
            tokenizer_autoload: true,
            tokenizer_load_failures: Arc::default(),
        });
        let mut ctx = RequestContext::for_generate(
            Arc::new(request),
            None,
            "test-model".to_string(),
            components,
        );
        ctx.state.preparation = Some(PreparationOutput::Generate {
            original_text: None,
            token_ids: vec![1, 2, 3],
        });
        let meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        ctx.input.tenant_request_meta = Some(match accepted {
            Some(accepted) => meta.with_extension(AcceptedAt::at(accepted)),
            None => meta,
        });
        ctx
    }

    #[tokio::test]
    async fn the_snapshot_keeps_the_text_only_without_token_ids_under_cache_aware() {
        let registry = Arc::new(WorkerRegistry::new());
        registry
            .register(regular_worker(
                "grpc://127.0.0.1:8831",
                "test-model",
                UNLABELED,
            ))
            .unwrap();
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(cache_aware(WorkerSelectionMode::Regular, &registry)),
            WorkerSelectionMode::Regular,
            None,
        );

        let mut ctx = prepared_ctx(Arc::clone(&registry), None);
        ctx.state.preparation = Some(PreparationOutput::Generate {
            original_text: Some("Hello".to_string()),
            token_ids: vec![1, 2, 3],
        });
        stage
            .execute(&mut ctx)
            .await
            .expect("a tokenized request selects");
        let snapshot = ctx.state.routing_snapshot.as_ref().expect("snapshot");
        assert!(
            snapshot.routing_text.is_none(),
            "the ids route (from the retained plan on a retry); the prompt is not copied: {:?}",
            snapshot.routing_text
        );

        let mut ctx = prepared_ctx(Arc::clone(&registry), None);
        ctx.state.preparation = Some(PreparationOutput::Generate {
            original_text: Some("Hello".to_string()),
            token_ids: Vec::new(),
        });
        stage
            .execute(&mut ctx)
            .await
            .expect("a text request selects");
        let snapshot = ctx.state.routing_snapshot.as_ref().expect("snapshot");
        assert_eq!(snapshot.routing_text.as_deref(), Some("Hello"));
    }

    #[tokio::test]
    async fn the_snapshot_keeps_the_rid_only_where_a_retry_reads_it() {
        use crate::config::types::RoutingKeyOverrideConfig;

        const RID: &str = "conv_t2_r1";
        async fn kept(stage: &WorkerSelectionStage) -> Option<String> {
            let mut ctx = prepared_ctx(Arc::clone(&stage.worker_registry), None);
            let RequestType::Generate(request) = &mut ctx.input.request_type else {
                panic!("a generate request");
            };
            Arc::make_mut(request).rid = Some(RID.to_owned());
            stage.execute(&mut ctx).await.expect("a selection");
            ctx.state.routing_snapshot.expect("the snapshot").rid
        }
        let registry = Arc::new(WorkerRegistry::new());
        registry
            .register(regular_worker(
                "grpc://127.0.0.1:8832",
                "test-model",
                UNLABELED,
            ))
            .unwrap();

        let unkeyed = regular_stage(Arc::clone(&registry));
        assert_eq!(unkeyed.policy_registry.derive_rid_key(Some(RID)), None);
        assert_eq!(kept(&unkeyed).await, None, "no retry reads it");

        let sticky = WorkerSelectionStage::new(
            registry,
            Arc::new(keyed(RoutingKeyOverrideConfig::default().assignment_mode)),
            WorkerSelectionMode::Regular,
            None,
        );
        let rid = kept(&sticky).await;
        assert_eq!(rid.as_deref(), Some(RID));
        assert_eq!(
            sticky.policy_registry.derive_rid_key(rid.as_deref()),
            Some("conv")
        );
    }

    #[tokio::test]
    async fn a_regular_request_is_checked_against_the_pools_window_floor() {
        const WORKERS: [&str; 2] = ["grpc://127.0.0.1:8841", "grpc://127.0.0.1:8842"];
        let registry = Arc::new(WorkerRegistry::new());
        let card = |window: u32| vec![ModelCard::new("test-model").with_context_length(window)];
        let workers =
            [(WORKERS[0], "true"), (WORKERS[1], "false")].map(|(url, vision)| -> Arc<dyn Worker> {
                let worker: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new(url)
                        .models(card(32_768))
                        .worker_type(WorkerType::Regular)
                        .runtime_type(RuntimeType::Vllm)
                        .connection_mode(ConnectionMode::Grpc)
                        .label(smg_worker::labels::SUPPORTS_VISION_LABEL, vision)
                        .health_config(no_health_check())
                        .build(),
                );
                registry.register(Arc::clone(&worker)).unwrap();
                worker
            });
        let stage = regular_stage(Arc::clone(&registry));
        let picks_of = |image: bool| {
            let (stage, registry) = (&stage, &registry);
            async move {
                let mut urls = Vec::new();
                for _ in 0..6 {
                    let mut ctx = prepared_ctx(Arc::clone(registry), None);
                    if image {
                        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
                    }
                    stage.execute(&mut ctx).await?;
                    match ctx.state.workers {
                        Some(WorkerSelection::Single { worker }) => {
                            urls.push(worker.url().to_string());
                        }
                        _ => panic!("a regular selection picks one worker"),
                    }
                }
                urls.sort();
                urls.dedup();
                Ok::<_, Response>(urls)
            }
        };
        let both = || Some(WORKERS.map(str::to_string).to_vec());
        let first = || Some(vec![WORKERS[0].to_string()]);

        assert_eq!(picks_of(false).await.ok(), both());

        assert_eq!(picks_of(true).await.ok(), first());

        workers[1].set_models(card(2));
        assert_eq!(picks_of(false).await.ok(), both());

        assert!(registry.refresh_models(&workers[1], card(1)));
        assert_eq!(picks_of(false).await.ok(), first());

        assert!(registry.refresh_models(&workers[0], card(1)));
        let refused = picks_of(false)
            .await
            .expect_err("no window holds the request");
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            error::extract_error_code_from_response(&refused),
            "context_length_exceeded"
        );
    }

    const NO_VISION_ENCODER: &[(&str, &str)] =
        &[(smg_worker::labels::SUPPORTS_VISION_LABEL, "false")];
    const VISION_ENCODER: &[(&str, &str)] = &[(smg_worker::labels::SUPPORTS_VISION_LABEL, "true")];
    const UNLABELED: &[(&str, &str)] = &[];

    /// A gRPC worker of `worker_type`, with `labels`.
    fn labeled_worker(
        url: &str,
        model_id: &str,
        worker_type: WorkerType,
        labels: &[(&str, &str)],
    ) -> Arc<dyn Worker> {
        labeled_worker_on(url, model_id, worker_type, labels, None)
    }

    fn labeled_worker_on(
        url: &str,
        model_id: &str,
        worker_type: WorkerType,
        labels: &[(&str, &str)],
        connector: Option<&str>,
    ) -> Arc<dyn Worker> {
        windowed_worker_on(url, model_id, worker_type, labels, connector, None)
    }

    pub(super) fn windowed_worker_on(
        url: &str,
        model_id: &str,
        worker_type: WorkerType,
        labels: &[(&str, &str)],
        connector: Option<&str>,
        window: Option<u32>,
    ) -> Arc<dyn Worker> {
        let card = ModelCard::new(model_id);
        let card = match window {
            Some(window) => card.with_context_length(window),
            None => card,
        };
        let mut builder = BasicWorkerBuilder::new(url)
            .model(card)
            .worker_type(worker_type)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check());
        if let Some(connector) = connector {
            builder = builder.kv_connector(connector);
        }
        for (key, value) in labels {
            builder = builder.label(*key, *value);
        }
        Arc::new(builder.build())
    }

    pub(super) fn round_robin_pd_stage(
        worker_registry: Arc<WorkerRegistry>,
    ) -> WorkerSelectionStage {
        WorkerSelectionStage::new(
            worker_registry,
            Arc::new(placing("round_robin")),
            WorkerSelectionMode::PrefillDecode,
            None,
        )
    }

    pub(super) fn image_intermediate(grid_key: Option<&str>) -> multimodal::MultimodalIntermediate {
        use llm_multimodal::{
            EncoderFieldLayouts, ImageDetail, ImageFrame, ImageSource, ModelSpecificValue,
            PlaceholderRange, PreprocessedEncoderInputs,
        };
        use ndarray::{ArrayD, IxDyn};

        use crate::routers::grpc::multimodal::{
            MediaBatch, MultimodalIntermediate, PrecomputedMultimodalIntermediate, PromptBinding,
        };

        let mut model_specific = HashMap::new();
        if let Some(key) = grid_key {
            model_specific.insert(
                key.to_string(),
                ModelSpecificValue::UintTensor {
                    data: vec![1, 2, 2],
                    shape: vec![1, 3],
                },
            );
        }
        MultimodalIntermediate::try_new(vec![PrecomputedMultimodalIntermediate {
            preprocessed: PreprocessedEncoderInputs {
                encoder_input: ArrayD::from_shape_vec(IxDyn(&[1, 1]), vec![1.0])
                    .unwrap()
                    .into(),
                feature_token_counts: vec![1],
                item_sizes: vec![(1, 1)],
                model_specific,
            },
            media: MediaBatch::Images(vec![Arc::new(ImageFrame::new(
                image::DynamicImage::new_rgb8(1, 1),
                bytes::Bytes::from_static(b"image"),
                ImageDetail::Auto,
                ImageSource::InlineBytes,
                "image-hash".to_string(),
            ))]),
            bindings: vec![PromptBinding {
                item_index: 0,
                prompt_ordinal: 0,
                structural: PlaceholderRange {
                    offset: 0,
                    length: 1,
                },
                patches: vec![],
            }],
            placeholder_token_id: Some(10),
            field_layouts: EncoderFieldLayouts::default(),
            keep_on_cpu_keys: vec![],
            encoder_input_key: None,
            video_timestamps: None,
        }])
        .unwrap()
    }

    fn decode_workers(
        stage: &WorkerSelectionStage,
        model_id: &str,
        needs_vision: bool,
    ) -> Vec<String> {
        let mut seen = HashMap::new();
        for _ in 0..12 {
            let (_, decode, _) = stage
                .select_pd_pair(
                    model_id,
                    PlacementInputs::default(),
                    None,
                    None,
                    PairDemands::new(false, needs_vision),
                )
                .expect("a pair");
            *seen.entry(decode.url().to_string()).or_insert(0) += 1;
        }
        let mut urls: Vec<String> = seen.into_keys().collect();
        urls.sort();
        urls
    }

    #[test]
    fn decode_needs_vision_only_for_what_a_stripped_decode_side_cannot_serve() {
        use openai_protocol::chat::ChatCompletionRequest;

        let chat = |n: Option<u32>| -> RequestType {
            let mut body = serde_json::json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}]
            });
            if let Some(n) = n {
                body["n"] = serde_json::json!(n);
            }
            let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
            RequestType::Chat(Arc::new(request))
        };
        let plain = image_intermediate(None);
        let gridded = image_intermediate(Some("image_grid_thw"));

        assert!(!decode_needs_vision(&chat(None), None, false), "text");
        assert!(
            !decode_needs_vision(&chat(Some(2)), None, false),
            "text with n > 1 recomputes a text prompt: no encoder needed"
        );
        assert!(
            decode_needs_vision(&chat(None), None, true),
            "media references are expanded by each side"
        );
        assert!(
            !decode_needs_vision(&chat(Some(1)), Some(&plain), false),
            "a single-sample image request takes the stripped side"
        );
        assert!(
            decode_needs_vision(&chat(Some(2)), Some(&plain), false),
            "a multimodal request with n > 1 recomputes the prompt on the decode side"
        );
        assert!(
            decode_needs_vision(&chat(None), Some(&gridded), false),
            "grid tensors are read by the decode side"
        );
        let plain_rope =
            image_intermediate(Some("image_grid_thw")).with_language_model_reads_grids(false);
        assert!(
            !decode_needs_vision(&chat(None), Some(&plain_rope), false),
            "grid tensors the language model does not read leave the stripped side"
        );
        assert!(
            decode_needs_vision(&chat(Some(2)), Some(&plain_rope), false),
            "n > 1 still recomputes the prompt on the decode side"
        );
    }

    #[test]
    fn disaggregated_modes_retain_decode_grid_demands() {
        use openai_protocol::chat::ChatCompletionRequest;

        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 2
        }))
        .unwrap();
        let request = RequestType::Chat(Arc::new(request));
        let gridded = image_intermediate(Some("image_grid_thw"));
        let stage = |mode| {
            WorkerSelectionStage::new(
                Arc::new(WorkerRegistry::new()),
                Arc::new(placing("round_robin")),
                mode,
                None,
            )
        };

        let pd = stage(WorkerSelectionMode::PrefillDecode);
        assert!(pd.decode_side_needs_vision(&request, Some(&gridded), false));
        assert!(pd.decode_side_needs_vision(&request, None, true));

        let epd = stage(WorkerSelectionMode::EncodePrefillDecode);
        assert!(
            epd.decode_side_needs_vision(&request, Some(&gridded), false),
            "grid metadata still needs the vision model on decode"
        );
        let plain_rope =
            image_intermediate(Some("image_grid_thw")).with_language_model_reads_grids(false);
        assert!(
            !epd.decode_side_needs_vision(&request, Some(&plain_rope), false),
            "grids the language model does not read need no vision model on decode"
        );
        assert!(!epd.decode_side_needs_vision(&request, None, true));
        assert!(!epd.decode_side_needs_vision(&request, None, false));

        let regular = stage(WorkerSelectionMode::Regular);
        assert!(!regular.decode_side_needs_vision(&request, Some(&gridded), false));
    }

    pub(super) fn refs_plan(reads_grids: bool) -> multimodal::MediaPlan {
        let mut plan = multimodal::MediaPlan::new([llm_multimodal::MediaContentPart::ImageUrl {
            url: "https://a/1.png".to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        }]);
        plan.set_language_model_reads_grids(reads_grids);
        plan
    }

    const PROCESSES_REFS: [(&str, &str); 2] = [
        ("mm_processor", "inprocess"),
        ("mm_media_ref_schemes", "http,https,data"),
    ];

    fn with_refs(labels: &[(&'static str, &'static str)]) -> Vec<(&'static str, &'static str)> {
        let mut labels = labels.to_vec();
        labels.extend(PROCESSES_REFS);
        labels
    }

    fn stripped_refs_registry(
        model_id: &str,
        vision_decode: bool,
        connector: Option<&str>,
    ) -> Arc<WorkerRegistry> {
        let registry = Arc::new(WorkerRegistry::new());
        let mut workers = vec![
            (
                "grpc://127.0.0.1:9020",
                WorkerType::Prefill,
                with_refs(VISION_ENCODER),
            ),
            (
                "grpc://127.0.0.1:9022",
                WorkerType::Decode,
                NO_VISION_ENCODER.to_vec(),
            ),
        ];
        if vision_decode {
            workers.push((
                "grpc://127.0.0.1:9021",
                WorkerType::Decode,
                with_refs(VISION_ENCODER),
            ));
        }
        for (url, worker_type, labels) in workers {
            registry
                .register(labeled_worker_on(
                    url,
                    model_id,
                    worker_type,
                    &labels,
                    connector,
                ))
                .unwrap();
        }
        registry
    }

    async fn selected_refs_decode_workers(
        registry: &Arc<WorkerRegistry>,
        plan: &multimodal::MediaPlan,
        n: u32,
    ) -> Result<(Vec<String>, bool, bool), Response> {
        let sampling = serde_json::json!({"n": n});
        let (pairs, decode_needs_vision, reads_grids) =
            selected_refs_pairs(registry, plan, sampling).await?;
        let mut urls: Vec<String> = pairs.into_iter().map(|(_, decode)| decode).collect();
        urls.sort();
        urls.dedup();
        Ok((urls, decode_needs_vision, reads_grids))
    }

    async fn selected_refs_pairs(
        registry: &Arc<WorkerRegistry>,
        plan: &multimodal::MediaPlan,
        sampling: serde_json::Value,
    ) -> Result<(Vec<(String, String)>, bool, bool), Response> {
        selected_refs_pairs_of(registry, plan, sampling, 3).await
    }

    async fn selected_refs_pairs_of(
        registry: &Arc<WorkerRegistry>,
        plan: &multimodal::MediaPlan,
        sampling: serde_json::Value,
        prompt_tokens: usize,
    ) -> Result<(Vec<(String, String)>, bool, bool), Response> {
        let stage = round_robin_pd_stage(Arc::clone(registry));
        selected_refs_pairs_on(&stage, registry, plan, sampling, prompt_tokens).await
    }

    async fn selected_refs_pairs_on(
        stage: &WorkerSelectionStage,
        registry: &Arc<WorkerRegistry>,
        plan: &multimodal::MediaPlan,
        sampling: serde_json::Value,
        prompt_tokens: usize,
    ) -> Result<(Vec<(String, String)>, bool, bool), Response> {
        let mut seen = HashMap::new();
        let mut answers = (true, true);
        for _ in 0..6 {
            let body = serde_json::json!({
                "model": "test-model",
                "text": "Hello",
                "sampling_params": sampling
            });
            let mut ctx = prepared_ctx_of(Arc::clone(registry), None, body);
            ctx.state.preparation = Some(PreparationOutput::Generate {
                original_text: None,
                token_ids: vec![7; prompt_tokens],
            });
            ctx.state.multimodal_refs = Some(plan.clone());
            stage.execute(&mut ctx).await?;
            match ctx.state.workers.as_ref().expect("a pair is selected") {
                WorkerSelection::Disaggregated {
                    prefill, decode, ..
                } => {
                    let pair = (prefill.url().to_string(), decode.url().to_string());
                    *seen.entry(pair).or_insert(0) += 1;
                }
                WorkerSelection::Single { .. } => panic!("expected a PD selection"),
            }
            let snapshot = ctx.state.routing_snapshot.as_ref().expect("snapshot");
            answers = (
                snapshot.decode_needs_vision,
                snapshot.language_model_reads_grids,
            );
        }
        let mut pairs: Vec<(String, String)> = seen.into_keys().collect();
        pairs.sort();
        Ok((pairs, answers.0, answers.1))
    }

    type PoolWorker<'a> = (
        u16,
        WorkerType,
        Vec<(&'static str, &'static str)>,
        Option<&'a str>,
        Option<u32>,
    );

    fn refs_pool(model_id: &str, workers: &[PoolWorker<'_>]) -> Arc<WorkerRegistry> {
        let registry = Arc::new(WorkerRegistry::new());
        for (port, worker_type, labels, connector, window) in workers {
            registry
                .register(windowed_worker_on(
                    &format!("grpc://127.0.0.1:{port}"),
                    model_id,
                    *worker_type,
                    labels,
                    *connector,
                    *window,
                ))
                .unwrap();
        }
        registry
    }

    fn pair_at(prefill: u16, decode: u16) -> (String, String) {
        (
            format!("grpc://127.0.0.1:{prefill}"),
            format!("grpc://127.0.0.1:{decode}"),
        )
    }

    #[tokio::test]
    async fn a_stripped_refs_fallback_pairs_with_a_prefill_that_returns_the_identity() {
        let nixl = Some(NIXL_CONNECTOR);
        let prefill = |port, connector| {
            (
                port,
                WorkerType::Prefill,
                with_refs(VISION_ENCODER),
                connector,
                None,
            )
        };
        let lm_only = (
            9022,
            WorkerType::Decode,
            NO_VISION_ENCODER.to_vec(),
            nixl,
            None,
        );
        let mixed = refs_pool(
            "test-model",
            &[prefill(9020, nixl), prefill(9023, None), lm_only.clone()],
        );
        let unconnected = refs_pool("test-model", &[prefill(9023, None), lm_only]);
        let plan = refs_plan(false);
        let single = || serde_json::json!({"n": 1});

        assert_eq!(
            selected_refs_pairs(&mixed, &plan, single())
                .await
                .ok()
                .map(|answer| answer.0),
            Some(vec![pair_at(9020, 9022)]),
            "the fallback pairs with the prefill on NIXL alone"
        );
        assert_eq!(
            selected_refs_pairs(&unconnected, &plan, single())
                .await
                .ok()
                .map(|answer| answer.0),
            Some(vec![pair_at(9023, 9022)]),
            "with no prefill on NIXL the pool is used as it is"
        );

        let windowed = |port, connector, window| {
            (
                port,
                WorkerType::Prefill,
                with_refs(VISION_ENCODER),
                connector,
                Some(window),
            )
        };
        let narrow_nixl = refs_pool(
            "test-model",
            &[
                windowed(9020, nixl, 64),
                windowed(9023, None, 4096),
                (
                    9022,
                    WorkerType::Decode,
                    NO_VISION_ENCODER.to_vec(),
                    nixl,
                    Some(4096),
                ),
                (
                    9024,
                    WorkerType::Decode,
                    with_refs(NO_VISION_ENCODER),
                    None,
                    Some(4096),
                ),
            ],
        );
        let Err(refusal) = selected_refs_pairs_of(&narrow_nixl, &plan, single(), 1000).await else {
            panic!("no NIXL pair holds the request");
        };
        assert_eq!(refusal.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            "context_length_exceeded"
        );

        let mooncake = |port: u16, worker_type, labels: Vec<(&'static str, &'static str)>| {
            let mut builder = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                .model(ModelCard::new("test-model").with_context_length(4096))
                .worker_type(worker_type)
                .runtime_type(RuntimeType::Vllm)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .kv_connector(MOONCAKE_CONNECTOR);
            if matches!(worker_type, WorkerType::Prefill) {
                builder = builder.kv_engine_id("engine-a");
            }
            for (key, value) in labels {
                builder = builder.label(key, value);
            }
            let worker: Arc<dyn Worker> = Arc::new(builder.build());
            worker
        };
        let with_mooncake = refs_pool(
            "test-model",
            &[
                windowed(9020, nixl, 64),
                (
                    9022,
                    WorkerType::Decode,
                    NO_VISION_ENCODER.to_vec(),
                    nixl,
                    Some(4096),
                ),
            ],
        );
        for worker in [
            mooncake(9025, WorkerType::Prefill, with_refs(VISION_ENCODER)),
            mooncake(9026, WorkerType::Decode, with_refs(NO_VISION_ENCODER)),
        ] {
            with_mooncake.register(worker).unwrap();
        }
        assert_eq!(
            selected_refs_pairs_of(&with_mooncake, &plan, single(), 1000)
                .await
                .ok()
                .map(|answer| answer.0),
            Some(vec![pair_at(9025, 9026)]),
            "the Mooncake pair serves the prompt"
        );

        let outage = refs_pool(
            "test-model",
            &[
                windowed(9020, nixl, 64),
                windowed(9023, None, 4096),
                (
                    9021,
                    WorkerType::Decode,
                    with_refs(VISION_ENCODER),
                    nixl,
                    Some(4096),
                ),
                (
                    9022,
                    WorkerType::Decode,
                    NO_VISION_ENCODER.to_vec(),
                    nixl,
                    Some(4096),
                ),
            ],
        );
        outage
            .get_by_url("grpc://127.0.0.1:9021")
            .expect("registered")
            .set_status(openai_protocol::worker::WorkerStatus::NotReady);
        let Err(refusal) = selected_refs_pairs_of(&outage, &plan, single(), 1000).await else {
            panic!("no ready pair serves the request");
        };
        assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            "no_available_workers"
        );

        let no_fallback = refs_pool(
            "test-model",
            &[
                prefill(9023, None),
                (
                    9021,
                    WorkerType::Decode,
                    with_refs(VISION_ENCODER),
                    nixl,
                    None,
                ),
                (
                    9022,
                    WorkerType::Decode,
                    NO_VISION_ENCODER.to_vec(),
                    nixl,
                    None,
                ),
            ],
        );
        no_fallback
            .get_by_url("grpc://127.0.0.1:9021")
            .expect("registered")
            .set_status(openai_protocol::worker::WorkerStatus::NotReady);
        let Err(refusal) = selected_refs_pairs(&no_fallback, &plan, single()).await else {
            panic!("the vision decode is down and no fallback is paired");
        };
        assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            "no_available_workers"
        );
    }

    #[tokio::test]
    async fn a_moriio_decode_is_no_fallback_for_a_stripped_refs_side() {
        use smg_worker::identity::basic::MORIIO_CONNECTOR;

        let nixl = Some(NIXL_CONNECTOR);
        let registry = refs_pool(
            "test-model",
            &[
                (
                    9020,
                    WorkerType::Prefill,
                    with_refs(VISION_ENCODER),
                    nixl,
                    None,
                ),
                (
                    9021,
                    WorkerType::Decode,
                    with_refs(VISION_ENCODER),
                    nixl,
                    None,
                ),
                (
                    9027,
                    WorkerType::Decode,
                    with_refs(NO_VISION_ENCODER),
                    Some(MORIIO_CONNECTOR),
                    None,
                ),
            ],
        );
        registry
            .get_by_url("grpc://127.0.0.1:9021")
            .expect("registered")
            .set_status(openai_protocol::worker::WorkerStatus::NotReady);
        let stage = off_pairing_pd_stage(Arc::clone(&registry));
        let sampling = serde_json::json!({"n": 1});
        let Err(refusal) =
            selected_refs_pairs_on(&stage, &registry, &refs_plan(false), sampling.clone(), 3).await
        else {
            panic!("no decode the dispatch accepts is ready");
        };
        assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            "no_available_workers"
        );

        registry
            .register(labeled_worker_on(
                "grpc://127.0.0.1:9022",
                "test-model",
                WorkerType::Decode,
                NO_VISION_ENCODER,
                nixl,
            ))
            .unwrap();
        assert_eq!(
            selected_refs_pairs_on(&stage, &registry, &refs_plan(false), sampling, 3)
                .await
                .ok()
                .map(|answer| answer.0),
            Some(vec![pair_at(9020, 9022)]),
            "the fallback is placed on the NIXL decode alone"
        );

        let narrow = refs_pool(
            "test-model",
            &[
                (
                    9020,
                    WorkerType::Prefill,
                    with_refs(VISION_ENCODER),
                    nixl,
                    Some(4096),
                ),
                (
                    9022,
                    WorkerType::Decode,
                    NO_VISION_ENCODER.to_vec(),
                    nixl,
                    Some(64),
                ),
                (
                    9027,
                    WorkerType::Decode,
                    with_refs(NO_VISION_ENCODER),
                    Some(MORIIO_CONNECTOR),
                    Some(4096),
                ),
            ],
        );
        let narrow_stage = off_pairing_pd_stage(Arc::clone(&narrow));
        let Err(refusal) = selected_refs_pairs_on(
            &narrow_stage,
            &narrow,
            &refs_plan(false),
            serde_json::json!({"n": 1}),
            1000,
        )
        .await
        else {
            panic!("no pair the fallback may use holds the prompt");
        };
        assert_eq!(refusal.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            "context_length_exceeded"
        );
    }

    fn off_pairing_pd_stage(worker_registry: Arc<WorkerRegistry>) -> WorkerSelectionStage {
        let policies =
            engine_registry().with_pd_pairing_mode(smg_worker::settings::PdPairingMode::Off);
        stock_engine_on(&policies, "round_robin");
        WorkerSelectionStage::new(
            worker_registry,
            Arc::new(policies),
            WorkerSelectionMode::PrefillDecode,
            None,
        )
    }

    #[tokio::test]
    async fn a_stalled_vision_decode_keeps_the_preference_while_no_fallback_holds_the_request() {
        use smg_worker::runtime::StallReason;

        let nixl = Some(NIXL_CONNECTOR);
        let pool = |nixl_prefill_window| {
            let registry = refs_pool(
                "test-model",
                &[
                    (
                        9020,
                        WorkerType::Prefill,
                        with_refs(VISION_ENCODER),
                        nixl,
                        Some(nixl_prefill_window),
                    ),
                    (
                        9023,
                        WorkerType::Prefill,
                        with_refs(VISION_ENCODER),
                        None,
                        Some(4096),
                    ),
                    (
                        9021,
                        WorkerType::Decode,
                        with_refs(VISION_ENCODER),
                        nixl,
                        Some(4096),
                    ),
                    (
                        9022,
                        WorkerType::Decode,
                        NO_VISION_ENCODER.to_vec(),
                        nixl,
                        Some(4096),
                    ),
                ],
            );
            registry
                .get_by_url("grpc://127.0.0.1:9021")
                .expect("registered")
                .set_stall(Some(StallReason::Wedged));
            registry
        };
        let plan = refs_plan(false);
        let single = || serde_json::json!({"n": 1});

        assert_eq!(
            selected_refs_pairs_of(&pool(64), &plan, single(), 1000)
                .await
                .ok()
                .map(|answer| answer.0),
            Some(vec![pair_at(9023, 9021)]),
            "the fallback's NIXL prefill is too narrow: the stalled vision decode serves"
        );
        assert_eq!(
            selected_refs_pairs_of(&pool(4096), &plan, single(), 1000)
                .await
                .ok()
                .map(|answer| answer.0),
            Some(vec![pair_at(9020, 9022)]),
            "a fallback that holds the request takes it over the stalled decode"
        );
        let down = pool(4096);
        down.get_by_url("grpc://127.0.0.1:9020")
            .expect("registered")
            .set_status(openai_protocol::worker::WorkerStatus::NotReady);
        assert_eq!(
            selected_refs_pairs_of(&down, &plan, single(), 1000)
                .await
                .ok()
                .map(|answer| answer.0),
            Some(vec![pair_at(9023, 9021)]),
            "the fallback's prefill is down: the stalled vision decode serves"
        );
    }

    #[tokio::test]
    async fn a_retry_judges_a_stripped_refs_prompt_by_membership_not_its_ledger() {
        use crate::routers::grpc::context::{PreparationOutput, RequestType};

        let model_id = "test-model-stripped-refs-ledger";
        let nixl = Some(NIXL_CONNECTOR);
        let registry = refs_pool(
            model_id,
            &[
                (
                    9020,
                    WorkerType::Prefill,
                    with_refs(VISION_ENCODER),
                    nixl,
                    Some(4096),
                ),
                (
                    9028,
                    WorkerType::Prefill,
                    with_refs(VISION_ENCODER),
                    nixl,
                    Some(4096),
                ),
                (
                    9021,
                    WorkerType::Decode,
                    with_refs(VISION_ENCODER),
                    nixl,
                    Some(64),
                ),
                (
                    9022,
                    WorkerType::Decode,
                    NO_VISION_ENCODER.to_vec(),
                    nixl,
                    Some(4096),
                ),
            ],
        );
        let stage = round_robin_pd_stage(Arc::clone(&registry));
        let mut ctx = dispatch_ctx(
            model_id,
            WireConstraint {
                requires_media_refs: true,
                ..grpc_wire(RuntimeType::Vllm)
            },
        );
        ctx.routing.needs_vision = true;
        ctx.routing.decode_needs_vision = true;
        ctx.routing.language_model_reads_grids = false;
        ctx.routing.context_requirements = ContextRequirements::new(
            &PreparationOutput::Generate {
                original_text: None,
                token_ids: vec![7; 1000],
            },
            &RequestType::Completion(Arc::new(
                serde_json::from_value(serde_json::json!({
                    "model": model_id,
                    "prompt": "hi",
                    "max_tokens": 1,
                }))
                .expect("a completion request"),
            )),
        );
        stage
            .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
            .await
            .expect("the fallback holds the prompt");
        let fallback = match ctx.workers.as_ref().expect("a pair is selected") {
            WorkerSelection::Disaggregated { decode, .. } => {
                assert_eq!(decode.url(), "grpc://127.0.0.1:9022");
                Arc::clone(decode.worker())
            }
            WorkerSelection::Single { .. } => panic!("expected a PD selection"),
        };
        let mut failure = error::internal_error("engine_failure", "engine failure");
        mark_upstream_answer(&mut failure);
        let pool = registry.get_by_model(model_id);
        ctx.ledger
            .settle(&mut failure, std::iter::once(&fallback), pool.iter());

        let refusal = stage
            .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
            .await
            .expect_err("the fallback decode is tried and the vision decode too narrow");
        assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn a_vision_decode_holds_the_fallback_back_only_while_it_is_ready() {
        let registry = stripped_refs_registry("test-model", true, Some(NIXL_CONNECTOR));
        let vision = registry
            .get_by_url("grpc://127.0.0.1:9021")
            .expect("registered");
        let plan = refs_plan(false);

        registry.set_worker_overloaded(&vision, true);
        let Ok(overloaded) = selected_refs_decode_workers(&registry, &plan, 1).await else {
            panic!("an overloaded vision decode serves the request");
        };
        assert_eq!(
            overloaded.0,
            vec!["grpc://127.0.0.1:9021".to_string()],
            "an overloaded but ready vision decode stays preferred"
        );

        registry.set_worker_overloaded(&vision, false);
        vision.set_status(openai_protocol::worker::WorkerStatus::NotReady);
        let Ok(down) = selected_refs_decode_workers(&registry, &plan, 1).await else {
            panic!("the fallback serves the request");
        };
        assert_eq!(
            down.0,
            vec!["grpc://127.0.0.1:9022".to_string()],
            "a vision decode that is not ready leaves the request to the fallback"
        );
    }

    #[tokio::test]
    async fn a_vision_decode_holds_the_fallback_back_only_for_a_request_it_holds() {
        let nixl = Some(NIXL_CONNECTOR);
        let registry = refs_pool(
            "test-model",
            &[
                (
                    9020,
                    WorkerType::Prefill,
                    with_refs(VISION_ENCODER),
                    nixl,
                    Some(4096),
                ),
                (
                    9021,
                    WorkerType::Decode,
                    with_refs(VISION_ENCODER),
                    nixl,
                    Some(64),
                ),
                (
                    9022,
                    WorkerType::Decode,
                    NO_VISION_ENCODER.to_vec(),
                    nixl,
                    Some(4096),
                ),
            ],
        );
        let plan = refs_plan(false);
        let budget = |tokens: u32| serde_json::json!({"n": 1, "max_new_tokens": tokens});

        assert_eq!(
            selected_refs_pairs(&registry, &plan, budget(1))
                .await
                .ok()
                .map(|answer| answer.0),
            Some(vec![pair_at(9020, 9021)]),
            "a request the vision decode holds keeps the preference"
        );
        assert_eq!(
            selected_refs_pairs(&registry, &plan, budget(1000))
                .await
                .ok()
                .map(|answer| answer.0),
            Some(vec![pair_at(9020, 9022)]),
            "a request too long for the vision decode goes to the wider fallback"
        );
    }

    #[tokio::test]
    async fn a_stripped_refs_decode_side_falls_back_to_a_language_model_only_worker() {
        let nixl = Some(NIXL_CONNECTOR);
        let mixed = stripped_refs_registry("test-model", true, nixl);
        let lm_only = stripped_refs_registry("test-model", false, nixl);
        let unconnected = stripped_refs_registry("test-model", false, None);
        let unread = refs_plan(false);
        let read = refs_plan(true);

        let Ok(mixed_pick) = selected_refs_decode_workers(&mixed, &unread, 1).await else {
            panic!("a mixed decode pool serves the request");
        };
        assert_eq!(
            mixed_pick,
            (vec!["grpc://127.0.0.1:9021".to_string()], true, false),
            "the decode worker with the encoder stays preferred"
        );
        let Ok(fallback) = selected_refs_decode_workers(&lm_only, &unread, 1).await else {
            panic!("a pool of language-model-only decode workers serves the request");
        };
        assert_eq!(
            fallback,
            (vec!["grpc://127.0.0.1:9022".to_string()], true, false),
            "the language-model-only decode worker is the fallback"
        );

        for (name, registry, plan, n) in [
            ("the language model reads the grids", &lm_only, &read, 1),
            ("two samples", &lm_only, &unread, 2),
            (
                "a connector that returns no identity",
                &unconnected,
                &unread,
                1,
            ),
        ] {
            let Err(refusal) = selected_refs_decode_workers(registry, plan, n).await else {
                panic!("{name}: no decode worker takes the references");
            };
            assert_eq!(
                error::extract_error_code_from_response(&refusal),
                "no_media_ref_capable_worker",
                "{name}"
            );
        }
    }

    async fn reselected_refs_decode_workers(
        stage: &WorkerSelectionStage,
        model_id: &str,
        language_model_reads_grids: bool,
    ) -> Result<Vec<String>, Response> {
        let mut seen = HashMap::new();
        for _ in 0..8 {
            let mut ctx = dispatch_ctx(
                model_id,
                WireConstraint {
                    requires_media_refs: true,
                    ..grpc_wire(RuntimeType::Vllm)
                },
            );
            ctx.routing.needs_vision = true;
            ctx.routing.decode_needs_vision = true;
            ctx.routing.language_model_reads_grids = language_model_reads_grids;
            stage.reselect(&mut ctx, &retained_plan(&[1, 2, 3])).await?;
            match ctx.workers.expect("a pair is selected") {
                WorkerSelection::Disaggregated { decode, .. } => {
                    *seen.entry(decode.url().to_string()).or_insert(0) += 1;
                }
                WorkerSelection::Single { .. } => panic!("expected a PD selection"),
            }
        }
        let mut urls: Vec<String> = seen.into_keys().collect();
        urls.sort();
        Ok(urls)
    }

    #[tokio::test]
    async fn reselect_keeps_the_fallback_of_a_stripped_refs_decode_side() {
        let model_id = "test-model-stripped-refs-reselect";
        let nixl = Some(NIXL_CONNECTOR);
        let mixed = round_robin_pd_stage(stripped_refs_registry(model_id, true, nixl));
        let lm_only = round_robin_pd_stage(stripped_refs_registry(model_id, false, nixl));
        let unconnected = round_robin_pd_stage(stripped_refs_registry(model_id, false, None));

        assert_eq!(
            reselected_refs_decode_workers(&mixed, model_id, false)
                .await
                .ok(),
            Some(vec!["grpc://127.0.0.1:9021".to_string()]),
            "the decode worker with the encoder stays preferred"
        );
        assert_eq!(
            reselected_refs_decode_workers(&lm_only, model_id, false)
                .await
                .ok(),
            Some(vec!["grpc://127.0.0.1:9022".to_string()]),
            "the language-model-only decode worker is the fallback"
        );
        for (name, stage, reads) in [
            ("a side whose model reads the grids", &lm_only, true),
            (
                "a pool on a connector that returns no identity",
                &unconnected,
                false,
            ),
        ] {
            let Err(refusal) = reselected_refs_decode_workers(stage, model_id, reads).await else {
                panic!("{name}: no fallback");
            };
            assert_eq!(
                error::extract_error_code_from_response(&refusal),
                "no_media_ref_capable_worker",
                "{name}: a retryable 503, as before the fallback existed"
            );
        }
    }

    #[test]
    fn a_stripped_decode_side_takes_a_hinted_request_its_prefill_applies() {
        let model_id = "test-model-hinted-stripped";
        let nixl = Some(NIXL_CONNECTOR);
        let mut prefill_labels = VISION_ENCODER.to_vec();
        prefill_labels.extend([
            ("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR),
            ("mm_media_ref_schemes", "http,https,data"),
            ("mm_item_hints", "true"),
        ]);
        let prefill = labeled_worker_on(
            "grpc://127.0.0.1:9950",
            model_id,
            WorkerType::Prefill,
            &prefill_labels,
            nixl,
        );
        let decode_at = |url: &str| {
            labeled_worker_on(url, model_id, WorkerType::Decode, NO_VISION_ENCODER, nixl)
        };
        let decode = decode_at("grpc://127.0.0.1:9951");

        let media = MediaDemands {
            media_refs: true,
            vision: true,
            pipeline: PipelinePin::Any,
            refs_stripped_decode: true,
            hints: true,
            detail: false,
        };
        assert!(
            media.accepts_refs(prefill.as_ref()),
            "the prefill applies the hints"
        );
        assert!(
            media.accepts_refs(decode.as_ref()),
            "the stripped decode takes hinted references it never sees"
        );
        assert!(
            !media
                .with_refs_stripped_decode(false)
                .accepts_refs(decode.as_ref()),
            "a decode side that is not stripped must apply the hints itself"
        );
        let pair = PairDemands::new(true, true)
            .with_media_refs(true, PipelinePin::Any, true)
            .with_refs_stripped_decode(true);
        assert!(pair.takes_refs(prefill.as_ref()));
        assert!(pair.takes_refs(decode.as_ref()));

        let hinted = multimodal::MediaPlan::new([llm_multimodal::MediaContentPart::ImageUrl {
            url: "https://a/1.png".to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel: Some(504),
        }]);
        let selection = WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill: Arc::clone(&prefill),
            decode: Arc::clone(&decode).into(),
            runtime_type: RuntimeType::Vllm,
        };
        assert!(
            multimodal::ensure_selection_supports_media_refs(
                &selection,
                &hinted,
                PipelinePin::Any,
                true
            )
            .is_ok(),
            "the backstop judges the prefill alone"
        );

        let wire = WireConstraint {
            requires_media_refs: true,
            hints: true,
            ..grpc_wire(RuntimeType::Vllm)
        };
        let other = decode_at("grpc://127.0.0.1:9952");
        assert!(
            takes_the_built_request(decode.as_ref(), other.as_ref(), model_id, wire, true),
            "a second ask moves the stripped side to another language-model-only decode"
        );
    }

    #[test]
    fn the_stripped_side_exempts_a_vllm_language_model_only_decode_worker_alone() {
        let model_id = "test-model-stripped-refs-exemption";
        let demands = MediaDemands {
            media_refs: true,
            vision: true,
            pipeline: PipelinePin::Any,
            refs_stripped_decode: true,
            hints: false,
            detail: false,
        };
        let on = |runtime: RuntimeType,
                  worker_type: WorkerType,
                  labels: &[(&str, &str)],
                  connector: Option<&str>| {
            let mut builder = BasicWorkerBuilder::new("grpc://127.0.0.1:9060")
                .model(ModelCard::new(model_id))
                .worker_type(worker_type)
                .runtime_type(runtime)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check());
            if let Some(connector) = connector {
                builder = builder.kv_connector(connector);
            }
            for (key, value) in labels {
                builder = builder.label(*key, *value);
            }
            let worker: Arc<dyn Worker> = Arc::new(builder.build());
            worker
        };
        let of = |runtime, worker_type, labels: &[(&str, &str)]| {
            on(runtime, worker_type, labels, Some(NIXL_CONNECTOR))
        };
        let vllm_decode = of(RuntimeType::Vllm, WorkerType::Decode, NO_VISION_ENCODER);
        assert!(
            demands.exempts(vllm_decode.as_ref()),
            "a vLLM language-model-only decode worker is exempt"
        );
        assert!(
            demands.accepts_refs(vllm_decode.as_ref()),
            "and so takes the references it never sees"
        );
        assert!(
            !demands
                .with_refs_stripped_decode(false)
                .accepts_refs(vllm_decode.as_ref()),
            "a side that is not stripped sends the worker the references"
        );
        for (name, worker) in [
            (
                "an SGLang decode worker",
                of(RuntimeType::Sglang, WorkerType::Decode, NO_VISION_ENCODER),
            ),
            (
                "a prefill worker",
                of(RuntimeType::Vllm, WorkerType::Prefill, NO_VISION_ENCODER),
            ),
            (
                "a decode worker with the encoder",
                of(RuntimeType::Vllm, WorkerType::Decode, VISION_ENCODER),
            ),
            (
                "a decode worker on a connector that returns no identity",
                on(
                    RuntimeType::Vllm,
                    WorkerType::Decode,
                    NO_VISION_ENCODER,
                    None,
                ),
            ),
            (
                "a decode worker on Mooncake, whose prefill may have no engine id",
                on(
                    RuntimeType::Vllm,
                    WorkerType::Decode,
                    NO_VISION_ENCODER,
                    Some(MOONCAKE_CONNECTOR),
                ),
            ),
        ] {
            assert!(!demands.exempts(worker.as_ref()), "{name}");
            assert!(!demands.accepts_refs(worker.as_ref()), "{name}");
        }
    }

    #[tokio::test]
    async fn execute_keeps_references_off_a_language_model_only_decode_worker_of_another_runtime() {
        let registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            (
                "grpc://127.0.0.1:9070",
                WorkerType::Prefill,
                vec![
                    ("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR),
                    ("mm_media_ref_schemes", "http,https,data"),
                    (smg_worker::labels::SUPPORTS_VISION_LABEL, "true"),
                ],
            ),
            (
                "grpc://127.0.0.1:9071",
                WorkerType::Decode,
                NO_VISION_ENCODER.to_vec(),
            ),
        ] {
            let mut builder = BasicWorkerBuilder::new(url)
                .model(ModelCard::new("test-model"))
                .worker_type(worker_type)
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check());
            for (key, value) in labels {
                builder = builder.label(key, value);
            }
            registry.register(Arc::new(builder.build())).unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&registry));
        let mut ctx = prepared_ctx(Arc::clone(&registry), None);
        ctx.state.multimodal_refs = Some(refs_plan(false));
        let Err(refusal) = stage.execute(&mut ctx).await else {
            panic!("the decode worker takes no references");
        };
        assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            "no_media_ref_capable_worker"
        );
        assert!(ctx.state.workers.is_none());
    }

    #[test]
    fn a_stripped_refs_side_whose_decode_pool_is_down_is_answered_as_a_text_request() {
        let model_id = "test-model-stripped-refs-decode-down";
        let registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            (
                "grpc://127.0.0.1:9030",
                WorkerType::Prefill,
                // A prefill that applies hints, so a hinted request's verdict is the decode side's.
                {
                    let mut labels = with_refs(VISION_ENCODER);
                    labels.push(("mm_item_hints", "true"));
                    labels
                },
            ),
            (
                "grpc://127.0.0.1:9031",
                WorkerType::Decode,
                NO_VISION_ENCODER.to_vec(),
            ),
        ] {
            registry
                .register(labeled_worker_on(
                    url,
                    model_id,
                    worker_type,
                    &labels,
                    Some(NIXL_CONNECTOR),
                ))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&registry));
        let verdict = |refs_stripped_decode: bool, hints: bool| {
            let demands = MediaDemands {
                media_refs: true,
                vision: true,
                pipeline: PipelinePin::Any,
                refs_stripped_decode,
                hints,
                detail: false,
            };
            let admitted = |worker: &dyn Worker| {
                demands.accepts_refs(worker) && worker.url() != "grpc://127.0.0.1:9031"
            };
            let response = stage
                .select_pd_pair(
                    model_id,
                    PlacementInputs {
                        candidate_filter: Some(&admitted),
                        ..Default::default()
                    },
                    None,
                    None,
                    PairDemands::new(true, false)
                        .with_media_refs(true, PipelinePin::Any, hints)
                        .with_refs_stripped_decode(refs_stripped_decode),
                )
                .map_err(|failure| stage.pd_selection_failure(model_id, failure, demands))
                .expect_err("no decode worker is left");
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            error::extract_error_code_from_response(&response).to_string()
        };
        assert_eq!(
            verdict(true, false),
            "no_available_workers",
            "an exempt decode worker counts as taking the references"
        );
        assert_eq!(
            verdict(true, true),
            "no_available_workers",
            "and as applying their hints, which reach the prefill alone"
        );
        assert_eq!(
            verdict(false, false),
            "no_media_ref_capable_worker",
            "a side that is not stripped needs a decode worker that processes them"
        );
    }

    #[tokio::test]
    async fn encode_prefill_decode_mode_keeps_the_references_predicate_on_its_decode_side() {
        let model_id = "test-model";
        let registry = stripped_refs_registry(model_id, true, Some(NIXL_CONNECTOR));
        let stage = |mode| {
            WorkerSelectionStage::new(Arc::clone(&registry), Arc::new(in_turns(mode)), mode, None)
        };
        let pd = stage(WorkerSelectionMode::PrefillDecode);
        let epd = stage(WorkerSelectionMode::EncodePrefillDecode);
        let regular = stage(WorkerSelectionMode::Regular);
        assert!(
            pd.refs_stripped_decode(true, false),
            "prefill/decode mode strips the side"
        );
        assert!(
            !epd.refs_stripped_decode(true, false),
            "encode/prefill/decode mode does not"
        );
        assert!(
            !regular.refs_stripped_decode(true, false),
            "regular mode has no decode side"
        );

        let ctx = prepared_ctx(Arc::clone(&registry), None);
        let prep = ctx.state.preparation.as_ref().expect("prepared");
        let plan = refs_plan(false);
        let gathered = |stage: &WorkerSelectionStage| {
            let inputs = SelectionInputs::gather(
                stage,
                &ctx.input,
                prep,
                None,
                Some(&plan),
                MediaRefSelection {
                    pipeline: PipelinePin::Any,
                    hints: false,
                    detail: false,
                },
                false,
            );
            (
                inputs.demand.refs_stripped_decode,
                inputs.media.refs_stripped_decode,
                inputs.snapshot(|| false, None).language_model_reads_grids,
            )
        };
        assert_eq!(gathered(&pd), (true, true, false));
        assert_eq!(
            gathered(&epd),
            (false, false, true),
            "outside prefill/decode mode the snapshot keeps the answer that keeps the refusal"
        );
        assert_eq!(gathered(&regular), (false, false, true));
        let lmo_decode = labeled_worker(
            "grpc://127.0.0.1:9022",
            model_id,
            WorkerType::Decode,
            NO_VISION_ENCODER,
        );
        let inputs = SelectionInputs::gather(
            &epd,
            &ctx.input,
            prep,
            None,
            Some(&plan),
            MediaRefSelection {
                pipeline: PipelinePin::Any,
                hints: false,
                detail: false,
            },
            false,
        );
        assert!(
            !inputs.media.accepts_refs(lmo_decode.as_ref()),
            "a decode worker that processes no references is no candidate"
        );

        assert_eq!(
            reselected_refs_decode_workers(&epd, model_id, false)
                .await
                .ok(),
            Some(vec!["grpc://127.0.0.1:9021".to_string()])
        );
    }

    #[test]
    fn a_vision_demanding_decode_side_pairs_with_a_vision_capable_decode_worker() {
        let model_id = "test-model-vision-decode-side";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            ("grpc://127.0.0.1:8900", WorkerType::Prefill, VISION_ENCODER),
            ("grpc://127.0.0.1:8910", WorkerType::Decode, VISION_ENCODER),
            (
                "grpc://127.0.0.1:8911",
                WorkerType::Decode,
                NO_VISION_ENCODER,
            ),
            ("grpc://127.0.0.1:8912", WorkerType::Decode, UNLABELED),
        ] {
            worker_registry
                .register(labeled_worker(url, model_id, worker_type, labels))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));

        assert_eq!(
            decode_workers(&stage, model_id, true),
            ["grpc://127.0.0.1:8910", "grpc://127.0.0.1:8912"],
            "the side goes to a decode worker with the encoder or without a verdict"
        );
        assert_eq!(
            decode_workers(&stage, model_id, false),
            [
                "grpc://127.0.0.1:8910",
                "grpc://127.0.0.1:8911",
                "grpc://127.0.0.1:8912"
            ],
            "a text or single-sample image request uses every decode worker"
        );

        let uniform = "test-model-vision-decode-side-none";
        for (url, worker_type, labels) in [
            ("grpc://127.0.0.1:8920", WorkerType::Prefill, VISION_ENCODER),
            (
                "grpc://127.0.0.1:8930",
                WorkerType::Decode,
                NO_VISION_ENCODER,
            ),
        ] {
            worker_registry
                .register(labeled_worker(url, uniform, worker_type, labels))
                .unwrap();
        }
        assert_eq!(
            decode_workers(&stage, uniform, true),
            ["grpc://127.0.0.1:8930"],
            "dispatch, not selection, refuses a pool with no such worker"
        );
    }

    #[test]
    fn media_references_pair_with_a_vision_capable_decode_worker() {
        const REFS: [(&str, &str); 2] = [
            ("mm_processor", "inprocess"),
            ("mm_media_ref_schemes", "http,https,data"),
        ];
        let refs_with = |verdict: &'static str| -> Vec<(&'static str, &'static str)> {
            let mut labels = REFS.to_vec();
            labels.push((smg_worker::labels::SUPPORTS_VISION_LABEL, verdict));
            labels
        };
        let model_id = "test-model-vision-decode-refs";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            (
                "grpc://127.0.0.1:8940",
                WorkerType::Prefill,
                refs_with("true"),
            ),
            (
                "grpc://127.0.0.1:8950",
                WorkerType::Decode,
                refs_with("true"),
            ),
            (
                "grpc://127.0.0.1:8951",
                WorkerType::Decode,
                refs_with("false"),
            ),
            (
                "grpc://127.0.0.1:8952",
                WorkerType::Decode,
                VISION_ENCODER.to_vec(),
            ),
        ] {
            worker_registry
                .register(labeled_worker(url, model_id, worker_type, &labels))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));

        for _ in 0..6 {
            let (_, decode, _) = stage
                .select_pd_pair(
                    model_id,
                    PlacementInputs {
                        candidate_filter: Some(ACCEPTS_MEDIA_REFS),
                        ..Default::default()
                    },
                    None,
                    None,
                    PairDemands::new(false, true),
                )
                .expect("a pair that processes references with the encoder");
            assert_eq!(decode.url(), "grpc://127.0.0.1:8950");
        }
    }

    #[tokio::test]
    async fn reselect_keeps_a_vision_demanding_decode_side_on_a_vision_capable_worker() {
        let model_id = "test-model-vision-decode-reselect";
        let worker_registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            ("grpc://127.0.0.1:8960", WorkerType::Prefill, VISION_ENCODER),
            ("grpc://127.0.0.1:8970", WorkerType::Decode, VISION_ENCODER),
            (
                "grpc://127.0.0.1:8971",
                WorkerType::Decode,
                NO_VISION_ENCODER,
            ),
        ] {
            worker_registry
                .register(labeled_worker(url, model_id, worker_type, labels))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&worker_registry));
        let wire = grpc_wire(RuntimeType::Vllm);

        let stage = &stage;
        let decode_workers = |decode_needs_vision: bool| async move {
            let mut seen = HashMap::new();
            for _ in 0..8 {
                let mut ctx = dispatch_ctx(model_id, wire);
                ctx.routing.decode_needs_vision = decode_needs_vision;
                stage
                    .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                    .await
                    .expect("re-selection succeeds");
                match ctx.workers.expect("a pair is selected") {
                    WorkerSelection::Disaggregated { decode, .. } => {
                        *seen.entry(decode.url().to_string()).or_insert(0) += 1;
                    }
                    WorkerSelection::Single { .. } => panic!("expected a PD selection"),
                }
            }
            let mut urls: Vec<String> = seen.into_keys().collect();
            urls.sort();
            urls
        };
        assert_eq!(decode_workers(true).await, ["grpc://127.0.0.1:8970"]);
        assert_eq!(
            decode_workers(false).await,
            ["grpc://127.0.0.1:8970", "grpc://127.0.0.1:8971"]
        );
    }

    #[tokio::test]
    async fn execute_keeps_a_vision_demanding_decode_side_on_a_vision_capable_worker() {
        let registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            ("grpc://127.0.0.1:8980", WorkerType::Prefill, VISION_ENCODER),
            ("grpc://127.0.0.1:8990", WorkerType::Decode, VISION_ENCODER),
            (
                "grpc://127.0.0.1:8991",
                WorkerType::Decode,
                NO_VISION_ENCODER,
            ),
        ] {
            registry
                .register(labeled_worker(url, "test-model", worker_type, labels))
                .unwrap();
        }
        let stage = round_robin_pd_stage(Arc::clone(&registry));

        let mut seen = HashMap::new();
        for _ in 0..4 {
            let mut ctx = prepared_ctx(Arc::clone(&registry), None);
            ctx.state.multimodal_intermediate = Some(image_intermediate(Some("image_grid_thw")));
            stage
                .execute(&mut ctx)
                .await
                .expect("an image request with grid tensors selects");
            match ctx.state.workers.as_ref().expect("a pair is selected") {
                WorkerSelection::Disaggregated { decode, .. } => {
                    *seen.entry(decode.url().to_string()).or_insert(0) += 1;
                }
                WorkerSelection::Single { .. } => panic!("expected a PD selection"),
            }
            let snapshot = ctx.state.routing_snapshot.as_ref().expect("snapshot");
            assert!(snapshot.decode_needs_vision);
            assert!(snapshot.language_model_reads_grids);
        }
        assert_eq!(
            seen.into_keys().collect::<Vec<_>>(),
            ["grpc://127.0.0.1:8990"]
        );

        let mut seen = HashMap::new();
        for _ in 0..4 {
            let mut ctx = prepared_ctx(Arc::clone(&registry), None);
            ctx.state.multimodal_intermediate = Some(
                image_intermediate(Some("image_grid_thw")).with_language_model_reads_grids(false),
            );
            stage
                .execute(&mut ctx)
                .await
                .expect("an image request with plain-RoPE grids selects");
            if let Some(WorkerSelection::Disaggregated { decode, .. }) = ctx.state.workers.as_ref()
            {
                *seen.entry(decode.url().to_string()).or_insert(0) += 1;
            }
            let snapshot = ctx.state.routing_snapshot.as_ref().expect("snapshot");
            assert!(!snapshot.decode_needs_vision);
            assert!(!snapshot.language_model_reads_grids);
        }
        assert_eq!(
            seen.len(),
            2,
            "plain-RoPE grids use the whole decode pool: {seen:?}"
        );

        let mut seen = HashMap::new();
        for _ in 0..4 {
            let mut ctx = prepared_ctx(Arc::clone(&registry), None);
            ctx.state.multimodal_intermediate = Some(image_intermediate(None));
            stage
                .execute(&mut ctx)
                .await
                .expect("a single-sample image request selects");
            if let Some(WorkerSelection::Disaggregated { decode, .. }) = ctx.state.workers.as_ref()
            {
                *seen.entry(decode.url().to_string()).or_insert(0) += 1;
            }
            let snapshot = ctx.state.routing_snapshot.as_ref().expect("snapshot");
            assert!(!snapshot.decode_needs_vision);
        }
        assert_eq!(
            seen.len(),
            2,
            "a single-sample image request uses the whole decode pool: {seen:?}"
        );
    }

    #[test]
    fn the_wait_counts_only_once_it_exceeds_the_timeout() {
        let accepted = Instant::now();
        let timeout = Duration::from_secs(60);
        assert_eq!(waited_past_timeout(accepted, accepted, timeout), None);
        assert_eq!(
            waited_past_timeout(accepted, accepted + Duration::from_secs(60), timeout),
            None,
            "exactly the timeout is still inside the bound"
        );
        assert_eq!(
            waited_past_timeout(accepted, accepted + Duration::from_secs(61), timeout),
            Some(Duration::from_secs(61))
        );
        assert_eq!(
            waited_past_timeout(
                accepted + Duration::from_secs(5),
                accepted,
                Duration::from_secs(1)
            ),
            None,
            "a clock that reads before the acceptance is a zero wait, not a refusal"
        );
    }

    #[tokio::test]
    async fn a_request_held_past_the_queue_timeout_is_refused_before_selection() {
        let registry = Arc::new(WorkerRegistry::new());
        registry
            .register(worker("grpc://127.0.0.1:30000", WorkerType::Regular))
            .unwrap();
        let stage =
            regular_stage(Arc::clone(&registry)).with_queue_timeout(Duration::from_millis(1));
        let mut ctx = prepared_ctx(registry, Some(Instant::now()));
        std::thread::sleep(Duration::from_millis(5));

        let refused = stage
            .execute(&mut ctx)
            .await
            .expect_err("a request that waited past the queue timeout is refused");
        assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&refused),
            SELECTION_QUEUE_TIMEOUT_ERROR_CODE
        );
        let retry_after = refused
            .headers()
            .get(RETRY_AFTER)
            .expect("Retry-After present")
            .to_str()
            .unwrap();
        assert!(retry_after.parse::<u64>().is_ok_and(|secs| secs >= 1));
        assert!(!is_retryable_response(&refused));
        assert!(
            ctx.state.workers.is_none(),
            "no worker was selected for a refused request"
        );
    }

    #[tokio::test]
    async fn a_request_inside_the_queue_timeout_is_selected_as_before() {
        let registry = Arc::new(WorkerRegistry::new());
        registry
            .register(worker("grpc://127.0.0.1:30001", WorkerType::Regular))
            .unwrap();

        let stage =
            regular_stage(Arc::clone(&registry)).with_queue_timeout(Duration::from_secs(60));
        let mut ctx = prepared_ctx(Arc::clone(&registry), Some(Instant::now()));
        stage.execute(&mut ctx).await.expect("selected");
        assert!(ctx.state.workers.is_some());

        let unbounded = regular_stage(Arc::clone(&registry));
        let mut ctx = prepared_ctx(Arc::clone(&registry), Some(Instant::now()));
        std::thread::sleep(Duration::from_millis(5));
        unbounded
            .execute(&mut ctx)
            .await
            .expect("no timeout, no refusal");
        assert!(ctx.state.workers.is_some());

        let zero_is_off = regular_stage(Arc::clone(&registry)).with_queue_timeout(Duration::ZERO);
        let mut ctx = prepared_ctx(Arc::clone(&registry), Some(Instant::now()));
        std::thread::sleep(Duration::from_millis(5));
        zero_is_off
            .execute(&mut ctx)
            .await
            .expect("zero disables the bound");

        let bounded =
            regular_stage(Arc::clone(&registry)).with_queue_timeout(Duration::from_millis(1));
        let mut ctx = prepared_ctx(registry, None);
        std::thread::sleep(Duration::from_millis(5));
        bounded
            .execute(&mut ctx)
            .await
            .expect("without an acceptance stamp the wait is unknown and never refused");
        assert!(ctx.state.workers.is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn a_later_run_of_the_same_request_is_not_bounded() {
        let registry = Arc::new(WorkerRegistry::new());
        registry
            .register(worker("grpc://127.0.0.1:30002", WorkerType::Regular))
            .unwrap();
        let stage =
            regular_stage(Arc::clone(&registry)).with_queue_timeout(Duration::from_millis(1));
        let mut first = prepared_ctx(Arc::clone(&registry), Some(AcceptedAt::clock_now()));
        stage
            .execute(&mut first)
            .await
            .expect("the first selection");
        let meta = first.input.tenant_request_meta.clone();

        tokio::time::sleep(Duration::from_millis(5)).await;
        let mut later = prepared_ctx(Arc::clone(&registry), None);
        later.input.tenant_request_meta = meta;
        stage
            .execute(&mut later)
            .await
            .expect("a later run of the same request is not held to the bound");
        assert!(later.state.workers.is_some());

        let mut fresh = prepared_ctx(registry, Some(AcceptedAt::clock_now()));
        tokio::time::sleep(Duration::from_millis(5)).await;
        let refused = stage
            .execute(&mut fresh)
            .await
            .expect_err("a new request that waited past the bound is refused");
        assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn the_prefill_admission_wait_is_held_to_the_remaining_budget() {
        let registry = Arc::new(WorkerRegistry::new());
        let prefill = worker("grpc://prefill-bound:30000", WorkerType::Prefill);
        let decode = worker("grpc://decode-bound:30000", WorkerType::Decode);
        for worker in [&prefill, &decode] {
            registry.register(Arc::clone(worker)).unwrap();
        }
        let admission = Arc::new(PrefillAdmission::new(1, 1, Duration::from_secs(5)));
        let occupied = occupy(&admission, &prefill).await;
        let stage = Arc::new(
            pd_stage(
                Arc::clone(&registry),
                Arc::new(placing("round_robin")),
                Arc::clone(&admission),
            )
            .with_queue_timeout(Duration::from_millis(50)),
        );

        #[expect(
            clippy::disallowed_methods,
            reason = "test waiter task is joined before the test ends"
        )]
        let queued = tokio::spawn({
            let stage = Arc::clone(&stage);
            let registry = Arc::clone(&registry);
            async move {
                let mut ctx = prepared_ctx(registry, Some(Instant::now()));
                let result = stage.execute(&mut ctx).await;
                (result, ctx.state.pd_prefill_guard.is_some(), Instant::now())
            }
        });
        wait_for_queued(&admission, 1).await;
        tokio::time::sleep(Duration::from_millis(120)).await;
        let freed_at = Instant::now();
        drop(occupied);

        let (result, holds_claim, refused_at) = queued.await.expect("waiter should join");
        assert!(
            refused_at < freed_at,
            "refused at the bound, while still queued, not once a slot opened"
        );
        assert_eq!(
            admission.queued_requests(),
            0,
            "the expired waiter left the queue"
        );
        let refused = result.expect_err("admitted past the bound, the request is refused");
        assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&refused),
            SELECTION_QUEUE_TIMEOUT_ERROR_CODE
        );
        assert!(!holds_claim, "the prefill claim went back");
        assert_eq!(prefill.load(), 0, "no load left on the prefill worker");
    }

    #[tokio::test]
    async fn an_admission_that_lands_past_the_bound_is_refused_and_gives_its_claim_back() {
        let registry = Arc::new(WorkerRegistry::new());
        let prefill = worker("grpc://prefill-late:30000", WorkerType::Prefill);
        registry.register(Arc::clone(&prefill)).unwrap();
        let stage = pd_stage(
            Arc::clone(&registry),
            Arc::new(placing("round_robin")),
            Arc::new(PrefillAdmission::new(1, 1, Duration::from_secs(5))),
        )
        .with_queue_timeout(Duration::from_millis(50));
        let ctx = prepared_ctx(Arc::clone(&registry), None);
        let accepted = Some(Instant::now() - Duration::from_millis(100));
        let guard = PrefillAhead::classic(PrefillLoadGuard::Unbounded {
            _guard: WorkerLoadGuard::with_key(Arc::clone(&prefill), None),
        });
        assert_eq!(prefill.load(), 1, "the admission holds its claim");

        let Err(refused) = stage
            .admit_selection_within_budget(&ctx, accepted, async { Ok(((), guard)) })
            .await
        else {
            panic!("admitted past the bound, the request is refused");
        };
        assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&refused),
            SELECTION_QUEUE_TIMEOUT_ERROR_CODE
        );
        assert_eq!(prefill.load(), 0, "the claim went back with the refusal");
    }

    #[tokio::test]
    async fn a_refusal_for_a_drained_pool_is_marked_and_written_at_warn_within_the_allowance() {
        use openai_protocol::worker::WorkerStatus;

        let errors = Arc::new(AtomicUsize::new(0));
        let refusal_lines = Arc::new(AtomicUsize::new(0));
        let _subscriber = test_subscriber(RefusalLineCounter {
            errors: Arc::clone(&errors),
            refusal_lines: Arc::clone(&refusal_lines),
        });
        let registry = Arc::new(WorkerRegistry::new());
        let down = worker("grpc://127.0.0.1:30010", WorkerType::Regular);
        down.set_status(WorkerStatus::NotReady);
        registry.register(down).unwrap();
        let stage = regular_stage(Arc::clone(&registry));
        let allowance = usize::try_from(placement::REFUSAL_LINES_PER_SECOND).unwrap();

        let mut ctx = prepared_ctx(Arc::clone(&registry), None);
        let refused = stage
            .execute(&mut ctx)
            .await
            .expect_err("no worker is available");
        assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&refused),
            placement::NO_AVAILABLE_WORKERS_CODE
        );
        assert!(
            refused.extensions().get::<ReportedRefusal>().is_some(),
            "the refusal is marked as reported, so the pipeline and the access log keep quiet"
        );

        // A throttle of its own, as the process-wide one is shared with every other test.
        let throttle = KeyedLogThrottle::new(
            placement::REFUSAL_LINES_PER_SECOND,
            Duration::from_secs(60),
            placement::REFUSAL_LOG_MODELS,
        );
        refusal_lines.store(0, Ordering::Relaxed);
        let refusals = 5 * allowance;
        for _ in 0..refusals {
            let mut ctx = prepared_ctx(Arc::clone(&registry), None);
            let refused = stage
                .select(&mut ctx)
                .await
                .expect_err("no worker is available");
            let reported = stage.report_refusal_with(
                &throttle,
                "WorkerSelectionStage::execute",
                None,
                "test-model",
                refused,
            );
            assert!(reported.extensions().get::<ReportedRefusal>().is_some());
        }
        assert_eq!(
            refusal_lines.load(Ordering::Relaxed),
            allowance,
            "{refusals} refusals of one model inside one window write exactly {allowance} lines"
        );
        for _ in 0..refusals {
            stage.report_refusal_with(
                &throttle,
                "WorkerSelectionStage::reselect",
                Some("req-other"),
                "other-model",
                WorkerSelectionStage::workers_unavailable("other-model"),
            );
        }
        assert_eq!(
            refusal_lines.load(Ordering::Relaxed),
            2 * allowance,
            "a second model down at the same time gets its own {allowance} lines"
        );
        assert_eq!(
            errors.load(Ordering::Relaxed),
            0,
            "a refusal is not an error of the gateway"
        );
    }

    #[test]
    fn refusal_line_describes_canonical_pool_not_repointed_alias() {
        use std::fmt::Write as _;

        use tracing_subscriber::Layer;

        struct WarnLines(Arc<Mutex<Vec<String>>>);
        struct Fields(String);
        impl tracing::field::Visit for Fields {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                let _ = write!(self.0, " {}={value:?}", field.name());
            }
        }
        impl<S: tracing::Subscriber> Layer<S> for WarnLines {
            fn on_event(
                &self,
                event: &tracing::Event<'_>,
                _ctx: tracing_subscriber::layer::Context<'_, S>,
            ) {
                if *event.metadata().level() == tracing::Level::WARN {
                    let mut fields = Fields(String::new());
                    event.record(&mut fields);
                    self.0.lock().push(fields.0);
                }
            }
        }

        let lines = Arc::new(Mutex::new(Vec::new()));
        let _subscriber = test_subscriber(WarnLines(Arc::clone(&lines)));

        let registry = Arc::new(WorkerRegistry::new());
        let backup = BasicWorkerBuilder::new("grpc://127.0.0.1:30099")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("backup").with_alias("prod"))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        registry.register(Arc::new(backup)).unwrap();

        let stage = regular_stage(Arc::clone(&registry));
        let throttle = KeyedLogThrottle::new(
            placement::REFUSAL_LINES_PER_SECOND,
            Duration::from_secs(60),
            placement::REFUSAL_LOG_MODELS,
        );
        let reported = stage.report_refusal_with(
            &throttle,
            "WorkerSelectionStage::execute",
            None,
            "prod",
            error::model_not_found("prod"),
        );
        assert_eq!(reported.status(), StatusCode::NOT_FOUND);
        let recorded = lines.lock();
        assert_eq!(recorded.len(), 1, "{recorded:?}");
        assert!(
            recorded[0].contains("workers=0")
                && recorded[0].contains("available=0")
                && recorded[0].contains("regular 0/0 available (0 healthy)"),
            "canonical refusal line must not report the alias target's pool: {:?}",
            recorded[0]
        );
    }

    #[tokio::test]
    async fn a_pair_the_spec_binds_no_plan_for_is_refused_501_and_written_within_the_allowance() {
        use smg_grand_central::document::{AppliedSpec, PolicySpec};

        use crate::routers::common::placement::tests::engine_on;

        let errors = Arc::new(AtomicUsize::new(0));
        let refusal_lines = Arc::new(AtomicUsize::new(0));
        let _subscriber = test_subscriber(RefusalLineCounter {
            errors: Arc::clone(&errors),
            refusal_lines: Arc::clone(&refusal_lines),
        });
        let registry = Arc::new(WorkerRegistry::new());
        register_pd_workers(&registry, "test-model", 1);
        let policies = engine_registry();
        let document = PolicySpec::preset("round_robin").expect("a stock preset");
        let spec = AppliedSpec::validate(&document);
        engine_on(&policies, spec.expect("a valid document"));
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(policies),
            WorkerSelectionMode::PrefillDecode,
            None,
        );

        let mut ctx = prepared_ctx(Arc::clone(&registry), None);
        let refused = stage
            .execute(&mut ctx)
            .await
            .expect_err("no pair plan binds the model");
        assert_eq!(refused.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(
            error::extract_error_code_from_response(&refused),
            placement::NO_PLAN_BOUND_CODE
        );
        assert_eq!(retry_after(&refused), None);
        assert!(!is_retryable_response(&refused));
        assert_eq!(
            placement::refusal_reason(&refused),
            Some("the policy spec in force binds no pair plan for model 'test-model'. Where a pair's binding of the model stands behind a single binding that matches it, write the pair's binding first")
        );
        assert!(
            refused.extensions().get::<ReportedRefusal>().is_some(),
            "the refusal is marked as reported, so the pipeline and the access log keep quiet"
        );

        let allowance = usize::try_from(placement::REFUSAL_LINES_PER_SECOND).unwrap();
        let throttle = KeyedLogThrottle::new(
            placement::REFUSAL_LINES_PER_SECOND,
            Duration::from_secs(60),
            placement::REFUSAL_LOG_MODELS,
        );
        refusal_lines.store(0, Ordering::Relaxed);
        for _ in 0..5 * allowance {
            let mut ctx = prepared_ctx(Arc::clone(&registry), None);
            let refused = stage
                .select(&mut ctx)
                .await
                .expect_err("no pair plan binds the model");
            stage.report_refusal_with(
                &throttle,
                "WorkerSelectionStage::execute",
                None,
                "test-model",
                refused,
            );
        }
        assert_eq!(refusal_lines.load(Ordering::Relaxed), allowance);
        assert_eq!(
            errors.load(Ordering::Relaxed),
            0,
            "a refusal is not an error of the gateway"
        );
    }

    async fn refused_by_the_engine(
        mode: WorkerSelectionMode,
        refusing: Refusing,
        workers: &[Arc<dyn Worker>],
    ) -> Response {
        let registry = Arc::new(WorkerRegistry::new());
        for worker in workers {
            registry.register(Arc::clone(worker)).unwrap();
        }
        let policies = engine_registry();
        match mode {
            WorkerSelectionMode::Regular => refusing.single_on(&policies),
            WorkerSelectionMode::PrefillDecode | WorkerSelectionMode::EncodePrefillDecode => {
                refusing.pair_on(&policies);
            }
        }
        let policies = Arc::new(policies);
        let stage = WorkerSelectionStage::new(Arc::clone(&registry), policies, mode, None);
        let mut ctx = prepared_ctx(registry, None);
        stage
            .execute(&mut ctx)
            .await
            .expect_err("the engine places nobody")
    }

    #[tokio::test]
    async fn the_stage_answers_a_single_request_by_the_engines_word() {
        let regular = WorkerSelectionMode::Regular;
        let open = [regular_worker(
            "grpc://127.0.0.1:8770",
            "test-model",
            UNLABELED,
        )];

        let unbound = refused_by_the_engine(regular, Refusing::Unbound, &open).await;
        assert_eq!(unbound.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(
            error::extract_error_code_from_response(&unbound),
            placement::NO_PLAN_BOUND_CODE
        );
        assert_eq!(
            placement::refusal_reason(&unbound),
            Some("the policy spec in force binds no single-request plan for model 'test-model'")
        );
        assert!(
            unbound.extensions().get::<ReportedRefusal>().is_some(),
            "written under the allowance, as a pair's is"
        );

        let faulted = refused_by_the_engine(regular, Refusing::Faulted, &open).await;
        assert_eq!(faulted.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            error::extract_error_code_from_response(&faulted),
            placement::DECISION_FAILED_CODE
        );
        for refused in [&unbound, &faulted] {
            assert_eq!(retry_after(refused), None);
            assert!(!is_retryable_response(refused));
        }

        let nobody = refused_by_the_engine(regular, Refusing::Nobody, &open).await;
        assert_eq!(nobody.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&nobody),
            placement::NO_AVAILABLE_WORKERS_CODE
        );
        assert_eq!(retry_after(&nobody), Some("1"));
        assert_eq!(
            placement::refusal_reason(&nobody),
            Some("Grand Central shed the request under nobody")
        );

        let narrow: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:8771")
                .models(vec![ModelCard::new("test-model").with_context_length(1)])
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        for refusing in [Refusing::Unbound, Refusing::Faulted, Refusing::Nobody] {
            let unserved = refused_by_the_engine(regular, refusing, &[]).await;
            assert_eq!(unserved.status(), StatusCode::NOT_FOUND, "{refusing:?}");
            let unheld = refused_by_the_engine(regular, refusing, &[Arc::clone(&narrow)]).await;
            assert_eq!(unheld.status(), StatusCode::BAD_REQUEST, "{refusing:?}");
            assert_eq!(
                error::extract_error_code_from_response(&unheld),
                "context_length_exceeded"
            );
        }
    }

    #[tokio::test]
    async fn a_retrys_reselection_answers_by_the_engines_word() {
        let model_id = "reselected-model";
        let refused = |refusing: Refusing| async move {
            let registry = Arc::new(WorkerRegistry::new());
            let open = BasicWorkerBuilder::new("grpc://127.0.0.1:9320")
                .model(ModelCard::new(model_id))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .health_config(no_health_check())
                .build();
            registry.register(Arc::new(open)).unwrap();
            let policies = engine_registry();
            refusing.single_on(&policies);
            let regular = WorkerSelectionMode::Regular;
            let stage = WorkerSelectionStage::new(registry, Arc::new(policies), regular, None);
            let mut ctx = dispatch_ctx(model_id, grpc_wire(RuntimeType::Vllm));
            stage
                .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                .await
                .expect_err("the engine places nobody")
        };

        let faulted = refused(Refusing::Faulted).await;
        assert_eq!(faulted.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            error::extract_error_code_from_response(&faulted),
            placement::DECISION_FAILED_CODE
        );
        let unbound = refused(Refusing::Unbound).await;
        assert_eq!(unbound.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(
            error::extract_error_code_from_response(&unbound),
            placement::NO_PLAN_BOUND_CODE
        );
    }

    #[tokio::test]
    async fn the_stage_answers_a_pair_by_the_engines_word() {
        let mode = WorkerSelectionMode::PrefillDecode;
        let pair = [
            worker("grpc://127.0.0.1:8000", WorkerType::Prefill),
            worker("grpc://127.0.0.1:8100", WorkerType::Decode),
        ];

        let faulted = refused_by_the_engine(mode, Refusing::Faulted, &pair).await;
        assert_eq!(faulted.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            error::extract_error_code_from_response(&faulted),
            placement::DECISION_FAILED_CODE
        );
        assert_eq!(retry_after(&faulted), None);
        assert!(!is_retryable_response(&faulted));

        let nobody = refused_by_the_engine(mode, Refusing::Nobody, &pair).await;
        assert_eq!(nobody.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&nobody),
            placement::NO_AVAILABLE_WORKERS_CODE
        );
        assert_eq!(
            placement::refusal_reason(&nobody),
            Some("Grand Central shed the pair under nobody, answered for its prefill side")
        );
    }

    #[tokio::test]
    async fn a_refusal_for_a_model_nobody_serves_is_marked_and_written_at_warn_within_the_allowance(
    ) {
        let errors = Arc::new(AtomicUsize::new(0));
        let refusal_lines = Arc::new(AtomicUsize::new(0));
        let _subscriber = test_subscriber(RefusalLineCounter {
            errors: Arc::clone(&errors),
            refusal_lines: Arc::clone(&refusal_lines),
        });
        let registry = Arc::new(WorkerRegistry::new());
        let stage = regular_stage(Arc::clone(&registry));
        let allowance = usize::try_from(placement::REFUSAL_LINES_PER_SECOND).unwrap();

        let mut ctx = prepared_ctx(Arc::clone(&registry), None);
        let refused = stage
            .execute(&mut ctx)
            .await
            .expect_err("nobody serves the model");
        assert_eq!(refused.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            error::extract_error_code_from_response(&refused),
            placement::MODEL_NOT_FOUND_CODE
        );
        assert!(
            refused.extensions().get::<ReportedRefusal>().is_some(),
            "the refusal is marked as reported, so the pipeline and the access log keep quiet"
        );

        let throttle = KeyedLogThrottle::new(
            placement::REFUSAL_LINES_PER_SECOND,
            Duration::from_secs(60),
            placement::REFUSAL_LOG_MODELS,
        );
        refusal_lines.store(0, Ordering::Relaxed);
        let refusals = 5 * allowance;
        for _ in 0..refusals {
            let mut ctx = prepared_ctx(Arc::clone(&registry), None);
            let refused = stage
                .select(&mut ctx)
                .await
                .expect_err("nobody serves the model");
            let reported = stage.report_refusal_with(
                &throttle,
                "WorkerSelectionStage::execute",
                None,
                "test-model",
                refused,
            );
            assert!(reported.extensions().get::<ReportedRefusal>().is_some());
        }
        assert_eq!(
            refusal_lines.load(Ordering::Relaxed),
            allowance,
            "{refusals} refusals of a model nobody serves write exactly {allowance} lines"
        );
        assert_eq!(
            errors.load(Ordering::Relaxed),
            0,
            "a model nobody serves is the client's mistake, not an error of the gateway"
        );
    }

    #[tokio::test]
    async fn a_pair_with_one_role_missing_is_refused_with_the_missing_role_not_as_an_unknown_model()
    {
        let stage_over = |registry: &Arc<WorkerRegistry>| {
            pd_stage(
                Arc::clone(registry),
                Arc::new(placing("round_robin")),
                Arc::new(PrefillAdmission::new(1, 0, Duration::from_secs(1))),
            )
        };
        for (registered, missing) in [
            (WorkerType::Decode, "prefill"),
            (WorkerType::Prefill, "decode"),
        ] {
            let registry = Arc::new(WorkerRegistry::new());
            registry
                .register(worker("grpc://127.0.0.1:8000", registered))
                .unwrap();
            let mut ctx = prepared_ctx(Arc::clone(&registry), None);
            let refused = stage_over(&registry)
                .execute(&mut ctx)
                .await
                .expect_err("one role of the pair is missing");
            assert_eq!(
                refused.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "{missing} missing"
            );
            assert_eq!(
                error::extract_error_code_from_response(&refused),
                placement::NO_AVAILABLE_WORKERS_CODE
            );
            assert!(
                refused.headers().contains_key(RETRY_AFTER),
                "a client may retry once the role is back"
            );
            let reason = placement::refusal_reason(&refused).unwrap_or_default();
            assert!(
                reason.contains(&format!("No {missing} worker")),
                "the refusal names the missing role: {reason}"
            );
            assert!(
                !reason.contains("unhealthy"),
                "the registered role is not called unhealthy: {reason}"
            );
        }

        let registry = Arc::new(WorkerRegistry::new());
        let mut ctx = prepared_ctx(Arc::clone(&registry), None);
        let nobody = stage_over(&registry)
            .execute(&mut ctx)
            .await
            .expect_err("nobody serves the model");
        assert_eq!(nobody.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            error::extract_error_code_from_response(&nobody),
            placement::MODEL_NOT_FOUND_CODE
        );
    }

    #[tokio::test]
    async fn a_limits_refusal_is_the_placements_own_answer_and_is_handed_on() {
        let secs = std::num::NonZeroU16::new(5);
        let refused = || PairFailure {
            role: WorkerRole::Single,
            verdict: PlacementFailure::Refused(placement::rate_limited(secs, None)),
        };
        assert!(placement_answers(&refused()));
        assert!(!refused().is_at_capacity());

        let stage = regular_stage(Arc::new(WorkerRegistry::new()));
        let answer = stage.pair_failure("test-model", refused());
        assert_eq!(answer.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            error::extract_error_code_from_response(&answer),
            placement::POLICY_RATE_LIMIT_CODE
        );
        let hint = answer.headers().get(RETRY_AFTER);
        assert_eq!(hint.and_then(|hint| hint.to_str().ok()), Some("5"));
    }

    #[tokio::test]
    async fn a_pair_the_policy_declined_is_refused_with_the_policy_as_the_lines_reason() {
        let stage = regular_stage(Arc::new(WorkerRegistry::new()));

        let declined = stage.pair_failure(
            "test-model",
            PairFailure {
                role: WorkerRole::Prefill,
                verdict: PlacementFailure::PolicyDeclined("cache_aware"),
            },
        );
        assert_eq!(declined.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&declined),
            placement::NO_AVAILABLE_WORKERS_CODE
        );
        assert_eq!(
            placement::refusal_reason(&declined),
            Some("Policy cache_aware failed to select a prefill worker")
        );

        let whole = stage.pair_failure(
            "test-model",
            PairFailure {
                role: WorkerRole::Single,
                verdict: PlacementFailure::PolicyDeclined("a-stage"),
            },
        );
        assert_eq!(
            placement::refusal_reason(&whole),
            Some("Policy a-stage failed to select a pair")
        );

        let at_capacity = stage.pair_failure(
            "test-model",
            PairFailure {
                role: WorkerRole::Prefill,
                verdict: PlacementFailure::PrefillAtCapacity,
            },
        );
        assert_eq!(
            placement::refusal_reason(&at_capacity),
            Some("No prefill workers below their Prefill admission limit")
        );

        let unavailable = stage.pair_failure(
            "test-model",
            PairFailure {
                role: WorkerRole::Decode,
                verdict: PlacementFailure::Unavailable,
            },
        );
        assert_eq!(
            placement::refusal_reason(&unavailable),
            Some("All workers for model 'test-model' are unavailable (unhealthy or circuit breaker open)"),
            "a role that is down keeps the message as its reason"
        );

        let body = axum::body::to_bytes(declined.into_body(), usize::MAX)
            .await
            .expect("the body is in memory");
        let body: serde_json::Value = serde_json::from_slice(&body).expect("a JSON error envelope");
        assert_eq!(
            body["error"]["message"],
            "All workers for model 'test-model' are unavailable (unhealthy or circuit breaker open)",
            "the client's message is unchanged"
        );
    }

    /// The `execute` future lives unboxed inside the pipeline's ingress future and is held to 2,048
    /// bytes on 64-bit targets; a boxed future would read 16 bytes.
    #[test]
    fn the_selection_stage_future_is_unboxed_and_bounded() {
        let registry = Arc::new(WorkerRegistry::new());
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(placing("round_robin")),
            WorkerSelectionMode::Regular,
            None,
        );
        let mut ctx = prepared_ctx(registry, None);
        let future = size_of_val(&stage.execute(&mut ctx));
        assert!(
            (17..=2048).contains(&future),
            "the stage's execute future is {future} bytes"
        );
    }

    #[test]
    fn the_dispatch_future_fits_its_bound() {
        let mut ctx = dispatch_ctx("test-model", grpc_wire(RuntimeType::Vllm));
        let stage = regular_stage(Arc::new(WorkerRegistry::new()));
        let future = size_of_val(&execute_plan(
            &mut ctx,
            retained_plan(&[1]),
            false,
            None,
            GroupedDpSticky::Off,
            &stage,
        ));
        assert!(future <= 2048, "the dispatch future is {future} bytes");
    }

    fn a_pair_ahead_of_its_send(
        connector: &str,
        runtime_type: RuntimeType,
        decode_vision: Option<&str>,
    ) -> (placement::tests::Heard, WorkerSelection, PrefillAhead) {
        use crate::routers::common::{
            placement::{
                select_pair,
                tests::{hearing_pairs_on, pairs_of, MODEL},
                PlacedPair, PlacementInputs, Stated,
            },
            prefill_load::hold_unbounded,
        };

        let registry = WorkerRegistry::new();
        for (url, worker_type) in [
            ("grpc://p:1", WorkerType::Prefill),
            ("grpc://d:1", WorkerType::Decode),
        ] {
            let mut worker = BasicWorkerBuilder::new(url)
                .model(ModelCard::new(MODEL))
                .worker_type(worker_type)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .health_config(no_health_check())
                .kv_connector(connector);
            if let (WorkerType::Decode, Some(vision)) = (worker_type, decode_vision) {
                worker = worker.label(smg_worker::labels::SUPPORTS_VISION_LABEL, vision);
            }
            registry
                .register(Arc::new(worker.build()))
                .expect("worker registers");
        }
        let policies = engine_registry();
        let heard = hearing_pairs_on(&policies, false);
        let pairs = pairs_of(&registry, &policies);
        let inputs = PlacementInputs::default();
        let pair = select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            inputs,
            Stated::nothing,
            None,
        );
        let Ok(pair) = pair else {
            panic!("the engine places the pair");
        };
        let ((prefill, decode), ahead) = hold_unbounded(
            pair,
            Some("key"),
            |pair: &PlacedPair| &pair.prefill,
            |pair: PlacedPair| {
                let (prefill, unsent, count) = pair.prefill.unsent();
                ((prefill, pair.decode), unsent, count)
            },
        );
        let workers = WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill,
            decode,
            runtime_type,
        };
        (heard, workers, ahead)
    }

    fn an_attempt_over(
        workers: WorkerSelection,
        ahead: PrefillAhead,
        client: &BackendClient,
        runtime_type: RuntimeType,
    ) -> DispatchContext {
        use crate::routers::grpc::context::{ClientSelection, DispatchMetadata};

        let mut ctx = dispatch_ctx("m", grpc_wire(runtime_type));
        ctx.workers = Some(workers);
        ctx.pd_prefill_guard = Some(ahead);
        ctx.clients = Some(ClientSelection::Disaggregated {
            prefill: client.clone(),
            decode: client.clone(),
        });
        ctx.dispatch = Some(DispatchMetadata {
            request_id: "r".to_string(),
            model: "m".to_string(),
            created: 0,
            weight_version: None,
            selection: None,
        });
        ctx
    }

    #[tokio::test]
    async fn a_pair_refused_ahead_of_its_send_is_heard_as_a_release() {
        use smg_worker::identity::basic::MORIIO_CONNECTOR;

        use crate::routers::grpc::regular::stages::testing::mock_backend_client;

        let (client, engine) = mock_backend_client("m").await;
        let stage = regular_stage(Arc::new(WorkerRegistry::new()));
        let refusals = [
            (
                RuntimeType::Mlx,
                "NixlConnector",
                "runtime_pd_not_supported",
            ),
            (
                RuntimeType::Vllm,
                MORIIO_CONNECTOR,
                "moriio_grpc_pd_unsupported",
            ),
        ];
        for (runtime_type, connector, code) in refusals {
            for batched in [false, true] {
                let (heard, workers, ahead) =
                    a_pair_ahead_of_its_send(connector, runtime_type, None);
                let said = || heard.lock().expect("the stage heard").clone();
                assert_eq!(said(), ["issued", "issued"]);
                let decode = Arc::clone(workers.decode_worker().expect("a pair's decode"));
                let mut ctx = an_attempt_over(workers, ahead, &client, runtime_type);
                let request = || ProtoGenerateRequest::Vllm(Box::default());
                let plan = if batched {
                    ExecutionPlan::Batch {
                        kind: ExecutionPlanKind::PrefillDecode,
                        shared_request_id: "r".to_string(),
                        requests: vec![request(), request()],
                    }
                } else {
                    ExecutionPlan::PrefillDecode(request())
                };
                let refused =
                    execute_plan(&mut ctx, plan, true, None, GroupedDpSticky::Off, &stage).await;
                let Err(refused) = refused else {
                    panic!("{code}, batched {batched}: the plan is refused");
                };
                assert_eq!(
                    refused
                        .headers()
                        .get(error::HEADER_X_SMG_ERROR_CODE)
                        .unwrap(),
                    code
                );
                assert_eq!(
                    decode.load(),
                    if batched { 2 } else { 1 },
                    "{code}, batched {batched}: each sub-request counts on the decode"
                );
                drop(ctx);
                assert_eq!(decode.load(), 0);
                assert_eq!(
                    said()[2..],
                    ["released Abandoned", "released Abandoned"],
                    "{code}, batched {batched}: both sides, with no dispatch and no end"
                );
            }
        }
        engine.abort();
    }

    #[tokio::test]
    async fn the_dispatch_decides_the_decode_side_by_the_snapshots_grid_answer() {
        use smg_grpc_client::vllm_proto as vllm;

        use crate::routers::grpc::{
            common::stages::request_execution::tests::media_refs_request,
            regular::stages::testing::mock_backend_client,
        };

        let (client, engine) = mock_backend_client("m").await;
        let stage = regular_stage(Arc::new(WorkerRegistry::new()));
        let gridded = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            mm_inputs: Some(vllm::MultimodalInputs {
                mm_hashes: vec!["h".to_string()],
                model_specific_tensors: HashMap::from([(
                    "image_grid_thw".to_string(),
                    vllm::TensorData::default(),
                )]),
                ..Default::default()
            }),
            ..Default::default()
        }));
        for (request, refused) in [
            (gridded, "pd_decode_language_model_only_mrope"),
            (
                media_refs_request("r", 1),
                "pd_decode_language_model_only_media_refs",
            ),
        ] {
            for reads in [true, false] {
                let (heard, workers, ahead) =
                    a_pair_ahead_of_its_send("NixlConnector", RuntimeType::Vllm, Some("false"));
                let mut ctx = an_attempt_over(workers, ahead, &client, RuntimeType::Vllm);
                ctx.routing.language_model_reads_grids = reads;
                let plan = ExecutionPlan::PrefillDecode(request.clone());
                let bound = Some(Duration::from_secs(5));
                let answered =
                    execute_plan(&mut ctx, plan, true, bound, GroupedDpSticky::Off, &stage).await;
                let code = answered.err().and_then(|refused| {
                    refused
                        .headers()
                        .get(error::HEADER_X_SMG_ERROR_CODE)
                        .and_then(|code| code.to_str().ok())
                        .map(str::to_owned)
                });
                let sent = heard
                    .lock()
                    .expect("the stage heard")
                    .iter()
                    .any(|word| word == "dispatched Prefill");
                if reads {
                    assert_eq!(code.as_deref(), Some(refused));
                    assert!(!sent, "{refused}: refused ahead of the prefill's send");
                } else {
                    assert_ne!(code.as_deref(), Some(refused));
                    assert!(sent, "{refused}: the stripped side's pair goes out");
                }
                drop(ctx);
            }
        }
        engine.abort();
    }

    #[tokio::test]
    async fn a_pairs_batch_that_goes_out_says_each_send_once() {
        use crate::routers::grpc::regular::stages::testing::mock_backend_client;

        let (client, engine) = mock_backend_client("m").await;
        let stage = regular_stage(Arc::new(WorkerRegistry::new()));
        let (heard, workers, ahead) =
            a_pair_ahead_of_its_send("NixlConnector", RuntimeType::Vllm, None);
        let mut ctx = an_attempt_over(workers, ahead, &client, RuntimeType::Vllm);
        let request = || ProtoGenerateRequest::Vllm(Box::default());
        let plan = ExecutionPlan::Batch {
            kind: ExecutionPlanKind::PrefillDecode,
            shared_request_id: "r".to_string(),
            requests: vec![request(), request()],
        };
        let bound = Some(Duration::from_secs(5));
        let _answered =
            execute_plan(&mut ctx, plan, true, bound, GroupedDpSticky::Off, &stage).await;
        let sends: Vec<String> = heard
            .lock()
            .expect("the stage heard")
            .iter()
            .filter(|word| word.starts_with("dispatched"))
            .cloned()
            .collect();
        assert_eq!(sends, ["dispatched Decode", "dispatched Prefill"]);
        drop(ctx);
        engine.abort();
    }

    #[test]
    fn a_built_decode_request_moves_to_a_decode_that_reads_it_alike_alone() {
        use smg_worker::identity::basic::MORIIO_CONNECTOR;

        type Shape = fn(BasicWorkerBuilder) -> BasicWorkerBuilder;
        let decode = |shape: Shape| {
            let worker = BasicWorkerBuilder::new("grpc://decode:30000")
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm);
            shape(worker).build()
        };
        let first = decode(|worker| worker);
        assert!(reads_the_request_alike(&first, &decode(|worker| worker)));
        let others: [(&str, Shape); 6] = [
            ("another connection", |worker| {
                worker.connection_mode(ConnectionMode::Zmq)
            }),
            ("another runtime", |worker| {
                worker.runtime_type(RuntimeType::Sglang)
            }),
            ("another grammar start", |worker| {
                worker.label("constrained_decoding_start", "first_token")
            }),
            ("no vision encoder", |worker| {
                worker.label("supports_vision", "false")
            }),
            ("the MoRI-IO connector", |worker| {
                worker.kv_connector(MORIIO_CONNECTOR)
            }),
            ("other sampling defaults", |worker| {
                worker.label(DEFAULT_SAMPLING_PARAMS_LABEL, r#"{"temperature":1.0}"#)
            }),
        ];
        for (what, shape) in others {
            let other = decode(shape);
            assert!(!reads_the_request_alike(&first, &other), "{what}");
        }
    }

    #[test]
    fn a_moved_decode_holds_a_window_no_narrower_than_the_first() {
        let decode = |window: Option<u32>| {
            let card = ModelCard::new("m");
            let card = match window {
                Some(window) => card.with_context_length(window),
                None => card,
            };
            BasicWorkerBuilder::new("grpc://decode:30000")
                .worker_type(WorkerType::Decode)
                .model(card)
                .build()
        };
        let holds = |first: Option<u32>, other: Option<u32>| {
            holds_what_the_first_holds(&decode(first), &decode(other), "m")
        };
        assert!(holds(Some(32_768), Some(32_768)));
        assert!(holds(Some(4_096), Some(32_768)));
        assert!(!holds(Some(32_768), Some(4_096)), "a narrower window");
        assert!(holds(Some(32_768), None), "no window stated binds nothing");
        assert!(!holds(None, Some(4_096)), "the first stated none");
    }

    #[test]
    fn a_stripped_refs_decode_request_moves_to_another_language_model_only_decode() {
        let decode = |url: &str| {
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .kv_connector(NIXL_CONNECTOR)
                .label(smg_worker::labels::SUPPORTS_VISION_LABEL, "false")
                .build()
        };
        let first = decode("grpc://decode-a:30000");
        let other = decode("grpc://decode-b:30000");
        assert!(reads_the_request_alike(&first, &other));
        let wire = WireConstraint {
            requires_media_refs: true,
            ..grpc_wire(RuntimeType::Vllm)
        };
        assert!(
            takes_the_built_request(&first, &other, "m", wire, true),
            "a stripped side moves"
        );
        assert!(
            !takes_the_built_request(&first, &other, "m", wire, false),
            "a side that keeps its references does not"
        );
    }

    #[test]
    fn a_moved_decode_takes_the_media_references_its_wire_forwards() {
        let decode = |processor: Option<&str>| {
            let worker = BasicWorkerBuilder::new("grpc://decode:30000")
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm);
            match processor {
                Some(processor) => worker.label("mm_processor", processor).build(),
                None => worker.build(),
            }
        };
        let forwards = |pipeline: PipelinePin| WireConstraint {
            requires_media_refs: true,
            pipeline,
            ..grpc_wire(RuntimeType::Vllm)
        };
        let first = decode(Some("inprocess"));
        let takes = |processor: Option<&str>, wire: WireConstraint| {
            let other = decode(processor);
            assert!(reads_the_request_alike(&first, &other));
            takes_the_built_request(&first, &other, "m", wire, false)
        };
        let gateways = Some(multimodal::GATEWAY_PIPELINE_PROCESSOR);

        assert!(takes(Some("inprocess"), forwards(PipelinePin::Any)));
        assert!(
            !takes(None, forwards(PipelinePin::Any)),
            "a decode that processes no references"
        );
        assert!(
            takes(None, grpc_wire(RuntimeType::Vllm)),
            "a request that forwards none"
        );
        assert!(takes(gateways, forwards(PipelinePin::Only)));
        assert!(
            !takes(Some("inprocess"), forwards(PipelinePin::Only)),
            "the engine's own processor, where the gateway's pipeline is pinned"
        );
        assert!(
            !takes(gateways, forwards(PipelinePin::Never)),
            "the gateway's pipeline, where the engine's processor is pinned"
        );
    }

    #[test]
    fn a_moved_decode_applies_the_hints_its_wire_forwards() {
        let decode = |applies: bool| {
            BasicWorkerBuilder::new("grpc://decode:30000")
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .label("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR)
                .label("mm_item_hints", if applies { "true" } else { "false" })
                .build()
        };
        let first = decode(true);
        let hinted = WireConstraint {
            requires_media_refs: true,
            hints: true,
            ..grpc_wire(RuntimeType::Vllm)
        };
        let plain = WireConstraint {
            hints: false,
            ..hinted
        };
        assert!(takes_the_built_request(
            &first,
            &decode(true),
            "m",
            hinted,
            false
        ));
        assert!(
            !takes_the_built_request(&first, &decode(false), "m", hinted, false),
            "a decode that applies no hints"
        );
        assert!(takes_the_built_request(
            &first,
            &decode(false),
            "m",
            plain,
            false
        ));
    }

    #[test]
    fn a_moved_decode_applies_the_detail_its_wire_forwards() {
        let decode = |applies_detail: bool| {
            BasicWorkerBuilder::new("grpc://decode:30001")
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .label("mm_processor", multimodal::GATEWAY_PIPELINE_PROCESSOR)
                .label("mm_item_hints", "true")
                .label(
                    "mm_item_detail",
                    if applies_detail { "true" } else { "false" },
                )
                .build()
        };
        let first = decode(true);
        let detailed = WireConstraint {
            requires_media_refs: true,
            detail: true,
            ..grpc_wire(RuntimeType::Vllm)
        };
        let plain = WireConstraint {
            detail: false,
            ..detailed
        };
        assert!(takes_the_built_request(
            &first,
            &decode(true),
            "m",
            detailed,
            false
        ));
        assert!(
            !takes_the_built_request(&first, &decode(false), "m", detailed, false),
            "a decode without mm_item_detail must not take a detailed wire"
        );
        assert!(takes_the_built_request(
            &first,
            &decode(false),
            "m",
            plain,
            false
        ));
    }

    fn prepared_epd_overload_fixture(
        policies: PolicyRegistry,
        overload_shed: bool,
    ) -> (
        Arc<WorkerRegistry>,
        WorkerSelectionStage,
        Vec<Arc<dyn Worker>>,
    ) {
        use crate::routers::grpc::common::stages::encode::test_capability;

        let registry = Arc::new(WorkerRegistry::new());
        registry.set_overload_shed(overload_shed);
        let mut encoders: Vec<Arc<dyn Worker>> = Vec::new();
        for (port, role) in [
            (8970, WorkerType::Encode),
            (8971, WorkerType::Encode),
            (8972, WorkerType::Prefill),
            (8973, WorkerType::Decode),
        ] {
            let capability = test_capability(role, 2);
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                    .model(ModelCard::new("epd-overload-model"))
                    .worker_type(role)
                    .runtime_type(RuntimeType::Sglang)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .label("supports_vision", "true")
                    .label(
                        "sglang_prepared",
                        serde_json::to_string(&capability).unwrap(),
                    )
                    .label("sglang_prepared_key", "same-pd-contract")
                    .label(
                        "mm_processor",
                        if role == WorkerType::Encode {
                            "smg"
                        } else {
                            ""
                        },
                    )
                    .label("mm_media_ref_schemes", "http,https,data")
                    .build(),
            );
            registry.register(Arc::clone(&worker)).unwrap();
            if role == WorkerType::Encode {
                encoders.push(worker);
            }
        }
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(policies),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        (registry, stage, encoders)
    }

    #[tokio::test]
    async fn prepared_retry_preserves_a_numbered_pair_and_skips_the_refused_encoder() {
        use smg_grand_central::document::{AppliedSpec, PolicySpec};

        use crate::routers::{
            common::placement::tests::engine_on,
            grpc::{
                common::stages::request_execution::tests::prepared_image_plan,
                proto_wrapper::ProtoGenerateRequest,
            },
        };

        let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        let (registry, classic, encoders) = prepared_epd_overload_fixture(policies, false);
        let model = "epd-overload-model";
        let add = |port, role| {
            let worker = prepared_worker(model, port, role, Some(&sample_capability(role)), None);
            registry.register(Arc::clone(&worker)).unwrap();
            worker
        };
        let prefill = add(8974, WorkerType::Prefill);
        let decode = add(8975, WorkerType::Decode);
        let policies = PolicyRegistry::for_engine(PolicyConfig::RoundRobin, Default::default());
        let mut spec = PolicySpec::epd_presets(
            "consistent_hashing",
            "consistent_hashing",
            "consistent_hashing",
        )
        .unwrap();
        spec.profiles
            .get_mut("encode")
            .unwrap()
            .filter
            .retain(|f| f.name() != "healthy");
        let header = "x-smg-target-worker";
        spec.view.headers.push(header.into());
        let stages = crate::config::RouterConfig::hosted_stages(None);
        let applied = AppliedSpec::validate_in(&spec, &stages, &[]).unwrap();
        assert!(applied.names_target());
        engine_on(&policies, applied);
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(policies),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        let mut ctx = dispatch_ctx(model, grpc_wire(RuntimeType::Sglang));
        ctx.routing.needs_vision = true;
        ctx.wire.requires_media_refs = true;
        ctx.headers = Some(HeaderMap::from_iter([(
            http::header::HeaderName::from_static(header),
            HeaderValue::from_static("1"),
        )]));
        ctx.encode_outputs = Some(EncodeOutputs::PreparedInput(Box::new(prepared_image_plan(
            1,
        ))));
        ctx.workers = Some(WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill: Arc::clone(&prefill),
            decode: Placed::from(Arc::clone(&decode)),
            runtime_type: RuntimeType::Sglang,
        });
        ctx.tried.push(encoders[0].base_url().to_owned());
        let plan = ExecutionPlan::EncodePrefillDecode {
            request: ProtoGenerateRequest::Sglang(Box::default()),
        };
        // The load bound would otherwise keep only the idle, refused encoder.
        let _busy = WorkerLoadGuard::with_key(Arc::clone(&encoders[1]), None);
        for selection in [&classic, &stage] {
            selection.reselect(&mut ctx, &plan).await.unwrap();
            let picked = ctx.workers.as_ref().unwrap();
            assert!(Arc::ptr_eq(picked.prefill_worker().unwrap(), &prefill));
            assert!(Arc::ptr_eq(picked.decode_worker().unwrap(), &decode));
            assert!(Arc::ptr_eq(
                &picked.encode_assignments().unwrap()[0].worker,
                &encoders[1]
            ));
        }
        // A healthy encoder serving a different prefill must not suppress overload fallback.
        for (port, role) in [(8976, WorkerType::Prefill), (8977, WorkerType::Encode)] {
            let mut cap = sample_capability(role);
            cap["embedding_backend"] = "other".into();
            registry
                .register(prepared_worker(model, port, role, Some(&cap), None))
                .unwrap();
        }
        registry.set_worker_overloaded(&encoders[1], true);
        for selection in [&classic, &stage] {
            selection.reselect(&mut ctx, &plan).await.unwrap();
            assert!(Arc::ptr_eq(
                &ctx.workers.as_ref().unwrap().encode_assignments().unwrap()[0].worker,
                &encoders[1]
            ));
        }
        registry.set_worker_overloaded(&encoders[1], false);
        stage.reselect(&mut ctx, &plan).await.unwrap();
        registry.remove_by_url(prefill.url());
        assert!(stage.reselect(&mut ctx, &plan).await.is_err());
    }

    fn hashing_encoders(overload_shed: bool) -> PolicyRegistry {
        let mode = WorkerSelectionMode::EncodePrefillDecode;
        shedding(mode, PolicyConfig::ConsistentHashing, overload_shed)
    }

    #[test]
    fn epd_encode_overload_falls_back_when_shed_disabled() {
        let (registry, stage, encoders) =
            prepared_epd_overload_fixture(hashing_encoders(false), false);
        for encoder in &encoders {
            registry.set_worker_overloaded(encoder, true);
        }
        let result = stage.select_encode_prefill_decode_workers(
            "epd-overload-model",
            PlacementInputs::default(),
            &[vec![0xaa, 0xbb]],
            EpdDemands {
                wire: None,
                encode: MediaDemands {
                    media_refs: false,
                    vision: true,
                    pipeline: PipelinePin::Any,
                    refs_stripped_decode: false,
                    hints: false,
                    detail: false,
                },
                decode_vision: false,
                image_fanout: false,
                partition: CachePartitionDemand::default(),
            },
            None,
        );
        let (assigned, prefill, decode, runtime) = result.unwrap_or_else(|_| {
            panic!("all-overloaded encode pool must fall back when shed is disabled")
        });
        assert_eq!(runtime, RuntimeType::Sglang);
        assert_eq!(assigned.len(), 1);
        assert!(
            assigned[0].worker.url() == "grpc://127.0.0.1:8970"
                || assigned[0].worker.url() == "grpc://127.0.0.1:8971"
        );
        assert_eq!(prefill.url(), "grpc://127.0.0.1:8972");
        assert_eq!(decode.url(), "grpc://127.0.0.1:8973");
    }

    #[tokio::test]
    async fn epd_encode_overload_sheds_when_shed_enabled() {
        let (registry, stage, encoders) =
            prepared_epd_overload_fixture(hashing_encoders(true), true);
        for encoder in &encoders {
            registry.set_worker_overloaded(encoder, true);
        }
        let refusal = stage
            .admit_encode_prefill_decode_workers(
                "epd-overload-model",
                PlacementInputs::default,
                None,
                &[vec![0xaa, 0xbb]],
                fanned_out(true),
                || pictured(1),
            )
            .await
            .err()
            .expect("every encoder is over its thresholds");
        assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            "worker_overload_protection_shed"
        );
    }

    #[test]
    fn classic_epd_encode_overload_sheds_when_shed_enabled() {
        let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        let (registry, stage, encoders) = prepared_epd_overload_fixture(policies, true);
        for encoder in &encoders {
            registry.set_worker_overloaded(encoder, true);
        }
        let err = stage.select_encode_prefill_decode_workers(
            "epd-overload-model",
            PlacementInputs::default(),
            &[vec![0xaa, 0xbb]],
            EpdDemands {
                wire: None,
                encode: MediaDemands {
                    media_refs: false,
                    vision: true,
                    pipeline: PipelinePin::Any,
                    refs_stripped_decode: false,
                    hints: false,
                    detail: false,
                },
                decode_vision: false,
                image_fanout: false,
                partition: CachePartitionDemand::default(),
            },
            None,
        );
        assert!(matches!(err, Err(EpdSelectionFailure::Unavailable)));
        let response = stage.selection_failure(
            "epd-overload-model",
            &[WorkerType::Prefill, WorkerType::Decode, WorkerType::Encode],
            None,
            MediaDemands::NONE,
        );
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[test]
    fn classic_epd_encode_overload_fallback_ignores_incompatible_healthy_encoder() {
        let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        let (registry, stage, encoders) = prepared_epd_overload_fixture(policies, false);
        for encoder in &encoders {
            registry.set_worker_overloaded(encoder, true);
        }
        let vllm_encoder: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:8999")
                .model(ModelCard::new("epd-overload-model"))
                .worker_type(WorkerType::Encode)
                .runtime_type(RuntimeType::Vllm)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .label("supports_vision", "true")
                .label("supports_ec_transfer", "true")
                .label("ec_role", "ec_producer")
                .label("ec_connector", "ECCPUConnector")
                .build(),
        );
        registry.register(Arc::clone(&vllm_encoder)).unwrap();
        assert!(vllm_encoder.is_available());
        assert!(ec_role(vllm_encoder.as_ref(), "ec_producer"));

        let (assigned, prefill, decode, runtime) = stage
            .select_encode_prefill_decode_workers(
                "epd-overload-model",
                PlacementInputs::default(),
                &[vec![0xaa, 0xbb]],
                EpdDemands {
                    wire: None,
                    encode: MediaDemands {
                        media_refs: false,
                        vision: true,
                        pipeline: PipelinePin::Any,
                        refs_stripped_decode: false,
                        hints: false,
                        detail: false,
                    },
                    decode_vision: false,
                    image_fanout: false,
                    partition: CachePartitionDemand::default(),
                },
                None,
            )
            .unwrap_or_else(|_| {
                panic!("healthy incompatible encoder must not block overloaded compatible fallback")
            });
        assert_eq!(runtime, RuntimeType::Sglang);
        assert_eq!(assigned.len(), 1);
        assert!(
            assigned[0].worker.url() == "grpc://127.0.0.1:8970"
                || assigned[0].worker.url() == "grpc://127.0.0.1:8971"
        );
        assert_eq!(prefill.url(), "grpc://127.0.0.1:8972");
        assert_eq!(decode.url(), "grpc://127.0.0.1:8973");
    }

    #[test]
    fn epd_encode_overload_fallback_preserves_healthy_encoder_with_stalled_prefill() {
        use smg_worker::identity::basic::StallReason;

        let (registry, stage, _encoders) =
            prepared_epd_overload_fixture(hashing_encoders(false), false);
        let prefill_worker = registry.get_by_url("grpc://127.0.0.1:8972").unwrap();
        prefill_worker.set_stall(Some(StallReason::Wedged));
        let vllm_encoder: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:8999")
                .model(ModelCard::new("epd-overload-model"))
                .worker_type(WorkerType::Encode)
                .runtime_type(RuntimeType::Vllm)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .label("supports_vision", "true")
                .label("supports_ec_transfer", "true")
                .label("ec_role", "ec_producer")
                .label("ec_connector", "ECCPUConnector")
                .build(),
        );
        registry.register(Arc::clone(&vllm_encoder)).unwrap();
        assert!(vllm_encoder.is_available());
        assert!(ec_role(vllm_encoder.as_ref(), "ec_producer"));
        registry.set_worker_overloaded(&vllm_encoder, true);

        let (assigned, prefill, decode, runtime) = stage
            .select_encode_prefill_decode_workers(
                "epd-overload-model",
                PlacementInputs::default(),
                &[vec![0xaa, 0xbb]],
                EpdDemands {
                    wire: None,
                    encode: MediaDemands {
                        media_refs: false,
                        vision: true,
                        pipeline: PipelinePin::Any,
                        refs_stripped_decode: false,
                        hints: false,
                        detail: false,
                    },
                    decode_vision: false,
                    image_fanout: false,
                    partition: CachePartitionDemand::default(),
                },
                None,
            )
            .unwrap_or_else(|_| {
                panic!("stalled prefill must still pair with healthy compatible encoder")
            });
        assert_eq!(runtime, RuntimeType::Sglang);
        assert_eq!(assigned.len(), 1);
        assert!(
            assigned[0].worker.url() == "grpc://127.0.0.1:8970"
                || assigned[0].worker.url() == "grpc://127.0.0.1:8971"
        );
        assert_eq!(prefill.url(), "grpc://127.0.0.1:8972");
        assert_eq!(decode.url(), "grpc://127.0.0.1:8973");

        let (registry_b, stage_b, encoders_b) =
            prepared_epd_overload_fixture(hashing_encoders(false), false);
        let prefill_b = registry_b.get_by_url("grpc://127.0.0.1:8972").unwrap();
        prefill_b.set_stall(Some(StallReason::Wedged));
        registry_b.set_worker_overloaded(&encoders_b[1], true);

        for seed in 0u8..8 {
            let (assigned_b, prefill_sel, decode_sel, runtime_b) = stage_b
                .select_encode_prefill_decode_workers(
                    "epd-overload-model",
                    PlacementInputs::default(),
                    &[vec![seed, 0xbb]],
                    EpdDemands {
                        wire: None,
                        encode: MediaDemands {
                            media_refs: false,
                            vision: true,
                            pipeline: PipelinePin::Any,
                            refs_stripped_decode: false,
                            hints: false,
                            detail: false,
                        },
                        decode_vision: false,
                        image_fanout: false,
                        partition: CachePartitionDemand::default(),
                    },
                    None,
                )
                .unwrap_or_else(|_| {
                    panic!("stalled prefill must select healthy compatible encoder")
                });
            assert_eq!(runtime_b, RuntimeType::Sglang);
            assert_eq!(assigned_b.len(), 1);
            assert_eq!(assigned_b[0].worker.url(), "grpc://127.0.0.1:8970");
            assert_eq!(prefill_sel.url(), "grpc://127.0.0.1:8972");
            assert_eq!(decode_sel.url(), "grpc://127.0.0.1:8973");
        }
    }

    #[test]
    fn cold_context_selection_failure_does_not_scan_outside_pinned_wire() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use openai_protocol::worker::WorkerStatus;

        use crate::routers::{
            common::{
                overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
                snapshot::test_support::counted,
            },
            error::extract_error_code_from_response,
        };

        const MODEL: &str = "cold-wire-model";
        let registry = Arc::new(WorkerRegistry::new());
        registry.set_overload_shed(true);

        let sgl: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:19901")
                .model(ModelCard::new(MODEL).with_context_length(4096))
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        sgl.set_status(WorkerStatus::Ready);
        assert!(sgl.set_overloaded(true));
        registry.register(Arc::clone(&sgl)).expect("register sgl");

        let vllm_reads = Arc::new(AtomicUsize::new(0));
        let vllm_inner = BasicWorkerBuilder::new("grpc://127.0.0.1:19902")
            .model(ModelCard::new(MODEL).with_context_length(4096))
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build();
        vllm_inner.set_status(WorkerStatus::Ready);
        let vllm = counted(vllm_inner, Arc::clone(&vllm_reads));
        registry.register(vllm).expect("register vllm");

        // Fresh generation: no prior selection has initialized `window_floors`.
        vllm_reads.store(0, Ordering::Relaxed);
        let stage = regular_stage(Arc::clone(&registry));
        let sgl_wire = Some(WireConstraint {
            runtime: RuntimeType::Sglang,
            connection: ConnectionMode::Grpc,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
            detail: false,
        });
        let resp = stage.context_selection_failure(
            MODEL,
            sgl_wire,
            MediaDemands::NONE,
            CachePartitionDemand::default(),
            ContextRequirements::of_counts(100, 10),
            placement::SingleMiss::UNSAID,
            None,
        );
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            extract_error_code_from_response(&resp),
            WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE
        );
        assert_eq!(
            vllm_reads.load(Ordering::Relaxed),
            0,
            "cold refusal must not scan workers outside the pinned wire"
        );
        assert!(
            stage
                .canonical_snapshot(MODEL)
                .cached_floor(RoutingPool::GrpcPipelineRegular, MODEL)
                .is_none(),
            "cold refusal must not lazily populate window_floors"
        );
    }

    #[test]
    fn grpc_context_selection_failure_and_disaggregated_role_verdict_avoid_scans() {
        use openai_protocol::worker::WorkerStatus;

        use crate::routers::{
            common::overload::{
                take_selection_overloaded_scan_steps, WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
            },
            error::extract_error_code_from_response,
        };

        const MODEL: &str = "grpc-zero-scan-model";
        let registry = Arc::new(WorkerRegistry::new());
        registry.set_overload_shed(true);
        let make = |url: &str, runtime: RuntimeType, wtype: WorkerType| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new(MODEL).with_context_length(4096))
                    .worker_type(wtype)
                    .runtime_type(runtime)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };
        for i in 0..8 {
            let r = make(
                &format!("grpc://127.0.0.1:{}", 19910 + i),
                RuntimeType::Sglang,
                WorkerType::Regular,
            );
            assert!(r.set_overloaded(true));
            registry.register(r).expect("register regular");

            let p = make(
                &format!("grpc://127.0.0.1:{}", 19930 + i),
                RuntimeType::Sglang,
                WorkerType::Prefill,
            );
            assert!(p.set_overloaded(true));
            registry.register(p).expect("register prefill");
        }

        let stage = regular_stage(Arc::clone(&registry));
        let sgl_wire = Some(WireConstraint {
            runtime: RuntimeType::Sglang,
            connection: ConnectionMode::Grpc,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
            detail: false,
        });
        let demand = ContextRequirements::of_counts(100, 10);
        // Warm window_floor once (as normal selection does on this generation).
        let snap = stage.canonical_snapshot(MODEL);
        assert!(demand
            .left_by(&snap, &[RoutingPool::GrpcPipelineRegular], MODEL)
            .binds_nobody());

        let _ = take_selection_overloaded_scan_steps();
        let resp = stage.context_selection_failure(
            MODEL,
            sgl_wire,
            MediaDemands::NONE,
            CachePartitionDemand::default(),
            demand,
            placement::SingleMiss::UNSAID,
            None,
        );
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            extract_error_code_from_response(&resp),
            WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE
        );
        assert_eq!(
            take_selection_overloaded_scan_steps(),
            0,
            "warm context_selection_failure must answer without scanning"
        );

        assert!(matches!(
            stage.disaggregated_role_verdict(MODEL, RoutingPool::GrpcPrefill, None),
            PlacementFailure::AllOverloaded(_)
        ));
        assert_eq!(
            take_selection_overloaded_scan_steps(),
            0,
            "unpinned disaggregated_role_verdict must answer without scanning"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn select_regular_arms_single_pool_hold_while_ticket_waits() {
        use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
        use smg_worker::{
            identity::basic::{ConnectionMode, RuntimeType},
            test_support::no_health_check,
        };

        use crate::routers::{
            common::placement::hold::{engine_under, holding_spec},
            grpc::backend_client::BasicWorkerBuilder,
        };

        const MODEL: &str = "grpc-select-regular-hold";
        let registry = Arc::new(WorkerRegistry::new());
        let grpc_worker = BasicWorkerBuilder::new("grpc://127.0.0.1:9711")
            .connection_mode(ConnectionMode::Grpc)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::Sglang)
            .models(vec![ModelCard::new(MODEL)])
            .status(WorkerStatus::Ready)
            .health_config(no_health_check())
            .build();
        let grpc_id = registry.register(Arc::new(grpc_worker)).expect("grpc");
        let http_worker = BasicWorkerBuilder::new("http://127.0.0.1:9712")
            .connection_mode(ConnectionMode::Http)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::Sglang)
            .models(vec![ModelCard::new(MODEL)])
            .status(WorkerStatus::Ready)
            .health_config(no_health_check())
            .build();
        registry.register(Arc::new(http_worker)).expect("http");

        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let engine = engine_under(&registry, &holding_spec(60_000, false));
        policies.set_engine(engine);
        policies.single_pool_holds().set_enabled(true);

        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::clone(&policies),
            WorkerSelectionMode::Regular,
            None,
        );
        let ask = |hold: Option<&placement::RequestHold>| {
            stage.select_regular(
                MODEL,
                ContextRequirements::default(),
                MediaDemands::NONE,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                &[],
                placement::Stated::nothing,
                placement::OwnPlacer(Some(engine)),
                None,
                hold,
                None,
            )
        };

        let full = ask(None)
            .expect("first gRPC request fills pool")
            .into_guard(None);
        assert_eq!(policies.single_pool_holds().tracked(), (0, 0));

        let hold = placement::RequestHold::default();
        assert!(ask(Some(&hold)).is_err());
        assert!(hold.waits(), "second gRPC request must hold on full pool");
        assert_eq!(
            policies.single_pool_holds().tracked(),
            (1, 1),
            "select_regular must arm SinglePoolHold while the gRPC ticket waits"
        );
        assert!(policies
            .single_pool_holds()
            .has_other(MODEL, RoutingPool::HttpRegular));
        assert!(!policies
            .single_pool_holds()
            .has_other(MODEL, RoutingPool::GrpcPipelineRegular));

        registry.remove(&grpc_id).expect("remove grpc worker");
        assert!(policies
            .single_pool_holds()
            .has_other(MODEL, RoutingPool::HttpRegular));

        let wait = placement::turn(hold, &policies).expect("ticket turn");
        drop((wait, full));
        assert_eq!(policies.single_pool_holds().tracked(), (0, 0));
    }
}

#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheet went")]
mod classic_encode_pair_rows;

#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheets went")]
mod classic_hard_demand_rows;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/worker_selection/under_controller.rs"]
mod under_controller;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/worker_selection/decode_window.rs"]
mod decode_window;
