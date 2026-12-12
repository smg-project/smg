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
use parking_lot::Mutex;
use smg_grand_central::{
    engine::{EncodeItems, Identity, InProcess, MediaCounts, References},
    store,
};
use smg_worker::{
    health::overload::{BRANCH_ALL_OVERLOADED_FALLBACK, STAGE_SELECTION},
    identity::{
        basic::{ConnectionMode, RuntimeType, Worker, WorkerLoadGuard, WorkerType},
        sampling_defaults::DEFAULT_SAMPLING_PARAMS_LABEL,
    },
    pd::{encode, prepared_input},
};
use tracing::{debug, error, warn};

use super::{
    cache_partition::{self, CachePartitionDemand},
    context_length::{output_budget, pair_context_length},
    helpers,
    pd_protocol::{EncodeHandoff, PdProtocol},
    ContextRequirements,
};
#[cfg(test)]
use crate::observability::log_throttle::KeyedLogThrottle;
use crate::{
    middleware::{tenant_resolution::AcceptedAt, SHED_RETRY_AFTER_SECS},
    observability::metrics::{metrics_labels, Metrics},
    policies::{
        hash_ring::HashRing, policy_reads_hash_ring, with_prefill_image_prefix, CacheNamespace,
        LoadBalancingPolicy, PolicyRegistry, PrefillImagePrefix, SelectWorkerInfo, Side,
        WorkerRole,
    },
    routers::{
        common::{
            attempt_ledger::AttemptLedger,
            kv_transfer::is_moriio_worker,
            overload,
            pair_index::{PdPairIndex, PdWire},
            pd_admission::{self, PdAdmissionGuard, Tried},
            placement::{
                self, CandidateFilter, PairFailure, PipelinePin, Placed, PlacementFailure,
                PlacementInputs, RefusalSite,
            },
            prefill_admission::{
                acquire_prefill, PrefillAcquireError, PrefillAdmission, PrefillAdmissionRejection,
                PrefillAhead, PrefillCandidateError, PrefillSelectionContext,
            },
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
        },
        inference_pool::{
            backend_tls_unsupported, pool_unavailable, pool_unsupported_mode, scope_of_meta,
            InferencePoolScope,
        },
        prefill_queue_full, prefill_queue_timeout,
    },
};

/// Result type for PD worker pair selection: (prefill, decode, runtime_type)
#[cfg(any(test, feature = "test-util"))]
type PdWorkerPair = (Arc<dyn Worker>, Arc<dyn Worker>, RuntimeType);

/// A PD pair as the placement answers it: each worker as a [`Placed`],
/// which that side's load guard is made from.
type PlacedPdPair = (Placed, Placed, RuntimeType);

/// A PD pair the Prefill admission seated: the prefill's handle, whose
/// load the admission holds ahead of its send ([`PrefillAhead`]), and the
/// decode as its placement answered it, which the dispatch makes its
/// guard from.
type AdmittedPdPair = (Arc<dyn Worker>, Placed, RuntimeType);

/// The candidate predicate of a request carrying media references with no
/// pipeline pin: only workers that process them themselves. The stage
/// derives its own predicate from the request's media demands
/// (`MediaDemands::accepts_refs`); the tests hand this one to the helpers.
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
    /// The references carry per-item hints and no push encoder that would
    /// take them applies hints.
    HintsNotApplied,
    /// The references carry non-`auto` per-item `detail` and no push encoder
    /// that would take them applies `detail`.
    DetailNotApplied,
    /// No pair gives the request's cache partition fields to its engines.
    CachePartitionUnsupported(CachePartitionDemand),
}

impl PrefillCandidateError for EpdSelectionFailure {
    fn is_at_capacity(&self) -> bool {
        matches!(self, Self::Placement(failure) if failure.is_at_capacity())
    }
}

/// Why a prefill/decode selection produced nothing: the placement's own
/// verdict for the role that failed, or a request carrying pixel media for a
/// model that pairs no prefill worker with a vision encoder.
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

/// Result type for EPD worker selection: (encode assignments, prefill, decode, runtime_type).
#[cfg(any(test, feature = "test-util"))]
type EncodePrefillDecodeWorkerSelection = (
    Vec<EncodeWorkerAssignment>,
    Arc<dyn Worker>,
    Arc<dyn Worker>,
    RuntimeType,
);

/// An EPD selection as the placement answers its pair: the prefill and the
/// decode each as a [`Placed`], which that side's load guard is made from.
type PlacedEpdSelection = (Vec<EncodeWorkerAssignment>, Placed, Placed, RuntimeType);

/// Grand Central's ask of an encode request with items, to make again with
/// another filter in the request's filter's place: its arm lends it to the
/// classic lines it calls behind a miss
/// ([`WorkerSelectionStage::encode_by_engine`]).
type AskedAgain<'a> =
    &'a dyn for<'f> Fn(CandidateFilter<'f>) -> Result<PlacedEpdSelection, Box<PairFailure>>;

/// An EPD selection the Prefill admission seated, its pair as
/// [`AdmittedPdPair`] holds one.
type AdmittedEpdSelection = (
    Vec<EncodeWorkerAssignment>,
    Arc<dyn Worker>,
    Placed,
    RuntimeType,
);

/// Client-visible, gateway-owned code for a request refused ahead of worker
/// selection because it had already waited longer than the queue timeout
/// inside the gateway.
pub(crate) const SELECTION_QUEUE_TIMEOUT_ERROR_CODE: &str = "selection_queue_timeout";

/// What an encode request states for Grand Central alone: what its
/// pair states ([`placement::Stated`]), and the media it carries, by count.
/// The stage's call makes it where the engine decides, and nowhere else.
#[derive(Clone, Copy, Default)]
struct EncodeStated {
    stated: placement::Stated,
    media: MediaCounts,
}

/// What the statement of an encode request's items keeps for the ask it
/// answers ([`WorkerSelectionStage::encode_ask`]): each key's text, the
/// keys that borrow those texts, and the one key's text.
#[derive(Default)]
struct EncodeKeys<'a> {
    texts: Vec<String>,
    keys: Vec<Identity<'a>>,
    one: Option<String>,
}

/// Worker selection stage: Select appropriate worker(s) based on routing mode
pub(crate) struct WorkerSelectionStage {
    worker_registry: Arc<WorkerRegistry>,
    policy_registry: Arc<PolicyRegistry>,
    mode: WorkerSelectionMode,
    prefill_admission: Option<Arc<PrefillAdmission>>,
    /// The longest a request may have waited inside the gateway when it
    /// reaches selection; `None` leaves the wait unbounded.
    queue_timeout: Option<Duration>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorkerSelectionMode {
    /// Regular mode: select single worker
    Regular,
    /// PD mode: select prefill + decode workers
    PrefillDecode,
    /// EPD mode: select encode + prefill + decode workers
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

    /// Refuse a request that reaches selection more than `timeout` after the
    /// gateway accepted it (`--queue-timeout-secs`); zero leaves the wait
    /// unbounded.
    pub(crate) fn with_queue_timeout(mut self, timeout: Duration) -> Self {
        self.queue_timeout = (!timeout.is_zero()).then_some(timeout);
        self
    }

    /// The acceptance stamp this selection is bounded by, taken from the
    /// request's meta once: the first selection of a request takes it, a later
    /// pipeline run of the same request (a Responses tool loop iteration, with
    /// the same meta) finds it spent and runs unbounded, as it did not wait
    /// inside the gateway. `None` without a bound, a meta or a fresh stamp.
    fn acceptance_for_selection(&self, ctx: &RequestContext) -> Option<Instant> {
        self.queue_timeout?;
        ctx.input
            .tenant_request_meta
            .as_ref()?
            .extension::<AcceptedAt>()?
            .take_for_selection()
    }

    /// The 503 for a request held past the queue timeout since `accepted`
    /// (the admission grant where there is one, else the gateway's acceptance),
    /// before any worker is read: the admission bound caps how many requests
    /// the gateway holds, not for how long, and a gateway that falls behind
    /// its own ingress (tokenization, selection) would otherwise dispatch
    /// requests that waited minutes to workers that are not overloaded at all,
    /// so neither the overload shed nor the admission queue ever answers.
    /// Checked again after the prefill admission wait of a PD or EPD request,
    /// which can outlast the bound, and after a regular request's wait for
    /// its controller's answer, which is cut at the bound
    /// ([`Self::admit_within_budget`]) and can land right at it. An encode
    /// request's wait for its controller's answer, `CONTROLLER_WAIT` at
    /// most, stands inside the prefill admission: under its budget, and
    /// ahead of this second check. An ask that states its controller's
    /// ticket waits as long as the ticket has left, and that wait is held
    /// to the bound as any ask's is: a ticket's time on its turn alone is
    /// no part of it ([`held_turn`]). Terminal for the retry layer, like
    /// every shed, with the same back-off hint as the admission queue's
    /// refusals.
    fn refuse_if_expired(&self, ctx: &RequestContext, accepted: Instant) -> Option<Response> {
        let timeout = self.queue_timeout?;
        let waited = waited_past_timeout(accepted, AcceptedAt::clock_now(), timeout)?;
        Some(Self::queue_timeout_refusal(ctx, waited, timeout))
    }

    /// The 503 of a request that waited `waited`, past the queue timeout.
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

    /// `admission`, a prefill admission wait, held to the remaining budget of
    /// the bound: when the budget runs out the waiter is dropped (its queue
    /// ticket goes with it) and the request is refused as one held past the
    /// queue timeout; without a bound the wait is the prefill queue's own.
    /// A regular request's ask of its controller is held to the budget the
    /// same way, the ask at a ticket's turn too: an ask cut there leaves no
    /// answer, and a lease of a late one is given up.
    ///
    /// Returned as a future rather than awaited in an `async fn`: an async
    /// body keeps the slot of a parameter it has moved on, so the admission
    /// (over a kilobyte of selection state) sat in this frame and again in
    /// the timeout it was moved into, and the stage's boxed future, one
    /// allocation per request, paid for both.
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

    /// A disaggregated selection admitted within the budget
    /// ([`Self::admit_within_budget`]) and still within it afterwards: an
    /// admission that lands right at the bound gives its claim back instead
    /// of taking a worker.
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

/// How long a request accepted at `accepted` has waited by `now`, when that
/// exceeds `timeout`.
pub(crate) fn waited_past_timeout(
    accepted: Instant,
    now: Instant,
    timeout: Duration,
) -> Option<Duration> {
    let waited = now.saturating_duration_since(accepted);
    (waited > timeout).then_some(waited)
}

/// The wait of a request that an admission holds, as the stage awaits it
/// in each of its modes: the hold of the next ask, and the request's
/// acceptance stamp moved on by the wait. A ticket's time is no part of
/// the queue bound.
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
    /// Called by the pipeline on the stage's own type. It is no
    /// `PipelineStage` impl: that trait boxes the future of every call, an
    /// allocation per request, and the pipeline never needs this stage as a
    /// trait object.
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

/// What one selection reads from the request before any worker is picked:
/// the media it carries and what that demands of a worker, the context
/// requirements, the routing text and token ids, the keys, the wire the
/// request type pins, and the model. Gathered once ([`Self::gather`]), kept
/// for the retries in the routing snapshot ([`Self::snapshot`]; the token
/// ids excepted: a retry reads them off the retained plan), read by the
/// pick ([`WorkerSelectionStage::select`]).
struct SelectionInputs<'a> {
    intermediate: Option<&'a multimodal::MultimodalIntermediate>,
    /// Media references are forwarded: only a worker that advertises
    /// worker-side processing takes them.
    media_refs: bool,
    /// Pixel media (an image or a video) only goes to workers that accept
    /// vision input: regular mode's single worker takes the whole request,
    /// and the disaggregated sides their shares of it (see `PairDemands`).
    needs_vision: bool,
    /// The model's answer to whether its language model reads the grid
    /// tensors, kept in the routing snapshot for the dispatch
    /// (`RoutingSnapshot::language_model_reads_grids`).
    language_model_reads_grids: bool,
    context_requirements: ContextRequirements,
    demand: PairDemands,
    text: Option<&'a str>,
    /// The prepared request's token ids, for PrefixHash policy support.
    ids: &'a [u32],
    headers: Option<&'a HeaderMap>,
    rid_key: Option<String>,
    /// The body's `rid` as the request states it: the placement is handed
    /// it. The routing snapshot keeps it for the retries where the sticky
    /// key derives from it, and for a pair's decode call under a controller
    /// ([`Self::snapshot`]). Elsewhere no retry reads it and none is copied.
    rid: Option<&'a str>,
    /// Whether the routing snapshot keeps a copy of the text: always without
    /// token ids, and with them only for a policy that reads text next to
    /// the ids (cache_aware routes on the ids and would copy the whole
    /// rendered prompt for nothing).
    keep_text: bool,
    cache_namespace: Option<CacheNamespace>,
    /// The request's media demands. The single worker takes the whole
    /// request, so it must meet every one of them; the disaggregated sides
    /// take the references' predicate (a worker that processes them, on
    /// the side of the pipeline pin the plan carries) from the inputs and
    /// their vision demands from `PairDemands` in the pair selection.
    media: MediaDemands,
    /// The cache partition fields the request carries: each worker that
    /// builds or runs it must give them to its engine.
    partition: CachePartitionDemand,
    wire: Option<WireConstraint>,
    model_id: &'a str,
}

/// Per-request media-reference constraints carried from prompt preparation into
/// worker selection.
#[derive(Clone, Copy, Debug)]
struct MediaRefSelection {
    pipeline: PipelinePin,
    hints: bool,
    detail: bool,
}

impl<'a> SelectionInputs<'a> {
    /// Gather worker-selection demands from request input, preparation output,
    /// multimodal state, and media-reference capability flags.
    fn gather(
        stage: &WorkerSelectionStage,
        input: &'a RequestInput,
        prep: &'a PreparationOutput,
        intermediate: Option<&'a multimodal::MultimodalIntermediate>,
        refs: Option<&'a multimodal::MediaPlan>,
        media_refs_selection: MediaRefSelection,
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
        // The preprocessed media's answer, or a references plan's for a
        // single sample in prefill/decode mode: there alone a
        // language-model-only decode worker may take the stripped side of
        // such a plan. Every other request keeps `true`, the answer that
        // keeps the refusal.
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
        // A references request whose decode side can be stripped may fall
        // back to a language-model-only decode worker: no reference reaches
        // that side. A decode worker with the encoder stays preferred
        // (`decode_side_needs_vision`).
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

        // Text is copied only when a configured policy would actually read it
        // (see the `keep_text` field).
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
        // Selected-token scoring and LoRA selection are currently supported
        // only by SGLang gRPC. Pin initial selection as well as retries so a
        // mixed-runtime pool cannot silently run a LoRA request on the base model.
        let wire = input.request_type.pins_sglang().then_some(WireConstraint {
            runtime: RuntimeType::Sglang,
            connection: ConnectionMode::Grpc,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
            detail: false,
        });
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
        }
    }

    /// The token ids as a routing hint: none when the request has none.
    fn tokens(&self) -> Option<&'a [u32]> {
        if self.ids.is_empty() {
            None
        } else {
            Some(self.ids)
        }
    }

    /// The selection inputs that survive the request drop, the token ids
    /// excepted (a retry reads them off the retained plan): retry attempts
    /// re-select from these.
    ///
    /// The body's `rid` is kept where the sticky key derives from it, and
    /// where `asked_again` says that the request's decode may be asked
    /// again behind its prefill, of the gateway's own engine or of its
    /// controller ([`WorkerSelectionStage::keeps_the_id_for_a_decode_call`]).
    /// That call is made for a body that states a `rid` no key derives
    /// from, and for no other request.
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
        }
    }

    /// The inputs as the placement reads them, with the candidate predicate
    /// the request's media references add.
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
            candidate_filter,
            tried: &[],
            hold: None,
            asked_again: false,
            missed: None,
        }
    }
}

impl WorkerSelectionStage {
    /// The selection behind [`Self::execute`]; a refusal it returns
    /// is reported there by [`Self::report_refusal`]. The request's inputs are
    /// gathered first and kept for the retries in the routing snapshot, the
    /// mode's pick runs on them (the single worker that meets every demand, or
    /// the pair admitted within the queue budget, with the encode assignments
    /// in EPD mode, and the Prefill admission slot it holds), and the selection
    /// is checked against the request's modalities and media references before
    /// it is stored.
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
                            && self.policy_registry.engine().is_none()
                            && self.policy_registry.get_prefill_policy().name() == "cache_aware"
                    })
                    .and_then(|media| multimodal::prefill_image_prefix(inputs.ids, media)),
            ),
        );

        // The mode's pick runs here and not in a future of its own: the
        // regular mode awaits its controller's answer alone, where it asks.
        // Read `model_id`, `media`, `partition`, `context_requirements`, and
        // `wire` straight off `inputs` rather than binding copies that stay
        // live alongside `inputs` across `.await` points.
        // The request's caller, for Grand Central alone: a first selection
        // states it off the request's input, where the engine decides.
        // Under a limit of tokens it states the body's own size too, where
        // the tenant rate limiter's reserve charges a tenant
        // (`RateLimitReserveStage`: the route handed it a cell, and the
        // request a tenant): the count of every prompt's token ids, the
        // reserve's own number. The call rides with three references. A
        // single request, a pair and an encode request state their caller
        // by this one call.
        let (policies, input) = (&self.policy_registry, &ctx.input);
        let caller = move || {
            let (headers, meta) = (&input.headers, &input.tenant_request_meta);
            let stated = placement::Stated::nothing();
            let callers = policies.callers();
            if input.rate_limit_cell.is_none() || meta.is_none() {
                return callers.states(stated, headers.as_ref(), meta.as_ref());
            }
            let size = || u32::try_from(prep.total_input_token_count()).unwrap_or(u32::MAX);
            callers.states_sized(stated, headers.as_ref(), meta.as_ref(), size)
        };
        let (workers, prefill_guard) = match self.mode {
            WorkerSelectionMode::Regular => {
                let meets_partition = |worker: &dyn Worker| inputs.partition.met_by(worker);
                let admits = inputs
                    .partition
                    .any()
                    .then_some(&meets_partition as CandidateFilter<'_>);
                // The registry's engine is read once, as the selection read
                // it. A gateway that started none is under no controller: it
                // reaches its selection at once and hands a literal none.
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
                    )
                } else {
                    let decider = own.decider(&self.policy_registry);
                    let mut answer = match &decider {
                        // Under a controller the request is asked, by its
                        // plain facts and no rule of this stage: no rule
                        // crosses in a frame. A request its route pins to a
                        // wire states that wire (`select_regular` says how
                        // a controller reads it). The ask states the
                        // request's caller, as the selection behind the
                        // wait does. The `let` ends every borrow the ask
                        // took of the request ahead of the wait.
                        placement::Decider::Controller(asking) => {
                            let ask = asking.ask(
                                &self.worker_registry,
                                inputs.model_id,
                                RoutingPool::GrpcPipelineRegular,
                                inputs.wire,
                                &inputs.placement(None),
                                caller().limited(inputs.context_requirements.output_tokens()),
                            );
                            // The ask runs under the queue bound, as a
                            // pair's does: a wait that outlasts the bound
                            // is cut there, and the request is refused as
                            // one held past it. An answer that lands at the
                            // bound falls here, and its lease is given up.
                            let asked = self.admit_within_budget(ctx, accepted, ask.map(Ok));
                            let answer = asked.await?;
                            let expired = accepted.and_then(|at| self.refuse_if_expired(ctx, at));
                            if let Some(refused) = expired {
                                return Err(refused);
                            }
                            Some(answer)
                        }
                        // Under no controller nobody is asked.
                        placement::Decider::Here(_) => None,
                    };
                    // The one selection, handed the answer: it holds the
                    // answer to the stage's rules over the pool as it
                    // stands behind the wait. A request an admission holds
                    // waits for its turn here, whoever decides, and is
                    // asked again with its ticket.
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
                        );
                        let Some(turn) = placement::turn(hold, &self.policy_registry) else {
                            break selected;
                        };
                        drop(selected);
                        // The wait, and a controller's ask behind it, are a
                        // held request's alone. They run in a future of
                        // their own, made at a hold: the stage's future
                        // keeps one pointer to it, and a request that is
                        // not held makes none. A ticket's time is no part
                        // of the queue bound, which that ask runs under:
                        // the acceptance stamp moves on by it
                        // ([`held_turn`]). The ask is lent the hold, and
                        // its frame states the hold's ticket. It waits as
                        // long as the ticket has left, and the bound cuts
                        // that wait. Its answer falls where the request is
                        // held past the bound, and its lease is given up.
                        let turned = Box::pin(async {
                            let (hold, accepted) = held_turn(turn, accepted).await?;
                            let placement::Decider::Controller(asking) = &decider else {
                                return Ok((hold, accepted, None));
                            };
                            let ask = asking.ask(
                                &self.worker_registry,
                                inputs.model_id,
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
                            let drawn = self.worker_registry.get_routing_pool(
                                inputs.model_id,
                                RoutingPool::GrpcPipelineRegular,
                            );
                            if !drawn.iter().any(|w| pool.accepts(w.as_ref())) {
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
                // A pair an admission holds waits for its turn ahead of the
                // prefill admission, whoever decides, and is asked again
                // with its ticket. A ticket's time is no part of the queue
                // bound: the acceptance stamp moves on by it ([`held_turn`]).
                let accepts_refs = |worker: &dyn Worker| inputs.media.accepts_refs(worker);
                let mut hold = placement::RequestHold::default();
                let (pair, guard) = loop {
                    // Borrow the selection's inputs across the wait. Each
                    // pass builds its own view with the same hold.
                    let lent = self.lends_a_pair_hold().then_some(&hold);
                    let placement = || PlacementInputs {
                        hold: lent,
                        ..inputs.placement(inputs.media_refs.then_some(&accepts_refs))
                    };
                    let admitted = self
                        .admit_selection_within_budget(
                            ctx,
                            accepted,
                            self.admit_pd_pair(
                                inputs.model_id,
                                placement,
                                // The key is read off the context for each
                                // ask: the loop keeps no copy of it.
                                ctx.state.sticky_key.as_deref(),
                                inputs.wire,
                                inputs.media,
                                inputs.demand,
                                ctx.state
                                    .routing_snapshot
                                    .as_ref()
                                    .and_then(|routing| routing.prefill_image_prefix.as_ref()),
                                // A first selection states the budget its
                                // demand holds, and the request's caller.
                                // The call is lent: the loop keeps the one
                                // copy, and the admission a reference.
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
                // The selection reads the hashes by reference: a prepared-input
                // plan lends its digests, the other two arms build their own.
                let hashes = if let Some(EncodeOutputs::PreparedInput(input)) =
                    ctx.state.encode_outputs.as_ref()
                {
                    Ok(Cow::Borrowed(input.hashes()))
                } else if let Some(plan) = ctx.state.multimodal_refs.as_ref() {
                    let refs = multimodal::assemble_media_refs(plan)
                        .map_err(multimodal::MmRefsError::into_response)?;
                    // Kept for request building, which sets this assembly on
                    // the wire.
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
                // A request of this mode that carries no item is a pair's,
                // and an admission of a pair's plan may hold it. It waits
                // for its turn here as the pair mode's does, and is asked
                // again with its ticket. An admission of an `epd` binding
                // holds a request the same way, with an item or with none.
                let accepts_refs = |worker: &dyn Worker| inputs.media.accepts_refs(worker);
                let mut hold = placement::RequestHold::default();
                let ((encode_assignments, prefill, decode, runtime_type), guard) = loop {
                    let request: &RequestContext = ctx;
                    let lent = self.lends_a_pair_hold().then_some(&hold);
                    let placement = || PlacementInputs {
                        hold: lent,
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
                            // This mode captures no context requirements, so
                            // this call reads the budget off the body, and
                            // the media's counts off what the stage holds of
                            // them. It states the request's caller under
                            // that budget, as a pair's selection does. The
                            // placement makes it only where Grand Central
                            // decides. The call takes its references by
                            // value.
                            move || EncodeStated {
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

        // Reject an unsupported (backend, modality) combination now that the
        // runtime is known, before request building assembles the payload only
        // to fail deep in assembly. Preparation refused the request before the
        // decode when no worker of the model took a modality
        // (`ensure_model_accepts_media`); this answers for the pools it let
        // through, where the pick may land on a worker whose engine does not.
        // The prefill side builds the request in disaggregated mode, so its
        // runtime is the one that must support the request's modalities.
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

    /// Per-attempt re-selection from the routing snapshot and the retained
    /// plan's prompt ids, after the request dropped at build. Candidates are
    /// pinned to the retained plan's wire (runtime + transport): the plan
    /// cannot be rebuilt for another flavor.
    /// vLLM EC handoffs are replica-bound and cannot replay the retained,
    /// pre-encode plan. Such requests terminate here instead of re-encoding.
    /// TokenSpeed EPD re-selects only the prefill/decode pair — the first dispatch
    /// already launched the encode jobs, and the plan carries their
    /// bootstrap rooms. A disaggregated retry takes a fresh Prefill
    /// admission slot for its new prefill worker, and states to Grand
    /// Central what the attempt before stated ([`Placed::stated`]) where the
    /// snapshot keeps no budget.
    pub(crate) async fn reselect(
        &self,
        ctx: &mut DispatchContext,
        plan: &ExecutionPlan,
    ) -> Result<(), Response> {
        self.reselect_workers(ctx, plan).await.map_err(|refusal| {
            self.report_refusal(
                "WorkerSelectionStage::reselect",
                ctx.request_id.as_deref(),
                &ctx.model_id,
                refusal,
            )
        })
    }

    /// The re-selection behind [`Self::reselect`].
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
        // The first selection's key, derived again from the `rid` it kept.
        let rid_key = self
            .policy_registry
            .derive_rid_key(ctx.routing.rid.as_deref());
        let cache_namespace = ctx.routing.cache_namespace;
        let headers = ctx.headers.as_ref();
        let model_id = ctx.model_id.as_str();
        let context_requirements = ctx.routing.context_requirements;
        // The retained wire carries the media-refs pin and the pipeline pin
        // (the helpers derive them too), the routing snapshot the pixel-media
        // fact.
        let wire = Some(ctx.wire);
        let media_refs = ctx.wire.requires_media_refs;
        // The first selection's reading of the decode side, replayed from
        // the snapshot: a stripped-side request keeps the language-model-only
        // decode exemption on the retry.
        let media = retry_media(ctx).with_refs_stripped_decode(
            self.refs_stripped_decode(media_refs, ctx.routing.language_model_reads_grids),
        );
        // A retry skips the workers that already answered this request
        // definitively (see `routers::common::attempt_ledger`), and stays on
        // the workers that decide its constraint as the first attempt's did
        // (`utils::WorkerDecoding::decides_alike`): the retained plan carries
        // that decision.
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
                // The request's caller, stated to Grand Central again off
                // the meta the build kept, under the spec in force at this
                // attempt. The placement makes this call only where the
                // engine decides.
                let (policies, caller) = (&self.policy_registry, ctx.caller.as_ref());
                let restated = move || {
                    let stated = placement::Stated::nothing();
                    policies.callers().states(stated, headers, caller)
                };
                // The registry's engine is read once, as at a first
                // attempt. A gateway that started none is under no
                // controller: it reads nothing of who decides.
                let own = placement::OwnPlacer(self.policy_registry.engine());
                let rid = ctx.routing.rid.as_deref();
                let decider = own.0.is_some().then(|| own.decider(&self.policy_registry));
                let answer = match &decider {
                    // Under a controller a retry is asked as a first
                    // attempt is, by its plain facts: the wire of its
                    // retained plan and the workers it tried, and no
                    // rule of this stage. The `let` ends every borrow
                    // the ask took of the request ahead of the wait.
                    Some(placement::Decider::Controller(asking)) => {
                        let asked = PlacementInputs {
                            text,
                            tokens,
                            headers,
                            rid_key,
                            rid,
                            cache_namespace,
                            candidate_filter: None,
                            tried: &ctx.tried,
                            hold: None,
                            asked_again: false,
                            missed: None,
                        };
                        let ask = asking.ask(
                            &self.worker_registry,
                            model_id,
                            RoutingPool::GrpcPipelineRegular,
                            wire,
                            &asked,
                            restated().limited(context_requirements.output_tokens()),
                        );
                        Some(ask.await)
                    }
                    // Under no controller nobody is asked.
                    Some(placement::Decider::Here(_)) | None => None,
                };
                let scope = scope_of_meta(ctx.caller.as_ref());
                // The one selection, handed the answer where one
                // stands: it holds the answer to the retry's own rules
                // over the pool as it stands behind the wait.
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
                            let drawn = self
                                .worker_registry
                                .get_routing_pool(model_id, RoutingPool::GrpcPipelineRegular);
                            if !drawn.iter().any(|w| pool.accepts(w.as_ref())) {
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
                // A `rid` the snapshot kept for a decode's call alone
                // ([`Self::keeps_the_id_for_a_decode_call`]) derives no key.
                // A retry drops it: its placement states none of it, and
                // neither does its decode's call, which reads this snapshot.
                let rid_key = if ctx.routing.rid.is_none() {
                    None
                } else if let Some(key) = rid_key {
                    Some(key)
                } else {
                    ctx.routing.rid = None;
                    None
                };
                let pinned = |worker: &dyn Worker| media.accepts_refs(worker) && admits(worker);
                let inputs = PlacementInputs {
                    text,
                    tokens,
                    headers,
                    rid_key,
                    rid: ctx.routing.rid.as_deref(),
                    cache_namespace,
                    candidate_filter: Some(&pinned),
                    tried: &ctx.tried,
                    hold: None,
                    asked_again: false,
                    missed: None,
                };
                // What the attempt before stated to Grand Central of its
                // body, as its decode's answer kept it. The body dropped at
                // the build, and the encode mode's snapshot keeps no budget.
                // The request's caller is stated again off the meta the
                // build kept, under the spec in force at this attempt, as a
                // single retry states it: a pair's, and an encode request's.
                // The placement makes this call only where the engine
                // decides, and lays the demand's budget over it where it
                // holds one. The call takes its references by value.
                let before = &ctx.workers;
                let policies = &self.policy_registry;
                let caller = ctx.caller.as_ref();
                let restated = move || {
                    let kept = before
                        .as_ref()
                        .and_then(WorkerSelection::decode)
                        .map_or_else(placement::Stated::nothing, Placed::stated);
                    policies.callers().states(kept, headers, caller)
                };
                let (pair, guard) = self
                    .admit_pd_pair(
                        model_id,
                        || inputs,
                        ctx.sticky_key.as_deref(),
                        wire,
                        media,
                        PairDemands::new(
                            self.prefill_side_needs_vision(ctx.routing.needs_vision),
                            // Under a push handoff the decode side still reads
                            // the identity's grids; a rendezvous embedding
                            // reaches it without a vision encoder.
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

    /// A pair's decode asked again behind its prefill's answer, for the
    /// dispatch that sends one request's two sides one behind the other:
    /// the call of the gateway's own engine ([`placement::decode_again`]).
    /// The stage states the request again ([`Self::decode_call`]). `first`
    /// is the decode the dispatch holds, and `ahead` its load guard.
    ///
    /// The pair index as it stands now is read by the placement's own call,
    /// for a decode Grand Central placed and whose send was not said.
    /// A classic pair reads nothing here.
    ///
    /// Answers the guard to keep, and the decode the request moved to where
    /// it moved, with its client and its gate's claim.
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

    /// Who decides a pair's decode asked again behind its prefill's answer
    /// ([`placement::OwnPlacer::decider`]): the gateway's controller where
    /// the gateway stands under one, else the gateway's own engine. The
    /// pair stage and the encode stage answer alike: an encode request's
    /// pair is a pair, and its decode's call states no item. The dispatch
    /// reads it once, for a decode it holds ahead of its send. The dispatch
    /// of a pair the classic policies picked holds none, and reads nothing.
    ///
    /// A decode the gateway's own engine placed under a controller asks
    /// nothing of it: the call's first half states nothing, and its second
    /// is that engine's own call ([`placement::Asking::ask_decode`]).
    pub(crate) fn decode_decider(&self) -> placement::Decider {
        placement::OwnPlacer(self.policy_registry.engine()).decider(&self.policy_registry)
    }

    /// Whether the routing snapshot keeps the body's `rid` for a pair's
    /// decode call ([`Self::decode_call`]): this is a pair's stage, the
    /// pair stage or the encode stage, and its gateway runs an engine. The
    /// call states the id the pair's placement stated, to the gateway's
    /// own engine and to its controller alike, and the body is gone where
    /// the call is made. One request has one id: a spec that keys by it
    /// keys the decode decided again as its pair.
    ///
    /// The selection asks this for a body that states a `rid` no sticky key
    /// derives from ([`SelectionInputs::snapshot`]). Such a request pays
    /// the test of the stage's mode, and at a pair's stage one read of the
    /// registry's engine. Under an engine it pays the id's copy too. No
    /// other request pays for it, and a classic gateway copies nothing.
    fn keeps_the_id_for_a_decode_call(&self) -> bool {
        self.mode != WorkerSelectionMode::Regular && self.policy_registry.engine().is_some()
    }

    /// The first half of a pair's decode asked of the gateway's controller
    /// behind its prefill's answer ([`placement::Asking::ask_decode`]):
    /// what the dispatch calls where the controller decides
    /// ([`Self::decode_decider`]). The stage states the request again
    /// ([`Self::decode_call`]), pinned to no wire. The frame so states no
    /// runtime and no transport, where the pair's own ask states the wire
    /// its pair is pinned to ([`Self::ask_pd_pair`]): the controller
    /// knows a worker's runtime by its registration alone. The second
    /// half holds each decode the answer names to the retained plan's
    /// wire.
    ///
    /// No rule of the stage is asked here: no gate is tried ahead of the
    /// wait, and no claim crosses it. `None` for a decode that is owed no
    /// call: the dispatch sends the decode it has.
    pub(crate) fn ask_decode<'k>(
        &self,
        asking: &'k placement::Asking,
        request: &RequestAgain<'_>,
        first: &Placed,
    ) -> Option<placement::AskDecode<'k>> {
        let (wait, _) = self.decode_call(request, first, |call| {
            let call = placement::DecodeCall { wire: None, ..call };
            asking.ask_decode(call, first)
        });
        wait
    }

    /// The second half ([`placement::Asking::decode_placed`]): places the
    /// pair's decode by the controller's answer, behind the dispatch's wait
    /// for it. The stage states the request again on the retained plan's
    /// wire, and its rule is asked of each decode the answer names, best
    /// first, as the gateway's own engine asks it ([`Self::decode_call`]).
    /// An answer none of whose decodes holds is given up, and the first
    /// decode is sent.
    ///
    /// Answers as [`Self::decode_again`] does.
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

    /// A pair's decode call as this stage states it
    /// ([`placement::DecodeCall`]), handed to `call`: one statement for the
    /// call of the gateway's own engine ([`Self::decode_again`]) and for
    /// both halves of a controller's ([`Self::ask_decode`],
    /// [`Self::decode_placed`]). The request is stated again from what
    /// outlived it, as a retry's selection does, on the retained plan's
    /// wire. `first` is the decode the dispatch holds.
    ///
    /// The route's rule for a decode the request may move to: the request's
    /// ledger admits it, as at every selection; it takes the built request
    /// ([`takes_the_built_request`]): it reads it as the first decode does,
    /// in a window no narrower, and takes the media references the wire
    /// forwards; the gateway holds its client, since a connect behind the
    /// prefill's answer could fail a request the first decode would have
    /// served; and its admission gate takes the request now, by one try
    /// with no wait ([`pd_admission::try_admit_decode`]). The first decode
    /// holds with no try: its client and its claim stand, and the engine
    /// reads it with the room that claim holds ([`RequestAgain::claimed`]).
    /// A claim tried for a decode the engine then passes over is given back
    /// at the next try, and at the call's end.
    ///
    /// Answers what `call` answered, and what the decode the rule last said
    /// yes to brings with it ([`moved_decode`]).
    fn decode_call<R>(
        &self,
        request: &RequestAgain<'_>,
        first: &Placed,
        call: impl FnOnce(placement::DecodeCall<'_>) -> R,
    ) -> (R, Option<Brought>) {
        let model_id = request.model_id;
        // The index the placement reads, kept for the rule: the rule is
        // asked behind that read.
        let read: OnceLock<Arc<PdPairIndex>> = OnceLock::new();
        let pairs = || {
            let snapshot = self.worker_registry.get_routing_snapshot(model_id);
            let mode = self.policy_registry.pd_pairing_mode();
            Arc::clone(read.get_or_init(|| snapshot.pd_pairs(PdWire::Grpc, mode)))
        };
        // What the decode the rule last said yes to brings with it. The
        // engine asks the rule once a decode, best first, and takes the
        // first it says yes to that is ready: that last yes is the decode
        // the request moves to.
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
            candidate_filter: Some(&takes_the_request),
            tried: request.tried,
            hold: None,
            asked_again: false,
            missed: None,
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

    /// Keep known grid-bearing decode identities on vision-capable workers:
    /// those whose model's language model reads the grids
    /// ([`multimodal::MultimodalIntermediate::decode_side_needs_grids`]).
    /// EPD references are unresolved: prefer vision when available, but let
    /// dispatch validate the resulting identity before using a stripped decode request.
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

    /// Whether a media-references request's decode side may be served
    /// stripped to text and content hashes, so that a language-model-only
    /// decode worker may take it without processing references itself: in
    /// prefill/decode mode, for a single-sample request whose model's
    /// language model reads no grid tensors (`language_model_reads_grids`,
    /// the answer the routing snapshot keeps, which is `true` otherwise).
    /// The first selection, a retry and a second ask for the decode read it
    /// alike. Encode/prefill/decode mode never strips a references side this
    /// way: every worker the references reach has to take them.
    fn refs_stripped_decode(&self, media_refs: bool, language_model_reads_grids: bool) -> bool {
        self.mode == WorkerSelectionMode::PrefillDecode && media_refs && !language_model_reads_grids
    }

    /// Whether this stage's prefill side needs a vision encoder for a request
    /// that carries pixel media (`needs_vision`, see
    /// [`multimodal::request_needs_vision`]), paired under in prefill/decode
    /// mode only, where the prefill side takes the request's media whole. In
    /// encode/prefill/decode mode the encode workers take the pixels; regular
    /// mode holds its single worker to the demand itself ([`MediaDemands`]).
    fn prefill_side_needs_vision(&self, needs_vision: bool) -> bool {
        self.mode == WorkerSelectionMode::PrefillDecode && needs_vision
    }

    /// Select a PD pair and take its Prefill admission slot. With admission
    /// enabled the selection runs at the head of the admission queue, so a
    /// queued request commits to a worker only once it is admitted. The
    /// prefill's load is held ahead of its send ([`PrefillAhead`]): the
    /// dispatch says the send where the prefill goes out.
    /// `restated` is what the request states to Grand Central
    /// ([`placement::Stated`]) beside the budget `demand` holds: the
    /// placement makes that call where the engine decides, and a classic
    /// selection never makes it. A first selection lends the call that
    /// states the request's caller, which rides as one reference. A
    /// retry hands what its first answer kept of the body, and states the
    /// request's caller again under the spec in force at that attempt: a
    /// pair's, and an encode request's.
    ///
    /// Under a controller a pair is asked ahead of the admission
    /// ([`Self::ask_pd_pair`]), and the wait is awaited here, under no
    /// lock of the admission. The admission's first pass places the
    /// answer ([`Self::placed_pd_pair_asked`]), as the pair arrives there:
    /// a pair that waits for a prefill's slot is the gateway's own. A
    /// retry, which is pinned to its retained plan's wire, and a first
    /// attempt its route pins are asked too: the ask states the wire. A
    /// pair nobody is asked for holds no answer at any pass, behind one
    /// read of who decides ([`Self::pair_decider`]).
    ///
    /// A first selection's wait stands inside the budget its queue bound
    /// leaves it ([`Self::admit_selection_within_budget`]): the bound cuts
    /// the wait, and is read again behind the admission. An answer that
    /// comes behind a cut wait is a late decision: no worker is read for
    /// it, and the link gives its lease back.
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
        prefill_image_prefix: Option<&PrefillImagePrefix>,
        restated: impl Fn() -> placement::Stated + Send + Copy,
    ) -> Result<(AdmittedPdPair, PrefillAhead), Response> {
        // Who decides is read ahead of the admission and held to its end:
        // an answer borrows its asking.
        let decider = self.pair_decider();
        let mut ran = placement::Runs::default();
        let asked = if let Some(placement::Decider::Controller(asking)) = &decider {
            let stated = demand.stated(restated);
            match self.ask_pd_pair(asking, model_id, inputs().at_ask(&ran), wire, stated) {
                Some(ask) => Some((ask.await, stated)),
                None => None,
            }
        } else {
            None
        };
        // Keep one copy of the inputs across the wait for a slot.
        let (stage, model, inputs, wire, demand) = (self, &model_id, &inputs, &wire, &demand);
        // Only the first pass can use the controller's answer. At the
        // queue head the gateway selects again under the first miss.
        let mut held = asked;
        let admitted = acquire_prefill(
            self.prefill_admission.as_deref(),
            sticky_key,
            |(prefill, _, _): &PlacedPdPair| prefill,
            move |capacity| {
                let inputs = inputs().at_run(&mut ran);
                match held.take() {
                    Some((answer, stated)) => stage.placed_pd_pair_asked(
                        model, inputs, *wire, capacity, *demand, stated, answer,
                    ),
                    None => with_prefill_image_prefix(prefill_image_prefix, || {
                        stage.placed_pd_pair(model, inputs, *wire, capacity, *demand, restated)
                    }),
                }
            },
            // The count follows the prefill's load until dispatch.
            |(prefill, decode, runtime)| {
                let (prefill, unsent, count) = prefill.unsent();
                ((prefill, decode, runtime), unsent, count)
            },
        )
        .await;
        admitted.map_err(|error| {
            // A pair an admission holds is judged by nobody here: its
            // route reads the hold, and sends no word of this answer.
            if inputs().hold.is_some_and(placement::RequestHold::waits) {
                return placement::decision_failed(model_id);
            }
            Self::acquire_failure(model_id, error, |failure| {
                self.pd_selection_failure(model_id, failure, media)
            })
        })
    }

    /// Who decides a pair's selection, read once ahead of its admission:
    /// the gateway's controller where the gateway runs an engine and
    /// stands under a controller ([`placement::OwnPlacer::decider`]),
    /// for a pair pinned to a wire as for one pinned to none. `None` for
    /// a gateway that started no engine, which is under no controller and
    /// reads nothing of who decides. The registry's engine is read here
    /// once more than the selection reads it: what a pair nobody is asked
    /// for pays. The snapshot's keep reads it once more, for a body that
    /// states a `rid` no sticky key derives from
    /// ([`Self::keeps_the_id_for_a_decode_call`]).
    #[inline(always)]
    fn pair_decider(&self) -> Option<placement::Decider> {
        let own = placement::OwnPlacer(self.policy_registry.engine());
        own.0.is_some().then(|| own.decider(&self.policy_registry))
    }

    /// Whether a pair's selection is lent its request's hold: where the
    /// gateway runs an engine, whoever decides. A ticket this stage waits
    /// on is the gateway's own engine's, where it decides the pair. A
    /// gateway that started no engine reads the registry's engine and no
    /// more.
    #[inline]
    fn lends_a_pair_hold(&self) -> bool {
        self.policy_registry.engine().is_some()
    }

    /// The ask of a pair's two workers where a controller decides
    /// ([`placement::Asking::ask_pair`]): over the pair index of the
    /// model's snapshot as it stands now, by the request's plain facts.
    /// `wire` is the wire the pair is pinned to, a retry's retained
    /// plan's or the one its route pins a first attempt to: the ask
    /// states it as the request's hold, and the engine's call turns it
    /// into the one number the controller reads the held workers of both
    /// lists by. Where no one number names them nobody is asked, and the
    /// answer leaves the pair to the gateway's own engine. No rule of this
    /// stage crosses in a frame, and the ask goes out ahead of the
    /// selection's own narrowing: the admission's selection holds the
    /// answer to each, over the lists as they stand behind the wait.
    /// `None` where the index pairs nothing.
    ///
    /// The encode stage makes this ask for a request that carries no item
    /// ([`Self::admit_encode_prefill_decode_workers`]): such a request is
    /// its pair alone, and its frame states nothing of an encode request.
    ///
    /// Out of line and cold: a pair that no controller is asked for runs
    /// none of it.
    #[cold]
    #[inline(never)]
    fn ask_pd_pair<'k>(
        &self,
        asking: &'k placement::Asking,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        wire: Option<WireConstraint>,
        stated: placement::Stated,
    ) -> Option<placement::AskPair<'k>> {
        let snapshot = self.worker_registry.get_routing_snapshot(model_id);
        let pairs = snapshot.pd_pairs(PdWire::Grpc, self.policy_registry.pd_pairing_mode());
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

    /// EPD counterpart of [`Self::admit_pd_pair`]. `stated` states the
    /// request to Grand Central ([`EncodeStated`]): the placement
    /// makes that call where the engine decides, once a pass of the
    /// admission, and a classic selection never makes it.
    ///
    /// A gateway under a controller asks it here, ahead of the admission,
    /// and waits for the answer: the admission selects under its lock and
    /// waits for nobody. A request that carries an item is asked for its
    /// pair and its items' encoders ([`Self::ask_encode`]). A request with
    /// no item is its pair alone, and is asked as a pair is
    /// ([`Self::ask_pd_pair`]). The first selection places the answer, as
    /// the request arrives there, and a selection made again behind a wait
    /// for a slot is the gateway's own. A request its route pins to a wire
    /// is asked too, and its ask states the wire. Who decides is read for
    /// a request pinned to no wire, and under an engine for a pinned one
    /// ([`placement::OwnPlacer::decider`]): one cell for a classic
    /// gateway, and the controller's under an engine. A classic request
    /// with no item reads that cell once more than its selection does, as
    /// a classic pair does at the pair stage ([`Self::pair_decider`]). A
    /// classic request pinned to a wire reads the cell and nothing more of
    /// who decides.
    async fn admit_encode_prefill_decode_workers<'a>(
        &self,
        model_id: &str,
        inputs: impl Fn() -> PlacementInputs<'a> + Send + Sync,
        sticky_key: Option<&str>,
        encode_item_hashes: &[Vec<u8>],
        demand: EpdDemands,
        stated: impl Fn() -> EncodeStated + Sync,
    ) -> Result<(AdmittedEpdSelection, PrefillAhead), Response> {
        // The route keeps its controller's side until the answer is placed:
        // the ask borrows it.
        let decider;
        let mut answer = None;
        // The ask and each pass through admission share the first miss.
        let mut ran = placement::Runs::default();
        let own = placement::OwnPlacer(self.policy_registry.engine());
        if demand.wire.is_none() || own.0.is_some() {
            decider = own.decider(&self.policy_registry);
            if let placement::Decider::Controller(asking) = &decider {
                let asked = inputs().at_ask(&ran);
                let ask = if encode_item_hashes.is_empty() {
                    let stated = stated().stated;
                    self.ask_pd_pair(asking, model_id, asked, demand.wire, stated)
                } else {
                    let items = encode_item_hashes;
                    self.ask_encode(asking, model_id, asked, items, demand, stated())
                };
                if let Some(ask) = ask {
                    answer = Some(ask.await);
                }
            }
        }
        acquire_prefill(
            self.prefill_admission.as_deref(),
            sticky_key,
            |(_, prefill, _, _): &PlacedEpdSelection| prefill,
            |capacity| {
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
                    EpdSelectionFailure::Unavailable => {}
                }
                // Encode is a demanded role only when the request carries
                // encode items; an idle-but-vetoed encode pool must not shed
                // a text-only request.
                let roles: &[WorkerType] = if encode_item_hashes.is_empty() {
                    &[WorkerType::Prefill, WorkerType::Decode]
                } else {
                    &[WorkerType::Prefill, WorkerType::Decode, WorkerType::Encode]
                };
                self.selection_failure(model_id, roles, None, MediaDemands::NONE)
            })
        })
    }

    /// Asks the controller this gateway is under for an encode request's
    /// pair and its items' encoders: the first half of the asked placement
    /// ([`placement::Asking::ask_pair`]), over the generation as it stands
    /// now. What the request adds for its items is stated as the engine's
    /// own arm states it ([`Self::encode_ask`]), and the wait that is
    /// answered holds nothing of it: the arm states it again where the
    /// answer is placed ([`Self::encode_by_engine`]). The three rules of
    /// this route, the encoders' places and the gateway's vetoes cross in
    /// no frame of the ask: each is read at that placing, and none is
    /// stated here.
    /// Out of line and cold: a gateway under no controller holds none of it.
    #[cold]
    #[inline(never)]
    fn ask_encode<'k>(
        &self,
        asking: &'k placement::Asking,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        encode_item_hashes: &[Vec<u8>],
        demand: EpdDemands,
        stated: EncodeStated,
    ) -> Option<placement::AskPair<'k>> {
        let snapshot = self.worker_registry.get_routing_snapshot(model_id);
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

    /// The response for a failed admission: the selection's own verdict when
    /// selection ran, a 429 when the queue refused the request.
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

/// What a dispatch hands the selection stage to state its request again,
/// for a pair's decode asked again behind its prefill
/// ([`WorkerSelectionStage::decode_again`], and under a controller the
/// call's two halves): what outlived the parsed request, as a retry's
/// selection reads it.
pub(crate) struct RequestAgain<'a> {
    pub model_id: &'a str,
    pub routing: &'a RoutingSnapshot,
    pub headers: Option<&'a HeaderMap>,
    /// The prompt's token ids, off the request the decode is sent.
    pub tokens: &'a [u32],
    /// The retained plan's wire: the decode's request was built for it.
    pub wire: WireConstraint,
    /// The engines the request's failed attempts were sent to.
    pub tried: &'a [String],
    pub ledger: &'a AttemptLedger,
    /// Whether the dispatch holds a claim at the first decode's admission
    /// gate, as its load guards say.
    pub claimed: bool,
}

/// A decode a request moved to behind its prefill: its placement's answer,
/// the client the gateway held for it ahead of the move, and what its
/// admission gate seated for the dispatch, `None` where its engine reports
/// no window.
pub(crate) struct MovedDecode {
    pub decode: Placed,
    pub client: BackendClient,
    pub claim: Option<PdAdmissionGuard>,
}

/// What the route's rule holds for a decode it said yes to, where the
/// request would move to it ([`WorkerSelectionStage::decode_call`]): the
/// decode, its client and its gate's claim.
struct Brought {
    decode: Arc<dyn Worker>,
    client: BackendClient,
    claim: Option<PdAdmissionGuard>,
}

/// The decode a call moved the request to, with what the route's rule
/// brought for it: `moved` is the decode the call took, and `brought` what
/// the rule's last yes holds. `None` where the call took no other decode
/// than the first.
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

/// Whether `held` and `worker` name one worker object.
fn same_worker(held: &Arc<dyn Worker>, worker: &dyn Worker) -> bool {
    std::ptr::addr_eq(Arc::as_ptr(held), std::ptr::from_ref(worker))
}

/// Whether the decode request built for `first` may go to `worker` in its
/// place: `worker` reads it as `first` does ([`reads_the_request_alike`]),
/// in a window no narrower ([`holds_what_the_first_holds`]), and takes the
/// media references the retained plan's wire forwards, on the side of its
/// pipeline pin and applying their per-item hints, as every selection asks of
/// a candidate ([`MediaDemands::accepts_refs`]). A decode request can keep its
/// references: a request of more than one sample works its prompt out again
/// on its decode, and a decode that processes none would refuse it. A side
/// the dispatch strips (`refs_stripped_decode`) takes the exemption every
/// selection gives it.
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

/// Whether `worker` reads a decode request built for `first` as `first`
/// does. The request is built whole before the prefill goes out, for the
/// decode the first decision named, and nothing shapes it again behind a
/// second ask. So a decode that takes it runs the first one's runtime on
/// the first one's connection, constrains a turn by the same labels,
/// samples by the same defaults, and handles media the same way. It is no
/// MoRI-IO engine, whose prefill would have been told its decode.
fn reads_the_request_alike(first: &dyn Worker, worker: &dyn Worker) -> bool {
    worker.connection_mode() == first.connection_mode()
        && worker.metadata().spec.runtime_type == first.metadata().spec.runtime_type
        && worker.metadata().decoding == first.metadata().decoding
        && sampling_defaults(worker) == sampling_defaults(first)
        && multimodal::worker_language_model_only(worker)
            == multimodal::worker_language_model_only(first)
        && !is_moriio_worker(worker)
}

/// Whether `worker`'s context window for `model` holds every request that
/// `first`'s holds. The request's sizes were checked against the first
/// decode alone, where the pair was placed with no window demand stated. A
/// worker that states no window binds nothing, as at that check.
fn holds_what_the_first_holds(first: &dyn Worker, worker: &dyn Worker, model: &str) -> bool {
    match (first.context_length(model), worker.context_length(model)) {
        (_, None) => true,
        (Some(first), Some(window)) => window >= first,
        (None, Some(_)) => false,
    }
}

/// The sampling defaults a worker's label states, which request building
/// lays under a request for its decode worker.
fn sampling_defaults(worker: &dyn Worker) -> Option<&String> {
    let labels = &worker.metadata().spec.labels;
    labels.get(DEFAULT_SAMPLING_PARAMS_LABEL)
}

/// Candidate predicate for requests carrying media references.
fn accepts_media_refs(worker: &dyn Worker) -> bool {
    multimodal::worker_accepts_media_refs(worker)
}

/// Candidate predicate for a request, or a disaggregated side of one, that
/// needs a vision encoder: a worker that advertises none
/// (`supports_vision=false`) admits such a request and never schedules it. A
/// worker without the label reads as capable, as today.
fn vision_capable(worker: &dyn Worker) -> bool {
    !multimodal::worker_language_model_only(worker)
}

/// Whether a request's disaggregated decode side cannot be served by a decode
/// worker that accepts no vision input: the shapes dispatch refuses with a
/// non-retryable 400 once such a worker is selected (media references, which
/// each side expands itself; a multimodal request with `n > 1`, whose decode
/// side recomputes the prompt locally; grid tensors the model's language
/// model derives the side's positions from). A text request of any `n` and a
/// single-sample image request without such grids take such a worker's
/// stripped side, so they are not steered away from it. Media references
/// stay a demand even where the decode side can be stripped
/// ([`WorkerSelectionStage::refs_stripped_decode`]): a decode worker with
/// the encoder is preferred, and a language-model-only one is the fallback.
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

/// Whether `worker` is a decode worker a request's stripped references side
/// lets take the references it never sees: a vLLM language-model-only one
/// ([`multimodal::worker_takes_stripped_refs_side`]), the prefill side's
/// media identity replacing them before dispatch. Every references
/// predicate of selection reads it here.
fn stripped_side_exempts(refs_stripped_decode: bool, worker: &dyn Worker) -> bool {
    refs_stripped_decode
        && matches!(worker.worker_type(), WorkerType::Decode)
        && multimodal::worker_takes_stripped_refs_side(worker)
}

/// Context bounds for both token-processing sides, and which sides need a vision
/// encoder. The prefill side takes the request's media whole (the processed
/// pixel tensors, or the references it expands itself), so any image or
/// video is a demand on it: a prefill worker without the encoder admits
/// such a request and never schedules it, and no dispatch check catches
/// that. The decode side's demand is [`decode_needs_vision`]'s, and holds
/// on the prefill side too (neither side runs those shapes without the
/// encoder).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PairDemands {
    context: ContextRequirements,
    prefill: bool,
    decode: bool,
    /// The request forwards media references, which only a worker that
    /// processes them can take: the prefill side's refusal check then wants
    /// a worker with the encoder among those, or the request could never
    /// pair and a retryable 503 would send the client back for ever.
    refs: bool,
    /// With `refs`: which of the workers that process them the plan may use
    /// ([`pipeline_admits`]); the probes count only the pairs on that side,
    /// so a pair the pin excludes never stands in for one it admits.
    pipeline: PipelinePin,
    /// With `refs`: a language-model-only decode worker takes the decode
    /// side stripped to text and content hashes (the prefill side's media
    /// identity), so it is exempt from the references predicate.
    refs_stripped_decode: bool,
    /// With `refs`: the references carry per-item hints, so the probes count
    /// only the pairs whose workers apply them
    /// ([`multimodal::worker_applies_hints`]), as they count the pin's.
    hints: bool,
    /// With `refs`: the references carry non-`auto` per-item `detail`, so the
    /// probes count only the pairs whose workers apply `detail`
    /// ([`multimodal::worker_takes_item_detail`]).
    detail: bool,
    /// The cache partition fields the request carries, which both sides
    /// must give to their engines.
    partition: CachePartitionDemand,
}

impl PairDemands {
    /// What a pair states of its request to Grand Central
    /// ([`placement::Stated`]): what `restated` answers, which holds the
    /// request's caller, under the budget this demand holds where it holds
    /// one, which is the body's. The selection states it where the engine
    /// decides, and the ask of a controller states the same.
    #[inline(always)]
    fn stated(&self, restated: impl FnOnce() -> placement::Stated) -> placement::Stated {
        restated().limited(self.context.output_tokens())
    }

    /// The demand of a request that carries pixel media (`pixel_media`, see
    /// [`multimodal::request_needs_vision`]) and whose decode side needs the encoder
    /// (`decode`, see [`decode_needs_vision`]).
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
        }
    }

    /// The same demand for a request that forwards media references (`refs`,
    /// the caller's references predicate) on the side of `pipeline`, carrying
    /// per-item hints when `hints`: the prefill side's refusal and the
    /// capacity refusal are judged among the workers that take them there.
    fn with_media_refs(self, refs: bool, pipeline: PipelinePin, hints: bool) -> Self {
        Self {
            refs,
            pipeline: if refs { pipeline } else { PipelinePin::Any },
            hints: refs && hints,
            detail: refs && self.detail,
            ..self
        }
    }

    /// Require workers taking forwarded references to apply per-item `detail`
    /// (`mm_item_detail` or prepared-input encoder) when `detail` is set.
    fn with_media_ref_detail(self, detail: bool) -> Self {
        Self {
            detail: self.refs && detail,
            ..self
        }
    }

    /// The same demand with the decode side's references exemption: set when
    /// a language-model-only decode worker would take the side stripped of
    /// everything but the expanded ids and the content hashes.
    fn with_refs_stripped_decode(self, refs_stripped_decode: bool) -> Self {
        Self {
            refs_stripped_decode,
            ..self
        }
    }

    /// Whether `worker` takes the request's references: it processes them,
    /// on the side of the pin, applying their hints and detail when they carry
    /// some, or the request's stripped decode side exempts it
    /// ([`stripped_side_exempts`]): no reference reaches it, hinted or not,
    /// as the prefill side processes them and the decode side is served its
    /// media identity.
    fn takes_refs(self, worker: &dyn Worker) -> bool {
        !self.refs
            || stripped_side_exempts(self.refs_stripped_decode, worker)
            || (accepts_media_refs(worker)
                && pipeline_admits(self.pipeline, worker)
                && (!self.hints || multimodal::worker_applies_hints(worker))
                && (!self.detail || multimodal::worker_takes_item_detail(worker)))
    }

    /// Context bounds shared by both token-processing sides, never the encoder.
    fn with_context(self, context: ContextRequirements) -> Self {
        Self { context, ..self }
    }

    /// The cache partition fields of the request, for both sides.
    fn with_partition(self, partition: CachePartitionDemand) -> Self {
        Self { partition, ..self }
    }

    /// The demand on the side `worker` serves.
    fn on(self, worker: &dyn Worker) -> bool {
        match worker.worker_type() {
            WorkerType::Prefill => self.prefill,
            _ => self.decode,
        }
    }
}

/// The predicate of a request whose prefill side needs a vision encoder, on
/// either side: a prefill worker with the encoder, any decode worker.
fn prefill_vision_capable(worker: &dyn Worker) -> bool {
    !matches!(worker.worker_type(), WorkerType::Prefill) || vision_capable(worker)
}

/// The 400 for a context demand none of `capable` holds, by the widest
/// window among them. `None` where a worker holds the demand, and where no
/// window is known. Membership decides, not health or load.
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

/// The 400 for a context demand no pair of `pairs` holds, among the pairs
/// on `wire` that `takes_media` admits (a prefill, then its partner). `Ok`
/// where a pair holds the demand, where it binds nobody, and where no window
/// is known.
///
/// Membership, not health, decides whether a request can ever fit. The
/// actual partners are read: independently large pools need not pair.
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
            // The budget is judged among the pairs that hold the input: two
            // maxima from different pairs would pass a request no single
            // pair holds, and placement would answer a retryable 503 for
            // it.
            if limit.is_none_or(|limit| context.input_fits(limit)) {
                widest_decode = widest_decode.max(decode.context_length(model_id));
            }
        }
    }
    // The input against the widest window a pair offers it, the budget
    // against the widest decode window among the pairs that hold the input:
    // the refusal names the window that bound the request, and a request no
    // pair holds is a 400 here, never a 503 from placement.
    context.enforce_for_pair(largest, widest_decode, model_id)
}

/// Whether `pairs` holds a prefill that `accepts` admits with a partner it
/// admits too, both on `wire` when a retry pins one. Read from the index,
/// not the pools, so a worker that pairs with nothing cannot shut the pool.
fn pair_admitted_by(
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    accepts: &dyn Fn(&dyn Worker) -> bool,
) -> bool {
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

/// What a request's media demands of a regular-mode candidate, beyond the
/// pool and the wire. Across a retry the wire pin carries the media-refs
/// demand and the routing snapshot the vision one; [`Self::with_wire`] folds
/// the pin in for the verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MediaDemands {
    /// Media references are forwarded: only a worker that processes them
    /// itself ([`accepts_media_refs`]).
    media_refs: bool,
    /// Pixel media is carried: only a worker with a vision encoder
    /// ([`vision_capable`]).
    vision: bool,
    /// With forwarded references: which of the workers that process them the
    /// plan may use ([`pipeline_admits`]).
    pipeline: PipelinePin,
    /// With forwarded references: a language-model-only decode worker takes
    /// the side stripped to text and content hashes (the prefill side's
    /// media identity), so no reference ever reaches it and it needs no
    /// media processing of its own. Set in prefill/decode mode when the
    /// request is single-sample and its model's language model reads no
    /// grids (see `WorkerSelectionStage::refs_stripped_decode`).
    refs_stripped_decode: bool,
    /// With forwarded references: they carry per-item hints, so only a
    /// worker that applies them ([`multimodal::worker_applies_hints`]); one
    /// that does not would serve the media unsized.
    hints: bool,
    /// With forwarded references: they carry non-`auto` per-item `detail`, so
    /// only a worker that applies `detail`
    /// ([`multimodal::worker_takes_item_detail`]).
    detail: bool,
}

impl MediaDemands {
    /// No demand: every worker of the pool qualifies.
    const NONE: Self = Self {
        media_refs: false,
        vision: false,
        pipeline: PipelinePin::Any,
        refs_stripped_decode: false,
        hints: false,
        detail: false,
    };

    /// These demands plus the retained plan's pins on a retry.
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

    /// The same demands with the decode side's references exemption (see
    /// [`Self::refs_stripped_decode`]).
    fn with_refs_stripped_decode(self, refs_stripped_decode: bool) -> Self {
        Self {
            refs_stripped_decode,
            ..self
        }
    }

    /// Whether `worker` is a language-model-only decode worker that the
    /// request's stripped decode side exempts from the references predicate
    /// ([`Self::refs_stripped_decode`]): the references go to the prefill
    /// side alone, so it needs neither to process them nor to sit on the
    /// side of the pipeline pin. A vLLM worker only: no other runtime's
    /// dispatch strips the side
    /// ([`multimodal::worker_takes_stripped_refs_side`]).
    fn exempts(self, worker: &dyn Worker) -> bool {
        self.media_refs && stripped_side_exempts(self.refs_stripped_decode, worker)
    }

    /// Whether `worker` may take the request's references: it processes
    /// them, on the side of the pipeline pin the plan carries, applying their
    /// per-item hints and detail when they carry some, or the request's
    /// stripped decode side exempts it ([`Self::exempts`]). The vision demand
    /// is the side's own (see [`Self::accepts`]).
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

    /// Whether `worker` meets every demand.
    fn accepts(self, worker: &dyn Worker) -> bool {
        self.accepts_refs(worker) && (!self.vision || vision_capable(worker))
    }
}

/// A role as a refusal names it, and the pool the gRPC pipeline draws it
/// from: the one table behind every role verdict, refusal line and pair
/// failure of this stage.
const fn role_entry(role: WorkerType) -> (&'static str, RoutingPool) {
    match role {
        WorkerType::Regular => ("regular", RoutingPool::GrpcPipelineRegular),
        WorkerType::Prefill => ("prefill", RoutingPool::GrpcPrefill),
        WorkerType::Decode => ("decode", RoutingPool::GrpcDecode),
        WorkerType::Encode => ("encode", RoutingPool::GrpcEncode),
    }
}

/// A role's name in a refusal's text.
fn role_name(role: WorkerType) -> &'static str {
    role_entry(role).0
}

/// The pool a role's candidates come from.
fn role_pool(role: WorkerType) -> RoutingPool {
    role_entry(role).1
}

/// The role of a pair placement as the role table knows it; `Single` is the
/// pair's whole and has no entry.
fn pair_role(role: WorkerRole) -> Option<WorkerType> {
    match role {
        WorkerRole::Prefill => Some(WorkerType::Prefill),
        WorkerRole::Decode => Some(WorkerType::Decode),
        WorkerRole::Single => None,
    }
}

/// The roles each selection mode draws from, in the order a refusal line
/// names them.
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

/// Runtime of the role that builds the generate request: the sole worker in
/// regular mode, the prefill worker in disaggregated (PD/EPD) mode.
fn selection_runtime(workers: &WorkerSelection) -> RuntimeType {
    match workers {
        WorkerSelection::Single { worker } => worker.metadata().spec.runtime_type,
        WorkerSelection::Disaggregated { runtime_type, .. } => *runtime_type,
    }
}

/// Refuse a selection with a worker that does not give the request's cache
/// partition fields to its engine. Each selection path filters by the same
/// rule. This check is a backstop for a later path that skips the filter.
/// A field must never reach a worker that drops it.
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
    /// The regular pool's workers on `wire` that take `media`, as the wire
    /// reads it, healthy or not.
    fn capable_regular(
        &self,
        model_id: &str,
        wire: Option<WireConstraint>,
        media: MediaDemands,
        scope: Option<&InferencePoolScope>,
    ) -> Vec<Arc<dyn Worker>> {
        placement::candidates(
            &self.worker_registry,
            model_id,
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

    /// Judge capacity over the same wire and media candidates, before health.
    /// A sufficiently large but unavailable worker never yields a false 400.
    /// A pool with capable workers but none that gives the request's cache
    /// partition fields to its engine is the request's own 400.
    /// A request's own 400, for its media, its cache partition or its
    /// context, keeps its rank ahead of what the placement said of the miss
    /// (`miss`), which is judged with the fitting workers
    /// ([`placement::miss_failure`]).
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
        let mut capable = self.capable_regular(model_id, wire, media, scope);
        if capable.is_empty() {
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
        match placement::miss_failure(
            miss,
            &fitting,
            model_id,
            self.worker_registry.overload_shed_enabled(),
        ) {
            PlacementFailure::AllOverloaded(refusal)
            | PlacementFailure::NoPlanBound(refusal)
            | PlacementFailure::DecisionFailed(refusal)
            | PlacementFailure::Refused(refusal) => refusal,
            // The client's words stay, and the line names the engine's word.
            PlacementFailure::ShedUnder(name) => {
                Self::workers_unavailable_because(model_id, placement::shed_under(name, None))
            }
            _ => Self::workers_unavailable(model_id),
        }
    }

    /// Response for a selection that produced nothing: a 503 shed when a role's
    /// whole candidate pool is vetoed, the existing 404 otherwise.
    ///
    /// `roles` must be exactly the roles this selection demanded — the verdict is
    /// per role because a whole-model predicate is false exactly when one
    /// saturated role made the set unselectable, and an undemanded role (EPD
    /// without encode items) must not be able to shed a request that never
    /// needed it.
    /// `wire` narrows the verdict to the retained plan's runtime/transport on
    /// the retry path: a drained pinned pool must not answer 404 just because
    /// other runtimes still serve the model.
    /// `media` are the request's media demands: a role with candidates but
    /// none meeting them is a capability verdict ([`Self::media_failure_scoped`]).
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
        let mut unavailable = false;
        let mut missing: Vec<&'static str> = Vec::new();
        for role in roles {
            let verdict = match role {
                // The regular role is judged from exactly the pool the shared
                // placement drew from. What a placement said of its miss is
                // judged where the regular mode answers it
                // (`context_selection_failure`): this verdict is of a pool
                // nobody capable is in.
                WorkerType::Regular => {
                    if let Some(pool) = scope {
                        let drawn = placement::candidates(
                            &self.worker_registry,
                            model_id,
                            role_pool(WorkerType::Regular),
                            wire,
                        );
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
                        placement::single_failure(
                            &self.worker_registry,
                            model_id,
                            role_pool(WorkerType::Regular),
                            wire,
                            placement::SingleMiss::UNSAID,
                        )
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
            // A role with workers beside a role with none: the pair is
            // incomplete (a role restarting, or not yet discovered), which the
            // refusal says, instead of calling the registered role unhealthy.
            if !missing.is_empty() {
                return Self::role_missing(model_id, &missing);
            }
            return Self::workers_unavailable(model_id);
        }
        error::model_not_found(model_id)
    }

    /// The refusal for a disaggregated request whose model has workers on
    /// some role and none on `missing`: the `no_available_workers` 503 with
    /// its `Retry-After`, naming the missing role for the client and for the
    /// refusal's line. A model with no role at all is not this: it stays the
    /// 404 of a model nobody serves.
    fn role_missing(model_id: &str, missing: &[&'static str]) -> Response {
        placement::no_available_workers(format!(
            "No {} worker is registered for model '{model_id}' at the moment (its other side \
             is): the pair is incomplete",
            missing.join(" or ")
        ))
    }

    /// Selection failure for a request with media demands, judged from the
    /// capability-filtered pool: an absent model stays 404, an overloaded
    /// capable pool keeps its shed, and only a role with candidates but no
    /// capable one is a capability verdict. The vision encoder is judged
    /// first: a pool with no worker that can take the request's pixels is
    /// the request's own 400, whichever workers process references.
    fn media_failure_scoped(
        &self,
        model_id: &str,
        roles: &[WorkerType],
        wire: Option<WireConstraint>,
        media: MediaDemands,
        scope: Option<&InferencePoolScope>,
    ) -> Response {
        let mut unavailable = false;
        for role in roles {
            let candidates =
                placement::candidates(&self.worker_registry, model_id, role_pool(*role), wire);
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

    /// Workers process the model's media references, but none runs the
    /// gateway's own pipeline, the only processor that expands this model's
    /// placeholders. The request's own 400, as the preparation refusal for
    /// the same model is; terminal.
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

    /// Every worker processing the model's media references runs the
    /// gateway's own pipeline, which takes no audio. The request's own 400,
    /// as the worker's refusal for the same request would be; terminal.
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

    /// Workers serve the model but none of the pool's workers processes media
    /// references. Preparation answers this verdict for the pool as
    /// registered (`multimodal::resolve_mm_processing_for`); here it is the
    /// backstop for a pool that changed in between, or a disaggregated side
    /// none of whose workers does. Terminal: capability cannot change within
    /// a retry window. Its one rate-limited line is written by
    /// [`Self::report_refusal`] at the stage's entry points, like the pool's
    /// other refusals, not here.
    fn media_refs_shed(model_id: &str) -> Response {
        placement::no_media_ref_capable_worker(format!(
            "no worker of model '{model_id}' processes media references (none advertises an \
             mm_processor), so a request whose media is forwarded to the worker cannot be \
             served: start the workers with worker-side media processing, or run the router \
             with --mm-processing auto or router"
        ))
    }

    /// Workers serve the model but none can take the request right now
    /// (unhealthy, circuit breaker open, or the policy declined). A 503 with
    /// the same code the HTTP router uses: the model exists, the client should
    /// retry, and nothing about its request is wrong. Answering 404 here told
    /// clients the model was gone while its workers restarted. Terminal for
    /// the pipeline's own retry loop (see `placement::no_available_workers`).
    /// Logged by [`Self::report_refusal`] at the stage's entry points, once
    /// per refusal and rate-limited, not here; so is the 404 of a model
    /// nobody serves.
    fn workers_unavailable(model_id: &str) -> Response {
        placement::no_available_workers(Self::workers_unavailable_message(model_id))
    }

    /// [`Self::workers_unavailable`] with the verdict the stage has as its
    /// line's reason (the policy that declined a role, the role at its
    /// admission limit); the client's message stays the one above.
    fn workers_unavailable_because(model_id: &str, reason: String) -> Response {
        placement::no_available_workers_because(Self::workers_unavailable_message(model_id), reason)
    }

    fn workers_unavailable_message(model_id: &str) -> String {
        format!(
            "All workers for model '{model_id}' are unavailable (unhealthy or circuit breaker open)"
        )
    }

    /// The line and marker of a refusal the stage answers on its own: a
    /// `no_available_workers` 503 or a `model_not_found` 404, reported once
    /// per refusal through [`placement::report_refusal`] with the stage's
    /// mode and the pools it draws from, under the model's allowance. Called
    /// at the stage's entry points and by the pipeline for a refusal another
    /// stage answered unreported (the preparation stage's 404 for a model
    /// nobody serves). Every other response, and a refusal already marked,
    /// passes through unchanged.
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

    /// [`Self::report_refusal`] under an explicit throttle: the tests' own,
    /// so their counts do not depend on the process-wide allowance.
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

    /// How the stage's refusal line names the stage and the pools its mode
    /// draws from.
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
        }
    }

    /// The response for a failed prefill/decode selection: the placement's
    /// verdict as [`Self::pd_pair_failure`] answers it, or the refusal of a
    /// request carrying pixel media that no vision-capable prefill worker is
    /// paired for.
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

    /// `workers` (the regular pool's, or the prefill pool's) serve the model
    /// but none has a vision encoder, so none can take the request's images
    /// or video: the 400 a model without vision gives image input, instead
    /// of a dispatch the engine admits and never schedules. A 400 is
    /// terminal for the retry layer by status.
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

    /// The response for a failed pair placement. The verdict was judged from
    /// the role's own candidates inside the placement, so a shed is answered
    /// as it was built and counted once; a role nobody serves is a 404 unless
    /// its partner role has workers (the pair is incomplete: the 503 naming
    /// the missing role), and a role whose workers are all unavailable is the
    /// 503 the HTTP router gives.
    fn pair_failure(&self, model_id: &str, failure: PairFailure) -> Response {
        let side = pair_role(failure.role).map(role_name);
        let role = side.unwrap_or("worker");
        match failure.verdict {
            // Each was built where it was judged.
            PlacementFailure::AllOverloaded(refusal)
            | PlacementFailure::NoPlanBound(refusal)
            | PlacementFailure::DecisionFailed(refusal)
            | PlacementFailure::Refused(refusal) => refusal,
            PlacementFailure::Unavailable => Self::workers_unavailable(model_id),
            // The client reads the 503's usual message; the line names the
            // engine's word, and the side the answer is for.
            PlacementFailure::ShedUnder(name) => {
                Self::workers_unavailable_because(model_id, placement::shed_under(name, side))
            }
            // The client reads the 503's usual message; the line names the
            // policy and the role, as the HTTP PD router's does. Under Grand
            // Central the name is the engine's, and a decline that names no
            // side is the pair's whole.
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
            // A role nobody serves beside a partner role with workers: the
            // pair is incomplete (a role restarting, or not yet discovered),
            // which the refusal says; with no worker on either role the model
            // is one nobody serves.
            PlacementFailure::NoCandidates => {
                let partner = match failure.role {
                    WorkerRole::Prefill => Some(role_pool(WorkerType::Decode)),
                    WorkerRole::Decode => Some(role_pool(WorkerType::Prefill)),
                    WorkerRole::Single => None,
                };
                let partner_registered = partner.is_some_and(|pool| {
                    !self
                        .worker_registry
                        .get_routing_pool(model_id, pool)
                        .is_empty()
                });
                if partner_registered {
                    Self::role_missing(model_id, &[role])
                } else {
                    error::model_not_found(model_id)
                }
            }
        }
    }

    /// The verdict for one disaggregated role, judged from the pool it
    /// selected over *before* the `is_available()` filter. The roles are
    /// served over gRPC, or TokenSpeed's direct ZMQ, whose wire is the gRPC
    /// pipeline's (see `RoutingPool::GrpcPrefill`), so a retry pins the
    /// runtime alone;
    /// the regular role is judged by [`placement::single_failure`] instead.
    /// Failure path only.
    fn disaggregated_role_verdict(
        &self,
        model_id: &str,
        pool: RoutingPool,
        wire: Option<WireConstraint>,
    ) -> PlacementFailure {
        let candidates: Vec<Arc<dyn Worker>> = self
            .worker_registry
            .get_routing_pool(model_id, pool)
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

    /// One attempt's single worker from the regular pool. One snapshot
    /// answers both: what its pool's windows leave of the context demand
    /// ([`ContextRequirements::left_by`]), and the candidates. `admits` is
    /// the attempt's own predicate: a retry's ledger and decoding rule; a
    /// first attempt has none. With no predicate, no media demand and a
    /// request every window holds, no filter is handed and the selection
    /// runs over the pool as drawn. `restated` is what the request states
    /// to Grand Central beside the budget its demand holds: its caller,
    /// read off the request's input at a first attempt and off the meta
    /// the build kept at a retry. The placement makes that call where the
    /// engine decides, and a classic selection never makes it.
    ///
    /// `own` is the gateway's own placer, with the registry's engine as
    /// the caller read it: the engine is read once a request. `answer` is
    /// what the gateway's controller answered for the attempt, where the
    /// caller asked it ([`placement::Asking::ask`]). The selection then
    /// places the request by that answer, under the same filter and over
    /// the pool as it stands now, and falls to the gateway's own engine
    /// where the answer names no worker that holds. A caller that asked
    /// nobody hands none.
    ///
    /// A request pinned to a wire is asked too: a retry, which is pinned
    /// to its retained plan's wire, and a first attempt its route pins. A
    /// pin is a number the gateway gives each worker of its own lists, for
    /// the worker's runtime and transport, and a controller reads its rows
    /// by numbers of its own. The engine's asked call states the number
    /// the controller reads the pinned workers' rows by, and asks nobody
    /// where it reads them by no one number: the gateway's own engine then
    /// places the request. An answer that names a worker off the wire is
    /// passed over.
    ///
    /// Laid into each caller by force. A first attempt knows where it
    /// calls whether it holds an engine and an answer: with neither it
    /// runs the classic selection with no test of either. A retry hands
    /// what it holds, and its selection reads the engine as it did.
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
    ) -> Result<Placed, placement::SingleMiss> {
        let snapshot = self.worker_registry.get_routing_snapshot(model_id);
        // What the pool's windows leave of the demand narrows the candidates.
        // The demand as the request states it keeps the budget Grand
        // Central is told.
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
        )
    }

    /// A first attempt's selection over a snapshot drawn here, under the
    /// caller's own filter, by the gateway's own placer: the entry of the
    /// cases.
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
        )
        .ok()
        .map(Placed::into_worker)
    }

    /// One attempt's single worker from the regular pool of `snapshot`, the
    /// snapshot the caller read the pool's window floor from. `tried` are
    /// the engines the request's failed attempts dispatched to, skipped
    /// while another available candidate is left (see
    /// `PlacementInputs::tried`); a first attempt has none. `stated` states
    /// what Grand Central alone reads of the request, and is called
    /// where the engine decides and nowhere else ([`placement::Stated`]).
    /// `own` and `answer` are [`Self::select_regular`]'s, handed on to the
    /// placer's own selection ([`placement::OwnPlacer::select_single_of`]).
    /// Laid into its callers by force, as that selection is.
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
    ) -> Result<Placed, placement::SingleMiss> {
        // A retry pins the retained wire, and with it the media pin, the
        // pipeline pin and the hint demand, on top of whatever the caller
        // excludes.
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
        // The gRPC router serves both gRPC and direct-ZMQ workers, so the pool
        // accepts either transport (not HTTP). A retry pins the retained wire.
        // A filter every worker passes costs the selection nothing: it keeps
        // the snapshot as it drew it, with its name on the way to the policy.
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
                candidate_filter,
                tried,
                hold,
                asked_again: false,
                missed: None,
            },
            stated,
            answer,
        )
    }

    /// Workers from one role pool of `snapshot` that also pass the live
    /// `is_available()` check (health, circuit breaker, overload veto).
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

    /// The placement's verdict for a failed pair, unless the failing role's
    /// pool explains it by the request's media, narrowed as
    /// [`Self::media_failure_scoped`] narrows a pool: no worker of the role
    /// processes references, none of those that do is on the side of the
    /// plan's pipeline pin, or none of those applies the per-item hints the
    /// references carry. Each is the request's own 400, as the regular path
    /// answers them, not a retryable 503 over healthy workers. A decode
    /// worker the request's stripped decode side exempts
    /// ([`MediaDemands::exempts`]) counts as taking the references: a pool of
    /// such workers none of which is available is answered as a text
    /// request's would be. A verdict for the pair's whole, as an unbound
    /// plan's, was judged from no pool: no pool's media explains it, and it
    /// is answered as it is.
    fn pd_pair_failure(
        &self,
        model_id: &str,
        failure: PairFailure,
        media: MediaDemands,
    ) -> Response {
        if media.media_refs && failure.role != WorkerRole::Single {
            let snapshot = self.worker_registry.get_routing_snapshot(model_id);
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

    /// Apply media and context constraints within the existing compatible-pair
    /// index, then let the configured policies and admission choose the roles.
    ///
    /// Each worker is answered as the placement answers it ([`Placed`]):
    /// the route makes that side's load guard from it. Grand Central
    /// is told what `restated` answers (see [`Self::admit_pd_pair`]), under
    /// the budget `demand` holds where it holds one, which is the body's.
    ///
    /// Out of line, as it stood before it took that call: built into the
    /// admission's selection, as a function over a call would be, it made
    /// a classic first selection dearer.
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
        // A pair no answer is held for. Its two calls hold no data: the
        // stated one borrows the demand, and the answer's is of no size.
        // The selection so lays nothing down for the engine's road ahead
        // of the test of who places, as before it took an answer.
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

    /// [`Self::placed_pd_pair`] by the controller's answer the admission
    /// holds for the pair ([`placement::AskedPair`]): the placement places
    /// the pair by it, over the same narrowed lists
    /// ([`placement::select_pair`]). `stated` is what the ask stated of the
    /// request, and the placement states it again. A pair the narrowing
    /// refuses keeps that refusal: the answer is dropped unplaced, which
    /// gives its lease up. A function of its own, out of line: a pair no
    /// controller answered runs none of it.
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

    /// The one body of [`Self::placed_pd_pair`] and
    /// [`Self::placed_pd_pair_asked`], built into each. `stated` states the
    /// request to Grand Central, and `answer` hands the controller's answer
    /// where one is held. Both are calls: `answer` is made where the
    /// placement is called, and `stated` is handed on unmade, which the
    /// engine's arm alone makes. A caller with no answer hands a call of
    /// no size, so its selection holds no word of an answer.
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
        // One snapshot answers both: the pair index, and what the windows
        // of its two pools leave of the context demand. Both pools derive
        // from ONE membership snapshot: separate pool lookups could straddle
        // a concurrent replacement and pair workers that never coexisted.
        // The pools hold the workers whose wire carries the PD bootstrap
        // info (see `RoutingPool::GrpcPrefill`; the wildcard model maps to
        // the global snapshot). A pair shares a runtime, the rendezvous
        // being runtime-specific: the index keeps known runtimes apart,
        // and a retry pins both sides to the retained plan's runtime.
        let snapshot = self.worker_registry.get_routing_snapshot(model_id);
        let pairs = snapshot.pd_pairs(PdWire::Grpc, self.policy_registry.pd_pairing_mode());
        let (prefill_pool, decode_pool) = PdWire::Grpc.pools();
        // What the pools' windows leave of the demand narrows the pairs. The
        // demand as the request states it keeps the budget Grand Central
        // is told.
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

    /// [`Self::placed_pd_pair`] with the two workers alone, for a caller
    /// that sends the pair no request: a bench's placement, a case. An
    /// engine's side of the request is let go here, which the engine hears
    /// as a release.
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

    /// The per-request narrowing of a pair placement over `pairs`, then
    /// `select` with the inputs narrowed: the shapes membership can never
    /// serve are refused first (a request needing a vision encoder no
    /// prefill worker has, a prompt no pair's context takes), and the
    /// candidate filter composes the caller's predicate with the request's
    /// media demands.
    fn with_pd_pair_inputs<R>(
        model_id: &str,
        inputs: PlacementInputs<'_>,
        wire: Option<WireConstraint>,
        demand: PairDemands,
        pairs: &PdPairIndex,
        select: impl FnOnce(PlacementInputs<'_>) -> Result<R, Box<PairFailure>>,
    ) -> Result<R, PdSelectionFailure> {
        // A side that needs a vision encoder (see `PairDemands`) is kept off
        // the workers without one. The prefill side must find one: a request
        // carrying pixel media is refused when the index pairs no prefill
        // worker with the encoder (a role nobody serves and a fleet without a
        // shared transport keep the placement's own verdicts), since no
        // dispatch check would catch the side landing on a worker without it.
        // The decode side is kept off such workers while the index holds a
        // pair with the encoder on both sides that the caller's own predicate
        // admits too; with none the decode pool is used as it is, and
        // dispatch refuses the side naming the gap, as it does for a pool
        // with no such worker at all. With media references the worker must
        // take them too (`PairDemands::refs`): a pool whose referencing
        // prefill worker lacks the encoder and whose encoder-bearing one
        // takes no references can never pair the request, and the verdict
        // of the unfiltered pool would be a retryable 503 over healthy
        // workers. A pool with no pair that takes the references at all is
        // not this refusal: the placement's media-references verdict names
        // that gap, and the fix that applies to it.
        // A decode worker the request's stripped decode side exempts
        // ([`stripped_side_exempts`]) never sees a reference.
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
        // Both sides must give the request's cache partition fields to their
        // engines. The pair must also meet the prefill vision demand above.
        // When pairs exist but none meets both, the answer is a 400. A 503
        // would make the client retry for ever.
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
        let admitted = move |worker: &dyn Worker| {
            caller.is_none_or(|accepts| accepts(worker)) && partition.met_by(worker)
        };
        let with_vision = move |worker: &dyn Worker| {
            (!demand.on(worker) || vision_capable(worker)) && admitted(worker)
        };
        let prefill_with_vision =
            move |worker: &dyn Worker| prefill_vision_capable(worker) && admitted(worker);
        // A stripped references side may fall back to a decode without the
        // encoder that takes the references (`takes_refs`), whose side is
        // made of the prefill's media identity
        // (`multimodal::decode_takes_media_identity`): only a prefill the
        // dispatch asks for it returns it (NIXL, or Mooncake with an engine
        // id), and lenient pairing also pairs such a decode with a prefill
        // on no connector, whose dispatch refuses the request. The
        // fallback's pairs are those of such a decode with a prefill that
        // returns it.
        let stripped = demand.refs_stripped_decode;
        let returns_identity = |worker: &dyn Worker| {
            !matches!(worker.worker_type(), WorkerType::Prefill)
                || multimodal::prefill_returns_media_identity(worker)
        };
        // The fallback's candidates: a prefill that returns the identity, and
        // any decode but a MoRI-IO one, which the dispatch refuses.
        let fallback_candidate = move |worker: &dyn Worker| {
            prefill_with_vision(worker)
                && match worker.worker_type() {
                    WorkerType::Prefill => returns_identity(worker),
                    _ => !is_moriio_worker(worker),
                }
        };
        // Membership's answer and the media demand's, never the attempt's
        // exclusions (the ledger): a tried fallback pair still counts, as the
        // context refusal judges by it too. A MoRI-IO decode is no fallback:
        // the dispatch refuses it. A side that does not give the request's
        // cache partition fields to its engine is no fallback either.
        let fallback_side = |worker: &dyn Worker| {
            takes_refs(worker)
                && partition.met_by(worker)
                && match worker.worker_type() {
                    WorkerType::Prefill => {
                        prefill_vision_capable(worker) && returns_identity(worker)
                    }
                    _ => {
                        multimodal::decode_takes_media_identity(worker) && !is_moriio_worker(worker)
                    }
                }
        };
        let fallback_paired = stripped && pair_admitted_by(pairs, wire, &fallback_side);
        // A worker that could take the request now: ready (one over the
        // overload thresholds alone still counts, as the placement steers
        // such a pool by load), in a window that holds the request.
        let takes_it_now = |worker: &dyn Worker| {
            worker.routing_state().eligible_ignoring_overload()
                && demand.context.admits(worker, model_id)
        };
        // While a fallback pair could take the request now (admitted for
        // this attempt too), the preference counts only the pairs with the
        // encoder that could as well; a decode with the encoder that is
        // down or too narrow leaves the request to the fallback. With no
        // such fallback the preference is membership's, as for every other
        // request: the request waits for such a decode, is placed on a
        // stalled one by the placement's liveness fallback, or is refused by
        // its window.
        let fallback_ready = fallback_paired
            && pair_admitted_by(pairs, wire, &|worker: &dyn Worker| {
                fallback_side(worker) && admitted(worker) && takes_it_now(worker)
            });
        let preferred =
            |worker: &dyn Worker| with_vision(worker) && (!fallback_ready || takes_it_now(worker));
        let require_decode_vision = demand.decode && pair_admitted_by(pairs, wire, &preferred);
        // On the fallback, the prefills that return no identity are kept
        // out; with no fallback paired the pool is used as it is, and the
        // dispatch names the gap.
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
        // Capacity refusal ignores attempt-local exclusions (the ledger):
        // a failed large worker does not make the client's prompt oversized.
        // While a fallback pair is a member, it judges the pairs by what
        // they are, whatever the placement prefers now: the fallback's
        // pairs and those with the encoder alike.
        let side_takes_media = |worker: &dyn Worker| {
            takes_refs(worker)
                && partition.met_by(worker)
                && (!demand.prefill || prefill_vision_capable(worker))
                && (fallback_paired
                    || !require_decode_vision
                    || !demand.on(worker)
                    || vision_capable(worker))
        };
        // With a fallback pair a member, a pair holds the request for the
        // refusal by what it is, whatever its readiness or the ledger: a
        // decode whose side is the identity on a prefill that returns it (a
        // prompt no such pair holds is the context 400 of their windows), or
        // a decode with the encoder, on any prefill. A MoRI-IO decode holds
        // nothing: the fallback's candidates leave it out, and the dispatch
        // refuses it.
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

    /// Select per-item encode workers + a prefill/decode pair for EPD routing.
    ///
    /// Mirrors `select_pd_pair` but also assigns each multimodal item to an
    /// encode worker. prefill+decode are selected as a normal PD pair. All pools
    /// are filtered to a runtime shared by the selected encode/prefill/decode
    /// workers.
    ///
    /// Full Prefill pools wait for admission; unsupported references are
    /// refused explicitly, while other failures are judged per role.
    ///
    /// The prefill and the decode are each answered as the placement
    /// answers a worker ([`Placed`]): the route makes that side's load
    /// guard from it.
    ///
    /// This is the encode stage's own selection, the fourth of the functions
    /// that choose a worker, and it holds that function's arm for Grand
    /// Central. Where the gateway started the engine, a request that
    /// carries an encode item is placed by it, the pair and each item's
    /// encoder in one call ([`Self::encode_by_engine`]). A request with no
    /// item is placed on the engine's pair through
    /// [`placement::select_pair`], and the classic lines assign it no
    /// encoder and ask no policy. `stated` states the request to the engine
    /// ([`EncodeStated`]): the call is made where the engine decides, and
    /// nowhere else. `answer` is the gateway's controller's, where the
    /// route waited for one ahead of its admission
    /// ([`Self::ask_encode`]): the engine's arm places the request by it.
    /// The answer for a request with no item is its pair's
    /// ([`Self::ask_pd_pair`]), and the pair's placement places it.
    ///
    /// The generation is read here, once, and the selection runs over it
    /// ([`Self::encode_selection_over`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "the encode selection's own arguments, and the answer it is handed"
    )]
    fn placed_encode_prefill_decode_workers(
        &self,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        encode_item_hashes: &[Vec<u8>],
        demand: EpdDemands,
        prefill_capacity: Option<&PrefillSelectionContext<'_>>,
        stated: impl FnOnce() -> EncodeStated,
        answer: Option<placement::AskedPair<'_>>,
    ) -> Result<PlacedEpdSelection, EpdSelectionFailure> {
        let snapshot = self.worker_registry.get_routing_snapshot(model_id);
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

    /// The engine's arm of the encode stage's selection, out of line: a
    /// request that carries items, placed by one call of Grand Central
    /// over its three lists ([`placement::pair_and_encoders_by_engine`]).
    ///
    /// The engine is handed what the classic lines read. A generation
    /// keeps four sets of columns made of its workers' ends of the encode
    /// handoff, indexed by `(hints, detail)`, and the first request that reads
    /// a set fills it. A request with no hints or detail reads the set made of
    /// each worker's own end ([`encode_offer`]). One whose references carry
    /// per-item hints or detail reads the matching capability-filtered set,
    /// where an encoder that lacks the required capability hands to nobody
    /// ([`media_ref_encode_offer`]): the classic lines take no such
    /// encoder for the request. Each item is stated its key as the text the
    /// classic encode policy is handed in its header, so a ring the engine
    /// is lent places the item where that policy's walk does. The one key
    /// of a fleet that pushes is stated the same way for a request that is
    /// no fan-out ([`one_key`]): the engine reads it for a pair whose
    /// encoders push, and for no other. The request states three rules of
    /// its route, which the arm puts in its filter's place: a decode states
    /// its runtime ([`states_runtime`]), a decode whose runtime hands a
    /// prepared input on is one an encoder serves
    /// ([`prepared_decode_is_served`]), and each side of the pair gives the
    /// request's cache partition fields to its engine. The engine's encode
    /// pass holds the pair to the rest of what the classic rule holds it to.
    ///
    /// The engine names an encoder a placed key: an item's, the one key's,
    /// or a chunk's where it spreads several items of a prepared input.
    /// The chunks' encoders come in the order the classic spread hands its
    /// own on ([`assign_prepared_encode_workers`]), and the route cuts the
    /// items among them. An encoder is counted as a classic encode
    /// selection counts it: once a placed key, under the name the settings
    /// give the encode side ([`PolicyRegistry::side_policy_name`]). The
    /// engine's placement
    /// names no label of the profile that placed an encoder, so under a
    /// supplied spec whose encode profile is another policy the count
    /// still names the settings' one.
    ///
    /// Four misses are the placement's own to answer
    /// ([`placement::pair_and_encoders_by_engine`]), and one test names
    /// them ([`placement_answers`]). Prefills all at the admission limit
    /// answer as a pair's do, and the route waits. A policy spec that binds
    /// the model no plan with an encode side is the
    /// engine's word on the spec and no state of the fleet: the request is
    /// refused with the 501 of an unbound plan
    /// ([`placement::no_plan_bound`]), which no classic line answers. The
    /// engine says it behind its answer to a worker the request names: a
    /// number it refuses, or one that reaches nobody, is a miss the classic
    /// lines answer. A decision the engine refused is the gateway's own
    /// fault: the request is refused with the 500 a pair's route answers
    /// ([`placement::decision_failed`]). A limit's refusal of the policy
    /// spec is the spec's word: the request is refused with the 429 of
    /// that limit ([`placement::rate_limited`]). Any other miss goes to the
    /// classic lines themselves ([`Self::encode_selection_over`]). They
    /// name the gap as they name it for a classic request. Where they name
    /// none, they make this arm's ask once more with their own filter of
    /// the pair in the three rules' place: a worker that filter leaves out
    /// can stand in the way of a pair the classic lines place, and behind
    /// it the engine places that pair.
    ///
    /// The miss of a request that an admission holds is the request's
    /// answer too ([`placement::RequestHold::waits`]): the stage reads the
    /// hold and waits for the turn. No classic line names a gap behind
    /// it, and nobody is asked once more.
    ///
    /// `answer` is the gateway's controller's, where the route waited for
    /// one ahead of its admission ([`Self::ask_encode`]). It answers the
    /// first ask in the engine's place: the controller's pair and encoders
    /// on the gateway's own objects of them, and the gateway's own engine
    /// where the controller gave no answer in time or none of its targets
    /// holds. A controller's shed is the request's answer: no classic line
    /// names a gap behind it and no ask goes out once more. Its queue holds
    /// the request, as a ticket does that the request keeps or takes where
    /// no answer came (the placement's `CONTROLLER_WAIT`): the stage waits
    /// for the turn and asks the controller again with the ticket. The ask
    /// the classic lines make once more is the gateway's own engine's
    /// always: a controller is asked once at each round of a request.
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
        stated: EncodeStated,
        answer: Option<placement::AskedPair<'_>>,
    ) -> Result<PlacedEpdSelection, EpdSelectionFailure> {
        let pairs = snapshot.pd_pairs(PdWire::Grpc, self.policy_registry.pd_pairing_mode());
        // A retry carries the first miss to the send. A pair selected
        // only to diagnose an encoder failure never reaches that send.
        let local = OnceLock::new();
        let inputs = PlacementInputs {
            missed: Some(inputs.missed.unwrap_or(&local)),
            ..inputs
        };
        // The three rules of this route the engine's encode pass does not
        // hold a pair to, in the request's filter's place.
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
        // A controller's refusal is read ahead of the placing, which takes
        // the answer whole. The cell hands the answer to the first ask, and
        // nothing to the one made once more: that one is the gateway's own
        // engine's.
        let refused = answer.as_ref().is_some_and(placement::AskedPair::refused);
        let answer = std::cell::Cell::new(answer);
        // One ask of the engine for the pair and the items' encoders, with
        // `rule` in the request's filter's place and what `encode` adds. It
        // stays a call at its first use as at the one lent to the classic
        // lines: laid into the arm, the request's maker and the assignments'
        // list become calls of their own, and a request the engine places
        // reads more.
        let ask_with = {
            #[inline(never)]
            |rule: CandidateFilter<'_>,
             encode: placement::EncodeAsk<'_>,
             again: bool|
             -> Result<PlacedEpdSelection, Box<PairFailure>> {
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
                )?;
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
        // The classic lines' own filter is another rule: their ask lends
        // no cell. It is the request's second ask at this attempt, and
        // says so.
        let ask = |rule: CandidateFilter<'_>| ask_with(rule, encode, true);
        // The three rules read what a worker holds from its construction,
        // the generation's encoders and the request's partition demand: the
        // generation keeps their word of its two lists a demand.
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
            // The placement's own four answers are the request's, and so is
            // its controller's refusal.
            Err(failure) if refused || placement_answers(&failure) => {
                Err(EpdSelectionFailure::Placement(failure))
            }
            // So is the miss of a request that an admission holds: the stage
            // reads the hold and waits for the turn. No classic line names a
            // gap behind it, and nobody is asked once more.
            Err(failure) if inputs.hold.is_some_and(placement::RequestHold::waits) => {
                Err(EpdSelectionFailure::Placement(failure))
            }
            Err(_) => self.encode_selection_over(
                Arc::clone(&snapshot),
                model_id,
                inputs,
                encode_item_hashes,
                demand,
                prefill_capacity,
                || stated,
                Some(&ask),
                None,
            ),
        }
    }

    /// What an encode request with items adds to its pair's request for
    /// Grand Central ([`placement::EncodeAsk`]). One function states it for
    /// every ask of the request: the engine's arm
    /// ([`Self::encode_by_engine`]), and the ask of a controller ahead of
    /// the admission ([`Self::ask_encode`]), which the arm states again
    /// behind the wait. The ask borrows its keys' texts, and its caller
    /// keeps them in `kept` for as long as it reads the ask
    /// ([`EncodeKeys`]). Laid into each caller.
    #[inline(always)]
    fn encode_ask<'a>(
        snapshot: &'a ModelWorkerSnapshot,
        encode_item_hashes: &[Vec<u8>],
        demand: EpdDemands,
        stated: EncodeStated,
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
            generation: snapshot,
            columns,
            items,
            media: stated.media,
            references: match demand.encode.pipeline {
                PipelinePin::Any => References::None,
                PipelinePin::Only => References::Caller,
                PipelinePin::Never => References::Worker,
            },
            // No cell: the ask that lends one states it (`encode_by_engine`).
            kept: None,
        }
    }

    /// The lines of [`Self::placed_encode_prefill_decode_workers`] over
    /// `snapshot`, the generation its caller read. A request that carries
    /// an item is handed to Grand Central first, where the gateway started
    /// it ([`Self::encode_by_engine`]). The classic lines follow: the gaps
    /// membership proves, the pair, and the items' encoders. Each item's is
    /// picked by the encode policy. For a pair that takes a prepared input
    /// one item's is picked under that policy's load bound, and several
    /// items are spread over distinct encoders, a chunk of items each
    /// ([`assign_prepared_encode_workers`]).
    ///
    /// `again` is lent where Grand Central was asked and placed nobody for
    /// the request: its arm calls these lines with its own ask
    /// ([`AskedAgain`]). They run as far as their pair and assign no
    /// encoder. They name the gap as they name it for a classic request.
    /// Where they name none, the engine is asked the request once more with
    /// their filter of the pair in the place of the arm's three rules, and
    /// what it places is the answer. The placement's own answers are that
    /// ask's too, as they are the first's ([`placement_answers`]), but for
    /// the wait at the prefills' limit: that wait is a fact of the lists,
    /// and the pair alone says it again. Any other failure of the ask is
    /// dropped, and they ask for the pair alone, as they ask for a classic
    /// request's ahead of its encoders: the engine places that pair, by one
    /// more call ([`placement::select_pair`]). A failure of the pair is
    /// said again by that call, under the same filter, and it is the
    /// answer. A pair that is placed is let go, which the engine hears as a
    /// release. The answer is then no role's own: the stage judges each
    /// role.
    ///
    /// `answer` is the gateway's controller's, where the route waited for
    /// one ([`Self::ask_encode`]): it is handed to the engine's
    /// arm, which a gateway under a controller always takes. A classic
    /// request's lines read nothing of it. The answer for a request with
    /// no item is its pair's ([`Self::ask_pd_pair`]): these lines hand it
    /// to the pair's placement under their own filter, and a pair the
    /// filter refuses is passed over ([`placement::AskedPair`]). A gap
    /// these lines name ahead of the pair is the request's answer, and the
    /// controller's is dropped unplaced, which gives its lease up.
    ///
    /// Inlined by force into its two callers, where `again` is a constant:
    /// a classic request's lines hold no test of it.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the encode selection's own arguments, and its caller's word"
    )]
    fn encode_selection_over(
        &self,
        snapshot: Arc<ModelWorkerSnapshot>,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        encode_item_hashes: &[Vec<u8>],
        demand: EpdDemands,
        prefill_capacity: Option<&PrefillSelectionContext<'_>>,
        stated: impl FnOnce() -> EncodeStated,
        again: Option<AskedAgain<'_>>,
        answer: Option<placement::AskedPair<'_>>,
    ) -> Result<PlacedEpdSelection, EpdSelectionFailure> {
        let needs_encode = !encode_item_hashes.is_empty();
        if needs_encode && again.is_none() {
            if let Some(engine) = self.policy_registry.engine() {
                // The arm puts the rules of this route in the request's
                // filter's place itself, as the lines below put their own
                // there: a classic request pays for none of them.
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
        let mut available_encode = if needs_encode {
            Self::available_workers(&snapshot, RoutingPool::GrpcEncode)
        } else {
            Vec::new()
        };
        // An encoder serves the request by its runtime's encode handoff: a
        // push encoder must advertise the producer role of a connector and
        // may take references (it processes the media itself); a rendezvous
        // encoder takes router-processed items only.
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
        let capable = |worker: &Arc<dyn Worker>| capable_for(worker, demand.encode);
        if needs_encode {
            available_encode.retain(capable);
        }
        let registered_encode = snapshot.pool(RoutingPool::GrpcEncode);
        let shedding = self.worker_registry.overload_shed_enabled();
        let mut encode_overload_lifted = false;
        if needs_encode && available_encode.is_empty() && !shedding {
            // Mirror placement.rs: without `--worker-overload-shed`, overload
            // is steering-only, so an all-overloaded capable encode pool falls
            // back to its overloaded workers instead of returning 503.
            available_encode = registered_encode
                .iter()
                .filter(|worker| {
                    capable(worker) && overload::vetoed_by_overload_alone(worker.as_ref())
                })
                .cloned()
                .collect();
            encode_overload_lifted = !available_encode.is_empty();
        }
        // References go to E only; P consumes EC and D consumes KV. Diagnose
        // permanent constraints against membership, not transient health.
        let compatible = |encoder: &Arc<dyn Worker>, worker: &dyn Worker| {
            encoder_feeds(encoder.as_ref(), worker)
        };
        let registered_ec = |worker: &dyn Worker| {
            !needs_encode
                || registered_encode
                    .iter()
                    .any(|e| capable(e) && compatible(e, worker))
        };
        let decode_vision = |worker: &dyn Worker| {
            !worker.metadata().spec.runtime_type.decode_held_to_vision()
                || worker.worker_type() != &WorkerType::Decode
                || vision_capable(worker)
        };
        let pairs = snapshot.pd_pairs(PdWire::Grpc, self.policy_registry.pd_pairing_mode());
        let ec_pair_exists = pair_admitted_by(&pairs, demand.wire, &registered_ec);
        // The encoders take no cache partition field; the pair takes them all.
        // The pair must also take the encoder's output and meet the decode
        // vision demand. A pair that lacks the fields is a fact of membership.
        // An encoder that is down is not. So this check runs before encoder
        // health. It waits for a pair that the EC and vision checks below pass.
        // With no encoder registered, no pair takes an encoder's output yet.
        // The fields are still a fact of membership, so it judges every pair.
        let partition = demand.partition;
        let fed = |worker: &dyn Worker| registered_encode.is_empty() || registered_ec(worker);
        let applies = |worker: &dyn Worker| fed(worker) && partition.met_by(worker);
        if partition.any()
            && pair_admitted_by(&pairs, demand.wire, &fed)
            && (!demand.decode_vision
                || pair_admitted_by(&pairs, demand.wire, &|worker| {
                    fed(worker) && decode_vision(worker)
                }))
            && !pair_admitted_by(&pairs, demand.wire, &|worker| {
                applies(worker) && (!demand.decode_vision || decode_vision(worker))
            })
        {
            return Err(EpdSelectionFailure::CachePartitionUnsupported(partition));
        }
        if needs_encode && available_encode.is_empty() {
            // Only membership can prove a permanent configuration gap.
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
        if !ec_pair_exists && pair_admitted_by(&pairs, demand.wire, &|_| true) {
            // A route the hint demand alone rules out is the hint's refusal:
            // an encoder that would pair takes the references but applies no
            // hints, and the connector advice would not apply.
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
        // The pairs are walked for this answer only where the line below reads
        // it: the refusal, under the decode's vision demand. The preference
        // walks the pairs that apply the request's fields itself.
        let vision_pair_exists = demand.decode_vision
            && pair_admitted_by(&pairs, demand.wire, &|worker| {
                registered_ec(worker) && decode_vision(worker)
            });
        if demand.decode_vision && ec_pair_exists && !vision_pair_exists {
            return Err(EpdSelectionFailure::DecodeVisionUnsupported);
        }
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
            (!prefer_vision || decode_vision(worker))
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
            // Keep healthy encoders intact (a liveness-stalled P/D pair can still pair
            // with them via `relaxed_pair`), while allowing `select_pair` to also see
            // overloaded compatible encoders if no healthy encoder pairs with the chosen pair.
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
        // The engine placed nobody under the arm's three rules, and these
        // lines named no gap: it is asked once more under their own filter.
        if let Some(ask) = again {
            match ask(&eligible) {
                Ok(placed) => return Ok(placed),
                // The placement's own answers are this ask's as they are
                // the first's, but for the wait at the prefills' limit. No
                // pool explains the other three, and the pair alone, asked
                // below, is no encode request and would not say them again.
                Err(failure) if placement_answers(&failure) && !failure.is_at_capacity() => {
                    return Err(EpdSelectionFailure::Placement(failure));
                }
                // Any other failure is dropped, that wait among them: the
                // pair alone says it again, under the same filter.
                Err(_) => {}
            }
        }
        let pair = placement::select_pair(
            &self.worker_registry,
            &self.policy_registry,
            model_id,
            &pairs,
            demand.wire,
            prefill_capacity,
            PlacementInputs {
                candidate_filter: Some(&eligible),
                // Behind the engine's own asks the pair alone is asked
                // again at the same attempt.
                asked_again: again.is_some() || inputs.asked_again,
                ..inputs
            },
            // The request as its caller states it, for Grand Central
            // alone: under the engine these lines place the pair of a
            // request that carries no item, and of one the engine placed
            // nobody for.
            || stated().stated,
            // The controller's answer for a request with no item, where
            // the route asked for its pair. The ask made once more hands
            // none.
            answer,
        )
        .map_err(EpdSelectionFailure::Placement)?;
        if again.is_some() {
            // The engine placed nobody for the items, and no policy of
            // these lines places them: the pair is let go.
            return Err(EpdSelectionFailure::Unavailable);
        }
        let handoff = PdProtocol::encode_handoff(pair.runtime);
        // The encoders that pair with the chosen prefill side: its runtime,
        // EC roles/connector under Push, and compatible prepared contract under PreparedInput.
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
        // The ring is read where an item is placed by a policy that walks it.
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

    /// [`Self::placed_encode_prefill_decode_workers`] with the pair's two
    /// workers alone, for a caller that sends them no request and states
    /// none: a bench's placement, a case. An engine's side of the request
    /// is let go here, which the engine hears as a release.
    #[cfg(any(test, feature = "test-util"))]
    fn select_encode_prefill_decode_workers(
        &self,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        encode_item_hashes: &[Vec<u8>],
        demand: EpdDemands,
        prefill_capacity: Option<&PrefillSelectionContext<'_>>,
    ) -> Result<EncodePrefillDecodeWorkerSelection, EpdSelectionFailure> {
        // The request states an image an item where its demand asks vision
        // of an encoder: a route's own request states its images by count
        // ([`multimodal::media_counts`]). The call holds that count itself,
        // and nothing of the demand.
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
    /// The cache partition fields the request carries, for the pair.
    partition: CachePartitionDemand,
}

/// A configured connector must explicitly support the selected E/P role:
/// the worker crate's rule over the worker's labels.
fn ec_role(worker: &dyn Worker, role: &str) -> bool {
    encode::ec_role(&worker.metadata().spec.labels, role)
}

/// EC producers and consumers must speak the same transfer protocol.
fn ec_pair(encoder: &dyn Worker, prefill: &dyn Worker) -> bool {
    ec_role(encoder, "ec_producer")
        && ec_role(prefill, "ec_consumer")
        && encoder.metadata().spec.labels.get("ec_connector")
            == prefill.metadata().spec.labels.get("ec_connector")
}

/// Whether `encoder` can hand off to `worker` under EPD selection's runtime,
/// prepared-input, and EC-connector rules.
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

/// The encode routing key of one forwarded media reference: its modality,
/// its URL and the per-item hints and non-default `detail` it carries. An
/// encoder makes different output of one URL under different hints or detail
/// tiers, so copies with distinct overrides never share a key; a reference
/// without hints or detail keys identically to before hints were added.
///
/// `assemble_media_refs` already normalizes `MediaRef.detail` through
/// `wire_detail` (emitting only `"low"`, `"high"`, or `None`), so hashing
/// `item.detail.as_deref()` directly avoids per-item allocations.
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

/// Per-encoder in-flight load threshold below which multi-image prompts fan out across
/// distinct encoders. Once encoders are saturated at or above this load, prompts collapse
/// onto a single encoder to avoid multiplying RPC/RDMA/admission overhead.
const FANOUT_MAX_ENCODER_LOAD: usize = 2;

/// Start index of each contiguous chunk when partitioning `num_items` items across
/// `num_chunks` encoders (`1 <= num_chunks <= num_items`).
fn chunk_anchor_indices(num_items: usize, num_chunks: usize) -> Vec<usize> {
    if num_items == 0 || num_chunks == 0 {
        return Vec::new();
    }
    let chunks = num_chunks.min(num_items);
    let base = num_items / chunks;
    let rem = num_items % chunks;
    (0..chunks).map(|c| c * base + c.min(rem)).collect()
}

/// Select distinct lightly-loaded encoders for multi-item `PreparedInput` fan-out.
///
/// When at least two compatible encoders are below the fan-out load threshold, chooses
/// `min(num_items, lightly_loaded.len())` distinct encoders using contiguous chunk anchor
/// hashes (with chunk 0 anchored on item 0 for multi-turn cache affinity). Under saturation
/// (<= 1 lightly-loaded encoder), collapses to a single encoder via item 0's anchor hash so
/// high-concurrency throughput is never degraded by extra RPC/RDMA amplification.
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
        let Some(worker_idx) = policy.select_worker_bounded(&candidates, &info) else {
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

/// Assign encode workers per item hash. `bounded_ch` asks the bounded pick of the policy
/// (the prepared-input road alone): every other road keeps the plain pick and its affinity.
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
            let worker_idx = if bounded_ch {
                policy.select_worker_bounded(encode_workers, &info)?
            } else {
                policy.select_worker(encode_workers, &info)?
            };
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

/// The one key of a request whose encoders push and that is no fan-out:
/// the digest over each item's length and the item, in the items' order.
/// The classic lines and the engine's arm place the items as one by it.
/// Inlined by force: the classic lines hold it as they held it written out.
#[inline(always)]
fn one_key(item_hashes: &[Vec<u8>]) -> Vec<u8> {
    let mut hash = blake3::Hasher::new();
    for item in item_hashes {
        hash.update(&(item.len() as u64).to_le_bytes());
        hash.update(item);
    }
    hash.finalize().as_bytes().to_vec()
}

/// Whether a miss of Grand Central's ask of an encode request with items is
/// the placement's own to answer
/// ([`placement::pair_and_encoders_by_engine`]): the wait at the prefills'
/// limit, and the spec's two verdicts and a decision the engine refused,
/// which no pool explains. The arm's first ask hands on each of the four
/// ([`WorkerSelectionStage::encode_by_engine`]). The ask made again behind
/// a miss hands on the three that no pool explains
/// ([`WorkerSelectionStage::encode_selection_over`]).
fn placement_answers(failure: &PairFailure) -> bool {
    matches!(
        failure.verdict,
        PlacementFailure::PrefillAtCapacity
            | PlacementFailure::NoPlanBound(_)
            | PlacementFailure::DecisionFailed(_)
            | PlacementFailure::Refused(_)
    )
}

/// The first rule of the encode route that Grand Central is stated for a
/// request with items: a decode states its runtime.
///
/// The classic lines hold each worker of the pair to the runtime of an
/// available encoder that can serve. The engine's encode pass holds the
/// prefill to a class an encoder hands to, so the prefill's runtime is
/// that encoder's. The pair index pairs two stated runtimes only where
/// they are one, and a runtime that is not stated with any
/// (`PdWire::mismatch`). So the one decode the pass takes and the classic
/// lines refuse is the decode that states no runtime, and this rule
/// refuses it. Every other worker passes.
fn states_runtime(worker: &dyn Worker) -> bool {
    worker.worker_type() != &WorkerType::Decode
        || worker.metadata().spec.runtime_type.is_specified()
}

/// The second rule of the encode route that Grand Central is stated for a
/// request with items: a decode whose runtime hands a prepared input on is
/// one that an encoder of `encoders`, the generation's, serves.
///
/// The classic lines hold each worker of the pair to an encoder that
/// serves it, by one test ([`prepared_input::compatible`]). The engine's
/// encode pass holds the prefill to a class an encoder hands to, which is
/// that test of the prefill ([`prepared_contract`]), and reads no class of
/// a decode: this rule asks the same test of the decode. Every other
/// worker passes.
fn prepared_decode_is_served(encoders: &[Arc<dyn Worker>], worker: &dyn Worker) -> bool {
    worker.worker_type() != &WorkerType::Decode
        || PdProtocol::encode_handoff(worker.metadata().spec.runtime_type)
            != Some(EncodeHandoff::PreparedInput)
        || encoders
            .iter()
            .any(|encoder| prepared_input::compatible(encoder.as_ref(), worker))
}

/// The contract a worker states to Grand Central under a prepared input:
/// the four words the classic rule holds equal between an encoder and a
/// prefill, as one text. An encoder or a prefill whose capability that rule
/// takes on no side states none, and so does a worker that holds no
/// capability: it hands to nobody, or takes from nobody.
///
/// The rule is the worker crate's, over the worker's capability and role:
/// which capability it takes is the pair rule's own answer
/// ([`prepared_input::PreparedInputCapability::serves`]), asked of the
/// worker against the other side stating the worker's own words. So an
/// encoder and a prefill of one runtime state one contract exactly where
/// the classic lines find the encoder to serve the prefill.
fn prepared_contract(worker: &dyn Worker) -> Option<String> {
    let stated = worker.prepared_input()?;
    encode::prepared_contract(stated, *worker.worker_type())
}

/// A worker's end of the encode handoff as Grand Central's class rule
/// reads one, made of what the classic lines read of its registration: the
/// form its runtime hands an item on in, the role it states on a connector,
/// and whether it takes an item's references. A rendezvous encoder takes
/// none, whatever it processes itself. Under a prepared input the worker
/// states its contract ([`prepared_contract`]): an encoder hands to the
/// prefills of its runtime that state the same one.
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
    // An encoder that pushes, or that hands a prepared input on, may take
    // an item's references. A rendezvous encoder takes the items the
    // gateway processed, and no other.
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

/// [`encode_offer`] filtered by the request's per-item capability demands
/// (`hints` for `max_long_side_pixel` / `fps`, `detail` for non-`auto`
/// `detail`). An encode worker that lacks a required capability states no end
/// there, keeping Grand Central's cached encode columns aligned with the
/// classic selection filter.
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

/// A hash as lowercase hex text: the key a classic encode policy is handed
/// in its header, and the key the engine's arm states for an item. Inlined
/// by force: the classic lines hold it where they call it, whoever else
/// calls it.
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

/// The stage's own selections under a benchmark: one regular placement and
/// one pair placement as a request's first attempt runs them, under the
/// context demand of a request's input tokens and completion budget and no
/// media demand, and one encode selection of a request that carries images.
/// The gRPC router module re-exports it, the face the benches see; compiled
/// for the crate's test targets only.
#[cfg(any(test, feature = "test-util"))]
pub struct SelectionBench {
    stage: WorkerSelectionStage,
    model: String,
    context: ContextRequirements,
}

#[cfg(any(test, feature = "test-util"))]
impl SelectionBench {
    /// The regular stage over `registry` and `policies`, for requests of
    /// `input_tokens` tokens with a completion budget of `budget`.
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

    /// The prefill-decode stage over `registry` and `policies`, with no
    /// admission window, for the same requests.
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

    /// The encode stage over `registry` and `policies`, with no admission
    /// window, for requests that carry images.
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

    /// One regular placement of a request carrying `tokens`, as the stage
    /// runs a first attempt's.
    pub fn place(&self, tokens: Option<&[u32]>) -> Option<Arc<dyn Worker>> {
        // The selection is laid into this entry, as into the stage's turn,
        // which hands it values it read from a request. What the selection
        // tests of a request goes through `black_box` here: read by the
        // compiler, it would fold away tests a request runs.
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
            )
            .ok()
            .map(Placed::into_worker)
    }

    /// One pair placement of a request carrying `tokens`, as the stage runs
    /// a first attempt's: the prefill and the decode paired with it. The
    /// turn's own read stands ahead of the selection, as the pair's
    /// admission makes it (`WorkerSelectionStage::pair_decider`): who
    /// decides, under an engine alone. A gateway a bench builds stands
    /// under no controller, so nobody is asked.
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
#[path = "../../../../../tests/unit/routers/grpc/common/stages/worker_selection/encode_callers.rs"]
mod encode_callers;

#[cfg(test)]
mod tests {
    mod counted_at_send;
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
                placement::tests::Refusing,
                prefill_admission::{
                    test_support::select_worker, PrefillLoadGuard, PrefillReservation,
                },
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
            .any(|entry| {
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
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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
    async fn queued_cache_aware_request_commits_only_after_final_worker_selection() {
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

        // The target header indexes the prefill pool in registry order.
        let ordered_prefill = registry.get_routing_pool(model_id, RoutingPool::GrpcPrefill);
        assert_eq!(ordered_prefill.len(), 2);
        let target = Arc::clone(&ordered_prefill[0]);
        let alternative = Arc::clone(&ordered_prefill[1]);

        let admission = Arc::new(PrefillAdmission::new(1, 0, Duration::from_secs(1)));
        let occupied = occupy(&admission, &target).await;
        let stage = pd_stage(
            registry,
            Arc::new(PolicyRegistry::new(PolicyConfig::ConsistentHashing)),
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

    /// Correctness bar for PD round-robin: every worker in both pools is hit
    /// equally across 40 `select_pd_pair` calls.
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

    /// Drive `select_pd_pair` through the stage (uses `get_prefill_policy` /
    /// `get_decode_policy` internally) and count selections by worker URL.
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

    /// A saturated prefill pool is a pressure condition, not model absence.
    ///
    /// The model's decode workers stay unflagged, so a whole-model shed
    /// predicate reads "not all overloaded" and the request would fall through
    /// to 404 — the exact answer this feature exists to replace, and worse than
    /// the pre-feature behaviour where the prefill worker still served.
    #[test]
    fn a_fully_vetoed_prefill_pool_sheds_rather_than_404s() {
        let model_id = "test-model-prefill-veto";
        let worker_registry = Arc::new(WorkerRegistry::new());
        worker_registry.set_overload_shed(true);
        let (prefill_urls, _) = register_pd_workers(&worker_registry, model_id, 4);

        let stage = WorkerSelectionStage::new(
            Arc::clone(&worker_registry),
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

    /// An undemanded role cannot shed: a text-only EPD request that fails for a
    /// non-overload reason must not 503 just because the (unused) encode pool
    /// is saturated.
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
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );

        // No prefill/decode workers registered: with encode undemanded this is
        // model absence (404), not pressure.
        let text_only = stage.selection_failure(
            model_id,
            &[WorkerType::Prefill, WorkerType::Decode],
            None,
            TEXT,
        );
        assert_eq!(text_only.status(), StatusCode::NOT_FOUND);

        // With encode demanded, the saturated encode pool is a shed.
        let with_encode = stage.selection_failure(
            model_id,
            &[WorkerType::Prefill, WorkerType::Decode, WorkerType::Encode],
            None,
            TEXT,
        );
        assert_eq!(with_encode.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    /// A model nobody serves is still a 404 — the shed must not swallow real
    /// misconfiguration.
    #[test]
    fn an_unserved_model_still_reports_not_found() {
        let stage = WorkerSelectionStage::new(
            Arc::new(WorkerRegistry::new()),
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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
    fn select_pd_pair_shared_round_robin_keeps_each_pool_even() {
        // Same correctness bar as the independent test. One shared RoundRobin
        // Arc for P/D used to advance a single counter twice per request and
        // pin each pool to half its workers; the rotation is per candidate
        // set now, so even a shared instance covers both pools evenly.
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
    fn select_pd_pair_independent_round_robin_passes_even_coverage() {
        // Production PD startup: two independent RoundRobinPolicy instances.
        // Same correctness bar; this configuration must pass.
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

    /// Register a ZMQ prefill and a ZMQ decode worker of `runtime` for
    /// `model_id`, under ports `port` and `port + 100`.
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
        // Only TokenSpeed's ZMQ wire carries the KV-transfer rendezvous, so
        // another runtime's ZMQ prefill/decode workers must never be paired
        // even if they reach the registry.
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

        // Adding gRPC workers makes selection succeed, and it never picks the ZMQ ones.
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

    /// Two pairing islands whose windows cross (island A: a wide prefill
    /// window with a narrow decode one; island B: the reverse) and a request
    /// that no single pair holds (its input fits A's pair window but its
    /// budget only B's decode window): the capacity refusal judges the
    /// budget among the pairs that hold the input, so the answer is the
    /// 400 naming A's decode window, not a retryable 503 from placement. A
    /// request B holds on its own (a small input, the same budget) pairs.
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

    /// The pair entry reads the context demand against the kept window floors
    /// of its two pools, in the snapshot its index came from: a request every
    /// window holds asks no worker, a window that refuses it on either side
    /// brings the per-worker check back for that request, and a request no
    /// pair holds is the client's 400.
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
        // 1,024 input tokens and a budget of 8,192.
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
        // The prefills and the decodes eight placements use, each sorted.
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

        // Every window holds the request: every worker of both sides serves.
        assert_eq!(sides().ok(), Some((both(PREFILLS), both(DECODES))));

        // The floors are kept: a card written past the registry is not read,
        // so the request still reaches that decode worker (the post-selection
        // guard answers it there).
        decodes[1].set_models(card(4_096));
        assert_eq!(sides().ok(), Some((both(PREFILLS), both(DECODES))));

        // A decode window under the budget, published by the registry: the
        // decode pool's floor refuses and the workers are asked one by one.
        assert!(worker_registry.refresh_models(&decodes[1], card(2_048)));
        assert_eq!(sides().ok(), Some((both(PREFILLS), first(DECODES))));

        // A prefill window under the input alone: the prefill pool's floor.
        assert!(worker_registry.refresh_models(&decodes[1], card(32_768)));
        assert!(worker_registry.refresh_models(&prefills[1], card(512)));
        assert_eq!(sides().ok(), Some((first(PREFILLS), both(DECODES))));

        // No pair holds the input: the client's 400, not a placement verdict.
        assert!(worker_registry.refresh_models(&prefills[0], card(512)));
        match sides() {
            Err(PdSelectionFailure::Context(response)) => {
                assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            }
            Err(_) => panic!("a request no pair holds is the context refusal"),
            Ok(_) => panic!("a request no pair holds must not pair"),
        }
    }

    /// TokenSpeed's direct-ZMQ engines carry the rendezvous on their generate
    /// request, so a ZMQ prefill and a ZMQ decode engine of TokenSpeed pair.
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

    /// gRPC selection honors the conversation header across fresh request IDs.
    #[test]
    fn grpc_selection_pins_by_header_key_under_override() {
        use crate::config::types::{ManualAssignmentMode, RoutingKeyOverrideConfig};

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
        let policy_registry = Arc::new(PolicyRegistry::with_override(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig {
                enabled: true,
                assignment_mode: ManualAssignmentMode::Delegate,
                ..Default::default()
            },
        ));
        let stage = WorkerSelectionStage::new(
            worker_registry,
            policy_registry.clone(),
            WorkerSelectionMode::Regular,
            None,
        );

        let rid_key = policy_registry.derive_rid_key(Some("conv7_t1"));
        assert_eq!(rid_key, Some("conv7"));

        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", "conversation-42".parse().unwrap());
        let first = stage
            .select_single_worker(
                model_id,
                None,
                None,
                Some(&headers),
                rid_key,
                None,
                None,
                None,
            )
            .unwrap();
        for rid in ["request-2", "request-3", "request-4"] {
            let again = stage
                .select_single_worker(
                    model_id,
                    None,
                    None,
                    Some(&headers),
                    policy_registry.derive_rid_key(Some(rid)),
                    None,
                    None,
                    None,
                )
                .unwrap();
            assert_eq!(again.url(), first.url(), "follow-up must pin by header key");
        }
    }

    /// The regular selection goes through the placement's own entry, so the
    /// registry's list keeps its name on the way to the policy: the
    /// cache-aware policy keeps the pool's one table by the list's name. A
    /// filter every worker passes narrows nothing; one that refuses a worker
    /// hands the policy a list of its own, which nobody names.
    #[test]
    fn the_regular_selection_names_its_pool_to_the_policy() {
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
        // The pool's first worker holds the prompt in the model's index.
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

    /// A stage over `workers` regular gRPC workers of `model_id`, with the
    /// registry of policies it reads: a case hands that registry an engine.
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
        let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let stage = WorkerSelectionStage::new(
            worker_registry,
            Arc::clone(&policy_registry),
            WorkerSelectionMode::Regular,
            None,
        );
        (stage, policy_registry)
    }

    /// A first attempt's regular selection of a request that states `rid`.
    fn regular_pick(stage: &WorkerSelectionStage, model_id: &str, rid: Option<&str>) -> Placed {
        stage
            .select_regular(
                model_id,
                ContextRequirements::default(),
                MediaDemands::NONE,
                None,
                None,
                None,
                None,
                None,
                None,
                rid,
                None,
                None,
                &[],
                placement::Stated::nothing,
                placement::OwnPlacer(stage.policy_registry.engine()),
                None,
                None,
            )
            .expect("a worker")
    }

    /// The regular stage of a gateway under a controller, on the two targets
    /// that build a controller. Each case runs the stage's own entry, so
    /// the read of who decides a request is the stage's.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    mod under_controller {
        use std::sync::mpsc;

        use smg_grand_central::{
            document::{DecodePick, PolicySpec, ProfileNames},
            engine::{Role, WireModes, WorkerId},
            service::{
                client::KEEPALIVE,
                controller::{Controller, Scope, State},
            },
            store::{HealthPolicy, MemoryStore, Registrant, WorkerFacts},
            worker_host::{Members, Objects},
        };
        use tokio::sync::oneshot;

        use super::*;
        use crate::{
            app_context::{
                worker_follower_tests::{
                    binding_the_tenant_alone, controller_config, gateway_following, link,
                    proven_from_its_first_lead, tell_over, until, until_one_waits, Apart, MODEL,
                    PUSHED,
                },
                AppContext,
            },
            middleware::TenantRequestMeta,
            routers::grpc::context::LoadGuards,
            tenant::TenantKey,
        };

        /// [`controller_holding`] the second of the follower's pushed specs.
        async fn controller_with_a_spec() -> (Controller, tempfile::NamedTempFile) {
            controller_holding(PUSHED[1]).await
        }

        /// A controller for these cases: bound, taking identities as told,
        /// and holding `spec`. The file it read the spec from is answered
        /// with it.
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

        /// The regular stage over the registries of `app`.
        fn stage_of(app: &AppContext) -> WorkerSelectionStage {
            WorkerSelectionStage::new(
                Arc::clone(&app.worker_registry),
                Arc::clone(&app.policy_registry),
                WorkerSelectionMode::Regular,
                None,
            )
        }

        /// The context of the generate request `body` states for [`MODEL`],
        /// over the registry of `app`, tokenized: what the stage's turn
        /// reads of a request.
        fn ctx_of(app: &AppContext, body: serde_json::Value) -> RequestContext {
            let mut ctx = prepared_ctx_of(Arc::clone(&app.worker_registry), None, body);
            ctx.input.model_id = MODEL.to_string();
            ctx
        }

        /// A generate request's context, pinned to no wire.
        fn generate_ctx(app: &AppContext) -> RequestContext {
            ctx_of(app, serde_json::json!({"model": MODEL, "text": "Hello"}))
        }

        /// Tells the controller a gRPC worker at `url` that serves
        /// [`MODEL`] and states `engine_kind`, made ready there as a
        /// registration makes one. The follower's own fixture states no
        /// engine kind. Neither states a wire number, as a registrant that
        /// is no gateway states none.
        fn tell_engine(
            holder: &Objects<Members>,
            store: &Arc<MemoryStore>,
            url: &str,
            engine_kind: &str,
        ) {
            tell_side(holder, store, url, Role::Single, engine_kind);
        }

        /// [`tell_engine`] for a worker of `role`: a pair's side states its
        /// engine kind as a single worker does.
        fn tell_side(
            holder: &Objects<Members>,
            store: &Arc<MemoryStore>,
            url: &str,
            role: Role,
            engine_kind: &str,
        ) {
            tell_stated(holder, store, url, role, engine_kind, 0);
        }

        /// [`tell_side`] for a worker that states no engine kind and whose
        /// registration states `number` as its runtime, a number of its
        /// registrant's own. A controller reads such a row by that number,
        /// and numbers a row that states `0` itself.
        fn tell_numbered(
            holder: &Objects<Members>,
            store: &Arc<MemoryStore>,
            url: &str,
            role: Role,
            number: u32,
        ) {
            tell_stated(holder, store, url, role, "", number);
        }

        /// The row behind [`tell_side`] and [`tell_numbered`].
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

        /// [`tell_stated`] for a worker that carries `label` too, its key
        /// and then its value, as a registration's label states one.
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

        /// The single worker a turn of the stage selected.
        fn selected(workers: Option<WorkerSelection>) -> Placed {
            match workers {
                Some(WorkerSelection::Single { worker }) => worker,
                _ => panic!("a single worker"),
            }
        }

        /// Whether a turn of the stage counted a selection under the policy
        /// value `controller`, in the series `counted` renders. A
        /// controller's placement is counted there, and one the gateway's
        /// own engine decides under the name of its own policy. Whether a
        /// placement tells its end says nothing of who placed it: a request
        /// the gateway's engine decides behind an ask tells the controller
        /// its end too.
        fn counted_for_the_controller(
            counted: &metrics_exporter_prometheus::PrometheusHandle,
        ) -> bool {
            let counted = counted.render();
            let mut selections = counted
                .lines()
                .filter(|line| line.starts_with("smg_worker_selection_total{"));
            selections.any(|line| line.contains("policy=\"controller\""))
        }

        /// A gateway under a controller asks it for a gRPC single request's
        /// worker, in the stage's own turn. The controller's decision
        /// places the request on the gateway's own object of the worker,
        /// and the stage counts that selection under the policy value
        /// `controller`. Once the controller is gone the link is cut:
        /// nothing is asked, and the gateway's own engine decides the next
        /// request over the list it followed. The case's turns run on one
        /// thread under a recorder of its own, so the count it reads is the
        /// case's alone.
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

        /// The turns of the case above, under its recorder.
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
            let served = controller.serve(async {
                let _ = stopped.await;
            });

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                tell_over(&store, &holder, URL, Role::Single, MODEL, WireModes::GRPC);
                let app = gateway_following(address, URL).await;
                let stage = stage_of(&app);

                // The controller decides, and its answer names the followed
                // worker. An answer that comes behind the wait leaves its
                // request to the gateway's own engine, which is no fault:
                // the case asks again, so no assertion needs an answer
                // inside the wait. The first turn the series counts for
                // the controller is the one its answer placed.
                let asked = async {
                    loop {
                        let mut ctx = generate_ctx(&app);
                        stage
                            .execute(&mut ctx)
                            .await
                            .expect("a worker for the model");
                        let placed = selected(ctx.state.workers.take());
                        assert_eq!(placed.url(), URL);
                        if counted_for_the_controller(counted) {
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                };
                tokio::time::timeout(Duration::from_secs(10), asked)
                    .await
                    .expect("a placement of the controller's");

                // The controller stops: the session ends, and the gateway
                // decides by itself over the list it followed.
                stop.send(()).expect("the controller still serves");
                until("the session's end", || !link(&app).stands()).await;
                let mut ctx = generate_ctx(&app);
                stage
                    .execute(&mut ctx)
                    .await
                    .expect("a worker for the model");
                let placed = selected(ctx.state.workers.take());
                assert_eq!(placed.url(), URL);
                assert!(!placed.tells_end());
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        /// The stage's ask states the request's caller, as its selection
        /// behind the wait does. The controller's spec binds the tenant
        /// `auth:acme` alone. So the controller's own answer places that
        /// tenant's request: a frame that stated no caller is bound to
        /// nothing there, and the stage would answer by that. Another
        /// tenant's request is bound to nothing, whoever decides. The
        /// case's turns run on one thread under a recorder of its own, as
        /// the first case's do.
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

        /// The turns of the case above, under its recorder.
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
            let served = controller.serve(async {
                let _ = stopped.await;
            });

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
                // The gateway's own engine takes the controller's spec, and
                // its requests state a tenant from then on.
                let acme = caller("auth:acme");
                until("the spec that binds the tenant", || {
                    let callers = app.policy_registry.callers();
                    let stated = callers.states(placement::Stated::nothing(), None, Some(&acme));
                    stated.tenant != 0
                })
                .await;

                // The tenant's request is placed, whoever decides. The first
                // turn the series counts for the controller is one its own
                // answer placed, by the tenant the ask's frame stated.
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

        /// The gRPC worker of the runtime that takes adapters, which a
        /// controller is told in the cases of a pinned request.
        const ON_WIRE: &str = "grpc://127.0.0.1:8393";
        /// The gRPC worker of another runtime it is told beside that one.
        const OFF_WIRE: &str = "grpc://127.0.0.1:8394";

        /// One thread's runtime under a recorder of its own, as the first
        /// case runs: the count `turns` reads is its case's alone.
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

        /// Serves a controller that is told the two workers of the pinned
        /// cases, starts a gateway that follows both, and runs `turns`
        /// over that gateway's regular stage.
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
            let served = controller.serve(async {
                let _ = stopped.await;
            });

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

        /// A retry of a gRPC single request is asked of its controller
        /// too. A retry is pinned to its retained plan's wire. The
        /// controller told each followed row its own number of the row's
        /// runtime and transport, and the ask states the number of the
        /// pinned workers' rows. So the controller's answer places the
        /// retry on the followed worker of that wire, and the stage counts
        /// that selection under the policy value `controller`. The worker
        /// of the other runtime takes no retry, whoever decides it: an
        /// answer that comes behind the wait leaves its retry to the
        /// gateway's own engine, which holds it to the wire too.
        #[test]
        fn a_grpc_retry_pinned_to_its_wire_is_asked_of_its_controller() {
            counted_alone(|counted| {
                over_two_wires(move |app, stage| async move {
                    // The gateway stands while its retries run: one
                    // that is dropped leaves its controller, and its
                    // stage then asks nobody.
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

        /// A first attempt its route pins to a wire is asked of its
        /// controller too. A request that names an adapter is pinned to
        /// the one runtime and transport that takes adapters. The ask
        /// states the controller's number of the pinned workers' rows, and
        /// the controller's answer places the request on the followed
        /// worker of that wire, counted under the policy value
        /// `controller`. The worker of the other runtime takes no such
        /// request, whoever decides it.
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

        /// A controller's shed is a gRPC single request's answer too. The
        /// controller holds a spec and no worker of the model, and the
        /// gateway holds a ready gRPC worker its controller was never told.
        /// The stage answers a request the controller sheds inside the wait
        /// 503, as it answers a shed of its own engine's: the gateway's own
        /// engine, which would place that worker, is not asked. A request
        /// whose answer came behind the wait is decided here and takes that
        /// worker, so the case asks until one is shed, a thousand requests
        /// at most. A stage that asked nobody would decide each request in
        /// no time, and a loop with no end would never hand the turn back
        /// to the clock that bounds it. The controller's list is proven
        /// from its first lead: under an unproven list it would answer
        /// `Busy`, and shed nothing for want of a worker.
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
            let served = controller.serve(async {
                let _ = stopped.await;
            });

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
                            // An answer behind the wait: decided here.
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

        /// A controller's shed is the answer of a gRPC single request
        /// pinned to a wire too: a first attempt that names an adapter,
        /// and a retry. The worker on the adapter's wire fails the gateway
        /// until the breaker of the gateway's own object opens. An answer
        /// that names that worker is then passed over, and the gateway
        /// says its veto: the worker of the other runtime stands beside
        /// it. The breaker is reset, so the gateway's own engine would
        /// place the worker again. Until the veto's end the controller
        /// answers that worker to this gateway no more, and it sheds a
        /// request pinned to that wire. The stage answers the shed 503
        /// under `no_available_workers`: the gateway's own engine is not
        /// asked.
        ///
        /// An answer that comes behind the wait says no veto, and a
        /// request decided here behind the reset takes the worker. So the
        /// case opens the breaker and asks again, sixty-four times at
        /// most. It then asks a retry until one is shed, a thousand times
        /// at most.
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
                        // The worker fails the gateway until its breaker
                        // opens. A request asked under the open breaker
                        // is refused, whoever decides it.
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

                        // The breaker lets the worker through again.
                        on_wire.reset_circuit_breaker();
                        let mut ctx = naming_an_adapter();
                        match stage.execute(&mut ctx).await {
                            Err(refusal) => return refusal,
                            // No veto stood yet, or the answer came
                            // behind the wait.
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

                // A retry is pinned to its retained plan's wire: while the
                // veto stands the controller sheds it too.
                let wire = grpc_wire(RuntimeType::Sglang);
                let retry = async {
                    for _ in 0..1_000 {
                        let mut ctx = dispatch_ctx(MODEL, wire);
                        match stage.reselect(&mut ctx, &retained_plan(&[1, 2, 3])).await {
                            Err(refusal) => return refusal,
                            // An answer behind the wait: decided here.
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

        /// The wait for a controller's answer counts against the queue
        /// bound. The controller here hangs, so a request would wait the
        /// whole wait, and the bound ends half-way through it: the request
        /// reaches the stage inside the bound, and the bound ends on it
        /// while it waits. The stage cuts the ask there and refuses the
        /// request as one held past the bound, 503 under the bound's own
        /// code, and selects no worker. With the wait outside the bound
        /// the gateway's own engine would place it on the followed worker.
        ///
        /// The controller is served on a thread of its own, which the case
        /// holds still while it asks. A turn refused in less than a quarter
        /// of the wait was refused at the stage's entry, or with little of
        /// its bound left: the case asks again.
        #[tokio::test]
        async fn a_request_the_controllers_wait_carries_past_the_queue_bound_is_refused() {
            const URL: &str = "grpc://127.0.0.1:8395";
            carried_past_the_queue_bound(
                URL,
                |holder, store| tell_over(store, holder, URL, Role::Single, MODEL, WireModes::GRPC),
                &serde_json::json!({"model": MODEL, "text": "Hello"}),
            )
            .await;
        }

        /// The wait counts against the queue bound for a first attempt
        /// pinned to a wire too. The controller is told a worker on the
        /// adapter's wire and hangs. A request that names an adapter is
        /// asked of it as any other: it waits until the bound ends, and
        /// the stage refuses it there, under the bound's own code. A
        /// stage that asked nobody for it would place it on the followed
        /// worker at once.
        #[tokio::test]
        async fn a_pinned_first_attempt_the_wait_carries_past_the_queue_bound_is_refused() {
            const URL: &str = "grpc://127.0.0.1:8397";
            carried_past_the_queue_bound(
                URL,
                |holder, store| tell_engine(holder, store, URL, "sglang"),
                &serde_json::json!({"model": MODEL, "text": "Hello", "lora_path": "an-adapter"}),
            )
            .await;
        }

        /// The turns of the two cases above. `tell` tells the controller
        /// the one worker the gateway follows, at `url`, and each turn
        /// sends `body`.
        async fn carried_past_the_queue_bound(
            url: &str,
            tell: impl FnOnce(&Objects<Members>, &Arc<MemoryStore>),
            body: &serde_json::Value,
        ) {
            let apart = Apart::serving(PUSHED[1].as_bytes().to_vec()).await;
            tell(&apart.holder, &apart.store);
            let app = gateway_following(apart.address, url).await;
            let stage = stage_of(&app).with_queue_timeout(placement::CONTROLLER_WAIT / 2);

            // The controller's one thread is held still: its session
            // stands, and it answers nothing until the case lets it go.
            let let_go = apart.held().await;
            assert!(link(&app).stands());

            let held_past = async {
                loop {
                    let accepted = Some(AcceptedAt::clock_now());
                    let body = body.clone();
                    let mut ctx = prepared_ctx_of(Arc::clone(&app.worker_registry), accepted, body);
                    ctx.input.model_id = MODEL.to_string();
                    let began = Instant::now();
                    let refused = stage
                        .execute(&mut ctx)
                        .await
                        .expect_err("a request held past the queue bound is refused");
                    assert!(ctx.state.workers.is_none());
                    if began.elapsed() >= placement::CONTROLLER_WAIT / 4 {
                        break refused;
                    }
                }
            };
            let refused = tokio::time::timeout(Duration::from_secs(10), held_past)
                .await
                .expect("a request the stage's entry lets in");
            assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                error::extract_error_code_from_response(&refused),
                SELECTION_QUEUE_TIMEOUT_ERROR_CODE
            );

            let_go.send(()).expect("the controller's thread waits");
            apart.stopped().await;
        }

        /// A request that waits on a ticket is refused at its queue bound
        /// too, with the ticket's wait still left. The controller here
        /// hangs under a spec that holds the request's band. So the
        /// request's first ask gets no answer, and the request takes a
        /// ticket of the gateway's own, which keeps that ask. Its next ask
        /// states the ticket and sends no frame: it waits for the first
        /// ask's answer as long as the ticket has left, a minute here. The
        /// bound ends inside that wait, and the stage cuts the ask there:
        /// 503 under the bound's own code, and no worker.
        ///
        /// A stage that read the bound behind the ask's wait would answer
        /// so where the ask ends. The link ends a session whose controller
        /// went silent one keepalive and one answer's wait behind its last
        /// frame, and that ask with it. So the case gives the refusal one
        /// keepalive: half of that time.
        ///
        /// The bound is a second, longer than the watch of
        /// [`until_one_waits`]: the request still waits when the watch
        /// ends, on its ticket or in the ask that states it.
        #[tokio::test]
        async fn a_held_request_past_its_queue_bound_is_refused_with_its_tickets_wait_left() {
            const URL: &str = "grpc://127.0.0.1:8398";
            let spec = placement::hold::holding_spec(60_000, false);
            let pushed = spec.digest().expect("the spec's digest");
            // The file's reader takes JSON as it takes YAML.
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

        /// The stock pair spec of two round robins: what the controller of
        /// a pair's cases holds, and what its push brings a gateway that
        /// follows it.
        fn pair_spec() -> PolicySpec {
            PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets")
        }

        /// A controller for a pair's cases: bound, taking identities as
        /// told, and holding the stock pair spec ([`pair_spec`]). The file
        /// it read the spec from is answered with it.
        async fn controller_with_a_pair_spec() -> (Controller, tempfile::NamedTempFile) {
            // The file's reader takes JSON as it takes YAML.
            let written = serde_json::to_vec(&pair_spec());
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

        /// Tells the controller the two gRPC workers of `pair` for
        /// [`MODEL`]: its prefill, then its decode.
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

        /// The pair stage over the registries of `app`, with no prefill
        /// admission.
        fn pair_stage_of(app: &AppContext) -> WorkerSelectionStage {
            WorkerSelectionStage::new(
                Arc::clone(&app.worker_registry),
                Arc::clone(&app.policy_registry),
                WorkerSelectionMode::PrefillDecode,
                None,
            )
        }

        /// A gateway under the controller at `address`, started and
        /// following the two workers of the pair the controller was told,
        /// with its session standing.
        async fn gateway_following_a_pair(
            address: std::net::SocketAddr,
            pair: [&str; 2],
        ) -> Arc<AppContext> {
            let config = crate::config::RouterConfig {
                grand_central: true,
                grand_central_address: Some(address.to_string()),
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

        /// Waits until the gateway's own engine holds the spec of
        /// [`controller_with_a_pair_spec`]: the push has come. Until then
        /// that engine binds no pair plan, and a pair it places by itself
        /// is refused.
        async fn pair_spec_in_force(app: &AppContext) {
            let pushed = pair_spec().digest();
            let pushed = pushed.expect("the presets' digest");
            let engine = app.policy_registry.engine().expect("the engine runs");
            let held = || engine.spec().digest() == Some(pushed);
            until("the controller's pair spec in force", held).await;
        }

        /// The two workers a turn of the pair stage selected: the prefill's
        /// URL, and the decode as its placement answered it.
        fn selected_pair(workers: Option<WorkerSelection>) -> (String, Placed) {
            match workers {
                Some(WorkerSelection::Disaggregated {
                    prefill, decode, ..
                }) => (prefill.url().to_owned(), decode),
                _ => panic!("a pair of workers"),
            }
        }

        /// A gateway under a controller asks it for both workers of a gRPC
        /// pair, ahead of the stage's prefill admission. The controller's
        /// decision places the pair on the gateway's own objects of the two
        /// workers, and the stage counts that selection under the policy
        /// value `controller`. Once the controller is gone the link is cut:
        /// nothing is asked, and the gateway's own engine decides the next
        /// pair over the list it followed. The case's turns run on one
        /// thread under a recorder of its own, as the single request's do.
        #[test]
        fn a_gateway_under_a_controller_asks_it_for_a_grpc_pairs_workers() {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let counted = recorder.handle();
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("a runtime of one thread");
            metrics::with_local_recorder(&recorder, || {
                runtime.block_on(a_pair_asked_then_left_alone(&counted));
            });
        }

        /// The turns of the case above, under its recorder.
        async fn a_pair_asked_then_left_alone(
            counted: &metrics_exporter_prometheus::PrometheusHandle,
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
            let served = controller.serve(async {
                let _ = stopped.await;
            });

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                tell_pair(&store, &holder, PAIR);
                let app = gateway_following_a_pair(address, PAIR).await;
                pair_spec_in_force(&app).await;
                let stage = pair_stage_of(&app);
                // One turn of the stage: the pair it selected, which is the
                // followed pair whoever decides, and its decode's answer.
                let turn = || async {
                    let mut ctx = generate_ctx(&app);
                    stage.execute(&mut ctx).await.expect("a pair for the model");
                    let (prefill, decode) = selected_pair(ctx.state.workers.take());
                    assert_eq!([prefill.as_str(), decode.url()], PAIR);
                    decode
                };

                // The controller decides once its own lists hold the pair.
                // An answer behind the wait leaves its pair to the
                // gateway's own engine, which is no fault: the case asks
                // again. The first turn the series counts for the
                // controller is one its answer placed.
                let asked = async {
                    loop {
                        drop(turn().await);
                        if counted_for_the_controller(counted) {
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                };
                tokio::time::timeout(Duration::from_secs(10), asked)
                    .await
                    .expect("a placement of the controller's");

                // The controller stops: the session ends, and the gateway
                // decides the pair by itself over the list it followed.
                stop.send(()).expect("the controller still serves");
                until("the session's end", || !link(&app).stands()).await;
                assert!(!turn().await.tells_end());
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        /// The gRPC pair of the runtime that takes adapters, which a
        /// controller is told in the cases of a pinned pair: its prefill,
        /// then its decode.
        const ON_PAIR: [&str; 2] = ["grpc://127.0.0.1:8421", "grpc://127.0.0.1:8422"];
        /// The pair of another runtime it is told beside that one.
        const OFF_PAIR: [&str; 2] = ["grpc://127.0.0.1:8423", "grpc://127.0.0.1:8424"];

        /// Serves a controller that holds the pair spec and is told the
        /// two pairs of the pinned cases, starts a gateway that follows
        /// the four workers under that spec, and runs `turns` over the
        /// gateway's pair stage.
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
            let served = controller.serve(async {
                let _ = stopped.await;
            });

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

        /// A retry of a gRPC pair is asked of its controller too. A retry
        /// is pinned to its retained plan's wire, and its ask states that
        /// wire as the pair's hold: the one number the controller reads
        /// the pinned workers of both lists by. So the controller's answer
        /// places the retry on the followed pair of that wire, and the
        /// stage counts that selection under the policy value
        /// `controller`. The pair of the other runtime takes no retry,
        /// whoever decides it: an answer that comes behind the wait leaves
        /// its retry to the gateway's own engine, which holds it to the
        /// wire too.
        #[test]
        fn a_grpc_pairs_retry_pinned_to_its_wire_is_asked_of_its_controller() {
            counted_alone(|counted| {
                over_two_pairs(move |app, stage| async move {
                    // The gateway stands while its retries run: one that
                    // is dropped leaves its controller, and its stage then
                    // asks nobody.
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

        /// A pair's first attempt its route pins to a wire is asked of its
        /// controller too. A pair that names an adapter is pinned to the
        /// one runtime and transport that takes adapters. The ask states
        /// the controller's number of the pinned workers' rows in both
        /// lists, and the controller's answer places the pair on the
        /// followed pair of that wire, counted under the policy value
        /// `controller`. The pair of the other runtime takes no such
        /// request, whoever decides it.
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

        /// A pinned pair whose two sides the controller reads by two
        /// numbers is asked of nobody. The controller numbers a followed
        /// row's runtime and transport itself where its registration
        /// states no number, and reads a row that registered one by that
        /// one. Here the prefill registered a number of its own and the
        /// decode none, so no one number names the pinned workers of both
        /// lists. Each retry lands on the followed pair by the gateway's
        /// own engine, in one poll of its future: an ask that leaves waits
        /// for its answer, a poll more at least. The engine's placement
        /// tells the controller each side's end, as it does of a single
        /// request nobody is asked for under a session that stands.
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
            let served = controller.serve(async {
                let _ = stopped.await;
            });

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                tell_numbered(&holder, &store, PAIR[0], Role::Prefill, 7);
                tell_numbered(&holder, &store, PAIR[1], Role::Decode, 0);
                let app = gateway_following_a_pair(address, PAIR).await;
                pair_spec_in_force(&app).await;
                let stage = pair_stage_of(&app);
                // The retained plan's wire is the followed prefill's own.
                let pool = app
                    .worker_registry
                    .get_routing_pool(MODEL, RoutingPool::GrpcPrefill);
                let followed = pool.iter().next().expect("the followed prefill");
                let wire = grpc_wire(followed.metadata().spec.runtime_type);

                // Twenty retries: were one asked, its future would wait
                // for the answer.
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

        /// A controller's shed is a gRPC pair's answer too. The controller
        /// holds the pair spec and no worker of the model, and the gateway
        /// holds a ready gRPC prefill and decode its controller was never
        /// told. The stage answers a pair the controller sheds inside the
        /// wait 503, as it answers a shed of its own engine's: the
        /// gateway's own engine, which would place those two, is not
        /// asked, and the prefill admission keeps no claim. A pair whose
        /// answer came behind the wait is decided here and takes those
        /// two, so the case asks until one is shed, a thousand pairs at
        /// most. The controller's list is proven from its first lead:
        /// under an unproven list it would answer `Busy`, and shed nothing
        /// for want of a worker.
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
            let served = controller.serve(async {
                let _ = stopped.await;
            });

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
                let (prefills, decodes) = register_pd_workers(&app.worker_registry, MODEL, 1);
                let own = [prefills[0].as_str(), decodes[0].as_str()];
                let pool = app
                    .worker_registry
                    .get_routing_pool(MODEL, RoutingPool::GrpcPrefill);
                let prefill = pool.iter().next().expect("the gateway's own prefill");
                // One claim a prefill and no queue: a claim a shed pair
                // kept would refuse the pair behind it.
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
                            // An answer behind the wait: decided here.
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

        /// How many requests the gateway's own engine judged against the
        /// admission `batch`, each at its first ask: the rows of its page
        /// of series, every band and result.
        fn counted_as_new(app: &AppContext) -> u64 {
            let mut page = String::new();
            let engine = app.policy_registry.engine().expect("the engine runs");
            engine.render_series(&mut page);
            let rows = r#"smg_policy_admission_requests_total{admission="batch","#;
            let counts = page.lines().filter(|line| line.starts_with(rows));
            counts
                .filter_map(|line| line.rsplit(' ').next()?.parse::<u64>().ok())
                .sum()
        }

        /// The selections a turn of the stage counted under `recorder`:
        /// those a controller's answer placed, and the gateway's own.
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

        /// The pair presets under an admission that judges and counts and
        /// holds nothing, behind a load limit of sends on the prefill pool:
        /// the spec of the two cases below, and its text. It states no
        /// `mode`, so the gateway's own engine counts each request it
        /// judges, at its first ask.
        fn judging_pair_spec() -> (PolicySpec, String) {
            let spec = PolicySpec::pair_presets("round_robin", "round_robin");
            let mut spec = spec.expect("the pair presets");
            let judging = serde_json::json!({
                "load_limits": [{
                    "pool": "prefill",
                    "used": { "sent.requests": 1 },
                    "capacity_per_worker": 8,
                }],
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": 0,
                        "size": 8,
                        "timeout_ms": 60000,
                    }],
                },
            });
            let judging = serde_json::from_value(judging).expect("an admission");
            spec.admissions.insert("batch".to_owned(), judging);
            spec.bindings[0].admission = Some("batch".to_owned());
            let written = serde_json::to_string(&spec).expect("the spec's text");
            (spec, written)
        }

        /// The pair stage of `app` once `spec` stands in force there, and
        /// its admission: one claim a prefill, and one place in its queue.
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

        /// The pair that arrives behind `first`, which keeps the prefill's
        /// one place with its context. The pair waits in the admission's
        /// queue: it is not shed. Once `first` lets go, the selection made
        /// again at the queue's head is the gateway's own engine's, and it
        /// says that it asks again, so that engine judges nothing there.
        /// The answer is how many requests the gateway's own engine judged
        /// as the pair arrived.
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
                // The pair is past its ask once it stands in the
                // admission's queue. The case waits for that state and for
                // no clock: on a starved host a pair stands ahead of its
                // ask for longer than any wait.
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

        /// The rounds the case below takes at the most to meet a
        /// controller's answer that came inside the gateway's wait.
        const ROUNDS: usize = 32;

        /// A controller's answer for a gRPC pair behind a full prefill. The
        /// stage's admission lets one pair at a time onto a prefill, and the
        /// fleet holds one pair. A first pair is the controller's, and it
        /// keeps the prefill's place with its context. The next pair is
        /// asked too, and its answer names the prefill that is full: the
        /// pick is given up, and the pair waits in the admission's queue.
        /// It is not shed. Once the first pair lets go, the selection made
        /// again at the queue's head is the gateway's own engine's, and it
        /// says that it asks again: a controller's answer is placed once,
        /// as its pair arrives.
        ///
        /// The spec turns an admission on that holds no request, so the
        /// gateway's own engine counts each request it judges, at its
        /// first ask. Its controller judged the pair whose pick is given
        /// up, so that engine judges the pair no time: not as the pair
        /// arrives, and not at the queue's head.
        ///
        /// The gateway waits [`placement::CONTROLLER_WAIT`] for an answer,
        /// and no case holds a served controller to that. An answer that
        /// comes behind the wait leaves its pair to the gateway's own
        /// engine from the start, which judges it once: the case below
        /// holds that. On the gateway only this count tells such a round,
        /// and it is no fault here, as it is none for the first pair. The
        /// case takes rounds until one answer came in time, and it holds
        /// that round: it fails where no round reads no judgment.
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
            let served = controller.serve(async {
                let _ = stopped.await;
            });

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                tell_pair(&store, &holder, PAIR);
                let app = gateway_following_a_pair(address, PAIR).await;
                let (stage, admission) = one_pair_at_a_time(&app, &spec).await;

                let mut in_time = false;
                for _ in 0..ROUNDS {
                    // The first pair is the controller's. An answer behind
                    // the wait leaves a pair to the gateway's own engine,
                    // which is no fault: the case asks again.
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
                    // The next pair's answer came behind the wait: that
                    // pair was the gateway's own engine's from the start.
                    assert_eq!(judged, 1, "a pair no answer reached in time");
                }
                assert!(in_time, "a round whose answer came in time");

                stop.send(()).expect("the controller still serves");
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        /// A gRPC pair behind a full prefill that no answer reaches in
        /// time. The controller's one thread is held still: its session
        /// stands, and it answers nothing. So no pick is given up, and
        /// each pair is the gateway's own engine's from the start. That
        /// engine judges the pair that waits once, as that pair arrives,
        /// and not again at the queue's head. The case above holds the
        /// answer that comes in time, behind which the engine judges the
        /// pair no time.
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
            // The first pair is the gateway's own too. It keeps the
            // prefill's place with its context.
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

        /// The policy values a turn's selections of a decode were counted
        /// under, in the series of `recorder`.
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

        /// One turn of the pair stage of `app` for a prompt of `tokens`
        /// token ids, under a recorder of its own: the two workers it
        /// selected, the prefill then the decode, and the policy values its
        /// decode's selection was counted under.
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

        /// A gateway under a controller follows a spec that names two decode
        /// profiles beside a pair's canary. A prompt of eight token ids or
        /// more takes the first `pd-pair` binding: its decode profile is
        /// `long-d`, and its canary takes every pair and names `next-d`.
        /// Every other pair takes the second binding, whose decode profile
        /// is the stock one. The two new profiles are twins of the stock
        /// one.
        ///
        /// The controller takes the spec, and the gateway's own check takes
        /// its push in force. While the controller answers, a pair of each
        /// size is the controller's. Once it is gone the gateway's own
        /// engine decides by the spec it was pushed: a long prompt's decode
        /// is counted under the canary's profile, and a short prompt's
        /// under its own binding's.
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
            let served = controller.serve(async {
                let _ = stopped.await;
            });

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                tell_pair(&store, &holder, PAIR);
                let app = gateway_following_a_pair(address, PAIR).await;
                let pushed = spec.digest().expect("the spec's digest");
                let engine = app.policy_registry.engine().expect("the engine runs");
                let held = || engine.spec().digest() == Some(pushed);
                until("the controller's spec in force", held).await;
                let stage = pair_stage_of(&app);
                // One turn for a prompt of `tokens` token ids: the policy
                // values its decode's selection was counted under.
                let turn = |tokens: usize| {
                    let (app, stage) = (&app, &stage);
                    async move {
                        let (pair, counted) = sized_turn(app, stage, tokens).await;
                        assert_eq!(pair, PAIR);
                        counted
                    }
                };

                // An answer behind the wait leaves a pair to the gateway's
                // own engine, which is no fault: the case asks again.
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

                // The controller stops: the session ends, and the gateway
                // decides each pair by the spec it was pushed.
                stop.send(()).expect("the controller still serves");
                until("the session's end", || !link(&app).stands()).await;
                assert_eq!(turn(8).await, ["next-d"], "a long prompt is the canary's");
                assert_eq!(turn(7).await, ["decode"], "a short prompt is its binding's");
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("the controller stops clean");
        }

        /// A gateway under a controller follows a spec that holds a long
        /// prompt's pair to labelled workers. A prompt of eight token ids or
        /// more takes the first `pd-pair` binding, which lists the label
        /// `tier=gold`. Every other pair takes the second binding, which
        /// lists none. The controller is told two prefills and two decodes,
        /// and one of each carries the label.
        ///
        /// While the controller answers, its answer places a long prompt's
        /// pair on the two labelled workers at every turn: the gateway's ask
        /// states the prompt's size, and the controller decides under the
        /// binding that size takes. A short prompt's pairs take both workers
        /// of each side. Once the controller is gone the gateway's own
        /// engine holds a long prompt's pair so too, by the labels the
        /// workers it follows carry.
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
            let served = controller.serve(async {
                let _ = stopped.await;
            });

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

                // A long prompt's pair is the labelled one whoever decides
                // it. The case counts the turns the controller answered: an
                // answer behind the wait leaves a pair to the gateway's own
                // engine, which is no fault.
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

                // A short prompt's binding lists no label: the controller's
                // answers take both workers of each side.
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

                // The controller stops: the session ends, and the gateway's
                // own engine holds a long prompt's pair to the labels too.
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

        /// The wait for a controller's answer to a pair counts against the
        /// queue bound, inside the budget the pair's admission is held to.
        /// The controller here hangs, so a pair would wait the whole wait,
        /// and the bound ends half-way through it: the pair reaches the
        /// stage inside the bound, and the bound ends on it while it
        /// waits. The stage refuses it as one held past the bound, 503
        /// under the bound's own code, with no worker selected and no
        /// claim on the prefill admission. With the wait outside that
        /// budget the gateway's own engine would place the pair behind the
        /// wait.
        ///
        /// The controller is served on a thread of its own, which the case
        /// holds still while it asks. A turn refused in less than a quarter
        /// of the wait was refused at the stage's entry, or with little of
        /// its bound left: the case asks again. Once the controller is let
        /// go the next pair is admitted: with one claim a prefill and no
        /// queue, a claim a refused pair kept would refuse it.
        #[tokio::test]
        async fn a_pair_the_controllers_wait_carries_past_the_queue_bound_is_refused() {
            const PAIR: [&str; 2] = ["grpc://127.0.0.1:8405", "grpc://127.0.0.1:8406"];
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("the controller's runtime");
            let its_thread = runtime.handle().clone();
            let (bound, told) = oneshot::channel();
            let (stop, stopped) = oneshot::channel::<()>();
            let serving = std::thread::spawn(move || {
                runtime.block_on(async {
                    let (controller, _spec) = controller_with_a_pair_spec().await;
                    let address = controller
                        .addresses()
                        .of(Scope::Gateway)
                        .expect("the gateway scope is mounted");
                    let parts = (
                        address,
                        controller.readiness(),
                        controller.store(),
                        controller.workers(),
                    );
                    assert!(
                        bound.send(parts).is_ok(),
                        "the case waits for the controller"
                    );
                    let served = controller.serve(async {
                        let _ = stopped.await;
                    });
                    served.await.expect("the controller stops clean");
                });
            });
            let (address, mut readiness, store, holder) =
                told.await.expect("the controller is bound");
            assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
            tell_pair(&store, &holder, PAIR);
            let app = gateway_following_a_pair(address, PAIR).await;
            pair_spec_in_force(&app).await;
            let stage = pd_stage(
                Arc::clone(&app.worker_registry),
                Arc::clone(&app.policy_registry),
                Arc::new(PrefillAdmission::new(1, 0, Duration::from_secs(1))),
            )
            .with_queue_timeout(placement::CONTROLLER_WAIT / 2);
            let pool = app
                .worker_registry
                .get_routing_pool(MODEL, RoutingPool::GrpcPrefill);
            let prefill = pool.iter().next().expect("the followed prefill");

            // The controller's one thread is held still: its session
            // stands, and it answers nothing until the case lets it go.
            let (held, holding) = oneshot::channel::<()>();
            let (let_go, gone) = mpsc::channel::<()>();
            drop(its_thread.spawn(async move {
                assert!(held.send(()).is_ok(), "the case waits for the hold");
                let _ = gone.recv();
            }));
            holding.await.expect("the controller's thread is held");
            assert!(link(&app).stands());

            let held_past = async {
                loop {
                    let body = serde_json::json!({"model": MODEL, "text": "Hello"});
                    let accepted = Some(AcceptedAt::clock_now());
                    let mut ctx = prepared_ctx_of(Arc::clone(&app.worker_registry), accepted, body);
                    ctx.input.model_id = MODEL.to_string();
                    let began = Instant::now();
                    let refused = stage
                        .execute(&mut ctx)
                        .await
                        .expect_err("a pair held past the queue bound is refused");
                    assert!(ctx.state.workers.is_none());
                    assert!(ctx.state.pd_prefill_guard.is_none());
                    assert_eq!(prefill.load(), 0);
                    if began.elapsed() >= placement::CONTROLLER_WAIT / 4 {
                        break refused;
                    }
                }
            };
            let refused = tokio::time::timeout(Duration::from_secs(10), held_past)
                .await
                .expect("a pair the stage's entry lets in");
            assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                error::extract_error_code_from_response(&refused),
                SELECTION_QUEUE_TIMEOUT_ERROR_CODE
            );

            // The controller answers again, or the gateway's own engine
            // decides behind its wait: either admits the next pair.
            let_go.send(()).expect("the controller's thread waits");
            let mut ctx = generate_ctx(&app);
            stage
                .execute(&mut ctx)
                .await
                .expect("a pair behind the refused ones");
            let (admitted, decode) = selected_pair(ctx.state.workers.take());
            assert_eq!([admitted.as_str(), decode.url()], PAIR);

            stop.send(()).expect("the controller still serves");
            // Joined off this thread: the gateway's side of the session's
            // end runs here.
            let joined = tokio::task::spawn_blocking(move || serving.join());
            let ended = joined.await.expect("the join is waited for");
            ended.expect("the controller's thread ends");
        }

        /// A controller for a later decode's cases: bound, taking
        /// identities as told, and holding the stock pair spec of two round
        /// robins with two things of the cases' own. A pair's decode is
        /// picked behind its prefill, so a pair states its later decode and
        /// its decode stands chosen. And the engine keeps every decision an
        /// id names. The file it read the spec from is answered with it.
        async fn controller_picking_the_decode_later() -> (Controller, tempfile::NamedTempFile) {
            let spec = PolicySpec::pair_presets("round_robin", "round_robin");
            let mut spec = spec.expect("the pair presets");
            spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
            spec.explain.sample = 1;
            // The file's reader takes JSON as it takes YAML.
            let written = serde_json::to_string(&spec).expect("the spec's text");
            controller_holding(&written).await
        }

        /// Tells the controller a gRPC worker of `role` at `url` that serves
        /// [`MODEL`], made ready there as a registration makes one, and
        /// answers the id of the row it keeps of it. The row states no
        /// engine kind and no wire number, as [`tell_over`]'s does.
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

        /// The controller's own count on its object of the worker `row`. A
        /// side that is issued or dispatched books one there, a decode that
        /// stands chosen books none, and a side's end or its release gives
        /// the count back.
        fn counted_on(holder: &Objects<Members>, row: WorkerId) -> usize {
            let object = holder.object(row);
            let object = object.expect("the controller holds the row's object");
            let worker = holder.registry().get(&object);
            worker.expect("the object stands").load()
        }

        /// Waits until the gateway's own engine holds its controller's spec
        /// that picks the decode behind its prefill: the push has come.
        async fn later_in_force(app: &AppContext) {
            let engine = app.policy_registry.engine().expect("the engine runs");
            let later = || engine.spec().decode_pick() == DecodePick::AfterPrefill;
            until("the controller's spec in force", later).await;
        }

        /// The gateway's side of its controller, as a pair's dispatch reads
        /// it for a decode it asks again.
        fn asking(stage: &WorkerSelectionStage) -> placement::Asking {
            match stage.decode_decider() {
                placement::Decider::Controller(asking) => asking,
                placement::Decider::Here(_) => panic!("the gateway is under a controller"),
            }
        }

        /// The retained plan's wire of a pair the gateway follows: the
        /// followed prefill's own.
        fn followed_wire(app: &AppContext) -> WireConstraint {
            let pool = app
                .worker_registry
                .get_routing_pool(MODEL, RoutingPool::GrpcPrefill);
            let followed = pool.iter().next().expect("the followed prefill");
            grpc_wire(followed.metadata().spec.runtime_type)
        }

        /// What one turn of the pair stage leaves a dispatch: the selection,
        /// the prefill's load ahead of its send, and the routing snapshot.
        struct Turn {
            workers: WorkerSelection,
            prefill: PrefillAhead,
            routing: RoutingSnapshot,
        }

        /// One turn of the pair stage for a generate request of [`MODEL`]
        /// whose body states `rid`, where it states one.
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

        /// Sets the `rid` the body of `ctx`'s generate request states.
        fn states_rid(ctx: &mut RequestContext, rid: Option<&str>) {
            let RequestType::Generate(request) = &mut ctx.input.request_type else {
                panic!("a generate request");
            };
            Arc::make_mut(request).rid = rid.map(str::to_owned);
        }

        /// What a pair's dispatch states of its request again for its
        /// decode's call, over what a turn left it.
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
                wire,
                tried: &[],
                ledger,
                claimed: false,
            }
        }

        /// A gRPC pair's decode is asked of the gateway's controller behind
        /// its prefill's answer, by the call's two halves. Under a spec that
        /// picks the decode behind its prefill the controller's answer
        /// comes under the prefill's lease alone, and the pair's decode
        /// stands chosen. The prefill's send is said, and the call goes out
        /// behind it on the one stream. The controller takes the call under
        /// a dispatched prefill alone: it issues the decode's side by it,
        /// and counts the request on the decode from the call on. So it
        /// heard the prefill's dispatch first. It knows one decode and
        /// names it again: the first decode stands through the second half
        /// and its send, to the pair's end.
        ///
        /// The controller's rows state no runtime. It would shed a frame
        /// that stated the retained plan's wire: the call's frame states
        /// none.
        ///
        /// A selection whose answer came late is the gateway's own, and a
        /// call that issued nothing leaves its decode as first decided:
        /// both are passed over, and the next pair asked.
        ///
        /// The encode stage of the same gateway names the controller too:
        /// its own cases ask it for an encode request's decode.
        #[tokio::test]
        async fn a_grpc_pairs_later_decode_is_asked_of_its_controller() {
            const PAIR: [&str; 2] = ["grpc://127.0.0.1:8411", "grpc://127.0.0.1:8412"];
            let (controller, _spec) = controller_picking_the_decode_later().await;
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(async {
                let _ = stopped.await;
            });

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
                // The controller's counts on the prefill and on the decode.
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

        /// An answer none of whose decodes takes the built request is given
        /// up. A controller's pair under a spec that picks the decode
        /// behind its prefill, its prefill's send said: the first half of
        /// the call is awaited, and the controller counts the request on
        /// the decode it issued by it. The dispatch here states a wire that
        /// forwards media references, which no decode of the pair takes.
        /// So the second half takes no decode: the controller's count on
        /// the decode is back at none, while its prefill stays booked. The
        /// first decision's decode stands at the gateway.
        #[tokio::test]
        async fn a_decode_calls_answer_that_takes_no_built_request_is_given_up() {
            const PAIR: [&str; 2] = ["grpc://127.0.0.1:8417", "grpc://127.0.0.1:8418"];
            let (controller, _spec) = controller_picking_the_decode_later().await;
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("the gateway scope is mounted");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(async {
                let _ = stopped.await;
            });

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
                let forwards_refs = WireConstraint {
                    requires_media_refs: true,
                    ..followed_wire(&app)
                };
                let ledger = AttemptLedger::default();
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
                        let request = request_again(&routing, &ledger, forwards_refs);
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

        /// A request that leaves inside the wait for its controller's
        /// answer leaves nothing behind. A controller's pair under a spec
        /// that picks the decode behind its prefill, its prefill's send
        /// said: the first half of the call is polled once, so its frame is
        /// out, and dropped before its answer is read, as a dispatch is
        /// dropped whose client went. The decode's guard, the prefill's
        /// load and the pair's two answers go with it. The controller's
        /// counts on the prefill and on the decode are back at none: it
        /// heard the pair's ends, and what its late answer issued was given
        /// back. The gateway's own counts on its two workers stand at none
        /// too.
        ///
        /// A selection whose answer came late is the gateway's own: its
        /// first half asks nothing and is ready at once. Such a pair is
        /// passed over, and the next pair asked.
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
            let served = controller.serve(async {
                let _ = stopped.await;
            });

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
                        // The client goes: the dispatch is dropped inside
                        // the wait, with all it holds.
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

        /// The id a gRPC pair's decode call states, under a controller and
        /// the gateway's default flags. The sticky override is off, so no
        /// key derives of a body's `rid`.
        ///
        /// - The pair stage's snapshot keeps the body's `rid` all the same,
        ///   and the decode's call states it, with no key: the id its
        ///   pair's ask stated. The regular stage of the same gateway keeps
        ///   none.
        /// - A pair's retry states none of an id so kept, as it stated none
        ///   before the keep. The gateway's own engine decides a retry, and
        ///   files each decision it keeps under the id it is stated: a
        ///   placement that states an id is filed under it, and the retry
        ///   is filed under none. The retry drops the id from its snapshot,
        ///   so its decode's call states none either.
        /// - Once the controller is gone the same engine decides a first
        ///   selection, and files it under the id its body states. Its
        ///   decode's call states that id too: one request has one id. That
        ///   pair's decode stands chosen, and its call goes the same road:
        ///   the first half asks nothing and is ready at once, and the
        ///   second half is the engine's own call, which keeps the first
        ///   decode.
        #[tokio::test]
        async fn a_grpc_pairs_decode_call_states_the_id_its_pairs_ask_stated() {
            const PAIR: [&str; 2] = ["grpc://127.0.0.1:8415", "grpc://127.0.0.1:8416"];
            const OWN_ID: &str = "conversation-1_t2";
            const KEPT: &str = "conversation-2_t1";
            const STATED: &str = "conversation-3_t1";
            const ALONE: &str = "conversation-4_t1";
            /// The id a decode's call states, and whether a key derives
            /// from it.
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
            let served = controller.serve(async {
                let _ = stopped.await;
            });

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

                // The keep, and what the decode's call states of it.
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
                // No single worker stands: the turn is refused behind its
                // snapshot's making.
                let refused = stage_of(&app).execute(&mut ctx).await;
                assert!(refused.is_err(), "the gateway follows a pair alone");
                let kept = ctx.state.routing_snapshot.take().expect("the snapshot");
                assert_eq!(kept.rid, None, "the regular stage keeps no id");

                // A placement that states an id is filed under it, and a
                // retry whose snapshot holds a kept id under none.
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

                // The controller is gone: the gateway's own engine decides.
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
    }

    /// Where the gateway started Grand Central, the regular stage's pick
    /// keeps the engine's placement for its load guards. The engine hears
    /// the dispatch where the first guard is made and the end where that
    /// guard is dropped. A batch's other guards and the selection's own drop
    /// tell it nothing more.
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

        // A selection no guard was made from gives its lease up.
        drop(regular_pick(&stage, model_id, None));
        assert_eq!(said()[3..], ["issued", "released Abandoned"]);
    }

    /// The stage asks its guards the handle a request's stream tells
    /// Grand Central its end through. Every sub-request of a batch takes
    /// the handle of the batch's one placement. A stream that holds it
    /// tells its end once, and one dropped before its end tells nothing. One
    /// let go at its reader's own stop tells the worker's 200 through the
    /// layer under its tracked layer. A selection the classic policies made
    /// asks no guard, and its stream is left as it is.
    #[tokio::test]
    async fn a_requests_stream_tells_the_engine_its_end_through_the_stages_guards() {
        use crate::routers::{
            common::placement::{tests::hearing_engine_on, RequestEnd},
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

        let (classic, _policies) = stage_and_policies(model_id, 2);
        let selection = WorkerSelection::Single {
            worker: regular_pick(&classic, model_id, None),
        };
        let guards = LoadGuards::new(&selection, None);
        assert!(!selection.tells_end());
        assert!(selection.end(Some(&guards)).is_empty());
        assert!(selection.end(None).is_empty());
        let mut unreported = nothing();
        unreported.report_through(RequestEnd::default());
        assert!(matches!(unreported, ProtoStream::Fanout(_)));

        let (stage, policies) = stage_and_policies(model_id, 2);
        let heard = hearing_engine_on(&policies);
        let said = || heard.lock().expect("the stage heard").clone();
        let placed = || WorkerSelection::Single {
            worker: regular_pick(&stage, model_id, None),
        };

        // A clean end of a batch's sub-request: the worker's 200, heard
        // once the guards are gone.
        let selection = placed();
        assert!(selection.tells_end());
        let guards = LoadGuards::scaled(&selection, None, 2);
        let mut stream = tracked(nothing(), &selection, &guards);
        assert!(stream.next().await.is_none());
        drop(guards);
        assert_eq!(said(), ["issued", "dispatched Single", "completed Ok 200"]);

        // A failure and the end behind it: told once, as the failure.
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
            ["issued", "dispatched Single", "completed ServerError 500"]
        );

        // A stream dropped before its end: nobody tells it.
        let selection = placed();
        let guards = LoadGuards::new(&selection, None);
        let (open, _server) = scripted_stream(vec![chunk(0, "a")], "0").await;
        let mut stream = tracked(open, &selection, &guards);
        assert!(matches!(stream.next().await, Some(Ok(_))));
        drop((stream, guards));
        assert_eq!(
            said()[6..],
            ["issued", "dispatched Single", "completed Cancelled"]
        );

        // A tracked stream let go at its reader's own stop: the layer
        // under the tracked one tells the worker's 200.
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

    /// The stage states the request's completion budget to Grand Central
    /// as the answer's limit. The regular selection reads it off the context
    /// requirements it is handed, a first attempt's and a retry's alike, and
    /// the pair selection off its demand as the request states it. What the
    /// pools' windows leave of the demand is not what is stated: here no
    /// worker names a window, so nothing of the demand is left to check. A
    /// request with no budget states none.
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
        let stage = round_robin_pd_stage(Arc::clone(&registry));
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

    /// The regular stage hands the engine the body's `rid` as the request
    /// states it. Under a document that reads the routing value from that
    /// id, the request is counted under the value on its worker and keeps
    /// that worker. A request that states no id has no value to count under.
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

    /// A pair's stage of a gateway that runs an engine keeps the body's
    /// `rid` where no sticky key derives from it: the pair stage and the
    /// encode stage alike. The decode's call behind the prefill then states
    /// that id, as the pair's placement stated it: one request has one id.
    /// A classic gateway keeps none at either stage, and its decode's call
    /// states none.
    #[tokio::test]
    async fn a_pairs_stage_keeps_the_bodys_id_for_the_engines_own_decode_call() {
        const ID: &str = "conversation-1_t2";
        /// One turn of a pair's stage in `mode` for a body that states
        /// [`ID`]: what the snapshot keeps of the id, and what the decode's
        /// call states of it.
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
                wire: grpc_wire(RuntimeType::Sglang),
                tried: &[],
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

    /// The gRPC transport must shed an all-overloaded model with the same
    /// distinct overload 503 the HTTP router uses. Its usual empty-pool answer
    /// is a 404, which would both misreport pressure as model absence and skip
    /// the retry path (404 is not retryable).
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
        let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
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

        // Recovery re-admits, and the failure response goes back to 404 for a
        // genuinely absent model.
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

    /// Workers serve the model but none is available: a 503 with the HTTP
    /// router's code, not the 404 that told clients the model was gone while
    /// its workers restarted.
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
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
            WorkerSelectionMode::Regular,
            None,
        );
        // Any status but Ready is unavailable to routing.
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
        // A model nobody serves stays a 404.
        assert_eq!(
            stage
                .selection_failure("no-such-model", &[WorkerType::Regular], None, TEXT)
                .status(),
            StatusCode::NOT_FOUND
        );
    }

    /// A disaggregated role whose only worker is down is the same 503, both
    /// through the per-role fallback and through the pair verdict; a role
    /// nobody serves beside a registered partner role is that 503 too, naming
    /// the role (the pair is incomplete), where it was the 404 of a model
    /// nobody serves.
    #[test]
    fn an_unavailable_decode_pool_answers_503_not_404() {
        use openai_protocol::worker::WorkerStatus;

        use crate::{policies::WorkerRole, routers::error::extract_error_code_from_response};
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
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

    /// The retained plan of a retry: one tokenized request carrying `ids`.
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

    /// The gRPC wire constraint of a `runtime` worker: no media refs, any pipeline.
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

    /// A retry context with a retained wire and no extra request constraints.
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
            },
            wire,
            constraint_decided_on: None,
            tokenizer: None,
            workers: None,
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

    /// Retry re-selection must never leave the retained plan's wire: the
    /// runtime AND transport filters both apply, or a retry could pick a
    /// worker the plan's proto flavor cannot be dispatched to.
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
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

    /// A retry stays on the workers that decide the request's constraint as
    /// the first attempt's did: the whole turn's grammar, decided on a worker
    /// that takes it, never reaches one that starts the grammar later or
    /// takes one only when asked, and a plan decided on such a worker never
    /// reaches the whole turn's.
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
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

        // The whole turn's worker failed: the retry takes the other one that takes it.
        ctx.constraint_decided_on = Some(decided_on(&workers[0]));
        ctx.tried.push(workers[0].base_url().to_string());
        for _ in 0..8 {
            stage
                .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                .await
                .unwrap();
            assert_eq!(selected(&ctx), "grpc://127.0.0.1:9333");
        }
        // Decided on the `always` worker that starts the grammar later.
        ctx.constraint_decided_on = Some(decided_on(&workers[2]));
        for _ in 0..8 {
            stage
                .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
                .await
                .unwrap();
            assert_eq!(selected(&ctx), "grpc://127.0.0.1:9332");
        }
        // Without a decision (no constraint was decided for the request), any worker.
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

    /// Capacity and the retained grammar decision are intersected on retry.
    /// Under PD, grammar compatibility constrains D alone; capacity constrains
    /// both pools. A large incompatible D cannot replace a failed eligible D.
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
            let stage = WorkerSelectionStage::new(
                registry,
                Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
                mode,
                None,
            );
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

    /// The request has been dropped on retry; its longest batched input,
    /// rather than the first prompt's affinity tokens, must still constrain
    /// regular selection and both PD pools.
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
            let stage = WorkerSelectionStage::new(
                registry,
                Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
                mode,
                None,
            );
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
            // Excluding the large worker after an engine answer must not
            // turn this same input into a permanent context-length error.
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

    /// A keyed request's retry re-selects away from the engine its failed
    /// attempt used while another worker on the retained wire is left; with
    /// every engine tried the pool is used whole again.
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
            Arc::new(PolicyRegistry::new(PolicyConfig::ConsistentHashing)),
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

    /// A PD retry re-selects away from the prefill engine its failed attempt
    /// used: the cache-aware policy recorded the prompt on it during that
    /// attempt and would re-select it, so only the tried set moves the
    /// retry; with every prefill tried the pool is used whole again.
    #[tokio::test]
    async fn reselect_pd_skips_the_prefill_engines_the_failed_attempts_used() {
        let model_id = "tried-pd-prefill-model";
        let worker_registry = Arc::new(WorkerRegistry::new());
        let mut prefills = Vec::new();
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
            worker_registry.register(Arc::clone(&worker)).unwrap();
            if worker_type == WorkerType::Prefill {
                prefills.push(worker);
            }
        }
        // The file's cache-aware defaults: the relative gate alone (the
        // `CacheAwareConfig::default` margin is 0) would spill the second
        // pick off the owner, which still holds its first attempt's slot.
        let cache_policy = Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 0,
            max_tree_size: 4096,
            ..Default::default()
        }));
        cache_policy.init_workers(&prefills);
        let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        policy_registry.set_prefill_policy(cache_policy);
        let stage = WorkerSelectionStage::new(
            worker_registry,
            policy_registry,
            WorkerSelectionMode::PrefillDecode,
            None,
        );
        let mut ctx = dispatch_ctx(model_id, grpc_wire(RuntimeType::Vllm));
        // A prompt long enough for the token tree to record (a handful of
        // tokens never reaches it).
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

        // With every prefill tried the pool is used whole again: the retry
        // is placed, and no worker is refused for having been tried.
        ctx.tried.push(third.base_url().to_string());
        stage
            .reselect(&mut ctx, &plan)
            .await
            .expect("a pool whose every prefill was tried takes the retry");
    }

    /// The decode side honors the tried set the same way: a routing key pins
    /// the decode pick to one engine, and the retry leaves it while another
    /// decode is left; with every decode tried the pool is used whole again.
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
            Arc::new(PolicyRegistry::new(PolicyConfig::ConsistentHashing)),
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
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

    /// A drained pinned pool must shed (503), not answer 404 just because
    /// another runtime still serves the model: 404 is non-retryable and would
    /// end the retry loop on a lie.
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
        // Under shedding; the steering default would route the retry to the
        // vetoed worker instead, which is the other test's subject.
        worker_registry.set_overload_shed(true);

        let stage = WorkerSelectionStage::new(
            worker_registry,
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

    /// The namespace lives on the routing snapshot so a retry re-selects in
    /// the same cache partition: the retained snapshot, not a re-derivation
    /// from a request that may already be released, decides the key.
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
        let stage = WorkerSelectionStage::new(
            worker_registry,
            Arc::new(PolicyRegistry::new(PolicyConfig::cache_aware(
                0.5, 32, 1.1, 0, 4096,
            ))),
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

        // The prompt's ids route from the retained plan, not from a copy of
        // their own. Worker 1 is busier, so tenant A's first selection lands
        // on worker 2.
        let plan = retained_plan(&prompt);
        workers[0].increment_load();
        let mut ctx = dispatch_ctx(model_id, wire);
        ctx.routing.cache_namespace = namespace("tenant-a");
        stage.reselect(&mut ctx, &plan).await.unwrap();
        assert_eq!(selected(&ctx), "grpc://127.0.0.1:9402");

        // A retry from the retained snapshot stays in tenant A's partition
        // even once worker 2 is the busier one...
        workers[1].increment_load();
        workers[1].increment_load();
        stage.reselect(&mut ctx, &plan).await.unwrap();
        assert_eq!(selected(&ctx), "grpc://127.0.0.1:9402");

        // ...while a retained snapshot for tenant B misses and takes the
        // least-loaded worker 1.
        let mut other = dispatch_ctx(model_id, wire);
        other.routing.cache_namespace = namespace("tenant-b");
        stage.reselect(&mut other, &plan).await.unwrap();
        assert_eq!(selected(&other), "grpc://127.0.0.1:9401");
    }

    /// A late stream failure cannot replay raw media after the EC handoff.
    #[tokio::test]
    async fn vllm_epd_retries_do_not_replay_the_pre_encode_plan() {
        use smg_grpc_client::vllm_proto as vllm;
        for refs in [true, false] {
            for batch in [true, false] {
                let stage = WorkerSelectionStage::new(
                    Arc::new(WorkerRegistry::new()),
                    Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

    /// A registry of the workers `fleet` names by port, role and EC connector,
    /// each fit for an EPD set of `model`.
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

    /// The registry Grand Central places for, with the engine started over
    /// the document that `config`'s routing settings mean.
    fn engine_policies(config: &crate::config::RouterConfig) -> PolicyRegistry {
        use smg_grand_central::document::AppliedSpec;

        use crate::{
            config::types::RoutingKeyOverrideConfig, routers::common::placement::tests::engine_on,
        };

        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        let document = config.policy_document().expect("the settings' document");
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        engine_on(&policies, spec);
        policies
    }

    /// What a request of `images` images states for the engine alone.
    fn pictured(images: u16) -> EncodeStated {
        let mut stated = EncodeStated::default();
        stated.media.images = images;
        stated
    }

    /// A gateway of many routers mounts this stage in every mode, and its
    /// routing settings plan an encode side in each, with one exception. A
    /// pair mode whose main policy has no document plans its pair alone,
    /// and answers a request that carries items as a model with no encode
    /// plan. A regular configuration names no side, so each side of its
    /// pair takes the main policy, the manual one too. Started in the
    /// regular or in the prefill-decode mode with Grand Central on, it
    /// places a request that carries items as a gateway in the encode mode
    /// does: the pair's prefill, and each item on the encoder that pairs
    /// with it. A request with no item is placed as its pair alone. The
    /// stage refused such a request by name while no gateway handed the
    /// engine its three lists. Under the manual policy in the regular mode
    /// it was refused as a model with no plan, pair or encode, while the
    /// settings planned that gateway's single requests alone. Under the
    /// sticky routing-key override the settings keep the plan of three
    /// sides, so round robin's rows run again with the override on.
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
        // Each policy in each mode, and round robin again under the sticky
        // routing-key override: the settings keep the plan of three sides
        // there, and the manual policy takes no rule of the override.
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
            // A request with no item: its pair alone, and no encoder.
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

    /// Two capable encoders of the pair's runtime, one on the prefill's EC
    /// connector and one on another: under a rotating encode policy both
    /// items of a request land on the pairing encoder (the pool is narrowed
    /// before the policy); without the narrowing the rotation would hand the
    /// second item to the other encoder. Grand Central narrows alike.
    #[test]
    fn the_encode_assignment_is_narrowed_to_encoders_that_pair_with_the_prefill() {
        for engine in [false, true] {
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

    /// Where the gateway started Grand Central, the encode stage's
    /// selection asks no classic policy. A request that carries an item is
    /// placed by the engine's one call, through the stage's admission: its
    /// pair, and the item's encoder. A request with no item is placed on
    /// the engine's pair and on no encoder. The registry made for the
    /// engine counts no classic policy made or asked behind either. With no
    /// engine the stage places the item by its encode policy, as it did.
    #[tokio::test]
    async fn the_engine_places_an_encode_requests_pair_and_each_items_encoder() {
        /// The encode policy behind a count of the items it is asked to
        /// place. The stage reads a policy's type to choose what it hands
        /// it, so the wrapper answers with the type of the policy inside.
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

        let model = "epd-engine";
        let stage_over = |policies: PolicyRegistry| {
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
        };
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
        let item = [vec![1]];

        // The engine places: the pair, and the item's encoder.
        let stage = stage_over(epd_policies(Some(PolicyConfig::RoundRobin), true, false));
        let ((encoders, prefill, decode, _), _ahead) = stage
            .admit_encode_prefill_decode_workers(
                model,
                PlacementInputs::default,
                None,
                &item,
                demand(true),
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
        // The generation keeps the three rules' word of its two lists under
        // the request's partition demand, and under no other.
        let generation = stage.worker_registry.get_routing_snapshot(model);
        let kept = |demand: usize| format!("{:?}", generation.encode_rule(demand));
        let asked = "Some(RuleCell { prefills: Some(None), decodes: Some(None) })";
        assert_eq!(kept(CachePartitionDemand::default().number()), asked);
        assert_eq!(kept(3), "Some(RuleCell { prefills: None, decodes: None })");
        // A number past the four has no cell, and lends none.
        assert_eq!(kept(4), "None");

        // The engine places: no item is the engine's pair and no encoder.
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
            ("grpc://127.0.0.1:8931", "grpc://127.0.0.1:8932")
        );
        assert_eq!(stage.policy_registry.classic_made_or_asked(), 0);

        // No engine: the item is placed by the stage's encode policy.
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let counted = Arc::new(Counted {
            inner: PolicyFactory::create_from_config(&PolicyConfig::RoundRobin),
            asked: AtomicUsize::new(0),
        });
        policies.set_encode_policy(Arc::clone(&counted) as Arc<dyn LoadBalancingPolicy>);
        let stage = stage_over(policies);
        let (encoders, ..) = stage
            .select_encode_prefill_decode_workers(
                model,
                PlacementInputs::default(),
                &item,
                demand(true),
                None,
            )
            .unwrap_or_else(|_| panic!("the EPD set is selected"));
        assert_eq!(encoders.len(), 1);
        assert_eq!(encoders[0].worker.url(), "grpc://127.0.0.1:8930");
        assert_eq!(counted.asked.load(Ordering::Relaxed), 1);
    }

    /// A policy spec written by hand may bind a model to a pair plan while
    /// an encode pool registers for it. The engine declines that model's
    /// request with media under `binding`, and the request is refused as a
    /// pair with no pair plan is, on a fleet whose every worker is open: a
    /// 501 under the cause's one code, in the words of the encode plan,
    /// which the retry layer does not repeat and which carries no retry
    /// hint. A model with no worker on a side of its pair is answered for
    /// that ahead of the engine, as under classic. Reported, the 501
    /// is marked and its line is written once, at WARN. The engine issued
    /// no lease, and no classic policy was made or asked. A classic
    /// selection has no like case: it reads no spec.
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
        // The code by its letters, as a client reads it.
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
        // The stage's entry point reports it: under the case's own
        // allowance here.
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

    /// The registry of a gateway whose engine refuses each decision that
    /// ranks an encoder: its policy spec's encode side ranks its encoders
    /// by a scorer of a host's own build, which panics where it is asked.
    /// The pair's two sides are the stock presets'.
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

        /// A scorer of a host's own build: it panics where it is asked.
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

    /// A decision the engine refuses for a request's encoders is the 500 a
    /// pair's is, on a fleet whose every worker is open: no retry hint, and
    /// the retry layer does not replay it. Under a policy spec whose encode
    /// side ranks its encoders by a scorer that panics, the engine refuses
    /// the decision of a request with media, and places the pair of a
    /// request with none. So the stage's classic lines are asked nothing:
    /// they would ask the engine for that pair alone, let it go, and answer
    /// that no worker is available. The verdict is the refused decision's
    /// own, for no side, and its words name the request's model. No classic
    /// policy is made or asked. A classic selection has no like case: it
    /// has no engine to refuse.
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
        // The verdict as the placement types it: the refused decision's
        // own, and no side's.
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
        // The client's words name the request's model.
        let body = axum::body::to_bytes(refusal.into_body(), usize::MAX)
            .await
            .expect("the body is in memory");
        let body: serde_json::Value = serde_json::from_slice(&body).expect("a JSON error envelope");
        assert_eq!(
            body["error"]["message"],
            "Grand Central made no decision for model 'epd-refused'. The fault is the gateway's own."
        );

        // The fault is the encode side's alone: the engine places the pair
        // of a request with no media.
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

    /// A request the engine places nobody for is placed by nobody. Under a
    /// policy spec whose encode side keeps no encoder, over a fleet whose
    /// every worker is ready, the engine sheds a request with media. The
    /// stage's classic lines then name no gap, as the fleet has none, and
    /// assign no encoder: the request is refused as one no worker is
    /// available for, with the classic retry hint, and no classic policy is
    /// made or asked. A request with no media is placed on the engine's
    /// pair all the same.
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

        /// A filter of a host's own build: it keeps no worker.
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

    /// A decode that states no runtime takes no request that carries an
    /// item, whichever places it. The classic lines hold each worker of the
    /// pair to the runtime of an available encoder that can serve
    /// (`WorkerSelectionStage::encode_selection_over`, its `eligible`), and
    /// the pair index pairs a prefill with a decode that states none. The
    /// fleet holds an encoder and a prefill of one runtime, a pair of
    /// another runtime that no encoder serves, and one decode that states
    /// no runtime. A request with an item is refused there 503
    /// `ec_incompatible_pair` under both. With one more decode, of the
    /// encoder's runtime, both place the request on that one at every
    /// call. Grand Central is stated the route's first rule for it
    /// ([`states_runtime`]): its encode pass alone takes the decode that
    /// states none.
    #[tokio::test]
    async fn a_decode_that_states_no_runtime_takes_no_item_request_under_both() {
        let model = "epd-unstated";
        let url = |at: usize| format!("grpc://127.0.0.1:{}", 9000 + at);
        // An encoder and a prefill of one runtime, a pair of another, then
        // the decodes.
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
        for engine in [false, true] {
            let stage = |decodes: &[RuntimeType]| {
                WorkerSelectionStage::new(
                    fleet(decodes),
                    Arc::new(epd_policies(None, engine, false)),
                    WorkerSelectionMode::EncodePrefillDecode,
                    None,
                )
            };
            // The one decode states no runtime.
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
            // One more decode, of the encoder's runtime: the request's.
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

    /// A fleet of `model` for a request that carries an item and names its
    /// worker. Each worker is stated by its role, its runtime, its EC
    /// connector and whether it takes images, and stands at the port that
    /// many past `port`, in this order.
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

    /// The policies of an encode gateway whose prefill side runs `prefill`
    /// and whose decode side runs `decode`: the classic ones, or under
    /// `engine` the registry Grand Central places for, with the engine
    /// started over the document those settings mean.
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

    /// The headers of a request that names the worker at `number`.
    fn naming(number: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-target-worker", number.parse().unwrap());
        headers
    }

    /// One image, placed as an item, for a decode that is held to images or
    /// to none.
    fn one_image(decode_vision: bool) -> EpdDemands {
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

    /// A request that carries an item and names its worker goes to the pair
    /// its number reaches, whichever places it. Both sides of the pair run
    /// consistent hashing, and the stage hands the engine the request's
    /// headers with its item. The number reaches the prefill at that place
    /// of its pool, and the decode at that place among its partners.
    ///
    /// The fleet is one where the two counts agree. The engine asks the
    /// route's rules of each worker it counts ([`states_runtime`],
    /// [`prepared_decode_is_served`]), and the classic lines count among
    /// the workers an available encoder serves.
    #[test]
    fn an_item_request_that_names_its_worker_goes_to_that_pair_under_both() {
        let model = "epd-named";
        let ring = PolicyConfig::ConsistentHashing;
        let (vllm, cpu) = (RuntimeType::Vllm, "ECCPUConnector");
        for engine in [false, true] {
            let stage = |port: u16, workers: &[(WorkerType, RuntimeType, &str, bool)]| {
                WorkerSelectionStage::new(
                    named_fleet(model, port, workers),
                    Arc::new(pair_side_policies(engine, &ring, &ring)),
                    WorkerSelectionMode::EncodePrefillDecode,
                    None,
                )
            };
            // Two prefills and two decodes, each a partner of each.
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

    /// The encode mode under the sticky routing-key override, with Grand
    /// Central on. The stage hands the engine a request's headers with its
    /// item, and the rule the routing settings write pins the pair by the
    /// request's key: a key's requests keep one prefill and one decode, and
    /// another key takes a pair of its own. Both sides run round robin,
    /// which moves on between two requests it places. The classic sticky
    /// map pins each role of the pair so and no encoder
    /// (`PolicyRegistry::select_worker_for_model`). No classic policy is
    /// made or asked.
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

    /// The route's first rule holds for a request that carries an item and
    /// names its worker ([`states_runtime`]). Where the one decode states no
    /// runtime, the request takes nobody under either, and is refused: 503
    /// `no_available_workers`. With the rule left out for such a request
    /// the engine would place the request on that decode. Whether the
    /// engine's count or its send refuses the decode is the crate's own to
    /// hold, and its cases do.
    #[tokio::test]
    async fn a_named_item_request_takes_no_decode_that_states_no_runtime_under_both() {
        let model = "epd-named-unstated";
        let ring = PolicyConfig::ConsistentHashing;
        let (vllm, cpu) = (RuntimeType::Vllm, "ECCPUConnector");
        let headers = naming("0");
        for engine in [false, true] {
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

    /// Two fleets on which the classic lines place a request that carries
    /// an item and names its worker, and Grand Central's first ask places
    /// nobody. Both sides of the pair run consistent hashing. That ask
    /// counts the number among the workers the route's rules take
    /// ([`states_runtime`], [`prepared_decode_is_served`]), and the classic
    /// lines among the workers an available encoder serves.
    ///
    /// - The first prefill is on a connector no encoder is on. The classic
    ///   number passes it over. The engine's reaches it, and its encode
    ///   pass takes no prefill there.
    /// - The first decode takes no images, for a request that holds its
    ///   decode to them. The classic number passes it over. The engine's
    ///   reaches it, and its encode pass refuses it.
    ///
    /// Each request names the worker at 0, and any number is counted so.
    /// Behind each miss the classic lines name no gap, and the stage asks
    /// the engine once more with their filter as the request's rule
    /// ([`WorkerSelectionStage::encode_selection_over`]). The number is
    /// then counted as those lines count it, and the engine places their
    /// pair. The same request with no number is placed by the engine on
    /// the classic lines' pair on each fleet: the miss is the count's.
    ///
    /// Where the decode's side alone runs consistent hashing the engine's
    /// first ask counts the decode's number as the classic lines do
    /// (`a_named_item_request_goes_to_the_decode_at_its_number_behind_a_prefill_that_takes_turns`).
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
        // What sets the two counts apart, the fleet, whether the decode is
        // held to images, and where the classic lines' prefill and decode
        // stand.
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
            // The classic lines, and then the engine behind its miss.
            for engine in [false, true] {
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
            // With no number the engine places the request on that pair.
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

    /// A request that carries an item and names its worker goes to the
    /// decode at its number where the decode's side alone runs consistent
    /// hashing, whichever places it. The prefill's side takes turns, and
    /// the number counts the decodes the request can go to behind that
    /// prefill. Grand Central counts it at its first ask, among the decodes
    /// the route's rules take ([`states_runtime`],
    /// [`prepared_decode_is_served`]) and its encode pass admits. The
    /// classic lines count among the open partners their filter takes.
    ///
    /// Each fleet holds one encoder, two prefills and three decodes.
    ///
    /// - The first decode takes no images. A request that holds its decode
    ///   to no images counts all three decodes, and one that holds it to
    ///   images passes over the first. So does one whose image is forwarded
    ///   as a reference: it prefers a decode that takes images.
    /// - The first decode is not ready: each number passes over it.
    /// - The first decode states no runtime, so the route's first rule
    ///   refuses it: each number passes over it.
    ///
    /// A number past the decodes it counts, and a text that is no number,
    /// reach nobody under either: 503 `no_available_workers`.
    #[tokio::test]
    async fn a_named_item_request_goes_to_the_decode_at_its_number_behind_a_prefill_that_takes_turns(
    ) {
        /// What `stage` answers each number of a request that asks `asks`:
        /// the decode of `counted` at that number, behind each of the two
        /// prefills in turn, and nobody past them.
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

        /// The decodes of `stage`'s pool in the order a number counts in,
        /// less the one at `passed` where the numbers pass over it.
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
        // What a fleet's first decode states, whether it is not ready, what
        // the request asks, and whether its numbers pass over that decode.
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
            for engine in [false, true] {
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

        // An image forwarded as a reference, over encoders that take
        // references: the first decode takes no images.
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
        for engine in [false, true] {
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

    /// The two counts set a request apart the other way too, and can send
    /// it to two prefills. The first of three prefills is on a connector no
    /// encoder is on, and the prefill's side alone runs consistent hashing.
    /// The classic lines count the two prefills an encoder serves, and the
    /// engine counts all three.
    ///
    /// - The request names the worker at 1. The classic number reaches the
    ///   third prefill and the engine's the second: both place the request,
    ///   on two prefills.
    /// - It names the worker at 2. The classic number reaches nobody, and
    ///   the request is refused: 503 `no_available_workers`. The engine's
    ///   reaches the third prefill, and the request is placed there.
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
        // The prefill a number reaches under one of the two.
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

    /// A pair whose encoders hand a prepared input on takes its items by
    /// Grand Central as the classic lines place them ([`encode_offer`]):
    /// one item, and two, on the fleet's one encoder.
    ///
    /// Where the engine places nobody for two items, the request reads
    /// what one item reads there, and no refusal of its own. The encoder
    /// is put over its overload thresholds, with no shed option, beside a
    /// healthy encoder of another runtime that serves no pair. The classic
    /// lines use the first, and the engine steers no item past an open
    /// encoder: either request reads the 503 `no_available_workers`. The
    /// stage's classic lines asked the engine for the pair alone and let
    /// that pair go, which the engine hears as a release of both sides,
    /// and no classic policy is made or asked. A request with no item is
    /// placed on the engine's pair.
    #[tokio::test]
    async fn items_the_engine_places_nobody_for_read_one_503_whatever_their_count() {
        use crate::{
            config::types::RoutingKeyOverrideConfig,
            routers::common::placement::tests::hearing_encode_on,
        };

        let model = "epd-overload-model";
        // The fixture's second encoder leaves.
        let (registry, classic, listed) = prepared_epd_overload_fixture(false);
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

        // Both arms place one item and two on the pair, with its encoder.
        for arm in [&classic, &stage] {
            placed(arm, one);
            placed(arm, two);
        }

        // The encoder goes over its thresholds, beside a healthy encoder of
        // another runtime that serves no pair of the model. The classic
        // lines use the first still. The engine lifts the overload veto
        // only where it left no encoder open: it places nobody, and the
        // pair it placed alone is let go.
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

        // No item: the engine's pair, and no encoder.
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

    /// A prepared-input worker of `model` at `port`, on the side `role`,
    /// that states `capability` and, where `limit` holds one, that limit of
    /// running requests. With no capability it states none.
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

    /// The sample capability of a prepared-input worker on the side `role`,
    /// as the label's own text reads.
    fn sample_capability(role: WorkerType) -> serde_json::Value {
        use crate::routers::grpc::common::stages::encode::test_capability;

        serde_json::to_value(test_capability(role, 2)).expect("the capability as JSON")
    }

    /// Under a prepared input the class Grand Central reads of an encoder
    /// and a prefill is the classic rule's own answer, worker by worker: an
    /// encoder hands to a prefill exactly where the classic lines find the
    /// encoder to serve it ([`prepared_input::compatible`]). Each side of
    /// the fleet states the sample capability, the sample with one word
    /// turned, and no capability at all. A word of the contract turned
    /// alike on both sides is one contract again. A word the rule does not
    /// read parts no contract.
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
        // The sample and the two words the rule does not read, on each
        // side: nine. The four words of the contract, each turned alike on
        // both sides: four.
        assert_eq!(handed, 9 + 4);
        assert!(columns.facts.iter().any(|of| of.references));
    }

    /// Two contracts that differ in one word differ in their text, and so
    /// do two whose words run into each other differently. The same words
    /// are the same text. Each text is the contract of an encoder that
    /// states the four words ([`prepared_contract`]).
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
        // A word's end is not the next word's start.
        assert_ne!(text(["ab", "c", "", ""]), text(["a", "bc", "", ""]));
        assert_ne!(text(["1:a;", "", "", ""]), text(["", "1:a;", "", ""]));
        assert_ne!(text(["a", "", "", ""]), text(["a;0:", "", "", ""]));
    }

    /// The encoders the items of the keys `items` are placed on, in the
    /// assignments' order, over a prepared-input fleet of encoders, one
    /// prefill and one decode, by the classic encode policy `encode` or by
    /// Grand Central under the document that policy means, each from a
    /// registry of its own. `held` says how many requests each encoder
    /// holds, and `limits` the limit of running requests each states, by
    /// its place.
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

    /// One item of a pair that takes a prepared input goes to the encoder
    /// the classic lines take for it, under consistent hashing: the ring's
    /// walk under the load bound. The fleets hold each rule of the bound:
    /// every encoder idle, one busy among idle ones, the ceiling's two
    /// edges, an encoder at its own limit, and none under its cap, with
    /// unequal and with equal counts. Sixteen keys stand all over the ring.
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
        // The fleets hold something. Idle encoders share the keys. A busy
        // one among idle ones takes none, and neither does one at the
        // ceiling or at its own limit. With none under its cap the one
        // under its limit takes every key, and encoders that are all at
        // their limit share the keys by each key's place.
        let sharing = |taken: &[usize; 4]| taken.iter().filter(|&&keys| keys > 0).count();
        assert!(sharing(&taken[0]) > 2, "{:?}", taken[0]);
        assert_eq!(taken[1][2], 0);
        assert!(taken[2][0] > 0 && taken[3][0] == 0, "{taken:?}");
        assert_eq!(taken[4][0], 0);
        assert_eq!(taken[6], [16, 0, 0, 0]);
        assert!(sharing(&taken[7]) > 2, "{:?}", taken[7]);
    }

    /// A decode that no encoder serves takes no request with an item of a
    /// pair that takes a prepared input, under the classic lines and under
    /// Grand Central alike. The fleet's first decode states another model
    /// revision than its encoder, and the pair index pairs it with the
    /// prefill all the same. Under round robin every request takes the
    /// second decode. A request with no item takes either.
    #[test]
    fn a_decode_no_encoder_serves_takes_no_item_of_a_prepared_input_pair() {
        let model = "epd-prepared-decodes";
        let url = |port: u16| format!("grpc://127.0.0.1:{port}");
        for engine in [false, true] {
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

    /// Several items of a pair that takes a prepared input go to the
    /// encoders the classic lines take for them, chunk by chunk
    /// ([`assign_prepared_encode_workers`]), under consistent hashing. The
    /// fleets hold each rule of the spread: every encoder light, light
    /// encoders that hold a request, two light encoders, one at its own
    /// limit, one light encoder, and none. A request carries two items to
    /// five, from eight places of the keys.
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
        // The fleets hold something: answers of one encoder, and of two,
        // three and four chunks.
        assert!(answers[1..].iter().all(|&count| count > 0), "{answers:?}");
    }

    /// The engine cuts a request's items into chunks as the classic lines
    /// cut them ([`chunk_anchor_indices`]), for every count of items to
    /// sixteen and of idle encoders to that count. A chunk's encoder goes
    /// by the chunk's first item, so the two arms name the same encoders
    /// in the same order where their cuts agree.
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

    /// A model with pairs of two handoffs: one whose encoders push, and one
    /// whose encoders hand a prepared input on. A request of one item and
    /// one of several reach both pairs, under the classic lines and under
    /// Grand Central alike: the engine's encode pass spreads the items of
    /// a prepared input over its encoders.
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

    /// With no shed option the classic lines may use an encoder over its
    /// overload thresholds, where no encoder under them serves a pair they
    /// can place. Under the document a gateway's settings mean, Grand
    /// Central's encode pass lifts the overload veto only where it left no
    /// encoder open. Here the healthy encoder is open, so it steers no item
    /// to the other. The healthy encoder is on one connector, the encoder
    /// over its thresholds on another, and the one ready prefill consumes
    /// the second.
    ///
    /// - The classic lines place the request on that prefill, with the
    ///   encoder over its thresholds. The engine's is refused: 503
    ///   `no_available_workers`.
    /// - With a second prefill on the healthy encoder's connector, which
    ///   the liveness tracker holds back, both place the request, on two
    ///   pairs. The classic lines keep the ready prefill and the encoder
    ///   over its thresholds. The engine takes the stalled prefill with the
    ///   healthy encoder.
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
        // The encoder and the prefill the request is placed on.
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

    /// A registry of the workers `fleet` names for a request whose
    /// references carry per-item hints: each by its port, its role, its EC
    /// connector, the pairing protocol it states and one word. The word is
    /// an encoder's that it applies hints and a decode's that it takes
    /// images; a prefill's is not read. Every encoder takes references.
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

    /// References that carry per-item hints go to an encoder that applies
    /// them, whichever places the request. Both encoders of the fleet take
    /// references and hand to its one prefill, and the second alone applies
    /// hints. A fleet stands so where an encoder registers behind a
    /// request's preparation, which forwards hints only to workers that all
    /// apply them.
    ///
    /// - The classic lines hold the request to the encoders that apply
    ///   hints. For such a request the stage states to Grand Central that
    ///   every other encoder hands to nobody ([`media_ref_encode_offer`]).
    ///   Each of four requests is placed on the second encoder.
    /// - A request of the same key whose reference carries no hints goes to
    ///   the first encoder, where its key falls: the hints alone move it.
    /// - Where neither encoder applies hints, the request is refused for
    ///   its hints. The engine places nobody, and the classic lines name
    ///   the gap.
    #[test]
    fn hinted_references_go_to_an_encoder_that_applies_hints_under_both() {
        let url = |port: u16| format!("grpc://127.0.0.1:{port}");
        let (cpu, one) = ("ECCPUConnector", "one");
        for engine in [false, true] {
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
            // The encoder a request is placed on, with hints or with none.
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

    /// A fleet of one encoder and two pairs, for a request with an image
    /// whose decode must take images. The encoder hands to both prefills.
    /// The first prefill pairs with the first decode alone, which takes no
    /// images. The second pair takes images, and its prefill stands under
    /// a liveness doubt.
    ///
    /// With `other_runtime` the second decode stands under that doubt too,
    /// and the fleet holds an idle decode of another runtime that takes
    /// images. No encoder is of that runtime, and its encode handoff is no
    /// prepared input: the route's rules take that decode
    /// ([`states_runtime`], [`prepared_decode_is_served`]).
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

    /// The stage of either arm over that fleet ([`doubted_pair_fleet`]).
    fn doubted_pair_stage(model: &str, engine: bool, other_runtime: bool) -> WorkerSelectionStage {
        WorkerSelectionStage::new(
            doubted_pair_fleet(model, other_runtime),
            Arc::new(epd_policies(None, engine, true)),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        )
    }

    /// One image the gateway processed, for a decode that must take images.
    fn image_for_a_seeing_decode() -> EpdDemands {
        EpdDemands {
            image_fanout: false,
            ..one_image(true)
        }
    }

    /// A fleet of two runtimes places a request with an image as the
    /// classic lines place it ([`doubted_pair_stage`]). Those lines leave
    /// out the decode that takes no images and the decode no encoder
    /// serves. No pair stands among the rest, so they cross the liveness
    /// doubt: the second pair, with the encoder. Grand Central's first
    /// ask, under the route's rules, judges the idle decode beside the
    /// rest and places nobody. The classic lines name no gap there, so the
    /// stage asks once more with their own filter as the request's rule,
    /// and the engine places the same three.
    #[test]
    fn a_fleet_of_two_runtimes_places_an_image_on_the_doubted_pair_under_both() {
        let url = |port: u16| format!("grpc://127.0.0.1:{port}");
        let model = "epd-two-runtimes";
        for engine in [false, true] {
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

    /// Where the second pair's decode stands and its prefill is doubted,
    /// the request is refused for the decode side, whichever places it
    /// ([`doubted_pair_stage`], one runtime). The decode that takes images
    /// stands, so no doubt is crossed, and its prefill cannot take the
    /// request. Both arms answer one status and one code.
    #[tokio::test]
    async fn a_standing_decode_behind_a_doubted_prefill_refuses_an_image_under_both() {
        let model = "epd-doubted-prefill";
        let mut answers = Vec::new();
        for engine in [false, true] {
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

    /// A decision the engine refuses at its second ask is the 500 it is at
    /// the first ([`doubted_pair_fleet`], two runtimes). The engine's
    /// policy spec ranks the encoders by a scorer that panics
    /// ([`policies_refusing_at_the_encoders`]). Its first ask sheds at the
    /// pair, where the idle decode keeps it from crossing the doubt, and
    /// ranks no encoder. The classic lines name no gap. The second ask,
    /// under their filter, places the pair and ranks the encoder, and the
    /// engine refuses that decision. The pair alone is no encode request:
    /// asked behind a failure that was dropped it is placed and let go, and
    /// the request reads a 503 that invites a retry.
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

    /// An encoder that applies no hints serves no pair of a request whose
    /// references carry some, whichever places the request. The fleet is
    /// two sets, each an encoder, a prefill on its connector and a decode
    /// that pairs with that prefill alone. The first set's encoder applies
    /// hints and its decode takes no images. The second set's encoder
    /// applies none and its decode takes images.
    ///
    /// - A request that forwards an image with hints is placed on the
    ///   first set. The second set is no pair an encoder serves, so its
    ///   decode is no decode to prefer: the classic lines count no encoder
    ///   that applies no hints, and Grand Central is stated that such an
    ///   encoder hands to nobody.
    /// - The same request with no hints is placed on the second set: both
    ///   prefer the decode that takes images where an encoder serves its
    ///   pair.
    ///
    /// Each is so for a request that is an image fan-out too. Every
    /// request here carries two images: a fan-out's are placed one by one,
    /// each on its set's one encoder, and any other request's under one
    /// key.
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
        for engine in [false, true] {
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

    /// The two counts of a named worker differ over an encoder that
    /// applies no hints too, for a request whose references carry some.
    /// The first of three prefills is on a connector whose one encoder
    /// applies none, and pairs with a decode of its own. The prefill's side
    /// alone runs consistent hashing. The classic lines count the two
    /// prefills an encoder serves for the request. The engine's first ask
    /// counts all three: its count asks the route's rules, which read
    /// no encoder's hints ([`states_runtime`],
    /// [`prepared_decode_is_served`]).
    ///
    /// - The request names the worker at 2. The classic number reaches
    ///   nobody, and the request is refused: 503 `no_available_workers`.
    ///   The engine's reaches the third prefill, and the request is placed
    ///   there, on the encoder that applies hints.
    /// - It names the worker at 0. The classic number reaches the second
    ///   prefill, and the request is placed there. The engine's first
    ///   count reaches the first prefill, which no encoder serves for the
    ///   request, and places nobody. The stage then asks once more with
    ///   the classic lines' filter as the request's rule: the number
    ///   reaches the second prefill, and the request is placed there too.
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
        // Under each: a number, and the port of the prefill it reaches,
        // if any.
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

    /// A decode that states no runtime is counted among no decodes that
    /// take images, whichever places the request. A request that forwards
    /// an image prefers a decode that takes images where a pair an encoder
    /// serves holds one, and goes to one that takes none where no such pair
    /// does. The fleet's decode of the encoder's runtime runs with no
    /// vision encoder, and its other decode states no runtime. The classic
    /// lines count that one in no pair an encoder serves, so they prefer
    /// nobody and place the request on the first. Grand Central is stated
    /// that the second takes no images ([`stated_facts`]), and places the
    /// request on the first too, at every call. Stated to take them, as a
    /// decode of another stated runtime is, that decode would be the one
    /// the encode pass holds the request to, and the route refuses it.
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
        for engine in [false, true] {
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

    /// An encode request with an item whose one prefill stands at its
    /// admission limit waits for the slot, and is placed when the slot
    /// frees: its pair, and the item's encoder. So under both. Grand
    /// Central's placement answers the prefills' limit as a pair's does, so
    /// the admission queues the request and asks again.
    #[tokio::test]
    async fn an_item_waits_for_its_prefills_slot_under_both() {
        let model = "epd-waits";
        let url = |port: u16| format!("grpc://127.0.0.1:{port}");
        for engine in [false, true] {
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

    /// The stage states an encode request's media to Grand Central by
    /// count, off what it holds of them ([`multimodal::media_counts`]), and
    /// the engine holds the request's encoders to their word on images by
    /// those counts. Through the stage's entry point, a request with an
    /// image over a fleet whose one encoder takes no images is refused 400
    /// `multimodal_not_supported`, as the classic lines refuse it. The
    /// engine sheds it for the one image it states: with none stated it
    /// places the item on that encoder. Over a fleet whose encoder takes
    /// images the request is placed with its one item. So under both, and
    /// for both shapes of the image: decoded by the gateway, and forwarded
    /// as a reference, whose count the stage reads off the request's plan
    /// of references.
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

    /// An encode-prefill-decode request that forwards media references has
    /// its plan assembled once: `execute` keeps the list it keys the
    /// request's encoders by, and that list is the plan's assembly byte for
    /// byte, so the references request building sets on the wire are the
    /// ones it would assemble itself. A request whose media the gateway
    /// processed keeps no list.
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
            Arc::new(epd_policies(None, false, false)),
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

    /// The one key a pushing fleet places a request's items by, where the
    /// request is no fan-out, is the digest over each item's length and
    /// the item, in the items' order: the length as eight bytes, the low
    /// byte first ([`one_key`]). The case writes those bytes out by hand
    /// for two items and holds their digest as a constant, so a key that
    /// is derived another way fails here, whichever road reads it.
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
        // The order is the items'.
        let turned = [items[1].clone(), items[0].clone()];
        assert_ne!(one_key(&turned), key);
    }

    /// A caller that states no request of its own, a bench's placement or
    /// a case, states an image for each item where its demand asks vision
    /// of an encoder
    /// ([`WorkerSelectionStage::select_encode_prefill_decode_workers`]). A
    /// filter of a host's own on the encode side reads four images of a
    /// request of four items, and no image where the demand asks no vision.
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

        /// A filter of a host's own build: it keeps every worker, and
        /// holds the image count of the last request it read.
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

    /// A traced encode request records the decode the engine booked with
    /// its prefill, under a document that picks a pair's decode behind its
    /// prefill too. A request that asks images of its decode is booked
    /// whole there, so its record holds the pair's two rows, the prefill's
    /// and then the decode's, as a classic encode selection's does. A
    /// request with no item is a pair's own: its decode stands chosen and
    /// may be decided again after the record is written, so the record
    /// holds the prefill's row alone. No row is an encoder's.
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
        let mut document = config.policy_document().expect("the settings' document");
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

    /// The encode mode states the body's completion budget to Grand
    /// Central too. That mode captures no context requirements, so its stage
    /// hands the selection a reading of the request itself, and the pair's
    /// placement makes it where the engine decides. A request with no item
    /// goes through the stage whole here: the engine places its pair, and
    /// hears the limit ahead of that decision's words.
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

    /// The encode mode states what a binding's match reads of a request: the
    /// prompt's size, by its token ids, and its headers. So the gateway's
    /// own check takes a spec whose `epd` bindings match on a prompt's size
    /// and on a header, and Grand Central places an encode request under
    /// the binding its request takes. Through the stage's entry point, a
    /// request that carries an image and one that carries none are each
    /// traced under the label of that binding's prefill profile: `long` for
    /// a prompt of eight token ids or more, `gold` for the header
    /// `x-tier: gold`, and `short` for every other request. The mode
    /// states the request's caller too: those cases stand in a file of
    /// their own (`encode_callers`).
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

        // No profile is named for its side: a row is written under the
        // label the engine gives its profile.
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

    /// The encode mode places an encode request under its binding's canary.
    /// The gateway's own check takes a spec whose `epd` binding names a
    /// canary by a header: the mode states a request's headers. Through
    /// the stage's entry point, a request that carries `x-canary: on` is
    /// traced under the labels of the canary's two profiles: `next` for
    /// its prefill, then `after` for a decode booked with it. Every other
    /// request is traced under the binding's own, `live` and `later`. That
    /// holds for a request that carries an image and for one that carries
    /// none: each is traced by both rows, the prefill's and then the
    /// decode's. The mode states a request's caller too: a canary by
    /// `tenants` stands in the file of those cases (`encode_callers`).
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

    /// Under a limit of tokens a gRPC request states its body's own size to
    /// Grand Central, at its first selection, where the tenant rate
    /// limiter's reserve charges a tenant: the count of its token ids, the
    /// reserve's own number. A request whose route handed the limiter no
    /// cell states none, and under a spec with no such limit none does. A
    /// pair's decode answer keeps what its request stated, so the case
    /// reads the size there. A spec sets the callers' word by an admission
    /// that is on and states such a limit; the case sets it by hand.
    #[tokio::test]
    async fn a_grpc_request_states_its_bodys_size_under_a_limit_of_tokens_alone() {
        use crate::routers::common::{
            place_request::callers::limiting_tokens_on, placement::tests::hearing_pairs_on,
            rate_limit_cell::RateLimitCell,
        };

        let registry = Arc::new(WorkerRegistry::new());
        register_pd_workers(&registry, "test-model", 1);
        let stage = round_robin_pd_stage(Arc::clone(&registry));
        let _heard = hearing_pairs_on(&stage.policy_registry, false);
        let mut sizes = Vec::new();
        // No limit, then a limit: for a request that the limiter charges,
        // and for one whose route handed the limiter no cell.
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
        // The prepared request holds three token ids.
        assert_eq!(sizes, [0, 3, 0]);
    }

    /// A retry of the encode mode states the request's budget again. The
    /// body dropped at the build and this mode's snapshot keeps no budget,
    /// so the retry states what the attempt before stated, off that
    /// attempt's decode answer. The engine hears the limit ahead of the
    /// retry's decision, and of a further retry's: the retry's own answer
    /// keeps it in turn.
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

        // The request drops at the build. The retry holds the first
        // attempt's selection and its snapshot, which keeps no budget.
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

    /// The encode stage reads the hash ring off the generation it holds for
    /// an encode policy that walks it, and for no other: whether a request
    /// of two media items filled the ring of the model's generation. Grand
    /// Central is lent that ring for the same policies alone.
    #[test]
    fn the_encode_stage_reads_the_hash_ring_for_a_policy_that_walks_it_alone() {
        for engine in [false, true] {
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

    /// A mismatched P must not hide a usable E/P/D pipeline, even with pairing disabled.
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
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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
        // Exercise the shared post-selection gate as well as the pool picker.
        // Only E consumes media; P/D keep their prepared-input contract.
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

    /// A prepared-input request is placed by the routing digests of its
    /// plan: the encoders `execute` picks for it are the ones a selection
    /// keyed by those digests picks, though the references of the same
    /// media stand on the request beside the plan and key apart from it.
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
                false,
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
        // The case holds something: the digests spread the requests.
        placed.sort();
        placed.dedup();
        assert!(placed.len() > 1, "{placed:?}");
    }

    /// What Grand Central reads of a generation's encoders and
    /// prefills beside their lists follows each worker's end of the encode
    /// handoff as the classic lines read it. A pushing encoder that states
    /// the producer role on a connector is of one class with the prefills
    /// that state the consumer role on it. A rendezvous runtime's encoders
    /// and prefills are one class, and such an encoder takes no reference.
    /// A worker that states no end is of class `0`. Each set of columns is
    /// derived once a generation, by the first request that reads it: the
    /// rule is asked of no worker again for that set.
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
        // Whether an encoder's form, as the engine's facts state it, is a push.
        let pushes = |form: store::EncodeHandoff| form == store::EncodeHandoff::Push;

        // The pushing encoders, each by its connector.
        let (first, second) = (encoder(8980), encoder(8981));
        assert!(first.class != 0 && second.class != 0 && first.class != second.class);
        assert_eq!((prefill(8986), prefill(8985)), (first.class, second.class));
        assert!(pushes(first.handoff) && first.references && pushes(second.handoff));
        // A pushing encoder with no producer role, and a prefill with no
        // connector, state no end.
        let no_role = encoder(8982);
        let pushing = pushes(no_role.handoff);
        assert_eq!((no_role.class, pushing, prefill(8987)), (0, true, 0));
        // The rendezvous runtime: one class, and no reference.
        let meets = encoder(8983);
        assert!(meets.class != 0 && meets.class != first.class && meets.class != second.class);
        assert_eq!(prefill(8988), meets.class);
        assert!(!pushes(meets.handoff) && !meets.references);
        // A worker of a runtime that hands a prepared input on states no
        // end where it holds no capability.
        assert_eq!((encoder(8984).class, prefill(8989)), (0, 0));

        let asked_once =
            |_: &dyn Worker| -> store::EncodeOffer { panic!("the rule is asked once for a set") };
        let again = snapshot.encode_columns(false, false, asked_once);
        assert!(std::ptr::eq(columns, again));

        // The requests whose references carry per-item hints read a set
        // of their own, made once too. No encoder of this fleet applies
        // hints, so each hands to nobody there: an entry an encoder and a
        // prefill all the same, and no class.
        let hinted = snapshot.encode_columns(true, false, |worker| {
            media_ref_encode_offer(worker, true, false)
        });
        assert!(!std::ptr::eq(columns, hinted));
        assert_eq!(hinted.facts.len(), 5);
        assert!(hinted.facts.iter().all(|of| *of == Default::default()));
        assert_eq!(hinted.prefill_classes[..], [0; 5]);
        assert!(!hinted.pushes);
        let hinted_again = snapshot.encode_columns(true, false, asked_once);
        assert!(std::ptr::eq(hinted, hinted_again));

        // The two detail slots (`(false, true)` and `(true, true)`) each build
        // and cache their own columns independently. Under `(false, true)` the
        // non-SGLang encoders lack `mm_item_detail` and state default facts,
        // while the SGLang encoder (8984) takes `detail` natively via
        // `PreparedInput` and keeps `handoff = PreparedInput` with class 0.
        // Under `(true, true)`, no encoder applies sizing hints, so all five
        // state default facts.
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
        let hinted_and_detailed_again = snapshot.encode_columns(true, true, asked_once);
        assert!(std::ptr::eq(hinted_and_detailed, hinted_and_detailed_again));
    }

    /// The encoder each of `items` is placed on over `fleet`, by the classic
    /// encode policy `encode` or by Grand Central under the document
    /// that policy means, each from a registry of its own: one URL an item
    /// under a fan-out, and one alone where the items are placed as one.
    /// `state` says of each worker's port whether it is ready and how many
    /// requests it holds.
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

    /// Under consistent hashing, the encode side's own default, an item
    /// keeps its encoder whichever places it: Grand Central is lent the
    /// gateway's ring and puts each item where the classic policy's walk
    /// puts it, by the key the classic policy reads in its header. So with
    /// every encoder ready, with the owner of some keys not ready, and for
    /// the one key a pushing fleet places a request's items by.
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
            // The case holds something: the keys spread over the encoders.
            owners.sort();
            owners.dedup();
            assert!(!image_fanout || owners.len() > 2, "{owners:?}");
        }
    }

    /// Under a policy that places by load an item goes to the encoder that
    /// holds fewer requests, by the classic policy and by Grand Central
    /// alike: under `power_of_two`, of the two a fleet of two leaves to
    /// draw, under `least_load`, and under `cache_aware`, which is handed no
    /// prompt to place an item by. Under `passthrough` an item goes to the
    /// first ready encoder of the list under both.
    ///
    /// No gateway starts with one of these four on its encode side: its
    /// configuration takes consistent hashing, round robin and random
    /// alone (`config::validate_encode_policy`). The case holds what the
    /// engine reads of each to the classic policy's own answer, where a
    /// caller sets one by hand, as this one does.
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
                for engine in [false, true] {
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
            for engine in [false, true] {
                let placed = encoders_of(&fleet, &first, engine, &items, true, &state);
                assert_eq!(placed, vec![url(port); 3], "engine {engine}, down {down:?}");
            }
        }
    }

    /// Under round robin and under random, the two policies a gateway's
    /// encode side takes beside consistent hashing, the picks are another
    /// sequence of one shape under both: every item of a request goes to
    /// a ready encoder, the items spread over the ready encoders, and
    /// with one encoder not ready every item goes to the other.
    ///
    /// Under random no draw is seeded: the classic policy draws from its
    /// thread's own generator. By an even draw one encoder of the two
    /// takes none of the 32 items in 2 runs of 2^32, and the case then
    /// fails by chance.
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
            for engine in [false, true] {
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

    /// Every encoder of the model over its overload thresholds, for a request
    /// that carries an item. Under `--worker-overload-shed` a client reads
    /// one answer whichever places the request, by its status, its code and
    /// its retry hint: the 503 of a shed. Without it both send the item to
    /// one of those encoders, and each item to the same one: the classic
    /// lines by their fallback, and Grand Central at its first ask, where
    /// its encode pass lifts the overload veto that left no encoder open.
    /// Under the engine no classic policy is asked either way.
    #[tokio::test]
    async fn encoders_all_over_their_thresholds_are_shed_alike_and_take_an_item_under_both() {
        let model = "epd-saturated";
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
        let mut shed_answers = Vec::new();
        // The encoder each of eight items is sent to where nothing sheds:
        // the classic lines' first, then the engine's.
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
                // The engine places the request itself, or the classic
                // lines name its shed and place nobody: no classic policy
                // is asked.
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
        }
        assert_eq!(shed_answers.len(), 2);
        assert_eq!(shed_answers[0], shed_answers[1], "one answer under shed");
        let [classic, engine] = taken;
        assert_eq!(classic.len(), 8, "the classic lines place each item");
        assert_eq!(classic, engine, "each item on one encoder under both");
    }

    /// A side of the pair with nobody, for a request that carries an item:
    /// a client reads one answer whichever places the request, by its
    /// status, its code and its retry hint. Grand Central places nobody
    /// there, the stage's classic lines name no gap of the encoders, and
    /// the pair's own failure answers: for a prefill side that is not
    /// ready, for a decode side that is not ready, and for a model with no
    /// decode at all.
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
        // Each case: its name, how many of the three workers are registered,
        // and the one that is not ready.
        for (name, registered, down) in [
            ("a prefill side not ready", 3, Some(8991)),
            ("a decode side not ready", 3, Some(8992)),
            ("no decode", 2, None),
        ] {
            let fleet = &whole[..registered];
            let mut answers = Vec::new();
            for engine in [false, true] {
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

    /// A request whose references are pinned to a pipeline takes an encoder
    /// on the pin's side, whichever places it: the one that runs the
    /// gateway's own pipeline under the pin to it, and the one that runs its
    /// own under the pin away from it. With no encoder on the pin's side
    /// both refuse it by one name.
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
        for engine in [false, true] {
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

        // Single-item anchor vs 2-item fan-out: item 0 stays on Turn 1's home encoder and
        // item 1 always lands on a distinct encoder.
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

        // 4 items across 4 idle encoders selects 4 distinct encoders.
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

        // Under saturation (all encoders at load >= max_load), collapses to 1 encoder.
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

        // Non-PreparedInput callers (bounded_ch=false, e.g. vLLM Push / TokenSpeed) preserve
        // standard consistent-hashing affinity even when the home encoder has active load.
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

        // An encoder at its advertised max_running_requests capacity (load=1, cap=1 < max_load=2)
        // is excluded from optional fan-out so the idle encoder handles the whole request.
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

        // If a later fan-out pick fails (e.g., 2nd encoder becomes NotReady), discard provisional
        // assignments and fall back to a single healthy encoder from the full pool.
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

    /// A policy with no load bound of its own keeps the provided bounded
    /// pick of the policy trait, which answers its plain pick. The stage
    /// asks the bounded pick in two places: once an item, and once a part
    /// of the fan-out over lightly loaded encoders. Both place an item on
    /// the worker the plain pick answers.
    #[test]
    fn a_policy_with_no_bound_of_its_own_places_encode_items_by_its_plain_pick() {
        /// Answers the last worker of the list it is handed and keeps the
        /// provided bounded pick.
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

        // One pick an item over the whole list: both items land on the last
        // encoder.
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

        // The fan-out takes each picked encoder out of its candidates: the
        // second item lands on the last encoder of what is left.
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

    /// EPD selects a compatible EC consumer even with mixed runtimes and
    /// connectors, by the classic policies and by Grand Central alike.
    #[test]
    fn epd_filters_capabilities_and_pairs_before_encoding() {
        for engine in [false, true] {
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
                // The assignment is narrowed to the encoders that pair with
                // the chosen prefill side.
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
            // Remove every compatible pair, including incapable/other-runtime
            // pairs, so the compatibility verdict must survive admission.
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

    /// The decode's vision refusal and the preference for a vision decode,
    /// over the table of the three demand words that reach them: the
    /// decode's vision demand, a media reference, the encoder's vision
    /// demand. The pairs are walked for a vision pair under the decode's
    /// demand or a reference with vision alone, and both answers hold.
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
                Arc::new(epd_policies(None, false, false)),
                WorkerSelectionMode::EncodePrefillDecode,
                None,
            )
        };
        // The decode a request with one item is placed on, by its address.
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
        // No vision decode stands in the first fleet. The second holds one
        // among three, and the sides of its pair run under round robin.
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

            // The refusal: the decode's demand alone is refused by name where
            // no vision pair stands. A reference with vision is served by
            // the plain decode there, as every other request is.
            let alone = decode_of(&no_vision_decode, words);
            if decode_vision {
                assert!(
                    matches!(alone, Err(EpdSelectionFailure::DecodeVisionUnsupported)),
                    "{row}"
                );
            } else {
                assert!(alone.is_ok_and(|decode| decode == PLAIN), "{row}");
            }

            // The preference: where a vision pair stands, the decode's
            // demand and a reference with vision take the vision decode
            // every time. Any other request is spread over all three.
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

    /// EC roles/connectors and E/D vision demands are independent
    /// constraints, by the classic policies and by Grand Central alike.
    #[test]
    fn epd_enforces_ec_roles_connectors_and_media_demands() {
        for engine in [false, true] {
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

    /// Media references only reach workers advertising worker-side processing,
    /// on first selection and on the wire-pinned retry path alike.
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
        let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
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
        let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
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
        // The wire pin alone carries the media-refs fact on retries.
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

        // An absent model stays a 404 even in worker mode.
        let response = stage.selection_failure("no-such-model", &[WorkerType::Regular], None, REFS);
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    /// The media demands of a text request, of media references, and of
    /// pixel media.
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
    /// References of a family only the gateway's own pipeline expands.
    const PIPELINE_REFS: MediaDemands = MediaDemands {
        media_refs: true,
        vision: false,
        pipeline: PipelinePin::Only,
        refs_stripped_decode: false,
        hints: false,
        detail: false,
    };
    /// Audio references, which the gateway's own pipeline does not take.
    const AUDIO_REFS: MediaDemands = MediaDemands {
        media_refs: true,
        vision: false,
        pipeline: PipelinePin::Never,
        refs_stripped_decode: false,
        hints: false,
        detail: false,
    };

    /// A regular worker with `labels`, built as [`labeled_worker`] builds every
    /// worker of these tests.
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

    /// References of a family only the gateway's own pipeline expands land
    /// only on workers running it; references of an opted-in family use every
    /// worker that processes references, and a pool whose
    /// reference-processing workers all run the engine's processor is the
    /// request's own 400 for the pinned family.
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

    /// A retry keeps the retained plan's pipeline pin: with the pin on the
    /// gateway's own pipeline, a worker on the engine's processor that joined
    /// the pool since the first attempt is never picked; with the pin off it
    /// (audio), the pipeline worker is never picked.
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
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

    /// References carrying per-item hints.
    const HINTED_REFS: MediaDemands = MediaDemands {
        hints: true,
        ..REFS
    };
    /// A worker that processes references and applies their hints, and one
    /// that processes references and does not.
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

    /// A retained wire that forwards media references, carrying hints when
    /// `hints`.
    fn references_wire(hints: bool) -> WireConstraint {
        WireConstraint {
            requires_media_refs: true,
            hints,
            ..grpc_wire(RuntimeType::Vllm)
        }
    }

    /// The urls a regular stage's first selection lands on for `media`, as
    /// [`WorkerSelectionStage::select`] makes it.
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

    /// References that carry per-item hints go only to a worker that applies
    /// them, on the first selection and on a retry, which reads the demand
    /// off the retained wire as it reads the pipeline pin; plain references
    /// go to either worker. A pool with no worker that applies them refuses
    /// the hinted request with its own 400, never a retryable shed.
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

    /// Detailed references select only workers that advertise `mm_item_detail`
    /// on both first selection and retry (even when another candidate
    /// advertises `mm_item_hints` alone); a pool with only `mm_item_hints`
    /// workers refuses the detailed request with `DetailNotAppliedBySelection`.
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

    /// On a pair both sides take the references, so both are held to workers
    /// that apply the hints, on the first selection and on a retry; a pair
    /// pool with no such worker answers the hinted request's 400.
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

    /// On a PD pair both sides take the references, so a detailed request stays
    /// on workers advertising `mm_item_detail` on both first selection and
    /// retry (even when other workers advertise `mm_item_hints` alone); a
    /// hints-only PD pool refuses the detailed request with
    /// `DetailNotAppliedBySelection`.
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

    /// The prefill side's probes count only the pairs whose workers apply
    /// the hints a request's references carry: a prefill worker with the
    /// vision encoder that applies none does not stand in for the one that
    /// applies them and has no encoder, so the request gets the vision
    /// refusal, not a retryable 503; without hints the same pool serves it.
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

    /// An encoder's routing key covers a reference's hints and canonical
    /// `detail`: distinct hints or detail tiers key apart, while absent or
    /// empty `detail` keeps the legacy key.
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

    /// Hinted references on the encode-prefill-decode pipeline go to a push
    /// encoder that applies the hints; a pool whose push encoder applies none
    /// is the hint's refusal, not the encode refusal, whose advice (run
    /// another placement) would not apply.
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
                Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

    /// Where only the hint demand keeps a route from pairing, the refusal is
    /// the hint's: the encoder that applies hints shares no EC connector with
    /// the prefill, and the one that does applies none. With an encoder that
    /// applies hints on the prefill's connector, the request is placed on it.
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
                Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

    /// Detailed EPD references select only encoders that advertise
    /// `mm_item_detail` and diagnose both EPD `DetailNotApplied` paths: when
    /// no encoder applies detail (even if it applies sizing hints), and when
    /// the detail-capable encoder shares no EC connector with the prefill
    /// while a hints-only encoder does.
    #[test]
    fn detailed_epd_references_select_detail_capable_encoders_and_diagnose_refusals() {
        const DETAILED_REFS: MediaDemands = MediaDemands {
            detail: true,
            ..REFS
        };

        // Case 1: no encoder advertises `mm_item_detail` -> DetailNotApplied;
        // advertising `mm_item_detail="true"` places on the encoder.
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
                Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

        // Case 2: detail-capable encoder is on ECConnectorA, hints-only encoder
        // shares ECConnectorB with prefill -> DetailNotApplied (not EcIncompatible);
        // enabling `mm_item_detail` on the ECConnectorB encoder places on it.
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
                Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

    /// Pixel media never reaches a worker labeled without a vision encoder:
    /// in a mixed pool every image request lands on a worker with one or
    /// without a verdict, while a text request still uses the whole pool.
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

    /// With no worker with a vision encoder serving the model, an image
    /// request is refused at once with the modality 400 a model without
    /// vision gives, not dispatched to a worker that never schedules it and
    /// not the 503 of an unavailable pool; the same worker still serves text,
    /// and an absent model stays a 404.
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

    /// A vision-capable worker that is merely overloaded keeps the overload
    /// verdict, with the language-model-only worker still out of the
    /// candidates: the refusal is for a pool that cannot take pixels at all.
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
        let stage = regular_stage(Arc::clone(&worker_registry));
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

    /// Pixel media forwarded as references needs both capabilities; the
    /// verdicts are judged vision first: a pool whose reference-processing
    /// workers all lack the encoder but which has an encoder elsewhere is the
    /// media-refs shed, one with no encoder at all the modality refusal.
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

    /// The retry path re-selects under the snapshot's pixel-media fact:
    /// a retried image request stays off the language-model-only worker.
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

    /// The stage reads the demand off the request's media: an image
    /// forwarded as a reference selects a reference-processing worker with a
    /// vision encoder and the routing snapshot carries the fact for retries,
    /// while a text request uses the whole pool.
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

    /// The stage reads the hint demand off preparation's state: a hinted
    /// request forwarded as references selects a worker that applies the
    /// hints, and the dispatch context's retained wire keeps the demand, so
    /// its retry does too; the same references without hints use either
    /// worker.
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
            let mut retried = Vec::new();
            for _ in 0..4 {
                let mut ctx = prepared_ctx(Arc::clone(&registry), None);
                let plan = image(hinted.then_some(504));
                ctx.state.media_refs_hints = multimodal::plan_has_hints(&plan);
                ctx.state.multimodal_refs = Some(plan);
                stage.execute(&mut ctx).await.expect("the request selects");
                first.push(picked(&ctx.state.workers));
                // Request building attaches the references.
                ctx.state.multimodal_refs = None;
                ctx.state.media_refs_forwarded = true;
                let mut dispatch = Box::new(ctx).into_dispatch().unwrap();
                assert_eq!(dispatch.wire.hints, hinted);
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

    /// The steering default: with every worker over the thresholds the gRPC
    /// path routes to the least-loaded one instead of refusing, on the single
    /// path and on both PD pools.
    #[test]
    fn grpc_all_overloaded_steers_to_the_least_loaded_by_default() {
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

        // PD: both pools vetoed still pair up.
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

    /// Capable but overloaded workers keep the overload shed: its code,
    /// Retry-After and non-retryable marking survive worker mode.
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
        let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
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

    /// Both PD pools process the references, so both must advertise.
    /// A role with no members beside a registered partner role is the
    /// incomplete pair's 503 (no worker of that role), not a capability shed:
    /// the PD path judges emptiness before capability, like the single path.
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

    /// A pair that the policy spec in force binds no pair plan for is
    /// refused as that for a request with media references too, whatever
    /// its pools process: the verdict is the pair's whole, judged from no
    /// pool. Here the one decode advertises no reference processing. Read
    /// as the decode's role, the request was answered that no worker
    /// processes its references, which an unbound plan is not about.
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
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        // A stock preset binds single requests alone.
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

    /// A prefill/decode pool whose reference-processing workers the plan's
    /// pipeline pin excludes answers the request's own 400, the verdict the
    /// regular path gives, not a retryable 503 over healthy workers: an
    /// all-pipeline pool for audio, an all-engine pool for a pinned family.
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

    /// The prefill side's probes count only the pairs on the side of the plan's
    /// pipeline pin: with the pin on the gateway's own pipeline, a prefill
    /// worker with the encoder on the engine's processor does not stand in
    /// for the pipeline worker without one, so the request gets the vision
    /// refusal rather than a retryable 503; off the pin, or without one, the
    /// same pool pairs on the engine's side.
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

    /// With the demand an image reference builds, a pool with no pair that
    /// takes the references keeps the placement's media-references verdict
    /// (its message names the fix that applies), not the vision refusal:
    /// every worker here may have the encoder.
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

    /// The prefill workers `stage` picks for `model_id` over 12 selections,
    /// sorted, under the given demand.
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

    /// The prefill side needs the encoder for any image or video, processed
    /// or referenced, and whenever the decode side does; the decode side's
    /// demand is `decode_needs_vision`'s alone.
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
            },
            "what the decode side cannot run without the encoder, the prefill side cannot either"
        );
        let stage = |mode| {
            WorkerSelectionStage::new(
                Arc::new(WorkerRegistry::new()),
                Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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
        let decode = labeled_worker("grpc://127.0.0.1:9001", "m", WorkerType::Decode, UNLABELED);
        let image = PairDemands::new(true, false);
        assert!(image.on(prefill.as_ref()));
        assert!(!image.on(decode.as_ref()));
        assert!(prefill_vision_capable(decode.as_ref()));
        assert!(prefill_vision_capable(prefill.as_ref()));
        assert!(!prefill_vision_capable(
            labeled_worker(
                "grpc://127.0.0.1:9002",
                "m",
                WorkerType::Prefill,
                NO_VISION_ENCODER
            )
            .as_ref()
        ));
    }

    /// An image request's prefill side pairs with a prefill worker that has
    /// the encoder (or gave no verdict) while the model has one, instead of
    /// being admitted by a worker without it and never scheduled; text
    /// requests still use every prefill worker; a model whose prefill
    /// workers all lack the encoder refuses the request instead of pairing
    /// it; and a role nobody serves keeps its own verdict.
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

        // No prefill worker with the encoder: the request is refused, as no
        // dispatch check would catch the side; text still pairs.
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

        // A role nobody serves is named before the encoder is asked for.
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

    /// Media references forwarded to the workers put the pixels on the
    /// prefill side as well: among the workers that process references, the
    /// side pairs with one that has the encoder.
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

    /// With media references the prefill side must find a worker that takes
    /// them and has the encoder: a pool whose referencing prefill worker
    /// lacks the encoder and whose encoder-bearing one takes no references
    /// is the terminal refusal (not a retryable 503 over healthy workers);
    /// without references the same pool pairs with the encoder.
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

    /// A retry re-selects under the demand the first selection recorded:
    /// the prefill side of an image request stays on a worker with the
    /// encoder.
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

    /// The stage reads the demand off the request: a single-sample image
    /// without grid tensors (no decode demand) still selects a prefill
    /// worker with the encoder, and the routing snapshot records it for
    /// retries; a text request uses every prefill worker.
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

    /// A model whose prefill workers all run as a language model only
    /// refuses an image request at selection, where the worker would have
    /// admitted it and never scheduled it; a text request still selects.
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

    /// An image request to a model whose prefill workers are all gone, with
    /// a language-model-only decode worker still registered, is the
    /// `no_available_workers` 503 a text request gets then, not a 400 for
    /// the encoder: no worker that would take the pixels is there to judge.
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

    /// A decode worker with the encoder over the thresholds next to an idle
    /// one without it: a request whose decode side needs the encoder is
    /// steered to the vetoed worker by the overload fallback (it is the
    /// side's only admitted worker) and, under `--worker-overload-shed`, gets
    /// the overload shed, not `no_available_workers`; a text request takes
    /// the idle worker.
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

    // ---- the pre-selection queue timeout ---------------------------------------------------

    pub(super) fn regular_stage(registry: Arc<WorkerRegistry>) -> WorkerSelectionStage {
        WorkerSelectionStage::new(
            registry,
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
            WorkerSelectionMode::Regular,
            None,
        )
    }

    /// A generate request's context, tokenized, accepted by the gateway at
    /// `accepted` (or carrying no stamp at all).
    pub(super) fn prepared_ctx(
        registry: Arc<WorkerRegistry>,
        accepted: Option<Instant>,
    ) -> RequestContext {
        let body = serde_json::json!({"model": "test-model", "text": "Hello"});
        prepared_ctx_of(registry, accepted, body)
    }

    /// [`prepared_ctx`] for the generate request `body` states.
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

    /// Under `cache_aware`, which routes on the token ids, a tokenized
    /// request's snapshot carries the ids alone; a request without ids keeps
    /// its text, which is all the policy has then.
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
            Arc::new(PolicyRegistry::new(PolicyConfig::cache_aware(
                0.5, 32, 1.1, 0, 4096,
            ))),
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

    /// The routing snapshot keeps the body's `rid` only where a retry reads
    /// it: it stays where the sticky key derives from it, and a retry derives
    /// that key from it again. Elsewhere the snapshot keeps no copy.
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

        let classic = regular_stage(Arc::clone(&registry));
        assert_eq!(classic.policy_registry.derive_rid_key(Some(RID)), None);
        assert_eq!(kept(&classic).await, None, "no retry reads it");

        let sticky = WorkerSelectionStage::new(
            registry,
            Arc::new(PolicyRegistry::with_override(
                PolicyConfig::RoundRobin,
                RoutingKeyOverrideConfig {
                    enabled: true,
                    ..RoutingKeyOverrideConfig::default()
                },
            )),
            WorkerSelectionMode::Regular,
            None,
        );
        let rid = kept(&sticky).await;
        assert_eq!(rid.as_deref(), Some(RID));
        // A retry derives the first selection's key from it.
        assert_eq!(
            sticky.policy_registry.derive_rid_key(rid.as_deref()),
            Some("conv")
        );
    }

    /// The regular entry reads the context demand against its pool's kept
    /// window floor, in the snapshot its candidates come from: a request
    /// every window holds asks no worker, a window that refuses it brings the
    /// per-worker check back for that request, and a request no window holds
    /// is the client's 400.
    #[tokio::test]
    async fn a_regular_request_is_checked_against_the_pools_window_floor() {
        const WORKERS: [&str; 2] = ["grpc://127.0.0.1:8841", "grpc://127.0.0.1:8842"];
        let registry = Arc::new(WorkerRegistry::new());
        let card = |window: u32| vec![ModelCard::new("test-model").with_context_length(window)];
        // The second worker has no vision encoder.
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
        // The workers six requests of three input tokens are selected onto,
        // sorted, or the first refusal; with `image`, each carries one.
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

        // Every window holds the request: both workers serve.
        assert_eq!(picks_of(false).await.ok(), both());

        // A media demand keeps its filter while every window holds: an image
        // request reaches the worker with the encoder alone.
        assert_eq!(picks_of(true).await.ok(), first());

        // The floor is kept: a card written past the registry is not read,
        // so the request still reaches that worker (the post-selection guard
        // answers it there).
        workers[1].set_models(card(2));
        assert_eq!(picks_of(false).await.ok(), both());

        // A window under the input, published by the registry: the pool's
        // floor refuses and the workers are asked one by one.
        assert!(registry.refresh_models(&workers[1], card(1)));
        assert_eq!(picks_of(false).await.ok(), first());

        // No window holds the input: the client's 400.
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

    /// The vision verdict of a worker without the encoder, of one with it,
    /// and of one whose servicer gave none.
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

    /// [`labeled_worker`] on the KV connector `connector`, none when `None`.
    fn labeled_worker_on(
        url: &str,
        model_id: &str,
        worker_type: WorkerType,
        labels: &[(&str, &str)],
        connector: Option<&str>,
    ) -> Arc<dyn Worker> {
        windowed_worker_on(url, model_id, worker_type, labels, connector, None)
    }

    /// [`labeled_worker_on`] with the context window `window` for
    /// `model_id`, none stated when `None`.
    fn windowed_worker_on(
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

    /// A prefill/decode stage over `worker_registry` with independent round-robin
    /// prefill and decode policies and no admission.
    pub(super) fn round_robin_pd_stage(
        worker_registry: Arc<WorkerRegistry>,
    ) -> WorkerSelectionStage {
        let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        policy_registry
            .set_prefill_policy(PolicyFactory::create_from_config(&PolicyConfig::RoundRobin));
        policy_registry
            .set_decode_policy(PolicyFactory::create_from_config(&PolicyConfig::RoundRobin));
        WorkerSelectionStage::new(
            worker_registry,
            policy_registry,
            WorkerSelectionMode::PrefillDecode,
            None,
        )
    }

    /// A router-processed single-image intermediate, carrying under
    /// `grid_key` the grid tensor a decode side derives its positions from.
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
        }])
        .unwrap()
    }

    /// The decode workers `stage` picks for `model_id` over 12 selections,
    /// sorted, under the given demand.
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

    /// The decode-side demand is for what a decode worker without a vision
    /// encoder cannot serve: media references, a multimodal request with
    /// `n > 1`, grid tensors. A text request of any `n` and a single-sample
    /// image request without grids take such a worker's stripped side.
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

    /// Both disaggregated modes retain grid-dependent decode requirements;
    /// regular mode has no decode side.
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
                Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

    /// A one-image media-references plan whose model's language model reads
    /// the grid tensors (`reads_grids`) or reads none of them.
    fn refs_plan(reads_grids: bool) -> multimodal::MediaPlan {
        let mut plan = multimodal::MediaPlan::new([llm_multimodal::MediaContentPart::ImageUrl {
            url: "https://a/1.png".to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        }]);
        plan.set_language_model_reads_grids(reads_grids);
        plan
    }

    /// The labels of a worker that processes media references itself.
    const PROCESSES_REFS: [(&str, &str); 2] = [
        ("mm_processor", "inprocess"),
        ("mm_media_ref_schemes", "http,https,data"),
    ];

    /// `labels` plus the labels of a worker that processes media references.
    fn with_refs(labels: &[(&'static str, &'static str)]) -> Vec<(&'static str, &'static str)> {
        let mut labels = labels.to_vec();
        labels.extend(PROCESSES_REFS);
        labels
    }

    /// A registry of `model_id` with a prefill worker that processes
    /// references (port 9020), a language-model-only decode worker that
    /// processes none (9022), and, with `vision_decode`, a decode worker that
    /// processes them and has the encoder (9021), every worker on the KV
    /// connector `connector`.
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

    /// The decode workers six first selections of a one-image references
    /// request pick, sorted, with the snapshot each leaves; `n` is the
    /// request's sample count.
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

    /// The prefill and decode workers six first selections of a one-image
    /// references request with the sampling parameters `sampling` pick, as
    /// sorted pairs of URLs, with the snapshot each leaves. The prompt is
    /// three tokens long.
    async fn selected_refs_pairs(
        registry: &Arc<WorkerRegistry>,
        plan: &multimodal::MediaPlan,
        sampling: serde_json::Value,
    ) -> Result<(Vec<(String, String)>, bool, bool), Response> {
        selected_refs_pairs_of(registry, plan, sampling, 3).await
    }

    /// [`selected_refs_pairs`] for a prompt of `prompt_tokens` tokens.
    async fn selected_refs_pairs_of(
        registry: &Arc<WorkerRegistry>,
        plan: &multimodal::MediaPlan,
        sampling: serde_json::Value,
        prompt_tokens: usize,
    ) -> Result<(Vec<(String, String)>, bool, bool), Response> {
        let stage = round_robin_pd_stage(Arc::clone(registry));
        selected_refs_pairs_on(&stage, registry, plan, sampling, prompt_tokens).await
    }

    /// [`selected_refs_pairs_of`] on `stage`, whose registry is `registry`.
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

    /// One worker of [`refs_pool`]: a port on 127.0.0.1, a role, labels, a
    /// KV connector and a context window.
    type PoolWorker<'a> = (
        u16,
        WorkerType,
        Vec<(&'static str, &'static str)>,
        Option<&'a str>,
        Option<u32>,
    );

    /// A registry of `model_id` with `workers` ([`PoolWorker`]).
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

    /// The URLs of the pair at `prefill` and `decode` on 127.0.0.1.
    fn pair_at(prefill: u16, decode: u16) -> (String, String) {
        (
            format!("grpc://127.0.0.1:{prefill}"),
            format!("grpc://127.0.0.1:{decode}"),
        )
    }

    /// Lenient pairing, the default, also pairs the language-model-only
    /// decode worker with a prefill worker on no connector, whose dispatch
    /// asks it for no media identity and refuses the request. The fallback
    /// keeps such a prefill out while one on NIXL is paired with the decode;
    /// with none, the pool is used as it is and the dispatch names the gap.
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

        // A prompt no NIXL pair holds is the context 400 of their windows,
        // never a placement 503, though the pairs with the prefill on no
        // connector would hold it: the dispatch serves each of their
        // language-model-only decodes the prefill's identity, the one on no
        // connector that processes references too.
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

        // A Mooncake prefill with an engine id returns the identity too, as
        // the dispatch asks it for one: its pair serves the prompt the
        // narrow NIXL prefill cannot hold.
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

        // The same prompt with a vision decode that is down: its pair with
        // the wide prefill on no connector holds the prompt and needs no
        // identity, so the request waits for it (a retryable 503) instead of
        // being refused for its length.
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

        // With no prefill that returns the identity there is no fallback: a
        // vision decode that is down keeps the preference, and the request
        // waits for it (a retryable 503) instead of reaching the
        // language-model-only decode, whose dispatch would refuse it.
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

    /// A MoRI-IO decode is no fallback, as the dispatch refuses it: under
    /// `PdPairingMode::Off`, which pairs it with a NIXL prefill, a vision
    /// decode that is down keeps the preference, and the request waits for
    /// it (a retryable 503) instead of being placed on the MoRI-IO decode.
    /// With a NIXL fallback decode beside it, the fallback is placed on that
    /// decode alone.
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

        // With a NIXL fallback decode beside it, the fallback serves the
        // request, and never on the MoRI-IO decode.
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

        // A prompt only a MoRI-IO pair holds is the context 400 of the
        // fallback's windows: no candidate the fallback may use holds it.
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

    /// A prefill/decode stage over `worker_registry` whose pairing compares
    /// nothing of the KV handoff (`PdPairingMode::Off`), round robin on
    /// both sides.
    fn off_pairing_pd_stage(worker_registry: Arc<WorkerRegistry>) -> WorkerSelectionStage {
        let policy_registry = Arc::new(
            PolicyRegistry::new(PolicyConfig::RoundRobin)
                .with_pd_pairing_mode(smg_worker::settings::PdPairingMode::Off),
        );
        policy_registry
            .set_prefill_policy(PolicyFactory::create_from_config(&PolicyConfig::RoundRobin));
        policy_registry
            .set_decode_policy(PolicyFactory::create_from_config(&PolicyConfig::RoundRobin));
        WorkerSelectionStage::new(
            worker_registry,
            policy_registry,
            WorkerSelectionMode::PrefillDecode,
            None,
        )
    }

    /// A stalled vision decode keeps the preference while no fallback pair
    /// could take the request now (none holds it, or the one that does is
    /// down): the placement's liveness fallback places the request on it,
    /// with the wide prefill on no connector, as it would without the
    /// fallback. A fallback pair that could take the request takes it over
    /// the stalled decode.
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
        // A fallback that holds the request but cannot take it now (its NIXL
        // prefill is not ready) leaves the preference membership's too.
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

    /// A retry whose ledger excludes the fallback's decode still judges the
    /// request's length by membership: the excluded pair holds the prompt,
    /// so the retry waits (a 503) instead of being refused for its length
    /// by the narrow vision decode left to it.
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

    /// A decode worker with the encoder holds a stripped references side's
    /// fallback back only while it can take the request now: one that is not
    /// ready leaves the request to the language-model-only decode worker,
    /// and one over the overload thresholds alone keeps it, the placement
    /// steering the pool by load as it steers any.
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

    /// A decode worker with the encoder holds a stripped references side's
    /// fallback back only for a request its window holds: a longer one goes
    /// to the wider language-model-only decode worker, never to a context
    /// refusal, and a short one keeps the preference.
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

    /// A single-sample media-references request whose model's language
    /// model reads no grids keeps preferring a decode worker with the encoder
    /// that takes the references, and falls back to a language-model-only
    /// decode worker only where the model has no such worker: the references
    /// then go to the prefill side alone, and the decode side is served the
    /// prefill's media identity stripped to text and hashes. A request the
    /// stripped side cannot serve (a model whose language model reads the
    /// grids, more than one sample, or a pool on a connector that returns no
    /// identity) takes no such fallback.
    #[tokio::test]
    async fn a_stripped_refs_decode_side_falls_back_to_a_language_model_only_worker() {
        let nixl = Some(NIXL_CONNECTOR);
        let mixed = stripped_refs_registry("test-model", true, nixl);
        let lm_only = stripped_refs_registry("test-model", false, nixl);
        // No connector: the handoff asks the prefill for no identity, so the
        // dispatch could not strip the side.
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

    /// The decode workers a retry of a media-references request re-selects
    /// on `stage` over eight attempts, sorted, from the snapshot's answer on
    /// the grids; a references request's decode side always demands the
    /// encoder there, as the first selection notes it.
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

    /// A retry keeps the first selection's reading of a references request's
    /// decode side: one that can be stripped prefers the decode worker with
    /// the encoder and falls back to the language-model-only one, and one
    /// that cannot takes no such fallback.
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

    /// A hinted request whose decode side is stripped pairs a prefill that
    /// applies the hints with a language-model-only decode that applies
    /// none: the references, hints included, reach the prefill alone, and
    /// the decode is served the prefill's media identity. Every check that
    /// weighs a candidate against the references keeps the exemption beside
    /// the hint demand: the candidate predicates, the post-selection
    /// backstop and a second ask for the decode.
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

    /// The exemption of a stripped references side is a vLLM
    /// language-model-only decode worker's alone, on NIXL, whose handoff
    /// always returns the prefill's media identity. Only the vLLM dispatch
    /// strips the side: an SGLang pair sends its decode worker the
    /// references, so a decode worker of that runtime that processes none
    /// stays out, as do a prefill worker and a decode worker with the
    /// encoder.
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

    /// An SGLang pair serves no stripped references side: a single-sample
    /// references request of a model that reads no grids, on a pool whose only decode worker
    /// runs as a language model and processes no references is refused at
    /// selection, as it was before the stripped side existed, and no
    /// reference reaches that worker.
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

    /// A failed pair's verdict counts a decode worker the request's stripped
    /// references side exempts as taking the references: a pool of
    /// language-model-only decode workers none of which is available answers
    /// as it would a text request, and a side that is not stripped is told
    /// that no decode worker processes references.
    #[test]
    fn a_stripped_refs_side_whose_decode_pool_is_down_is_answered_as_a_text_request() {
        let model_id = "test-model-stripped-refs-decode-down";
        let registry = Arc::new(WorkerRegistry::new());
        for (url, worker_type, labels) in [
            (
                "grpc://127.0.0.1:9030",
                WorkerType::Prefill,
                // A prefill that applies hints, so a hinted request's verdict
                // is the decode side's.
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
            // The decode worker is kept out, as a failed attempt's is.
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

    /// Encode/prefill/decode mode never serves a references request's decode
    /// side stripped to the prefill's media identity: whatever the model's
    /// spec says, its selection asks every worker the references reach to
    /// take them, first and on a retry, as it did before the spec's answer
    /// existed. Regular mode has no decode side to strip.
    #[tokio::test]
    async fn encode_prefill_decode_mode_keeps_the_references_predicate_on_its_decode_side() {
        let model_id = "test-model";
        let registry = stripped_refs_registry(model_id, true, Some(NIXL_CONNECTOR));
        let stage = |mode| {
            WorkerSelectionStage::new(
                Arc::clone(&registry),
                Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
                mode,
                None,
            )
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

        // The first selection's inputs: a single-sample references request
        // of a model that reads no grids sets the exemption, and the
        // snapshot's answer the dispatch reads, in prefill/decode mode only.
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
        );
        assert!(
            !inputs.media.accepts_refs(lmo_decode.as_ref()),
            "a decode worker that processes no references is no candidate"
        );

        // A retry of the mode reads the same snapshot and keeps the decode
        // side on the worker that takes the references.
        assert_eq!(
            reselected_refs_decode_workers(&epd, model_id, false)
                .await
                .ok(),
            Some(vec!["grpc://127.0.0.1:9021".to_string()])
        );
    }

    /// A request whose decode side needs a vision encoder pairs with a decode
    /// worker that has one (or gave no verdict) while the model has such a
    /// worker, instead of landing on one without it and being refused after
    /// selection; text and single-sample image requests still use every
    /// decode worker; and a model whose decode workers all lack the encoder
    /// is paired as it is, so dispatch names the gap.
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

        // No decode worker with the encoder: the pool is used as it is.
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

    /// Media references forwarded to the workers need the encoder on the
    /// decode side as well: among the workers that process references, the
    /// side pairs with one that has it.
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

    /// A retry re-selects under the demand the first selection recorded:
    /// the decode side stays on a worker with the encoder.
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

    /// The stage reads the demand off the request: an image whose decode side
    /// derives its positions from grid tensors selects a decode worker with
    /// the encoder, and the routing snapshot records the demand for retries;
    /// a single-sample image without grids uses the whole decode pool.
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

        // The same grids of a model whose language model reads none of them
        // (the spec's answer the intermediate carries): the whole decode
        // pool, and the answer kept for the dispatch.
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

    /// A request that reaches selection after waiting longer than the queue
    /// timeout inside the gateway is refused with the distinct 503 before any
    /// worker is read, terminal for the retry layer and with a back-off hint.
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

    /// Inside the bound selection runs as before; a stage without a timeout,
    /// or a request without an acceptance stamp, is never refused.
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

    /// A request's first selection takes the stamp; a later pipeline run of
    /// the same request (a Responses tool loop iteration carries the same
    /// meta) is not refused for the time the request spent generating and
    /// running tools, however long, while a new request that waited is. On
    /// the paused clock no time passes between a stamp and the selection
    /// that reads it, however loaded the host; only the sleeps advance it.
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

    /// A PD request that passes the check and then waits for prefill
    /// admission is held to the remaining budget: it leaves the prefill queue
    /// at the bound, refused, before a slot opens, and holds no claim.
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
                Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

    /// An admission that lands right at the bound gives its claim back: the
    /// step both disaggregated modes share refuses a request whose bound was
    /// reached while its admission ran, and drops the guard. The admission
    /// here is already settled, so the budget inside `admit_within_budget`
    /// never fires and only the step after it can refuse.
    #[tokio::test]
    async fn an_admission_that_lands_past_the_bound_is_refused_and_gives_its_claim_back() {
        let registry = Arc::new(WorkerRegistry::new());
        let prefill = worker("grpc://prefill-late:30000", WorkerType::Prefill);
        registry.register(Arc::clone(&prefill)).unwrap();
        let stage = pd_stage(
            Arc::clone(&registry),
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

    // ---- the refusal line of a drained pool -------------------------------------------------

    /// A model whose only worker is down is refused with the
    /// `no_available_workers` 503, marked as reported for the loggers
    /// downstream, and written at WARN exactly up to the per-second
    /// allowance of its own, never at ERROR: three ERROR lines per refusal
    /// made a client's retry loop against a drained pool a log storm, and a
    /// second model down at the same time still gets its own lines.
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

        // The stage's entry point marks and reports the refusal.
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

        // Under a throttle of its own (the process-wide one is shared with
        // every other test), the lines are exactly the allowance per model.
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

    /// A pair of a model that the policy spec in force binds no pair plan
    /// for is refused by the stage's entry point with a 501 under the
    /// cause's own code, with no retry hint, in words that name the cause,
    /// on a fleet whose every worker is open. It is marked as reported and
    /// written at WARN within the allowance, never at ERROR. Judged from the
    /// pools, the client read that every worker was unavailable and was told
    /// to come back in a second.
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
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        // A stock preset binds single requests alone.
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

    /// The refusal of one generate request for `test-model` by a stage in
    /// `mode` over `workers`, with the engine on under a policy spec that
    /// refuses so: a single request in the regular mode, a pair in the
    /// pair's.
    async fn refused_by_the_engine(
        mode: WorkerSelectionMode,
        refusing: Refusing,
        workers: &[Arc<dyn Worker>],
    ) -> Response {
        let registry = Arc::new(WorkerRegistry::new());
        for worker in workers {
            registry.register(Arc::clone(worker)).unwrap();
        }
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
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

    /// What the stage's entry point answers a single request by the
    /// engine's word, on a pool whose one worker is open. A model that the
    /// policy spec in force binds no single-request plan for is refused
    /// with a 501 under the cause's own code. A decision the engine refuses
    /// is a 500 under its own code. Neither carries a retry hint, and the
    /// retry layer replays neither. Judged from the pool, each read as
    /// every worker unavailable, with a retry hint. A filter of the spec
    /// that keeps nobody still reads so, and the refusal's line names the
    /// filter. A model nobody serves keeps its 404 under each spec, as the
    /// gateway's own selection answers it (`failure_from`, in
    /// `model_gateway/src/routers/common/placement.rs`). So does the 400
    /// of a request that no worker's window holds (`unheld_by`, in this
    /// file). For the 501 and the 500 the gateway's own selection has no
    /// like case: it reads no spec, and it has no engine to refuse. A
    /// policy of its own that picks nobody reads as unavailable on this
    /// route (`context_selection_failure`, in this file), and names
    /// nothing.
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

        // A request's own 400 keeps its rank ahead of the engine's word: the
        // one worker's window holds no request of three tokens.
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

    /// A retry's re-selection answers by the engine's word as the entry
    /// point does, by an argument of its own: a decision the engine refuses
    /// there is the 500, and a model no single-request plan binds is the
    /// 501. Judged from the pool, each read as every worker unavailable.
    /// The gateway's own selection has no like case for either.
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
            let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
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

    /// What the stage's entry point answers a pair by the engine's word,
    /// on a fleet whose every worker is open. A pair's decision the engine
    /// refuses is the 500 a single request's is, with no retry hint, and
    /// the retry layer does not replay it: judged from the pools, the
    /// decode's role read as unavailable, with a retry hint. A filter that
    /// keeps no prefill reads as unavailable, and the refusal's line names
    /// the filter and the side. The gateway's own pair selection has no
    /// like case for the first: it has no engine to refuse. For the second
    /// it names a policy that picked nobody (`pair_pass`, in
    /// `model_gateway/src/routers/common/placement.rs`), and no stage: it
    /// has none.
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

    /// A model nobody serves is refused with the `model_not_found` 404,
    /// marked as reported for the loggers downstream, and written at WARN
    /// within the per-second allowance, never at ERROR: a client retrying a
    /// wrong model name at once is the same storm as a drained pool.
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

        // The entry point marks and reports the refusal.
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

        // Under a throttle of its own, exactly the allowance of lines.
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

    /// A pair whose prefill pool is gone while its decode pool is registered
    /// (the prefill restarting) is refused, through the stage's own entry
    /// point, with the retryable 503 naming the missing role: not the 404 of
    /// a model nobody serves, and not a line that calls the registered role
    /// unhealthy. The other way round the same; a model with no role at all
    /// stays the 404.
    #[tokio::test]
    async fn a_pair_with_one_role_missing_is_refused_with_the_missing_role_not_as_an_unknown_model()
    {
        let stage_over = |registry: &Arc<WorkerRegistry>| {
            pd_stage(
                Arc::clone(registry),
                Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

        // No role at all: a model nobody serves.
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

    /// A limit's refusal of the policy spec is the placement's own answer,
    /// at the arm's first ask and at the ask made again: no pool explains
    /// it, and it is no wait. The stage hands on the answer it carries: the
    /// 429, its code and its hint.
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

    /// A pair placement the policy declined, or one every prefill is at its
    /// admission limit for, is refused with the 503's usual message for the
    /// client and the verdict as its line's reason, naming the policy and
    /// the role: the fixed "unavailable" message said the workers were down
    /// while the pool state on the same line showed them available.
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

        // Under Grand Central a decline may name no side: the line then
        // says the pair.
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

    /// The stage's `execute` future lives unboxed inside the pipeline's
    /// ingress future and is held to 2,048 bytes on 64-bit targets (1,744
    /// when the bound was set). It read 4,112 when the admission budget's
    /// two async wrappers each kept the admission they had moved on (three
    /// copies of a 1.1 KB future); returned as futures they hold it once. A
    /// field that grows the future past the bound needs its own read. A
    /// boxed future would read 16 bytes here, the size of its pointer.
    #[test]
    fn the_selection_stage_future_is_unboxed_and_bounded() {
        let registry = Arc::new(WorkerRegistry::new());
        let stage = WorkerSelectionStage::new(
            Arc::clone(&registry),
            Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

    /// One attempt's dispatch future (`execute_plan`'s) stays within the
    /// 2,048-byte bound the selection stage's future is held to: 1,288 bytes
    /// on 64-bit targets. The pipeline awaits it by value, so it sizes every
    /// attempt's future: that one read 7,280 bytes while the two
    /// disaggregated dispatches were awaited by value, and reads 1,528 with
    /// both boxed at their call. A dispatch that grows the future past the
    /// bound is boxed at its call or needs its own read.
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

    /// A pair Grand Central placed, held as a pair route holds it ahead of
    /// its prefill's send: one prefill and one decode on the KV transport
    /// `connector`, what the hearing stage heard, the selection under the
    /// runtime `runtime_type`, which the dispatch reads its shape from, and
    /// the prefill's load not yet sent. `decode_vision` is the decode
    /// worker's `supports_vision` label, none when `None`.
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
            prefill_admission::hold_unbounded,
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
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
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

    /// The dispatch context of one attempt over `workers`, a pair held with
    /// its prefill's load `ahead` of its send, with `client` for both sides.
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
        });
        ctx
    }

    /// A pair's request that is refused ahead of any send is heard as a
    /// release of both sides, with no dispatch and no end: the runtime's
    /// refusal and the sequential plan's, for one request and for a batch.
    /// Grand Central placed the pair, so the plan makes the decode's guards
    /// ahead of its send, one for each sub-request, and the dispatch that
    /// refuses the request has said neither side's send.
    #[tokio::test]
    async fn a_pair_refused_ahead_of_its_send_is_heard_as_a_release() {
        use smg_worker::identity::basic::MORIIO_CONNECTOR;

        use crate::routers::grpc::regular::stages::testing::mock_backend_client;

        let (client, engine) = mock_backend_client("m").await;
        let stage = regular_stage(Arc::new(WorkerRegistry::new()));
        // Each refusal by a pair that meets it: a runtime with no pair
        // protocol, and a decode whose connector the sequential plan refuses.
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

    /// The dispatch decides a pair's decode side by the answer the routing
    /// snapshot keeps: a request with grid tensors, or with media
    /// references, for a language-model-only decode is refused ahead of any
    /// send while the snapshot says the model's language model reads the
    /// grids, and goes out, its prefill sent, when the snapshot says it reads
    /// none of them.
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

    /// A batch of a pair Grand Central placed that goes out says each side's
    /// send once, behind its refusals: the decode's first, on the first of
    /// its guards, which the plan made ahead of that send, and then the
    /// prefill's. What the mock engine answers the sub-requests is no part
    /// of this: both words are said ahead of them.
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

    /// A decode request is built for the decode the first decision named.
    /// A second ask moves the pair to a decode that reads it alike alone:
    /// each difference here refuses the move.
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

    /// A request's sizes were checked against the first decode's context
    /// window. A decode the pair moves to holds a window no narrower, or
    /// states none.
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

    /// A decode request the dispatch strips of its references may move to
    /// another vLLM language-model-only decode worker, which processes none:
    /// the side takes the exemption every selection gives it. Without the
    /// exemption such a worker is no place for a request that keeps its
    /// references.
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

    /// A decode request can keep the media references its plan forwards. A
    /// decode the pair moves to takes them as every selection asks of a
    /// candidate: it processes references, on the side of the wire's
    /// pipeline pin. Each worker here reads the request as the first does.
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

    /// The decode a pair moves to behind its prefill's answer takes the
    /// references' per-item hints as every selection asks of a candidate: a
    /// first decode that applies them never moves to one that does not.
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

    /// A moved decode must also advertise `mm_item_detail` when the retained
    /// wire forwards per-item `detail`: a worker with `mm_item_hints` alone is
    /// rejected, while a plain wire still moves to it.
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

    /// Build a 2E+1P+1D SGLang managed EPD registry for encode-pool overload tests.
    fn prepared_epd_overload_fixture(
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
            Arc::new(PolicyRegistry::new(PolicyConfig::ConsistentHashing)),
            WorkerSelectionMode::EncodePrefillDecode,
            None,
        );
        (registry, stage, encoders)
    }

    #[test]
    fn epd_encode_overload_falls_back_when_shed_disabled() {
        let (registry, stage, encoders) = prepared_epd_overload_fixture(false);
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

    #[test]
    fn epd_encode_overload_sheds_when_shed_enabled() {
        let (registry, stage, encoders) = prepared_epd_overload_fixture(true);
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
    fn epd_encode_overload_fallback_ignores_incompatible_healthy_encoder() {
        let (registry, stage, encoders) = prepared_epd_overload_fixture(false);
        for encoder in &encoders {
            registry.set_worker_overloaded(encoder, true);
        }
        // Register a healthy vLLM push encoder that is capable of vision media but
        // incompatible with the SGLang P/D pair.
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

        // Case A: healthy compatible encoder + liveness-stalled prefill + incompatible
        // overloaded encoder must still succeed via `relaxed_pair` using the healthy encoder.
        let (registry, stage, _encoders) = prepared_epd_overload_fixture(false);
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

        // Case B: healthy compatible encoder (8970) + overloaded compatible encoder (8971)
        // + liveness-stalled prefill must select ONLY the healthy compatible encoder (8970),
        // never spilling to the overloaded one.
        let (registry_b, stage_b, encoders_b) = prepared_epd_overload_fixture(false);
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

    /// Plain-text requests (including multipart text-only chat) succeed on the
    /// prefill/decode pair with no encode assignments when zero encode workers
    /// are registered or when all encode workers are `NotReady` or
    /// overload-shed, while multimodal requests fail cleanly with `503`. Holds
    /// across SGLang `PreparedInput`, vLLM `Push`, and TokenSpeed `Rendezvous`,
    /// under both Classic and Grand Central InProcess placement.
    #[tokio::test]
    async fn epd_selection_serves_plain_text_and_rejects_multimodal_without_healthy_encode() {
        use openai_protocol::{chat::ChatCompletionRequest, worker::WorkerStatus};
        use smg_grand_central::document::AppliedSpec;

        use crate::{
            config::{
                types::{RoutingKeyOverrideConfig, RoutingMode},
                RouterConfig,
            },
            routers::{
                common::placement::tests::engine_on,
                grpc::common::stages::encode::{
                    plan_prepared_input, test_capability, test_components,
                },
            },
        };

        let make_policies = |grand_central: bool, overload_shed: bool| -> Arc<PolicyRegistry> {
            if !grand_central {
                return Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
            }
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
                worker_overload_shed: overload_shed,
                ..RouterConfig::default()
            };
            let document = config.policy_document().expect("epd policy document");
            let policies = PolicyRegistry::for_engine(
                PolicyConfig::RoundRobin,
                RoutingKeyOverrideConfig::default(),
            );
            engine_on(
                &policies,
                AppliedSpec::validate(&document).expect("valid epd document"),
            );
            Arc::new(policies)
        };

        #[derive(Clone, Copy, Debug)]
        enum EncodeCase {
            Absent,
            NotReady,
            OverloadShed,
        }

        let build_worker = |url: &str,
                            model: &str,
                            runtime: RuntimeType,
                            role: WorkerType,
                            status: WorkerStatus| {
            let mut builder = BasicWorkerBuilder::new(url)
                .model(ModelCard::new(model))
                .worker_type(role)
                .runtime_type(runtime)
                .connection_mode(ConnectionMode::Grpc)
                .status(status)
                .health_config(no_health_check())
                .label("supports_vision", "true");
            match runtime {
                RuntimeType::Sglang => {
                    let mut cap = test_capability(role, 1);
                    cap.embedding_backend = "mooncake".into();
                    builder = builder
                        .label("sglang_prepared", serde_json::to_string(&cap).unwrap())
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
                }
                RuntimeType::Vllm => {
                    let ec_role = match role {
                        WorkerType::Encode => "ec_producer",
                        WorkerType::Prefill => "ec_consumer",
                        _ => "",
                    };
                    builder = builder.label("supports_ec_transfer", "true");
                    if !ec_role.is_empty() {
                        builder = builder
                            .label("ec_role", ec_role)
                            .label("ec_connector", "ECCPUConnector");
                    }
                }
                RuntimeType::TokenSpeed => {}
                _ => panic!("test covers only EPD runtimes"),
            }
            Arc::new(builder.build()) as Arc<dyn Worker>
        };

        let model = "epd-no-encode-model";
        let runtimes = [
            (RuntimeType::Sglang, 8980u16),
            (RuntimeType::Vllm, 8983u16),
            (RuntimeType::TokenSpeed, 8986u16),
        ];

        for grand_central in [false, true] {
            for (runtime, base_port) in runtimes {
                for case in [
                    EncodeCase::Absent,
                    EncodeCase::NotReady,
                    EncodeCase::OverloadShed,
                ] {
                    let registry = Arc::new(WorkerRegistry::new());
                    let prefill_url = format!("grpc://127.0.0.1:{}", base_port + 1);
                    let decode_url = format!("grpc://127.0.0.1:{}", base_port + 2);
                    registry
                        .register(build_worker(
                            &prefill_url,
                            model,
                            runtime,
                            WorkerType::Prefill,
                            WorkerStatus::Ready,
                        ))
                        .unwrap();
                    registry
                        .register(build_worker(
                            &decode_url,
                            model,
                            runtime,
                            WorkerType::Decode,
                            WorkerStatus::Ready,
                        ))
                        .unwrap();

                    match case {
                        EncodeCase::Absent => {}
                        EncodeCase::NotReady => {
                            registry
                                .register(build_worker(
                                    &format!("grpc://127.0.0.1:{base_port}"),
                                    model,
                                    runtime,
                                    WorkerType::Encode,
                                    WorkerStatus::NotReady,
                                ))
                                .unwrap();
                        }
                        EncodeCase::OverloadShed => {
                            let enc = build_worker(
                                &format!("grpc://127.0.0.1:{base_port}"),
                                model,
                                runtime,
                                WorkerType::Encode,
                                WorkerStatus::Ready,
                            );
                            registry.register(Arc::clone(&enc)).unwrap();
                            registry.set_overload_shed(true);
                            registry.set_worker_overloaded(&enc, true);
                        }
                    }

                    let stage = WorkerSelectionStage::new(
                        Arc::clone(&registry),
                        make_policies(grand_central, matches!(case, EncodeCase::OverloadShed)),
                        WorkerSelectionMode::EncodePrefillDecode,
                        None,
                    );

                    // 1. Plain-text request selects P/D cleanly with no encode
                    //    assignments; under SGLang prepared-input, multipart
                    //    text-only chat also produces no prepared-input plan.
                    if runtime == RuntimeType::Sglang {
                        let chat_req: ChatCompletionRequest =
                            serde_json::from_value(serde_json::json!({
                                "model": model,
                                "messages": [{
                                    "role": "user",
                                    "content": [{"type": "text", "text": "Plain text multipart content"}]
                                }]
                            }))
                            .unwrap();
                        let chat_ctx = RequestContext::for_chat(
                            Arc::new(chat_req),
                            None,
                            model.to_string(),
                            test_components(),
                        );
                        assert!(
                            plan_prepared_input(&chat_ctx)
                                .expect("text-only plan succeeds")
                                .is_none(),
                            "multipart text-only chat must not create a prepared-input plan"
                        );
                    }
                    let mut ctx = prepared_ctx(Arc::clone(&registry), None);
                    ctx.input.model_id = model.to_string();
                    stage
                        .execute(&mut ctx)
                        .await
                        .expect("plain-text request must select P/D without healthy encode");
                    let selected = ctx.state.workers.as_ref().expect("selected workers");
                    assert!(
                        selected.encode_assignments().is_none(),
                        "plain-text selection must carry no encode assignments"
                    );
                    assert_eq!(selected.prefill_worker().unwrap().url(), prefill_url);
                    assert_eq!(selected.decode_worker().unwrap().url(), decode_url);

                    // 2. Multimodal request must fail cleanly with 503.
                    let mm_err = stage
                        .admit_encode_prefill_decode_workers(
                            model,
                            PlacementInputs::default(),
                            None,
                            &[vec![0x42]],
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
                            || {
                                let mut stated = EncodeStated::default();
                                stated.media.images = 1;
                                stated
                            },
                        )
                        .await
                        .err()
                        .unwrap_or_else(|| {
                            panic!(
                                "multimodal without healthy encode must fail \
                                 (gc={grand_central}, runtime={runtime:?}, case={case:?})"
                            )
                        });
                    assert_eq!(
                        mm_err.status(),
                        StatusCode::SERVICE_UNAVAILABLE,
                        "multimodal refusal must be 503 (gc={grand_central}, runtime={runtime:?})"
                    );
                }
            }
        }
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
