//! Worker placement shared by the HTTP and gRPC families.

use std::{
    borrow::Borrow,
    fmt,
    future::Future,
    num::NonZeroU16,
    pin::Pin,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use axum::{
    body::{Body, Bytes},
    http::{header::RETRY_AFTER, HeaderMap, HeaderName, HeaderValue, StatusCode},
    response::Response,
};
use http_body::{Body as HttpBody, Frame, SizeHint};
use rand::RngExt;
pub(crate) use smg_external_router::error::{
    HOLD_FULL_CODE, HOLD_TIMEOUT_CODE, POLICY_RATE_LIMIT_CODE,
};
#[cfg(test)]
use smg_grand_central::engine::{BINDING, PROFILE_OVERRIDE, TARGET_WORKER};
pub(crate) use smg_grand_central::{
    engine::Preemptible,
    tracking::{CountAtSend, Placed, PlacedPair, RequestEnd, SharedEnd, Stated, Unsent},
};
use smg_grand_central::{
    engine::{
        fingerprint, Asked, ByHost, Declined, DecodeAsked, Demands, EncodeItems, EncodeLists,
        Filter, InProcess, IssuedSession, LiftedVeto, LimitAmount, LocalOverflow, MediaCounts,
        OverlapSource, PairAdmission, PairLists, PairSide, Phase, PlaceRequest, Prompt, References,
        Refusal as EngineRefusal, RefusalBlock, RequestHold as EngineHold, SelectionClass,
        ShedReason, Ticket, TokenCharge, Turn, Unplaced, WorkerLists,
    },
    policies::consistent_hashing::LentRing,
    stages::NotOverloaded,
    tracking::{KeyRead, Placement, PlacementSide},
};
use smg_worker::{
    health::overload::{
        BRANCH_ALL_OVERLOADED_FALLBACK, BRANCH_ALL_STALLED_FALLBACK, STAGE_SELECTION,
    },
    identity::basic::{
        ConnectionMode, ConnectionModeExt, RuntimeType, Worker, WorkerLoadGuard, WorkerType,
    },
    registry::RoutingSnapshot,
    runtime::PoolRoutingSummary,
};
use tokio::time::{Instant as TokioInstant, Sleep};
use tracing::{debug, warn};

pub(crate) use super::place_request::stating;
use crate::{
    config::policy_document::extend_refusal_headers,
    engine_host::hash_ring::{HashRing, Unfilled},
    middleware::{
        shutdown_notice::shutting_down, sse_keepalive, ReportedRefusal, TenantRequestMeta,
        HEADER_X_SMG_PREEMPTED,
    },
    observability::{
        cache_trace,
        log_throttle::KeyedLogThrottle,
        metrics::{intern_model_label, metrics_labels, Metrics},
        selection_tag::{self, PickClass},
    },
    policies::{
        as_consistent_hashing, policy_filters_unavailable_workers,
        policy_misses_only_on_availability, policy_reads_hash_ring, ArmedSlot, LoadBalancingPolicy,
        NamedList, PolicyRegistry, SelectWorkerInfo, SinglePoolHold, SinglePoolHolds,
        UnderController,
    },
    routers::{
        common::{
            cache_namespace::{CacheNamespace, PrefillImagePrefix},
            header_utils,
            kv_transfer::is_moriio_worker,
            overload,
            pair_index::{LastList, PdPairIndex, PdWire},
            pd_admission,
            place_request::{
                attempt_number, named_profile, place_request, tried_ids, TriedIds, PROFILE_HEADER,
            },
            prefill_admission::{PrefillCandidateError, PrefillSelectionContext},
            retry::mark_non_retryable,
            snapshot::{
                EncodeColumns, ModelWorkerSnapshot, RoutingPool, WorkerRegistry, WorkerRegistryExt,
            },
        },
        error,
        grpc::{
            common::stages::pd_protocol::PdProtocol,
            utils::{error_reason_for_response, error_type_for_response},
        },
        http::{router::take_paid_admission, tenant_rate_limit::TenantCharge},
    },
};

/// Retry re-selection filters candidates to this (runtime, transport): the plan's proto flavor and
/// stop-resolution are wire-specific and cannot be rebuilt post-drop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WireConstraint {
    pub runtime: RuntimeType,
    pub connection: ConnectionMode,
    pub requires_media_refs: bool,
    pub pipeline: PipelinePin,
    pub hints: bool,
    pub detail: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PipelinePin {
    #[default]
    Any,
    Only,
    Never,
}

impl WireConstraint {
    pub(crate) fn admits(wire: Option<Self>, worker: &dyn Worker) -> bool {
        wire.is_none_or(|wire| RoutingSnapshot::wire_of(worker) == (wire.runtime, wire.connection))
    }
}

/// An explicit target under consistent hashing indexes the unfiltered candidate set and stays
/// strict, so the request waits for that worker instead of moving.
pub(crate) fn strict_target(policy: &dyn LoadBalancingPolicy, headers: Option<&HeaderMap>) -> bool {
    as_consistent_hashing(policy).is_some()
        && header_utils::extract_target_worker(headers).is_some()
}

pub(crate) fn admission_prefilters(
    policy: &dyn LoadBalancingPolicy,
    headers: Option<&HeaderMap>,
) -> bool {
    !strict_target(policy, headers)
}

pub(crate) type CandidateFilter<'a> = &'a (dyn Fn(&dyn Worker) -> bool + Sync);

pub(crate) type PairsAgain<'a> = &'a dyn Fn() -> Arc<PdPairIndex>;

#[derive(Clone, Copy, Default)]
pub(crate) struct PlacementInputs<'a> {
    pub text: Option<&'a str>,
    pub tokens: Option<&'a [u32]>,
    pub headers: Option<&'a HeaderMap>,
    /// Session key derived from the body's `rid`.
    pub rid_key: Option<&'a str>,
    pub rid: Option<&'a str>,
    pub cache_namespace: Option<CacheNamespace>,
    pub prefill_image_prefix: Option<&'a PrefillImagePrefix>,
    pub candidate_filter: Option<CandidateFilter<'a>>,
    /// A retry skips these engines while another available candidate is left; a pool with nothing
    /// else left is used whole.
    pub tried: &'a [String],
    /// The route's 0-based attempt. Ignored while `tried` is empty so a retry that tried nobody
    /// stays a first ask; `None` and `Some(0)` both fall back to counting `tried`.
    pub attempt: Option<u32>,
    pub hold: Option<&'a RequestHold>,
    pub asked_again: bool,
    pub missed: Option<&'a OnceLock<ByHost>>,
    pub paid_admission: Option<&'a Arc<str>>,
    pub paid_admission_kept: Option<&'a OnceLock<Arc<str>>>,
    pub one_decode_room: OneDecodeRoom,
}

/// The pairs on which a request can wait for a decode room: it takes one there, and no check behind
/// the pick can refuse the pair's workers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum OneDecodeRoom {
    #[default]
    Never,
    /// Several samples: the pairs whose dispatch does not split them.
    Sequential,
    Always,
}

#[derive(Default)]
pub(crate) struct Runs {
    ran: bool,
    missed: OnceLock<ByHost>,
}

impl<'a> PlacementInputs<'a> {
    pub(crate) fn at_run<'b>(self, runs: &'b mut Runs) -> PlacementInputs<'b>
    where
        'a: 'b,
    {
        let asked_again = std::mem::replace(&mut runs.ran, true) || self.asked_again;
        let inputs: PlacementInputs<'b> = self;
        PlacementInputs {
            asked_again,
            missed: Some(&runs.missed),
            ..inputs
        }
    }

    pub(crate) fn at_ask<'b>(self, runs: &'b Runs) -> PlacementInputs<'b>
    where
        'a: 'b,
    {
        let inputs: PlacementInputs<'b> = self;
        PlacementInputs {
            missed: Some(&runs.missed),
            ..inputs
        }
    }
}

pub(crate) enum Candidates {
    Shared(Arc<[Arc<dyn Worker>]>, Option<Arc<PoolRoutingSummary>>),
    Pinned(Vec<Arc<dyn Worker>>),
}

impl Candidates {
    pub(crate) fn of(
        snapshot: &ModelWorkerSnapshot,
        pool: RoutingPool,
        wire: Option<WireConstraint>,
    ) -> Self {
        let routing = snapshot.routing();
        let summary = match wire {
            None => routing.pool_summary(pool),
            Some(w) => routing.pool_on_summary(pool, w.runtime, w.connection),
        };
        Self::Shared(
            Arc::clone(drawn_list(snapshot, pool, wire)),
            summary.cloned(),
        )
    }

    pub(crate) fn as_slice(&self) -> &[Arc<dyn Worker>] {
        match self {
            Self::Shared(shared, _) => shared,
            Self::Pinned(pinned) => pinned,
        }
    }

    pub(crate) fn summary(&self) -> Option<&PoolRoutingSummary> {
        match self {
            Self::Shared(_, summary) => summary.as_deref(),
            Self::Pinned(_) => None,
        }
    }

    pub(crate) fn failure(&self, miss: SingleMiss, model: &str, shed: bool) -> PlacementFailure {
        miss_failure(miss, self.as_slice(), self.summary(), model, shed)
    }

    #[cfg(test)]
    fn shared(&self) -> Option<&Arc<[Arc<dyn Worker>]>> {
        match self {
            Self::Shared(shared, _) => Some(shared),
            Self::Pinned(_) => None,
        }
    }
}

fn drawn_list(
    snapshot: &ModelWorkerSnapshot,
    pool: RoutingPool,
    wire: Option<WireConstraint>,
) -> &Arc<[Arc<dyn Worker>]> {
    match wire {
        None => snapshot.pool(pool),
        Some(wire) => snapshot
            .routing()
            .pool_on(pool, wire.runtime, wire.connection),
    }
}

pub(crate) struct Narrowed<'a> {
    list: &'a Arc<[Arc<dyn Worker>]>,
    positions: Vec<usize>,
    workers: Vec<Arc<dyn Worker>>,
}

impl<'a> Narrowed<'a> {
    /// The workers of `list` at `positions`, which ascend: a policy finds a
    /// candidate by its position, and nothing downstream sorts them.
    fn at(list: &'a Arc<[Arc<dyn Worker>]>, positions: Vec<usize>) -> Self {
        debug_assert!(
            positions.is_sorted_by(|a, b| a < b),
            "a list's part is named in the list's order"
        );
        let workers = positions.iter().map(|&at| Arc::clone(&list[at])).collect();
        Self {
            list,
            positions,
            workers,
        }
    }

    pub(crate) fn of(
        list: &'a Arc<[Arc<dyn Worker>]>,
        mut keep: impl FnMut(&Arc<dyn Worker>) -> bool,
    ) -> Self {
        let mut positions = Vec::with_capacity(list.len());
        let mut workers = Vec::with_capacity(list.len());
        for (at, worker) in list.iter().enumerate() {
            if keep(worker) {
                positions.push(at);
                workers.push(Arc::clone(worker));
            }
        }
        Self {
            list,
            positions,
            workers,
        }
    }

    pub(crate) fn workers(&self) -> &[Arc<dyn Worker>] {
        &self.workers
    }

    fn position(&self, candidate: usize) -> usize {
        self.positions[candidate]
    }

    fn named(&self) -> NamedList<'_> {
        NamedList {
            list: self.list,
            positions: Some(&self.positions),
        }
    }

    /// Keeps the candidates `keep` accepts only when it accepts some and refuses some; otherwise
    /// they stay as they are.
    fn narrow_to(&mut self, mut keep: impl FnMut(&dyn Worker) -> bool) {
        let mut kept = 0;
        for at in 0..self.workers.len() {
            if keep(self.workers[at].as_ref()) {
                self.workers.swap(kept, at);
                self.positions.swap(kept, at);
                kept += 1;
            }
        }
        if kept > 0 && kept < self.workers.len() {
            self.workers.truncate(kept);
            self.positions.truncate(kept);
        }
    }
}

#[derive(Debug)]
pub(crate) enum PlacementFailure {
    NoCandidates,
    AllOverloaded(Response),
    Unavailable,
    PolicyDeclined(&'static str),
    NoCompatiblePair {
        prefill: Vec<String>,
        decode: Vec<String>,
        mismatches: Vec<String>,
    },
    PrefillAtCapacity,
    NoPlanBound(Response),
    DecisionFailed(Response),
    Refused(Response),
    ShedUnder(&'static str),
}

impl PrefillCandidateError for PlacementFailure {
    fn is_at_capacity(&self) -> bool {
        matches!(self, Self::PrefillAtCapacity)
    }
}

pub(crate) struct Pair {
    pub prefill: Arc<dyn Worker>,
    pub decode: Arc<dyn Worker>,
    pub runtime: RuntimeType,
}

impl From<Pair> for PlacedPair {
    #[inline(always)]
    fn from(pair: Pair) -> Self {
        Self::of(pair.prefill.into(), pair.decode.into(), pair.runtime)
    }
}

/// Which PD role a selection is for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WorkerRole {
    #[default]
    Single,
    Prefill,
    Decode,
}

impl WorkerRole {
    /// Prefix that namespaces sticky routing IDs per role; empty for `Single`.
    pub fn routing_id_prefix(self) -> &'static str {
        match self {
            WorkerRole::Single => "",
            WorkerRole::Prefill => "prefill:",
            WorkerRole::Decode => "decode:",
        }
    }
}

#[derive(Debug)]
pub(crate) struct PairFailure {
    pub role: WorkerRole,
    pub verdict: PlacementFailure,
}

impl PrefillCandidateError for PairFailure {
    fn is_at_capacity(&self) -> bool {
        self.verdict.is_at_capacity()
    }
}

/// An encoder can saturate before the pair is checked. Building the 503 counts a shed.
pub(crate) enum EngineMiss {
    Pair(Box<PairFailure>),
    Saturated(Option<RefusalBlock>),
}

impl EngineMiss {
    pub(crate) fn into_failure(self, model_id: &str) -> Box<PairFailure> {
        match self {
            Self::Pair(failure) => failure,
            Self::Saturated(block) => Box::new(PairFailure {
                role: WorkerRole::Decode,
                verdict: PlacementFailure::AllOverloaded(overload::selection_shed_with(
                    model_id,
                    block.as_ref(),
                )),
            }),
        }
    }
}

pub(crate) fn candidates(
    registry: &WorkerRegistry,
    model_id: &str,
    pool: RoutingPool,
    wire: Option<WireConstraint>,
) -> Candidates {
    Candidates::of(&registry.get_routing_snapshot(model_id), pool, wire)
}

/// `None` where no filter is stated or it refuses nobody: the candidates stay as drawn and nothing
/// is collected.
#[inline]
pub(crate) fn accepted_by(
    candidates: &[Arc<dyn Worker>],
    filter: Option<CandidateFilter<'_>>,
) -> Option<Vec<Arc<dyn Worker>>> {
    let accepts = filter?;
    let first = candidates.iter().position(|w| !accepts(w.as_ref()))?;
    let (passed, rest) = candidates.split_at(first);
    let rest = rest[1..].iter().filter(|w| accepts(w.as_ref()));
    Some(passed.iter().chain(rest).cloned().collect())
}

enum ModelRing<'a> {
    Unread,
    Own(&'a HashRing),
    Kept(Arc<HashRing>),
    Unfilled,
}

impl<'a> ModelRing<'a> {
    fn of(
        engine: &InProcess,
        policies: &PolicyRegistry,
        model_id: &str,
        generation: &'a ModelWorkerSnapshot,
        phases: &[Phase],
    ) -> Self {
        if !engine.needs_ring(phases) {
            return Self::Unread;
        }
        match generation.hash_ring() {
            Some(own) => Self::Own(own),
            None => Self::standing(policies.hash_ring_of(model_id, generation)),
        }
    }

    fn read(
        engine: &InProcess,
        policies: &PolicyRegistry,
        registry: &WorkerRegistry,
        model_id: &str,
        phases: &[Phase],
    ) -> Self {
        if !engine.needs_ring(phases) {
            return Self::Unread;
        }
        Self::standing(policies.hash_ring(registry, model_id))
    }

    fn standing(ring: Option<Arc<HashRing>>) -> Self {
        ring.map_or(Self::Unfilled, Self::Kept)
    }

    fn lent(&self) -> Option<&dyn LentRing> {
        match self {
            Self::Unread => None,
            Self::Own(ring) => Some(*ring),
            Self::Kept(ring) => Some(&**ring),
            Self::Unfilled => Some(&Unfilled),
        }
    }
}

static ENGINE_REFUSED_LOG: KeyedLogThrottle = KeyedLogThrottle::new(
    REFUSAL_LINES_PER_SECOND,
    REFUSAL_LOG_WINDOW,
    REFUSAL_LOG_MODELS,
);

fn report_unplaced(model_id: &str, unplaced: &Unplaced, placed_none: &'static str) {
    if let Unplaced::Refused(refused) = unplaced {
        if let Some(admitted) = ENGINE_REFUSED_LOG.admit(model_id) {
            warn!(
                model_id,
                ?refused,
                suppressed = admitted.suppressed,
                "Grand Central refused a decision"
            );
        }
    } else {
        debug!(model_id, ?unplaced, "{placed_none}");
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SingleMiss {
    Shed(&'static str),
    Unnamed(Option<Box<Unnamed>>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Unnamed {
    ClassicOverloaded,
    ClassicDeclined,
    Unbound,
    Profile,
    Refused,
    Overloaded(RefusalBlock),
    Typed(EngineRefusal, Option<RefusalDetails>),
    LostPoolShed(&'static str),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RefusalDetails {
    amount: Option<LimitAmount>,
    block: Option<RefusalBlock>,
}

impl SingleMiss {
    pub(crate) const UNSAID: Self = Self::Unnamed(None);

    fn unnamed(reason: Unnamed) -> Self {
        Self::Unnamed(Some(Box::new(reason)))
    }

    fn reason(&self) -> Option<&Unnamed> {
        match self {
            Self::Unnamed(reason) => reason.as_deref(),
            Self::Shed(_) => None,
        }
    }

    pub(crate) fn is_unbound(&self) -> bool {
        matches!(self.reason(), Some(Unnamed::Unbound))
    }

    pub(crate) fn is_typed(&self) -> bool {
        matches!(self.reason(), Some(Unnamed::Typed(..)))
    }

    pub(crate) fn is_shed(&self) -> bool {
        matches!(self, Self::Shed(_))
            || matches!(self.reason(), Some(Unnamed::Overloaded(_)))
            || self.shed_after_controller_wait().is_some()
    }

    pub(crate) fn shed_after_controller_wait(&self) -> Option<&'static str> {
        match self.reason() {
            Some(Unnamed::LostPoolShed(name)) => Some(name),
            _ => None,
        }
    }

    fn of(unplaced: &Unplaced) -> Self {
        Self::from_call(unplaced, None)
    }

    #[cold]
    fn from_held_call(miss: &Unplaced, details: Option<RefusalDetails>, lost: bool) -> Self {
        match Self::from_call(miss, details) {
            Self::Shed(name) if lost => Self::unnamed(Unnamed::LostPoolShed(name)),
            other => other,
        }
    }

    #[cold]
    pub(in crate::routers) fn from_call(miss: &Unplaced, details: Option<RefusalDetails>) -> Self {
        match (miss.refusal(), miss.declined(), miss) {
            (Some(refusal), _, _) => Self::unnamed(Unnamed::Typed(refusal, details)),
            (_, Some(Declined::Unbound), _) => Self::unnamed(Unnamed::Unbound),
            (_, Some(Declined::Profile), _) => Self::unnamed(Unnamed::Profile),
            (_, None, Unplaced::Shed { reason, .. }) if *reason == ShedReason::Saturated => {
                match details.and_then(|details| details.block) {
                    Some(block) => Self::unnamed(Unnamed::Overloaded(block)),
                    None => Self::Shed(NotOverloaded.name()),
                }
            }
            (_, _, Unplaced::Shed { emptied_by, .. }) => Self::Shed(emptied_by),
            (_, _, Unplaced::Refused(_)) => Self::unnamed(Unnamed::Refused),
            _ => Self::UNSAID,
        }
    }
}

const BY_ENGINE: &str = "engine";

fn engine_row(
    seen: Option<cache_trace::Observed>,
    policy: impl FnOnce() -> &'static str,
    picked: Option<&Arc<dyn Worker>>,
) {
    if let Some(seen) = seen {
        cache_trace::selection_of(policy(), BY_ENGINE, seen, picked);
    }
}

type RowSide = (crate::policies::Side, Phase);

const PREFILL_ROW: RowSide = (crate::policies::Side::Prefill, Phase::Prefill);

const DECODE_ROW: RowSide = (crate::policies::Side::Decode, Phase::Decode);

fn row_name(policies: &PolicyRegistry, side: Option<RowSide>, label: &'static str) -> &'static str {
    let for_its_side = side.is_some_and(|(_, own)| label == own.name());
    if policies.runs_supplied_document() || !(label.is_empty() || for_its_side) {
        return label;
    }
    side.map_or_else(
        || policies.policy_name(),
        |(side, _)| policies.side_policy_name(side),
    )
}

fn observe_match_ratio(blocks: u16, of: u16) {
    if of != 0 {
        Metrics::record_cache_aware_match_ratio(BY_ENGINE, f64::from(blocks) / f64::from(of));
    }
}

#[inline(never)]
fn observe_selection(worker: &Arc<dyn Worker>, class: SelectionClass) {
    let pick = PickClass {
        selection: BY_ENGINE,
        outcome: class.outcome.as_str(),
    };
    Metrics::record_worker_cache_aware_policy_branch(BY_ENGINE, class.branch.as_str());
    Metrics::record_selection_decision(pick);
    selection_tag::note(worker, pick);
}

#[inline]
fn count_key_read(read: KeyRead) {
    if read != KeyRead::NONE {
        count_key_source(read);
    }
}

#[inline(never)]
fn count_key_source(read: KeyRead) {
    let source = match read {
        KeyRead::HEADER => "header",
        KeyRead::REQUEST_ID => "rid",
        _ => return,
    };
    Metrics::record_routing_key_source(source);
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the placement's own arguments, the engine it asks and what the request states for it"
)]
fn placed_by_engine<'k, const COUNTED: bool>(
    engine: &'static InProcess,
    policies: &PolicyRegistry,
    model_id: &str,
    snapshot: &ModelWorkerSnapshot,
    pool: RoutingPool,
    ring: Option<&dyn LentRing>,
    wire: Option<WireConstraint>,
    inputs: &PlacementInputs<'_>,
    stated: Stated,
    answer: impl Into<Option<AskedSingle<'k>>>,
) -> Result<Placed, SingleMiss> {
    let places = {
        #[inline(always)]
        |request: &mut PlaceRequest<'_>| {
            // A realtime session's set-up writes no selection metric; no response of the gateway
            // bears its answer, so its request gives the lent value back and is issued no session
            // id.
            if !COUNTED {
                request.issued_session = None;
            }
            let held: Option<AskedSingle<'k>> = answer.into();
            let asked_had = held.as_ref().is_some_and(|asked| asked.1);
            let held = held.map(|asked| *asked.0);
            let wait = ask_wait(held.as_ref());
            let evidence = held.as_ref().map(|a| AskEvidence::of(a, asked_had));
            let request = &*request;
            let seen = cache_trace::observe(snapshot.pool(pool));
            let place = move || {
                consenting(engine, move || match held {
                    Some(_) => engine.place_by(request, held).0,
                    None => place_named(engine, request, inputs.headers),
                })
            };
            let (answer, selection) = if COUNTED {
                InProcess::with_selection(place)
            } else {
                (place(), None)
            };
            placed_of::<COUNTED>(
                policies,
                model_id,
                seen,
                answer,
                |miss| {
                    let empty = drawn_list(snapshot, pool, wire).is_empty();
                    let details = keep_miss(
                        request,
                        inputs.hold,
                        engine,
                        miss,
                        (wait, asked_had || !empty),
                    );
                    let lost = empty
                        && matches!(miss, Unplaced::Shed { reason: r, .. } if *r == ShedReason::NoEndpoints)
                        && lost_pool_after_wait(inputs.hold, evidence, controller_session(policies));
                    SingleMiss::from_held_call(miss, details, lost)
                },
            )
            .inspect(|placed| {
                count_fallback(request.lifted_veto());
                if let Some(class) = selection {
                    observe_selection(placed.worker(), class);
                }
            })
        }
    };
    let says = |placed: Result<Placed, SingleMiss>, issued: &IssuedSession<'_>| {
        placed.map(|placed| placed.issuing(issued))
    };
    with_single_request::<false, _>(
        engine, model_id, snapshot, pool, ring, wire, inputs, stated, places, says,
    )
}

#[inline(always)]
fn place_named<'a>(
    engine: &'static InProcess,
    request: &PlaceRequest<'a>,
    headers: Option<&HeaderMap>,
) -> Result<Placement<'a>, Unplaced> {
    match named_profile(engine, headers) {
        [] => engine.place(request),
        profile => engine.place_overriding(request, profile),
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the placement's own arguments, and the engine whose word says who is lent a value"
)]
fn with_single_request<const REALTIME: bool, R>(
    engine: &InProcess,
    model_id: &str,
    snapshot: &ModelWorkerSnapshot,
    pool: RoutingPool,
    ring: Option<&dyn LentRing>,
    wire: Option<WireConstraint>,
    inputs: &PlacementInputs<'_>,
    stated: Stated,
    with: impl FnOnce(&mut PlaceRequest<'_>) -> R,
    says: impl FnOnce(R, &IssuedSession<'_>) -> R,
) -> R {
    use std::cell::Cell;

    let own;
    let mut lent = snapshot.lent(pool);
    if lent.workers.is_empty() {
        own = smg_grand_central::engine::ListCell::default();
        lent.cell = &own;
    }
    let mut tried = TriedIds::new();
    if !inputs.tried.is_empty() {
        tried_ids(snapshot.routing(), pool, inputs.tried, &mut tried);
    }
    let lacking = Cell::new(None);
    let block = Cell::new(None);
    let lifted = Cell::new(LiftedVeto::None);
    let paid = Cell::new(inputs.paid_admission.map(Arc::clone));
    let mut request = place_request(
        model_id,
        WorkerLists::Single(lent),
        inputs,
        &tried,
        wire,
        stated,
    );
    if REALTIME {
        request.demands.realtime = true;
    }
    request.ring = ring;
    request.refusal_amount_kept = Some(&lacking);
    request.refusal_block_kept = Some(&block);
    request.lifted_veto_kept = Some(&lifted);
    if inputs.paid_admission.is_some() || inputs.paid_admission_kept.is_some() {
        request.paid_admission = Some(&paid);
    }
    request.ticket = inputs.hold.and_then(RequestHold::stated);
    let answer = if !REALTIME && engine.issues_session_ids() {
        let own_id = request.explain_id_header.unwrap_or_default();
        let issued = IssuedSession::over(request.headers, own_id);
        request.issued_session = Some(&issued);
        let answer = with(&mut request);
        says(answer, &issued)
    } else {
        with(&mut request)
    };
    if let Some(kept) = inputs.paid_admission_kept {
        if let Some(name) = paid.into_inner() {
            let _ = kept.set(name);
        }
    }
    answer
}

fn no_id<R>(answer: R, _: &IssuedSession<'_>) -> R {
    answer
}

#[inline(always)]
fn placed_of<const COUNTED: bool>(
    policies: &PolicyRegistry,
    model_id: &str,
    seen: Option<cache_trace::Observed>,
    answer: Result<Placement<'_>, Unplaced>,
    missed: impl FnOnce(&Unplaced) -> SingleMiss,
) -> Result<Placed, SingleMiss> {
    let placement = match &answer {
        Ok(placement) => placement,
        Err(unplaced) => {
            let miss = missed(unplaced);
            report_unplaced(model_id, unplaced, "Grand Central placed no worker");
            engine_row(seen, || row_name(policies, None, ""), None);
            return Err(miss);
        }
    };
    if COUNTED {
        let counted_under = if placement.profile.is_empty() {
            policies.policy_name()
        } else {
            placement.profile
        };
        Metrics::record_worker_selection(
            metrics_labels::WORKER_REGULAR,
            placement.worker.connection_mode().as_metric_label(),
            model_id,
            counted_under,
        );
    }
    let stated = placement.overlap;
    if stated.of != 0 && stated.source != OverlapSource::Map {
        observe_match_ratio(stated.blocks, stated.of);
    }
    count_key_read(placement.key_read()[0]);
    let named = || row_name(policies, None, placement.profile);
    engine_row(seen, named, Some(&placement.worker));
    match answer {
        Ok(placement) => Placed::try_from(placement).map_err(unexpected_pair),
        Err(unplaced) => Err(SingleMiss::of(&unplaced)),
    }
}

#[cold]
#[inline(never)]
fn unexpected_pair(placement: Placement<'_>) -> SingleMiss {
    debug_assert!(
        placement.decode.is_none(),
        "single placement answered with a decode worker"
    );
    SingleMiss::unnamed(Unnamed::Refused)
}

#[inline]
pub(crate) fn insert_issued_session(headers: &mut HeaderMap, placed: &Placed) {
    if let Some(IssuedHeader(name, value)) = issued_session_header(placed) {
        headers.insert(name, value);
    }
}

#[derive(Clone)]
pub(crate) struct IssuedHeader(pub HeaderName, pub HeaderValue);

#[inline]
pub(crate) fn issued_session_header(placed: &Placed) -> Option<IssuedHeader> {
    issued_header(placed, placed.issued_session_header()?)
}

#[inline(never)]
fn issued_header(placed: &Placed, under: &str) -> Option<IssuedHeader> {
    let value = HeaderValue::from_str(placed.issued_session()?).ok()?;
    Some(IssuedHeader(HeaderName::try_from(under).ok()?, value))
}

pub(crate) struct ArmedPoolHold<'a>(&'a RequestHold, &'a Arc<SinglePoolHolds>, Option<ArmedSlot>);

impl Drop for ArmedPoolHold<'_> {
    fn drop(&mut self) {
        if let Some(armed) = self.2.take() {
            if self.0.waits() {
                self.0.keep_pool_hold(self.1.keep(armed));
            } else {
                self.1.release(armed);
            }
        }
    }
}

/// Armed ahead of a routing snapshot read so an upkeep pass whose snapshot lost the originating
/// pool still finds this ask in [`SinglePoolHolds`] and withholds conflicting `Phase::Single` pools.
pub(crate) fn arm_pool_hold<'a>(
    hold: Option<&'a RequestHold>,
    policies: &'a PolicyRegistry,
    model_id: &str,
    pool: RoutingPool,
) -> Option<ArmedPoolHold<'a>> {
    let hold = hold.filter(|h| !h.has_pool_hold())?;
    let holds = policies.single_pool_holds();
    Some(ArmedPoolHold(hold, holds, Some(holds.arm(model_id, pool)?)))
}

pub(crate) fn arm_pair_hold<'a>(
    hold: Option<&'a RequestHold>,
    policies: &'a PolicyRegistry,
    model_id: &str,
    wire: PdWire,
) -> Option<ArmedPoolHold<'a>> {
    let hold = hold.filter(|h| !h.has_pool_hold())?;
    let holds = policies.single_pool_holds();
    Some(ArmedPoolHold(
        hold,
        holds,
        Some(holds.arm_pair(model_id, wire)?),
    ))
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the placement's own arguments, the engine it asks and what the request states for it"
)]
fn single_by_engine<const COUNTED: bool>(
    engine: &'static InProcess,
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pool: RoutingPool,
    wire: Option<WireConstraint>,
    inputs: PlacementInputs<'_>,
    stated: impl FnOnce() -> Stated,
) -> Result<Placed, SingleMiss> {
    let _pool_hold = arm_pool_hold(inputs.hold, policies, model_id, pool);
    let snapshot = registry.get_routing_snapshot(model_id);
    single_over_by_engine::<COUNTED>(
        engine, policies, model_id, &snapshot, pool, wire, inputs, stated, Unasked,
    )
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the placement's own arguments, the engine it asks and what the request states for it"
)]
fn single_of_by_engine<'k, const COUNTED: bool>(
    engine: &'static InProcess,
    policies: &PolicyRegistry,
    model_id: &str,
    snapshot: &ModelWorkerSnapshot,
    pool: RoutingPool,
    wire: Option<WireConstraint>,
    inputs: PlacementInputs<'_>,
    stated: impl FnOnce() -> Stated,
    answer: impl Into<Option<AskedSingle<'k>>>,
) -> Result<Placed, SingleMiss> {
    single_over_by_engine::<COUNTED>(
        engine, policies, model_id, snapshot, pool, wire, inputs, stated, answer,
    )
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the placement's own arguments, the engine it asks and what the request states for it"
)]
fn single_over_by_engine<'k, const COUNTED: bool>(
    engine: &'static InProcess,
    policies: &PolicyRegistry,
    model_id: &str,
    snapshot: &ModelWorkerSnapshot,
    pool: RoutingPool,
    wire: Option<WireConstraint>,
    inputs: PlacementInputs<'_>,
    stated: impl FnOnce() -> Stated,
    answer: impl Into<Option<AskedSingle<'k>>>,
) -> Result<Placed, SingleMiss> {
    let stated = stated();
    let ring = ModelRing::of(engine, policies, model_id, snapshot, &[Phase::Single]);
    let ring = ring.lent();
    placed_by_engine::<COUNTED>(
        engine, policies, model_id, snapshot, pool, ring, wire, &inputs, stated, answer,
    )
}

/// Asks `engine` for a request's copy: it writes none of the series of the live placements.
/// `None` routes over `RoutingPool::HttpRegular`; `Some(wire)` routes over
/// `RoutingPool::GrpcPipelineRegular` and filters only on `(wire.runtime, wire.connection)`: a
/// caller whose wire sets `requires_media_refs` must pass the media-ref filter in
/// `inputs.candidate_filter`.
pub(crate) fn with_copy_request<R>(
    engine: &'static InProcess,
    list: &ModelWorkerSnapshot,
    policies: &PolicyRegistry,
    (model_id, wire): (&str, Option<WireConstraint>),
    inputs: &PlacementInputs<'_>,
    stated: Stated,
    ask: impl FnOnce(&PlaceRequest<'_>) -> R,
) -> R {
    let pool = if wire.is_some() {
        RoutingPool::GrpcPipelineRegular
    } else {
        RoutingPool::HttpRegular
    };
    let ring = ModelRing::of(engine, policies, model_id, list, &[Phase::Single]);
    let (ring, ask) = (ring.lent(), |request: &mut PlaceRequest<'_>| ask(request));
    with_single_request::<false, _>(
        engine, model_id, list, pool, ring, wire, inputs, stated, ask, no_id,
    )
}

#[inline(always)]
pub(crate) fn select_single(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pool: RoutingPool,
    wire: Option<WireConstraint>,
    inputs: PlacementInputs<'_>,
    stated: impl FnOnce() -> Stated,
) -> Result<Placed, SingleMiss> {
    let own = OwnPlacer(policies.engine());
    own.select_single(registry, policies, model_id, pool, wire, inputs, stated)
}

/// Charges a request that goes to a provider's router in the rate limits of its admission, in this
/// gateway's own engine, or answers the refusal. No profile, hold or load limit is asked.
pub(crate) fn charge_provider(
    engine: Option<&InProcess>,
    headers: Option<&HeaderMap>,
    caller: &TenantRequestMeta,
    request: &impl TenantCharge,
    model: &str,
) -> Result<Option<TokenCharge>, Response> {
    use std::cell::{Cell, OnceCell};

    let Some(engine) = engine.filter(|engine| engine.limits_rates()) else {
        return Ok(None);
    };
    let (hint, text) = (OnceCell::new(), OnceCell::new());
    let paid = Cell::new(take_paid_admission(caller));
    let (amount, block) = (Cell::new(None), Cell::new(None));
    let mut asked = PlaceRequest::of(model, WorkerLists::None);
    if let Some(headers) = headers {
        asked.headers = headers;
    }
    // Stated under every spec: the charge alone reads the spec, once.
    asked.tenant_hash = fingerprint(caller.tenant_key().as_str().as_bytes());
    asked.paid_admission = Some(&paid);
    asked.refusal_amount_kept = Some(&amount);
    asked.refusal_block_kept = Some(&block);
    let prompt = || {
        let hinted = || header_utils::parse_routing_tokens_hint(headers);
        let mut prompt = Prompt::NONE;
        prompt.tokens = hint.get_or_init(hinted).as_deref();
        if prompt.tokens.is_none() {
            prompt.text = Some(text.get_or_init(|| request.routing_text()));
        }
        prompt
    };
    let size = || request.estimated_input_tokens(text.get().map(AsRef::as_ref));
    let refused = match engine.charge(&mut asked, prompt, size) {
        Ok(charge) => return Ok(charge),
        Err(refused) => refused,
    };
    let details = RefusalDetails {
        amount: asked.refusal_amount(),
        block: asked.refusal_block(),
    };
    let answer = refused.refusal();
    let answer = answer.and_then(|refusal| refusal_answer(refusal, Some(&details)));
    Err(answer.unwrap_or_else(|| decision_failed(model)))
}

#[derive(Clone, Copy)]
pub(crate) struct OwnPlacer(pub(crate) Option<&'static InProcess>);

impl OwnPlacer {
    #[inline(always)]
    pub(crate) fn decider(self, policies: &PolicyRegistry) -> Decider {
        if let Some(engine) = self.0 {
            if let Some(under) = policies.controller() {
                return Decider::Controller(Asking {
                    engine,
                    under,
                    wait: policies.controller_answer_wait(),
                    demands: Demands::default(),
                });
            }
        }
        Decider::Here(self)
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the placement's own arguments, behind the placer"
    )]
    pub(crate) fn select_single(
        self,
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model_id: &str,
        pool: RoutingPool,
        wire: Option<WireConstraint>,
        inputs: PlacementInputs<'_>,
        stated: impl FnOnce() -> Stated,
    ) -> Result<Placed, SingleMiss> {
        if let Some(engine) = self.0 {
            return single_by_engine::<true>(
                engine, registry, policies, model_id, pool, wire, inputs, stated,
            );
        }
        classic_single(registry, policies, model_id, pool, wire, inputs)
            .map(Placed::from)
            .map_err(ClassicMiss::into_single_miss)
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the placement's own arguments, behind the placer"
    )]
    pub(crate) fn select_single_uncounted(
        self,
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model_id: &str,
        pool: RoutingPool,
        inputs: PlacementInputs<'_>,
        stated: impl FnOnce() -> Stated,
        answer: Option<AskedSingle<'_>>,
    ) -> Option<Result<Placed, SingleMiss>> {
        let engine = self.0?;
        let Some(asked) = answer else {
            return Some(single_by_engine::<false>(
                engine, registry, policies, model_id, pool, None, inputs, stated,
            ));
        };
        let snapshot = registry.get_routing_snapshot(model_id);
        Some(single_of_by_engine::<false>(
            engine, policies, model_id, &snapshot, pool, None, inputs, stated, asked,
        ))
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the placement's own arguments, behind the placer"
    )]
    pub(crate) fn select_single_of(
        self,
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model_id: &str,
        snapshot: &ModelWorkerSnapshot,
        pool: RoutingPool,
        wire: Option<WireConstraint>,
        inputs: PlacementInputs<'_>,
        stated: impl FnOnce() -> Stated,
        answer: Option<AskedSingle<'_>>,
    ) -> Result<Placed, SingleMiss> {
        if let Some(engine) = self.0 {
            return match answer {
                None => single_of_by_engine::<true>(
                    engine, policies, model_id, snapshot, pool, wire, inputs, stated, Unasked,
                ),
                Some(asked) => single_of_by_engine::<true>(
                    engine, policies, model_id, snapshot, pool, wire, inputs, stated, asked,
                ),
            };
        }
        // Only a gateway that runs an engine asks; dropping the answer here gives the lease up.
        debug_assert!(
            answer.is_none(),
            "a placer with no engine is handed a controller's answer"
        );
        classic_single_of(registry, policies, model_id, snapshot, pool, wire, inputs)
            .map(Placed::from)
            .map_err(ClassicMiss::into_single_miss)
    }
}

#[inline(never)]
fn classic_single(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pool: RoutingPool,
    wire: Option<WireConstraint>,
    inputs: PlacementInputs<'_>,
) -> Result<Arc<dyn Worker>, ClassicMiss> {
    let snapshot = registry.get_routing_snapshot(model_id);
    classic_over(registry, policies, model_id, &snapshot, pool, wire, inputs)
}

#[cfg(not(test))]
#[inline]
const fn controller_wait(configured: Duration) -> Duration {
    configured
}

#[cfg(test)]
tokio::task_local! {
    static CASE_WAIT: Duration;
}

#[cfg(test)]
fn controller_wait(configured: Duration) -> Duration {
    CASE_WAIT.try_with(|wait| *wait).unwrap_or(configured)
}

/// The controller's in-process round trip can outlast five milliseconds on a loaded machine, and
/// the gateway's own engine would then decide the request.
#[cfg(test)]
pub(crate) async fn controller_answers_within<F: Future>(wait: Duration, case: F) -> F::Output {
    CASE_WAIT.scope(wait, case).await
}

pub(crate) enum Decider {
    Here(OwnPlacer),
    Controller(Asking),
}

impl Decider {
    pub(crate) fn requiring(mut self, demands: impl FnOnce() -> Demands) -> Self {
        if let Self::Controller(asking) = &mut self {
            asking.require(demands());
        }
        self
    }
}

pub(crate) struct Asking {
    engine: &'static InProcess,
    under: Arc<UnderController>,
    demands: Demands,
    wait: Duration,
}

fn apply_demands(request: &mut PlaceRequest<'_>, mut demands: Demands) {
    demands.runtime = request.demands.runtime;
    demands.realtime = request.demands.realtime;
    if request.demands.references != References::None {
        demands.references = request.demands.references;
    }
    request.demands = demands;
}

impl Asking {
    pub(crate) fn require(&mut self, demands: Demands) {
        self.demands = demands;
    }

    pub(crate) fn ask(
        &self,
        registry: &WorkerRegistry,
        model_id: &str,
        pool: RoutingPool,
        wire: Option<WireConstraint>,
        inputs: &PlacementInputs<'_>,
        stated: Stated,
    ) -> Ask<'_> {
        let snapshot = registry.get_routing_snapshot(model_id);
        self.ask_of(model_id, &snapshot, pool, wire, inputs, stated)
    }

    pub(crate) fn ask_realtime(
        &self,
        registry: &WorkerRegistry,
        model_id: &str,
        pool: RoutingPool,
        inputs: &PlacementInputs<'_>,
        stated: Stated,
    ) -> Ask<'_> {
        let snapshot = registry.get_routing_snapshot(model_id);
        single_ask::<true>(self, model_id, &snapshot, pool, None, inputs, stated)
    }

    pub(crate) fn ask_of(
        &self,
        model_id: &str,
        snapshot: &ModelWorkerSnapshot,
        pool: RoutingPool,
        wire: Option<WireConstraint>,
        inputs: &PlacementInputs<'_>,
        stated: Stated,
    ) -> Ask<'_> {
        single_ask::<false>(self, model_id, snapshot, pool, wire, inputs, stated)
    }

    #[inline(always)]
    pub(crate) fn placer(&self) -> OwnPlacer {
        OwnPlacer(Some(self.engine))
    }
}

pub(crate) type Ask<'k> = Pin<Box<dyn Future<Output = AskedSingle<'k>> + Send + 'k>>;

struct Unasked;

impl From<Unasked> for Option<AskedSingle<'_>> {
    fn from(_: Unasked) -> Self {
        None
    }
}

pub(crate) struct AskedSingle<'k>(Box<Asked<'k, ModelWorkerSnapshot>>, bool);

fn single_ask<'k, const REALTIME: bool>(
    asking: &'k Asking,
    model_id: &str,
    snapshot: &ModelWorkerSnapshot,
    pool: RoutingPool,
    wire: Option<WireConstraint>,
    inputs: &PlacementInputs<'_>,
    stated: Stated,
) -> Ask<'k> {
    let (engine, under) = (asking.engine, &*asking.under);
    let had_candidates = !drawn_list(snapshot, pool, wire).is_empty();
    let named = named_profile(engine, inputs.headers);
    let keyed = engine.needs_ring(&[Phase::Single]);
    // A single request's ask lends the lender of no worker too, the one a
    // model's first requests are lent: the ask reads places and no worker.
    let ring: Option<&dyn LentRing> = if keyed { Some(&Unfilled) } else { None };
    let since = Instant::now();
    let asks = |request: &mut PlaceRequest<'_>| {
        if request.asked_again {
            request.attempt = request.attempt.max(1);
        }
        apply_demands(request, asking.demands);
        engine.place_asked_with_cancel(
            &under.link,
            &under.objects,
            request,
            named,
            controller_wait(asking.wait),
            Some((since, |start| {
                Metrics::record_controller_ask("single", false, start.elapsed());
            })),
        )
    };
    let ask_inputs = PlacementInputs {
        paid_admission: None,
        paid_admission_kept: None,
        ..*inputs
    };
    let ask = with_single_request::<REALTIME, _>(
        engine,
        model_id,
        snapshot,
        pool,
        ring,
        wire,
        &ask_inputs,
        stated,
        asks,
        no_id,
    );
    Box::pin(async move {
        let asked = ask.await;
        if let Some(heard) = asked.heard() {
            Metrics::record_controller_ask("single", heard, since.elapsed());
        }
        AskedSingle(Box::new(asked), had_candidates)
    })
}

#[inline(never)]
fn classic_single_of(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    snapshot: &ModelWorkerSnapshot,
    pool: RoutingPool,
    wire: Option<WireConstraint>,
    inputs: PlacementInputs<'_>,
) -> Result<Arc<dyn Worker>, ClassicMiss> {
    classic_over(registry, policies, model_id, snapshot, pool, wire, inputs)
}

#[inline(always)]
fn classic_over(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    snapshot: &ModelWorkerSnapshot,
    pool: RoutingPool,
    wire: Option<WireConstraint>,
    inputs: PlacementInputs<'_>,
) -> Result<Arc<dyn Worker>, ClassicMiss> {
    // A placement pinned to its retained plan's wire draws the pool's part on
    // it unnamed: that part may be the pool's own list, and naming it would
    // share one rotation between a pool's placements and their retries.
    let list = drawn_list(snapshot, pool, wire);
    let named = wire.is_none().then_some(NamedList {
        list,
        positions: None,
    });
    select_among(registry, policies, model_id, list, named, inputs)
}

/// Three-variant classic miss so `Result<Arc<dyn Worker>, ClassicMiss>` keeps
/// `Option<Arc<dyn Worker>>`'s two-word ABI on the happy path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClassicMiss {
    Unsaid,
    AllOverloaded,
    Declined,
}

const _: () = assert!(
    size_of::<Result<Arc<dyn Worker>, ClassicMiss>>() == size_of::<Option<Arc<dyn Worker>>>()
);

impl ClassicMiss {
    #[cold]
    fn into_single_miss(self) -> SingleMiss {
        match self {
            Self::Unsaid => SingleMiss::UNSAID,
            Self::AllOverloaded => SingleMiss::unnamed(Unnamed::ClassicOverloaded),
            Self::Declined => SingleMiss::unnamed(Unnamed::ClassicDeclined),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Miss {
    AvailableNow,
    AllOverloaded,
    TargetDeclined,
    Declined,
}

fn select_among(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    candidates: &[Arc<dyn Worker>],
    whole: Option<NamedList<'_>>,
    inputs: PlacementInputs<'_>,
) -> Result<Arc<dyn Worker>, ClassicMiss> {
    let mut retry = false;
    loop {
        match select_pass(
            registry, policies, model_id, candidates, whole, inputs, retry,
        ) {
            Ok(selected) => return Ok(selected),
            Err(Miss::AvailableNow) if !retry => retry = true,
            Err(Miss::AllOverloaded) => return Err(ClassicMiss::AllOverloaded),
            Err(Miss::TargetDeclined) => return Err(ClassicMiss::Declined),
            Err(Miss::AvailableNow | Miss::Declined) => return Err(ClassicMiss::Unsaid),
        }
    }
}

fn target_worker_index(headers: Option<&HeaderMap>) -> Option<usize> {
    header_utils::extract_target_worker(headers)?
        .parse::<usize>()
        .ok()
}

fn target_declined(keeps_target: bool, headers: Option<&HeaderMap>, len: usize) -> bool {
    keeps_target && target_worker_index(headers).is_none_or(|i| i >= len)
}

#[derive(Clone, Copy)]
enum FallbackMode<'a> {
    Retry,
    Targeted(&'a Arc<dyn Worker>),
    Resolve { tried: &'a [String] },
}

#[derive(Clone, Copy)]
struct Fallback<'a> {
    mode: FallbackMode<'a>,
    read: overload::VetoRead,
}

fn select_pass(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    candidates: &[Arc<dyn Worker>],
    whole: Option<NamedList<'_>>,
    inputs: PlacementInputs<'_>,
    resolve_available: bool,
) -> Result<Arc<dyn Worker>, Miss> {
    let policy = policies.get_policy_or_default(model_id);

    let accepted = accepted_by(candidates, inputs.candidate_filter);
    let candidates = accepted.as_deref().unwrap_or(candidates);

    let mut info = SelectWorkerInfo {
        request_text: inputs.text,
        tokens: inputs.tokens,
        headers: inputs.headers,
        routing_key: policies.sticky_header_key(inputs.headers),
        rid_key: inputs.rid_key,
        cache_namespace: inputs.cache_namespace,
        hash_ring: policy_reads_hash_ring(policy.as_ref())
            .then(|| policies.hash_ring(registry, model_id))
            .flatten(),
        role: WorkerRole::Single,
        overload_lifted: false,
        named: None,
    };
    info.overload_lifted = !registry.overload_shed_enabled()
        && policy.routes_by_session_key(&info)
        && candidates
            .iter()
            .all(|w| *w.worker_type() == WorkerType::Regular);
    let eligible = |worker: &Arc<dyn Worker>| {
        if info.overload_lifted {
            worker.routing_state().eligible_ignoring_overload()
        } else {
            worker.is_available()
        }
    };

    // Hash policies use a weaker health predicate and keep the pre-filter.
    let filtered;
    let available: &[Arc<dyn Worker>] = if policy_filters_unavailable_workers(policy.as_ref()) {
        candidates
    } else {
        filtered = candidates
            .iter()
            .filter(|worker| eligible(worker))
            .cloned()
            .collect::<Vec<_>>();
        &filtered
    };
    // A strict target indexes this slice, so it is never narrowed: the retry goes back to the
    // targeted worker.
    let keeps_target = strict_target(policy.as_ref(), inputs.headers);
    let untried;
    let available: &[Arc<dyn Worker>] = if inputs.tried.is_empty() || keeps_target {
        available
    } else {
        untried = available
            .iter()
            .filter(|worker| eligible(worker) && !was_tried(worker.as_ref(), inputs.tried))
            .cloned()
            .collect::<Vec<_>>();
        if untried.is_empty() {
            available
        } else {
            &untried
        }
    };
    let mode = if resolve_available {
        FallbackMode::Resolve {
            tried: inputs.tried,
        }
    } else {
        FallbackMode::Retry
    };
    if available.is_empty() {
        let fallback = Fallback {
            mode,
            read: overload::VetoRead::Published,
        };
        return veto_fallback(
            registry, policies, &policy, model_id, candidates, &mut info, fallback,
        );
    }
    // The name goes with the list itself: whatever narrowed the candidates handed on a list at
    // another address, and nobody names that one.
    info.named = whole.filter(|named| std::ptr::eq(&named.list[..], available));

    let Some(idx) = policies.select_worker_for_model(&policy, model_id, available, &info) else {
        if keeps_target {
            let Some(targeted) =
                target_worker_index(inputs.headers).and_then(|idx| available.get(idx))
            else {
                return Err(Miss::TargetDeclined);
            };
            let fallback = Fallback {
                mode: FallbackMode::Targeted(targeted),
                read: overload::VetoRead::Live,
            };
            return veto_fallback(
                registry, policies, &policy, model_id, candidates, &mut info, fallback,
            );
        }
        if !(policy_misses_only_on_availability(policy.as_ref()) || info.overload_lifted) {
            return Err(Miss::Declined);
        }
        // Recover by the read the policy judged by: the allowlisted policies and a lifted veto
        // read `routing_state()`, the rest read live facts, so a lagging publish cannot hand
        // recovery a worker the policy just rejected.
        let read = if !policy_filters_unavailable_workers(policy.as_ref()) && !info.overload_lifted
        {
            overload::VetoRead::Live
        } else {
            overload::VetoRead::Published
        };
        let fallback = Fallback { mode, read };
        return veto_fallback(
            registry, policies, &policy, model_id, candidates, &mut info, fallback,
        );
    };
    let selected = available[idx].clone();
    if info.overload_lifted && !candidates.iter().any(|w| w.is_available()) {
        Metrics::record_worker_overload_fallback(STAGE_SELECTION);
        debug!(
            branch = BRANCH_ALL_OVERLOADED_FALLBACK,
            worker = selected.redacted_url(),
            model_id,
            "Veto fallback: a pool over the overload thresholds placed by session key"
        );
    }

    Metrics::record_worker_selection(
        metrics_labels::WORKER_REGULAR,
        selected.connection_mode().as_metric_label(),
        model_id,
        policy.name(),
    );

    Ok(selected)
}

#[cold]
fn veto_fallback(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    policy: &Arc<dyn LoadBalancingPolicy>,
    model_id: &str,
    candidates: &[Arc<dyn Worker>],
    info: &mut SelectWorkerInfo<'_>,
    fallback: Fallback<'_>,
) -> Result<Arc<dyn Worker>, Miss> {
    use overload::VetoOutcome;
    let outcome = overload::evaluate_veto_miss(
        candidates,
        model_id,
        STAGE_SELECTION,
        registry.overload_shed_enabled(),
        info.overload_lifted,
        matches!(
            fallback.mode,
            FallbackMode::Resolve { .. } | FallbackMode::Targeted(_)
        ),
        fallback.read,
    );
    let selected = match (outcome, fallback.mode) {
        (VetoOutcome::Steered(w), _) => w,
        (VetoOutcome::AvailableNow(picked, _), FallbackMode::Targeted(targeted)) => {
            match picked.into_iter().find(|w| Arc::ptr_eq(w, targeted)) {
                Some(worker) => worker,
                None => return Err(Miss::TargetDeclined),
            }
        }
        (VetoOutcome::AvailableNow(mut picked, any_unvetoed), FallbackMode::Resolve { tried }) => {
            let keeps_target = strict_target(policy.as_ref(), info.headers);
            if !tried.is_empty() && !keeps_target {
                let untried = |w: &Arc<dyn Worker>| !was_tried(w.as_ref(), tried);
                if picked.iter().any(untried) {
                    picked.retain(untried);
                }
            }
            info.named = None;
            let idx = crate::policies::with_pre_admitted(|| {
                policies.select_worker_for_model(policy, model_id, &picked, info)
            });
            let Some(idx) = idx else {
                return Err(
                    if target_declined(keeps_target, info.headers, picked.len()) {
                        Miss::TargetDeclined
                    } else {
                        Miss::Declined
                    },
                );
            };
            if info.overload_lifted && !any_unvetoed {
                Metrics::record_worker_overload_fallback(STAGE_SELECTION);
            }
            picked.swap_remove(idx)
        }
        (VetoOutcome::AllOverloaded, _) => return Err(Miss::AllOverloaded),
        (VetoOutcome::AvailableNow(..), FallbackMode::Retry) => return Err(Miss::AvailableNow),
        (VetoOutcome::Unavailable, _) => return Err(Miss::Declined),
    };
    Metrics::record_worker_selection(
        metrics_labels::WORKER_REGULAR,
        selected.connection_mode().as_metric_label(),
        model_id,
        policy.name(),
    );
    Ok(selected)
}

#[cfg(test)]
pub(crate) fn single_failure(
    registry: &WorkerRegistry,
    model_id: &str,
    pool: RoutingPool,
    wire: Option<WireConstraint>,
    miss: SingleMiss,
) -> PlacementFailure {
    let candidates = candidates(registry, model_id, pool, wire);
    miss_failure(
        miss,
        candidates.as_slice(),
        candidates.summary(),
        model_id,
        registry.overload_shed_enabled(),
    )
}

pub(crate) enum MissVerdict {
    AllOverloaded(Option<RefusalBlock>),
    Other(PlacementFailure),
}

pub(crate) fn miss_failure(
    miss: SingleMiss,
    candidates: &[Arc<dyn Worker>],
    summary: Option<&PoolRoutingSummary>,
    model_id: &str,
    shedding: bool,
) -> PlacementFailure {
    use MissVerdict::{AllOverloaded, Other};
    match classify_miss(miss, candidates, summary, model_id, shedding) {
        AllOverloaded(block) => {
            PlacementFailure::AllOverloaded(overload::selection_shed_with(model_id, block.as_ref()))
        }
        Other(failure) => failure,
    }
}

/// Empty pools take precedence, except for a held request shed over a pool emptied while it
/// waited; then policy verdicts. Only an unnamed miss consults worker flags and `shedding`.
pub(crate) fn classify_miss(
    miss: SingleMiss,
    candidates: &[Arc<dyn Worker>],
    summary: Option<&PoolRoutingSummary>,
    model_id: &str,
    shedding: bool,
) -> MissVerdict {
    use MissVerdict::{AllOverloaded, Other};
    use PlacementFailure::{
        DecisionFailed, NoCandidates, NoPlanBound, Refused, ShedUnder, Unavailable,
    };

    if candidates.is_empty() {
        return Other(
            miss.shed_after_controller_wait()
                .map_or(NoCandidates, ShedUnder),
        );
    }
    let by_pool = |stage: Option<&'static str>, saturated: bool| {
        if (saturated || shedding) && overload::selection_overloaded(candidates, summary, saturated)
        {
            AllOverloaded(None)
        } else {
            Other(stage.map_or(Unavailable, ShedUnder))
        }
    };
    match miss {
        SingleMiss::Shed(name) if name != NotOverloaded.name() => Other(ShedUnder(name)),
        SingleMiss::Shed(name) => by_pool(Some(name), true),
        SingleMiss::Unnamed(None) => by_pool(None, false),
        SingleMiss::Unnamed(Some(reason)) => match *reason {
            Unnamed::ClassicOverloaded => by_pool(None, true),
            Unnamed::ClassicDeclined => Other(Unavailable),
            Unnamed::Unbound => Other(NoPlanBound(no_plan_bound(model_id, "single-request"))),
            Unnamed::Profile => Other(Refused(unknown_profile())),
            Unnamed::Refused => Other(DecisionFailed(decision_failed(model_id))),
            Unnamed::Overloaded(block) => match by_pool(Some(NotOverloaded.name()), true) {
                AllOverloaded(_) => AllOverloaded(Some(block)),
                Other(failure) => Other(failure),
            },
            Unnamed::Typed(refusal, details) => refusal_answer(refusal, details.as_ref())
                .map_or_else(|| by_pool(None, false), |answer| Other(Refused(answer))),
            Unnamed::LostPoolShed(name) => Other(ShedUnder(name)),
        },
    }
}

pub(crate) fn failure_from(
    candidates: &[Arc<dyn Worker>],
    model_id: &str,
    shedding: bool,
) -> PlacementFailure {
    miss_failure(SingleMiss::UNSAID, candidates, None, model_id, shedding)
}

/// A pacing hint, not a recovery estimate: the breaker timeout and the health interval are far
/// longer, and the fleet may be back sooner.
pub(crate) const NO_AVAILABLE_WORKERS_RETRY_AFTER_SECS: u32 = 1;

/// The client-visible code of [`no_available_workers`], which the loggers
/// downstream recognise the refusal by.
pub(crate) const NO_AVAILABLE_WORKERS_CODE: &str = "no_available_workers";

/// The client-visible code of the refusal for a model whose registered
/// workers include none that processes media references, under a placement
/// that forwards a request's media to the worker: preparation's verdict over
/// the pool (`multimodal::resolve_mm_processing_for`) and worker selection's
/// backstop of it answer under this code.
pub(crate) const NO_MEDIA_REF_CAPABLE_WORKER_CODE: &str = "no_media_ref_capable_worker";

pub(crate) const NO_PLAN_BOUND_CODE: &str = "no_policy_plan_for_model";

/// Terminal for the retry layer: the verdict clears at the health interval or the breaker timeout,
/// never inside a backoff window.
pub(crate) fn no_available_workers(message: impl Into<String>) -> Response {
    let message = message.into();
    let reason = message.clone();
    no_available_workers_because(message, reason)
}

pub(crate) fn no_available_workers_because(
    message: impl Into<String>,
    reason: impl Into<String>,
) -> Response {
    let mut response = error::service_unavailable(NO_AVAILABLE_WORKERS_CODE, message.into());
    response
        .extensions_mut()
        .insert(RefusalReason(reason.into()));
    mark_non_retryable(&mut response);
    response.headers_mut().insert(
        RETRY_AFTER,
        HeaderValue::from(NO_AVAILABLE_WORKERS_RETRY_AFTER_SECS),
    );
    response
}

/// The 503 for a model whose registered workers include none that processes
/// media references, under worker-side media placement. A capability
/// verdict, not a pool state: terminal for the retry layer (what a worker
/// advertises does not change within a backoff window) and without a
/// `Retry-After` (a client's pacing fixes nothing here; the deployment's
/// configuration does). The message is the caller's; the line's reason is
/// the verdict.
pub(crate) fn no_media_ref_capable_worker(message: impl Into<String>) -> Response {
    let mut response = error::service_unavailable(NO_MEDIA_REF_CAPABLE_WORKER_CODE, message.into());
    response.extensions_mut().insert(RefusalReason(
        "no worker of the model processes media references".to_string(),
    ));
    mark_non_retryable(&mut response);
    response
}

const PAIR_BINDING_NOT_REACHED: &str = ". Where a pair's binding of the model stands behind a single binding that matches it, write the pair's binding first";

const EPD_BINDING_NOT_REACHED: &str = ". Where an epd binding of the model stands behind a single binding that matches it, write the epd binding first";

pub(crate) fn no_plan_bound(model_id: &str, plan: &'static str) -> Response {
    let mut message =
        format!("the policy spec in force binds no {plan} plan for model '{model_id}'");
    match plan {
        "pair" => message.push_str(PAIR_BINDING_NOT_REACHED),
        "encode" => message.push_str(EPD_BINDING_NOT_REACHED),
        _ => {}
    }
    let mut response = error::not_implemented(NO_PLAN_BOUND_CODE, message.clone());
    response.extensions_mut().insert(RefusalReason(message));
    response
}

pub(crate) const UNKNOWN_PROFILE_CODE: &str = "unknown_policy_profile";

pub(crate) fn unknown_profile() -> Response {
    let header = PROFILE_HEADER.as_str();
    let unknown = format!(
        "The policy spec in force cannot place this request under the profile it names in \
         {header}"
    );
    let mut response = error::bad_request(UNKNOWN_PROFILE_CODE, unknown);
    mark_non_retryable(&mut response);
    response
}

pub(crate) fn rate_limited(
    retry_after: Option<NonZeroU16>,
    details: Option<&RefusalDetails>,
) -> Response {
    let limited = "A rate limit of the policy spec in force refused this request";
    let message = match details.and_then(|details| details.amount) {
        Some(amount) => format!("{limited}: no room in its {}", amount.as_str()),
        None => limited.to_owned(),
    };
    let block = details.and_then(|details| details.block.as_ref());
    admission_error(POLICY_RATE_LIMIT_CODE, message, block, retry_after)
}

fn admission_error(
    code: &'static str,
    message: impl Into<String>,
    block: Option<&RefusalBlock>,
    retry_after: Option<NonZeroU16>,
) -> Response {
    let status = block.map_or(StatusCode::TOO_MANY_REQUESTS, RefusalBlock::status);
    let mut response = error::create_error(status, code, message);
    if let Some(block) = block {
        extend_refusal_headers(response.headers_mut(), block);
    }
    spec_refusal(response, retry_after)
}

/// A retry inside the gateway could count as a new arrival or bypass the limit.
fn spec_refusal(mut refusal: Response, retry_after: Option<NonZeroU16>) -> Response {
    mark_non_retryable(&mut refusal);
    if let Some(secs) = retry_after {
        let hint = HeaderValue::from(secs.get());
        refusal.headers_mut().insert(RETRY_AFTER, hint);
    }
    refusal
}

fn hold_full(retry_after: Option<NonZeroU16>, block: Option<&RefusalBlock>) -> Response {
    let full = "The hold this request would wait in is full";
    admission_error(HOLD_FULL_CODE, full, block, retry_after)
}

pub(crate) const PREEMPTED_CODE: &str = "policy_preempted";

pub(crate) fn preempted(retry_after: Option<NonZeroU16>) -> Response {
    let put_out = "A request of a higher priority band took this request's place";
    let mut refusal = error::service_unavailable(PREEMPTED_CODE, put_out);
    let marked = HeaderValue::from_static("true");
    refusal.headers_mut().insert(HEADER_X_SMG_PREEMPTED, marked);
    spec_refusal(refusal, retry_after)
}

fn refusal_answer(refusal: EngineRefusal, details: Option<&RefusalDetails>) -> Option<Response> {
    match refusal {
        EngineRefusal::Limit { retry_after } => Some(rate_limited(retry_after, details)),
        EngineRefusal::Full { retry_after } => {
            let block = details.and_then(|details| details.block.as_ref());
            Some(hold_full(retry_after, block))
        }
        EngineRefusal::Closed { retry_after } => Some(spec_refusal(shutting_down(), retry_after)),
        EngineRefusal::Preempted { retry_after } => Some(preempted(retry_after)),
        _ => None,
    }
}

#[derive(Clone, Copy)]
enum RelayOutcome {
    Pending(Option<DeferredOutcome>),
    Committed,
    Preempted,
    Requeued,
}

#[derive(Clone, Copy)]
enum DeferredOutcome {
    Duration(Duration),
    Error(&'static str, &'static str),
}

struct WatchedRoute {
    router_type: &'static str,
    backend_type: &'static str,
    connection_mode: &'static str,
    model: Arc<str>,
    endpoint: &'static str,
    deferred: Option<DeferredOutcome>,
    relay: Option<Arc<parking_lot::Mutex<RelayOutcome>>>,
}

tokio::task_local! {
    static PUT_OUT: (std::cell::Cell<bool>, std::cell::Cell<Option<Preemptible>>);
    static WATCHED_ROUTE: std::cell::Cell<Option<WatchedRoute>>;
    static RELAY_OUTCOME: Arc<parking_lot::Mutex<RelayOutcome>>;
}

/// Notes the labels of the request this task routes, so the preemption watch can count a put-out
/// once. Called by `Metrics::record_router_request`; outside a watch it does nothing.
pub(crate) fn note_router_request(
    router_type: &'static str,
    backend_type: &'static str,
    connection_mode: &'static str,
    model_id: &str,
    endpoint: &'static str,
) {
    let _ = WATCHED_ROUTE.try_with(|route| {
        route.set(Some(WatchedRoute {
            router_type,
            backend_type,
            connection_mode,
            model: intern_model_label(model_id),
            endpoint,
            deferred: None,
            relay: None,
        }));
    });
}

/// Single-slot deferral (`true`: held/preempted; `false`: unwatched/committed, caller records).
pub(crate) fn defer_router_duration(duration: Duration) -> bool {
    defer_outcome(DeferredOutcome::Duration(duration))
}

/// Single-slot deferral (`true`: held/preempted; `false`: unwatched/committed, caller records).
pub(crate) fn defer_router_error(error_type: &'static str, reason: &'static str) -> bool {
    defer_outcome(DeferredOutcome::Error(error_type, reason))
}

fn defer_outcome(outcome: DeferredOutcome) -> bool {
    let held = WATCHED_ROUTE
        .try_with(|route| {
            let Some(mut r) = route.take() else {
                return false;
            };
            // First error wins: `watch_attempt` polls the first frame ahead of `record_duration`.
            if !matches!(r.deferred, Some(DeferredOutcome::Error(..))) {
                r.deferred = Some(outcome);
            }
            route.set(Some(r));
            true
        })
        .unwrap_or(false);
    held || RELAY_OUTCOME
        .try_with(|slot| match &mut *slot.lock() {
            RelayOutcome::Committed => false,
            RelayOutcome::Preempted | RelayOutcome::Requeued => true,
            RelayOutcome::Pending(deferred) => {
                *deferred = Some(outcome);
                true
            }
        })
        .unwrap_or(false)
}

impl WatchedRoute {
    fn emit(self, outcome: DeferredOutcome) {
        match outcome {
            DeferredOutcome::Duration(d) => Metrics::record_router_duration(
                self.router_type,
                self.backend_type,
                self.connection_mode,
                &self.model,
                self.endpoint,
                d,
            ),
            DeferredOutcome::Error(kind, reason) => Metrics::record_router_error(
                self.router_type,
                self.backend_type,
                self.connection_mode,
                &self.model,
                self.endpoint,
                kind,
                reason,
            ),
        }
    }
}

fn emit_deferred_outcome() {
    if let Ok(Some(mut route)) = WATCHED_ROUTE.try_with(std::cell::Cell::take) {
        if let Some(slot) = route.relay.take() {
            let prev = std::mem::replace(&mut *slot.lock(), RelayOutcome::Committed);
            if let RelayOutcome::Pending(Some(outcome)) = prev {
                route.deferred = Some(outcome);
            }
        }
        if let Some(outcome) = route.deferred.take() {
            route.emit(outcome);
        }
    }
}

fn record_preempted_error(answer: &Response) {
    if let Ok(Some(route)) = WATCHED_ROUTE.try_with(std::cell::Cell::take) {
        if let Some(slot) = &route.relay {
            *slot.lock() = RelayOutcome::Preempted;
        }
        route.emit(DeferredOutcome::Error(
            error_type_for_response(answer),
            error_reason_for_response(answer),
        ));
    }
}

fn settle_watched_relay(state: RelayOutcome) {
    let _ = WATCHED_ROUTE.try_with(|route| {
        let Some(mut r) = route.take() else { return };
        let s = r.relay.take();
        let prev = s.map(|s| std::mem::replace(&mut *s.lock(), state));
        match (state, prev) {
            (RelayOutcome::Committed, Some(RelayOutcome::Pending(Some(o)))) => r.deferred = Some(o),
            (RelayOutcome::Committed, _) => {}
            _ => r.deferred = None,
        }
        route.set(Some(r));
    });
}

#[derive(Clone)]
pub(crate) struct RelaySlot(Arc<parking_lot::Mutex<RelayOutcome>>);

impl RelaySlot {
    pub(crate) fn is_requeued(&self) -> bool {
        matches!(*self.0.lock(), RelayOutcome::Requeued)
    }
}

pub(crate) fn relay_slot() -> Option<RelaySlot> {
    WATCHED_ROUTE
        .try_with(|route| {
            let mut r = route.take()?;
            let init = || Arc::new(parking_lot::Mutex::new(RelayOutcome::Pending(None)));
            let slot = Arc::clone(r.relay.get_or_insert_with(init));
            route.set(Some(r));
            Some(RelaySlot(slot))
        })
        .ok()?
}

pub(crate) fn in_relay_slot<F: Future>(slot: RelaySlot, f: F) -> impl Future<Output = F::Output> {
    RELAY_OUTCOME.scope(slot.0, f)
}

pub(crate) fn scope_relay_outcome<F: Future>(future: F) -> impl Future<Output = F::Output> {
    match relay_slot() {
        Some(slot) => futures_util::future::Either::Right(in_relay_slot(slot, future)),
        None => futures_util::future::Either::Left(future),
    }
}

#[inline(always)]
fn consenting<'a>(
    engine: &'static InProcess,
    placing: impl FnOnce() -> Result<Placement<'a>, Unplaced>,
) -> Result<Placement<'a>, Unplaced> {
    if !engine.can_preempt() || PUT_OUT.try_with(|(closed, _)| closed.get()).unwrap_or(true) {
        return placing();
    }
    let (placed, wait) = engine.preemptible(placing);
    PUT_OUT
        .try_with(|(closed, kept)| {
            closed.set(placed.is_ok());
            kept.set(wait);
        })
        .unwrap_or_default();
    placed
}

pub(crate) fn watched(
    policies: &PolicyRegistry,
    work: impl Future<Output = Response>,
) -> impl Future<Output = Response> {
    use futures_util::future::Either;

    if !policies.engine().is_some_and(InProcess::can_preempt) {
        return Either::Left(work);
    }
    Either::Right(watch(work))
}

pub(crate) fn watched_result<T>(
    policies: &PolicyRegistry,
    work: impl Future<Output = Result<Response, T>>,
) -> impl Future<Output = Result<Response, T>> {
    use futures_util::future::Either;

    if !policies.engine().is_some_and(InProcess::can_preempt) {
        return Either::Left(work);
    }
    Either::Right(watch(work))
}

trait Watched: Sized {
    fn from_answer(answer: Response) -> Self;
    fn into_answer(self) -> Result<Response, Self>;
}

impl Watched for Response {
    fn from_answer(answer: Response) -> Self {
        answer
    }

    fn into_answer(self) -> Result<Response, Self> {
        Ok(self)
    }
}

impl<T> Watched for Result<Response, T> {
    fn from_answer(answer: Response) -> Self {
        Ok(answer)
    }

    fn into_answer(self) -> Result<Response, Self> {
        self.map_err(Err)
    }
}

struct PrependedBody {
    first: Option<Result<Frame<Bytes>, axum::Error>>,
    inner: Body,
}

impl HttpBody for PrependedBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        if let Some(first) = this.first.take() {
            return std::task::Poll::Ready(Some(first));
        }
        Pin::new(&mut this.inner).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.first.is_none() && self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        let mut hint = self.inner.size_hint();
        if let Some(Ok(frame)) = &self.first {
            let len = frame.data_ref().map_or(0, |d| d.len() as u64);
            if let Some(upper) = hint.upper() {
                hint.set_upper(upper.saturating_add(len));
            }
            hint.set_lower(hint.lower().saturating_add(len));
        }
        hint
    }
}

fn prepend_frame(response: Response, first: Result<Frame<Bytes>, axum::Error>) -> Response {
    let first = Some(first);
    response.map(|inner| Body::new(PrependedBody { first, inner }))
}

struct PendingKeepAlive {
    deadline: TokioInstant,
    frame: Bytes,
    sleep: Option<Pin<Box<Sleep>>>,
}

impl PendingKeepAlive {
    fn poll_expired(&mut self, cx: &mut std::task::Context<'_>) -> Option<Bytes> {
        let sleep = self
            .sleep
            .get_or_insert_with(|| Box::pin(tokio::time::sleep_until(self.deadline)));
        let ready = sleep.as_mut().poll(cx).is_ready();
        ready.then(|| self.frame.clone())
    }
}

type FirstFrame = Result<Response, Box<(Response, Preemptible, Option<Unplaced>)>>;

struct PendingFirstFrame {
    pending: Option<(Response, Preemptible)>,
    keep_alive: Option<PendingKeepAlive>,
}

impl PendingFirstFrame {
    fn new(response: Response, wait: Preemptible) -> Self {
        let keep_alive =
            sse_keepalive::pending_for(&response).map(|(interval, frame)| PendingKeepAlive {
                deadline: TokioInstant::now() + interval,
                frame,
                sleep: None,
            });
        Self {
            pending: Some((response, wait)),
            keep_alive,
        }
    }

    fn preempted(response: Response, wait: Preemptible, u: Option<Unplaced>) -> Response {
        drop((response, wait));
        let refusal = u.map_or_else(|| preempted(Some(NonZeroU16::MIN)), preemption_answer);
        record_preempted_error(&refusal);
        refusal
    }

    fn commit(
        response: Response,
        wait: Preemptible,
        wrap: impl FnOnce(Response) -> Response,
        cx: &mut std::task::Context<'_>,
    ) -> FirstFrame {
        if wait.commit() {
            return Ok(wrap(response));
        }
        let put_out = poll_put_out(&wait, cx);
        Err(Box::new((response, wait, put_out)))
    }

    /// Races a body's first non-empty frame against preemption and SSE keep-alive before the head
    /// leaves, returning `Err` on eviction so callers can re-queue or answer 503.
    fn poll_eviction(&mut self, cx: &mut std::task::Context<'_>) -> std::task::Poll<FirstFrame> {
        use std::task::Poll;

        let pending = self.pending.take();
        #[expect(clippy::expect_used, reason = "polled only until Ready")]
        let (mut response, wait) = pending.expect("PendingFirstFrame polled after completion");
        let mut keep_alive = self.keep_alive.take();
        if let Some(put_out) = poll_put_out(&wait, cx) {
            return Poll::Ready(Err(Box::new((response, wait, Some(put_out)))));
        }
        if response.body().is_end_stream() {
            return Poll::Ready(Self::commit(response, wait, |r| r, cx));
        }
        loop {
            match Pin::new(response.body_mut()).poll_frame(cx) {
                Poll::Ready(Some(Ok(frame))) if frame.data_ref().is_some_and(Bytes::is_empty) => {}
                Poll::Ready(first) => {
                    let wrap = |r: Response| match first {
                        Some(first) => prepend_frame(r, first),
                        None => r.map(|_| Body::empty()),
                    };
                    return Poll::Ready(Self::commit(response, wait, wrap, cx));
                }
                Poll::Pending => {
                    if let Some(put_out) = poll_put_out(&wait, cx) {
                        return Poll::Ready(Err(Box::new((response, wait, Some(put_out)))));
                    }
                    if let Some(frame) = keep_alive.as_mut().and_then(|ka| ka.poll_expired(cx)) {
                        let wrap = |r| prepend_frame(r, Ok(Frame::data(frame)));
                        return Poll::Ready(Self::commit(response, wait, wrap, cx));
                    }
                    self.pending = Some((response, wait));
                    self.keep_alive = keep_alive;
                    return Poll::Pending;
                }
            }
        }
    }

    fn poll(&mut self, cx: &mut std::task::Context<'_>) -> std::task::Poll<Response> {
        use std::task::Poll::Ready;
        Ready(match std::task::ready!(self.poll_eviction(cx)) {
            Ok(r) => {
                emit_deferred_outcome();
                r
            }
            Err(ev) => Self::preempted(ev.0, ev.1, ev.2),
        })
    }
}

pub(crate) async fn await_first_frame(response: Response, wait: Preemptible) -> Response {
    let mut pending = PendingFirstFrame::new(response, wait);
    std::future::poll_fn(|cx| pending.poll(cx)).await
}

/// Holds the work once and polls it in place: an async block would keep the work beside the copy it
/// pins.
fn watch<W: Future<Output: Watched>>(work: W) -> impl Future<Output = W::Output> {
    use std::{
        cell::Cell,
        task::{Context, Poll},
    };

    pin_project_lite::pin_project! {
        #[project = WatchProj]
        enum Watch<W> {
            Work {
                #[pin]
                work: W,
            },
            FirstFrame {
                pending: Box<PendingFirstFrame>,
            },
            Done,
        }
    }

    impl<W: Future<Output: Watched>> Future for Watch<W> {
        type Output = W::Output;

        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            let work = match self.as_mut().project() {
                WatchProj::Work { work } => work,
                WatchProj::FirstFrame { pending } => {
                    let answer = std::task::ready!(pending.poll(cx));
                    self.set(Watch::Done);
                    return Poll::Ready(Watched::from_answer(answer));
                }
                #[expect(clippy::unreachable, reason = "Future::poll is not called after Ready")]
                WatchProj::Done => unreachable!("Watch polled after completion"),
            };
            let polled = work.poll(cx);
            let wait = PUT_OUT.try_with(|(_, kept)| kept.take()).ok().flatten();
            let put_out = match &wait {
                Some(wait) => std::pin::pin!(wait.preempted()).poll(cx),
                None => Poll::Pending,
            };
            match (put_out, polled) {
                (Poll::Ready(put_out), polled) => {
                    self.set(Watch::Done);
                    drop((polled, wait));
                    let answer = preemption_answer(put_out);
                    record_preempted_error(&answer);
                    Poll::Ready(Watched::from_answer(answer))
                }
                (Poll::Pending, Poll::Ready(ended)) => {
                    self.set(Watch::Done);
                    let (answer, wait) = match (wait, ended.into_answer()) {
                        (Some(wait), Ok(answer)) => (answer, wait),
                        (_, res) => {
                            emit_deferred_outcome();
                            return Poll::Ready(res.map_or_else(|e| e, Watched::from_answer));
                        }
                    };
                    let mut pending = PendingFirstFrame::new(answer, wait);
                    match pending.poll(cx) {
                        Poll::Ready(answer) => Poll::Ready(Watched::from_answer(answer)),
                        Poll::Pending => {
                            let pending = Box::new(pending);
                            self.set(Watch::FirstFrame { pending });
                            Poll::Pending
                        }
                    }
                }
                (Poll::Pending, Poll::Pending) => {
                    PUT_OUT
                        .try_with(|(_, kept)| kept.set(wait))
                        .unwrap_or_default();
                    Poll::Pending
                }
            }
        }
    }

    WATCHED_ROUTE.scope(
        Cell::new(None),
        PUT_OUT.scope((Cell::new(false), Cell::new(None)), Watch::Work { work }),
    )
}

pub(crate) fn preemption_answer(put_out: Unplaced) -> Response {
    let word = put_out.refusal();
    let answer = word.and_then(|word| refusal_answer(word, None));
    answer.unwrap_or_else(|| preempted(Some(NonZeroU16::MIN)))
}

pub(crate) fn take_preemptible() -> Option<Preemptible> {
    PUT_OUT.try_with(|(_, kept)| kept.take()).ok().flatten()
}

pub(crate) fn restore_preemptible(wait: Preemptible) -> Result<(), Preemptible> {
    let mut slot = Some(wait);
    let _ = PUT_OUT.try_with(|(closed, kept)| {
        closed.set(true);
        kept.set(slot.take());
    });
    slot.map_or(Ok(()), Err)
}

pub(crate) fn poll_preemptible(
    wait: &Preemptible,
    cx: &mut std::task::Context<'_>,
) -> Option<Response> {
    match std::pin::pin!(wait.preempted()).poll(cx) {
        std::task::Poll::Ready(put_out) => Some(preemption_answer(put_out)),
        std::task::Poll::Pending => None,
    }
}

fn poll_put_out(wait: &Preemptible, cx: &mut std::task::Context<'_>) -> Option<Unplaced> {
    use std::task::Poll;
    match std::pin::pin!(wait.preempted()).poll(cx) {
        Poll::Ready(u) => Some(u),
        Poll::Pending => None,
    }
}

fn evict<D>(
    policies: &PolicyRegistry,
    model_id: &str,
    pool: RoutingPool,
    dropped: D,
    u: Option<Unplaced>,
) -> Turning {
    use RelayOutcome::{Preempted, Requeued};
    let t = match (&u, policies.engine()) {
        (Some(Unplaced::Held(t)), Some(e)) => {
            let h = RequestHold::default();
            RequestHold::keep(Some(&h), e, *t, None, (None, false));
            drop(arm_pool_hold(Some(&h), policies, model_id, pool));
            turn(h, policies)
        }
        _ => None,
    };
    settle_watched_relay(if t.is_some() { Requeued } else { Preempted });
    drop(dropped);
    t.unwrap_or_else(|| {
        let ans = u.map_or_else(|| preempted(Some(NonZeroU16::MIN)), preemption_answer);
        Box::pin(std::future::ready(Err(ans)))
    })
}

pub(crate) async fn watch_attempt(
    policies: &PolicyRegistry,
    model_id: &str,
    pool: RoutingPool,
    wait: Option<Preemptible>,
    mut work: Pin<&mut impl Future<Output = Result<Option<Response>, Response>>>,
) -> Result<Result<Option<Response>, Response>, Turning> {
    use std::task::{Context, Poll, Waker};
    let Some(wait) = wait else {
        return Ok(work.await);
    };
    let out = std::future::poll_fn(|cx| {
        if let Some(u) = poll_put_out(&wait, cx) {
            return Poll::Ready(Err((None, u)));
        }
        match (work.as_mut().poll(cx), poll_put_out(&wait, cx)) {
            (p, Some(u)) => Poll::Ready(Err((Some(p), u))),
            (p, None) => p.map(Ok),
        }
    })
    .await
    .map_err(|(p, u)| evict(policies, model_id, pool, p, Some(u)))?;
    let committed = match out {
        Ok(Some(resp)) => {
            let mut p = PendingFirstFrame::new(resp, wait);
            let f = std::future::poll_fn(|cx| p.poll_eviction(cx)).await;
            Ok(Some(f.map_err(|ev| {
                evict(policies, model_id, pool, (ev.0, ev.1), ev.2)
            })?))
        }
        other if wait.commit() => other,
        other => {
            let u = poll_put_out(&wait, &mut Context::from_waker(Waker::noop()));
            return Err(evict(policies, model_id, pool, (other, wait), u));
        }
    };
    settle_watched_relay(RelayOutcome::Committed);
    Ok(committed)
}

/// Called ahead of work no later ask takes back. `false` where an arrival put the request out
/// first: the caller ends that work there, and the watch answers `preempted`; `true` otherwise.
pub(crate) fn committed() -> bool {
    let told = PUT_OUT.try_with(|(closed, kept)| {
        let wait = kept.take();
        let goes = wait.as_ref().is_none_or(Preemptible::commit);
        if goes {
            closed.set(true);
        } else {
            kept.set(wait);
        }
        goes
    });
    told.unwrap_or(true)
}

pub(crate) const DECISION_FAILED_CODE: &str = "grand_central_decision_failed";

pub(crate) fn decision_failed(model_id: &str) -> Response {
    let mut response = error::internal_error(
        DECISION_FAILED_CODE,
        format!(
            "Grand Central made no decision for model '{model_id}'. The fault is the gateway's \
             own."
        ),
    );
    mark_non_retryable(&mut response);
    response
}

pub(crate) fn shed_under(name: &str, side: Option<&str>) -> String {
    match side {
        Some(side) => {
            format!("Grand Central shed the pair under {name}, answered for its {side} side")
        }
        None => format!("Grand Central shed the request under {name}"),
    }
}

const WAIT_UNAVAILABLE: u64 = u64::MAX;

#[derive(Clone, Copy)]
pub(crate) struct AskEvidence {
    had: bool,
    busy_or_ended: bool,
    shed_no_endpoints: bool,
    session: Option<u64>,
}

impl AskEvidence {
    fn of<G: smg_worker::registry::Generation>(asked: &Asked<'_, G>, had: bool) -> Self {
        Self {
            had,
            busy_or_ended: matches!(asked.by_host(), Some(ByHost::Busy | ByHost::NoSession)),
            shed_no_endpoints: asked.shed_no_endpoints(),
            session: asked.session(),
        }
    }
}

pub(crate) fn lost_pool_after_wait(
    hold: Option<&RequestHold>,
    ask: Option<AskEvidence>,
    current: Option<u64>,
) -> bool {
    match hold
        .and_then(|h| h.held.get())
        .map_or(0, |h| h.wait.load(Ordering::Relaxed))
    {
        0 => ask.is_some_and(|a| {
            a.had
                && (a.busy_or_ended
                    || a.shed_no_endpoints
                    || a.session.is_some_and(|x| current != Some(x)))
        }),
        WAIT_UNAVAILABLE => true,
        w => {
            if ask.is_some_and(|a| !a.had && a.shed_no_endpoints && a.session == Some(w)) {
                // `w` shed a re-ask sent with no candidates: the list was already empty under `w`,
                // so no relist after a reconnect emptied it.
                return false;
            }
            match current {
                Some(c) => c != w || ask.and_then(|a| a.session).is_some_and(|s| s != w),
                None => !ask.is_some_and(|a| a.shed_no_endpoints && a.session == Some(w)),
            }
        }
    }
}

fn ask_wait<G: smg_worker::registry::Generation>(asked: Option<&Asked<'_, G>>) -> Option<u64> {
    let asked = asked?;
    (asked.unavailable().is_some() || asked.by_host().is_none())
        .then(|| asked.session().unwrap_or(WAIT_UNAVAILABLE))
}

pub(crate) fn controller_session(policies: &PolicyRegistry) -> Option<u64> {
    policies.controller().and_then(|under| under.link.session())
}

#[derive(Default)]
pub(crate) struct RequestHold {
    held: OnceLock<Box<Held>>,
}

#[derive(Default)]
struct Held {
    hold: EngineHold,
    block: Option<RefusalBlock>,
    new_block: OnceLock<Option<RefusalBlock>>,
    place: Option<tokio::sync::OwnedSemaphorePermit>,
    pool_hold: OnceLock<SinglePoolHold>,
    /// `0` = unmarked, `WAIT_UNAVAILABLE` = waited across unavailability, otherwise the non-zero
    /// `Link::session` that queued this request while candidates stood.
    wait: AtomicU64,
}

impl RequestHold {
    fn has_pool_hold(&self) -> bool {
        self.held.get().is_some_and(|h| h.pool_hold.get().is_some())
    }

    fn keep_pool_hold(&self, guard: SinglePoolHold) {
        if let Some(held) = self.held.get().filter(|h| h.hold.waits()) {
            let _ = held.pool_hold.set(guard);
        }
    }

    #[inline]
    pub(crate) fn stated(&self) -> Option<Ticket> {
        self.held.get()?.hold.stated()
    }

    /// A busy controller can return the same ticket with less time and no new block.
    #[cold]
    fn keep(
        lent: Option<&Self>,
        engine: &'static InProcess,
        ticket: Ticket,
        block: Option<RefusalBlock>,
        (wait, had): (Option<u64>, bool),
    ) {
        let lent = lent.map(|lent| {
            let held = lent.held.get_or_init(Box::default);
            let same = held.hold.stated().is_some_and(|old| old.id == ticket.id);
            if !same && !held.hold.waits() {
                drop(held.new_block.set(block));
            }
            if let Some(w) = wait.filter(|_| had) {
                let prev = held.wait.load(Ordering::Relaxed);
                if !(w == WAIT_UNAVAILABLE && prev != 0 && prev != WAIT_UNAVAILABLE) {
                    held.wait.store(w, Ordering::Relaxed);
                }
            }
            &held.hold
        });
        EngineHold::keep(lent, engine, &Unplaced::Held(ticket));
    }

    #[inline]
    pub(crate) fn waits(&self) -> bool {
        self.held.get().is_some_and(|held| held.hold.waits())
    }
}

#[cold]
fn keep_miss(
    request: &PlaceRequest<'_>,
    hold: Option<&RequestHold>,
    engine: &'static InProcess,
    miss: &Unplaced,
    wait: (Option<u64>, bool),
) -> Option<RefusalDetails> {
    let block = request.refusal_block();
    if let Unplaced::Held(ticket) = *miss {
        RequestHold::keep(hold, engine, ticket, block, wait);
        return None;
    }
    Some(RefusalDetails {
        amount: request.refusal_amount(),
        block,
    })
}

pub(crate) type Turning = Pin<Box<dyn Future<Output = Result<RequestHold, Response>> + Send>>;

/// Dropped ahead of its end, the engine's wait gives the ticket up.
#[inline]
pub(crate) fn turn(hold: RequestHold, policies: &impl Borrow<PolicyRegistry>) -> Option<Turning> {
    turning(hold.held.into_inner()?, policies.borrow())
}

/// At the gateway's cap the ticket is returned immediately, with a one-second hint because the
/// ticket carries no retry range.
#[cold]
#[inline(never)]
fn turning(mut held: Box<Held>, policies: &PolicyRegistry) -> Option<Turning> {
    if !held.hold.waits() {
        return None;
    }
    if let Some(block) = held.new_block.take() {
        held.block = block;
    }
    if held.place.is_none() {
        let Ok(place) = policies.wait_place() else {
            let full = hold_full(NonZeroU16::new(1), held.block.as_ref());
            return Some(Box::pin(std::future::ready(Err(full))));
        };
        held.place = place;
    }
    let wait = std::mem::take(&mut held.hold).turn()?;
    Some(Box::pin(async move {
        held.hold = wait
            .await
            .map_err(|end| hold_ended(end, held.block.as_ref()))?;
        Ok(RequestHold {
            held: OnceLock::from(held),
        })
    }))
}

fn hold_ended(ended: Turn, block: Option<&RefusalBlock>) -> Response {
    let (seconds, block) = match ended {
        Turn::Closed { retry_after_secs } => {
            return spec_refusal(shutting_down(), NonZeroU16::new(retry_after_secs));
        }
        Turn::Waited { retry_after_secs } => (retry_after_secs, block),
        _ => (1, None),
    };
    let waited = "The request waited its longest for a turn and got none";
    admission_error(HOLD_TIMEOUT_CODE, waited, block, NonZeroU16::new(seconds))
}

pub(crate) fn refusal_reason(response: &Response) -> Option<&str> {
    response
        .extensions()
        .get::<RefusalReason>()
        .map(|reason| reason.0.as_str())
}

pub(crate) fn no_compatible_pair(
    model: &str,
    mismatches: &[String],
    prefill: &[String],
    decode: &[String],
) -> Response {
    error::service_unavailable(
        "no_compatible_pd_pair",
        format!(
            "No prefill/decode pair for model '{model}' shares a KV transfer protocol (mismatch \
             on {mismatches:?}; prefill: {prefill:?}, decode: {decode:?})"
        ),
    )
}

fn admitted_pool(
    pool: &[Arc<dyn Worker>],
    wire: Option<WireConstraint>,
    inputs: &PlacementInputs<'_>,
) -> Vec<Arc<dyn Worker>> {
    if wire.is_none() && inputs.candidate_filter.is_none() {
        return pool.to_vec();
    }
    let narrowed = |workers: &[Arc<dyn Worker>], keep: &dyn Fn(&Arc<dyn Worker>) -> bool| {
        let kept: Vec<Arc<dyn Worker>> = workers.iter().filter(|w| keep(w)).cloned().collect();
        (!kept.is_empty()).then_some(kept)
    };
    let Some(on_wire) = narrowed(pool, &|w| WireConstraint::admits(wire, w.as_ref())) else {
        return pool.to_vec();
    };
    narrowed(&on_wire, &|w| {
        inputs
            .candidate_filter
            .is_none_or(|accepts| accepts(w.as_ref()))
    })
    .unwrap_or(on_wire)
}

pub(crate) const MODEL_NOT_FOUND_CODE: &str = "model_not_found";

#[derive(Clone, Debug)]
struct RefusalReason(String);

pub(crate) fn attach_refusal_reason(response: &mut Response, reason: impl Into<String>) {
    response
        .extensions_mut()
        .insert(RefusalReason(reason.into()));
}

pub(crate) const REFUSAL_LINES_PER_SECOND: u32 = 10;

pub(crate) const REFUSAL_LOG_WINDOW: Duration = Duration::from_secs(1);

pub(crate) const REFUSAL_LOG_MODELS: usize = 64;

const fn refusal_log_throttle() -> KeyedLogThrottle {
    KeyedLogThrottle::new(
        REFUSAL_LINES_PER_SECOND,
        REFUSAL_LOG_WINDOW,
        REFUSAL_LOG_MODELS,
    )
}

struct RefusalThrottles {
    no_available_workers: KeyedLogThrottle,
    model_not_found: KeyedLogThrottle,
    no_media_ref_capable_worker: KeyedLogThrottle,
    no_plan_bound: KeyedLogThrottle,
    overload_shed: KeyedLogThrottle,
}

impl RefusalThrottles {
    const fn new() -> Self {
        Self {
            no_available_workers: refusal_log_throttle(),
            model_not_found: refusal_log_throttle(),
            no_media_ref_capable_worker: refusal_log_throttle(),
            no_plan_bound: refusal_log_throttle(),
            overload_shed: refusal_log_throttle(),
        }
    }

    fn get(&self, kind: Refusal) -> &KeyedLogThrottle {
        match kind {
            Refusal::NoAvailableWorkers => &self.no_available_workers,
            Refusal::ModelNotFound => &self.model_not_found,
            Refusal::NoMediaRefCapableWorker => &self.no_media_ref_capable_worker,
            Refusal::NoPlanBound => &self.no_plan_bound,
            Refusal::OverloadShed => &self.overload_shed,
        }
    }
}

static REFUSAL_LOGS: RefusalThrottles = RefusalThrottles::new();

#[derive(Clone, Copy)]
pub(crate) struct RefusalSite<'a> {
    pub function: &'static str,
    pub mode: &'static str,
    pub pools: &'a [(&'static str, RoutingPool)],
    /// Read `model_index` only (never aliases), matching pre-resolved gRPC selection.
    pub canonical: bool,
}

#[derive(Clone, Copy)]
enum Refusal {
    NoAvailableWorkers,
    ModelNotFound,
    /// The model's workers process no media references, under a placement
    /// that forwards them ([`no_media_ref_capable_worker`]): a configuration
    /// verdict that holds until a capable worker registers, so it is keyed
    /// and capped like the pool's 503.
    NoMediaRefCapableWorker,
    NoPlanBound,
    OverloadShed,
}

impl Refusal {
    fn of(response: &Response) -> Option<Self> {
        match error::extract_error_code_from_response(response) {
            NO_AVAILABLE_WORKERS_CODE => Some(Self::NoAvailableWorkers),
            MODEL_NOT_FOUND_CODE => Some(Self::ModelNotFound),
            NO_MEDIA_REF_CAPABLE_WORKER_CODE => Some(Self::NoMediaRefCapableWorker),
            NO_PLAN_BOUND_CODE => Some(Self::NoPlanBound),
            overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE => Some(Self::OverloadShed),
            _ => None,
        }
    }

    fn under<R>(self, report: impl FnOnce(&KeyedLogThrottle) -> R) -> R {
        #[cfg(test)]
        if let Some(scope) = tests::refusal_log_scope() {
            return report(scope.throttles.get(self));
        }
        report(REFUSAL_LOGS.get(self))
    }

    fn message(self) -> &'static str {
        match self {
            Self::NoAvailableWorkers => "No available workers for model",
            Self::ModelNotFound => "No worker serves model",
            Self::NoMediaRefCapableWorker => "No worker processes media references for model",
            Self::NoPlanBound => "No plan of the policy spec in force for model",
            Self::OverloadShed => "Overload protection shed request for model",
        }
    }

    /// A 404's model is whatever name the client sent, so every unknown name shares one allowance.
    fn key(self, model_id: &str, registered: bool) -> &str {
        match self {
            Self::NoAvailableWorkers
            | Self::NoMediaRefCapableWorker
            | Self::NoPlanBound
            | Self::OverloadShed
                if registered =>
            {
                model_id
            }
            Self::NoAvailableWorkers
            | Self::NoMediaRefCapableWorker
            | Self::NoPlanBound
            | Self::OverloadShed
            | Self::ModelNotFound => "",
        }
    }
}

pub(crate) fn report_refusal(
    registry: &WorkerRegistry,
    site: RefusalSite<'_>,
    request_id: Option<&str>,
    model_id: &str,
    refusal: Response,
) -> Response {
    match Refusal::of(&refusal) {
        Some(kind) if refusal.extensions().get::<ReportedRefusal>().is_none() => {
            kind.under(|throttle| {
                report_refusal_under(throttle, registry, site, request_id, model_id, refusal)
            })
        }
        _ => refusal,
    }
}

enum RefusalCounts {
    LiveState,
    RoleLengths,
    Candidates(usize),
}

/// A missing role is known from membership alone. Keep the usual throttle and marker
/// without reading the health of every worker on the other side.
pub(crate) fn report_role_refusal(
    registry: &WorkerRegistry,
    site: RefusalSite<'_>,
    request_id: Option<&str>,
    model_id: &str,
    refusal: Response,
) -> Response {
    match Refusal::of(&refusal) {
        Some(kind) if refusal.extensions().get::<ReportedRefusal>().is_none() => {
            kind.under(|throttle| {
                report_refusal_with_counts(
                    throttle,
                    registry,
                    site,
                    request_id,
                    model_id,
                    RefusalCounts::RoleLengths,
                    refusal,
                )
            })
        }
        _ => refusal,
    }
}

pub(crate) fn report_candidate_overload_shed(
    registry: &WorkerRegistry,
    site: RefusalSite<'_>,
    model_id: &str,
    candidates: usize,
    refusal: Response,
) -> Response {
    match Refusal::of(&refusal) {
        Some(kind @ Refusal::OverloadShed)
            if refusal.extensions().get::<ReportedRefusal>().is_none() =>
        {
            kind.under(|throttle| {
                report_refusal_with_counts(
                    throttle,
                    registry,
                    site,
                    None,
                    model_id,
                    RefusalCounts::Candidates(candidates),
                    refusal,
                )
            })
        }
        _ => refusal,
    }
}

pub(crate) fn report_refusal_under(
    throttle: &KeyedLogThrottle,
    registry: &WorkerRegistry,
    site: RefusalSite<'_>,
    request_id: Option<&str>,
    model_id: &str,
    refusal: Response,
) -> Response {
    report_refusal_with_counts(
        throttle,
        registry,
        site,
        request_id,
        model_id,
        RefusalCounts::LiveState,
        refusal,
    )
}

fn report_refusal_with_counts(
    throttle: &KeyedLogThrottle,
    registry: &WorkerRegistry,
    site: RefusalSite<'_>,
    request_id: Option<&str>,
    model_id: &str,
    counts: RefusalCounts,
    mut refusal: Response,
) -> Response {
    let Some(kind) = Refusal::of(&refusal) else {
        return refusal;
    };
    let message = kind.message();
    refusal.extensions_mut().insert(ReportedRefusal);
    let snapshot = if site.canonical {
        registry.get_canonical_routing_snapshot(model_id)
    } else {
        registry.get_routing_snapshot(model_id)
    };
    let registered = matches!(
        kind,
        Refusal::NoAvailableWorkers
            | Refusal::NoMediaRefCapableWorker
            | Refusal::NoPlanBound
            | Refusal::OverloadShed
    ) && site
        .pools
        .iter()
        .any(|(_, pool)| !snapshot.pool(*pool).is_empty());
    let key = kind.key(model_id, registered);
    #[cfg(not(test))]
    let admitted = throttle.admit(key);
    #[cfg(test)]
    let admitted = match tests::refusal_log_now() {
        Some(now) => throttle.admit_at(key, now),
        None => throttle.admit(key),
    };
    if let Some(admitted) = admitted {
        let reason = refusal_reason(&refusal);
        // The model is the caller's text: as a string field it is written quoted, so a line break
        // in it never starts a line of its own.
        if matches!(kind, Refusal::OverloadShed) || matches!(counts, RefusalCounts::RoleLengths) {
            let pool = match counts {
                RefusalCounts::Candidates(candidates) => {
                    let role = site.pools.first().map_or("regular", |(role, _)| *role);
                    ShedPoolState {
                        roles: vec![(role, candidates)],
                    }
                }
                RefusalCounts::LiveState | RefusalCounts::RoleLengths => {
                    ShedPoolState::of(&snapshot, site.pools)
                }
            };
            warn!(
                function = site.function,
                request_id = request_id,
                mode = %site.mode,
                model_id = model_id,
                reason = reason,
                workers = pool.workers(),
                pool = %pool,
                suppressed = admitted.suppressed,
                "{message}"
            );
        } else {
            let pool = PoolState::of(&snapshot, site.pools);
            warn!(
                function = site.function,
                request_id = request_id,
                mode = %site.mode,
                model_id = model_id,
                reason = reason,
                workers = pool.workers(),
                available = pool.available(),
                pool = %pool,
                suppressed = admitted.suppressed,
                "{message}"
            );
        }
    }
    refusal
}

struct ShedPoolState {
    roles: Vec<(&'static str, usize)>,
}

impl ShedPoolState {
    fn of(snapshot: &ModelWorkerSnapshot, pools: &[(&'static str, RoutingPool)]) -> Self {
        Self {
            roles: pools
                .iter()
                .map(|(role, pool)| (*role, snapshot.pool(*pool).len()))
                .collect(),
        }
    }

    fn workers(&self) -> usize {
        self.roles.iter().map(|(_, count)| *count).sum()
    }
}

impl fmt::Display for ShedPoolState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, (role, count)) in self.roles.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{role} {count}")?;
        }
        Ok(())
    }
}

struct PoolState {
    roles: Vec<RoleState>,
}

struct RoleState {
    role: &'static str,
    workers: usize,
    healthy: Option<usize>,
    available: Option<usize>,
}

impl PoolState {
    fn of(snapshot: &ModelWorkerSnapshot, pools: &[(&'static str, RoutingPool)]) -> Self {
        PoolState {
            roles: pools
                .iter()
                .map(|(role, pool)| {
                    let workers = snapshot.pool(*pool);
                    let summary = snapshot.routing().pool_summary(*pool);
                    let kept =
                        summary.and_then(|kept| kept.try_snapshot()?.healthy_and_available());
                    let nobody = workers.is_empty().then_some((0, 0));
                    let (healthy, available) = kept.or(nobody).unzip();
                    RoleState {
                        role,
                        workers: workers.len(),
                        healthy,
                        available,
                    }
                })
                .collect(),
        }
    }

    fn workers(&self) -> usize {
        self.roles.iter().map(|role| role.workers).sum()
    }

    fn available(&self) -> Option<usize> {
        self.roles.iter().map(|role| role.available).sum()
    }
}

impl fmt::Display for PoolState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // A count that only a read of each worker would tell is written as not known.
        let text = |count: Option<usize>| count.map_or_else(|| "?".to_owned(), |n| n.to_string());
        for (i, role) in self.roles.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            let (healthy, available) = (text(role.healthy), text(role.available));
            write!(
                f,
                "{} {available}/{} available ({healthy} healthy)",
                role.role, role.workers
            )?;
        }
        Ok(())
    }
}

fn relaxed_pair(
    registry: &WorkerRegistry,
    model_id: &str,
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    prefill_capacity: Option<&PrefillSelectionContext<'_>>,
    inputs: &PlacementInputs<'_>,
    failed_pool: &[Arc<dyn Worker>],
) -> Option<Result<Pair, Box<PairFailure>>> {
    let shedding = registry.overload_shed_enabled();
    if !overload::all_vetoed(failed_pool) || (shedding && overload::all_overloaded(failed_pool)) {
        return None;
    }
    let eligible = |w: &Arc<dyn Worker>, takes: &dyn Fn(_) -> bool| {
        let state = overload::live_routing_state(w.as_ref());
        state.healthy
            && state.can_execute
            && WireConstraint::admits(wire, w.as_ref())
            && inputs
                .candidate_filter
                .is_none_or(|accepts| accepts(w.as_ref()))
            && takes(state)
    };
    let mut rng = rand::rng();
    let mut search = |routable: &dyn Fn(&Arc<dyn Worker>) -> bool| {
        let mut best: Option<(Arc<dyn Worker>, Arc<dyn Worker>)> = None;
        let mut tied = 0u32;
        for (i, prefill) in pairs.prefill.iter().enumerate() {
            if !routable(prefill) {
                continue;
            }
            let Some(decode) = overload::least_loaded_uniform(
                pairs.partners[i].iter().filter(|d| routable(d)),
                &mut rng,
            ) else {
                continue;
            };
            let loads = (prefill.load(), decode.load());
            match best.as_ref().map(|(p, d)| (p.load(), d.load())) {
                Some(best_loads) if loads > best_loads => {}
                Some(best_loads) if loads == best_loads => {
                    tied += 1;
                    if rng.random_range(0..=tied) == 0 {
                        best = Some((Arc::clone(prefill), Arc::clone(decode)));
                    }
                }
                _ => {
                    best = Some((Arc::clone(prefill), Arc::clone(decode)));
                    tied = 0;
                }
            }
        }
        best
    };
    let overloaded_first = (!shedding)
        .then(|| search(&|w| eligible(w, &|state| !state.stalled)))
        .flatten();
    let ((prefill, decode), branch) = match overloaded_first {
        Some(pair) => (pair, BRANCH_ALL_OVERLOADED_FALLBACK),
        None => (
            search(&|w| eligible(w, &|state| !(shedding && state.overloaded)))?,
            BRANCH_ALL_STALLED_FALLBACK,
        ),
    };
    if prefill_capacity.is_some_and(|capacity| !capacity.has_capacity(&prefill)) {
        return Some(Err(Box::new(PairFailure {
            role: WorkerRole::Prefill,
            verdict: PlacementFailure::PrefillAtCapacity,
        })));
    }
    if branch == BRANCH_ALL_OVERLOADED_FALLBACK {
        Metrics::record_worker_overload_fallback(STAGE_SELECTION);
    } else {
        Metrics::record_worker_liveness_fallback(STAGE_SELECTION);
    }
    debug!(
        branch,
        prefill = %prefill.redacted_url(),
        decode = %decode.redacted_url(),
        model_id,
        "Veto fallback"
    );
    let runtime = prefill.metadata().spec.runtime_type;
    Some(Ok(Pair {
        prefill,
        decode,
        runtime,
    }))
}

/// `admitted` is asked only of a worker whose state stands: a route's rule can take a lock.
fn pairs_over_vetoes(
    shedding: bool,
    pairs: &PdPairIndex,
    admitted: impl Fn(&Arc<dyn Worker>) -> bool,
) -> bool {
    let stands = |w: &Arc<dyn Worker>| {
        overload::scan_step();
        overload::routable_but_for_veto(w.as_ref())
            && !(shedding && w.is_overloaded())
            && admitted(w)
    };
    if !pairs.decode_pool.iter().any(&stands) {
        return false;
    }
    pairs
        .prefill
        .iter()
        .zip(&pairs.partners)
        .any(|(prefill, partners)| stands(prefill) && partners.iter().any(&stands))
}

pub(super) fn was_tried(worker: &dyn Worker, tried: &[String]) -> bool {
    tried.iter().any(|engine| engine == worker.base_url())
}

/// The list counts the engines the request tried, which a placement reads as its retry number
/// where the route states no `attempt` (a pair's, half of it rounded up).
pub(crate) fn note_tried(tried: &mut Vec<String>, engine: &str) {
    if !tried.iter().any(|noted| noted == engine) {
        tried.push(engine.to_string());
    }
}

/// Outcome of a `pd-pair` selection when bidirectional local overflow
/// (`plans.pd-pair.overflow`) is enabled: either a normal disaggregated pair or
/// a single worker serving the request locally without KV transfer.
pub(crate) enum PlacedPdSelection {
    Pair(PlacedPair),
    Local(Placed),
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the pair placement's own arguments, and what the request states for the engine"
)]
pub(crate) fn select_pair(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    prefill_capacity: Option<&PrefillSelectionContext<'_>>,
    inputs: PlacementInputs<'_>,
    stated: impl FnOnce() -> Stated,
    answer: Option<AskedPair<'_>>,
) -> Result<PlacedPair, Box<PairFailure>> {
    let picked = select_pair_with_veto(
        registry,
        policies,
        model_id,
        pairs,
        wire,
        prefill_capacity,
        inputs,
        stated,
        answer,
    )?;
    Ok(accept_pair(picked, prefill_capacity))
}

/// Local-overflow eligibility inputs passed only by callers that can execute a
/// single-worker local pick on a `pd-pair` binding.
#[derive(Clone, Copy, Default)]
pub(crate) struct LocalOverflowInputs<'a> {
    pub filter: Option<CandidateFilter<'a>>,
    pub prompt_tokens: Option<u32>,
}

/// Like [`select_pair`], but preserves a single-worker local overflow decision
/// emitted under `plans.pd-pair.overflow`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the pair placement's own arguments, local-overflow inputs, and stated request facts"
)]
pub(crate) fn select_pd_selection(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    prefill_capacity: Option<&PrefillSelectionContext<'_>>,
    inputs: PlacementInputs<'_>,
    local: LocalOverflowInputs<'_>,
    stated: impl FnOnce() -> Stated,
    answer: Option<AskedPair<'_>>,
) -> Result<PlacedPdSelection, Box<PairFailure>> {
    let (picked, lifted) = if let Some(engine) = policies.engine() {
        pair_or_local_by_engine(
            engine,
            registry,
            policies,
            model_id,
            pairs,
            wire,
            prefill_capacity,
            inputs,
            stated,
            None::<NoEncode>,
            |_| {},
            answer,
            Some(local),
        )
        .map_err(|miss| miss.into_failure(model_id))?
    } else {
        debug_assert!(
            answer.is_none(),
            "a pair placed with no engine is handed a controller's answer"
        );
        let pair = classic_pair(
            registry,
            policies,
            model_id,
            pairs,
            wire,
            prefill_capacity,
            inputs,
        )?;
        (
            PlacedPdSelection::Pair(PlacedPair::from(pair)),
            LiftedVetoes::NONE,
        )
    };
    match picked {
        PlacedPdSelection::Pair(pair) => Ok(PlacedPdSelection::Pair(accept_pair(
            (pair, lifted),
            prefill_capacity,
        ))),
        PlacedPdSelection::Local(worker) => {
            count_pair_fallback(lifted);
            Ok(PlacedPdSelection::Local(worker))
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LiftedVetoes {
    pair: LiftedVeto,
    encode_overload: bool,
}

impl LiftedVetoes {
    const NONE: Self = Self {
        pair: LiftedVeto::None,
        encode_overload: false,
    };
}

fn count_fallback(lifted: LiftedVeto) {
    match lifted {
        LiftedVeto::Overload => Metrics::record_worker_overload_fallback(STAGE_SELECTION),
        LiftedVeto::Liveness => Metrics::record_worker_liveness_fallback(STAGE_SELECTION),
        _ => {}
    }
}

fn count_pair_fallback(lifted: LiftedVetoes) {
    if lifted.pair == LiftedVeto::Overload || lifted.encode_overload {
        Metrics::record_worker_overload_fallback(STAGE_SELECTION);
    }
    if lifted.pair == LiftedVeto::Liveness {
        Metrics::record_worker_liveness_fallback(STAGE_SELECTION);
    }
}

/// Counted only when the admission takes the prefill: a refused pick is picked again, and counting
/// each would count one request many times.
pub(crate) fn accept_pair(
    (pair, lifted): (PlacedPair, LiftedVetoes),
    prefill_capacity: Option<&PrefillSelectionContext<'_>>,
) -> PlacedPair {
    if prefill_capacity.is_none_or(|capacity| capacity.has_capacity(pair.prefill.worker())) {
        count_pair_fallback(lifted);
    }
    pair
}

#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "the arguments of select_pair")]
pub(crate) fn select_pair_with_veto(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    prefill_capacity: Option<&PrefillSelectionContext<'_>>,
    inputs: PlacementInputs<'_>,
    stated: impl FnOnce() -> Stated,
    answer: Option<AskedPair<'_>>,
) -> Result<(PlacedPair, LiftedVetoes), Box<PairFailure>> {
    if let Some(engine) = policies.engine() {
        return match answer {
            None => pair_by_engine(
                engine,
                registry,
                policies,
                model_id,
                pairs,
                wire,
                prefill_capacity,
                inputs,
                stated,
                || None,
            ),
            Some(asked) => pair_by_engine(
                engine,
                registry,
                policies,
                model_id,
                pairs,
                wire,
                prefill_capacity,
                inputs,
                stated,
                || Some(asked),
            ),
        };
    }
    debug_assert!(
        answer.is_none(),
        "a pair placed with no engine is handed a controller's answer"
    );
    classic_pair(
        registry,
        policies,
        model_id,
        pairs,
        wire,
        prefill_capacity,
        inputs,
    )
    .map(|pair| (PlacedPair::from(pair), LiftedVetoes::NONE))
}

pub(crate) type AskPair<'k> = Pin<Box<dyn Future<Output = AskedPair<'k>> + Send + 'k>>;

pub(crate) struct AskedPair<'k>(Box<Asked<'k, ModelWorkerSnapshot>>);

impl AskedPair<'_> {
    pub(crate) fn refused(&self) -> bool {
        self.0.refused()
    }

    pub(crate) fn unanswered(&self) -> bool {
        self.0.unavailable().is_some()
    }

    pub(crate) fn by_host(&self) -> Option<ByHost> {
        self.0.by_host()
    }

    pub(crate) fn evidence(&self) -> AskEvidence {
        AskEvidence::of(&self.0, true)
    }
}

impl Asking {
    /// The route's wait for this answer ends before it takes the admission lock.
    #[expect(
        clippy::too_many_arguments,
        reason = "the pair placement's own arguments, behind the gateway's side of its controller"
    )]
    pub(crate) fn ask_pair<'e>(
        &self,
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        model_id: &str,
        pairs: &PdPairIndex,
        wire: Option<WireConstraint>,
        inputs: PlacementInputs<'_>,
        stated: Stated,
        encode: Option<impl Into<EncodeAsk<'e>> + Copy>,
    ) -> Option<AskPair<'_>> {
        if !pairs.can_pair() {
            if let Some(missed) = inputs.missed {
                let _ = missed.set(ByHost::NotAsked);
            }
            return None;
        }
        let (engine, under) = (self.engine, &*self.under);
        let profile = named_profile(engine, inputs.headers);
        let since = Instant::now();
        let ask = with_pair_request(
            engine,
            registry,
            policies,
            model_id,
            pairs,
            wire,
            None,
            None,
            inputs,
            None,
            stated,
            encode,
            |request| {
                apply_demands(request, self.demands);
                let (link, objects) = (&under.link, &under.objects);
                engine.place_asked_with_cancel(
                    link,
                    objects,
                    request,
                    profile,
                    controller_wait(self.wait),
                    Some((since, |start| {
                        Metrics::record_controller_ask("pair", false, start.elapsed());
                    })),
                )
            },
            no_id,
        );
        Some(Box::pin(async move {
            let asked = ask.await;
            if let Some(heard) = asked.heard() {
                Metrics::record_controller_ask("pair", heard, since.elapsed());
            }
            AskedPair(Box::new(asked))
        }))
    }
}

#[inline(never)]
fn classic_pair(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    prefill_capacity: Option<&PrefillSelectionContext<'_>>,
    inputs: PlacementInputs<'_>,
) -> Result<Pair, Box<PairFailure>> {
    let mut asked_again = false;
    loop {
        let failure = match pair_pass(
            registry,
            policies,
            model_id,
            pairs,
            wire,
            prefill_capacity,
            &inputs,
        ) {
            Ok(pair) => return Ok(pair),
            Err(PairMiss::NobodyOpen(failure))
                if !asked_again
                    && !matches!(&failure.verdict, PlacementFailure::AllOverloaded(_)) =>
            {
                failure
            }
            Err(PairMiss::NobodyOpen(failure) | PairMiss::Final(failure)) => return Err(failure),
        };
        let failed_pool: &[Arc<dyn Worker>] = if matches!(failure.role, WorkerRole::Prefill) {
            &pairs.prefill
        } else {
            &pairs.decode_pool
        };
        let came_free = failed_pool.iter().any(|w| {
            w.is_available()
                && WireConstraint::admits(wire, w.as_ref())
                && inputs
                    .candidate_filter
                    .is_none_or(|accepts| accepts(w.as_ref()))
        });
        if !came_free {
            return Err(failure);
        }
        asked_again = true;
    }
}

#[inline(always)]
fn unpairable(
    policies: &PolicyRegistry,
    model_id: &str,
    pairs: &PdPairIndex,
) -> Option<Box<PairFailure>> {
    let fail =
        |role: WorkerRole, verdict: PlacementFailure| Box::new(PairFailure { role, verdict });
    if pairs.prefill_pool.is_empty() {
        debug!("No prefill workers");
        return Some(fail(WorkerRole::Prefill, PlacementFailure::NoCandidates));
    }
    if pairs.decode_pool.is_empty() {
        debug!("No decode workers");
        return Some(fail(WorkerRole::Decode, PlacementFailure::NoCandidates));
    }
    let refusal = pairs.refusal.as_ref()?;
    warn!(
        model_id,
        mode = policies.pd_pairing_mode().as_str(),
        mismatches = ?refusal.mismatches,
        prefill = ?refusal.prefill,
        decode = ?refusal.decode,
        "No prefill/decode pair shares a KV transfer protocol"
    );
    Some(fail(
        WorkerRole::Decode,
        PlacementFailure::NoCompatiblePair {
            prefill: refusal.prefill.clone(),
            decode: refusal.decode.clone(),
            mismatches: refusal.mismatches.clone(),
        },
    ))
}

struct PairGates<'a> {
    retained: Option<[u32; 2]>,
    prefills: &'a [Arc<dyn Worker>],
    decodes: &'a [Arc<dyn Worker>],
    capacity: Option<&'a PrefillSelectionContext<'a>>,
    one_decode_room: OneDecodeRoom,
}

impl fmt::Debug for PairGates<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PairGates")
            .field("prefills", &self.prefills.len())
            .field("decodes", &self.decodes.len())
            .field("capacity", &self.capacity.is_some())
            .finish()
    }
}

impl PairAdmission for PairGates<'_> {
    fn has_capacity(&self, prefill: usize) -> bool {
        let Some(capacity) = self.capacity else {
            return true;
        };
        if self.retained.is_some_and(|[p, _]| p as usize != prefill) {
            return true;
        }
        self.prefills
            .get(prefill)
            .is_some_and(|worker| capacity.has_capacity(worker))
    }

    fn has_room(&self, decode: usize) -> bool {
        if self.retained.is_some_and(|[_, d]| d as usize != decode) {
            return true;
        }
        self.decodes
            .get(decode)
            .is_some_and(|worker| pd_admission::has_free_room(worker.as_ref()))
    }

    // Each side reported open agrees with every place it skips: `has_capacity` is true when
    // `capacity` is `None`, and `has_free_room` is true while PD admission is disabled.
    fn open_sides(&self) -> (bool, bool) {
        (self.capacity.is_none(), pd_admission::is_disabled())
    }

    // A pair that dispatch would refuse never waits: dispatch reads the runtime of the prefill,
    // and `SequentialPlan::decide` refuses a MoRIIO side.
    fn waits_for_room(&self, prefill: usize, decode: usize) -> bool {
        let (Some(prefill), Some(decode)) = (self.prefills.get(prefill), self.decodes.get(decode))
        else {
            return false;
        };
        let runtime = prefill.metadata().spec.runtime_type;
        PdProtocol::for_runtime(runtime).is_some_and(|protocol| match self.one_decode_room {
            OneDecodeRoom::Never => false,
            OneDecodeRoom::Sequential => !protocol.dispatch.splits_samples(),
            OneDecodeRoom::Always => true,
        }) && !pd_admission::admission_wait().is_zero()
            && decode.metadata().spec.runtime_type == runtime
            && pd_admission::admission_window(decode.as_ref()).is_some_and(|window| window >= 1)
            && !is_moriio_worker(prefill.as_ref())
            && !is_moriio_worker(decode.as_ref())
    }
}

struct ClaimedGates<'a> {
    gates: &'a PairGates<'a>,
    claimed: &'a WorkerLoadGuard,
}

impl fmt::Debug for ClaimedGates<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClaimedGates")
            .field("gates", self.gates)
            .finish_non_exhaustive()
    }
}

impl PairAdmission for ClaimedGates<'_> {
    fn has_capacity(&self, prefill: usize) -> bool {
        self.gates.has_capacity(prefill)
    }

    // A decode this request claimed has a room whatever its gate reads: the room is its own.
    fn has_room(&self, decode: usize) -> bool {
        self.gates
            .decodes
            .get(decode)
            .is_some_and(|worker| self.claimed.counts(worker))
            || self.gates.has_room(decode)
    }

    fn open_sides(&self) -> (bool, bool) {
        self.gates.open_sides()
    }

    fn waits_for_room(&self, prefill: usize, decode: usize) -> bool {
        self.gates.waits_for_room(prefill, decode)
    }
}

/// Exclude every rank of each refused encoder without scanning the serving pool.
fn tried_encode_positions(snap: &ModelWorkerSnapshot, tried: &[String]) -> Vec<u32> {
    let Some(idx) = snap.routing().pool_member_index(RoutingPool::GrpcEncode) else {
        return Vec::new();
    };
    let pool = snap.pool(RoutingPool::GrpcEncode);
    let mut out: Vec<u32> = tried
        .iter()
        .flat_map(|u| snap.routing().ranks_at(RoutingPool::GrpcEncode, u))
        .filter_map(|w| idx.position_of(pool, w)?.try_into().ok())
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

#[derive(Clone, Copy)]
pub(crate) struct EncodeAsk<'a> {
    pub retained: Option<[u32; 2]>,
    pub generation: &'a ModelWorkerSnapshot,
    pub columns: &'a EncodeColumns,
    pub items: EncodeItems<'a>,
    pub media: MediaCounts,
    pub references: References,
    pub kept: Option<&'a smg_grand_central::engine::RuleCell>,
}

#[derive(Clone, Copy)]
pub(crate) enum NoEncode {}

impl From<NoEncode> for EncodeAsk<'_> {
    fn from(none: NoEncode) -> Self {
        match none {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the pair placement's own arguments, and the engine it asks"
)]
fn with_pair_request<'e, R>(
    engine: &'static InProcess,
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    prefill_capacity: Option<&PrefillSelectionContext<'_>>,
    claimed: Option<&WorkerLoadGuard>,
    inputs: PlacementInputs<'_>,
    local: Option<LocalOverflowInputs<'_>>,
    stated: Stated,
    encode: Option<impl Into<EncodeAsk<'e>> + Copy>,
    ask: impl FnOnce(&mut PlaceRequest<'_>) -> R,
    says: impl FnOnce(R, &IssuedSession<'_>) -> R,
) -> R {
    use std::cell::Cell;

    let ([prefill, decode], classes) = pairs.lent();
    let encode = encode.map(Into::into);
    let retained = encode.and_then(|e| e.retained);
    let gates = PairGates {
        retained,
        prefills: prefill.workers,
        decodes: decode.workers,
        capacity: prefill_capacity,
        one_decode_room: inputs.one_decode_room,
    };
    let claimed = claimed.map(|claimed| ClaimedGates {
        gates: &gates,
        claimed,
    });
    let admission: &dyn PairAdmission = match &claimed {
        Some(claimed) => claimed,
        None => &gates,
    };
    let lists = PairLists::of(prefill, decode, classes, admission);
    let mut tried = TriedIds::new();
    if retained.is_some() {
        use smg_grand_central::engine::WorkerId;
        // Settlement still needs the tried engine if it left during backoff.
        tried.extend(inputs.tried.iter().map(|url| WorkerId::from_address(url)));
    } else {
        let mut side = TriedIds::new();
        let (prefills, decodes) = pairs.wire.pools();
        tried_ids(pairs.generation(), prefills, inputs.tried, &mut tried);
        tried_ids(pairs.generation(), decodes, inputs.tried, &mut side);
        tried.append(&mut side);
    }
    let ring;
    let lacking = Cell::new(None);
    let block = Cell::new(None);
    let lifted = Cell::new(LiftedVeto::None);
    let paid = Cell::new(inputs.paid_admission.map(Arc::clone));
    let excluded;
    let mut request = match encode {
        None => {
            let sides = [Phase::Prefill, Phase::Decode];
            ring = ModelRing::read(engine, policies, registry, model_id, &sides);
            place_request(
                model_id,
                WorkerLists::Pair(lists),
                &inputs,
                &tried,
                wire,
                stated,
            )
        }
        Some(encode) => {
            let sides = [Phase::Encode, Phase::Prefill, Phase::Decode];
            ring = ModelRing::of(engine, policies, model_id, encode.generation, &sides);
            let mut lists = EncodeLists::of(
                lists,
                encode.generation.lent(RoutingPool::GrpcEncode),
                &encode.columns.facts,
                &encode.columns.prefill_classes,
            );
            lists.prepared_input = encode.columns.prepared_input;
            if let Some([p, d]) = &retained {
                lists.pair.prefill_places = Some(std::slice::from_ref(p));
                lists.pair.decode_places = Some(std::slice::from_ref(d));
                excluded = tried_encode_positions(encode.generation, inputs.tried);
                lists.encoders_stalled = &excluded;
                lists.encoders_held = &excluded;
            } else {
                lists.pair.decode_places = pairs.generation().prepared_decode_places();
            }
            let lists = WorkerLists::Encode(lists);
            let mut request = place_request(model_id, lists, &inputs, &tried, wire, stated);
            if retained.is_some() {
                request.pair_already_targeted = true;
                request.admits = None;
            } else {
                request.decode_place_flags = pairs.generation().prepared_decode_served_flags();
                request.decode_places_kept = true;
            }
            request.encode = Some(encode.items);
            request.media = encode.media;
            request.demands.references = encode.references;
            request.admits_kept = encode.kept;
            request
        }
    };
    request.ring = ring.lent();
    request.refusal_amount_kept = Some(&lacking);
    request.refusal_block_kept = Some(&block);
    request.lifted_veto_kept = Some(&lifted);
    if inputs.paid_admission.is_some() {
        request.paid_admission = Some(&paid);
    }
    let targeted = request.pair_already_targeted;
    request.attempt = attempt_number(&inputs, || {
        if targeted {
            inputs.tried.len()
        } else {
            inputs.tried.len().div_ceil(2)
        }
    });
    request.decode_again = true;
    // An ask made again at this attempt says so: the engine then judges
    // and charges the request at its first ask alone.
    let again = inputs.asked_again;
    request.asked_again = again;
    // An ask made again states no ticket: the first ask handed the turn back.
    request.ticket = inputs.hold.filter(|_| !again).and_then(RequestHold::stated);
    let local_overflow = local.filter(|_| encode.is_none()).map(|local| {
        let mut ov = LocalOverflow::default();
        ov.admits = local.filter;
        ov.prompt_tokens = local.prompt_tokens;
        ov
    });
    request.local_overflow = local_overflow.as_ref();
    if engine.issues_session_ids() {
        let own = request.explain_id_header.unwrap_or_default();
        let issued = IssuedSession::over(request.headers, own);
        request.issued_session = Some(&issued);
        let answer = ask(&mut request);
        return says(answer, &issued);
    }
    ask(&mut request)
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the pair placement's own arguments, and the engine it asks"
)]
fn pair_by_engine<'k>(
    engine: &'static InProcess,
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    prefill_capacity: Option<&PrefillSelectionContext<'_>>,
    inputs: PlacementInputs<'_>,
    stated: impl FnOnce() -> Stated,
    answer: impl FnOnce() -> Option<AskedPair<'k>>,
) -> Result<(PlacedPair, LiftedVetoes), Box<PairFailure>> {
    pair_and_encoders_by_engine(
        engine,
        registry,
        policies,
        model_id,
        pairs,
        wire,
        prefill_capacity,
        inputs,
        stated,
        None::<NoEncode>,
        |_| {},
        answer(),
    )
    .map_err(|miss| miss.into_failure(model_id))
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the pair placement's own arguments, and the encode side's"
)]
pub(crate) fn pair_and_encoders_by_engine<'e>(
    engine: &'static InProcess,
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    prefill_capacity: Option<&PrefillSelectionContext<'_>>,
    inputs: PlacementInputs<'_>,
    stated: impl FnOnce() -> Stated,
    encode: Option<impl Into<EncodeAsk<'e>> + Copy>,
    read: impl FnOnce(&Placement<'_>),
    answer: Option<AskedPair<'_>>,
) -> Result<(PlacedPair, LiftedVetoes), EngineMiss> {
    let (picked, lifted) = pair_or_local_by_engine(
        engine,
        registry,
        policies,
        model_id,
        pairs,
        wire,
        prefill_capacity,
        inputs,
        stated,
        encode,
        read,
        answer,
        None,
    )?;
    match picked {
        PlacedPdSelection::Pair(pair) => Ok((pair, lifted)),
        PlacedPdSelection::Local(_) => Err(EngineMiss::Pair(Box::new(PairFailure {
            role: WorkerRole::Decode,
            verdict: PlacementFailure::Unavailable,
        }))),
    }
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the pair placement's own arguments, the engine it asks, and local-overflow inputs"
)]
fn retry_pair_or_local_by_engine(
    engine: &'static InProcess,
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    prefill_capacity: Option<&PrefillSelectionContext<'_>>,
    inputs: PlacementInputs<'_>,
    stated: Stated,
    local: Option<LocalOverflowInputs<'_>>,
) -> Result<(PlacedPdSelection, LiftedVetoes), EngineMiss> {
    fn ignore_placement(_: &Placement<'_>) {}
    pair_or_local_by_engine(
        engine,
        registry,
        policies,
        model_id,
        pairs,
        wire,
        prefill_capacity,
        inputs,
        stated_before(stated),
        None::<NoEncode>,
        ignore_placement,
        no_answer(),
        local,
    )
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the pair placement's own arguments, the encode side's, and local-overflow inputs"
)]
fn pair_or_local_by_engine<'e>(
    engine: &'static InProcess,
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    prefill_capacity: Option<&PrefillSelectionContext<'_>>,
    inputs: PlacementInputs<'_>,
    stated: impl FnOnce() -> Stated,
    encode: Option<impl Into<EncodeAsk<'e>> + Copy>,
    read: impl FnOnce(&Placement<'_>),
    answer: Option<AskedPair<'_>>,
    local: Option<LocalOverflowInputs<'_>>,
) -> Result<(PlacedPdSelection, LiftedVetoes), EngineMiss> {
    let fail = |role, verdict| EngineMiss::Pair(Box::new(PairFailure { role, verdict }));
    if encode.is_some() && !pairs.can_pair() {
        return Err(fail(WorkerRole::Decode, PlacementFailure::Unavailable));
    }
    if let Some(mut failure) = unpairable(policies, model_id, pairs) {
        let empty = pairs.prefill_pool.is_empty() && pairs.decode_pool.is_empty();
        if empty
            && matches!(failure.verdict, PlacementFailure::NoCandidates)
            && lost_pool_after_wait(
                inputs.hold,
                answer.as_ref().map(AskedPair::evidence),
                controller_session(policies),
            )
        {
            failure.verdict = PlacementFailure::Unavailable;
        }
        return Err(EngineMiss::Pair(failure));
    }
    let stated = stated();
    let side_row = |side: RowSide, label| row_name(policies, Some(side), label);
    let prefill_seen = cache_trace::observe(&pairs.prefill_pool);
    let decode_seen = prefill_seen
        .as_ref()
        .and_then(|_| cache_trace::observe(&pairs.decode_pool));
    let headers = inputs.headers;
    let mut details = None;
    let mut lifted = LiftedVetoes::NONE;
    let wait = ask_wait(answer.as_ref().map(|a| &*a.0));
    let own = encode.is_none() && answer.as_ref().is_none_or(AskedPair::unanswered);
    let local_missed = OnceLock::new();
    let missed = inputs.missed.unwrap_or(&local_missed);
    let inputs = PlacementInputs {
        missed: Some(missed),
        ..inputs
    };
    if let Some(why) = answer.as_ref().and_then(AskedPair::by_host) {
        let _ = missed.set(why);
    }
    let carried = answer.is_none().then(|| missed.get().copied()).flatten();
    let placed = with_pair_request(
        engine,
        registry,
        policies,
        model_id,
        pairs,
        wire,
        prefill_capacity,
        None,
        inputs,
        local.filter(|_| encode.is_none() && answer.is_none()),
        stated,
        encode,
        #[inline(always)]
        |request| {
            request.without_controller = carried;
            let request = &*request;
            let answered = consenting(engine, move || match answer {
                Some(asked) => {
                    let (placed, given_up) = engine.place_by(request, Some(*asked.0));
                    let _ = missed.set(given_up.map_or(ByHost::NoTargetHeld, ByHost::from));
                    placed
                }
                None => place_named(engine, request, headers),
            });
            let answered = answered.inspect_err(|miss| {
                details = keep_miss(request, inputs.hold, engine, miss, (wait, true));
            });
            let placement = answered?;
            lifted = LiftedVetoes {
                pair: request.lifted_veto(),
                encode_overload: encode.is_some() && placement.encoders.overload_lifted(),
            };
            Ok({
                let labels = (
                    placement.profile,
                    placement.decode_profile.unwrap_or(placement.profile),
                );
                let share = (placement.overlap.blocks, placement.overlap.of);
                if encode.is_some() {
                    read(&placement);
                }
                let again = placement.decode_chosen();
                let keys = placement.key_read();
                let selected = if local.is_some() && encode.is_none() && placement.decode.is_none()
                {
                    Placed::try_from(placement)
                        .ok()
                        .map(PlacedPdSelection::Local)
                } else {
                    PlacedPair::by_engine(placement, stated).map(PlacedPdSelection::Pair)
                };
                (labels, share, again, keys, selected)
            })
        },
        |placed, issued| {
            placed.map(|(labels, share, again, keys, selected)| {
                let selected = selected.map(|selected| match selected {
                    PlacedPdSelection::Pair(mut pair) => {
                        pair.decode = pair.decode.issuing(issued);
                        PlacedPdSelection::Pair(pair)
                    }
                    PlacedPdSelection::Local(worker) => {
                        PlacedPdSelection::Local(worker.issuing(issued))
                    }
                });
                (labels, share, again, keys, selected)
            })
        },
    );
    let (labels, (blocks, of), again, keys, selected) = match placed {
        Ok(placed) => placed,
        Err(Unplaced::PrefillsFull) => {
            return Err(fail(
                WorkerRole::Prefill,
                PlacementFailure::PrefillAtCapacity,
            ));
        }
        Err(_) if inputs.hold.is_some_and(RequestHold::waits) => {
            return Err(fail(WorkerRole::Single, PlacementFailure::Unavailable));
        }
        Err(refused) if encode.is_some() => {
            report_unplaced(model_id, &refused, "Grand Central placed no encode request");
            if let Unplaced::Refused(_) = refused {
                let verdict = PlacementFailure::DecisionFailed(decision_failed(model_id));
                return Err(fail(WorkerRole::Single, verdict));
            }
            if let Some(answer) = refused
                .refusal()
                .and_then(|refusal| refusal_answer(refusal, details.as_ref()))
            {
                return Err(fail(WorkerRole::Single, PlacementFailure::Refused(answer)));
            }
            let verdict = match refused.declined() {
                Some(Declined::Unbound) => {
                    PlacementFailure::NoPlanBound(no_plan_bound(model_id, "encode"))
                }
                Some(Declined::Profile) => PlacementFailure::Refused(unknown_profile()),
                _ if refuses_overloaded(&refused) => {
                    return Err(EngineMiss::Saturated(
                        details.and_then(|details| details.block),
                    ));
                }
                _ => return Err(fail(WorkerRole::Decode, PlacementFailure::Unavailable)),
            };
            return Err(fail(WorkerRole::Single, verdict));
        }
        Err(unplaced) => {
            if own && pair_came_free(pairs, wire, &inputs, &unplaced) {
                // This miss is not the call's answer, so the engine takes its count back.
                engine.take_back(&unplaced);
                // The request says it is asked again at its attempt: the engine charges no limit a
                // second time, and the word keeps this ask from a third.
                let inputs = PlacementInputs {
                    asked_again: true,
                    ..inputs
                };
                return retry_pair_or_local_by_engine(
                    engine,
                    registry,
                    policies,
                    model_id,
                    pairs,
                    wire,
                    prefill_capacity,
                    inputs,
                    stated,
                    local,
                );
            }
            return Err(EngineMiss::Pair(pair_unplaced(
                registry,
                policies,
                model_id,
                pairs,
                wire,
                &inputs,
                &unplaced,
                details.as_ref(),
                prefill_seen,
                decode_seen,
            )));
        }
    };
    let Some(selected) = selected else {
        return Err(fail(WorkerRole::Decode, PlacementFailure::Unavailable));
    };
    match &selected {
        PlacedPdSelection::Pair(pair) => {
            for (role, worker, side, label, seen) in [
                (
                    metrics_labels::WORKER_PREFILL,
                    &pair.prefill,
                    PREFILL_ROW,
                    labels.0,
                    prefill_seen,
                ),
                (
                    metrics_labels::WORKER_DECODE,
                    &pair.decode,
                    DECODE_ROW,
                    labels.1,
                    decode_seen,
                ),
            ] {
                let transport = worker.connection_mode().as_metric_label();
                // The name of the side's row, read once for its count and its row:
                // a side's policy named between two reads cannot part them.
                let named = side_row(side, label);
                let counted_under = if named.is_empty() {
                    policies.side_policy_name(side.0)
                } else {
                    named
                };
                Metrics::record_worker_selection(role, transport, model_id, counted_under);
                // A decode that stands chosen may be decided again after the record is written: no row
                // names the one decided first.
                let seen = seen.filter(|_| side != DECODE_ROW || !again);
                engine_row(seen, || named, Some(worker.worker()));
            }
            observe_match_ratio(blocks, of);
            debug!(
                prefill = %pair.prefill.redacted_url(),
                decode = %pair.decode.redacted_url(),
                "Grand Central placed a PD pair"
            );
            count_key_read(keys[0]);
            count_key_read(keys[1]);
        }
        PlacedPdSelection::Local(worker) => {
            let (role, side, seen) = if matches!(worker.worker_type(), WorkerType::Prefill) {
                (metrics_labels::WORKER_PREFILL, PREFILL_ROW, prefill_seen)
            } else {
                (metrics_labels::WORKER_DECODE, DECODE_ROW, decode_seen)
            };
            let transport = worker.connection_mode().as_metric_label();
            let named = side_row(side, labels.0);
            let counted_under = if named.is_empty() {
                policies.side_policy_name(side.0)
            } else {
                named
            };
            Metrics::record_worker_selection(role, transport, model_id, counted_under);
            engine_row(seen, || named, Some(worker.worker()));
            debug!(
                worker = %worker.redacted_url(),
                role,
                "Grand Central placed a local PD overflow worker"
            );
            count_key_read(keys[0]);
        }
    }
    Ok((selected, lifted))
}

#[cold]
#[inline(never)]
fn pair_came_free(
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    inputs: &PlacementInputs<'_>,
    unplaced: &Unplaced,
) -> bool {
    let no_endpoint =
        matches!(unplaced, Unplaced::Shed { reason, .. } if *reason == ShedReason::NoEndpoints);
    let named = unplaced.refusal().is_some() || unplaced.declined().is_some();
    if !no_endpoint || named || inputs.asked_again {
        return false;
    }
    let unfiltered = wire.is_none() && inputs.candidate_filter.is_none();
    let open = |pool: &[Arc<dyn Worker>], side: PairSide| {
        if unfiltered {
            return overload::any_available_with(pool, pairs.side_summary(side));
        }
        pool.iter().any(|worker| {
            overload::scan_step();
            WireConstraint::admits(wire, worker.as_ref())
                && inputs
                    .candidate_filter
                    .is_none_or(|accepts| accepts(worker.as_ref()))
                && worker.is_available()
        })
    };
    open(&pairs.prefill, PairSide::Prefill) && open(&pairs.decode_pool, PairSide::Decode)
}

fn stated_before(stated: Stated) -> impl FnOnce() -> Stated {
    move || stated
}

fn no_answer<'k>() -> Option<AskedPair<'k>> {
    None
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the pair placement's own arguments, the engine's refusal with its amount and the two lists as they stood"
)]
fn pair_unplaced(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    inputs: &PlacementInputs<'_>,
    unplaced: &Unplaced,
    details: Option<&RefusalDetails>,
    prefill_seen: Option<cache_trace::Observed>,
    decode_seen: Option<cache_trace::Observed>,
) -> Box<PairFailure> {
    let fail =
        |role: WorkerRole, verdict: PlacementFailure| Box::new(PairFailure { role, verdict });
    let side_row = |side: RowSide, label| row_name(policies, Some(side), label);
    report_unplaced(model_id, unplaced, "Grand Central placed no pair");
    let named = match unplaced {
        Unplaced::Shed {
            side: Some(PairSide::Prefill),
            ..
        } => Some(WorkerRole::Prefill),
        Unplaced::Shed {
            side: Some(PairSide::Decode),
            ..
        } => Some(WorkerRole::Decode),
        _ => None,
    };
    let row = |role: WorkerRole| match role {
        WorkerRole::Decode => engine_row(decode_seen, || side_row(DECODE_ROW, ""), None),
        WorkerRole::Prefill => engine_row(prefill_seen, || side_row(PREFILL_ROW, ""), None),
        WorkerRole::Single => {}
    };
    let typed = unplaced.refusal();
    if let Some(answer) = typed.and_then(|refusal| refusal_answer(refusal, details)) {
        return fail(WorkerRole::Single, PlacementFailure::Refused(answer));
    }
    let unfiltered = wire.is_none() && inputs.candidate_filter.is_none();
    let admitted = |worker: &Arc<dyn Worker>| {
        WireConstraint::admits(wire, worker.as_ref())
            && inputs
                .candidate_filter
                .is_none_or(|accepts| accepts(worker.as_ref()))
    };
    match unplaced.declined() {
        Some(Declined::Unbound) => {
            let refusal = no_plan_bound(model_id, "pair");
            return fail(WorkerRole::Single, PlacementFailure::NoPlanBound(refusal));
        }
        Some(Declined::Profile) => {
            let verdict = PlacementFailure::Refused(unknown_profile());
            return fail(WorkerRole::Single, verdict);
        }
        Some(Declined::By(name)) => {
            let role = named.unwrap_or(WorkerRole::Single);
            row(role);
            return fail(role, PlacementFailure::PolicyDeclined(name));
        }
        // A side with no worker the request may use is a lasting gap, answered ahead of overload.
        _ if refuses_overloaded(unplaced)
            && pairs.prefill.iter().any(admitted)
            && pairs.decode_pool.iter().any(admitted) =>
        {
            let role = named.unwrap_or(WorkerRole::Decode);
            row(role);
            let block = details.and_then(|details| details.block.as_ref());
            let refusal = overload::selection_shed_with(model_id, block);
            return fail(role, PlacementFailure::AllOverloaded(refusal));
        }
        _ => {}
    }
    let shedding = registry.overload_shed_enabled();
    let side_sum = |s| unfiltered.then(|| pairs.side_summary(s)).flatten();
    let (p_sum, d_sum) = (side_sum(PairSide::Prefill), side_sum(PairSide::Decode));
    let available = |pool: &[Arc<dyn Worker>], s| {
        if unfiltered {
            overload::any_available_with(pool, s)
        } else {
            pool.iter().any(|w| admitted(w) && w.is_available())
        }
    };
    let prefill_available = available(&pairs.prefill, p_sum);
    let none_stands = |s: Option<&PoolRoutingSummary>| {
        s.and_then(PoolRoutingSummary::try_snapshot)
            .is_some_and(|n| {
                n.selection_overloaded(true) == Some(false)
                    || (shedding && n.selection_overloaded(false) == Some(true))
            })
    };
    let both_open = (prefill_available && available(&pairs.decode_pool, d_sum))
        || (!none_stands(d_sum)
            && !none_stands(p_sum)
            && pairs_over_vetoes(shedding, pairs, admitted));
    let role = if !both_open && !prefill_available {
        WorkerRole::Prefill
    } else if !both_open {
        WorkerRole::Decode
    } else {
        named.unwrap_or(WorkerRole::Decode)
    };
    row(role);
    // A decision the engine refused is judged from no pool, and the record keeps the row above, as
    // for a refusal the pools judge.
    if let Unplaced::Refused(_) = unplaced {
        let verdict = PlacementFailure::DecisionFailed(decision_failed(model_id));
        return fail(WorkerRole::Single, verdict);
    }
    let pool = if role == WorkerRole::Decode {
        &pairs.decode_pool
    } else {
        &pairs.prefill
    };
    let summary = if role == WorkerRole::Decode {
        d_sum
    } else {
        p_sum
    };
    let failure = if unfiltered {
        miss_failure(SingleMiss::UNSAID, pool, summary, model_id, shedding)
    } else {
        failure_from(&admitted_pool(pool, wire, inputs), model_id, shedding)
    };
    let verdict = match (failure, unplaced) {
        (PlacementFailure::Unavailable, &Unplaced::Shed { emptied_by, .. }) => {
            PlacementFailure::ShedUnder(emptied_by)
        }
        (verdict, _) => verdict,
    };
    fail(role, verdict)
}

fn refuses_overloaded(unplaced: &Unplaced) -> bool {
    matches!(unplaced, Unplaced::Shed { reason, .. } if *reason == ShedReason::Saturated)
}

/// A pair's decode asked again behind its prefill's answer: the placement
/// function a pair route calls once its prefill has answered and before it
/// sends the decode, where it sends the two sides one behind the other.
///
/// `decode` is the pair's decode as [`select_pair`] answered it, and `ahead`
/// its load guard, made ahead of its send ([`Placed::ahead`]). `pairs`,
/// `wire` and `inputs` state the request again, over the pair index as it
/// stands now ([`PairsAgain`]): the route's own rule in `inputs` is asked of
/// the decode the engine picks. What the request stated for the engine
/// alone ([`Stated`]) is stated again as the decode's answer kept it, so a
/// route states it once. `claimed` says whether the request holds a claim
/// at `decode`'s admission gate, as it does on a route that claims a
/// decode's room before it sends the prefill: the engine then reads that
/// decode with a room whatever its gate reads, since the room that fills
/// the gate is the request's own. A route that claims no room says `false`,
/// and every gate is read as it stands. The function answers the guard to
/// keep, and the decode the request goes to now where that is another
/// worker than `decode`'s:
///
/// - `(None, ahead)` wherever the first decision's decode stands: under the
///   classic policies, under a document that picked the decode with its
///   prefill, where the second decision names the same worker, and where it
///   takes no worker, whatever the reason. The route sends the decode it
///   has.
/// - That worker, with the decode's side of the engine's placement, and a
///   guard that counts it under the key `ahead` counted under. `ahead` is
///   let go here: the first decode is counted no more, and its answer
///   keeps nothing of the engine.
///
/// The route says [`Placed::sent`] with the answered guard, on the decode
/// the request goes to, at that decode's send.
///
/// A route makes this one call for every decode it holds ahead of a
/// prefill's answer. Whether it holds one it asks the decode's answer where
/// it decides its dispatch's shape ([`Placed::owed_behind_prefill`]), so a
/// classic pair states no request again. The front is whole without that:
/// always inlined, a classic answer pays the one test of its pointer here,
/// and its pair index is not read. Nor is a request stated again for a
/// decode the engine booked with its prefill: the engine's arm asks the
/// decode's side whether it stands chosen
/// ([`PlacementSide::decode_chosen`]) before it reads the pair index, so
/// the decode is decided again where the document asks it and nowhere
/// else.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the pair placement's own arguments, the decode's answer, its guard and its claim"
)]
pub(crate) fn decode_again(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pairs: PairsAgain<'_>,
    wire: Option<WireConstraint>,
    inputs: PlacementInputs<'_>,
    decode: &Placed,
    ahead: WorkerLoadGuard,
    claimed: bool,
) -> (Option<Placed>, WorkerLoadGuard) {
    let answer = decode.decode_again(ahead, |side: &mut PlacementSide, stated, ahead| {
        let engine = policies.engine()?;
        let call = DecodeCall {
            registry,
            policies,
            model_id,
            pairs,
            wire,
            inputs,
        };
        let again = |request: &PlaceRequest<'_>| side.decode_again(request);
        decode_taken(engine, call, stated, ahead, claimed, again)
    });
    decode_moved(answer)
}

#[derive(Clone, Copy)]
pub(crate) struct DecodeCall<'a> {
    pub(crate) registry: &'a WorkerRegistry,
    pub(crate) policies: &'a PolicyRegistry,
    pub(crate) model_id: &'a str,
    pub(crate) pairs: PairsAgain<'a>,
    pub(crate) wire: Option<WireConstraint>,
    pub(crate) inputs: PlacementInputs<'a>,
}

impl DecodeCall<'_> {
    #[inline(always)]
    fn stated_again<R>(
        self,
        engine: &'static InProcess,
        claimed: Option<&WorkerLoadGuard>,
        stated: Stated,
        ask: impl FnOnce(&mut PlaceRequest<'_>) -> R,
    ) -> R {
        let pairs = (self.pairs)();
        with_pair_request(
            engine,
            self.registry,
            self.policies,
            self.model_id,
            &pairs,
            self.wire,
            None,
            claimed,
            self.inputs,
            None,
            stated,
            None::<NoEncode>,
            ask,
            no_id,
        )
    }
}

#[inline(always)]
fn decode_taken(
    engine: &'static InProcess,
    call: DecodeCall<'_>,
    stated: Stated,
    ahead: &WorkerLoadGuard,
    claimed: bool,
    taking: impl FnOnce(&PlaceRequest<'_>) -> Result<Arc<dyn Worker>, Unplaced>,
) -> Option<Arc<dyn Worker>> {
    let taken = call.stated_again(engine, claimed.then_some(ahead), stated, |request| {
        // `ahead` counts the request on its first decode across this
        // decision: the engine reads that decode without it.
        request.counted_on_decode = true;
        taking(request).inspect(|_| count_fallback(request.lifted_veto()))
    });
    match taken {
        Ok(worker) => Some(worker),
        Err(unplaced) => {
            debug!(
                model_id = call.model_id,
                ?unplaced,
                "A pair's decode stands as first decided"
            );
            None
        }
    }
}

#[inline(always)]
fn decode_moved(answer: (Option<Placed>, WorkerLoadGuard)) -> (Option<Placed>, WorkerLoadGuard) {
    if let Some(moved) = &answer.0 {
        debug!(decode = %moved.redacted_url(), "A pair's decode moved behind its prefill");
    }
    answer
}

pub(crate) type AskDecode<'k> = Pin<Box<dyn Future<Output = AskedDecode<'k>> + Send + 'k>>;

pub(crate) struct AskedDecode<'k>(DecodeAsked<'k, ModelWorkerSnapshot>);

impl Asking {
    pub(crate) fn ask_decode(
        &self,
        call: DecodeCall<'_>,
        decode: &Placed,
        demands: Demands,
    ) -> Option<AskDecode<'_>> {
        let (engine, under) = (self.engine, &*self.under);
        let since = Instant::now();
        let ask = decode.decode_asked(|side, stated| {
            call.stated_again(engine, None, stated, |request| {
                apply_demands(request, demands);
                side.decode_asked_with_cancel(
                    &under.objects,
                    request,
                    controller_wait(self.wait),
                    Some((since, |start| {
                        Metrics::record_controller_ask("decode", false, start.elapsed());
                    })),
                )
            })
        })?;
        Some(Box::pin(async move {
            let asked = ask.await;
            if let Some(heard) = asked.heard() {
                Metrics::record_controller_ask("decode", heard, since.elapsed());
            }
            AskedDecode(asked)
        }))
    }

    /// The route calls this once, behind the first half's wait and with nothing awaited between.
    pub(crate) fn decode_placed(
        &self,
        call: DecodeCall<'_>,
        decode: &Placed,
        ahead: WorkerLoadGuard,
        claimed: bool,
        asked: AskedDecode<'_>,
    ) -> (Option<Placed>, WorkerLoadGuard) {
        let engine = self.engine;
        let answer = decode.decode_placed(ahead, |side, stated, ahead| {
            let placed = |request: &PlaceRequest<'_>| side.decode_placed(asked.0, request);
            decode_taken(engine, call, stated, ahead, claimed, placed)
        });
        decode_moved(answer)
    }
}

#[derive(Debug)]
enum PairMiss {
    /// An overload-shed verdict gets no second pass: building it already counted the request in
    /// `smg_worker_overload_shed_total`.
    NobodyOpen(Box<PairFailure>),
    Final(Box<PairFailure>),
}

fn pair_pass(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    prefill_capacity: Option<&PrefillSelectionContext<'_>>,
    inputs: &PlacementInputs<'_>,
) -> Result<Pair, PairMiss> {
    let admitted = |w: &Arc<dyn Worker>| {
        WireConstraint::admits(wire, w.as_ref())
            && inputs
                .candidate_filter
                .is_none_or(|accepts| accepts(w.as_ref()))
    };
    let shedding = registry.overload_shed_enabled();
    let vetoed_alone = |pool: &[Arc<dyn Worker>]| {
        pool.iter()
            .any(|w| admitted(w) && overload::vetoed_by_overload_alone(w.as_ref()))
    };
    let lifted = |pool: &[Arc<dyn Worker>]| {
        !shedding && !pool.iter().any(|w| admitted(w) && w.is_available()) && vetoed_alone(pool)
    };
    // Independent prefill/decode policies so stateful ones (round robin) do not share a counter.
    let prefill_policy = policies.get_prefill_policy();
    let decode_policy = policies.get_decode_policy();
    let prefill_over = lifted(&pairs.prefill);
    // A prefill pool whose policy weighs load against cache affinity is not steered by the veto:
    // each threshold crossing would move sessions off the worker holding their prefixes.
    let lift_prefill = !shedding
        && prefill_policy.balances_load_against_affinity()
        && vetoed_alone(&pairs.prefill);
    let lift_decode = lifted(&pairs.decode_pool);
    let eligible = |w: &Arc<dyn Worker>, lift: bool| {
        admitted(w)
            && (w.is_available() || (lift && overload::vetoed_by_overload_alone(w.as_ref())))
    };
    let prefill_eligible = |w: &Arc<dyn Worker>| eligible(w, lift_prefill);
    let fail = |role: WorkerRole, verdict: PlacementFailure| {
        PairMiss::Final(Box::new(PairFailure { role, verdict }))
    };
    let nobody_open = |role: WorkerRole, verdict: PlacementFailure| {
        PairMiss::NobodyOpen(Box::new(PairFailure { role, verdict }))
    };
    let record = |pair: &Pair| {
        Metrics::record_worker_selection(
            metrics_labels::WORKER_PREFILL,
            pair.prefill.connection_mode().as_metric_label(),
            model_id,
            prefill_policy.name(),
        );
        Metrics::record_worker_selection(
            metrics_labels::WORKER_DECODE,
            pair.decode.connection_mode().as_metric_label(),
            model_id,
            decode_policy.name(),
        );
    };

    if let Some(failure) = unpairable(policies, model_id, pairs) {
        return Err(PairMiss::Final(failure));
    }

    let partner_open = |d: &Arc<dyn Worker>, runtime: Option<RuntimeType>| {
        eligible(d, lift_decode) && runtime.is_none_or(|r| d.metadata().spec.runtime_type == r)
    };
    // Two caches: one prefill can ask for its own runtime and then for any.
    let mut any_open = [LastList::new(), LastList::new()];
    let mut can_pair_on = |i: usize, runtime: Option<RuntimeType>| {
        let partners = &pairs.partners[i];
        any_open[usize::from(runtime.is_some())].get_or_ask(partners, runtime, || {
            partners.iter().any(|d| partner_open(d, runtime))
        })
    };
    if !pairs.prefill.iter().any(&prefill_eligible) {
        let admitted = admitted_pool(&pairs.prefill, wire, inputs);
        if let Some(pair) = relaxed_pair(
            registry,
            model_id,
            pairs,
            wire,
            prefill_capacity,
            inputs,
            &admitted,
        ) {
            return pair.map_err(PairMiss::Final).inspect(record);
        }
        debug!(role = ?WorkerRole::Prefill, "No available PD pair");
        return Err(nobody_open(
            WorkerRole::Prefill,
            failure_from(&admitted, model_id, registry.overload_shed_enabled()),
        ));
    }
    let runtime_specific = pairs.wire.runtime_specific();
    let mut on_own_runtime = false;
    let mut open: Vec<usize> = Vec::new();
    for (i, p) in pairs.prefill.iter().enumerate() {
        if !prefill_eligible(p) {
            continue;
        }
        let runtime = p.metadata().spec.runtime_type;
        if runtime_specific && runtime.is_specified() && can_pair_on(i, Some(runtime)) {
            if !on_own_runtime {
                on_own_runtime = true;
                open.clear();
            }
            open.push(i);
        } else if !on_own_runtime && can_pair_on(i, None) {
            open.push(i);
        }
    }
    if open.is_empty() {
        let (role, failed_pool) = if prefill_over {
            (WorkerRole::Prefill, &pairs.prefill)
        } else {
            (WorkerRole::Decode, &pairs.decode_pool)
        };
        let admitted = admitted_pool(failed_pool, wire, inputs);
        if let Some(pair) = relaxed_pair(
            registry,
            model_id,
            pairs,
            wire,
            prefill_capacity,
            inputs,
            &admitted,
        ) {
            return pair.map_err(PairMiss::Final).inspect(record);
        }
        debug!(?role, "No available PD pair");
        return Err(nobody_open(
            role,
            failure_from(&admitted, model_id, registry.overload_shed_enabled()),
        ));
    }

    // Workers at their limit leave the candidate set before the policy runs, so a stateful policy
    // never commits a choice the reservation then refuses.
    if let Some(capacity) =
        prefill_capacity.filter(|_| admission_prefilters(prefill_policy.as_ref(), inputs.headers))
    {
        open.retain(|&i| capacity.has_capacity(&pairs.prefill[i]));
        if open.is_empty() {
            return Err(fail(
                WorkerRole::Prefill,
                PlacementFailure::PrefillAtCapacity,
            ));
        }
    }
    let mut prefill = Narrowed::at(&pairs.prefill, open);
    if !inputs.tried.is_empty() && !strict_target(prefill_policy.as_ref(), inputs.headers) {
        prefill.narrow_to(|p| !was_tried(p, inputs.tried));
    }
    let hash_ring = (policy_reads_hash_ring(prefill_policy.as_ref())
        || policy_reads_hash_ring(decode_policy.as_ref()))
    .then(|| policies.hash_ring(registry, model_id))
    .flatten();
    let mut info = SelectWorkerInfo {
        request_text: inputs.text,
        tokens: inputs.tokens,
        headers: inputs.headers,
        routing_key: policies.sticky_header_key(inputs.headers),
        rid_key: inputs.rid_key,
        cache_namespace: inputs.cache_namespace,
        hash_ring,
        role: WorkerRole::Prefill,
        overload_lifted: lift_prefill,
        named: Some(prefill.named()),
    };
    let declined = |role: WorkerRole, policy: &'static str| {
        fail(role, PlacementFailure::PolicyDeclined(policy))
    };
    let Some(prefill_idx) =
        policies.select_worker_for_model(&prefill_policy, model_id, prefill.workers(), &info)
    else {
        if lift_prefill {
            let admitted = admitted_pool(&pairs.prefill, wire, inputs);
            if let Some(pair) = relaxed_pair(
                registry,
                model_id,
                pairs,
                wire,
                prefill_capacity,
                inputs,
                &admitted,
            ) {
                return pair.map_err(PairMiss::Final).inspect(record);
            }
        }
        return Err(declined(WorkerRole::Prefill, prefill_policy.name()));
    };
    let selected_prefill = prefill.workers()[prefill_idx].clone();
    if prefill_capacity.is_some_and(|capacity| !capacity.has_capacity(&selected_prefill)) {
        return Err(fail(
            WorkerRole::Prefill,
            PlacementFailure::PrefillAtCapacity,
        ));
    }
    let decode_runtime = on_own_runtime.then(|| selected_prefill.metadata().spec.runtime_type);
    let mut decode = Narrowed::of(&pairs.partners[prefill.position(prefill_idx)], |d| {
        partner_open(d, decode_runtime)
    });
    if decode.workers().is_empty() {
        debug!(
            ?decode_runtime,
            "The selected prefill's partners went unavailable"
        );
        return Err(fail(WorkerRole::Decode, PlacementFailure::Unavailable));
    }
    retain_decodes_with_a_room(decode_policy.as_ref(), inputs.headers, &mut decode);
    if !inputs.tried.is_empty() && !strict_target(decode_policy.as_ref(), inputs.headers) {
        decode.narrow_to(|d| !was_tried(d, inputs.tried));
    }
    let selected_decode = if lift_decode {
        overload::least_loaded_uniform(decode.workers().iter(), &mut rand::rng())
            .cloned()
            .ok_or_else(|| fail(WorkerRole::Decode, PlacementFailure::Unavailable))?
    } else {
        info.role = WorkerRole::Decode;
        info.overload_lifted = false;
        info.named = Some(decode.named());
        match policies.select_worker_for_model(&decode_policy, model_id, decode.workers(), &info) {
            Some(decode_idx) => decode.workers()[decode_idx].clone(),
            None => return Err(declined(WorkerRole::Decode, decode_policy.name())),
        }
    };
    if prefill_over || lift_decode {
        Metrics::record_worker_overload_fallback(STAGE_SELECTION);
        debug!(
            branch = BRANCH_ALL_OVERLOADED_FALLBACK,
            prefill_pool = prefill_over,
            decode_pool = lift_decode,
            prefill = %selected_prefill.redacted_url(),
            decode = %selected_decode.redacted_url(),
            model_id,
            "Veto fallback: a prefill pool over the overload thresholds placed by its policy, or a decode pool by load"
        );
    }
    let runtime = selected_prefill.metadata().spec.runtime_type;
    let pair = Pair {
        prefill: selected_prefill,
        decode: selected_decode,
        runtime,
    };
    record(&pair);

    debug!(
        prefill = %pair.prefill.redacted_url(),
        decode = %pair.decode.redacted_url(),
        "Selected PD pair"
    );
    Ok(pair)
}

/// Each candidate's gate is read once: a room taken between two reads of the same worker could
/// otherwise narrow the list to nothing.
pub(crate) fn retain_decodes_with_a_room(
    decode_policy: &dyn LoadBalancingPolicy,
    headers: Option<&HeaderMap>,
    decode: &mut Narrowed<'_>,
) {
    if !admission_prefilters(decode_policy, headers) {
        return;
    }
    decode.narrow_to(pd_admission::has_free_room);
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/placement/hold.rs"]
pub(crate) mod hold;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/placement/vetoed_sides.rs"]
mod vetoed_sides;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/placement/key_source.rs"]
mod key_source;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/placement/tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/placement/canary_holders.rs"]
mod canary_holders;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/placement/decode_profile.rs"]
mod decode_profile;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/placement/head_places.rs"]
mod head_places;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/placement/holders_by_profile.rs"]
mod holders_by_profile;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/placement/limit_burst.rs"]
mod limit_burst;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/placement/limit_refusal.rs"]
mod limit_refusal;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/placement/unknown_profile.rs"]
mod unknown_profile;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/placement/tried_workers.rs"]
mod tried_workers;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/placement/open_sides.rs"]
mod open_sides;
