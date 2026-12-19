//! Worker placement shared by the HTTP and gRPC families.
//!
//! Every family used to carry its own copy of the same sequences: take the
//! routing pool for the model, narrow it to the retained wire on a retry,
//! drop unavailable workers unless the policy does that itself, hand the
//! survivors to the policy registry, record the selection; and for a
//! disaggregated request, do that per role from one snapshot under one
//! runtime. This module is those sequences written once. A family still
//! decides which pools it draws from and what a failure means on its wire.
//!
//! Distinct from [`super::worker_selection`], the least-load selector with
//! refresh-on-miss. The provider path uses it, and so does a realtime
//! session's set-up where no engine is started. This is the
//! policy-registry path over the self-hosted routing pools.

use std::{
    borrow::Borrow,
    fmt,
    future::Future,
    num::NonZeroU16,
    pin::Pin,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use axum::{
    http::{header::RETRY_AFTER, HeaderMap, HeaderName, HeaderValue, StatusCode},
    response::Response,
};
use rand::RngExt;
pub(crate) use smg_external_router::error::{
    HOLD_FULL_CODE, HOLD_TIMEOUT_CODE, POLICY_RATE_LIMIT_CODE,
};
// What the cases beside this file read of an answer.
#[cfg(test)]
use smg_grand_central::engine::{BINDING, PROFILE_OVERRIDE, TARGET_WORKER};
pub(crate) use smg_grand_central::tracking::{
    CountAtSend, Placed, PlacedPair, RequestEnd, SharedEnd, Stated, Unsent,
};
use smg_grand_central::{
    engine::{
        Asked, ByHost, Declined, DecodeAsked, Demands, EncodeItems, EncodeLists, Filter, InProcess,
        IssuedSession, LiftedVeto, LimitAmount, MediaCounts, OverlapSource, PairAdmission,
        PairLists, PairSide, Phase, PlaceRequest, Preemptible, References,
        Refusal as EngineRefusal, RefusalBlock, RequestHold as EngineHold, ShedReason, Ticket,
        Turn, Unplaced, WorkerLists,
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
};
use tracing::{debug, warn};

pub(crate) use super::place_request::stating;
use crate::{
    middleware::{
        edge_body::BodyDuties, scheduler::HEADER_X_SMG_PREEMPTED, shutdown_notice::shutting_down,
        ReportedRefusal,
    },
    observability::{
        cache_trace,
        log_throttle::KeyedLogThrottle,
        metrics::{metrics_labels, Metrics},
    },
    policies::{
        as_consistent_hashing,
        hash_ring::{HashRing, Unfilled},
        policy_filters_unavailable_workers, policy_reads_hash_ring, CacheNamespace,
        LoadBalancingPolicy, NamedList, PolicyRegistry, SelectWorkerInfo, UnderController,
        WorkerRole,
    },
    routers::{
        common::{
            header_utils, overload,
            pair_index::PdPairIndex,
            pd_admission,
            place_request::{named_profile, place_request, tried_ids, TriedIds, PROFILE_HEADER},
            prefill_admission::{PrefillCandidateError, PrefillSelectionContext},
            retry::mark_non_retryable,
            snapshot::{
                EncodeColumns, ModelWorkerSnapshot, RoutingPool, WorkerRegistry, WorkerRegistryExt,
            },
        },
        error,
    },
};

/// The wire a retained plan was built for. Retry re-selection filters
/// candidates to this (runtime, transport): the plan's proto flavor and its
/// stop-resolution are wire-specific and cannot be rebuilt post-drop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WireConstraint {
    pub runtime: RuntimeType,
    pub connection: ConnectionMode,
    /// The retained plan carries media references. Placement pins only the
    /// runtime and transport; the gRPC selection helpers derive their
    /// candidate predicate from this flag.
    pub requires_media_refs: bool,
    /// With `requires_media_refs`: which of the workers that process them the
    /// plan may use; the gRPC selection helpers derive their candidate
    /// predicate from it as from the flag above.
    pub pipeline: PipelinePin,
    /// With `requires_media_refs`: the references carry per-item hints, so
    /// only a worker that applies them may take the plan; the gRPC selection
    /// helpers derive their candidate predicate from it as from the pin.
    pub hints: bool,
    /// With `requires_media_refs`: the references carry a non-`auto` per-item
    /// `detail` override, so only a worker that applies `detail`
    /// (`mm_item_detail` or a prepared-input encoder) may take the plan.
    pub detail: bool,
}

/// Which of the workers that process media references a forwarded plan may
/// use: those running the gateway's own pipeline alone (a family whose anchor
/// only that pipeline expands), those running the engine's own processor
/// alone (audio, which the pipeline does not take), or either.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PipelinePin {
    #[default]
    Any,
    Only,
    Never,
}

impl WireConstraint {
    /// Whether `worker` is on `wire`: its runtime and its transport when a
    /// retry pins one, any worker when none is pinned. The one predicate
    /// every narrowing to a retained plan's wire goes through, so the pools
    /// a placement searches and the ones it judges cannot drift apart.
    pub(crate) fn admits(wire: Option<Self>, worker: &dyn Worker) -> bool {
        wire.is_none_or(|wire| RoutingSnapshot::wire_of(worker) == (wire.runtime, wire.connection))
    }
}

/// Whether an explicit target under consistent hashing holds the request
/// to that worker: it indexes the unfiltered candidate set and stays
/// strict, so the request waits for that worker (checked after selection,
/// or at the gate) instead of moving to another one. The one spelling of
/// the rule for the admission pre-filters and the retry's narrowing.
pub(crate) fn strict_target(policy: &dyn LoadBalancingPolicy, headers: Option<&HeaderMap>) -> bool {
    as_consistent_hashing(policy).is_some()
        && header_utils::extract_target_worker(headers).is_some()
}

/// Whether an admission pre-filter may drop full workers from a role's
/// candidate set before `policy` runs over it (Prefill admission's capacity,
/// the decode pick's rooms): never under a [`strict_target`].
pub(crate) fn admission_prefilters(
    policy: &dyn LoadBalancingPolicy,
    headers: Option<&HeaderMap>,
) -> bool {
    !strict_target(policy, headers)
}

/// A per-request candidate predicate: a worker it rejects is never selected.
pub(crate) type CandidateFilter<'a> = &'a (dyn Fn(&dyn Worker) -> bool + Sync);

/// The read of a model's pair index as it stands now, for a pair's decode
/// asked again behind its prefill ([`decode_again`]). The read costs a
/// snapshot and an index, so a route hands it as a call: Grand
/// Central's arm alone makes it, once, for a decode that stands chosen. A
/// classic pair reads nothing, and so does a decode booked with its
/// prefill.
pub(crate) type PairsAgain<'a> = &'a dyn Fn() -> Arc<PdPairIndex>;

/// Everything a single-worker placement reads from the request.
#[derive(Clone, Copy, Default)]
pub(crate) struct PlacementInputs<'a> {
    /// Request text for cache-aware routing.
    pub text: Option<&'a str>,
    /// Tokenized request, or a valid routing-tokens hint, for prefix hashing.
    pub tokens: Option<&'a [u32]>,
    /// Request headers for header-based policies and the routing-key hint.
    pub headers: Option<&'a HeaderMap>,
    /// Session key derived from the body's `rid`.
    pub rid_key: Option<&'a str>,
    /// The body's `rid` as the request states it, its retry and turn
    /// suffixes with it: the request's own id. No classic policy reads it.
    /// Grand Central is handed it and derives the routing value by its
    /// document's own rule, so it is stated whether or not the sticky
    /// override derives a key.
    pub rid: Option<&'a str>,
    /// The request's cache partition, when set.
    pub cache_namespace: Option<CacheNamespace>,
    /// Extra per-request candidate predicate; a worker it rejects is never
    /// selected (e.g. only workers that process media references themselves,
    /// or none that already answered this request definitively). It is asked
    /// once a candidate in a pass of the selection, which runs once more when
    /// it found nobody available and a candidate has come free since (see
    /// `select_among`), and while it refuses nobody the selection runs over
    /// the pool as drawn.
    pub candidate_filter: Option<CandidateFilter<'a>>,
    /// Engines (by base URL) a failed attempt of this request already
    /// dispatched to. A retry skips them while another available candidate
    /// is left to take the request, so a policy that would re-select the
    /// same worker deterministically (a routing key, a cached prefix) moves
    /// on instead of replaying on the worker that just failed. A pool with
    /// nothing else left is used whole, so a single worker is retried as
    /// before. A pair placement judges each side on its own: the prefill
    /// side skips them while another open prefill is left, the decode side
    /// while the picked prefill has another open partner, each after its
    /// admission filter, so a tried worker with a place for the request is
    /// not given up for one that has none.
    pub tried: &'a [String],
    /// The route's hold for the request ([`RequestHold`]): where Grand
    /// Central's admission step leaves a ticket for the route, and the
    /// turn the request holds on a later ask. A route that waits lends one
    /// under an engine, whoever decides. `None` for every other
    /// request: a ticket issued to one is given up where the answer is
    /// read.
    pub hold: Option<&'a RequestHold>,
    /// Whether the route asks Grand Central this request again at one
    /// attempt: a selection that the prefill admission runs again
    /// ([`Self::at_run`]), and the encode route's asks behind its first in
    /// one run. A pair's placement sets it too, for the one ask more that
    /// it makes itself behind a shed (`pair_came_free`). A pair's request
    /// then states it, and no ticket (`with_pair_request`). A single
    /// request is asked once.
    pub asked_again: bool,
    /// The first reason the controller did not place this request.
    /// A later local selection carries it to the first send.
    pub missed: Option<&'a OnceLock<ByHost>>,
}

/// What a selection that the prefill admission runs more than once keeps
/// across its runs ([`PlacementInputs::at_run`]).
#[derive(Default)]
pub(crate) struct Runs {
    ran: bool,
    missed: OnceLock<ByHost>,
}

impl<'a> PlacementInputs<'a> {
    /// These inputs at one run of a selection that the prefill admission
    /// runs as its request arrives and again behind a wait for a slot. The
    /// first run states the request as it stands, and each later one as
    /// asked again, under the first run's miss.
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

    /// These inputs at the ask ahead of those runs ([`Asking::ask_pair`]):
    /// what the ask misses is kept for them.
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

/// The pool a placement draws from, before the availability filter.
///
/// A list of the snapshot, borrowed, so the hot path does not clone one per
/// request; a caller that narrows it further keeps its own.
pub(crate) enum Candidates {
    Shared(Arc<[Arc<dyn Worker>]>),
    Pinned(Vec<Arc<dyn Worker>>),
}

impl Candidates {
    /// `pool` whole, or its part on `wire` when a retry pins the retained
    /// plan's runtime and transport.
    pub(crate) fn of(
        snapshot: &ModelWorkerSnapshot,
        pool: RoutingPool,
        wire: Option<WireConstraint>,
    ) -> Self {
        Self::Shared(Arc::clone(drawn_list(snapshot, pool, wire)))
    }

    pub(crate) fn as_slice(&self) -> &[Arc<dyn Worker>] {
        match self {
            Self::Shared(shared) => shared,
            Self::Pinned(pinned) => pinned,
        }
    }

    /// The snapshot's own list, when the candidates are one.
    #[cfg(test)]
    fn shared(&self) -> Option<&Arc<[Arc<dyn Worker>]>> {
        match self {
            Self::Shared(shared) => Some(shared),
            Self::Pinned(_) => None,
        }
    }
}

/// The list of `snapshot` a placement draws from: `pool` whole, or its part
/// on the retained plan's `wire`.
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

/// The candidates of one selection as a part of a list the routing snapshot
/// owns: each kept worker beside its position in that list. Every narrowing
/// goes through here, so a position never names another worker than the
/// handle beside it, and the policy is told which list its candidates are
/// cut from ([`NamedList`]).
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

    /// The workers of `list` that `keep` accepts, in the list's order.
    pub(crate) fn of(
        list: &'a Arc<[Arc<dyn Worker>]>,
        mut keep: impl FnMut(&Arc<dyn Worker>) -> bool,
    ) -> Self {
        // Sized once for the whole list: two allocations a narrowing, however
        // many workers it keeps.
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

    /// The candidates, in the list's order.
    pub(crate) fn workers(&self) -> &[Arc<dyn Worker>] {
        &self.workers
    }

    /// The position in the list of candidate `candidate`.
    fn position(&self, candidate: usize) -> usize {
        self.positions[candidate]
    }

    /// The candidates as a policy is told of them.
    fn named(&self) -> NamedList<'_> {
        NamedList {
            list: self.list,
            positions: Some(&self.positions),
        }
    }

    /// Keep the candidates `keep` accepts, when it accepts some and refuses
    /// some; otherwise the candidates stay as they are. `keep` is asked
    /// once a candidate, the kept ones stay in their order, and nothing is
    /// allocated.
    fn narrow_to(&mut self, mut keep: impl FnMut(&dyn Worker) -> bool) {
        // The kept candidates move to the front, in their order; the others
        // end up behind them and are cut off only when there is someone to
        // keep and someone to cut.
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

/// Why a placement produced nothing, judged from exactly the pool selection
/// drew from.
#[derive(Debug)]
pub(crate) enum PlacementFailure {
    /// Nothing serves the model on this wire.
    NoCandidates,
    /// Every candidate vetoed the request as overloaded; carries the shed.
    AllOverloaded(Response),
    /// Candidates exist but none is available (health, circuit breaker).
    Unavailable,
    /// Available candidates existed but the named policy picked none.
    PolicyDeclined(&'static str),
    /// Both pools have workers, whatever their availability, but no prefill
    /// shares a KV transfer protocol with any decode (#2483): judged from
    /// membership alone, since it cannot change until membership does.
    /// Carries each pool's pairing keys and the components the pools
    /// disagreed on.
    NoCompatiblePair {
        prefill: Vec<String>,
        decode: Vec<String>,
        mismatches: Vec<String>,
    },
    /// Every prefill worker that could serve the request is at its Prefill
    /// admission limit. Selection was not run; the request waits for a slot.
    PrefillAtCapacity,
    /// The policy spec in force binds no plan of the request's kind for the
    /// model: Grand Central's verdict on the spec, judged from no pool.
    /// Carries the refusal ([`no_plan_bound`]).
    NoPlanBound(Response),
    /// Grand Central refused the decision: the gateway's own fault and not
    /// the fleet's state, judged from no pool. Carries the refusal
    /// ([`decision_failed`]).
    DecisionFailed(Response),
    /// Grand Central refused the request by a typed word of its own ([`EngineRefusal`]): a limit of
    /// the policy spec in force, a full hold of it or its closed step. The spec's verdict, judged
    /// from no pool. Carries the answer ([`refusal_answer`]). So is a request that names a profile
    /// its binding cannot take ([`unknown_profile`]).
    Refused(Response),
    /// Candidates exist and are not shed whole for overload, and Grand
    /// Central shed the request under this name, the one its answer
    /// carries. A route answers its client as for [`Self::Unavailable`],
    /// and the name is for the refusal line of that answer
    /// ([`shed_under`]).
    ShedUnder(&'static str),
}

impl PrefillCandidateError for PlacementFailure {
    fn is_at_capacity(&self) -> bool {
        matches!(self, Self::PrefillAtCapacity)
    }
}

/// A selected prefill/decode pair.
pub(crate) struct Pair {
    pub prefill: Arc<dyn Worker>,
    pub decode: Arc<dyn Worker>,
    /// The selected prefill worker's runtime, which under a homogeneous
    /// caller is the runtime both pools run.
    pub runtime: RuntimeType,
}

impl From<Pair> for PlacedPair {
    /// A pair the classic policies picked: the two handles, each with its
    /// one empty word.
    #[inline(always)]
    fn from(pair: Pair) -> Self {
        Self::of(pair.prefill.into(), pair.decode.into(), pair.runtime)
    }
}

/// Which role of a pair placement failed, and why. Boxed at the `Err`
/// site: a shed verdict carries a whole response.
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

/// An encoder can saturate before the pair is checked. The 503 built for
/// it counts a shed, unless a side of the pair is refused whole
/// ([`Self::Saturated`]).
pub(crate) enum EngineMiss {
    Pair(Box<PairFailure>),
    /// The engine shed the request as saturated. The role is the side of
    /// the pair whose every worker the request may use is refused by its
    /// certificate, where there is one ([`saturated_encode`]). That side
    /// is no overload: it is answered [`no_trusted_workers`], and no shed
    /// is counted. The route reads the miss behind the partition gap,
    /// which no retry mends.
    Saturated(Option<WorkerRole>),
}

impl EngineMiss {
    pub(crate) fn into_failure(self, model_id: &str) -> Box<PairFailure> {
        match self {
            Self::Pair(failure) => failure,
            Self::Saturated(Some(role)) => Box::new(PairFailure {
                role,
                verdict: PlacementFailure::Refused(no_trusted_workers(model_id)),
            }),
            Self::Saturated(None) => Box::new(PairFailure {
                role: WorkerRole::Decode,
                verdict: PlacementFailure::AllOverloaded(overload::selection_shed(model_id)),
            }),
        }
    }
}

/// The candidates for `model_id` in `pool`, narrowed to `wire` when a retry
/// pins the retained plan's runtime and transport.
pub(crate) fn candidates(
    registry: &WorkerRegistry,
    model_id: &str,
    pool: RoutingPool,
    wire: Option<WireConstraint>,
) -> Candidates {
    Candidates::of(&registry.get_routing_snapshot(model_id), pool, wire)
}

/// The part of `candidates` a request's `filter` accepts, in their order,
/// where it refuses one of them. `None` where no filter is stated or it
/// refuses nobody (a media or context demand every worker meets): the
/// candidates stay as they were drawn and nothing is collected. Each
/// candidate is asked once.
///
/// The one narrowing by a request's own rule. The selection hands its policy
/// what is left.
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

/// The model's hash ring as one request lends it to Grand Central
/// ([`LentRing`]), read where the engine's document places a request of
/// its phases by a ring and nowhere else.
///
/// A classic ring policy is handed the model's ring for every list a
/// request is placed over: the pool's own, the part of it on a retry's
/// pinned wire, the part a request's own rule admits (`select_pass`). The
/// engine is lent that ring for the same requests and walks it as the
/// classic policy does ([`HashRing::find_healthy_url`]), so a routing value
/// keeps the worker it has.
enum ModelRing<'a> {
    /// The document places no request of these phases by a ring: none is
    /// read.
    Unread,
    /// The ring of the generation the request's list is read from, once it
    /// is filled. It is borrowed from that snapshot: the request takes no
    /// count of the ring.
    Own(&'a HashRing),
    /// The ring the registry answers until then, kept from another
    /// generation ([`PolicyRegistry::hash_ring_of`]).
    Kept(Arc<HashRing>),
    /// No ring is kept for the model, as for its first requests. A classic
    /// ring policy places such a request by its key's position over the
    /// eligible workers, and the engine places it so over a ring that holds
    /// no worker ([`Unfilled`]).
    Unfilled,
}

impl<'a> ModelRing<'a> {
    /// The ring for a request of `model_id` decided in `phases`, whose list
    /// is read from `generation`. No ring is read where no decision of one
    /// of `phases` places by one under the document in force
    /// ([`InProcess::needs_ring`]).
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

    /// The ring for a request decided in `phases` whose caller holds no
    /// snapshot: the one the registry answers for `model_id` now, as the
    /// classic selection reads it for such a list.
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

    /// The ring the registry answered for a generation whose own is not
    /// filled.
    fn standing(ring: Option<Arc<HashRing>>) -> Self {
        ring.map_or(Self::Unfilled, Self::Kept)
    }

    /// The ring as the engine's request carries it.
    fn lent(&self) -> Option<&dyn LentRing> {
        match self {
            Self::Unread => None,
            Self::Own(ring) => Some(*ring),
            Self::Kept(ring) => Some(&**ring),
            Self::Unfilled => Some(&Unfilled),
        }
    }
}

/// The lines that say Grand Central refused a decision, a model at a
/// time under the refusal lines' own allowance: an engine that refuses one
/// request may refuse the next ones alike.
static ENGINE_REFUSED_LOG: KeyedLogThrottle = KeyedLogThrottle::new(
    REFUSAL_LINES_PER_SECOND,
    Duration::from_secs(1),
    REFUSAL_LOG_MODELS,
);

/// Writes why Grand Central placed nothing for a request. A decision
/// the engine refused ([`Unplaced::Refused`]) is the engine's own fault and
/// not the fleet's state, a stage that panicked among them: its line is
/// written at `warn`. Every other answer is written at `debug` under
/// `placed_none`.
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

/// Why a single placement placed nobody, in the words a route answers by. A classic pass says
/// nothing ([`Self::UNSAID`]), [`Unnamed::ClassicOverloaded`], or [`Unnamed::ClassicDeclined`].
/// Under Grand Central it is the engine's answer ([`Unplaced`]), read
/// once where the engine is asked ([`Self::of`]). The miss stays two words wide: only a refusal or
/// a decline needs a box. The engine's own line keeps the whole answer ([`report_unplaced`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SingleMiss {
    /// Stage for `classify_miss` and the refusal log. After typed refusals and declines,
    /// `from_call` restores `not-overloaded` for `Saturated` even if a controller hid the stage.
    Shed(&'static str),
    /// `None` leaves the answer to the pool or the request's ticket.
    Unnamed(Option<Box<Unnamed>>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Unnamed {
    /// Classic selection saw every routable candidate overloaded under `--worker-overload-shed`.
    ClassicOverloaded,
    /// Classic selection rejected an unparsable or out-of-range strict target.
    ClassicDeclined,
    /// The policy spec in force binds no single-request plan for the model
    /// ([`Declined::Unbound`]).
    Unbound,
    /// The request names a profile that its binding cannot take
    /// ([`Declined::Profile`]).
    Profile,
    /// Grand Central refused the decision ([`Unplaced::Refused`]).
    Refused,
    Typed(EngineRefusal, Option<RefusalDetails>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RefusalDetails {
    amount: Option<LimitAmount>,
    block: Option<RefusalBlock>,
}

impl SingleMiss {
    /// The miss of a classic pass, which says nothing.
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

    fn of(unplaced: &Unplaced) -> Self {
        Self::from_call(unplaced, None)
    }

    #[cold]
    pub(in crate::routers) fn from_call(miss: &Unplaced, details: Option<RefusalDetails>) -> Self {
        match (miss.refusal(), miss.declined(), miss) {
            (Some(refusal), _, _) => Self::unnamed(Unnamed::Typed(refusal, details)),
            (_, Some(Declined::Unbound), _) => Self::unnamed(Unnamed::Unbound),
            (_, Some(Declined::Profile), _) => Self::unnamed(Unnamed::Profile),
            (_, None, Unplaced::Shed { reason, .. }) if *reason == ShedReason::Saturated => {
                Self::Shed(NotOverloaded.name())
            }
            (_, _, Unplaced::Shed { emptied_by, .. }) => Self::Shed(emptied_by),
            (_, _, Unplaced::Refused(_)) => Self::unnamed(Unnamed::Refused),
            _ => Self::UNSAID,
        }
    }
}

/// The origin a row of a traced request's decision record states where
/// Grand Central picked. The gateway writes such a row behind the engine's
/// answer, and it holds no prediction, score or gate: the engine's stages
/// write none into the record.
const BY_ENGINE: &str = "engine";

/// One row of a traced request's decision record for a list Grand
/// Central was asked over: `seen`, the list as it stood ahead of the engine's
/// call ([`cache_trace::observe`]), under the name `policy` answers, with
/// the worker the engine picked from it, or none. Where the request is not
/// traced nothing is written and the name is not asked.
fn engine_row(
    seen: Option<cache_trace::Observed>,
    policy: impl FnOnce() -> &'static str,
    picked: Option<&Arc<dyn Worker>>,
) {
    if let Some(seen) = seen {
        cache_trace::selection_of(policy(), BY_ENGINE, seen, picked);
    }
}

/// A pair's side as a row of the decision record names it: the side as the
/// settings name its policy, and the side as a document names it.
type RowSide = (crate::policies::Side, Phase);

/// The prefill side of a pair's rows.
const PREFILL_ROW: RowSide = (crate::policies::Side::Prefill, Phase::Prefill);

/// The decode side of a pair's rows.
const DECODE_ROW: RowSide = (crate::policies::Side::Decode, Phase::Decode);

/// The name a row of a traced request's decision record states: `label`,
/// the label of the profile that picked. `side` is the pair's side the row
/// is of, `None` for a single request's row.
///
/// Where the gateway runs the document its routing settings mean, a row
/// reads as a classic one in two cases. The engine names no profile: the
/// row is under the name the settings give the main policy, or the side's
/// ([`PolicyRegistry::policy_name`], [`PolicyRegistry::side_policy_name`]).
/// The profile is named for its side, as that document names a pair's two
/// profiles, each the side's policy as the settings write it: the row is
/// under the side's policy too.
///
/// Under a supplied document ([`PolicyRegistry::runs_supplied_document`])
/// the settings name nothing that runs: the label stands as the engine
/// gives it, and a row whose profile the engine does not name states no
/// policy.
///
/// The selection metric counts a placement under this name too, a single
/// request's and each side's of a pair, whether or not a row is written.
/// Where the name is empty the count falls to the name the settings give
/// the main policy, or the side's, which under a supplied document names
/// nothing that runs. A refused placement counts no selection.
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

/// Observes the match ratio a classic cache-aware selection observes of the
/// worker it chose ([`Metrics::record_cache_aware_match_ratio`]): the share
/// of the request's blocks a placement states its worker holds
/// ([`Placement::overlap`]), a miss as zero. `blocks` of `of` are that
/// statement's two numbers. One that states nothing, `of` at zero, observes
/// nothing. It is observed under the selection [`BY_ENGINE`]: no selection
/// policy of the gateway decided it.
fn observe_match_ratio(blocks: u16, of: u16) {
    if of != 0 {
        Metrics::record_cache_aware_match_ratio(BY_ENGINE, f64::from(blocks) / f64::from(of));
    }
}

/// Counts the source of a routing key as the gateway's own sticky override
/// counts it (`smg_routing_key_source_total`): once for a side whose
/// placement states one ([`Placement::key_read`]). That override counts a
/// key where it enters its selection over a policy that does not place by
/// the key itself. The engine's answer states the same of a side: its
/// sessions rule read the key as an override of the side's own picker. A
/// side that states none counts nothing, and neither does a request the
/// engine refused: no answer states its key. Nor does a request a
/// controller placed: its answer carries no word of a rule's read.
///
/// The test stands in line, one compare a side. The writer stands out of
/// line ([`count_key_source`]): a request with no key holds none of it.
#[inline]
fn count_key_read(read: KeyRead) {
    if read != KeyRead::NONE {
        count_key_source(read);
    }
}

/// [`count_key_read`] of a side that states a source, under the series' two
/// values: `header`, and `rid` for the request's own id.
#[inline(never)]
fn count_key_source(read: KeyRead) {
    let source = match read {
        KeyRead::HEADER => "header",
        KeyRead::REQUEST_ID => "rid",
        _ => return,
    };
    Metrics::record_routing_key_source(source);
}

/// Grand Central's answer for a single request over `lent`, the
/// request's list with its cell: what `inputs` state of the request
/// is handed as the engine reads it ([`place_request`]), with `ring`, the
/// model's hash ring ([`ModelRing`]), and the engine places the request
/// with one call. A request pinned to `wire` states it as its demand, and
/// the engine decides among the list's workers on that wire. Where the
/// engine names no worker, the route keeps its verdict in `SingleMiss`.
///
/// Records the selection metric under the chosen worker's own transport
/// label, as a classic selection does, and under the name of the request's
/// row, written or not ([`row_name`]): the label of the profile that picked.
/// A placement that names no profile is counted under the name the settings
/// give the main policy ([`PolicyRegistry::policy_name`]). The name is read
/// off the settings: no policy object is asked.
///
/// Observes the match ratio of the worker the request goes to
/// ([`observe_match_ratio`]). One observation a placement that states one,
/// under any profile whose stages read who holds the prompt. A placement
/// that states nothing observes nothing: a profile that reads no such row,
/// a request the sessions rule placed and keeps from the profile, and a
/// request that goes to a later target of its pick, which is another worker.
/// A head that a lent placement map names observes nothing either
/// ([`OverlapSource::Map`]): the engine states it for its count of sends,
/// and a classic selection observes no match ratio under a hash index.
///
/// A traced request's decision record takes one row, as a classic
/// selection's does ([`PolicyRegistry::select_worker_for_model`]): the
/// list as it stands ahead of the engine's call, and the worker picked, or
/// no worker, under the row's name ([`row_name`]). Its origin is
/// [`BY_ENGINE`].
///
/// A list of no workers is lent on with a cell of this call's own, because
/// the worker registry builds that list once and never publishes it again:
/// the cell kept beside it would take one value of the engine for each spec
/// put in force, and every request for a model no worker serves would walk
/// them. The engine decides and refuses over such a list as over any, and
/// the value it makes falls with the call.
///
/// `COUNTED` says whether the placement writes its row of the selection
/// metric ([`placed_of`]).
///
/// `answer` is what the gateway's controller answered for the request,
/// where the route asked it ([`Asking::ask`]) and holds the answer. The
/// request is then placed by that answer, over the request as it is
/// stated here: the crate's one placing call takes the answer
/// ([`InProcess::place_by`]). When the engine gives up a pick, a local
/// placement carries the reason's counter to the send. With no answer
/// the engine uses the profile the request names ([`place_named`]).
/// No other place knows who answers. The answer is one
/// pointer wide ([`AskedSingle`]): a selection that may hold one is handed
/// one word, and pays one test of it where its two roads part
/// ([`OwnPlacer::select_single_of`]).
///
/// A caller that asked nobody hands [`Unasked`], a type of no size, and
/// the engine places the request. This body is built once for each of the
/// two. A copy holds its own arm alone: no test of an answer, no drop of
/// one, and no move of the placement on its way on. So the engine's own
/// road is built as it stands with no controller in the code.
///
/// Laid by force into the engine's arm over a snapshot, its one caller
/// ([`single_over_by_engine`]), as is its closure, from a block so that it
/// bears the attribute: no call between the route's statement and the engine.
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
            // A realtime session's set-up writes no selection metric. No
            // response of the gateway bears its answer, so its request gives
            // the lent value back and is issued no session id.
            if !COUNTED {
                request.issued_session = None;
            }
            let held: Option<AskedSingle<'k>> = answer.into();
            // The carrier's one pointer is the crate's answer.
            let held = held.map(|asked| *asked.0);
            // A copy of this body built with no answer holds the engine's own
            // call alone, under the profile the request names
            // ([`place_named`]). An answer keeps the name its ask stated. Under
            // its handler's watch the request may be put out ([`consenting`]):
            // the call takes its words by value, so that none of them is kept
            // in memory for it.
            let request = &*request;
            // Passing the list and placement directly avoids an extra copy of each.
            placed_of::<COUNTED>(
                policies,
                model_id,
                cache_trace::observe(snapshot.pool(pool)),
                consenting(engine, move || match held {
                    Some(_) => engine.place_by(request, held).0,
                    None => place_named(engine, request, inputs.headers),
                }),
                |miss| keep_miss(request, inputs.hold, engine, miss),
            )
            // A realtime set-up writes no selection row, but its fallback
            // to an overloaded worker is counted, as classic counts it.
            .inspect(|_| count_fallback(request.lifted_veto()))
        }
    };
    // The answer says the session id the call was issued, off the value the
    // request was lent ([`Placed::issuing`]): the route writes both on its
    // response ([`insert_issued_session`]).
    let says = |placed: Result<Placed, SingleMiss>, issued: &IssuedSession<'_>| {
        placed.map(|placed| placed.issuing(issued))
    };
    with_single_request::<false, _>(
        engine, model_id, snapshot, pool, ring, wire, inputs, stated, places, says,
    )
}

/// The gateway's own engine's placement of `request`, under the profile its
/// `headers` name ([`named_profile`]). A request that names none is placed
/// by [`InProcess::place`], as it was before the header was read: under a
/// spec that lets no request name its profile, that is one test of the
/// engine's word more.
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

/// Makes the engine's request for a single placement over `snapshot`'s
/// `pool` and hands it to `with`: what [`placed_by_engine`] states of a
/// request, for each call that states one. A gateway under a controller
/// states its request twice, once on each side of its wait for the
/// controller's answer.
///
/// Under a spec in force that issues session ids the request is lent a
/// value of this call's own for the id the engine issues it
/// ([`IssuedSession`]), and `says` is handed that value with the call's
/// answer: a call whose answer bears the id puts it there
/// ([`Placed::issuing`]). Under any other spec the engine asks such a value
/// nothing, so the call lends none and runs no `says`: it pays one read of
/// the engine's word ([`InProcess::issues_session_ids`]). A call whose
/// answer no response of the gateway bears takes the value off its request,
/// which is then issued no id.
///
/// A list of no workers is lent on with a cell of this call's own, as
/// [`placed_by_engine`] says.
///
/// `REALTIME` states one hard demand more, a worker that takes a realtime
/// session: the ask of a session's set-up alone ([`Asking::ask_realtime`]).
/// The gateway's own engine holds a set-up by its route's rule, and the
/// gateway's rows state no such fact. No response of the gateway bears a
/// set-up's answer, so that ask's request is lent no value for an issued
/// id: its frame states none as its key.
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

    // Made where the list holds no worker alone: a list with workers pays
    // the test of its length.
    let own;
    let mut lent = snapshot.lent(pool);
    if lent.workers.is_empty() {
        own = smg_grand_central::engine::ListCell::default();
        lent.cell = &own;
    }
    let mut tried = TriedIds::new();
    // Asked on a retry alone: a first attempt tried no engine and pays no call.
    if !inputs.tried.is_empty() {
        tried_ids(snapshot.routing(), pool, inputs.tried, &mut tried);
    }
    let lacking = Cell::new(None);
    let block = Cell::new(None);
    let lifted = Cell::new(LiftedVeto::None);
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
    // The turn the request holds, where its route waited for one.
    request.ticket = inputs.hold.and_then(RequestHold::stated);
    // The value lives in the arm that lends it, and that arm hands it on
    // with the answer: a request that is lent none runs no line of either.
    if !REALTIME && engine.issues_session_ids() {
        let own_id = request.explain_id_header.unwrap_or_default();
        let issued = IssuedSession::over(request.headers, own_id);
        request.issued_session = Some(&issued);
        let answer = with(&mut request);
        return says(answer, &issued);
    }
    with(&mut request)
}

/// What a call hands its request's maker for `says` where its answer bears
/// no issued id: the answer as the call made it.
fn no_id<R>(answer: R, _: &IssuedSession<'_>) -> R {
    answer
}

/// What a route keeps of an answer for a single request, the engine's own
/// or a controller's as placed here: the selection metric, the match ratio
/// and the traced row of [`placed_by_engine`], over `seen`, the list as it
/// stood ahead of the call that answered.
///
/// `COUNTED` says whether the answer writes its row of the selection
/// metric. One road writes none: a realtime session's set-up, which counts
/// no selection with no engine either
/// ([`OwnPlacer::select_single_uncounted`]). Everything else of an answer is
/// kept for both.
///
/// `missed` saves a ticket or returns the details of an immediate refusal.
#[inline(always)]
fn placed_of<const COUNTED: bool>(
    policies: &PolicyRegistry,
    model_id: &str,
    seen: Option<cache_trace::Observed>,
    answer: Result<Placement<'_>, Unplaced>,
    missed: impl FnOnce(&Unplaced) -> Option<RefusalDetails>,
) -> Result<Placed, SingleMiss> {
    let placement = match &answer {
        Ok(placement) => placement,
        Err(unplaced) => {
            let details = missed(unplaced);
            report_unplaced(model_id, unplaced, "Grand Central placed no worker");
            engine_row(seen, || row_name(policies, None, ""), None);
            return Err(SingleMiss::from_call(unplaced, details));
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
    // The statement's own test first: a placement that states nothing
    // reads no source.
    let stated = placement.overlap;
    if stated.of != 0 && stated.source != OverlapSource::Map {
        observe_match_ratio(stated.blocks, stated.of);
    }
    // The sticky override's count of the key's source, by what the answer
    // states of the request's one side. A controller's states none.
    count_key_read(placement.key_read()[0]);
    let named = || row_name(policies, None, placement.profile);
    engine_row(seen, named, Some(&placement.worker));
    match answer {
        Ok(placement) => Placed::try_from(placement).map_err(unexpected_pair),
        // Answered above, with its report: this arm only completes the match.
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

/// Writes on a response's `headers` the session id the request of `placed`
/// was issued, under the header its binding reads the id from
/// ([`Placed::issued_session`], [`Placed::issued_session_header`]). The
/// client sends the id back under that header, and its next request
/// follows the pin. The gateway's value stands over one an upstream set
/// under the name.
///
/// Nothing for an answer that was issued none: a request that brought its
/// key, a spec that issues none, a classic answer. For a pair the route
/// hands the decode's answer.
#[inline]
pub(crate) fn insert_issued_session(headers: &mut HeaderMap, placed: &Placed) {
    if let Some(IssuedHeader(name, value)) = issued_session_header(placed) {
        headers.insert(name, value);
    }
}

/// The header of the session id a request was issued, by its name and
/// value. A chat answer of the gRPC pipeline keeps it in its extensions
/// beside the header itself: the name is the binding's, which a road that
/// builds its own answer of that one's parts does not know.
#[derive(Clone)]
pub(crate) struct IssuedHeader(pub HeaderName, pub HeaderValue);

/// The header [`insert_issued_session`] writes for `placed`: for a route
/// whose answer is gone where its response stands.
///
/// In line at each response's site: an answer that was issued none ends
/// here in one test, with no call. The header's making is out of line
/// ([`issued_header`]).
#[inline]
pub(crate) fn issued_session_header(placed: &Placed) -> Option<IssuedHeader> {
    issued_header(placed, placed.issued_session_header()?)
}

/// [`issued_session_header`] for an answer that was issued an id, which
/// goes back under the header `under`. Out of line: no other answer runs
/// it.
#[inline(never)]
fn issued_header(placed: &Placed, under: &str) -> Option<IssuedHeader> {
    let value = HeaderValue::from_str(placed.issued_session()?).ok()?;
    Some(IssuedHeader(HeaderName::try_from(under).ok()?, value))
}

/// [`select_single`] where the gateway started Grand Central, out of
/// line: the engine places the request over the pool's list of the model's
/// snapshot as it stands now. `stated` is the route's call, handed on
/// unmade. `COUNTED` is the answer's ([`placed_of`]).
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
    let snapshot = registry.get_routing_snapshot(model_id);
    single_over_by_engine::<COUNTED>(
        engine, policies, model_id, &snapshot, pool, wire, inputs, stated, Unasked,
    )
}

/// The placer's selection over a snapshot where the gateway started Grand
/// Central ([`OwnPlacer::select_single_of`]), out of line: the engine
/// places the request over the pool's list as the snapshot
/// lends it ([`ModelWorkerSnapshot::lent`]), on the hash ring of that
/// snapshot ([`ModelRing::of`]). A request pinned to a wire, as a retry is
/// to its retained plan's, is placed over the same list and stays on the
/// wire by its demand ([`place_request`]): the list states each worker's
/// wire, and the engine decides among the workers on the request's. The
/// engine keeps a list's turn and its records with the list, so they are
/// the pool's. The route's call that states the request ([`Stated`]) is
/// made here. `COUNTED` is the answer's ([`placed_of`]). `answer` is the
/// controller's answer the route holds for the request, or [`Unasked`]
/// ([`placed_by_engine`]): the function is built once for each.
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

/// Inlined into both fronts: `single_by_engine`'s out-of-line call to `single_of_by_engine`
/// cost 40 instructions a decision (Callgrind).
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

/// Pick one worker for `model_id` from `pool`, or say what the placement
/// says of placing nobody ([`SingleMiss`]): a classic pass says nothing, and
/// the engine says what a route answers by ([`miss_failure`]). Records the
/// selection metric under the chosen worker's own transport label.
///
/// This function and the placer's selection over a snapshot
/// ([`OwnPlacer::select_single_of`]) are thin fronts, always inlined where
/// a route calls them. The registry's engine is read once a request.
/// Where the gateway started none each calls the classic
/// selection, which stands as its own function as it did before the engine
/// and answers the worker's handle alone. Where it started one the engine
/// places the request, out of line.
///
/// `stated` states what the engine alone reads of the request
/// ([`Stated`]). The front hands the call on unmade to the engine's arm,
/// which stands out of line and makes it: a classic placement is handed
/// nothing of it, and a caller that states nothing compiles to the code
/// it had with no such argument.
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

/// The gateway's own placer of a single request: its engine where it
/// started one, else the classic policies. It holds the registry's engine
/// as its maker read it ([`PolicyRegistry::engine`]), so a route that read
/// the engine to learn who decides its request ([`Self::decider`]) reads it
/// once, as every other request does.
#[derive(Clone, Copy)]
pub(crate) struct OwnPlacer(pub(crate) Option<&'static InProcess>);

impl OwnPlacer {
    /// Who decides a request this placer would place, a single request or
    /// a pair: the gateway's controller where the gateway runs an engine
    /// and is under a controller it has not left, else this placer. The
    /// HTTP pair route asks this of the pair, and again of a decode it asks
    /// behind the prefill's answer. The gRPC pair stage asks it of a pair,
    /// pinned to a wire or to none, and the gRPC encode stage of an encode
    /// request. Both gRPC stages ask it again of a decode they ask behind
    /// the prefill's answer (`WorkerSelectionStage::decode_decider`).
    ///
    /// A route makes the placer of the registry's engine, read once as
    /// [`select_single`] reads it, and asks this under an engine alone. With
    /// no engine it places by the placer at once: a classic request reads
    /// nothing more than it did. Under an engine the controller's cell is
    /// read, one word more.
    ///
    /// A route calls this in its own frame and awaits in the asked arm
    /// alone. No function here awaits over both arms: every request would
    /// build and poll its future, also where no controller is asked.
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

    /// [`select_single`], by the engine this placer holds.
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

    /// [`Self::select_single`] for a realtime session's set-up, under an
    /// engine alone: the engine places it as any single request of the
    /// model, and the answer writes no row of the selection metric
    /// ([`placed_of`]). It runs the engine's arm of that front, the same
    /// function under the other word of its count, and states what the
    /// route's call states of the set-up: its caller. No response of the
    /// gateway bears a set-up's answer, so it is issued no session id under
    /// any spec. With no engine it answers nothing and makes no call: the
    /// route then runs the selection it ran before the engine, which is not
    /// a placement of this file.
    ///
    /// `answer` is the controller's answer the route holds for the set-up,
    /// where it asked ([`Asking::ask`]). The set-up is placed by it over
    /// the pool's list as the registry lends it behind the wait, as
    /// [`Self::select_single_of`] places any single request by one: the
    /// same arm, built for an answer, under the other word of its count. A
    /// route that asked nobody hands a literal none, which reaches the
    /// engine's own arm untested.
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

    /// [`Self::select_single`] over `pool` of a snapshot the caller read
    /// something else from too, so that both come from one membership
    /// generation: the pool's window floor, or the list a route judges its
    /// own refusals from, as the multipart transcription does. The pool is
    /// borrowed from the snapshot: the selection takes no count of the
    /// list. It keeps its name on the way to the policy.
    ///
    /// `answer` is the controller's answer the route holds for the request,
    /// where it asked ([`Asking::ask`]): the request is placed by it over
    /// the same list, under the same inputs ([`placed_by_engine`]). A route
    /// that holds none hands a literal none. The answer is tested here,
    /// once: with none the engine's arm is the copy built with no answer in
    /// it ([`Unasked`]), and a literal none reaches that copy untested. An
    /// answer goes to the copy built for one.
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
        // No answer stands under no engine but by a fault: only a gateway
        // that runs an engine asks. Its drop here gives the lease up.
        debug_assert!(
            answer.is_none(),
            "a placer with no engine is handed a controller's answer"
        );
        classic_single_of(registry, policies, model_id, snapshot, pool, wire, inputs)
            .map(Placed::from)
            .map_err(ClassicMiss::into_single_miss)
    }
}

/// [`select_single`] by the classic policies. Never inlined into its front:
/// the function a classic placement runs is this one, compiled as it was
/// before the engine, whatever stands beside its call.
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

/// The wait of a route's ask: the configured wait
/// ([`PolicyRegistry::controller_answer_wait`]).
#[cfg(not(test))]
#[inline]
const fn controller_wait(configured: Duration) -> Duration {
    configured
}

#[cfg(test)]
tokio::task_local! {
    /// The wait a case holds its routes' asks to ([`controller_answers_within`]).
    static CASE_WAIT: Duration;
}

/// The wait of a route's ask: the configured wait, or the wait the case
/// that runs the route holds it to ([`controller_answers_within`]).
#[cfg(test)]
fn controller_wait(configured: Duration) -> Duration {
    CASE_WAIT.try_with(|wait| *wait).unwrap_or(configured)
}

/// Runs `case` with each ask its own task makes waiting `wait` for the
/// controller's answer, in place of the configured wait. A case that reads
/// what its controller decides runs under a wait a loaded machine meets:
/// the controller's round trip, in process, can outlast five milliseconds
/// there, and the gateway's own engine would decide the request.
#[cfg(test)]
pub(crate) async fn controller_answers_within<F: Future>(wait: Duration, case: F) -> F::Output {
    CASE_WAIT.scope(wait, case).await
}

/// Who decides a request a route is about to place, a single request or a
/// pair ([`OwnPlacer::decider`]).
pub(crate) enum Decider {
    /// The gateway itself: the route places a single request by its own
    /// placer ([`OwnPlacer::select_single`]), a pair by the pair placement
    /// ([`select_pair`]), and a pair's decode again by [`decode_again`].
    Here(OwnPlacer),
    /// The gateway's controller: the route asks it, waits for its answer
    /// and places the request by it. A single request goes by
    /// [`Asking::ask`] and the route's own selection, which is handed the
    /// answer ([`OwnPlacer::select_single_of`], or for a realtime
    /// session's set-up [`Asking::ask_realtime`] and
    /// [`OwnPlacer::select_single_uncounted`]), a pair by
    /// [`Asking::ask_pair`] and the pair placement, which is handed the
    /// answer, and a pair's decode again by [`Asking::ask_decode`] and
    /// [`Asking::decode_placed`].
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

/// The route keeps this link through placement, even if the gateway leaves.
/// With no answer within `wait`, the gateway's own engine decides unless the
/// request waits on a ticket. It then keeps its ticket or takes a local one.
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

    /// Ask over the current snapshot. The route checks the answer against
    /// the snapshot it reads after the wait (`OwnPlacer::select_single_of`).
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

    /// [`Self::ask`] for a realtime session's set-up, which pins no wire:
    /// its frame states the set-up's one hard demand, a worker that takes
    /// a realtime session. A controller built before the demand reads none
    /// of it, so the route's rule still holds the answer where it is
    /// placed ([`OwnPlacer::select_single_uncounted`]). The frame states
    /// no issued session id as the set-up's key, as that answer is issued
    /// none ([`with_single_request`]): the controller pins none for it.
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

    /// [`Self::ask`] over `pool` of a snapshot the caller read something
    /// else from too ([`OwnPlacer::select_single_of`]). The route's
    /// selection places the answer over the snapshot the route reads behind
    /// the wait.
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

    /// The gateway's own placer by the engine this asking holds: the
    /// placer it was made of ([`OwnPlacer::decider`]). The regular HTTP
    /// routes place their controller's answer by it
    /// ([`OwnPlacer::select_single_of`], and for a realtime session's
    /// set-up [`OwnPlacer::select_single_uncounted`]), so the engine that
    /// places is the one that asked, and the selection built there reaches
    /// no classic arm.
    ///
    /// The gRPC stage reads its placer and its asking in one function, and
    /// hands that placer to its one selection.
    #[inline(always)]
    pub(crate) fn placer(&self) -> OwnPlacer {
        OwnPlacer(Some(self.engine))
    }
}

/// The wait for a controller's answer to one single request. It holds the
/// ask's frame and nothing of the request, so a route waits on it with the
/// request's borrows let go. It borrows the gateway's side of its
/// controller from the route ([`Asking`]).
pub(crate) type Ask<'k> = Pin<Box<dyn Future<Output = AskedSingle<'k>> + Send + 'k>>;

/// No answer, as a type of no size: what a caller that asked nobody hands
/// the engine's arm ([`placed_by_engine`]). The arm's copy for it is built
/// with no answer in it.
struct Unasked;

impl From<Unasked> for Option<AskedSingle<'_>> {
    fn from(_: Unasked) -> Self {
        None
    }
}

/// A controller's answer for one single request, waited for and not placed
/// yet: the crate's answer and no more. The route hands it to its own
/// selection behind the wait ([`OwnPlacer::select_single_of`], or for a
/// realtime session's set-up [`OwnPlacer::select_single_uncounted`]), which
/// states the request again, and the one body of a single placement places
/// the request by it ([`placed_by_engine`]).
///
/// The first of the controller's targets that holds is taken: the
/// gateway's own object of that worker stands in the list, is ready and
/// passes the route's own rule. The request's reports then ride the
/// placement to the controller over the link. Where the controller gave no
/// answer in time, or none of its targets holds, the gateway's own engine
/// decides over the same list, on the model's ring. The answer is counted
/// and traced as the engine's own is ([`placed_of`]): a controller's
/// placement under the profile `controller`.
///
/// The value is one pointer wide: the ask makes one box where it ends. An
/// answer goes on by value down a route's selection, and most requests
/// hold none: an option of it is one word, and a request that holds none
/// pays one test of it.
pub(crate) struct AskedSingle<'k>(Box<Asked<'k, ModelWorkerSnapshot>>);

/// Asks the controller this gateway is under for a single request's worker:
/// the request is made over the pool's list of `snapshot` and its frame
/// written, and the wait that is answered holds nothing of the request
/// ([`InProcess::place_asked_with_cancel`]). The frame states the profile
/// the request names, where it names one ([`named_profile`]). The ask's
/// round trip is timed as a pair's is ([`Asking::ask_pair`]).
/// `REALTIME` is the request's one demand more ([`with_single_request`]):
/// the frame of a realtime session's set-up states it.
///
/// Under a document that places a single request by a ring, the request
/// lends a ring of no worker ([`Unfilled`]). It answers where a routing
/// value's text and each head of a prompt stand on this gateway's rings.
/// A place is its own, whatever workers a ring holds, so the model's ring
/// is not read for it, and its walk names no worker. The frame states the
/// places the request's profile reads, and the controller walks its lay of
/// the ring from them: a routing value and a prompt keep the worker this
/// gateway's ring gives them. The document's word is one word, read with
/// no counted reference of it ([`InProcess::needs_ring`]). No ring crosses
/// in a frame, and the model's own is read where the answer is placed.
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
    let named = named_profile(engine, inputs.headers);
    let keyed = engine.needs_ring(&[Phase::Single]);
    // A single request's ask lends the lender of no worker too, the one a
    // model's first requests are lent: the ask reads places and no worker.
    let ring: Option<&dyn LentRing> = if keyed { Some(&Unfilled) } else { None };
    let since = Instant::now();
    let asks = |request: &mut PlaceRequest<'_>| {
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
    // The ask's frame states the issued id, and its answer is no placed
    // one yet: nothing is put on it here.
    let ask = with_single_request::<REALTIME, _>(
        engine, model_id, snapshot, pool, ring, wire, inputs, stated, asks, no_id,
    );
    Box::pin(async move {
        let asked = ask.await;
        if let Some(heard) = asked.heard() {
            Metrics::record_controller_ask("single", heard, since.elapsed());
        }
        AskedSingle(Box::new(asked))
    })
}

/// [`OwnPlacer::select_single_of`] by the classic policies, out of line: a
/// route that read a snapshot of its own calls it, and the call stays small
/// where the route's own code is built around it.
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

/// The classic selection over `pool` of a snapshot: one source body, laid
/// into its two callers by force. Left to the compiler it stood inside
/// [`classic_single`] in one build and out of line in the next, 21
/// instructions a request apart. So each caller is one function in every
/// build, as [`classic_single`] was before.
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

/// Why a pass of the single-worker selection placed nobody.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Miss {
    /// At least one routable candidate came free since the pass read it.
    AvailableNow,
    /// Every routable candidate was overloaded under `--worker-overload-shed`.
    AllOverloaded,
    /// An unparsable or out-of-range strict target missed the available set.
    TargetDeclined,
    /// The policy declined or no candidate was routable.
    Declined,
}

/// The selection behind both single-worker entries: one pass, and one more
/// when the pass found nobody available while a candidate the request may
/// use is available now. On a second miss that still sees admitted
/// candidates, `veto_fallback` runs the configured policy over them without
/// re-reading vetoes; an all-overloaded verdict under `--worker-overload-shed`
/// carries through `ClassicMiss::AllOverloaded` so classification does not
/// re-read overload flags. The second pass repeats
/// what a pass records on its way (the routing key's source, the manual
/// policy's branch, round robin's step), on this path alone.
fn select_among(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    candidates: &[Arc<dyn Worker>],
    whole: Option<NamedList<'_>>,
    inputs: PlacementInputs<'_>,
) -> Result<Arc<dyn Worker>, ClassicMiss> {
    // At most two rounds. The pass has this one caller, so it compiles into
    // the selection and a placement pays for no call between the two.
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

fn target_declined(keeps_target: bool, headers: Option<&HeaderMap>, len: usize) -> bool {
    keeps_target
        && header_utils::extract_target_worker(headers)
            .and_then(|s| s.parse::<usize>().ok())
            .is_none_or(|i| i >= len)
}

/// How [`veto_fallback`] treats an admitted candidate on its veto read.
#[derive(Clone, Copy)]
enum FallbackMode<'a> {
    /// Pass one: report `Miss::AvailableNow` so `select_among` retries.
    Retry,
    /// Prefiltered policy refused available candidates: never dispatch here.
    Declined,
    /// Pass two: run the policy over admitted candidates without re-reading vetoes.
    Resolve { tried: &'a [String] },
}

/// One pass of the single-worker selection. `whole` names the
/// snapshot's own list when `candidates` is that list as the registry holds
/// it: the policy is told the list's name when the candidates reach it as
/// that list, and reads which workers it was handed once something narrowed
/// them (a candidate filter that refuses a worker, a policy that needs its
/// candidates filtered for it, the engines a retry already tried). A miss
/// says why ([`Miss`]); `resolve_available` enables pass-two policy recovery.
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

    // The per-request predicate applies to every entry point, so a caller
    // that sets it can never dispatch to a worker it rejects. A predicate
    // that refuses nobody leaves the candidates as they were drawn, and the
    // pool keeps its name.
    let accepted = accepted_by(candidates, inputs.candidate_filter);
    let candidates = accepted.as_deref().unwrap_or(candidates);

    let mut info = SelectWorkerInfo {
        request_text: inputs.text,
        tokens: inputs.tokens,
        headers: inputs.headers,
        routing_key: policies.sticky_header_key(inputs.headers),
        rid_key: inputs.rid_key,
        cache_namespace: inputs.cache_namespace,
        // The cached hash ring (O(log n) lookup), for a policy that reads
        // it: no other placement pays the registry's keyed read and the
        // ring's shared count.
        hash_ring: policy_reads_hash_ring(policy.as_ref())
            .then(|| policies.hash_ring(registry, model_id))
            .flatten(),
        role: WorkerRole::Single,
        overload_lifted: false,
        named: None,
    };
    // A request its policy places by session key keeps a regular owner over
    // the overload thresholds (`LoadBalancingPolicy::routes_by_session_key`);
    // `--worker-overload-shed` keeps the veto.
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

    // Most policies already apply the complete availability predicate. Give
    // them the shared snapshot directly instead of cloning every available
    // worker into a second per-request Vec. Hash policies use a weaker health
    // predicate and keep the pre-filter.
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
    // The engines this request already tried step aside for its retry while
    // another available candidate remains; otherwise the pool is used whole.
    // A strict target indexes this slice (as `admission_prefilters` keeps
    // it), so it is never narrowed: the retry goes back to the targeted
    // worker.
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
        return veto_fallback(
            registry, policies, &policy, model_id, candidates, &mut info, mode,
        );
    }
    // The name goes with the list itself, read here and nowhere above:
    // whatever narrowed the candidates handed on a list of its own, at
    // another address, and nobody names that one.
    info.named = whole.filter(|named| std::ptr::eq(&named.list[..], available));

    // The registry applies the routing-key sticky override when enabled and
    // otherwise delegates to the configured policy.
    let Some(idx) = policies.select_worker_for_model(&policy, model_id, available, &info) else {
        if target_declined(keeps_target, inputs.headers, available.len()) {
            return Err(Miss::TargetDeclined);
        }
        // Self-filtering and overload-lifted session-keyed policies miss only
        // on eligibility; other prefiltered policies declined available workers.
        let mode = if policy_filters_unavailable_workers(policy.as_ref()) || info.overload_lifted {
            mode
        } else {
            FallbackMode::Declined
        };
        return veto_fallback(
            registry, policies, &policy, model_id, candidates, &mut info, mode,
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

/// Evaluate a selection miss from one `routing_state()` scan per candidate:
/// steer on all-vetoed when permitted, carry `AllOverloaded` when shedding,
/// or run `policy` over the admitted set on pass two without re-reading vetoes.
#[cold]
fn veto_fallback(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    policy: &Arc<dyn LoadBalancingPolicy>,
    model_id: &str,
    candidates: &[Arc<dyn Worker>],
    info: &mut SelectWorkerInfo<'_>,
    mode: FallbackMode<'_>,
) -> Result<Arc<dyn Worker>, Miss> {
    use overload::VetoOutcome;
    let outcome = overload::evaluate_veto_miss(
        candidates,
        model_id,
        STAGE_SELECTION,
        registry.overload_shed_enabled(),
        info.overload_lifted,
        matches!(mode, FallbackMode::Resolve { .. }),
    );
    let selected = match (outcome, mode) {
        (VetoOutcome::Steered(w), _) => w,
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
        (VetoOutcome::Unavailable, _) | (VetoOutcome::AvailableNow(..), FallbackMode::Declined) => {
            return Err(Miss::Declined);
        }
    };
    Metrics::record_worker_selection(
        metrics_labels::WORKER_REGULAR,
        selected.connection_mode().as_metric_label(),
        model_id,
        policy.name(),
    );
    Ok(selected)
}

/// Classify a failed single-worker placement from what it said of placing
/// nobody (`miss`) and the same pool it drew from ([`miss_failure`]).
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
        model_id,
        registry.overload_shed_enabled(),
    )
}

/// The streamed route can still discard a refusal. Count only the shed it answers.
pub(crate) enum MissVerdict {
    AllOverloaded,
    Other(PlacementFailure),
}

pub(crate) fn miss_failure(
    miss: SingleMiss,
    candidates: &[Arc<dyn Worker>],
    model_id: &str,
    shedding: bool,
) -> PlacementFailure {
    use MissVerdict::{AllOverloaded, Other};
    match classify_miss(miss, candidates, model_id, shedding) {
        AllOverloaded => PlacementFailure::AllOverloaded(overload::selection_shed(model_id)),
        Other(failure) => failure,
    }
}

/// Empty pools take precedence, then policy verdicts. Only an unnamed miss consults worker flags
/// and `shedding`. A pool refused whole by its workers' certificates says so
/// ([`no_trusted_workers`]), ahead of the stage that emptied it and of its load, and a miss
/// looks at it once.
pub(crate) fn classify_miss(
    miss: SingleMiss,
    candidates: &[Arc<dyn Worker>],
    model_id: &str,
    shedding: bool,
) -> MissVerdict {
    use MissVerdict::{AllOverloaded, Other};
    use PlacementFailure::{
        DecisionFailed, NoCandidates, NoPlanBound, Refused, ShedUnder, Unavailable,
    };

    if candidates.is_empty() {
        return Other(NoCandidates);
    }
    let by_pool = |stage: Option<&'static str>, saturated: bool| {
        if (saturated || shedding) && overload::selection_overloaded(candidates, saturated) {
            AllOverloaded
        } else {
            Other(stage.map_or(Unavailable, ShedUnder))
        }
    };
    // Read here alone, where a placement placed nobody: the read is of each
    // worker's connection, and no routing decision pays for it. A miss reads
    // it once. A worker put back between two reads would have its pool
    // judged by load under a stage that says nothing of load.
    let refused = || {
        candidates
            .iter()
            .all(|worker| worker.peer_refusal().is_some())
    };
    let untrusted = || Other(Refused(no_trusted_workers(model_id)));
    match miss {
        SingleMiss::Shed(_) | SingleMiss::Unnamed(None) if refused() => untrusted(),
        SingleMiss::Shed(name) if name != NotOverloaded.name() => Other(ShedUnder(name)),
        SingleMiss::Shed(name) => by_pool(Some(name), true),
        SingleMiss::Unnamed(None) => by_pool(None, false),
        SingleMiss::Unnamed(Some(reason)) => match *reason {
            Unnamed::ClassicOverloaded | Unnamed::ClassicDeclined if refused() => untrusted(),
            Unnamed::ClassicOverloaded => by_pool(None, true),
            Unnamed::ClassicDeclined => Other(Unavailable),
            Unnamed::Unbound => Other(NoPlanBound(no_plan_bound(model_id, "single-request"))),
            Unnamed::Profile => Other(Refused(unknown_profile())),
            Unnamed::Refused => Other(DecisionFailed(decision_failed(model_id))),
            Unnamed::Typed(refusal, details) => match refusal_answer(refusal, details.as_ref()) {
                Some(answer) => Other(Refused(answer)),
                None if refused() => untrusted(),
                None => by_pool(None, false),
            },
        },
    }
}

/// Classify a failed placement from the candidates it drew from. `shed` is
/// `--worker-overload-shed`: without it an all-overloaded pool was already
/// steered by the placement, so reaching here means nothing was routable.
pub(crate) fn failure_from(
    candidates: &[Arc<dyn Worker>],
    model_id: &str,
    shedding: bool,
) -> PlacementFailure {
    miss_failure(SingleMiss::UNSAID, candidates, model_id, shedding)
}

/// Seconds a client is told to wait before retrying a request every worker
/// refused. A pacing hint, not a recovery estimate: the breaker timeout and
/// the health interval are far longer, and the fleet may be back sooner.
pub(crate) const NO_AVAILABLE_WORKERS_RETRY_AFTER_SECS: u32 = 1;

/// The client-visible code of [`no_available_workers`], which the loggers
/// downstream recognise the refusal by.
pub(crate) const NO_AVAILABLE_WORKERS_CODE: &str = "no_available_workers";

/// The client-visible code of [`no_trusted_workers`], which the loggers
/// downstream recognise the refusal by.
pub(crate) const NO_TRUSTED_WORKERS_CODE: &str = "no_trusted_workers";

/// The client-visible code of the refusal for a model whose registered
/// workers include none that processes media references, under a placement
/// that forwards a request's media to the worker: preparation's verdict over
/// the pool (`multimodal::resolve_mm_processing_for`) and worker selection's
/// backstop of it answer under this code.
pub(crate) const NO_MEDIA_REF_CAPABLE_WORKER_CODE: &str = "no_media_ref_capable_worker";

/// The client-visible code of [`no_plan_bound`]: the policy spec in force
/// binds no plan of the request's kind for the model. One code for the
/// cause, whichever route answers it.
pub(crate) const NO_PLAN_BOUND_CODE: &str = "no_policy_plan_for_model";

/// The 503 for a pool whose every worker is unavailable (unhealthy or its
/// circuit breaker open). Terminal for the retry layer: the verdict clears at
/// the health interval or the breaker timeout, never inside a backoff window,
/// so retrying it in-process only adds the backoffs to every client's latency
/// while the pool is down. The client retries on its own schedule, paced by
/// `Retry-After` like the gateway's other refusals (admission sheds, the
/// overload shed, tenant limits): a client that honours the header does not
/// hammer a fleet that is down and gets the same bounded hint on every path.
pub(crate) fn no_available_workers(message: impl Into<String>) -> Response {
    let message = message.into();
    let reason = message.clone();
    no_available_workers_because(message, reason)
}

/// [`no_available_workers`] whose line names a reason other than the
/// client's message: the message stays the one the client has always read
/// under the code, the line gets the verdict the router has (the policy
/// that declined a role, the role at its admission limit), so the reason on
/// the line never contradicts the pool state next to it.
pub(crate) fn no_available_workers_because(
    message: impl Into<String>,
    reason: impl Into<String>,
) -> Response {
    paced_pool_refusal(NO_AVAILABLE_WORKERS_CODE, message.into(), reason.into())
}

/// A pool's 503 under `code`: terminal for the retry layer and paced by
/// the pool's `Retry-After`, with `reason` on the line.
fn paced_pool_refusal(code: &'static str, message: String, reason: String) -> Response {
    let mut response = error::service_unavailable(code, message);
    response.extensions_mut().insert(RefusalReason(reason));
    mark_non_retryable(&mut response);
    response.headers_mut().insert(
        RETRY_AFTER,
        HeaderValue::from(NO_AVAILABLE_WORKERS_RETRY_AFTER_SECS),
    );
    response
}

/// The 503 for a pool whose every worker the gateway refuses by its
/// certificate (`Worker::peer_refusal`): the trust roots, the serial lists
/// or the names of `grpcs://` workers turn each of them away, or a worker's
/// certificate names another model. Its own code, apart from
/// [`no_available_workers`]: the workers may be up, and what clears the
/// refusal is a change of the rules' files or a new certificate, not a
/// worker's recovery. Terminal for the retry layer and paced by the same
/// `Retry-After`, as the pool's other 503 is.
pub(crate) fn no_trusted_workers(model_id: &str) -> Response {
    let message = format!("No trusted workers for model '{model_id}'");
    paced_pool_refusal(NO_TRUSTED_WORKERS_CODE, message.clone(), message)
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

/// What a pair's 501 of [`no_plan_bound`] says behind its cause: the one
/// order of bindings that leaves a pair's binding with no request, and its
/// cure. The engine finds a pair by its prefill, and a binding of the
/// `single` plan that matches the model first takes that lookup: the pair
/// is declined, and no binding behind that one is asked. The sentence is
/// conditional: the gateway cannot tell that order from a spec that holds
/// no pair's binding for the model, which answers the same 501.
const PAIR_BINDING_NOT_REACHED: &str = ". Where a pair's binding of the model stands behind a single binding that matches it, write the pair's binding first";

/// What an encode request's 501 of [`no_plan_bound`] says behind its
/// cause, as [`PAIR_BINDING_NOT_REACHED`] does for a pair: a binding of the
/// `single` plan that matches the model first takes that request's lookup
/// too, and the `epd` binding behind it is not asked.
const EPD_BINDING_NOT_REACHED: &str = ". Where an epd binding of the model stands behind a single binding that matches it, write the epd binding first";

/// The 501 for a request of a kind that the policy spec in force binds no
/// plan for, for its model: `plan` names the kind, as "pair". A verdict on
/// the spec, not a pool state: a 501 is terminal for the retry layer by
/// status, and it carries no `Retry-After` (a client's pacing fixes nothing
/// here; the spec does). The client's message names the cause, and the
/// line's reason is the same words. A pair's message says one sentence
/// more ([`PAIR_BINDING_NOT_REACHED`]), and so does an encode request's
/// ([`EPD_BINDING_NOT_REACHED`]).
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

/// The client-visible code of [`unknown_profile`].
pub(crate) const UNKNOWN_PROFILE_CODE: &str = "unknown_policy_profile";

/// The 400 for a request that names a profile its binding cannot take: the
/// engine's decline under `profile-override`, for a name the request's
/// header states ([`PROFILE_HEADER`]) under a binding that says
/// `override: allowed`. The request's own fault and no state of the fleet.
/// The engine declines a pair under the same name where the process has
/// no number left for the name it states, so the answer's words name no
/// binding.
/// It carries no `Retry-After`, and it is marked terminal for the retry
/// layer: the same name is declined again. No refusal line is written for
/// it: the access log has it.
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

/// A rate limit's refusal names the first amount with no room, when known.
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
        response
            .headers_mut()
            .extend(block.headers().iter().cloned());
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

/// The client-visible code of [`preempted`]: an arrival of a band that the
/// policy spec in force gives the right put the placed request out.
pub(crate) const PREEMPTED_CODE: &str = "policy_preempted";

/// The 503 for a placed request that an arrival put out ahead of the first
/// byte of its answer ([`EngineRefusal::Preempted`]), with the engine's
/// retry hint. It bears the header by which a client tells a preemption
/// from an overload, as the priority scheduler's own 503 does.
pub(crate) fn preempted(retry_after: Option<NonZeroU16>) -> Response {
    let put_out = "A request of a higher priority band took this request's place";
    let mut refusal = error::service_unavailable(PREEMPTED_CODE, put_out);
    let marked = HeaderValue::from_static("true");
    refusal.headers_mut().insert(HEADER_X_SMG_PREEMPTED, marked);
    spec_refusal(refusal, retry_after)
}

/// A refusal the gateway answers without consulting the pool.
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

tokio::task_local! {
    /// What a handler's watch lends its request's task ([`watched`]):
    /// whether a placing call of the request has placed or its route let
    /// the wait go ([`committed`]), and that call's wait where the engine
    /// listed the request as one an arrival may put out ([`consenting`]). A
    /// placing call outside a watch finds no cell: a task of the route's
    /// own, a body's stream behind its head, a session's set-up.
    static PUT_OUT: (std::cell::Cell<bool>, std::cell::Cell<Option<Preemptible>>);
}

/// `placing`, one placing call of the gateway's engine on the calling
/// thread, for a request that may be put out: its route's work runs under
/// its handler's watch ([`watched`]). The engine's entry takes the call as
/// the host's consent, and the watch is left the wait where the engine
/// listed the request. One call of a watch is listed, the request's first
/// that places. A later one follows work that a client's next ask would
/// run again: a tool loop's next model call, a retry on another worker.
/// Outside a watch the call is `placing` alone: nobody would hear the
/// request being put out, so it is never listed. Under a spec that gives
/// no band the right it is `placing` behind one load
/// ([`InProcess::can_preempt`]).
#[inline(always)]
fn consenting<'a>(
    engine: &'static InProcess,
    placing: impl FnOnce() -> Result<Placement<'a>, Unplaced>,
) -> Result<Placement<'a>, Unplaced> {
    if !engine.can_preempt() || PUT_OUT.try_with(|(closed, _)| closed.get()).unwrap_or(true) {
        return placing();
    }
    let (placed, wait) = engine.preemptible(placing);
    // The watch closes behind the call that placed, and keeps its wait.
    PUT_OUT
        .try_with(|(closed, kept)| {
            closed.set(placed.is_ok());
            kept.set(wait);
        })
        .unwrap_or_default();
    placed
}

/// A route's `work` under the watch for its request being put out: what a
/// handler runs its route under. A band of the policy spec in force may
/// have the right to put a placed request of a lower band out, ahead of
/// the first byte of its answer (`can_preempt`). The watch answers such a
/// request by [`preempted`] and ends its work there: the call to its
/// worker ends, and the placement with it, whose end hands the request's
/// room on. An answer whose head comes first bears the request's wait to
/// the edge's body wrapper ([`BodyDuties::placed`]): put out behind its
/// head, the body ends with no frame, as a stream that the priority
/// scheduler preempts does.
///
/// A gateway that started no engine is handed `work` itself, behind one
/// test. So is one whose spec gives no band the right, behind one load
/// more ([`InProcess::can_preempt`]): no cell is lent there.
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

/// [`watched`] for a fallible fast path (such as streamed body dispatch) that
/// returns `Err(back)` to hand an unconsumed request to a fallback route.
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

/// What watched work ends with: an answer, or what a fallible fast path
/// hands back in an answer's place ([`watched_result`]).
trait Watched {
    fn from_answer(answer: Response) -> Self;
    fn answer_mut(&mut self) -> Option<&mut Response>;
}

impl Watched for Response {
    fn from_answer(answer: Response) -> Self {
        answer
    }

    fn answer_mut(&mut self) -> Option<&mut Response> {
        Some(self)
    }
}

impl<T> Watched for Result<Response, T> {
    fn from_answer(answer: Response) -> Self {
        Ok(answer)
    }

    fn answer_mut(&mut self) -> Option<&mut Response> {
        self.as_mut().ok()
    }
}

/// The watch around `work`. Its future holds the work once and polls it in
/// place: an async block would keep the work it was given beside the copy it
/// pins, and the stream layer boxes this future around a whole dispatch.
fn watch<W: Future<Output: Watched>>(work: W) -> impl Future<Output = W::Output> {
    use std::{
        cell::Cell,
        task::{Context, Poll},
    };

    pin_project_lite::pin_project! {
        struct Watch<W> {
            #[pin]
            work: W,
        }
    }

    impl<W: Future<Output: Watched>> Future for Watch<W> {
        type Output = W::Output;

        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            let polled = self.project().work.poll(cx);
            // The wait that a placing call left, read out of its cell.
            let wait = PUT_OUT.try_with(|(_, kept)| kept.take()).ok().flatten();
            let put_out = match &wait {
                Some(wait) => std::pin::pin!(wait.preempted()).poll(cx),
                None => Poll::Pending,
            };
            match (put_out, polled) {
                // Put out ahead of its first byte, whatever the work ended
                // with: the watch ends here and its work with it. The call
                // to the worker ends there, and the placement's end hands
                // the request's room on.
                (Poll::Ready(put_out), _) => {
                    let word = put_out.refusal();
                    let answer = word.and_then(|word| refusal_answer(word, None));
                    let answer = answer.unwrap_or_else(|| preempted(Some(NonZeroU16::MIN)));
                    Poll::Ready(Watched::from_answer(answer))
                }
                // The answer's head: its body keeps the wait from here on.
                // A request handed back lets its wait go: it is listed no more.
                (Poll::Pending, Poll::Ready(mut ended)) => {
                    if let (Some(wait), Some(answer)) = (wait, ended.answer_mut()) {
                        BodyDuties::hand(answer, |duties| duties.placed = Some(wait));
                    }
                    Poll::Ready(ended)
                }
                // The wait stays in its cell for the watch's next poll.
                (Poll::Pending, Poll::Pending) => {
                    PUT_OUT
                        .try_with(|(_, kept)| kept.set(wait))
                        .unwrap_or_default();
                    Poll::Pending
                }
            }
        }
    }

    PUT_OUT.scope((Cell::new(false), Cell::new(None)), Watch { work })
}

/// The calling task's request comes to work that no later ask of its client
/// takes back: a tool loop's first tool, a pair's drain that runs on behind
/// the answer. [`Preemptible::commit`] takes the request off the list
/// before that work starts. No later placement of the request is listed.
/// It returns `false` where an arrival put the request
/// out first: the caller ends its work ahead of that act, and the watch
/// answers [`preempted`]. `true` for every other request, and outside a
/// watch. A route whose work runs on behind its answer says so ahead of its
/// first placing call and is never listed: a background response.
pub(crate) fn committed() -> bool {
    let told = PUT_OUT.try_with(|(closed, kept)| {
        let wait = kept.take();
        let goes = wait.as_ref().is_none_or(Preemptible::commit);
        if goes {
            closed.set(true);
        } else {
            // The wait stays for the watch, which answers by it.
            kept.set(wait);
        }
        goes
    });
    told.unwrap_or(true)
}

/// The client-visible code of [`decision_failed`].
pub(crate) const DECISION_FAILED_CODE: &str = "grand_central_decision_failed";

/// The 500 for a request whose decision Grand Central refused
/// ([`Unplaced::Refused`]): the gateway's own fault, not a pool state. It is
/// marked terminal for the retry layer, because a decision that fails by
/// the request fails again, and it carries no `Retry-After`: no worker is
/// down for a client to wait for. Its words say nothing of a worker: an
/// attempt of the same request ahead of this decision may have asked one.
/// The engine's own line says why ([`report_unplaced`]).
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

/// The reason a refusal's line names for a request Grand Central shed under
/// `name` ([`PlacementFailure::ShedUnder`]): one sentence for every route.
/// `side` is the side of a pair the route answers for. The fleet's own state
/// chooses that side ahead of the engine's word ([`pair_unplaced`]), so the
/// sentence says whom the answer is for and not whom the engine named.
pub(crate) fn shed_under(name: &str, side: Option<&str>) -> String {
    match side {
        Some(side) => {
            format!("Grand Central shed the pair under {name}, answered for its {side} side")
        }
        None => format!("Grand Central shed the request under {name}"),
    }
}

/// A request keeps its place across waits. Each ticket has its own refusal block.
#[derive(Default)]
pub(crate) struct RequestHold {
    /// The hold's parts, boxed where an admission first holds the request:
    /// nothing for a request no admission held.
    held: OnceLock<Box<Held>>,
}

/// What a route's hold keeps for a request an admission held.
#[derive(Default)]
struct Held {
    /// The engine's hold: the ticket the last ask left, and the ticket the
    /// next ask states.
    hold: EngineHold,
    block: Option<RefusalBlock>,
    new_block: OnceLock<Option<RefusalBlock>>,
    /// The request's place among the requests this gateway holds, taken at
    /// its first wait ([`turning`]). `None` ahead of that wait, and where
    /// nothing bounds those requests here.
    place: Option<tokio::sync::OwnedSemaphorePermit>,
}

impl RequestHold {
    /// The ticket as the next ask states it ([`EngineHold::stated`]):
    /// `None` for a request whose turn has not come.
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
    ) {
        let lent = lent.map(|lent| {
            let held = lent.held.get_or_init(Box::default);
            let same = held.hold.stated().is_some_and(|old| old.id == ticket.id);
            if !same && !held.hold.waits() {
                drop(held.new_block.set(block));
            }
            &held.hold
        });
        EngineHold::keep(lent, engine, &Unplaced::Held(ticket));
    }

    /// Whether the admission step holds the request of the ask this hold
    /// was lent to ([`EngineHold::waits`]).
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
) -> Option<RefusalDetails> {
    let block = request.refusal_block();
    if let Unplaced::Held(ticket) = *miss {
        RequestHold::keep(hold, engine, ticket, block);
        return None;
    }
    Some(RefusalDetails {
        amount: request.refusal_amount(),
        block,
    })
}

/// A held request's wait as its route awaits it ([`turn`]): the hold of
/// the request's next ask, or the refusal the route answers.
pub(crate) type Turning = Pin<Box<dyn Future<Output = Result<RequestHold, Response>> + Send>>;

/// What a route does behind an ask it lent `hold` to, its request's hold
/// for an admission of the policy spec ([`RequestHold`]). A route asks
/// here behind each ask whether the request waits, under an engine,
/// whoever decides.
///
/// `None` where the admission step held nothing: the route goes on with
/// the ask's own answer. Else the wait for the ticket's turn, which the
/// route awaits in its own frame: it is boxed, built for such a request
/// alone. At the turn it answers the hold of the next ask, which states
/// the ticket. With no turn it answers the route's refusal
/// ([`hold_ended`]). Dropped ahead of its end, as a route's frame is whose
/// client left, the engine's wait gives the ticket up. A request that
/// would be one held request too many under a controller's address
/// answers a full hold's refusal at once ([`turning`]).
///
/// The hold ends here, each time: the route's `hold` is taken by value.
/// So a request that was held lets its place go at the ask that places or
/// refuses it, however long its route's frame lives on behind that ask.
///
/// The hold is the ticket's own road to the route. A single placement's
/// miss is two words and a pair's failure names a side and a pool's
/// verdict: neither holds a ticket, and no judge of a miss learns a case
/// for one. A full hold and a closed step are no ticket: the engine's
/// typed word says them, and every route answers them as it answers a
/// limit ([`refusal_answer`]).
///
/// In line at each route this reads whether the hold kept a box, and no
/// more: a request no admission held kept none. The rest is out of line
/// ([`turning`]), and `policies`, the gateway's registry as the route
/// keeps it, is read there alone.
#[inline]
pub(crate) fn turn(hold: RequestHold, policies: &impl Borrow<PolicyRegistry>) -> Option<Turning> {
    turning(hold.held.into_inner()?, policies.borrow())
}

/// [`turn`] for a hold that kept a box: the wait of a request the
/// admission step holds, boxed, and `None` for one that waits no more.
/// Out of line and cold: a request no admission held builds none of it.
///
/// Under a controller's address a gateway keeps fewer held requests at one
/// time than its bound on requests in flight
/// ([`PolicyRegistry::wait_place`]). A held request keeps its place in
/// flight, and a pushed spec's cap is the whole fleet's, which no check
/// holds under this gateway's bound. A request takes one place, at
/// its first wait, on a controller's ticket or on one of the gateway's
/// own. Its wait keeps the box and answers it inside the next hold, so
/// the place stands across the ask again, and a later wait reads the room
/// no more. The place is let go with the box: here, where the engine's
/// hold does not wait, in a wait that ends with no turn, and where the
/// route's frame is dropped.
///
/// At the gateway's cap the ticket is returned immediately. The gateway
/// sets a one-second hint because the ticket carries no retry range.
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

/// Only a timeout uses the block of the scheduler that issued the ticket.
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

/// The reason a refusal's line names, when the router gave one (a
/// `no_available_workers` 503; a 404 names none).
pub(crate) fn refusal_reason(response: &Response) -> Option<&str> {
    response
        .extensions()
        .get::<RefusalReason>()
        .map(|reason| reason.0.as_str())
}

/// The 503 for a fleet whose prefill and decode pools hold workers and no
/// prefill of them pairs with a decode: `mismatches` are the components the
/// pools disagree on, `prefill` and `decode` each pool's pairing keys. The
/// verdict reads membership alone.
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

/// The workers of `pool` a placement may use: those on `wire` when a retry
/// pins one, narrowed to the ones the request's candidate filter admits. A
/// failed pool's veto fallback and its verdict are judged over these, so a
/// filter that admits only vetoed workers reads as a vetoed pool (steered,
/// or shed under `--worker-overload-shed`) and not as an unavailable one
/// because a worker the request may not use is idle. A narrowing that
/// admits nothing is left out: a wire no worker of the pool is on keeps the
/// pool's own verdict as before, judged over every worker and without the
/// filter (a filter narrowed over workers the retry cannot use would turn
/// that verdict into a shed over another wire's overloaded workers), and a
/// filter that admits none of the workers on the wire is the caller's to
/// name.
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

/// The client-visible code of [`error::model_not_found`], which the refusal
/// line recognises the 404 by.
pub(crate) const MODEL_NOT_FOUND_CODE: &str = "model_not_found";

/// The reason a refusal's line names, carried on the response for its log line.
#[derive(Clone, Debug)]
struct RefusalReason(String);

/// Carries `reason` on `response` as the reason its refusal line names
/// ([`report_refusal`]), for a refusal built outside this module (an
/// overload shed).
pub(crate) fn attach_refusal_reason(response: &mut Response, reason: impl Into<String>) {
    response
        .extensions_mut()
        .insert(RefusalReason(reason.into()));
}

/// Lines per second the gateway writes for each refusal it answers on its
/// own: a model whose workers are all unavailable (`no_available_workers`),
/// a model nobody serves (`model_not_found`), a model none of whose
/// workers processes the media references forwarded to it
/// (`no_media_ref_capable_worker`), a model the policy spec in force
/// binds no plan of the request's kind for (`no_policy_plan_for_model`) and
/// a request shed by overload protection (`worker_overload_protection_shed`).
/// One line per refusal, with
/// the request id, the model and the pool's state, shows the condition and
/// whom it hits; past this rate the lines are counted and the next one
/// carries the count, while `smg_router_request_errors_total` keeps the
/// volume. A client retrying at once drew four thousand refusals a second,
/// up to three ERROR lines each, before. The allowance is per model, so one
/// storming model never silences another's first line.
pub(crate) const REFUSAL_LINES_PER_SECOND: u32 = 10;

/// Models a refusal throttle tracks at once; past this the model seen least
/// recently is forgotten (a model that is down keeps refusing, so it stays).
pub(crate) const REFUSAL_LOG_MODELS: usize = 64;

static NO_AVAILABLE_WORKERS_LOG: KeyedLogThrottle = KeyedLogThrottle::new(
    REFUSAL_LINES_PER_SECOND,
    Duration::from_secs(1),
    REFUSAL_LOG_MODELS,
);

static NO_TRUSTED_WORKERS_LOG: KeyedLogThrottle = KeyedLogThrottle::new(
    REFUSAL_LINES_PER_SECOND,
    Duration::from_secs(1),
    REFUSAL_LOG_MODELS,
);

static MODEL_NOT_FOUND_LOG: KeyedLogThrottle = KeyedLogThrottle::new(
    REFUSAL_LINES_PER_SECOND,
    Duration::from_secs(1),
    REFUSAL_LOG_MODELS,
);

static NO_MEDIA_REF_CAPABLE_WORKER_LOG: KeyedLogThrottle = KeyedLogThrottle::new(
    REFUSAL_LINES_PER_SECOND,
    Duration::from_secs(1),
    REFUSAL_LOG_MODELS,
);

static NO_PLAN_BOUND_LOG: KeyedLogThrottle = KeyedLogThrottle::new(
    REFUSAL_LINES_PER_SECOND,
    Duration::from_secs(1),
    REFUSAL_LOG_MODELS,
);

static OVERLOAD_SHED_LOG: KeyedLogThrottle = KeyedLogThrottle::new(
    REFUSAL_LINES_PER_SECOND,
    Duration::from_secs(1),
    REFUSAL_LOG_MODELS,
);

/// The router answering a refusal, as its line names it.
#[derive(Clone, Copy)]
pub(crate) struct RefusalSite<'a> {
    /// The refusing function, e.g. `WorkerSelectionStage::execute`.
    pub function: &'static str,
    /// The router's mode: `Regular`, `PrefillDecode` or `EncodePrefillDecode`.
    pub mode: &'static str,
    /// The pools the router draws from for the model, named per role.
    pub pools: &'a [(&'static str, RoutingPool)],
    /// Read `model_index` only (never aliases), matching pre-resolved gRPC selection.
    pub canonical: bool,
}

/// A refusal the gateway answers on its own, with the line it gets and the
/// cap the line is under.
#[derive(Clone, Copy)]
enum Refusal {
    NoAvailableWorkers,
    /// Every worker of the model is refused by its certificate
    /// ([`no_trusted_workers`]): keyed and capped like the pool's other 503.
    NoTrustedWorkers,
    ModelNotFound,
    /// The model's workers process no media references, under a placement
    /// that forwards them ([`no_media_ref_capable_worker`]): a configuration
    /// verdict that holds until a capable worker registers, so it is keyed
    /// and capped like the pool's 503.
    NoMediaRefCapableWorker,
    /// The policy spec in force binds no plan of the request's kind for the
    /// model ([`no_plan_bound`]): a verdict that holds until the spec
    /// changes, keyed and capped like the pool's 503.
    NoPlanBound,
    /// Worker overload protection shed (`worker_overload_protection_shed`):
    /// keyed and capped like the pool's 503 under its own allowance.
    OverloadShed,
}

impl Refusal {
    fn of(response: &Response) -> Option<Self> {
        match error::extract_error_code_from_response(response) {
            NO_AVAILABLE_WORKERS_CODE => Some(Self::NoAvailableWorkers),
            NO_TRUSTED_WORKERS_CODE => Some(Self::NoTrustedWorkers),
            MODEL_NOT_FOUND_CODE => Some(Self::ModelNotFound),
            NO_MEDIA_REF_CAPABLE_WORKER_CODE => Some(Self::NoMediaRefCapableWorker),
            NO_PLAN_BOUND_CODE => Some(Self::NoPlanBound),
            overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE => Some(Self::OverloadShed),
            _ => None,
        }
    }

    fn throttle(self) -> &'static KeyedLogThrottle {
        match self {
            Self::NoAvailableWorkers => &NO_AVAILABLE_WORKERS_LOG,
            Self::NoTrustedWorkers => &NO_TRUSTED_WORKERS_LOG,
            Self::ModelNotFound => &MODEL_NOT_FOUND_LOG,
            Self::NoMediaRefCapableWorker => &NO_MEDIA_REF_CAPABLE_WORKER_LOG,
            Self::NoPlanBound => &NO_PLAN_BOUND_LOG,
            Self::OverloadShed => &OVERLOAD_SHED_LOG,
        }
    }

    fn message(self) -> &'static str {
        match self {
            Self::NoAvailableWorkers => "No available workers for model",
            Self::NoTrustedWorkers => "No trusted workers for model",
            Self::ModelNotFound => "No worker serves model",
            Self::NoMediaRefCapableWorker => "No worker processes media references for model",
            Self::NoPlanBound => "No plan of the policy spec in force for model",
            Self::OverloadShed => "Overload protection shed request for model",
        }
    }

    /// The key the refusal's line is throttled under. A 503 for a model with
    /// workers registered on some role is keyed by the model: those keys are
    /// bounded by the registry, and one storming model never silences
    /// another's first line. A 404's "model" is whatever name the client
    /// sent, so every unknown name shares one allowance: a client varying
    /// the name gets no fresh lines per name, and the one line still names
    /// one of them while `suppressed` carries the rest. A 503 for a name
    /// with no workers on any role (the HTTP PD router answers a name nobody
    /// serves with its role's 503, not a 404) is an unknown name too and
    /// shares one allowance with every other such name, for the same reason.
    fn key(self, model_id: &str, registered: bool) -> &str {
        match self {
            Self::NoAvailableWorkers
            | Self::NoTrustedWorkers
            | Self::NoMediaRefCapableWorker
            | Self::NoPlanBound
            | Self::OverloadShed
                if registered =>
            {
                model_id
            }
            Self::NoAvailableWorkers
            | Self::NoTrustedWorkers
            | Self::NoMediaRefCapableWorker
            | Self::NoPlanBound
            | Self::OverloadShed
            | Self::ModelNotFound => "",
        }
    }
}

/// The log line of a refusal the gateway answers on its own, and its marker.
///
/// A `no_available_workers` 503, a `no_media_ref_capable_worker` 503, a
/// `worker_overload_protection_shed` 503, a `no_policy_plan_for_model` 501
/// or a `model_not_found` 404 gets one WARN with the request id, the model
/// and the pools `site` draws from (O(1) counts for overload sheds, pool
/// state for the rest), and the reason the refusal names when it has one
/// (the role that is down, the policy that declined, the overload shed, the
/// media references no worker processes), capped at
/// [`REFUSAL_LINES_PER_SECOND`] per model with workers for the 503s and for
/// all unknown names together
/// (the 404, and a 503 for a name with no workers at all; see
/// [`Refusal::key`]); a line past the cap is counted and the next
/// admitted line of its key carries the count as `suppressed`. The response
/// is marked [`ReportedRefusal`], so the
/// pipeline's stage line and the access log's response line drop to DEBUG
/// for it: a refusal is the gateway's normal answer to "no worker for this
/// request", not a fault of its own, and up to three ERROR lines per refusal
/// made a client's retry loop a log storm. The error counter
/// (`smg_router_request_errors_total`) keeps the volume. A refusal already
/// marked, and every other response, passes through unchanged.
pub(crate) fn report_refusal(
    registry: &WorkerRegistry,
    site: RefusalSite<'_>,
    request_id: Option<&str>,
    model_id: &str,
    refusal: Response,
) -> Response {
    match Refusal::of(&refusal) {
        Some(kind) if refusal.extensions().get::<ReportedRefusal>().is_none() => {
            report_refusal_under(
                kind.throttle(),
                registry,
                site,
                request_id,
                model_id,
                refusal,
            )
        }
        _ => refusal,
    }
}

/// Like [`report_refusal`] for an overload shed whose caller already filtered
/// its candidate pool, so the log line reports `candidates` directly even for
/// wildcard workers not indexed under `model_id`.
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
            report_refusal_with_counts(
                kind.throttle(),
                registry,
                site,
                None,
                model_id,
                Some(candidates),
                refusal,
            )
        }
        _ => refusal,
    }
}

/// [`report_refusal`] under an explicit throttle (a test's own, or the
/// static of the refusal's kind), keyed as [`Refusal::key`] says.
pub(crate) fn report_refusal_under(
    throttle: &KeyedLogThrottle,
    registry: &WorkerRegistry,
    site: RefusalSite<'_>,
    request_id: Option<&str>,
    model_id: &str,
    refusal: Response,
) -> Response {
    report_refusal_with_counts(
        throttle, registry, site, request_id, model_id, None, refusal,
    )
}

fn report_refusal_with_counts(
    throttle: &KeyedLogThrottle,
    registry: &WorkerRegistry,
    site: RefusalSite<'_>,
    request_id: Option<&str>,
    model_id: &str,
    candidate_count: Option<usize>,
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
    // Whether some role has workers for the model (see `Refusal::key`): one
    // snapshot lookup per refusal, no walk over the workers; the 404 needs none.
    let registered = matches!(
        kind,
        Refusal::NoAvailableWorkers
            | Refusal::NoTrustedWorkers
            | Refusal::NoMediaRefCapableWorker
            | Refusal::NoPlanBound
            | Refusal::OverloadShed
    ) && site
        .pools
        .iter()
        .any(|(_, pool)| !snapshot.pool(*pool).is_empty());
    if let Some(admitted) = throttle.admit(kind.key(model_id, registered)) {
        let reason = refusal_reason(&refusal);
        // The request's span carries the id too; the field is for a line
        // written outside it (a retry's re-selection) and is omitted when
        // the router has no id of its own to give.
        // The model is the caller's text: as a string field it is written
        // quoted, so a line break in it never starts a line of its own.
        if matches!(kind, Refusal::OverloadShed) {
            // O(1) slice lengths only; no pool-scoped overload count exists without walking workers.
            let pool = match candidate_count {
                Some(candidates) => {
                    let role = site.pools.first().map_or("regular", |(role, _)| *role);
                    ShedPoolState {
                        roles: vec![(role, candidates)],
                    }
                }
                None => ShedPoolState::of(&snapshot, site.pools),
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

/// O(1) per-role pool counts for an overload shed line, with no walk over the
/// workers.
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

/// What a refusal line says about the pools it drew from: per role, the
/// workers registered for the model, those healthy, and those routable
/// (healthy, circuit closed, not vetoed by load or liveness).
struct PoolState {
    roles: Vec<RoleState>,
}

struct RoleState {
    role: &'static str,
    workers: usize,
    healthy: usize,
    available: usize,
}

impl PoolState {
    fn of(snapshot: &ModelWorkerSnapshot, pools: &[(&'static str, RoutingPool)]) -> Self {
        PoolState {
            roles: pools
                .iter()
                .map(|(role, pool)| {
                    let workers = snapshot.pool(*pool);
                    RoleState {
                        role,
                        workers: workers.len(),
                        healthy: workers.iter().filter(|w| w.is_healthy()).count(),
                        available: workers.iter().filter(|w| w.is_available()).count(),
                    }
                })
                .collect(),
        }
    }

    fn workers(&self) -> usize {
        self.roles.iter().map(|role| role.workers).sum()
    }

    fn available(&self) -> usize {
        self.roles.iter().map(|role| role.available).sum()
    }
}

impl fmt::Display for PoolState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, role) in self.roles.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(
                f,
                "{} {}/{} available ({} healthy)",
                role.role, role.available, role.workers, role.healthy
            )?;
        }
        Ok(())
    }
}

/// The steering default for a disaggregated placement whose failed pool is
/// vetoed on every worker the request may use (`failed_pool`, see
/// [`admitted_pool`]), by the overload thresholds or by the liveness
/// tracker, where the pool's policy does not place over a lifted overload
/// veto (see [`select_pair`]): the least-loaded routable prefill that has a
/// routable partner, paired with its least-loaded routable partner. Pairs
/// vetoed by overload alone come first; a liveness veto is crossed only when
/// nothing else pairs, and never onto an overloaded worker under
/// `--worker-overload-shed`.
/// `None` when the failed pool is not all-vetoed (an unhealthy pool keeps its
/// unavailable answer), when it is all-overloaded under shedding (the caller
/// sheds), or when nothing pairs; a prefill admission gate still has the last
/// word.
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
    let eligible = |w: &Arc<dyn Worker>| {
        w.is_healthy()
            && w.circuit_breaker_can_execute()
            && WireConstraint::admits(wire, w.as_ref())
            && inputs
                .candidate_filter
                .is_none_or(|accepts| accepts(w.as_ref()))
    };
    // Equal loads draw uniformly (partner and pair alike), so an equally
    // loaded pool does not send every fallback to its first pair.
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
        .then(|| search(&|w| eligible(w) && w.stall_reason().is_none()))
        .flatten();
    let ((prefill, decode), branch) = match overloaded_first {
        Some(pair) => (pair, BRANCH_ALL_OVERLOADED_FALLBACK),
        None => (
            search(&|w| eligible(w) && !(shedding && w.is_overloaded()))?,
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

/// Whether a pair stands for the request over the vetoes alone: a prefill
/// and a partner of it, each ready, with its circuit not open, not over
/// its thresholds under `--worker-overload-shed`, and one that `admitted`
/// takes. A liveness doubt stands against neither, nor do the thresholds
/// where the gateway does not shed. A worker is read as the steering
/// default reads one ([`relaxed_pair`]): ready, then its own circuit.
/// `admitted` is asked of a worker whose state stands and of no other: a
/// route's rule can take a lock.
///
/// These are the pairs that default's last search takes. Of a fleet whose
/// state holds while it is read, a classic pass that finds nobody
/// available on a side has a pair to place wherever one stands here:
/// under its lift of a pool over its thresholds, or by that default. Its
/// policies and a prefill admission gate have the last word. That pass
/// can place a pair that does not stand here: a worker the registry has
/// replaced can read as available by what its address publishes while
/// its own circuit is open.
fn pairs_over_vetoes(
    registry: &WorkerRegistry,
    pairs: &PdPairIndex,
    admitted: impl Fn(&Arc<dyn Worker>) -> bool,
) -> bool {
    let shedding = registry.overload_shed_enabled();
    let stands = |w: &Arc<dyn Worker>| {
        overload::routable_but_for_veto(w.as_ref())
            && !(shedding && w.is_overloaded())
            && admitted(w)
    };
    // A partner is a decode of the pool, so where no decode stands no pair
    // does. The pool is read once here: prefills of equal descriptors share
    // one partner list, and a pool shed whole for overload would else be
    // read again for each prefill that stands.
    if !pairs.decode_pool.iter().any(&stands) {
        return false;
    }
    pairs
        .prefill
        .iter()
        .zip(&pairs.partners)
        .any(|(prefill, partners)| stands(prefill) && partners.iter().any(&stands))
}

/// Whether `worker`'s engine (its base URL, which the ranks of a DP-aware
/// worker share) is one a failed attempt of the request already dispatched
/// to ([`PlacementInputs::tried`]).
pub(super) fn was_tried(worker: &dyn Worker, tried: &[String]) -> bool {
    tried.iter().any(|engine| engine == worker.base_url())
}

/// Notes `engine` among the engines a request tried
/// ([`PlacementInputs::tried`]), once however many of its attempts failed
/// there: the list counts the engines the request tried, which a placement
/// reads as its retry number (a pair's, half of it rounded up). Every
/// route's retry notes through it.
pub(crate) fn note_tried(tried: &mut Vec<String>, engine: &str) {
    if !tried.iter().any(|noted| noted == engine) {
        tried.push(engine.to_string());
    }
}

/// Pick a prefill/decode pair for `model_id` over `pairs`, one worker per
/// role, each as the placement answers a worker ([`PlacedPair`]). A miss
/// names the role and carries the verdict.
///
/// A thin front, always inlined where a route calls it, as the
/// single-request ones are ([`select_single`]). It reads the registry's
/// engine once. Where the gateway started none it calls the classic
/// placement ([`classic_pair`]), which stands as its own function as it did
/// before the engine and answers the two workers' handles alone. Where it
/// started one the engine places the pair, out of line
/// ([`pair_by_engine`]).
///
/// `stated` states what the engine alone reads of the request
/// ([`Stated`]): the call is handed on unmade to the engine's arm, which
/// makes it. The answer of the pair's decode keeps what it stated, and the
/// decode asked again states it again ([`decode_again`]).
///
/// `answer` is the controller's answer where the route holds one for the
/// pair ([`AskedPair`]): the engine's arm places the pair by it. A caller
/// that asked no controller hands `None`. No answer stands under no engine
/// but by a fault: the classic arm reads none, and its drop gives the
/// lease up.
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

fn count_fallback(lifted: LiftedVeto) {
    if lifted == LiftedVeto::Overload {
        Metrics::record_worker_overload_fallback(STAGE_SELECTION);
    }
}

/// Takes the pair a placement picked and counts its overload fallback.
/// Under the prefill admission the pair is counted only when the admission
/// takes its prefill ([`PrefillSelectionContext::select`] asks the same
/// question under the same lock): a pick it refuses is picked again, and
/// counting each would count one request many times.
pub(crate) fn accept_pair(
    (pair, lifted): (PlacedPair, LiftedVeto),
    prefill_capacity: Option<&PrefillSelectionContext<'_>>,
) -> PlacedPair {
    if prefill_capacity.is_none_or(|capacity| capacity.has_capacity(pair.prefill.worker())) {
        count_fallback(lifted);
    }
    pair
}

/// An encode request can ask for a pair just to diagnose a failure.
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
) -> Result<(PlacedPair, LiftedVeto), Box<PairFailure>> {
    if let Some(engine) = policies.engine() {
        // Two callers of the pair's one body, each out of line. A pair no
        // answer is held for runs the engine's own, the code it was: an
        // argument handed there costs every such pair.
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
    // No answer stands under no engine but by a fault: only a gateway that
    // runs an engine asks. Its drop here gives the lease up.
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
    .map(|pair| (PlacedPair::from(pair), LiftedVeto::None))
}

/// The wait for a controller's answer to one pair ([`Asking::ask_pair`]).
/// It holds the ask's frame and nothing of the request, as a single
/// request's does ([`Ask`]), and borrows the gateway's side of its
/// controller from the route as that one does.
pub(crate) type AskPair<'k> = Pin<Box<dyn Future<Output = AskedPair<'k>> + Send + 'k>>;

/// A controller's answer for one pair, waited for and not placed yet. It
/// holds nothing of the request: the route hands it to its own selection
/// ([`select_pair`]), which states the request again whole and places the
/// pair by it in the pair's one body ([`pair_and_encoders_by_engine`]).
/// The answer stands in a box: the route's slot and each selection hand
/// one word, empty for a pair no controller answered.
///
/// The first of the controller's targets both of whose workers hold is
/// taken: the gateway's own objects of the two stand in the pair's lists,
/// are ready, pass the route's own rule, pair by the index's classes, and
/// have the prefill's capacity and the decode's room. Each side's dispatch
/// and end then ride the placement to the controller over the link. Where
/// the controller gave no answer in time, or no target holds, the
/// gateway's own engine decides over the same lists, inside the crate's
/// one placing call ([`InProcess::place_by`]): no second fallback stands
/// here. A pair that waits on a ticket is not decided so: with no answer
/// it keeps its ticket, or takes one of the gateway's own
/// after the wait. A controller's pair is counted under the profile
/// `controller` on both sides.
///
/// Under a document that picks the decode with its prefill, the decode
/// of a controller's pair does not stand chosen, and a route's ask behind
/// the prefill asks nothing. Under one that picks it after the prefill,
/// the ask stated the later decode: the answer came under the prefill's
/// lease alone, and the decode stands chosen. A route that makes the
/// call's two halves asks the controller for that decode again
/// ([`Asking::ask_decode`], [`Asking::decode_placed`]). A route that makes
/// the engine's own call ([`decode_again`]) is refused by name for a
/// placement a controller's answer made: the decode the answer named
/// stands, and its send books it.
///
/// A controller's shed is the pair's answer, whatever the admission reads.
/// Its queue holds the pair: the route waits on the ticket and asks again
/// ([`turn`]). A pick holds only where the admission says its prefill
/// has capacity. An admission hides its capacity from a pair that arrives
/// while another waits: no target holds then, the answer's lease is given
/// up as a commit that failed, and the pair is the gateway's own from
/// there.
pub(crate) struct AskedPair<'k>(Box<Asked<'k, ModelWorkerSnapshot>>);

impl AskedPair<'_> {
    /// Whether the controller's answer is its own refusal of the request,
    /// its shed or its queue ([`smg_grand_central::engine::Asked::refused`]).
    /// A route that asks its own engine once more behind a miss reads this
    /// ahead of the placing ([`pair_and_encoders_by_engine`]): a
    /// controller's refusal is the request's answer, and no second ask goes
    /// out behind it.
    pub(crate) fn refused(&self) -> bool {
        self.0.refused()
    }

    /// Whether the answer states why the controller gave none
    /// ([`smg_grand_central::engine::Asked::unavailable`]), as where it was
    /// away, answered behind the route's wait, or left the request to its
    /// host. The gateway's own engine decides such a request, and the
    /// pair's arm may ask that engine once more behind its miss
    /// ([`pair_and_encoders_by_engine`]). A pick is no such answer, nor is
    /// one that is given up: its controller charged that request, the
    /// engine takes it as passed, and an ask made once more would state it
    /// as the engine's own.
    ///
    /// Nor is the answer of a request that the placing call asks of no
    /// controller by its own rule. That answer states no cause: it reads
    /// here as a pick does, and the pair is asked once.
    pub(crate) fn unanswered(&self) -> bool {
        self.0.unavailable().is_some()
    }

    /// Why the gateway's engine places the pair: `None` where an answer came.
    pub(crate) fn by_host(&self) -> Option<ByHost> {
        self.0.by_host()
    }
}

impl Asking {
    /// Ask for both workers over the current index. The route waits up to
    /// the configured answer wait or the time left on its ticket, then
    /// places the answer with `select_pair`.
    ///
    /// It answers `None`, and nothing of the request is stated, for a pair
    /// the index cannot pair at all: the route's own placement refuses it
    /// by name ([`select_pair`]). The request's runs keep that nobody was
    /// asked ([`PlacementInputs::at_ask`]): a selection that reads the index
    /// again and finds a pair places it under `not-asked`. A route reads who
    /// decides its pair first
    /// ([`OwnPlacer::decider`]) and calls this in the asked arm alone. So a
    /// pair that no controller is asked for reads the registry's engine
    /// once there, and the controller's cell under an engine alone.
    ///
    /// The wait ends before the route takes the admission lock. Its first
    /// selection checks the answer against the local lists, vetoes, pair
    /// classes and admission.
    ///
    /// `encode` is what an encode request with items adds ([`EncodeAsk`]):
    /// the controller is then asked for the pair and each item's encoder
    /// in the one frame. A pair's own request states `None` of the type
    /// with no value ([`NoEncode`]).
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
            // The ask's frame states the issued id: its answer is placed later.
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

/// Pick a prefill/decode pair for `model_id`, one worker per role, each under
/// its own policy and sticky namespace.
///
/// `pairs` is the snapshot's compatibility index (see [`PdPairIndex`]):
/// which decodes each prefill may hand off to was decided when membership
/// last changed, so this path compares no descriptors. Every pool is judged
/// live for availability, and a prefill counts only while one of its
/// partners is available, so the policy's pick can always be paired; `wire`
/// pins both pools to the retained plan's runtime and transport on a retry.
/// Where the index's wire is runtime-specific (`PdWire::runtime_specific`),
/// every prefill open with a partner of its own known runtime is a
/// candidate, and its decode is drawn from its partners of that runtime; a
/// pair with a worker whose runtime is unknown is placed only while no such
/// prefill is open. A miss names the role and carries the verdict judged
/// from that role's candidates the request may use. A prefill pool whose
/// policy balances load against cache affinity itself is never steered by
/// the overload veto, and is placed by that policy even when every worker
/// in it is over the thresholds. Any other pool whose every worker the
/// request may use is over them is steered by load as before: a prefill
/// pool by the least-loaded default ([`relaxed_pair`]), a decode pool to
/// the least-loaded partner of the prefill its own policy picked. Only the
/// placement by policy puts a pair on one known runtime before a pair with
/// an unknown one: the default pairs by load over the index's lists, as before.
///
/// A retry's placement by policy steps aside from the engines the request
/// already tried ([`PlacementInputs::tried`]), a side at a time: the open
/// prefills the admission left, then the pick's open partners the rooms
/// left, each kept to the untried ones while one is left and whole
/// otherwise. It is a preference and refuses nobody: a worker that is the
/// only one open on its side, or the only one with a place for the request,
/// takes the retry. An explicit target under consistent hashing holds its
/// side to the targeted worker ([`strict_target`]), and the default pairs by
/// load over the whole pools, tried or not.
///
/// The placement is one pass, and one more when the pass found nobody open
/// on a side while a worker of that side the request may use is available
/// now. The pass and the default each read the vetoes on their own, so a
/// veto that lifts between the two reads leaves the pass with nobody open
/// and the default with a pool that is not all vetoed: a refusal on a pool
/// that can take the request. A side with no admitted worker available keeps
/// its miss. On decode, this check is coarser than the pass: it scans the
/// admitted decode pool rather than only partners of eligible prefills, so an
/// available non-partner can cause the one bounded extra pass. A miss of any
/// other kind (a policy that declined, a prefill at its limit) is not asked
/// again, and neither is an overload shed: building that verdict already
/// counted the request in `smg_worker_overload_shed_total`.
///
/// Never inlined into its front ([`select_pair`]): the function a classic
/// pair placement runs is this one, compiled as it was before the engine,
/// whatever stands beside its call.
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
    // At most two rounds. The pass has this one caller, so it compiles into
    // the placement and a placement pays for no call between the two.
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

/// What membership alone refuses a pair by: a role with no worker at all
/// names itself, and two pools no prefill of which shares a KV transfer
/// protocol with a decode name both. The classic pass asks here ahead of
/// its pairing ([`pair_pass`]), and so does the engine's arm: the rule is
/// written once. Laid into each caller, so the classic pass pays no call.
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

/// A pair's admission as Grand Central reads it of this gateway, live: a
/// prefill's capacity by the request's prefill admission, where its route set
/// one, and a decode's room by its gate ([`pd_admission::has_free_room`]). A
/// side with no active gate is answered whole by [`PairAdmission::open_sides`].
struct PairGates<'a> {
    prefills: &'a [Arc<dyn Worker>],
    decodes: &'a [Arc<dyn Worker>],
    capacity: Option<&'a PrefillSelectionContext<'a>>,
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
        self.prefills
            .get(prefill)
            .is_some_and(|worker| capacity.has_capacity(worker))
    }

    fn has_room(&self, decode: usize) -> bool {
        self.decodes
            .get(decode)
            .is_some_and(|worker| pd_admission::has_free_room(worker.as_ref()))
    }

    // Each side reported open agrees with every place it skips: `has_capacity`
    // is true when `capacity` is `None`, and `has_free_room` is true for every
    // decode while PD admission is disabled (`admission_window` returns `None`).
    fn open_sides(&self) -> (bool, bool) {
        (self.capacity.is_none(), pd_admission::is_disabled())
    }
}

/// A pair's admission ([`PairGates`]) for a decode asked again by a request
/// that holds a claim at its decode's gate, which its route made before the
/// prefill was sent ([`decode_again`]): the decode `claimed` counts has a
/// room whatever its gate reads, since the room that fills the gate is the
/// request's own. Every other worker is read as the gates read it.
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
}

/// What an encode request with items adds to its pair's request for
/// Grand Central ([`with_pair_request`]): the encoders' list of the
/// generation its pair index is read from, what the encode side reads of
/// the encoders and the prefills beside their lists, and the request's own
/// facts of its media. The request then hands the engine three lists, and
/// one call places its pair and each item's encoder.
#[derive(Clone, Copy)]
pub(crate) struct EncodeAsk<'a> {
    /// The generation the request's lists are read from. Its encode pool
    /// is lent, and its hash ring: the ring a classic encode policy walks.
    pub generation: &'a ModelWorkerSnapshot,
    /// Each encoder's facts and each prefill's encode class, of that
    /// generation.
    pub columns: &'a EncodeColumns,
    /// Each item's key, the one key for a fleet that pushes, and what the
    /// request asks for its items.
    pub items: EncodeItems<'a>,
    /// The media the request carries, by count.
    pub media: MediaCounts,
    /// The pipeline the request's references are pinned to, as a demand:
    /// none for a request that pins none, whose items say the rest.
    pub references: References,
    /// The generation's cell of the route's rule the request states, where
    /// the route keeps one for it ([`ModelWorkerSnapshot::encode_rule`]).
    pub kept: Option<&'a smg_grand_central::engine::RuleCell>,
}

/// What a pair's own request adds for the encode side: nothing. The type
/// has no value, so `None` of it is known where a function is compiled for
/// it, and that function holds no line of the encode side's. A pair's own
/// request then pays nothing for the functions it shares with an encode
/// request ([`with_pair_request`], [`pair_and_encoders_by_engine`]).
#[derive(Clone, Copy)]
pub(crate) enum NoEncode {}

impl From<NoEncode> for EncodeAsk<'_> {
    fn from(none: NoEncode) -> Self {
        match none {}
    }
}

/// Grand Central's request for a pair over the two pools of `pairs`,
/// handed to `ask`: each pool's list with its cell and the index's pair
/// classes ([`PdPairIndex::lent`]), and this gateway's two admission reads
/// ([`PairGates`]), on the hash ring the registry answers for the model now
/// ([`ModelRing::read`]). One function for a pair's two decisions: the
/// first ([`pair_by_engine`]), and the decode asked again behind its
/// prefill ([`decode_again`]), which reads no prefill's capacity and hands
/// the guard of its first decode as `claimed` where the request holds a
/// claim at that decode's gate: the engine then reads the gates with that
/// claim ([`ClaimedGates`]).
///
/// What `inputs` and `stated` state of the request is handed as the engine
/// reads it ([`place_request`]), the route's own rule among it, which the
/// engine asks of the workers it picked and, behind a first decision that
/// places nobody, of each pool. Three things are the pair's own:
///
/// - A request pinned to a wire, as a retry is to its retained plan's,
///   states it as its demand ([`place_request`]): each pool states its
///   workers' wires, and the engine holds each side to the workers on the
///   request's. The lists stay the pools' own, and the wire states no
///   place beside them. A pinned pair the engine decides again among
///   the workers its route's rule takes stays on its wire: the engine
///   judges the demand among the places it holds a side to.
/// - The retry number is stated as half the engines the request tried,
///   rounded up: a pair's failed attempt names both its engines.
/// - The request states that its decode may be asked again behind its
///   prefill's answer. A route that sends both sides at once sends the
///   decode the first decision named, which the engine books at that send.
///
/// `encode` is what an encode request with items adds ([`EncodeAsk`]), and
/// `None` of the type with no value ([`NoEncode`]) for a pair's own
/// request, whose maker is so compiled with the pair's lines alone. An
/// encode request hands the pair's lists with the encoders' as one
/// request's three, states its items, its media and its references' pin,
/// and reads its ring off the generation it holds. It states no place and
/// no standing veto of an encoder.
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
    stated: Stated,
    encode: Option<impl Into<EncodeAsk<'e>> + Copy>,
    ask: impl FnOnce(&mut PlaceRequest<'_>) -> R,
    says: impl FnOnce(R, &IssuedSession<'_>) -> R,
) -> R {
    use std::cell::Cell;

    let ([prefill, decode], classes) = pairs.lent();
    let gates = PairGates {
        prefills: prefill.workers,
        decodes: decode.workers,
        capacity: prefill_capacity,
    };
    let claimed = claimed.map(|claimed| ClaimedGates {
        gates: &gates,
        claimed,
    });
    let admission: &dyn PairAdmission = match &claimed {
        Some(claimed) => claimed,
        None => &gates,
    };
    // No place of a list is stated. A pinned request is held to its
    // wire by its demand, a side at a time, and the engine asks the
    // route's rule of a list itself.
    // The gateway's standing vetoes are on its worker objects, which
    // the engine reads: none is stated beside a list.
    let lists = PairLists::of(prefill, decode, classes, admission);
    // A failed attempt lists both its engines, whichever side failed, each
    // looked up in its side's pool of the generation the lists are of.
    let (mut tried, mut decodes_tried) = (TriedIds::new(), TriedIds::new());
    let (prefills, decodes) = pairs.wire.pools();
    tried_ids(pairs.generation(), prefills, inputs.tried, &mut tried);
    tried_ids(
        pairs.generation(),
        decodes,
        inputs.tried,
        &mut decodes_tried,
    );
    tried.append(&mut decodes_tried);
    let ring;
    let lacking = Cell::new(None);
    let block = Cell::new(None);
    let lifted = Cell::new(LiftedVeto::None);
    let mut request = match encode {
        None => {
            // A pair alone is decided in its prefill and decode phases.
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
            let encode: EncodeAsk<'_> = encode.into();
            // An encode request is decided in the encode phase too. Its
            // items are lent this ring, which the encode side's profile may
            // walk where neither side of the pair does.
            let sides = [Phase::Encode, Phase::Prefill, Phase::Decode];
            ring = ModelRing::of(engine, policies, model_id, encode.generation, &sides);
            // Every place of the encoder list is open and none is masked:
            // the engine's own maker says so.
            let mut lists = EncodeLists::of(
                lists,
                encode.generation.lent(RoutingPool::GrpcEncode),
                &encode.columns.facts,
                &encode.columns.prefill_classes,
            );
            lists.prepared_input = encode.columns.prepared_input;
            let lists = WorkerLists::Encode(lists);
            let mut request = place_request(model_id, lists, &inputs, &tried, wire, stated);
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
    request.attempt = u8::try_from(inputs.tried.len().div_ceil(2)).unwrap_or(u8::MAX);
    request.decode_again = true;
    // An ask made again at this attempt says so: the engine then judges
    // and charges the request at its first ask alone.
    let again = inputs.asked_again;
    request.asked_again = again;
    // The turn the pair holds, where its route waited for one. An ask
    // made again states none: the first ask handed the turn back.
    request.ticket = inputs.hold.filter(|_| !again).and_then(RequestHold::stated);
    // The value a session id is issued through, lent under a spec in force
    // that issues ids, as a single request is lent one
    // ([`with_single_request`]): a response bears every pair's answer.
    // The value lives in the arm that lends it, and `says` is handed it
    // with the answer there, as a single request's is.
    if engine.issues_session_ids() {
        let own = request.explain_id_header.unwrap_or_default();
        let issued = IssuedSession::over(request.headers, own);
        request.issued_session = Some(&issued);
        let answer = ask(&mut request);
        return says(answer, &issued);
    }
    ask(&mut request)
}

/// [`select_pair`] where the gateway started Grand Central, out of
/// line: the engine places the pair with one call, over the request
/// [`with_pair_request`] states. Behind the call's first decision none of
/// whose picks can be sent to, refused by the route's rule or not ready,
/// or that sheds the request as saturated, the call asks a rule the route
/// states of each pool, once, and decides again among the workers it
/// takes. Its document picks both sides: no classic policy runs, and the
/// load default of the classic pass pairs nobody here.
///
/// Prefills all at the request's admission limit answer
/// [`PlacementFailure::PrefillAtCapacity`], on which the route waits for a
/// slot and asks again. A decision the engine refused is
/// [`PlacementFailure::DecisionFailed`], judged from no pool and for no
/// side: a classic pass has no engine to refuse. A request the engine
/// declined by name ([`Unplaced::declined`]) answers by that name. Where
/// the policy spec in force binds no pair plan
/// for the model it is [`PlacementFailure::NoPlanBound`], an answer a
/// classic pass has none for: it reads no spec. Under any other name it is
/// [`PlacementFailure::PolicyDeclined`] with the engine's name, where a
/// classic pass names its policy, for the side the engine's refusal names.
/// A refusal of the policy spec by the engine's typed word is
/// [`PlacementFailure::Refused`], read ahead of a decline and for no side
/// ([`refusal_answer`]).
///
/// A pair that the gateway's own engine shed for want of a worker, while a
/// worker that the request may use came free on each side, is asked of the
/// engine once more, and that answer is the call's ([`pair_came_free`]): a
/// classic placement makes one pass more there. Nothing of the first miss
/// is written, and the engine takes its count back
/// ([`InProcess::take_back`]). An encode request with items, a pair under
/// a controller's pick or its refusal and an ask that was itself made
/// again at its attempt are asked once. So is a pair that the placing call
/// asks of no controller by its own rule: its answer states no cause, and
/// reads as a pick does. A pair whose answer states why its controller
/// gave none ([`AskedPair::unanswered`]) is asked once more, as the pairs
/// of a gateway with no controller are. The ask made once more holds no
/// answer, so its pair tells the controller nothing of its end.
///
/// Any other miss is judged from the pools, as a classic pass judges its own
/// ([`failure_from`]). Where a pair stands over the vetoes alone
/// ([`pairs_over_vetoes`]) no side is read as closed, and the role is the
/// side the engine's refusal names, the decode's where it names none.
/// Else a side with nobody the request may use that is
/// available is the fleet's own state, and it is the role, the prefills
/// first: a classic pass answers a side that is down or shed the same.
/// Where both sides have such a worker the fleet explains nothing, and the
/// role is the side the engine's refusal names, the decode's where it names
/// none. Where the role's side is neither empty nor shed whole for
/// overload, a shed's verdict carries the name the engine shed the pair
/// under ([`PlacementFailure::ShedUnder`]).
///
/// Records the selection metric of each side under that worker's transport
/// label and the name of the side's row, written or not ([`row_name`]), and
/// under the name the settings give the side's policy where that name is
/// empty ([`PolicyRegistry::side_policy_name`]): no policy object is asked.
///
/// Observes the match ratio once a pair ([`observe_match_ratio`]): the
/// share of the request's blocks the placement states its prefill holds,
/// where the prefill side's profile reads who holds the prompt. A classic
/// pair observes each cache-aware side by that side's own policy, so twice
/// where both sides run one: the engine's pick states nothing of its
/// decode. A decode decided again ([`decode_again`]) observes nothing more.
///
/// The route's call that states the request ([`Stated`]) is made here,
/// for a pair that can be placed.
///
/// A traced request's decision record takes the rows a classic pair's two
/// selections write, the prefill's and then the decode's: each pool as it
/// stands ahead of the engine's first call, and the side's worker under the
/// row's name ([`row_name`]). A decode that stands chosen has no row
/// ([`Placement::decode_chosen`]): it may be decided again behind the
/// prefill's answer ([`decode_again`]), after the route wrote the record,
/// so the record holds the prefill's row alone. A decode the engine booked
/// with its prefill has its row under any document: a pair that names its
/// workers, an encode request whose decode is held to the workers that take
/// images. A pair
/// the engine did not place leaves one row, with no worker: the side
/// judged to have nobody, or the side that declined. A decline that names
/// no side leaves none. Prefills all at the admission limit leave none,
/// as a classic pass leaves none where they leave its candidates ahead of
/// its policy: the route asks again for every slot it waits for. An
/// untraced pair pays one lookup for both.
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
) -> Result<(PlacedPair, LiftedVeto), Box<PairFailure>> {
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

/// One placement for a pair and any encode items. Inlining with the uninhabited
/// [`NoEncode`] removes the encode path from [`pair_by_engine`]. With items,
/// [`EncodeAsk`] adds the third list to the same call.
///
/// The controller's `answer` places the request when supplied. Otherwise the
/// gateway's engine places it. Only the pair consults the route's rule.
///
/// Only an encode placement calls `read`, before the split. Encoders follow item
/// order, with one encoder for items placed together. The encode stage counts
/// them separately because the trace records only the pair.
///
/// An encode miss writes no trace row. The route diagnoses gaps in encoder
/// and pair membership before answering saturation or retrying another miss
/// with its own pair filter.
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
) -> Result<(PlacedPair, LiftedVeto), EngineMiss> {
    let fail = |role, verdict| EngineMiss::Pair(Box::new(PairFailure { role, verdict }));
    if encode.is_some() && !pairs.can_pair() {
        return Err(fail(WorkerRole::Decode, PlacementFailure::Unavailable));
    }
    if let Some(failure) = unpairable(policies, model_id, pairs) {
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
    let mut lifted = LiftedVeto::None;
    // Whether the call is a pair's own, with no items, whose route holds
    // no controller's answer, or holds one that states why the controller
    // gave none. A controller's refusal is the request's answer, and a
    // pick that is given up was charged by its controller: neither is
    // asked again. Nor is a pair that the placing call asks of no
    // controller by its own rule: its answer states no cause, and reads as
    // a pick does. Read ahead of the ask, which takes the answer whole. A
    // caller with no controller hands both as constants, so its placed
    // request pays nothing for the word; under an answer it is one read of
    // the answer's state.
    let own = encode.is_none() && answer.as_ref().is_none_or(AskedPair::unanswered);
    // Later runs keep the first miss. Only a send counts it.
    let local = OnceLock::new();
    let missed = inputs.missed.unwrap_or(&local);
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
        stated,
        encode,
        // Compiled whole into each arm of the request's maker, with no
        // closure of its own inside: the arm that lends no value for an
        // issued id is then the ask as it stands with no such value.
        #[inline(always)]
        |request| {
            // The gateway applies the controller's answer to its own workers.
            // With no answer it uses the profile the request names ([`place_named`]).
            // The route keeps any admission ticket. Under its handler's watch
            // the request may be put out whole ([`consenting`]), by a call
            // that takes its words by value.
            request.without_controller = carried;
            let request = &*request;
            let answered = consenting(engine, move || match answer {
                Some(asked) => {
                    let (placed, given_up) = engine.place_by(request, Some(*asked.0));
                    // The answer is spent here. A later run places the
                    // request alone: its pick did not hold a prefill slot.
                    let _ = missed.set(given_up.map_or(ByHost::NoTargetHeld, ByHost::from));
                    placed
                }
                None => place_named(engine, request, headers),
            });
            let answered = answered.inspect_err(|miss| {
                details = keep_miss(request, inputs.hold, engine, miss);
            });
            let placement = answered?;
            lifted = request.lifted_veto();
            Ok({
                let labels = (
                    placement.profile,
                    placement.decode_profile.unwrap_or(placement.profile),
                );
                let share = (placement.overlap.blocks, placement.overlap.of);
                // An encode request's encoders are read ahead of the split:
                // a side names none of them.
                if encode.is_some() {
                    read(&placement);
                }
                // Whether the decode may be decided again behind its
                // prefill: the placement's own word, read ahead of the
                // split.
                let again = placement.decode_chosen();
                // What the answer states of each side's routing key, read
                // ahead of the split as well.
                let keys = placement.key_read();
                (
                    labels,
                    share,
                    again,
                    keys,
                    PlacedPair::by_engine(placement, stated),
                )
            })
        },
        // The decode's answer says the session id the call was issued: a
        // pair's route keeps that answer to its response.
        |placed, issued| {
            placed.map(|(labels, share, again, keys, pair)| {
                let pair = pair.map(|mut pair| {
                    pair.decode = pair.decode.issuing(issued);
                    pair
                });
                (labels, share, again, keys, pair)
            })
        },
    );
    let (labels, (blocks, of), again, keys, pair) = match placed {
        Ok(placed) => placed,
        Err(Unplaced::PrefillsFull) => {
            return Err(fail(
                WorkerRole::Prefill,
                PlacementFailure::PrefillAtCapacity,
            ));
        }
        // A pair an admission holds is judged by nobody: its route
        // reads the hold, and no pool's state is asked or counted.
        Err(_) if inputs.hold.is_some_and(RequestHold::waits) => {
            return Err(fail(WorkerRole::Single, PlacementFailure::Unavailable));
        }
        Err(refused) if encode.is_some() => {
            report_unplaced(model_id, &refused, "Grand Central placed no encode request");
            // A decision the engine refused is its own fault, as a pair's
            // is: no side's, and no pool or classic line is asked of it.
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
                    return Err(saturated_encode(pairs, wire, &inputs));
                }
                _ => return Err(fail(WorkerRole::Decode, PlacementFailure::Unavailable)),
            };
            return Err(fail(WorkerRole::Single, verdict));
        }
        Err(unplaced) => {
            // A pair that the gateway's own engine shed while a worker of
            // each side came free is asked of it once more, and that
            // answer is the call's: nothing of this miss is written.
            if own && pair_came_free(pairs, wire, &inputs, &unplaced) {
                // This miss is not the call's answer, so the engine takes
                // its count back: the call counts its second answer alone.
                engine.take_back(&unplaced);
                // The request says that it is asked again at its attempt:
                // the engine charges no limit a second time, and the word
                // keeps this ask from a third.
                let inputs = PlacementInputs {
                    asked_again: true,
                    ..inputs
                };
                return pair_by_engine(
                    engine,
                    registry,
                    policies,
                    model_id,
                    pairs,
                    wire,
                    prefill_capacity,
                    inputs,
                    stated_before(stated),
                    no_answer,
                )
                .map_err(EngineMiss::Pair);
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
    let Some(pair) = pair else {
        return Err(fail(WorkerRole::Decode, PlacementFailure::Unavailable));
    };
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
        // A decode that stands chosen may be decided again after the
        // record is written: no row names the one decided first. A decode
        // the engine booked with its prefill has its row.
        let seen = seen.filter(|_| side != DECODE_ROW || !again);
        engine_row(seen, || named, Some(worker.worker()));
    }
    // What the placement states of its prefill: one observation a pair.
    observe_match_ratio(blocks, of);
    debug!(
        prefill = %pair.prefill.redacted_url(),
        decode = %pair.decode.redacted_url(),
        "Grand Central placed a PD pair"
    );
    // The sticky override's count of the key's source, by what the engine's
    // answer states of each side of the pair it placed, once a side. A
    // decode decided again behind its prefill ([`decode_again`]) counts
    // nothing more.
    count_key_read(keys[0]);
    count_key_read(keys[1]);
    Ok((pair, lifted))
}

/// Whether a pair that the gateway's own engine shed is asked of it once
/// more ([`pair_and_encoders_by_engine`]). The engine shed it for want of a
/// worker ([`ShedReason::NoEndpoints`]), and a worker that the request may
/// use is available on each side now: on the request's wire, taken by the
/// route's own rule, and available, the three tests the verdict reads a
/// side by ([`pair_unplaced`]). The engine read its workers ahead of this
/// read. So a veto that lifted between the two reads leaves a refusal on
/// lists that can take the pair, the state in which a classic placement
/// makes its one pass more ([`classic_pair`]). A pair that stands over the
/// vetoes alone ([`pairs_over_vetoes`]) asks nothing more: the engine's
/// first decision judged it.
///
/// Nothing else is asked again: a shed as saturated, a limit's refusal, a
/// full or closed hold, a decline by name, among them a worker that the
/// request names, a decision the engine refused, or a side with no such
/// worker at this read. Nor is an ask that was itself made again at its
/// attempt ([`PlacementInputs::asked_again`]): the engine is asked once
/// more at the most.
///
/// The test is wider than a veto that lifted. A stage, a binding's labels
/// or a hard demand that keeps nobody of a side sheds the pair for want of
/// a worker too, and no word of that shed tells it from a lifted veto:
/// where each side holds an available worker, such a pair is asked twice.
/// The engine counts the one shed that answers the call: the first ask's
/// count is taken back ahead of the second ask. Each side is read by
/// itself, so an available prefill needs no available partner: an
/// available non-partner can cause the one ask more, as it can cause a
/// classic placement's second pass.
///
/// The pair that the second ask places books no part of its admission's
/// load limits ahead of its send: an ask made again is judged against no
/// admission, as a selection that the prefill admission runs again is.
/// Its send is counted at its dispatch.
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
    let open = |pool: &[Arc<dyn Worker>]| {
        pool.iter().any(|worker| {
            WireConstraint::admits(wire, worker.as_ref())
                && inputs
                    .candidate_filter
                    .is_none_or(|accepts| accepts(worker.as_ref()))
                && worker.is_available()
        })
    };
    open(&pairs.prefill) && open(&pairs.decode_pool)
}

/// What a pair stated of its request, as the call a pair's placement
/// takes ([`pair_by_engine`]): for the ask made once more, whose request
/// was stated ahead of its first ask.
fn stated_before(stated: Stated) -> impl FnOnce() -> Stated {
    move || stated
}

/// No controller's answer, as the call a pair's placement takes
/// ([`pair_by_engine`]): the ask made once more is the gateway's own
/// engine's.
fn no_answer<'k>() -> Option<AskedPair<'k>> {
    None
}

/// The verdict on a pair that Grand Central did not place, for any cause but
/// prefills all at their admission limit: what [`pair_by_engine`] answers
/// behind the engine's refusal, with the one row the refusal leaves in a
/// traced request's decision record. A function of its own, cold and never
/// inlined so a placed pair's path holds none of its values.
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
    // The side the engine's refusal names, as the route's role.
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
    // The record's one row, with no worker: the role's side.
    let row = |role: WorkerRole| match role {
        WorkerRole::Decode => engine_row(decode_seen, || side_row(DECODE_ROW, ""), None),
        WorkerRole::Prefill => engine_row(prefill_seen, || side_row(PREFILL_ROW, ""), None),
        WorkerRole::Single => {}
    };
    // A refusal by the engine's typed word names no side: the spec's
    // verdict on the pair's whole, judged from no pool.
    let typed = unplaced.refusal();
    if let Some(answer) = typed.and_then(|refusal| refusal_answer(refusal, details)) {
        return fail(WorkerRole::Single, PlacementFailure::Refused(answer));
    }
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
        // A name its binding cannot take is the request's own fault: no
        // side's, and no pool is judged for it.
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
        _ if refuses_overloaded(unplaced) => {
            if let Some(refused) = refused_side(pairs, admitted) {
                // So is a side whose every such worker is refused by its certificate: no
                // load keeps a request from it. It is answered here, the prefills first
                // ([`no_trusted_workers`]). The role the sides' availability gives below is
                // not always that side's: a refused worker may be ready still, and the other
                // side may be closed too.
                let role = refused.or(named).unwrap_or(WorkerRole::Decode);
                row(role);
                let verdict = if refused.is_some() {
                    PlacementFailure::Refused(no_trusted_workers(model_id))
                } else {
                    PlacementFailure::AllOverloaded(overload::selection_shed(model_id))
                };
                return fail(role, verdict);
            }
        }
        _ => {}
    }
    // A side stands open where a worker of it that the request may use is
    // available. Where the sides' own reads close one, both stand open
    // over a pair that stands over the vetoes alone. The pairs are walked
    // at most once, behind those reads, and only where they close a side.
    let available = |pool: &[Arc<dyn Worker>]| pool.iter().any(|w| admitted(w) && w.is_available());
    let prefill_available = available(&pairs.prefill);
    let both_open = (prefill_available && available(&pairs.decode_pool))
        || pairs_over_vetoes(registry, pairs, admitted);
    // A side with nobody open is the fleet's own state, answered as a
    // classic pass answers it: the prefills first, then the decodes. With
    // both sides open the fleet explains nothing: the engine's side where
    // it names one, and the decode's where it names none.
    let role = if !both_open && !prefill_available {
        WorkerRole::Prefill
    } else if !both_open {
        WorkerRole::Decode
    } else {
        named.unwrap_or(WorkerRole::Decode)
    };
    row(role);
    // A decision the engine refused is its own fault: no side's, and no
    // pool is judged for it. The record keeps the row above, as for a
    // refusal the pools judge.
    if let Unplaced::Refused(_) = unplaced {
        let verdict = PlacementFailure::DecisionFailed(decision_failed(model_id));
        return fail(WorkerRole::Single, verdict);
    }
    let pool = if role == WorkerRole::Decode {
        &pairs.decode_pool
    } else {
        &pairs.prefill
    };
    let judged = admitted_pool(pool, wire, inputs);
    let shedding = registry.overload_shed_enabled();
    let verdict = match (failure_from(&judged, model_id, shedding), unplaced) {
        (PlacementFailure::Unavailable, &Unplaced::Shed { emptied_by, .. }) => {
            PlacementFailure::ShedUnder(emptied_by)
        }
        (verdict, _) => verdict,
    };
    fail(role, verdict)
}

/// Whether the engine shed `unplaced` as saturated: a spec that refuses a
/// pool over on every worker, answered as the overload refusal with no
/// worker flag asked.
fn refuses_overloaded(unplaced: &Unplaced) -> bool {
    matches!(unplaced, Unplaced::Shed { reason, .. } if *reason == ShedReason::Saturated)
}

/// The side of `pairs` whose every worker the request may use (`admitted`)
/// is refused by its certificate, the prefills first: the side a pair shed
/// as saturated is answered for ([`no_trusted_workers`]). `Some(None)`
/// where each side holds such a worker that is not refused, and `None`
/// where a side holds no such worker at all, which is a gap of its own.
///
/// Each side is read in one pass over its workers, the decodes only where
/// the prefills hold one the request may use.
fn refused_side(
    pairs: &PdPairIndex,
    admitted: impl Fn(&Arc<dyn Worker>) -> bool,
) -> Option<Option<WorkerRole>> {
    // `None` where the side has no worker the request may use, and
    // otherwise whether one of those is not refused by its certificate.
    let trusted = |pool: &[Arc<dyn Worker>]| {
        let mut usable = pool.iter().filter(|worker| admitted(worker)).peekable();
        usable.peek()?;
        Some(usable.any(|worker| worker.peer_refusal().is_none()))
    };
    let prefill = trusted(&pairs.prefill)?;
    let decode = trusted(&pairs.decode_pool)?;
    Some(match (prefill, decode) {
        (false, _) => Some(WorkerRole::Prefill),
        (true, false) => Some(WorkerRole::Decode),
        (true, true) => None,
    })
}

/// The miss of an encode request that the engine shed as saturated, ahead
/// of the pair's own verdict ([`pair_and_encoders_by_engine`]). A side of
/// the pair refused whole by its certificate is no overload, as for a
/// request with no items ([`pair_unplaced`]): the miss names that side
/// ([`EngineMiss::Saturated`]). It is the route's to answer, as every
/// other such miss is. The route answers the partition gap first, which
/// no retry mends: the request's filter holds a worker to less than the
/// request asks, so a side found refused whole here may hold no worker
/// that serves the request at all. Cold and never inlined, so a placed
/// request's path holds none of it.
#[cold]
#[inline(never)]
fn saturated_encode(
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    inputs: &PlacementInputs<'_>,
) -> EngineMiss {
    let admitted = |worker: &Arc<dyn Worker>| {
        WireConstraint::admits(wire, worker.as_ref())
            && inputs
                .candidate_filter
                .is_none_or(|accepts| accepts(worker.as_ref()))
    };
    EngineMiss::Saturated(refused_side(pairs, admitted).flatten())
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

/// A pair's decode call as its route states it: the pair placement's own
/// arguments, stated again behind the prefill's answer as [`select_pair`]
/// read them. One value for the engine's own call ([`decode_again`]) and
/// for both halves of a controller's ([`Asking::ask_decode`],
/// [`Asking::decode_placed`]).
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
    /// The call's request stated again ([`with_pair_request`]) over the
    /// pair index as it stands now, and `ask` made on it: the one place
    /// that spreads this value's fields into the pair's request. `claimed`
    /// is the decode's guard where the route claimed that decode's room,
    /// and `stated` what the decode's answer kept of the request. A decode
    /// call reads no prefill capacity and states no encode side.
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
            stated,
            None::<NoEncode>,
            ask,
            // A decode that moved says the id of the answer it moved from.
            no_id,
        )
    }
}

/// The decode a pair's decode call takes: the request stated again
/// ([`DecodeCall::stated_again`]) and the side's own call `taking` made on
/// it. One body for the engine's own call ([`decode_again`]) and for the
/// second half of a controller's ([`Asking::decode_placed`]). Nothing where
/// the call takes no decode: the first decision's decode stands, and why
/// is logged.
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

/// A decode call's answer handed on, with the move logged where the
/// request moved.
#[inline(always)]
fn decode_moved(answer: (Option<Placed>, WorkerLoadGuard)) -> (Option<Placed>, WorkerLoadGuard) {
    if let Some(moved) = &answer.0 {
        debug!(decode = %moved.redacted_url(), "A pair's decode moved behind its prefill");
    }
    answer
}

/// The wait for a controller's answer to a pair's decode call
/// ([`Asking::ask_decode`]). It holds the call's frame and nothing of the
/// request, as a pair's does ([`AskPair`]), and borrows the gateway's side
/// of its controller from the route as that one does.
pub(crate) type AskDecode<'k> = Pin<Box<dyn Future<Output = AskedDecode<'k>> + Send + 'k>>;

/// A controller's answer to a pair's decode call, waited for and not placed
/// yet: the second half places it ([`Asking::decode_placed`]). One that is
/// dropped unplaced gives the decode's side up. The controller then hears
/// what the answer issued released, and the first decision's decode is
/// sent with no word said of it.
pub(crate) struct AskedDecode<'k>(DecodeAsked<'k, ModelWorkerSnapshot>);

impl Asking {
    /// The first half of a pair's decode asked again of the gateway's
    /// controller, behind its prefill's answer: what a route under a
    /// controller calls where a gateway under none calls [`decode_again`].
    /// `decode` is the pair's decode as [`select_pair`] answered it, and
    /// `call` states the request again for the call's frame
    /// ([`PlacementSide::decode_asked`]). The route waits for the answer,
    /// up to the configured limit, and hands it to the second half
    /// ([`Self::decode_placed`]).
    ///
    /// It answers `None`, and states nothing, for a decode that is owed no
    /// call ([`Placed::decode_asked`]): a classic answer, a decode that
    /// was sent, and one that does not stand chosen, as under a document
    /// that picked it with its prefill. The route sends the decode it
    /// has. The answer's side is lent for the frame's making alone: no
    /// lock of the pair crosses the wait, and the wait holds nothing of
    /// the request. No gate is read and no claim is handed: the gateway's
    /// admission crosses in no frame, and the second half reads it.
    ///
    /// A pair the gateway's own engine placed, as behind a first answer
    /// that came late, goes the same road. This half then asks nothing and
    /// its wait is over at once, and the second half is the engine's own
    /// call.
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

    /// The second half: places the pair's decode by the controller's
    /// answer ([`PlacementSide::decode_placed`]), over the request stated
    /// again as the pair index stands behind the wait. `ahead` and
    /// `claimed` are [`decode_again`]'s, and so is the answer: the guard
    /// to keep, and the decode the request goes to now where the answer
    /// names another worker that holds. Wherever no decode is taken the
    /// first decision's decode stands, and the route sends it. An answer
    /// none of whose decodes holds is given up: the controller hears what
    /// it issued released.
    ///
    /// The route calls this once, behind the first half's wait and with
    /// nothing awaited between: from the first half on the decode stands
    /// chosen for nobody.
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

/// Why a pass of the pair placement placed no pair.
#[derive(Debug)]
enum PairMiss {
    /// Nobody was open on the failure's side at the pass's read, and the
    /// veto default did not take that side's pool: unless the verdict is an
    /// overload shed, the placement may look once more when its retry check
    /// sees a worker of the side available. Building an overload-shed verdict
    /// already counted the request in `smg_worker_overload_shed_total`.
    NobodyOpen(Box<PairFailure>),
    /// Any other miss: the pass's answer stands.
    Final(Box<PairFailure>),
}

/// One pass of the pair placement ([`select_pair`]). A miss says whether
/// the pass found nobody open on a side ([`PairMiss`]). It borrows the
/// request's inputs: its one caller keeps them, and no pass copies them.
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
    // The overload thresholds steer a pool only while one of the workers the
    // request may use in it is under them. A pool whose every such worker
    // is over them (and some otherwise routable) has nowhere to be steered:
    // the default steers it by load, as it steers a single-worker placement,
    // and a decode pool over them pairs by load with the prefill its own
    // policy picked rather than re-pick a prefill its pool never vetoed.
    // Under `--worker-overload-shed` such a pool is shed instead.
    let shedding = registry.overload_shed_enabled();
    let vetoed_alone = |pool: &[Arc<dyn Worker>]| {
        pool.iter()
            .any(|w| admitted(w) && overload::vetoed_by_overload_alone(w.as_ref()))
    };
    let lifted = |pool: &[Arc<dyn Worker>]| {
        !shedding && !pool.iter().any(|w| admitted(w) && w.is_available()) && vetoed_alone(pool)
    };
    // Independent prefill/decode policies so stateful ones (round robin) do
    // not share a counter; each role tags the sticky key with its own prefix.
    let prefill_policy = policies.get_prefill_policy();
    let decode_policy = policies.get_decode_policy();
    let prefill_over = lifted(&pairs.prefill);
    // The veto does not steer a prefill pool whose policy weighs load
    // against cache affinity itself (`SelectWorkerInfo::overload_lifted`):
    // under sustained load the prefill workers take turns crossing the
    // thresholds, and every crossing would send the sessions whose prefixes
    // that worker holds to another one, discarding their cache and pushing
    // that worker over in turn; a least-loaded pick over a pool all over
    // them discards the same. The policy's own gate moves a request off a
    // holder loaded well past the pool
    // (`LoadBalancingPolicy::balances_load_against_affinity`). A policy
    // without that affinity (load-blind, or one that hashes only over
    // workers under the thresholds) keeps the veto and the default.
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

    // A role with no worker at all names itself before pairing is judged,
    // and so do two pools that share no transfer protocol.
    if let Some(failure) = unpairable(policies, model_id, pairs) {
        return Err(PairMiss::Final(failure));
    }

    // Live state: a prefill is open when it is available and so is one of
    // its partners, so the policy's pick can always be paired. The index
    // keeps known runtimes apart on a runtime-specific wire in every
    // pairing mode (`PdWire::mismatch`), so a pair its lists hold on one
    // known runtime is a pair the wire carries, and the pairs of every
    // runtime serve. One order is still decided here: a pair on one known
    // runtime goes before a pair with a worker whose runtime is unknown.
    let partner_open = |d: &Arc<dyn Worker>, runtime: Option<RuntimeType>| {
        eligible(d, lift_decode) && runtime.is_none_or(|r| d.metadata().spec.runtime_type == r)
    };
    let can_pair_on = |i: usize, runtime: Option<RuntimeType>| {
        pairs.partners[i].iter().any(|d| partner_open(d, runtime))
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
            return pair.map_err(PairMiss::Final);
        }
        debug!(role = ?WorkerRole::Prefill, "No available PD pair");
        return Err(nobody_open(
            WorkerRole::Prefill,
            failure_from(&admitted, model_id, registry.overload_shed_enabled()),
        ));
    }
    // The candidates, in one pass. On a runtime-specific wire a prefill
    // pairs on its own runtime when that runtime is known and one of its
    // partners on it is open: such prefills are the candidates, whatever
    // their runtimes. Until the pass meets the first of them every open
    // prefill stands, with any open partner, and those are the candidates
    // when it meets none.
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
        // A lifted prefill pool with every worker vetoed had no prefill free
        // of the vetoes: the default is judged over it, as it was before the
        // lift. Otherwise the decode pool left the open prefills nothing to
        // pair with.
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
            return pair.map_err(PairMiss::Final);
        }
        debug!(?role, "No available PD pair");
        return Err(nobody_open(
            role,
            failure_from(&admitted, model_id, registry.overload_shed_enabled()),
        ));
    }

    // Under Prefill admission, workers at their limit leave the candidate set
    // before the policy runs, so a stateful policy never commits a choice
    // the reservation then refuses.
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
    // The open prefills as a part of the index's own list: the policy is
    // told the list, so what it keeps for the pool does not move with the
    // workers that are open for this request.
    let mut prefill = Narrowed::at(&pairs.prefill, open);
    // A retry steps aside from the prefill engines the request already
    // tried while another open prefill is left: a policy that places the
    // request the same way every time (a cached prefix, a routing key)
    // would pick the engine that just failed again. With every open prefill
    // tried they all stay. A strict target indexes this set and is never
    // narrowed, as in a single placement. A first attempt has tried nobody
    // and pays the one comparison.
    if !inputs.tried.is_empty() && !strict_target(prefill_policy.as_ref(), inputs.headers) {
        prefill.narrow_to(|p| !was_tried(p, inputs.tried));
    }
    // As for a single placement: the ring is read for the policies that walk
    // it alone. No other pair pays the registry's keyed read and the ring's
    // shared count, or fills the ring of a generation it never reads.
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
    // Both pools were filtered for availability above (a pool the overload
    // veto cannot steer counting as available), so a miss here is the
    // policy's own decision.
    let declined = |role: WorkerRole, policy: &'static str| {
        fail(role, PlacementFailure::PolicyDeclined(policy))
    };
    let Some(prefill_idx) =
        policies.select_worker_for_model(&prefill_policy, model_id, prefill.workers(), &info)
    else {
        // A policy that declines a lifted pool all over the thresholds: the
        // least-loaded default steers it, as it steers any other such pool.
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
                return pair.map_err(PairMiss::Final);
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
    // The pick's open partners, as a part of its partner list: non-empty by
    // construction, short of an availability flip between the two reads.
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
    // The decode side steps aside from the tried engines the same way, among
    // the partners the rooms left, as the prefill side does among those the
    // admission left. A failed attempt lists both its engines whichever side
    // failed, and its decode has just given its room back: a tried partner
    // with a free room keeps the retry while the untried ones are full,
    // where the retry would wait at a gate and could be shed there.
    if !inputs.tried.is_empty() && !strict_target(decode_policy.as_ref(), inputs.headers) {
        decode.narrow_to(|d| !was_tried(d, inputs.tried));
    }
    // A decode pool all over the thresholds pairs by load, as the default
    // paired it: the least-loaded of the pick's partners, counted as a veto
    // fallback and not as a selection of the decode policy. Any other keeps
    // the veto for its policy.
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
    Metrics::record_worker_selection(
        metrics_labels::WORKER_PREFILL,
        selected_prefill.connection_mode().as_metric_label(),
        model_id,
        prefill_policy.name(),
    );
    if !lift_decode {
        Metrics::record_worker_selection(
            metrics_labels::WORKER_DECODE,
            selected_decode.connection_mode().as_metric_label(),
            model_id,
            decode_policy.name(),
        );
    }

    debug!(
        prefill = %selected_prefill.redacted_url(),
        decode = %selected_decode.redacted_url(),
        "Selected PD pair"
    );
    Ok(Pair {
        prefill: selected_prefill,
        decode: selected_decode,
        runtime,
    })
}

/// Narrow a decode pick's candidates to the workers whose admission gate
/// would seat one more room now ([`pd_admission::has_free_room`]), when some
/// have one and some do not; with every candidate full, or none reporting a
/// window, the list is left as it is and the policy chooses as before, the
/// dispatch waiting on its pick. An explicit target under consistent hashing
/// indexes the unfiltered list and is never narrowed ([`admission_prefilters`]),
/// so it waits at its own gate as before.
///
/// The pick reads the rooms the gate claims against because the policies
/// cannot: a load report never carries the places parked at the gateway, and
/// the router's in-flight count rises only on admission, so a load-scoring
/// policy kept picking the full side whose queue it was growing while its
/// siblings had rooms. Each candidate's gate is read once (a room taken
/// between two reads of the same worker could otherwise narrow the list to
/// nothing), the kept candidates stay in their order, and nothing is
/// allocated.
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
