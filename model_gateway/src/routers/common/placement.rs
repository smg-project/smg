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
//! refresh-on-miss that the provider and realtime paths use; this is the
//! policy-registry path over the self-hosted routing pools.

use std::{
    borrow::Borrow,
    fmt,
    future::Future,
    num::NonZeroU16,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    body::{Body, Bytes},
    http::{
        header::{CONTENT_TYPE, RETRY_AFTER},
        HeaderMap, HeaderName, HeaderValue, StatusCode,
    },
    response::Response,
    BoxError,
};
use http_body::{Body as HttpBody, Frame};
use rand::RngExt;
// What the cases beside this file read of an answer.
#[cfg(test)]
use smg_grand_central::engine::{BINDING, PROFILE_OVERRIDE, TARGET_WORKER};
pub(crate) use smg_grand_central::tracking::{
    Placed, PlacedPair, RequestEnd, SharedEnd, Stated, Unsent,
};
use smg_grand_central::{
    engine::{
        Asked, Declined, DecodeAsked, EncodeItems, EncodeLists, InProcess, IssuedSession, LentList,
        LimitAmount, MediaCounts, OverlapSource, PairAdmission, PairLists, PairSide, Phase,
        PlaceRequest, Preemptible, References, Refusal as EngineRefusal, RequestHold as EngineHold,
        ShedReason, Ticket, Turn, Unplaced, WorkerLists,
    },
    policies::consistent_hashing::LentRing,
    tracking::{KeyRead, Placement, PlacementSide},
};
use smg_worker::{
    health::overload::{
        BRANCH_ALL_OVERLOADED_FALLBACK, BRANCH_ALL_STALLED_FALLBACK, STAGE_SELECTION,
    },
    identity::basic::{
        ConnectionMode, ConnectionModeExt, RuntimeType, Worker, WorkerLoadGuard, WorkerType,
    },
};
use tracing::{debug, warn};

pub(crate) use super::place_request::stating;
use crate::{
    middleware::{
        messages_errors::messages_error_type, scheduler::HEADER_X_SMG_PREEMPTED,
        shutdown_notice::shutting_down, sse_keepalive::names_event_stream, ReportedRefusal,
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
    rate_limit::{ReservationAttachment, SharedReservationHandle},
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
            sse_rechunk::MAX_FRAME_BYTES,
        },
        error,
        http::stream_failure::{
            error_event, frame_end, note_sent, on_frame_boundary, on_its_own_frame,
            responses_error_event, SentTail, RESPONSES_ROUTE,
        },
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
        wire.is_none_or(|wire| {
            worker.metadata().spec.runtime_type == wire.runtime
                && *worker.connection_mode() == wire.connection
        })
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
}

impl PlacementInputs<'_> {
    /// These inputs at one run of a selection that the prefill admission
    /// runs as its request arrives and again behind a wait for a slot.
    /// `ran` is the selection's own word that it ran, which this call
    /// sets: the first run states the request as it stands, and each
    /// later one as asked again.
    pub(crate) fn at_run(self, ran: &mut bool) -> Self {
        Self {
            asked_again: std::mem::replace(ran, true) || self.asked_again,
            ..self
        }
    }
}

/// The pool a placement draws from, before the availability filter.
///
/// Borrowed straight from the registry when no wire is pinned, so the hot
/// path does not clone the snapshot per request.
pub(crate) enum Candidates {
    Shared(Arc<[Arc<dyn Worker>]>),
    Pinned(Vec<Arc<dyn Worker>>),
}

impl Candidates {
    /// `pool` whole, or its part on `wire` when a retry pins the retained
    /// plan's runtime and transport.
    pub(crate) fn of(pool: Arc<[Arc<dyn Worker>]>, wire: Option<WireConstraint>) -> Self {
        match wire {
            None => Self::Shared(pool),
            Some(_) => Self::Pinned(
                pool.iter()
                    .filter(|w| WireConstraint::admits(wire, w.as_ref()))
                    .cloned()
                    .collect(),
            ),
        }
    }

    pub(crate) fn as_slice(&self) -> &[Arc<dyn Worker>] {
        match self {
            Self::Shared(shared) => shared,
            Self::Pinned(pinned) => pinned,
        }
    }

    /// The snapshot's own list, when the candidates are that list whole.
    #[cfg(test)]
    fn shared(&self) -> Option<&Arc<[Arc<dyn Worker>]>> {
        match self {
            Self::Shared(shared) => Some(shared),
            Self::Pinned(_) => None,
        }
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
    /// Grand Central refused the request by a typed word of its own
    /// ([`EngineRefusal`]): a limit of the policy spec in force, a full
    /// hold of it or its closed step. The spec's verdict, judged from no
    /// pool. Carries the answer ([`refusal_answer`]). So is a request that
    /// names a profile its binding cannot take ([`unknown_profile`]).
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

/// The candidates for `model_id` in `pool`, narrowed to `wire` when a retry
/// pins the retained plan's runtime and transport.
pub(crate) fn candidates(
    registry: &WorkerRegistry,
    model_id: &str,
    pool: RoutingPool,
    wire: Option<WireConstraint>,
) -> Candidates {
    Candidates::of(registry.get_routing_pool(model_id, pool), wire)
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

/// Why a single placement placed nobody, in the two words a route answers
/// by. A classic pass says nothing ([`Self::UNSAID`]). Under Grand Central
/// it is the engine's answer ([`Unplaced`]), read once where the engine is
/// asked ([`Self::of`]). It holds no more of that answer than a route
/// answers by, so the fronts' answer keeps the size it had with no miss in
/// it. The engine's own line keeps the whole answer ([`report_unplaced`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SingleMiss {
    /// Grand Central shed the request under this name. The one judge reads
    /// the pool's state, and where that reads unavailable the name is for
    /// the refusal line of that answer ([`PlacementFailure::ShedUnder`]).
    Shed(&'static str),
    /// A miss that names no such word.
    Unnamed(Unnamed),
}

/// A single placement's miss that names no word of the engine's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unnamed {
    /// Nothing is said, and the pool's state answers as it always did: a
    /// classic pass, and an engine that queued the request or had no worker
    /// to send it to.
    Unsaid,
    /// The policy spec in force binds no single-request plan for the model
    /// ([`Declined::Unbound`]).
    Unbound,
    /// The request names a profile that its binding cannot take
    /// ([`Declined::Profile`]).
    Profile,
    /// Grand Central refused the decision ([`Unplaced::Refused`]).
    Refused,
    /// Grand Central refused the request by a typed word of its own
    /// ([`Unplaced::refusal`]), which the miss keeps whole: a limit of the
    /// policy spec in force, a full hold or a closed step, with its retry
    /// hint. Beside it stands the amount that a limit's refusal names,
    /// which the request bears ([`SingleMiss::naming`]).
    Typed(EngineRefusal, Option<LimitAmount>),
}

impl SingleMiss {
    /// The miss of a classic pass, which says nothing.
    pub(crate) const UNSAID: Self = Self::Unnamed(Unnamed::Unsaid);

    /// What a route answers by, of the engine's answer for a request it
    /// placed nowhere. The engine's typed word is read first: the gateway
    /// reads no name for what that word says. A request an admission holds
    /// says nothing here: a route that waits reads its hold ahead of the
    /// miss ([`turn`]).
    fn of(unplaced: &Unplaced) -> Self {
        if let Some(refusal) = unplaced.refusal() {
            return Self::Unnamed(Unnamed::Typed(refusal, None));
        }
        match *unplaced {
            Unplaced::Refused(_) => Self::Unnamed(Unnamed::Refused),
            Unplaced::Shed { emptied_by, .. } => match unplaced.declined() {
                Some(Declined::Unbound) => Self::Unnamed(Unnamed::Unbound),
                Some(Declined::Profile) => Self::Unnamed(Unnamed::Profile),
                _ => Self::Shed(emptied_by),
            },
            _ => Self::UNSAID,
        }
    }

    /// This miss with `amount`, the amount that a limit's refusal of the
    /// request names ([`PlaceRequest::refusal_amount`]): the engine's
    /// answer has no field for it, so it is read off the request. A miss
    /// that holds no typed word of the engine's stands as it is.
    fn naming(self, amount: Option<LimitAmount>) -> Self {
        match self {
            Self::Unnamed(Unnamed::Typed(refusal, _)) => {
                Self::Unnamed(Unnamed::Typed(refusal, amount))
            }
            miss => miss,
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
/// nothing.
fn observe_match_ratio(blocks: u16, of: u16) {
    if of != 0 {
        Metrics::record_cache_aware_match_ratio(f64::from(blocks) / f64::from(of));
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
/// engine names no worker the answer is what it says of that
/// ([`SingleMiss::of`]).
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
/// ([`InProcess::place_by`]). Its word on an answer that was given up is
/// dropped: no line and no series tell it. A request that holds no answer
/// is placed by the gateway's own engine, under the profile it names
/// ([`place_named`]). No other place knows who answers. The answer is one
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
/// ([`single_of_by_engine`]), as is its closure, from a block so that it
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
    lent: LentList<'_>,
    ring: Option<&dyn LentRing>,
    wire: Option<WireConstraint>,
    inputs: &PlacementInputs<'_>,
    stated: Stated,
    answer: impl Into<Option<AskedSingle<'k>>>,
) -> Result<Placed, SingleMiss> {
    let places = {
        #[inline(always)]
        |request: &mut PlaceRequest<'_>| {
            // A placement counted nowhere is a realtime session's set-up. No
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
            // The list is read and the request placed where the keeper of the
            // answer takes both: handed on by a name of its own, each was
            // copied once more. The list is read ahead of the engine's call by
            // the order of the two arguments, which the language fixes. The
            // keeper looks at a miss first: a ticket of the admission step is
            // left for the route's hold there. A limit's refusal names its
            // amount in the cell the request lends: the miss takes it while
            // the request is at hand.
            placed_of::<COUNTED>(
                policies,
                model_id,
                cache_trace::observe(lent.workers),
                consenting(engine, move || match held {
                    Some(_) => engine.place_by(request, held).0,
                    None => place_named(engine, request, inputs.headers),
                }),
                |miss| RequestHold::keep(inputs.hold, engine, miss),
            )
            .map_err(|miss| miss.naming(request.refusal_amount()))
        }
    };
    // The answer says the session id the call was issued, off the value the
    // request was lent ([`Placed::issuing`]): the route writes both on its
    // response ([`insert_issued_session`]).
    let says = |placed: Result<Placed, SingleMiss>, issued: &IssuedSession<'_>| {
        placed.map(|placed| placed.issuing(issued))
    };
    with_single_request::<false, _>(
        engine, model_id, lent, ring, wire, inputs, stated, places, says,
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

/// Makes the engine's request for a single placement over `lent` and hands
/// it to `with`: what [`placed_by_engine`] states of a request, for each
/// call that states one. A gateway under a controller states its request
/// twice, once on each side of its wait for the controller's answer.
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
    lent: LentList<'_>,
    ring: Option<&dyn LentRing>,
    wire: Option<WireConstraint>,
    inputs: &PlacementInputs<'_>,
    stated: Stated,
    with: impl FnOnce(&mut PlaceRequest<'_>) -> R,
    says: impl FnOnce(R, &IssuedSession<'_>) -> R,
) -> R {
    // Made where the list holds no worker alone: a list with workers pays
    // the test of its length.
    let own;
    let mut lent = lent;
    if lent.workers.is_empty() {
        own = smg_grand_central::engine::ListCell::default();
        lent.cell = &own;
    }
    let mut tried = TriedIds::new();
    // Asked on a retry alone: a first attempt tried no engine and pays no call.
    if !inputs.tried.is_empty() {
        tried_ids(lent.workers, inputs.tried, &mut tried);
    }
    // The cell the request lends for the amount that a limit's refusal
    // names: the call that places the request reads it off the request.
    let lacking = std::cell::Cell::new(None);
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
/// `missed` is handed a miss ahead of its report: its caller's look at it.
#[inline(always)]
fn placed_of<const COUNTED: bool>(
    policies: &PolicyRegistry,
    model_id: &str,
    seen: Option<cache_trace::Observed>,
    answer: Result<Placement<'_>, Unplaced>,
    missed: impl FnOnce(&Unplaced),
) -> Result<Placed, SingleMiss> {
    let placement = match &answer {
        Ok(placement) => placement,
        Err(unplaced) => {
            missed(unplaced);
            report_unplaced(model_id, unplaced, "Grand Central placed no worker");
            engine_row(seen, || row_name(policies, None, ""), None);
            return Err(SingleMiss::of(unplaced));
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
    // A placement is moved whole only where the engine is owed the request's
    // events and keeps its side: of every other the worker is taken in place.
    if !placement.owes_events() {
        return match answer {
            Ok(Placement {
                worker,
                routing_key,
                ..
            }) => Ok(Placed::by_engine(worker, None, routing_key)),
            // Answered above, with its report: this arm only completes the match.
            Err(unplaced) => Err(SingleMiss::of(&unplaced)),
        };
    }
    // What the route keeps of an owed placement is read where the answer
    // stands, and the side's box is allocated ahead of the placement's move:
    // moved first, the placement stood across the allocation, and a release
    // build copied it once more. The side is then written into the box:
    // boxed behind its making, it was copied once more on the stack.
    let (worker, key) = (Arc::clone(&placement.worker), placement.routing_key);
    let boxed = Box::new_uninit();
    match answer {
        Ok(placement) => {
            let side = Box::write(boxed, placement.kept().sides().0);
            Ok(Placed::by_engine(worker, Some(side), key))
        }
        // Answered above too.
        Err(unplaced) => Err(SingleMiss::of(&unplaced)),
    }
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
    single_of_by_engine::<COUNTED>(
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
    let stated = stated();
    let ring = ModelRing::of(engine, policies, model_id, snapshot, &[Phase::Single]);
    let ring = ring.lent();
    let lent = snapshot.lent(pool);
    placed_by_engine::<COUNTED>(
        engine, policies, model_id, lent, ring, wire, &inputs, stated, answer,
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
                return Decider::Controller(Asking { engine, under });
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
            .ok_or(SingleMiss::UNSAID)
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
            .ok_or(SingleMiss::UNSAID)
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
) -> Option<Arc<dyn Worker>> {
    let snapshot = registry.get_routing_snapshot(model_id);
    classic_over(registry, policies, model_id, &snapshot, pool, wire, inputs)
}

/// How long a request waits for its controller's decision before the
/// gateway's own engine decides it: a single request, a pair, and a pair's
/// decode asked again behind its prefill. The round trip of one ask reads
/// in tenths of a millisecond, so a controller that answers is heard, and
/// one that hangs costs a request this much. One constant, and no option.
///
/// Two requests are exceptions, by the crate's asking call
/// ([`InProcess::place_asked_overriding`]). The ask of a request that
/// states its controller's ticket waits as long as the ticket has left,
/// and with no answer the request keeps the ticket. A first ask of a band
/// that the gateway's own spec holds takes a ticket of the gateway's own
/// where no answer comes. The route of either waits on its ticket and
/// asks again ([`turn`]).
pub(crate) const CONTROLLER_WAIT: Duration = Duration::from_millis(5);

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

/// A placement that is asked of this gateway's controller: a single
/// request's, a pair's, or a pair's decode again. It holds
/// the gateway's own engine, which makes the request and decides it where
/// no answer comes, and the gateway's side of the controller. The route
/// keeps it until the answer is placed: the ask borrows it. A request
/// that waits on a ticket is not decided by that engine: with no answer
/// it keeps its ticket, or takes one of the gateway's own
/// ([`CONTROLLER_WAIT`]). The registry's
/// cell is emptied at the gateway's leave
/// ([`PolicyRegistry::controller`]), and a request that asks then
/// still asks and reports over the link it holds here.
pub(crate) struct Asking {
    engine: &'static InProcess,
    under: Arc<UnderController>,
}

impl Asking {
    /// The first half of the asked placement: asks the controller for the
    /// worker of a single request, over the pool's list of the model's
    /// snapshot as it stands now, and answers the wait ([`single_ask`]).
    /// The route waits with nothing of its request borrowed, and states the
    /// request again where the answer is placed: its own selection, over
    /// the snapshot it reads behind the wait
    /// ([`OwnPlacer::select_single_of`]).
    /// A request pinned to a wire is asked too: the engine's call states
    /// it under the number the controller reads the pinned workers' rows
    /// by, and asks nobody where those rows bear no one number.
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
        let (engine, under) = (self.engine, &*self.under);
        single_ask::<true>(
            engine, under, model_id, &snapshot, pool, None, inputs, stated,
        )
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
        let (engine, under) = (self.engine, &*self.under);
        single_ask::<false>(
            engine, under, model_id, snapshot, pool, wire, inputs, stated,
        )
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
/// ([`InProcess::place_asked_overriding`]). The frame states the profile
/// the request names, where it names one ([`named_profile`]).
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
#[expect(
    clippy::too_many_arguments,
    reason = "the placement's own arguments, the engine and the controller's side it asks through"
)]
fn single_ask<'k, const REALTIME: bool>(
    engine: &'static InProcess,
    under: &'k UnderController,
    model_id: &str,
    snapshot: &ModelWorkerSnapshot,
    pool: RoutingPool,
    wire: Option<WireConstraint>,
    inputs: &PlacementInputs<'_>,
    stated: Stated,
) -> Ask<'k> {
    let lent = snapshot.lent(pool);
    let named = named_profile(engine, inputs.headers);
    let keyed = engine.needs_ring(&[Phase::Single]);
    // A single request's ask lends the lender of no worker too, the one a
    // model's first requests are lent: the ask reads places and no worker.
    let ring: Option<&dyn LentRing> = if keyed { Some(&Unfilled) } else { None };
    let asks = |request: &mut PlaceRequest<'_>| {
        engine.place_asked_overriding(&under.link, &under.objects, request, named, CONTROLLER_WAIT)
    };
    // The ask's frame states the issued id, and its answer is no placed
    // one yet: nothing is put on it here.
    let ask = with_single_request::<REALTIME, _>(
        engine, model_id, lent, ring, wire, inputs, stated, asks, no_id,
    );
    Box::pin(async move { AskedSingle(Box::new(ask.await)) })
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
) -> Option<Arc<dyn Worker>> {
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
) -> Option<Arc<dyn Worker>> {
    let list = snapshot.pool(pool);
    if wire.is_none() {
        let whole = NamedList {
            list,
            positions: None,
        };
        return select_among(registry, policies, model_id, list, Some(whole), inputs);
    }
    // A retry pinned to its retained plan's wire: a list of its own, which
    // nobody names.
    let pinned = Candidates::of(Arc::clone(list), wire);
    select_among(
        registry,
        policies,
        model_id,
        pinned.as_slice(),
        None,
        inputs,
    )
}

/// Why a pass of the single-worker selection placed nobody.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Miss {
    /// Nobody was available at the pass's read: the placement's own filter
    /// left no candidate, or a policy that filters availability itself
    /// found none.
    NobodyAvailable,
    /// The policy declined among the available candidates it was handed.
    Declined,
}

/// The selection behind both single-worker entries: one pass, and one more
/// when the pass found nobody available while a candidate the request may
/// use is available now. The pass and the veto fallback each read every
/// worker's vetoes on their own, so a veto that lifts between the two reads
/// leaves the pass with nobody and the fallback with a pool that is not all
/// vetoed: a refusal on a pool that can take the request. A pool with
/// nobody available keeps its miss, and a policy that declined among
/// available candidates is not asked again (a strict target on a worker
/// that is not available, beside workers that are). The second pass repeats
/// what a pass records on its way (the routing key's source, the manual
/// policy's branch, round robin's step), on this path alone.
fn select_among(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    candidates: &[Arc<dyn Worker>],
    whole: Option<NamedList<'_>>,
    inputs: PlacementInputs<'_>,
) -> Option<Arc<dyn Worker>> {
    // At most two rounds. The pass has this one caller, so it compiles into
    // the selection and a placement pays for no call between the two.
    let mut asked_again = false;
    loop {
        match select_pass(registry, policies, model_id, candidates, whole, inputs) {
            Ok(selected) => return Some(selected),
            Err(Miss::NobodyAvailable) if !asked_again => {}
            Err(Miss::NobodyAvailable | Miss::Declined) => return None,
        }
        let came_free = candidates.iter().any(|worker| {
            worker.is_available()
                && inputs
                    .candidate_filter
                    .is_none_or(|accepts| accepts(worker.as_ref()))
        });
        if !came_free {
            return None;
        }
        asked_again = true;
    }
}

/// One pass of the single-worker selection. `whole` names the
/// snapshot's own list when `candidates` is that list as the registry holds
/// it: the policy is told the list's name when the candidates reach it as
/// that list, and reads which workers it was handed once something narrowed
/// them (a candidate filter that refuses a worker, a policy that needs its
/// candidates filtered for it, the engines a retry already tried). A miss
/// says why ([`Miss`]).
fn select_pass(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    candidates: &[Arc<dyn Worker>],
    whole: Option<NamedList<'_>>,
    inputs: PlacementInputs<'_>,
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
        worker.is_available()
            || (info.overload_lifted && overload::vetoed_by_overload_alone(worker.as_ref()))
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
    if available.is_empty() {
        return overload_fallback(registry, policy.name(), model_id, candidates)
            .ok_or(Miss::NobodyAvailable);
    }
    // The name goes with the list itself, read here and nowhere above:
    // whatever narrowed the candidates handed on a list of its own, at
    // another address, and nobody names that one.
    info.named = whole.filter(|named| std::ptr::eq(&named.list[..], available));

    // The registry applies the routing-key sticky override when enabled and
    // otherwise delegates to the configured policy.
    let Some(idx) = policies.select_worker_for_model(&policy, model_id, available, &info) else {
        // A policy that filters availability itself misses on an
        // all-overloaded pool the same way the pre-filter empties. Any other
        // policy was handed available candidates and declined.
        let miss = if policy_filters_unavailable_workers(policy.as_ref()) {
            Miss::NobodyAvailable
        } else {
            Miss::Declined
        };
        return overload_fallback(registry, policy.name(), model_id, candidates).ok_or(miss);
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

/// The steering default for a pool whose every worker is vetoed, by the
/// overload thresholds or by the liveness tracker: its least-loaded routable
/// worker, recorded as a selection under `policy`. Under
/// `--worker-overload-shed` an overloaded worker is never taken (the caller
/// sheds an all-overloaded pool); `None` when the pool is not all-vetoed or
/// has nothing routable.
fn overload_fallback(
    registry: &WorkerRegistry,
    policy: &'static str,
    model_id: &str,
    candidates: &[Arc<dyn Worker>],
) -> Option<Arc<dyn Worker>> {
    let selected = overload::fallback_if_all_vetoed(
        candidates,
        model_id,
        STAGE_SELECTION,
        registry.overload_shed_enabled(),
    )?;
    Metrics::record_worker_selection(
        metrics_labels::WORKER_REGULAR,
        selected.connection_mode().as_metric_label(),
        model_id,
        policy,
    );
    Some(selected)
}

/// Classify a failed single-worker placement from what it said of placing
/// nobody (`miss`) and the same pool it drew from ([`miss_failure`]).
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

/// Judge a single placement that placed nobody: what it said of that
/// ([`SingleMiss`]), then the candidates it drew from. Every single route
/// answers a miss by this one function, in this order. The pair router's
/// token count asks it only of a miss that says something. A pool nobody
/// is in keeps its answer, whatever the engine says: a classic pass answers
/// a model nobody serves the same. Then Grand Central's own verdict, judged
/// from no pool: no plan bound ([`no_plan_bound`]), a named profile the
/// binding cannot take ([`unknown_profile`]), a decision it refused
/// ([`decision_failed`]), or a refusal of the policy spec by the engine's
/// typed word ([`refusal_answer`]). Then the pool's state ([`failure_from`]),
/// and where that is neither empty nor a shed, the word the engine shed
/// the request under ([`PlacementFailure::ShedUnder`]). A miss that says
/// nothing answers what [`failure_from`] answers. `shedding` is
/// `--worker-overload-shed`.
pub(crate) fn miss_failure(
    miss: SingleMiss,
    candidates: &[Arc<dyn Worker>],
    model_id: &str,
    shedding: bool,
) -> PlacementFailure {
    if candidates.is_empty() {
        return PlacementFailure::NoCandidates;
    }
    match miss {
        SingleMiss::Unnamed(Unnamed::Unbound) => {
            let refusal = no_plan_bound(model_id, "single-request");
            return PlacementFailure::NoPlanBound(refusal);
        }
        SingleMiss::Unnamed(Unnamed::Profile) => {
            return PlacementFailure::Refused(unknown_profile());
        }
        SingleMiss::Unnamed(Unnamed::Refused) => {
            return PlacementFailure::DecisionFailed(decision_failed(model_id));
        }
        // A typed word this gateway has no answer for is judged by the
        // pool's state below, as a miss that says nothing.
        SingleMiss::Unnamed(Unnamed::Typed(refusal, amount)) => {
            if let Some(answer) = refusal_answer(refusal, amount) {
                return PlacementFailure::Refused(answer);
            }
        }
        SingleMiss::Unnamed(Unnamed::Unsaid) | SingleMiss::Shed(_) => {}
    }
    match (failure_from(candidates, model_id, shedding), miss) {
        (PlacementFailure::Unavailable, SingleMiss::Shed(name)) => {
            PlacementFailure::ShedUnder(name)
        }
        (verdict, _) => verdict,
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
    if candidates.is_empty() {
        return PlacementFailure::NoCandidates;
    }
    if let Some(shed) = overload::shed_if_all_overloaded(candidates, model_id, shedding) {
        return PlacementFailure::AllOverloaded(shed);
    }
    PlacementFailure::Unavailable
}

/// Seconds a client is told to wait before retrying a request every worker
/// refused. A pacing hint, not a recovery estimate: the breaker timeout and
/// the health interval are far longer, and the fleet may be back sooner.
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

/// The 501 for a request of a kind that the policy spec in force binds no
/// plan for, for its model: `plan` names the kind, as "pair". A verdict on
/// the spec, not a pool state: a 501 is terminal for the retry layer by
/// status, and it carries no `Retry-After` (a client's pacing fixes nothing
/// here; the spec does). The client's message names the cause, and the
/// line's reason is the same words.
pub(crate) fn no_plan_bound(model_id: &str, plan: &'static str) -> Response {
    let message = format!("the policy spec in force binds no {plan} plan for model '{model_id}'");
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

/// The client-visible code of [`rate_limited`]: a limit of the policy spec
/// in force refused the request. The gateway's own tenant limiter answers
/// under a code of its own, so a client can tell the two apart.
pub(crate) const POLICY_RATE_LIMIT_CODE: &str = "policy_rate_limit_exceeded";

/// The 429 for a request a limit of the policy spec in force refused
/// ([`EngineRefusal::Limit`]), with the engine's retry hint as `Retry-After`. A
/// hint of `None` says that no retry helps, and sends no header. It is
/// marked terminal for the retry layer, which retries a 429: a limit judges
/// a request's first decision alone, so a retry inside the gateway would
/// pass unjudged.
///
/// `amount` is the amount that the refusal names, where the engine named
/// one: the first that had no room for the request
/// ([`PlaceRequest::refusal_amount`]). The message says it by the word that
/// a limit's series labels it by, under the same status and code. A
/// refusal that names none keeps the message as it was: its controller is
/// older than the wire's `amount`, or names one this build does not know.
pub(crate) fn rate_limited(
    retry_after: Option<NonZeroU16>,
    amount: Option<LimitAmount>,
) -> Response {
    let limited = "A rate limit of the policy spec in force refused this request";
    let refusal = match amount {
        Some(amount) => {
            let said = format!("{limited}: no room in its {}", amount.as_str());
            error::too_many_requests(POLICY_RATE_LIMIT_CODE, said)
        }
        None => error::too_many_requests(POLICY_RATE_LIMIT_CODE, limited),
    };
    spec_refusal(refusal, retry_after)
}

/// A refusal of the policy spec in force as a route sends it: `refusal`
/// with the engine's retry hint as `Retry-After`, and no header where the
/// hint is `None`. It is terminal for the retry layer: a retry inside the
/// gateway would be judged as a new arrival, or not at all. It is the
/// spec's word and no fault of the fleet, so no refusal line is written
/// for it: the access log has it.
fn spec_refusal(mut refusal: Response, retry_after: Option<NonZeroU16>) -> Response {
    mark_non_retryable(&mut refusal);
    if let Some(secs) = retry_after {
        let hint = HeaderValue::from(secs.get());
        refusal.headers_mut().insert(RETRY_AFTER, hint);
    }
    refusal
}

/// The client-visible code of [`hold_full`]: the request would wait on an
/// admission's ticket, and the hold is at its cap of tickets.
pub(crate) const HOLD_FULL_CODE: &str = "policy_hold_full";

/// The client-visible code of the 429 for a request whose ticket's longest
/// wait passed ahead of its turn ([`Turn::Waited`]).
pub(crate) const HOLD_TIMEOUT_CODE: &str = "policy_hold_timeout";

/// The 429 for a request that would wait while its admission's hold is at
/// its cap ([`EngineRefusal::Full`]), with the engine's retry hint.
pub(crate) fn hold_full(retry_after: Option<NonZeroU16>) -> Response {
    let full = "The hold this request would wait in is full";
    spec_refusal(error::too_many_requests(HOLD_FULL_CODE, full), retry_after)
}

/// The client-visible code of an eviction that a client is told of: a queue
/// with `can_preempt` of the policy spec in force put the placed request
/// out. A request whose client has received nothing is put back and runs
/// again ([`watched`]), so the code reaches a client in two answers alone:
/// the 503 of [`preempted`] and the error event of [`put_out_event`].
pub(crate) const PREEMPTED_CODE: &str = "policy_preempted";

/// What an answer under [`PREEMPTED_CODE`] says.
const PREEMPTED: &str = "A request of a higher priority band took this request's place";

/// The 503 for a placed request that was put out ahead of the first byte of
/// its answer and could not be put back ([`EngineRefusal::Preempted`]), with
/// the engine's retry hint: the engine could file the request no ticket, or
/// the gateway is under a controller's address. It bears the header by
/// which a client tells a preemption from an overload, as the priority
/// scheduler's own 503 does.
pub(crate) fn preempted(retry_after: Option<NonZeroU16>) -> Response {
    let mut refusal = error::service_unavailable(PREEMPTED_CODE, PREEMPTED);
    let marked = HeaderValue::from_static("true");
    refusal.headers_mut().insert(HEADER_X_SMG_PREEMPTED, marked);
    spec_refusal(refusal, retry_after)
}

/// How the body of a stream ends whose request was put out behind its first
/// frame, which a queue's `preemptible: always` allows: the body's error
/// ([`Evictable`]). Of an event stream it keeps the last bytes sent: the
/// edge's body wrapper, which knows the route, ends such a stream with
/// [`put_out_event`]. A stream of another type is cut by the error, so that
/// a part of a document is never taken for the whole.
#[derive(Debug, thiserror::Error)]
#[error("a queue of the policy spec put the request out")]
struct PutOut(Option<SentTail>);

/// The event that ends an event stream of `route` whose body ended with
/// `cut`, where a [`PutOut`] stands behind `cut`: the error event of the
/// route's API, typed there as a 503 is, on its own frame behind the last
/// bytes sent. `None` for any other error, and for a stream of another type.
pub(crate) fn put_out_event(route: &str, cut: &axum::Error) -> Option<Bytes> {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(cut);
    let tail = loop {
        let inner = source?;
        if let Some(PutOut(tail)) = inner.downcast_ref() {
            break tail.as_ref()?;
        }
        source = inner.source();
    };
    let overloaded = StatusCode::SERVICE_UNAVAILABLE;
    let types = (
        messages_error_type(overloaded),
        error::error_type_for_status(overloaded),
    );
    let event = if route == RESPONSES_ROUTE {
        responses_error_event(PREEMPTED_CODE, PREEMPTED)
    } else {
        error_event(route, PREEMPTED, types, Some(PREEMPTED_CODE))
    };
    Some(on_its_own_frame(event, tail.as_slice()))
}

/// The answer for a request Grand Central refused by a typed word of its
/// own ([`Unplaced::refusal`]), built here once for every route: a limit's
/// 429, a full hold's 429, the shutdown's 503 where the admission step is
/// closed, and the 503 of a placed request that was put out and not put
/// back.
/// `None` for a word this gateway answers by no status of its
/// own: its judge reads the pool's state, as for a shed it has no word of.
/// `amount` is the amount that a limit's refusal names, as the request
/// bears it: a limit's 429 says it ([`rate_limited`]).
fn refusal_answer(refusal: EngineRefusal, amount: Option<LimitAmount>) -> Option<Response> {
    match refusal {
        EngineRefusal::Limit { retry_after } => Some(rate_limited(retry_after, amount)),
        EngineRefusal::Full { retry_after } => Some(hold_full(retry_after)),
        EngineRefusal::Closed { retry_after } => Some(spec_refusal(shutting_down(), retry_after)),
        EngineRefusal::Preempted { retry_after } => Some(preempted(retry_after)),
        _ => None,
    }
}

/// What a handler's watch lends its request's task ([`watched`]). A placing
/// call outside a watch finds no cell: a task of the route's own, a body's
/// stream behind its head, a session's set-up.
#[derive(Default)]
struct Watch {
    /// No placing call of the request is listed from here on: one placed
    /// ([`consenting`]), its route let the wait go ([`committed`],
    /// [`answered`]), or its second run took the word it was put back with.
    closed: std::cell::Cell<bool>,
    /// The wait of the call that placed, where the engine listed the
    /// request as one that a queue with `can_preempt` may put out.
    wait: std::cell::Cell<Option<Preemptible>>,
    /// The engine's word for the request that was put back: a ticket, first
    /// among the waiting requests of its own priority in its queue. It stays
    /// until the first placing call of its second run answers by it.
    back: std::cell::Cell<Option<Unplaced>>,
    /// The request was put back: its second run is under way ([`again`]).
    again: std::cell::Cell<bool>,
    /// The tenant's open reservation that the first run left ([`keep`]).
    reserved: std::cell::Cell<Option<Arc<SharedReservationHandle>>>,
    /// The router family of the request's first run ([`family`]).
    family: std::cell::Cell<Option<usize>>,
    /// Whether a second run can come: this gateway decides the request,
    /// under no controller's address ([`keep`]).
    own: std::cell::Cell<bool>,
}

impl Drop for Watch {
    /// A reservation that neither a second run nor a stream's body took
    /// ends here, as an open one that is given up ends.
    fn drop(&mut self) {
        if let Some(reservation) = self.reserved.take() {
            drop(ReservationAttachment::new(reservation));
        }
    }
}

tokio::task_local! {
    /// The cell of the calling task's watch.
    static PUT_OUT: Watch;
}

/// Whether a handler of this process ever ran its route under a watch
/// ([`watched`]). Until one does no task carries a cell, and a question to
/// the calling task's watch is this one load ([`watch`]): the gateway of a
/// spec whose queues evict nothing pays no more for it.
static WATCHES: AtomicBool = AtomicBool::new(false);

/// The calling task's watch, asked `ask`. `None` outside a watch.
#[inline]
fn watch<R>(ask: impl FnOnce(&Watch) -> R) -> Option<R> {
    if !WATCHES.load(Ordering::Relaxed) {
        return None;
    }
    PUT_OUT.try_with(ask).ok()
}

/// `placing`, one placing call of the gateway's engine on the calling
/// thread, for a request that may be put out: its route's work runs under
/// its handler's watch ([`watched`]). The engine's entry takes the call as
/// the host's consent, and the watch is left the wait where the engine
/// listed the request. One call of a watch is listed, the request's first
/// that places. A later one follows work that a second run would repeat: a
/// tool loop's next model call, a retry on another worker.
///
/// The first placing call of a request that was put back asks the engine
/// nothing. Its answer is the engine's word for the put-back, a ticket
/// first among the waiting requests of its own priority in its queue: the
/// route's hold keeps it and waits for its turn ([`RequestHold`]). No call
/// of that second run is listed: a request is put back once.
///
/// Outside a watch the call is `placing` alone: nobody would hear the
/// request being put out, so it is never listed. Under a spec whose queues
/// evict nothing it is `placing` behind one load
/// ([`InProcess::can_preempt`]).
#[inline(always)]
fn consenting<'a>(
    engine: &'static InProcess,
    placing: impl FnOnce() -> Result<Placement<'a>, Unplaced>,
) -> Result<Placement<'a>, Unplaced> {
    if !engine.can_preempt() || PUT_OUT.try_with(|watch| watch.closed.get()).unwrap_or(true) {
        return placing();
    }
    if let Some(back) = taken_back() {
        return Err(back);
    }
    let (placed, wait) = engine.preemptible(placing);
    // The watch closes behind the call that placed, and keeps its wait.
    PUT_OUT
        .try_with(|watch| {
            watch.closed.set(placed.is_ok());
            watch.wait.set(wait);
        })
        .unwrap_or_default();
    placed
}

/// The engine's word for the calling task's request that was put back,
/// taken once: the watch closes behind it. Out of line and with no part of
/// a placing call in it, so that [`consenting`] is built as it was built
/// without the word.
#[inline(never)]
fn taken_back() -> Option<Unplaced> {
    let back = PUT_OUT.try_with(|watch| watch.back.take().inspect(|_| watch.closed.set(true)));
    back.ok().flatten()
}

/// A route's work under the watch for its request being put out: what a
/// handler runs `route` under, on the request's `body`. A queue of the
/// policy spec in force may put a placed request of a lower queue out
/// (`can_preempt`), where that queue's `preemptible` allows it.
///
/// A request whose client has received nothing is put back. The watch ends
/// the route's work there: the call to its worker ends, and the placement
/// with it, whose end hands the request's room on. The engine filed the
/// request a ticket, first among the waiting requests of its own priority
/// in its queue, and the watch runs `route` again on the copy of `body` it
/// kept. That run's first placing call is answered the ticket
/// ([`consenting`]), so its route waits for the turn and asks again, as for
/// any held request: the client waits on and is answered by that run. The
/// wait lives until then: dropped ahead of the turn's taking, it gives the
/// ticket up. The copy goes where a placing call placed the request and the
/// engine listed it nowhere, and where the answer leaves.
///
/// The second run is the route's whole work again, so each act of a route
/// ahead of its commit point is one of two kinds. It is safe to repeat: it
/// leaves nothing behind where its run is dropped. Or the watch carries it
/// across: the tenant's reservation ([`keep`]), the id that names the
/// request to its worker ([`again`]) and its router family ([`family`]). A
/// route says its commit point ahead of its first act that is neither
/// ([`committed`]), and a whole answer is past it ([`answered`]).
///
/// The client has received nothing until its answer's first frame, so a
/// stream's head is held until then and the engine is told the first byte
/// there ([`headed`]). Behind that frame the answer's body keeps the wait
/// ([`Evictable`]): under `preemptible: always` the stream may still be put
/// out, and then ends with an error.
///
/// A request that cannot be put back is answered [`preempted`]: one that
/// the engine could file no ticket, and every request of a gateway under a
/// controller's address. There no copy is kept and no head is held.
///
/// A gateway that started no engine runs `route` itself, behind one test.
/// So does one whose spec lets no queue evict, behind one load more
/// ([`InProcess::can_preempt`]): no cell is lent and no body is copied.
/// The watch of any other request stands in an allocation of its own, so
/// that a handler's future holds its request once.
pub(crate) fn watched<B: Clone, W: Future<Output = Response>>(
    policies: &PolicyRegistry,
    body: B,
    route: impl Fn(B) -> W,
) -> impl Future<Output = Response> {
    use std::task::Poll;

    use futures_util::future::Either;

    let Some(engine) = policies.engine().filter(|engine| engine.can_preempt()) else {
        return Either::Left(route(body));
    };
    if !WATCHES.load(Ordering::Relaxed) {
        WATCHES.store(true, Ordering::Relaxed);
    }
    let own = policies.controller().is_none();
    let mut kept = own.then(|| body.clone());
    let first = route(body);
    let watch = async move {
        let (wait, word) = {
            let mut work = std::pin::pin!(first);
            let raced = std::future::poll_fn(|cx| {
                let polled = work.as_mut().poll(cx);
                // The wait that a placing call left, read out of its cell.
                let read = PUT_OUT.try_with(|watch| (watch.closed.get(), watch.wait.take()));
                let (closed, wait) = read.unwrap_or((true, None));
                let put_out = match (&polled, &wait) {
                    (Poll::Pending, Some(wait)) => std::pin::pin!(wait.preempted()).poll(cx),
                    // An answer in hand is past this race ([`headed`]).
                    _ => Poll::Pending,
                };
                match (polled, put_out) {
                    (Poll::Ready(response), _) => Poll::Ready(Ok((response, wait))),
                    (_, put_out) => {
                        // Placed and listed nowhere: nothing puts the
                        // request out from here, and its copy goes.
                        if closed && wait.is_none() {
                            kept = None;
                        }
                        // The wait rests in its cell: for the next poll, or
                        // while the work that was put out ends ([`keep`]).
                        PUT_OUT
                            .try_with(|watch| watch.wait.set(wait))
                            .unwrap_or_default();
                        put_out.map(Err)
                    }
                }
            });
            match raced.await {
                Ok((response, None)) => return response,
                Ok((response, Some(wait))) => match headed(response, wait, own).await {
                    Ok(response) => return response,
                    Err((wait, word)) => (Some(wait), word),
                },
                Err(word) => (None, word),
            }
        };
        // The first run ended with its block: the call to its worker ended
        // there, and the end of its placement handed the request's room on.
        // Its wait lives on beside the second run: dropped ahead of the
        // turn's taking, it gives the ticket up.
        let rested = || PUT_OUT.try_with(|watch| watch.wait.take()).ok().flatten();
        let mut wait = wait.or_else(rested);
        let Some(body) = kept.filter(|_| matches!(word, Unplaced::Held(_))) else {
            let answer = word.refusal().and_then(|word| refusal_answer(word, None));
            return answer.unwrap_or_else(|| preempted(Some(NonZeroU16::MIN)));
        };
        // Open for the second run's first placing call ([`consenting`]).
        PUT_OUT
            .try_with(|watch| {
                watch.closed.set(false);
                watch.back.set(Some(word));
                watch.again.set(true);
            })
            .unwrap_or_default();
        let mut second = std::pin::pin!(route(body));
        std::future::poll_fn(|cx| {
            // A spec that lets no queue evict any more answers this run's
            // placing call itself ([`consenting`]). The word is given up
            // there with the wait, whose end gives the ticket up, and the
            // request asks as a new arrival.
            let given_up = |watch: &Watch| watch.back.take().inspect(|_| watch.closed.set(true));
            if !engine.can_preempt() && PUT_OUT.try_with(given_up).is_ok_and(|back| back.is_some())
            {
                drop(wait.take());
            }
            second.as_mut().poll(cx)
        })
        .await
    };
    let lent = Watch::default();
    lent.own.set(own);
    Either::Right(Box::pin(PUT_OUT.scope(lent, watch)))
}

/// The answer of a request whose wait stands, sent on from where its client
/// receives the first bytes: the engine is told the first byte there. Where
/// `hold` says so, a stream's head waits here for its body's first frame,
/// and goes out over a body that sends that frame first and keeps the wait
/// ([`Evictable`]). A whole answer goes at once. `Err` where a queue put
/// the request out first, with the wait and the engine's word that it ended
/// with: the answer is dropped here, which ends the call to its worker.
async fn headed(
    response: Response,
    wait: Preemptible,
    hold: bool,
) -> Result<Response, (Preemptible, Unplaced)> {
    use std::task::Poll;

    // A whole answer goes, and the wait with it: the request is answered
    // in full, so it is past its commit point, whatever a queue did.
    if response.body().size_hint().exact().is_some() {
        return Ok(response);
    }
    let (head, mut rest) = response.into_parts();
    let mut first = None;
    if hold {
        let frame = std::future::poll_fn(|cx| {
            if let Poll::Ready(word) = std::pin::pin!(wait.preempted()).poll(cx) {
                return Poll::Ready(Err(word));
            }
            Pin::new(&mut rest).poll_frame(cx).map(Ok)
        });
        match frame.await {
            Ok(frame) => first = Some(frame),
            Err(word) => return Err((wait, word)),
        }
    }
    if !wait.first_byte() {
        drop((first, rest));
        let word = wait.preempted().await;
        return Err((wait, word));
    }
    let Some(first) = first else {
        return Ok(Response::from_parts(head, rest));
    };
    let content_type = head.headers.get(CONTENT_TYPE);
    let events = content_type
        .and_then(|value| value.to_str().ok())
        .is_some_and(names_event_stream)
        .then(SentTail::default);
    let (first, wait) = (Some(first), Some(wait));
    // The reservation that the watch held for a second run rides in the
    // body from here, as a stream's reservation does.
    let reserved = PUT_OUT.try_with(|watch| watch.reserved.take());
    let _reservation = reserved.ok().flatten().map(ReservationAttachment::new);
    let body = Evictable {
        first,
        rest,
        wait,
        events,
        overrun: 0,
        _reservation,
    };
    Ok(Response::from_parts(head, Body::new(body)))
}

/// The body of a stream whose head the watch held for its first frame: that
/// frame, then the rest, beside the request's wait. Under `preemptible:
/// always` a queue may still put the request out. The worker's stream then
/// goes at the body's next poll, whatever frames stand ready, which ends
/// the call to the worker, and the end of its placement hands the request's
/// room on. The body ends there with [`PutOut`]. An event stream ends
/// between two events ([`Self::put_out`]).
struct Evictable {
    /// The first frame, or the stream's end, read ahead of the head.
    first: Option<Option<Result<Frame<Bytes>, axum::Error>>>,
    rest: Body,
    /// The request's wait, until a queue puts the request out.
    wait: Option<Preemptible>,
    /// The last bytes sent of an event stream. `None` for any other stream.
    events: Option<SentTail>,
    /// The bytes sent since a queue put the request out: the rest of the
    /// event that was on its way.
    overrun: usize,
    /// The tenant's reservation that the watch held ahead of the first
    /// frame ([`keep`]): it ends with the body.
    _reservation: Option<ReservationAttachment>,
}

impl HttpBody for Evictable {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<Frame<Bytes>, BoxError>>> {
        use std::task::Poll;

        let this = self.get_mut();
        let frame = match this.first.take() {
            Some(first) => first,
            None => {
                // Behind the first frame the wait is asked at every poll:
                // put out, the stream ends here, whatever stands ready.
                let asked = this.wait.as_ref();
                if asked.is_some_and(|wait| std::pin::pin!(wait.preempted()).poll(cx).is_ready()) {
                    return this.put_out(cx);
                }
                std::task::ready!(Pin::new(&mut this.rest).poll_frame(cx))
            }
        };
        let sent = frame.as_ref().and_then(|frame| frame.as_ref().ok());
        if let (Some(tail), Some(data)) = (&mut this.events, sent.and_then(Frame::data_ref)) {
            note_sent(tail, data);
        }
        // A failure of the worker's stream goes on as it came.
        Poll::Ready(frame.map(|frame| frame.map_err(axum::Error::into_inner)))
    }
}

impl Evictable {
    /// A poll of the stream behind its put-out. It ends here with [`PutOut`],
    /// whatever frames stand ready. An event stream that stands inside an
    /// event sends the rest of that event first, and no byte behind its end:
    /// an event cut short reads as a broken one ahead of the error event.
    /// A rest of over one frame's bound ([`MAX_FRAME_BYTES`]) is cut.
    #[cold]
    fn put_out(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<Frame<Bytes>, BoxError>>> {
        use std::task::Poll;

        let inside = |tail: &SentTail| !on_frame_boundary(tail.as_slice());
        let bounded = self.overrun < MAX_FRAME_BYTES;
        let Some(tail) = self.events.filter(|tail| bounded && inside(tail)) else {
            (self.wait, self.rest) = (None, Body::empty());
            return Poll::Ready(Some(Err(PutOut(self.events.take()).into())));
        };
        let frame = std::task::ready!(Pin::new(&mut self.rest).poll_frame(cx));
        let whole = |data: Bytes| {
            let end = frame_end(&tail, &data).unwrap_or(data.len());
            data.slice(..end)
        };
        let frame = frame.map(|frame| frame.map(|frame| frame.map_data(whole)));
        let sent = frame.as_ref().and_then(|frame| frame.as_ref().ok());
        if let (Some(tail), Some(data)) = (&mut self.events, sent.and_then(Frame::data_ref)) {
            note_sent(tail, data);
            self.overrun += data.len();
        }
        Poll::Ready(frame.map(|frame| frame.map_err(axum::Error::into_inner)))
    }
}

/// The calling task's request comes to work that a second run must not
/// repeat, ahead of its answer: a tool loop's first tool, a pair's drain
/// that runs on behind the answer. Its watch's wait is told the first
/// byte there ([`Preemptible::first_byte`]) and let go, and no placing call
/// of the request is listed from here on: the request keeps its place,
/// whatever its queue's `preemptible` says. `false` where a queue put the
/// request out first: the wait stays for the watch, which ends the route's
/// work there and puts the request back ([`watched`]), so the caller waits
/// for good. `true` for every other request, and outside a watch.
#[inline]
pub(crate) fn committed() -> bool {
    let told = watch(|watch| {
        let wait = watch.wait.take();
        let goes = wait.as_ref().is_none_or(Preemptible::first_byte);
        if goes {
            watch.closed.set(true);
        } else {
            // The wait stays for the watch, which ends this work by it.
            watch.wait.set(wait);
        }
        goes
    });
    told.unwrap_or(true)
}

/// The calling task's request holds its answer in full: nothing puts it
/// back from here, whatever a queue did. A route says so ahead of what a
/// second run must not repeat behind a whole answer: the settle or close
/// of its tenant's reservation, the store of its response. Its watch's
/// wait is let go: a request that nobody put out leaves the engine's list,
/// and one that a queue put out first gives its ticket up. A model call
/// of a tool loop settles so too: a call that settled is never run again,
/// so the loop goes on to its tool, and its next call asks its place anew.
#[inline]
pub(crate) fn answered() {
    watch(|watch| {
        drop(watch.wait.take());
        watch.closed.set(true);
    });
}

/// Whether the calling task's request was put back and runs again. A second
/// run names its request to its worker by an id of its own: the end of the
/// first run's call may still be on its way there.
pub(crate) fn again() -> bool {
    watch(|watch| watch.again.get()).unwrap_or(false)
}

/// Leaves `reservation`, a tenant's open reservation of the calling task's
/// request, with the request's watch, where its wait stands and a second
/// run can come: a queue may yet put the request back, and that run goes
/// on under the same reservation ([`second_run_reservation`]). `Some`
/// anywhere else, under a controller's address too: the reservation, for
/// its caller to end as it would, or one that the watch held before.
pub(crate) fn keep(
    reservation: Arc<SharedReservationHandle>,
) -> Option<Arc<SharedReservationHandle>> {
    let mut reservation = Some(reservation);
    watch(|watch| {
        let wait = watch.wait.take();
        if wait.is_some() && watch.own.get() {
            reservation = watch.reserved.replace(reservation.take());
        }
        watch.wait.set(wait);
    });
    reservation
}

/// What the second run of the calling task's request reserves under: `None`
/// for a first run, and outside a watch. `Some` holds the open reservation
/// that its first run left ([`keep`]), where it left one.
pub(crate) fn second_run_reservation() -> Option<Option<Arc<SharedReservationHandle>>> {
    watch(|watch| watch.again.get().then(|| watch.reserved.take())).flatten()
}

/// The router family of the calling task's request under a watch: `drawn`
/// for its first run, and the same family for its second. The engine filed
/// the ticket of a request that was put back by that family's pools.
pub(crate) fn family(drawn: impl FnOnce() -> Option<usize>) -> Option<usize> {
    let kept = watch(|watch| {
        if !watch.again.get() {
            watch.family.set(drawn());
        }
        watch.family.get()
    });
    kept.flatten()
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

/// One request's hold as its route keeps it between two asks: the one way
/// a gateway route holds a request on an admission's ticket. It keeps the
/// engine's hold of the request ([`EngineHold`]) and, under a controller's
/// address, the request's place among the requests this gateway holds
/// ([`PolicyRegistry::wait_place`]). A route that can wait makes an empty
/// one, lends it with the request's inputs ([`PlacementInputs::hold`]) and
/// hands it to [`turn`] behind each ask.
///
/// Both parts stand in one box, made where an admission first holds the
/// request ([`Self::keep`]) and kept from one hold of the request to the
/// next. A request that never waits makes none: it costs its route two
/// words. The place lives as long as the box does: from the request's
/// first wait, through each ask again, to the read that finds the request
/// placed or refused, to a wait that ends with no turn, or to the drop of
/// its route's frame.
#[derive(Default)]
pub(crate) struct RequestHold {
    /// The hold's parts, boxed where an admission first holds the request:
    /// nothing for a request no admission held.
    held: std::sync::OnceLock<Box<Held>>,
}

/// What a route's hold keeps for a request an admission held.
#[derive(Default)]
struct Held {
    /// The engine's hold: the ticket the last ask left, and the ticket the
    /// next ask states.
    hold: EngineHold,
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

    /// Reads `unplaced`, the engine's answer for a request it placed
    /// nowhere, at an ask that `lent` was lent to ([`EngineHold::keep`]).
    /// The box is made for a ticket alone: any other answer makes none.
    /// With no hold lent the engine's own read gives a ticket up at once.
    #[cold]
    pub(crate) fn keep(lent: Option<&Self>, engine: &'static InProcess, unplaced: &Unplaced) {
        let lent = lent.filter(|_| matches!(unplaced, Unplaced::Held(_)));
        let lent = lent.map(|lent| &lent.held.get_or_init(Box::default).hold);
        EngineHold::keep(lent, engine, unplaced);
    }

    /// Whether the admission step holds the request of the ask this hold
    /// was lent to ([`EngineHold::waits`]).
    #[inline]
    pub(crate) fn waits(&self) -> bool {
        self.held.get().is_some_and(|held| held.hold.waits())
    }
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
/// The request that would be one too many does not wait: its hold is
/// dropped here, which gives its ticket up, a controller's by name, and
/// its route answers a full hold's 429 ([`hold_full`]). The hint is one
/// second: no call reads the admission's own range for a ticket.
#[cold]
#[inline(never)]
fn turning(mut held: Box<Held>, policies: &PolicyRegistry) -> Option<Turning> {
    if !held.hold.waits() {
        return None;
    }
    if held.place.is_none() {
        let Ok(place) = policies.wait_place() else {
            drop(held);
            let full: Result<RequestHold, Response> = Err(hold_full(NonZeroU16::new(1)));
            return Some(Box::pin(std::future::ready(full)));
        };
        held.place = place;
    }
    let wait = std::mem::take(&mut held.hold).turn()?;
    Some(Box::pin(async move {
        held.hold = wait.await.map_err(hold_ended)?;
        Ok(RequestHold {
            held: std::sync::OnceLock::from(held),
        })
    }))
}

/// The answer for a held request whose wait ended with no turn, by the
/// engine's word for that end ([`Turn`]). Past the ticket's longest wait
/// it is a 429 under [`HOLD_TIMEOUT_CODE`], and at the close of the step
/// the shutdown's 503, each with the engine's retry hint
/// ([`spec_refusal`]).
fn hold_ended(ended: Turn) -> Response {
    let waited = "The request waited its longest for a turn and got none";
    let late = || error::too_many_requests(HOLD_TIMEOUT_CODE, waited);
    let (refusal, retry_after_secs) = match ended {
        Turn::Closed { retry_after_secs } => (shutting_down(), retry_after_secs),
        Turn::Waited { retry_after_secs } => (late(), retry_after_secs),
        // A word a later build of the crate ends a wait by: no turn came,
        // and the request is answered as one whose wait ran out, with the
        // hint of a second.
        _ => (late(), 1),
    };
    spec_refusal(refusal, NonZeroU16::new(retry_after_secs))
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

/// The reason a `no_available_workers` refusal names (the role that is down,
/// the policy that declined), carried on the response for its log line.
#[derive(Clone, Debug)]
struct RefusalReason(String);

/// Lines per second the gateway writes for each refusal it answers on its
/// own: a model whose workers are all unavailable (`no_available_workers`),
/// a model nobody serves (`model_not_found`), a model none of whose
/// workers processes the media references forwarded to it
/// (`no_media_ref_capable_worker`) and a model the policy spec in force
/// binds no plan of the request's kind for (`no_policy_plan_for_model`).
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

/// The router answering a refusal, as its line names it.
#[derive(Clone, Copy)]
pub(crate) struct RefusalSite<'a> {
    /// The refusing function, e.g. `WorkerSelectionStage::execute`.
    pub function: &'static str,
    /// The router's mode: `Regular`, `PrefillDecode` or `EncodePrefillDecode`.
    pub mode: &'static str,
    /// The pools the router draws from for the model, named per role.
    pub pools: &'a [(&'static str, RoutingPool)],
}

/// A refusal the gateway answers on its own, with the line it gets and the
/// cap the line is under.
#[derive(Clone, Copy)]
enum Refusal {
    NoAvailableWorkers,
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
}

impl Refusal {
    fn of(response: &Response) -> Option<Self> {
        match error::extract_error_code_from_response(response) {
            NO_AVAILABLE_WORKERS_CODE => Some(Self::NoAvailableWorkers),
            MODEL_NOT_FOUND_CODE => Some(Self::ModelNotFound),
            NO_MEDIA_REF_CAPABLE_WORKER_CODE => Some(Self::NoMediaRefCapableWorker),
            NO_PLAN_BOUND_CODE => Some(Self::NoPlanBound),
            _ => None,
        }
    }

    fn throttle(self) -> &'static KeyedLogThrottle {
        match self {
            Self::NoAvailableWorkers => &NO_AVAILABLE_WORKERS_LOG,
            Self::ModelNotFound => &MODEL_NOT_FOUND_LOG,
            Self::NoMediaRefCapableWorker => &NO_MEDIA_REF_CAPABLE_WORKER_LOG,
            Self::NoPlanBound => &NO_PLAN_BOUND_LOG,
        }
    }

    fn message(self) -> &'static str {
        match self {
            Self::NoAvailableWorkers => "No available workers for model",
            Self::ModelNotFound => "No worker serves model",
            Self::NoMediaRefCapableWorker => "No worker processes media references for model",
            Self::NoPlanBound => "No plan of the policy spec in force for model",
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
            Self::NoAvailableWorkers | Self::NoMediaRefCapableWorker | Self::NoPlanBound
                if registered =>
            {
                model_id
            }
            Self::NoAvailableWorkers
            | Self::NoMediaRefCapableWorker
            | Self::NoPlanBound
            | Self::ModelNotFound => "",
        }
    }
}

/// The log line of a refusal the gateway answers on its own, and its marker.
///
/// A `no_available_workers` 503, a `no_media_ref_capable_worker` 503, a
/// `no_policy_plan_for_model` 501 or a
/// `model_not_found` 404 gets one WARN with the request id, the model and
/// the state of the pools `site` draws from, and the reason the refusal
/// names when it has one (the role that is down, the policy that declined,
/// the media references no worker processes), capped at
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

/// [`report_refusal`] under an explicit throttle (a test's own, or the
/// static of the refusal's kind), keyed as [`Refusal::key`] says.
pub(crate) fn report_refusal_under(
    throttle: &KeyedLogThrottle,
    registry: &WorkerRegistry,
    site: RefusalSite<'_>,
    request_id: Option<&str>,
    model_id: &str,
    mut refusal: Response,
) -> Response {
    let Some(kind) = Refusal::of(&refusal) else {
        return refusal;
    };
    let message = kind.message();
    refusal.extensions_mut().insert(ReportedRefusal);
    // Whether some role has workers for the model (see `Refusal::key`): one
    // pool lookup per role, no walk over the workers; the 404 needs none.
    let registered = matches!(
        kind,
        Refusal::NoAvailableWorkers | Refusal::NoMediaRefCapableWorker | Refusal::NoPlanBound
    ) && site
        .pools
        .iter()
        .any(|(_, pool)| !registry.get_routing_pool(model_id, *pool).is_empty());
    if let Some(admitted) = throttle.admit(kind.key(model_id, registered)) {
        let pool = PoolState::of(registry, model_id, site.pools);
        let reason = refusal_reason(&refusal);
        // The request's span carries the id too; the field is for a line
        // written outside it (a retry's re-selection) and is omitted when
        // the router has no id of its own to give.
        // The model is the caller's text: as a string field it is written
        // quoted, so a line break in it never starts a line of its own.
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
    refusal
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
    fn of(
        registry: &WorkerRegistry,
        model_id: &str,
        pools: &[(&'static str, RoutingPool)],
    ) -> Self {
        PoolState {
            roles: pools
                .iter()
                .map(|(role, pool)| {
                    let workers = registry.get_routing_pool(model_id, *pool);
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
    .map(PlacedPair::from)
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
/// ([`CONTROLLER_WAIT`]). A controller's pair is counted under the profile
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
}

impl Asking {
    /// The first half of a pair's placement for a route under a controller:
    /// the controller is asked for both workers at once, over `pairs` as
    /// the index stands now, and the wait that is answered holds nothing of
    /// the request ([`InProcess::place_asked_overriding`]). The frame states
    /// the profile the request names, where it names one
    /// ([`named_profile`]). The route waits, [`CONTROLLER_WAIT`] at most,
    /// and hands the answer to its own selection ([`select_pair`]). A pair
    /// that states its ticket waits as long as the ticket has left.
    ///
    /// It answers `None`, and nothing of the request is stated, for a pair
    /// the index cannot pair at all: the route's own placement refuses it
    /// by name ([`select_pair`]). A route reads who decides its pair first
    /// ([`OwnPlacer::decider`]) and calls this in the asked arm alone. So a
    /// pair that no controller is asked for reads the registry's engine
    /// once there, and the controller's cell under an engine alone.
    ///
    /// Unlike a single request's ask ([`Self::ask`]), this one's answer is
    /// not placed where it is awaited. A pair route selects under its
    /// admission's lock, which no wait may stand in: so the ask goes out
    /// ahead of the admission, with no admission read and no claim, and
    /// the admission's first selection places the answer, as the pair
    /// arrives there. The host's lists, its vetoes, its pair classes and
    /// its admission cross in no frame of the ask: each is read where the
    /// answer is placed.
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
            return None;
        }
        let (engine, under) = (self.engine, &*self.under);
        let profile = named_profile(engine, inputs.headers);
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
                let (link, objects) = (&under.link, &under.objects);
                engine.place_asked_overriding(link, objects, request, profile, CONTROLLER_WAIT)
            },
            // The ask's frame states the issued id: its answer is placed later.
            no_id,
        );
        Some(Box::pin(async move { AskedPair(Box::new(ask.await)) }))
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

/// A pair's admission as Grand Central reads it of this gateway, a
/// worker at a time and live: a prefill's capacity by the request's prefill
/// admission, where its route set one, and a decode's room by its gate
/// ([`pd_admission::has_free_room`]).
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
    // A failed attempt lists both its engines, whichever side failed.
    let (mut tried, mut decodes_tried) = (TriedIds::new(), TriedIds::new());
    tried_ids(prefill.workers, inputs.tried, &mut tried);
    tried_ids(decode.workers, inputs.tried, &mut decodes_tried);
    tried.append(&mut decodes_tried);
    let ring;
    // The cell of a limit's refusal, as a single request lends one
    // ([`with_single_request`]).
    let lacking = std::cell::Cell::new(None);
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
            let lists = EncodeLists::of(
                lists,
                encode.generation.lent(RoutingPool::GrpcEncode),
                &encode.columns.facts,
                &encode.columns.prefill_classes,
            );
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
) -> Result<PlacedPair, Box<PairFailure>> {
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
}

/// The one body of the engine's two arms, inlined by force into each: a
/// pair's own placement ([`pair_by_engine`]), and the encode stage's arm
/// for a request with items, where `encode` holds what such a request adds
/// ([`EncodeAsk`]). For a pair's own, `encode` is `None` of the type with
/// no value ([`NoEncode`]): its placement is compiled with no line of the
/// encode side's and answers the pair alone.
///
/// `answer` is the controller's answer where the route holds one
/// ([`AskedPair`]): the request is then placed by it, and by the gateway's
/// own engine where the route holds none. An arm that asks no controller
/// hands `None`.
///
/// An encode request is placed by one call over its three lists: its pair
/// as the engine places a pair's own, and each item's encoder. `read` reads
/// such a request's placement ahead of its split, and is called for no
/// other request: the encoders stand in the items' order, one alone where
/// the items were placed as one. The route's rule is the pair's: the engine
/// asks it of no encoder.
///
/// Four misses of an encode request are answered here, and none writes a
/// row of a traced request's record. Prefills all at the admission limit
/// answer as a pair's do, and the route waits. A decision the engine
/// refused is [`PlacementFailure::DecisionFailed`], as a pair's is: judged
/// from no pool and for no side. A limit's refusal of the policy spec is
/// [`PlacementFailure::Refused`], as a pair's is ([`rate_limited`]). A
/// request the engine declined because
/// the policy spec in force binds its model no plan with an encode side
/// ([`Unplaced::declined`]) answers [`PlacementFailure::NoPlanBound`], as a
/// pair with no pair plan does, in the words of its own plan. Any other miss is
/// judged by nobody here, and its failure names no side to read: the
/// encode stage answers the request by its classic lines, which name a gap
/// of the fleet or ask this placement for the pair alone.
///
/// No row of a traced request's record is an encoder's, as none is under
/// the classic policies. The encode stage's arm counts each encoder.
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
) -> Result<PlacedPair, Box<PairFailure>> {
    let fail =
        |role: WorkerRole, verdict: PlacementFailure| Box::new(PairFailure { role, verdict });
    // No refusal of an encode request is named here: its stage's classic
    // lines name it, behind the gaps of its encoders.
    if encode.is_some() && !pairs.can_pair() {
        return Err(fail(WorkerRole::Decode, PlacementFailure::Unavailable));
    }
    if let Some(failure) = unpairable(policies, model_id, pairs) {
        return Err(failure);
    }
    let stated = stated();
    let side_row = |side: RowSide, label| row_name(policies, Some(side), label);
    let prefill_seen = cache_trace::observe(&pairs.prefill_pool);
    let decode_seen = prefill_seen
        .as_ref()
        .and_then(|_| cache_trace::observe(&pairs.decode_pool));
    let headers = inputs.headers;
    // The amount that a limit's refusal of the request names: the ask
    // below reads it off the request, which the refusal's answer outlives.
    let mut lacking = None;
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
            // Who answers: the crate's one placing call, by the controller's
            // answer where the route holds one, on the gateway's own objects
            // of its workers. Why an answer was given up is let go: no series
            // and no log line reads it. A request that holds none is placed
            // by the gateway's own engine, under the profile it names
            // ([`place_named`]). A ticket of the admission step is left for
            // the route's hold. Under its handler's watch the request may be
            // put out whole ([`consenting`]), by a call that takes its words
            // by value.
            let request = &*request;
            let answered = consenting(engine, move || match answer {
                Some(asked) => engine.place_by(request, Some(*asked.0)).0,
                None => place_named(engine, request, headers),
            });
            let answered = answered.inspect_err(|miss| {
                RequestHold::keep(inputs.hold, engine, miss);
                lacking = request.refusal_amount();
            });
            let placement = answered?;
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
            // A refusal by the engine's typed word, a limit of the spec:
            // no side's either, and judged from no pool.
            let typed = refused.refusal();
            if let Some(answer) = typed.and_then(|refusal| refusal_answer(refusal, lacking)) {
                return Err(fail(WorkerRole::Single, PlacementFailure::Refused(answer)));
            }
            // The spec's own verdict, judged from no pool: the pair's
            // whole, as an unbound pair's is, and as a pair's is that
            // names a profile its binding cannot take.
            match refused.declined() {
                Some(Declined::Unbound) => {
                    let refusal = no_plan_bound(model_id, "encode");
                    let verdict = PlacementFailure::NoPlanBound(refusal);
                    return Err(fail(WorkerRole::Single, verdict));
                }
                Some(Declined::Profile) => {
                    let verdict = PlacementFailure::Refused(unknown_profile());
                    return Err(fail(WorkerRole::Single, verdict));
                }
                _ => {}
            }
            return Err(fail(WorkerRole::Decode, PlacementFailure::Unavailable));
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
                );
            }
            return Err(pair_unplaced(
                registry,
                policies,
                model_id,
                pairs,
                wire,
                &inputs,
                &unplaced,
                lacking,
                prefill_seen,
                decode_seen,
            ));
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
    Ok(pair)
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
/// inlined: a placed pair's path holds none of its values. `lacking` is the
/// amount that a limit's refusal of the pair names, as its request bears
/// it: the limit's 429 says it.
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
    lacking: Option<LimitAmount>,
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
    if let Some(answer) = typed.and_then(|refusal| refusal_answer(refusal, lacking)) {
        return fail(WorkerRole::Single, PlacementFailure::Refused(answer));
    }
    match unplaced.declined() {
        Some(Declined::Unbound) => {
            let refusal = no_plan_bound(model_id, "pair");
            let verdict = PlacementFailure::NoPlanBound(refusal);
            return fail(WorkerRole::Single, verdict);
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
        _ => {}
    }
    let admitted = |worker: &Arc<dyn Worker>| {
        WireConstraint::admits(wire, worker.as_ref())
            && inputs
                .candidate_filter
                .is_none_or(|accepts| accepts(worker.as_ref()))
    };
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
        // The engine's word, for the line of a role whose side is neither
        // empty nor shed whole for overload.
        (PlacementFailure::Unavailable, &Unplaced::Shed { emptied_by, .. }) => {
            PlacementFailure::ShedUnder(emptied_by)
        }
        (verdict, _) => verdict,
    };
    fail(role, verdict)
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
        taking(request)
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
    /// [`CONTROLLER_WAIT`] at most, and hands it to the second half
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
    ) -> Option<AskDecode<'_>> {
        let (engine, under) = (self.engine, &*self.under);
        let ask = decode.decode_asked(|side, stated| {
            call.stated_again(engine, None, stated, |request| {
                side.decode_asked(&under.objects, request, CONTROLLER_WAIT)
            })
        })?;
        Some(Box::pin(async move { AskedDecode(ask.await) }))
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
