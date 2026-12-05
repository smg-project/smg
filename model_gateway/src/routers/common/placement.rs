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
    borrow::Borrow, fmt, future::Future, num::NonZeroU16, pin::Pin, sync::Arc, time::Duration,
};

use axum::{
    http::{header::RETRY_AFTER, HeaderMap, HeaderName, HeaderValue},
    response::Response,
};
use rand::RngExt;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use smg_grand_central::engine::DecodeAsked;
// What the cases below and beside this file read of an answer.
#[cfg(test)]
use smg_grand_central::engine::{ShedReason, BINDING, PROFILE_OVERRIDE, TARGET_WORKER};
pub(crate) use smg_grand_central::tracking::{
    Placed, PlacedPair, RequestEnd, SharedEnd, Stated, Unsent,
};
use smg_grand_central::{
    engine::{
        Asked, Declined, EncodeItems, EncodeLists, InProcess, IssuedSession, LentList, MediaCounts,
        OverlapSource, PairAdmission, PairLists, PairSide, Phase, PlaceRequest, References,
        Refusal as EngineRefusal, RequestHold as EngineHold, Ticket, Turn, Unplaced, WorkerLists,
    },
    policies::consistent_hashing::LentRing,
    tracking::{Placement, PlacementSide},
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
#[cfg(any(target_os = "linux", target_os = "macos"))]
use crate::policies::UnderController;
use crate::{
    middleware::{shutdown_notice::shutting_down, ReportedRefusal},
    observability::{
        cache_trace,
        log_throttle::KeyedLogThrottle,
        metrics::{metrics_labels, Metrics},
    },
    policies::{
        as_consistent_hashing,
        hash_ring::{HashRing, Unfilled},
        policy_filters_unavailable_workers, policy_reads_hash_ring, CacheNamespace,
        LoadBalancingPolicy, NamedList, PolicyRegistry, SelectWorkerInfo, WorkerRole,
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
    /// one run. A pair's request then states it, and no ticket
    /// (`with_pair_request`). A single request is asked once.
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
    /// hint.
    Typed(EngineRefusal),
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
            return Self::Unnamed(Unnamed::Typed(refusal));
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
/// ([`single_of_by_engine`]): the arm is one function, with no call
/// between the route's statement and the engine.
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
    inputs: PlacementInputs<'_>,
    stated: Stated,
    answer: impl Into<Option<AskedSingle<'k>>>,
) -> Result<Placed, SingleMiss> {
    let places = |request: &mut PlaceRequest<'_>| {
        // A placement counted nowhere is a realtime session's set-up. No
        // response of the gateway bears its answer, so its request gives
        // the lent value back and is issued no session id.
        if !COUNTED {
            request.issued_session = None;
        }
        let seen = cache_trace::observe(lent.workers);
        let held: Option<AskedSingle<'k>> = answer.into();
        // The carrier's one pointer is the crate's answer. On a target that
        // builds no client of the controller the carrier has no value, and
        // no request runs that closure.
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        let held = held.map(|asked| *asked.0);
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let held: Option<smg_grand_central::engine::Asked<'k, ModelWorkerSnapshot>> =
            held.map(|asked| match asked.0 {});
        // The placement goes on behind one look at a miss: a ticket of the
        // admission step is left for the route's hold there. A copy of
        // this body built with no answer holds the engine's own call alone,
        // under the profile the request names ([`place_named`]). An answer
        // keeps the name its ask stated.
        let placed = if held.is_some() {
            engine.place_by(request, held).0
        } else {
            place_named(engine, request, inputs.headers)
        };
        let placed = placed.inspect_err(|miss| RequestHold::keep(inputs.hold, engine, miss));
        placed_of::<COUNTED>(policies, model_id, seen, placed)
    };
    // The answer says the session id the call was issued, off the value the
    // request was lent ([`Placed::issuing`]): the route writes both on its
    // response ([`insert_issued_session`]).
    let says = |placed: Result<Placed, SingleMiss>, issued: &IssuedSession<'_>| {
        placed.map(|placed| placed.issuing(issued))
    };
    with_single_request::<false, _>(
        engine, model_id, lent, ring, wire, &inputs, stated, places, says,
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
#[inline(always)]
fn placed_of<const COUNTED: bool>(
    policies: &PolicyRegistry,
    model_id: &str,
    seen: Option<cache_trace::Observed>,
    answer: Result<Placement<'_>, Unplaced>,
) -> Result<Placed, SingleMiss> {
    let placement = match &answer {
        Ok(placement) => placement,
        Err(unplaced) => {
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
    let named = || row_name(policies, None, placement.profile);
    engine_row(seen, named, Some(&placement.worker));
    // A placement is moved whole only where the engine is owed the request's
    // events and keeps its side: of every other the worker is taken in place.
    let owed = placement.owes_events();
    match answer {
        Ok(placement) if owed => {
            let (worker, key) = (Arc::clone(&placement.worker), placement.routing_key);
            let side = Box::new(placement.kept().sides().0);
            Ok(Placed::by_engine(worker, Some(side), key))
        }
        Ok(Placement {
            worker,
            routing_key,
            ..
        }) => Ok(Placed::by_engine(worker, None, routing_key)),
        // Answered above, with its report: this arm only completes the match.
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
        engine, policies, model_id, lent, ring, wire, inputs, stated, answer,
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
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if let Some(engine) = self.0 {
            if let Some(under) = policies.controller() {
                return Decider::Controller(Asking { engine, under });
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let _ = policies;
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
#[cfg(any(target_os = "linux", target_os = "macos"))]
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
    #[cfg_attr(
        not(any(target_os = "linux", target_os = "macos")),
        expect(
            dead_code,
            reason = "only Linux and macOS build the controller's client"
        )
    )]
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
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) struct Asking {
    engine: &'static InProcess,
    under: Arc<UnderController>,
}

/// No value of this type exists on a target that builds no client of the
/// controller.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(crate) struct Asking(std::convert::Infallible);

#[cfg(any(target_os = "linux", target_os = "macos"))]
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

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
impl Asking {
    /// Never called: no controller is asked.
    pub(crate) fn ask(
        &self,
        _: &WorkerRegistry,
        _: &str,
        _: RoutingPool,
        _: Option<WireConstraint>,
        _: &PlacementInputs<'_>,
        _: Stated,
    ) -> Ask<'_> {
        match self.0 {}
    }

    /// Never called: no controller is asked.
    pub(crate) fn ask_realtime(
        &self,
        _: &WorkerRegistry,
        _: &str,
        _: RoutingPool,
        _: &PlacementInputs<'_>,
        _: Stated,
    ) -> Ask<'_> {
        match self.0 {}
    }

    /// Never called: no controller is asked.
    pub(crate) fn ask_of(
        &self,
        _: &str,
        _: &ModelWorkerSnapshot,
        _: RoutingPool,
        _: Option<WireConstraint>,
        _: &PlacementInputs<'_>,
        _: Stated,
    ) -> Ask<'_> {
        match self.0 {}
    }

    /// Never called: no controller is asked.
    pub(crate) fn placer(&self) -> OwnPlacer {
        match self.0 {}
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
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) struct AskedSingle<'k>(Box<Asked<'k, ModelWorkerSnapshot>>);

/// No value of this type exists on a target that builds no client of the
/// controller.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(crate) struct AskedSingle<'k>(std::convert::Infallible, std::marker::PhantomData<&'k ()>);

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
#[cfg(any(target_os = "linux", target_os = "macos"))]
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
        SingleMiss::Unnamed(Unnamed::Typed(refusal)) => {
            if let Some(answer) = refusal_answer(refusal) {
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
pub(crate) fn rate_limited(retry_after: Option<NonZeroU16>) -> Response {
    let limited = "A rate limit of the policy spec in force refused this request";
    spec_refusal(
        error::too_many_requests(POLICY_RATE_LIMIT_CODE, limited),
        retry_after,
    )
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

/// The answer for a request Grand Central refused by a typed word of its
/// own ([`Unplaced::refusal`]), built here once for every route: a limit's
/// 429, a full hold's 429, and the shutdown's 503 where the admission step
/// is closed. `None` for a word this gateway answers by no status of its
/// own: its judge reads the pool's state, as for a shed it has no word of.
fn refusal_answer(refusal: EngineRefusal) -> Option<Response> {
    match refusal {
        EngineRefusal::Limit { retry_after } => Some(rate_limited(retry_after)),
        EngineRefusal::Full { retry_after } => Some(hold_full(retry_after)),
        EngineRefusal::Closed { retry_after } => Some(spec_refusal(shutting_down(), retry_after)),
        _ => None,
    }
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
/// flight, and a pushed spec's `queue_size` is the whole fleet's, which no
/// check holds under this gateway's bound. A request takes one place, at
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
///
/// The crate declares its answer on every build, with no value where no
/// client of a controller is built: so this type stands on every target
/// and has no value there.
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
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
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

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
impl Asking {
    /// Never called: no controller is asked.
    #[expect(
        clippy::too_many_arguments,
        reason = "the twin of the ask a target with a client builds"
    )]
    pub(crate) fn ask_pair<'e>(
        &self,
        _: &WorkerRegistry,
        _: &PolicyRegistry,
        _: &str,
        _: &PdPairIndex,
        _: Option<WireConstraint>,
        _: PlacementInputs<'_>,
        _: Stated,
        _: Option<impl Into<EncodeAsk<'e>> + Copy>,
    ) -> Option<AskPair<'_>> {
        match self.0 {}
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
            // the route's hold.
            let answered = match answer {
                Some(asked) => engine.place_by(request, Some(*asked.0)).0,
                None => place_named(engine, request, headers),
            };
            let answered =
                answered.inspect_err(|miss| RequestHold::keep(inputs.hold, engine, miss));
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
                (
                    labels,
                    share,
                    again,
                    PlacedPair::by_engine(placement, stated),
                )
            })
        },
        // The decode's answer says the session id the call was issued: a
        // pair's route keeps that answer to its response.
        |placed, issued| {
            placed.map(|(labels, share, again, pair)| {
                let pair = pair.map(|mut pair| {
                    pair.decode = pair.decode.issuing(issued);
                    pair
                });
                (labels, share, again, pair)
            })
        },
    );
    let (labels, (blocks, of), again, pair) = match placed {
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
            if let Some(answer) = refused.refusal().and_then(refusal_answer) {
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
            return Err(pair_unplaced(
                registry,
                policies,
                model_id,
                pairs,
                wire,
                &inputs,
                &unplaced,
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
    Ok(pair)
}

/// The verdict on a pair that Grand Central did not place, for any cause but
/// prefills all at their admission limit: what [`pair_by_engine`] answers
/// behind the engine's refusal, with the one row the refusal leaves in a
/// traced request's decision record. A function of its own, cold and never
/// inlined: a placed pair's path holds none of its values.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the pair placement's own arguments, the engine's refusal and the two lists as they stood"
)]
fn pair_unplaced(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model_id: &str,
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    inputs: &PlacementInputs<'_>,
    unplaced: &Unplaced,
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
    if let Some(answer) = unplaced.refusal().and_then(refusal_answer) {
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
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) struct AskedDecode<'k>(DecodeAsked<'k, ModelWorkerSnapshot>);

/// No value of this type exists on a target that builds no client of the
/// controller.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(crate) struct AskedDecode<'k>(std::convert::Infallible, std::marker::PhantomData<&'k ()>);

#[cfg(any(target_os = "linux", target_os = "macos"))]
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

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
impl Asking {
    /// Never called: no controller is asked.
    pub(crate) fn ask_decode(&self, _: DecodeCall<'_>, _: &Placed) -> Option<AskDecode<'_>> {
        match self.0 {}
    }

    /// Never called: there is no answer to place.
    pub(crate) fn decode_placed(
        &self,
        _: DecodeCall<'_>,
        _: &Placed,
        _: WorkerLoadGuard,
        _: bool,
        _: AskedDecode<'_>,
    ) -> (Option<Placed>, WorkerLoadGuard) {
        match self.0 {}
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
pub(crate) mod tests {
    use std::{
        collections::{BTreeMap, HashMap},
        sync::Mutex,
        time::Duration,
    };

    use axum::http::StatusCode;
    use openai_protocol::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
    };
    use smg_grand_central::{
        document::{
            AppliedSpec, DecodePick, KeySourceSpec, OverloadSpec, PolicySpec, RoutingKeySpec,
        },
        engine::{
            Candidate, Constraints, Decision, DecisionRefused, Filter, RequestFacts, Scorer,
            Target, TieBand,
        },
        stages::{Lifecycle, StageRegistry},
        tracking::{EventSet, Lease, Outcome, ReleaseReason, Side},
    };
    use smg_worker::{
        connection::engine::EngineConnection,
        health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
        identity::{
            basic::{BasicWorker, WorkerMetadata, WorkerType},
            error::WorkerResult,
        },
        load::state::{one_rank_load, TestFeed},
        runtime::{RoutingState, StallReason},
        test_support::no_health_check,
    };
    use tracing_subscriber::Layer;

    use super::*;
    use crate::{
        config::types::{
            ManualAssignmentMode, PdPairingMode, PolicyConfig, RoutingKeyOverrideConfig,
        },
        middleware::{request_id::OWN_REQUEST_ID, test_support::json_of},
        observability::logging::test_support::test_subscriber,
        policies::{
            hash_ring::HashRing, CacheAwareConfig, CacheAwarePolicy, ConsistentHashingPolicy,
            LeastLoadPolicy, PowerOfTwoPolicy, RoundRobinPolicy,
        },
        routers::{
            common::{
                pair_index::PdWire,
                prefill_admission::{PrefillAdmission, PrefillAdmissionAttempt},
                retry::is_retryable_response,
            },
            grpc::backend_client::BasicWorkerBuilder,
        },
    };

    pub(crate) const MODEL: &str = "m";

    /// A worker of a vLLM gRPC PD fleet, carrying the given KV connector
    /// (`None` leaves the transport unknown).
    fn pd_worker(url: &str, worker_type: WorkerType, connector: Option<&str>) -> BasicWorker {
        let mut builder = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(worker_type)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            });
        if let Some(connector) = connector {
            builder = builder.kv_connector(connector);
        }
        builder.build()
    }

    /// A vLLM gRPC PD fleet of such workers.
    pub(super) fn pd_registry(workers: &[(&str, WorkerType, Option<&str>)]) -> WorkerRegistry {
        let registry = WorkerRegistry::new();
        for (url, worker_type, connector) in workers {
            registry
                .register(Arc::new(pd_worker(url, *worker_type, *connector)))
                .expect("worker registers");
        }
        registry
    }

    pub(crate) fn pairs_of(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
    ) -> Arc<PdPairIndex> {
        registry
            .get_routing_snapshot(MODEL)
            .pd_pairs(PdWire::Grpc, policies.pd_pairing_mode())
    }

    fn pair_from(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
    ) -> Result<PlacedPair, Box<PairFailure>> {
        select_pair(
            registry,
            policies,
            MODEL,
            &pairs_of(registry, policies),
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing,
            None,
        )
    }

    /// Two PD cohorts (here by KV transport) under round robin on both roles,
    /// as production configures them: one policy instance per role.
    fn cohort_policies() -> PolicyRegistry {
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        policies.set_prefill_policy(Arc::new(RoundRobinPolicy::new()));
        policies.set_decode_policy(Arc::new(RoundRobinPolicy::new()));
        policies
    }

    /// Selections per worker URL over `requests` sequential placements.
    fn hits(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        requests: usize,
    ) -> BTreeMap<String, usize> {
        let pairs = pairs_of(registry, policies);
        let mut hits = BTreeMap::new();
        for _ in 0..requests {
            let pair = select_pair(
                registry,
                policies,
                MODEL,
                &pairs,
                None,
                None,
                PlacementInputs::default(),
                Stated::nothing,
                None,
            )
            .expect("a pair is open");
            *hits.entry(pair.prefill.url().to_string()).or_insert(0) += 1;
            *hits.entry(pair.decode.url().to_string()).or_insert(0) += 1;
        }
        hits
    }

    /// One prefill and two decode workers, each decode with a running window
    /// of `window` rooms, so the admission gate's rooms count in the pick.
    fn gated_pd_registry(window: u16) -> WorkerRegistry {
        let registry = WorkerRegistry::new();
        for (url, worker_type) in [
            ("grpc://p:1", WorkerType::Prefill),
            ("grpc://d:1", WorkerType::Decode),
            ("grpc://d:2", WorkerType::Decode),
        ] {
            let mut labels = HashMap::new();
            if matches!(worker_type, WorkerType::Decode) {
                labels.insert("max_running_requests".to_string(), window.to_string());
            }
            registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(url)
                        .model(ModelCard::new(MODEL))
                        .worker_type(worker_type)
                        .connection_mode(ConnectionMode::Grpc)
                        .runtime_type(RuntimeType::Vllm)
                        .kv_connector("NixlConnector")
                        .labels(labels)
                        .health_config(HealthCheckConfig {
                            disable_health_check: true,
                            ..Default::default()
                        })
                        .build(),
                ))
                .expect("worker registers");
        }
        registry
    }

    /// A decode partner whose window is full, or whose free room a place
    /// waiting at its gate is in line for, is left out of the pick while its
    /// sibling has a room; with both full the policy chooses as before.
    #[test]
    fn a_full_decode_window_sends_the_pick_to_the_partner_with_a_room() {
        let registry = gated_pd_registry(2);
        let policies = cohort_policies();
        let full = registry.get_by_url("grpc://d:1").expect("registered");
        assert!(full.try_admit_pd(2, 2), "both rooms claimed");
        let picks = hits(&registry, &policies, 10);
        assert_eq!(
            picks.get("grpc://d:1").copied().unwrap_or(0),
            0,
            "{picks:?}"
        );
        assert_eq!(picks["grpc://d:2"], 10, "{picks:?}");

        // One room freed, but a place already waits for it.
        full.release_pd(1);
        let place = full.pd_enqueue(1);
        let picks = hits(&registry, &policies, 10);
        assert_eq!(
            picks.get("grpc://d:1").copied().unwrap_or(0),
            0,
            "{picks:?}"
        );
        full.pd_dequeue(place);
        let picks = hits(&registry, &policies, 10);
        assert_eq!(picks["grpc://d:1"], 5, "{picks:?}");
        assert_eq!(picks["grpc://d:2"], 5, "{picks:?}");

        // Every partner full: the policy's own rotation, and the dispatch
        // waits on its pick as before.
        let other = registry.get_by_url("grpc://d:2").expect("registered");
        assert!(full.try_admit_pd(1, 2) && other.try_admit_pd(2, 2));
        let picks = hits(&registry, &policies, 10);
        assert_eq!(picks["grpc://d:1"], 5, "{picks:?}");
        assert_eq!(picks["grpc://d:2"], 5, "{picks:?}");
    }

    /// The narrowing keeps the candidates with a room in their order (a
    /// policy that rotates over its list, or indexes it, sees the same
    /// sequence minus the full ones) and leaves a list alone when every
    /// candidate is full or every one has a room.
    #[test]
    fn the_narrowing_keeps_the_candidates_with_a_room_in_their_order() {
        let decode = |url: &str| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new(MODEL))
                    .worker_type(WorkerType::Decode)
                    .connection_mode(ConnectionMode::Grpc)
                    .labels(HashMap::from([(
                        "max_running_requests".to_string(),
                        "1".to_string(),
                    )]))
                    .build(),
            )
        };
        let policy = RoundRobinPolicy::new();
        let list: Arc<[Arc<dyn Worker>]> = ["grpc://d:1", "grpc://d:2", "grpc://d:3", "grpc://d:4"]
            .map(decode)
            .into();
        let urls = |candidates: &Narrowed<'_>| -> Vec<String> {
            candidates
                .workers()
                .iter()
                .map(|d| d.url().to_string())
                .collect()
        };
        let mut candidates = Narrowed::of(&list, |_| true);
        assert!(list[0].try_admit_pd(1, 1) && list[2].try_admit_pd(1, 1));
        retain_decodes_with_a_room(&policy, None, &mut candidates);
        assert_eq!(urls(&candidates), ["grpc://d:2", "grpc://d:4"]);
        // Each kept candidate keeps its own position in the list beside it.
        assert_eq!(candidates.named().positions, Some(&[1, 3][..]));

        // Every candidate full, then every one with a room: the list as it was.
        assert!(list[1].try_admit_pd(1, 1) && list[3].try_admit_pd(1, 1));
        retain_decodes_with_a_room(&policy, None, &mut candidates);
        assert_eq!(
            candidates.workers().len(),
            2,
            "nothing to keep: the policy's list"
        );
        list[1].release_pd(1);
        list[3].release_pd(1);
        retain_decodes_with_a_room(&policy, None, &mut candidates);
        assert_eq!(
            urls(&candidates),
            ["grpc://d:2", "grpc://d:4"],
            "nothing to cut"
        );
        assert_eq!(candidates.named().positions, Some(&[1, 3][..]));
    }

    /// What a policy was told of the list its candidates are cut from: the
    /// role, the positions, and whether each candidate is the list's own
    /// worker at its position.
    type Told = (WorkerRole, Option<Vec<usize>>, bool);

    /// A policy that records what it is told, per selection, and takes its
    /// first candidate.
    #[derive(Debug, Default)]
    struct NameRecorder {
        seen: Mutex<Vec<Told>>,
    }

    impl LoadBalancingPolicy for NameRecorder {
        fn select_worker(
            &self,
            workers: &[Arc<dyn Worker>],
            info: &SelectWorkerInfo,
        ) -> Option<usize> {
            let told = info.named.map(|named| {
                let positions: Vec<usize> = match named.positions {
                    Some(positions) => positions.to_vec(),
                    None => (0..named.list.len()).collect(),
                };
                let agrees = positions.len() == workers.len()
                    && positions
                        .iter()
                        .zip(workers)
                        .all(|(&at, worker)| Arc::ptr_eq(&named.list[at], worker));
                (positions, agrees)
            });
            let (positions, agrees) = match told {
                Some((positions, agrees)) => (Some(positions), agrees),
                None => (None, false),
            };
            self.seen
                .lock()
                .unwrap()
                .push((info.role, positions, agrees));
            (!workers.is_empty()).then_some(0)
        }

        fn name(&self) -> &'static str {
            "name_recorder"
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// A pair placement tells each role's policy the list its candidates are
    /// cut from and each candidate's position in it: the index's prefill
    /// list with the open prefills, the pick's partner list with its open
    /// partners. A worker that closes leaves the candidates and the
    /// positions together.
    #[test]
    fn a_pair_placement_names_both_sides_with_their_positions() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:3", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let prefill = Arc::new(NameRecorder::default());
        let decode = Arc::new(NameRecorder::default());
        policies.set_prefill_policy(prefill.clone());
        policies.set_decode_policy(decode.clone());
        let pairs = pairs_of(&registry, &policies);
        let place = || {
            select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                None,
                PlacementInputs::default(),
                Stated::nothing,
                None,
            )
            .map(|_| ())
        };
        place().expect("a pair");
        // The list's first prefill and its first decode close: both open
        // sets start at position 1.
        pairs.prefill[0].set_status(WorkerStatus::NotReady);
        pairs.partners[1][0].set_status(WorkerStatus::NotReady);
        place().expect("a pair");
        assert_eq!(
            *prefill.seen.lock().unwrap(),
            [
                (WorkerRole::Prefill, Some(vec![0, 1, 2]), true),
                (WorkerRole::Prefill, Some(vec![1, 2]), true),
            ]
        );
        assert_eq!(
            *decode.seen.lock().unwrap(),
            [
                (WorkerRole::Decode, Some(vec![0, 1]), true),
                (WorkerRole::Decode, Some(vec![1]), true),
            ]
        );
    }

    /// The regular entry names the registry's own pool to its policy, so
    /// the cache-aware policy keeps the pool's one table by the list's
    /// name, under a candidate filter too while it refuses nobody. A filter
    /// that refuses a worker and a retry's tried engines hand the policy
    /// lists of their own, which nobody names: each has a table by its
    /// workers. The filter is asked once a candidate either way.
    #[test]
    fn the_regular_entry_names_its_pool_until_something_narrows_it() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::policies::{as_cache_aware, test_support::hold_prompt};

        let registry = registry_with(&[
            ("http://w1:8000", ConnectionMode::Http, RuntimeType::Vllm),
            ("http://w2:8000", ConnectionMode::Http, RuntimeType::Vllm),
            ("http://w3:8000", ConnectionMode::Http, RuntimeType::Vllm),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
        let pool = registry.get_routing_pool(MODEL, RoutingPool::HttpRegular);
        assert_eq!(pool.len(), 3);
        // The pool's first worker holds the prompt in the model's index.
        let tokens = hold_prompt(&policies, pool[0].as_ref());
        let default_policy = policies.get_default_policy();
        let cache_aware = as_cache_aware(default_policy.as_ref()).expect("cache-aware by default");
        let place = |inputs: PlacementInputs<'_>| {
            select_single(
                &registry,
                &policies,
                MODEL,
                RoutingPool::HttpRegular,
                None,
                inputs,
                Stated::nothing,
            )
            .expect("a worker")
        };
        let inputs = PlacementInputs {
            tokens: Some(&tokens),
            ..Default::default()
        };
        assert_eq!(place(inputs).url(), pool[0].url(), "the holder");
        place(inputs);
        assert_eq!(
            cache_aware.kept_tables(),
            (1, 0),
            "the pool's one table, by the list's name"
        );
        // A filter that refuses nobody (the HTTP router's ledger on a first
        // attempt) leaves the pool as it was drawn, with its name.
        let asked = AtomicUsize::new(0);
        let everyone = |_: &dyn Worker| {
            asked.fetch_add(1, Ordering::Relaxed);
            true
        };
        let picked = place(PlacementInputs {
            candidate_filter: Some(&everyone),
            ..inputs
        });
        assert_eq!(picked.url(), pool[0].url(), "the holder, under the filter");
        assert_eq!(
            cache_aware.kept_tables(),
            (1, 0),
            "a filter that refuses nobody leaves the pool its name"
        );
        assert_eq!(asked.load(Ordering::Relaxed), 3, "each candidate once");
        // A filter that refuses a worker hands the policy a list of its own:
        // the workers before the refused one and those after it that pass,
        // each asked once.
        let (second_url, holder_url) = (pool[1].url().to_string(), pool[0].url().to_string());
        let not_the_second = |worker: &dyn Worker| {
            asked.fetch_add(1, Ordering::Relaxed);
            worker.url() != second_url
        };
        let picked = place(PlacementInputs {
            candidate_filter: Some(&not_the_second),
            ..inputs
        });
        assert_eq!(
            picked.url(),
            pool[0].url(),
            "the holder stands before the refused worker and stays a candidate"
        );
        assert_eq!(
            cache_aware.kept_tables(),
            (1, 1),
            "a list a filter narrowed is nobody's"
        );
        assert_eq!(asked.load(Ordering::Relaxed), 6, "each candidate once");
        let not_the_holder = |worker: &dyn Worker| {
            asked.fetch_add(1, Ordering::Relaxed);
            worker.url() != holder_url
        };
        let picked = place(PlacementInputs {
            candidate_filter: Some(&not_the_holder),
            ..inputs
        });
        assert_ne!(picked.url(), pool[0].url(), "never the refused worker");
        assert_eq!(cache_aware.kept_tables(), (1, 2), "nor is the next one");
        assert_eq!(asked.load(Ordering::Relaxed), 9, "each candidate once");
        let tried = [pool[2].base_url().to_string()];
        place(PlacementInputs {
            tried: &tried,
            ..inputs
        });
        assert_eq!(cache_aware.kept_tables(), (1, 3), "nor is a retry's");
    }

    /// An explicit target under consistent hashing indexes the partners the
    /// policy is given, so a full partner is never dropped from under it: the
    /// targeted full worker is picked and waits at its gate as before, and a
    /// target past the full one keeps its index.
    #[test]
    fn an_explicit_target_under_consistent_hashing_keeps_its_full_decode_partner() {
        let registry = gated_pd_registry(2);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        policies.set_prefill_policy(Arc::new(RoundRobinPolicy::new()));
        policies.set_decode_policy(Arc::new(ConsistentHashingPolicy::new()));
        let full = registry.get_by_url("grpc://d:1").expect("registered");
        assert!(full.try_admit_pd(2, 2), "both rooms claimed");
        let pairs = pairs_of(&registry, &policies);
        for (index, expected) in [(0, "grpc://d:1"), (1, "grpc://d:2")] {
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-target-worker", index.to_string().parse().unwrap());
            let pair = select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                None,
                PlacementInputs {
                    headers: Some(&headers),
                    ..Default::default()
                },
                Stated::nothing,
                None,
            )
            .expect("the targeted pair is open");
            assert_eq!(pair.decode.url(), expected, "target {index}");
        }
    }

    /// The pair a routing key is placed on in `registry` under consistent
    /// hashing on both sides, with `tried` as the engines the request
    /// already tried.
    fn keyed_pair(registry: &WorkerRegistry, tried: &[String]) -> (String, String) {
        let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", "session-42".parse().unwrap());
        let pair = select_pair(
            registry,
            &policies,
            MODEL,
            &pairs_of(registry, &policies),
            None,
            None,
            PlacementInputs {
                headers: Some(&headers),
                tried,
                ..Default::default()
            },
            Stated::nothing,
            None,
        )
        .expect("a pair is open");
        (
            pair.prefill.url().to_string(),
            pair.decode.url().to_string(),
        )
    }

    /// The engine of the worker registered at `url`, as a retry lists it.
    fn engine_of(registry: &WorkerRegistry, url: &str) -> String {
        let worker = registry.get_by_url(url).expect("registered");
        worker.base_url().to_string()
    }

    /// An engine stands among the tried once however often a route notes it,
    /// in the order the engines failed: the list counts the engines tried.
    #[test]
    fn an_engine_noted_twice_stands_once_among_the_tried() {
        let mut tried = Vec::new();
        note_tried(&mut tried, "http://a:8000");
        note_tried(&mut tried, "http://b:8000");
        note_tried(&mut tried, "http://a:8000");
        assert_eq!(tried, ["http://a:8000", "http://b:8000"]);
    }

    /// A pair's retry steps aside from the engines the request already
    /// tried, a side at a time and only while that side has another open
    /// candidate. A routing key names the same pair every time; the tried
    /// prefill engine moves the prefill side alone and the tried decode
    /// engine the decode side alone; a side whose every engine was tried is
    /// placed over all of them again, on the worker the key names.
    #[test]
    fn a_pairs_retry_steps_aside_from_the_tried_engines_a_side_at_a_time() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, None),
            ("grpc://p:2", WorkerType::Prefill, None),
            ("grpc://d:1", WorkerType::Decode, None),
            ("grpc://d:2", WorkerType::Decode, None),
        ]);
        let engine = |url: &str| engine_of(&registry, url);

        let (prefill, decode) = keyed_pair(&registry, &[]);
        assert_eq!(
            keyed_pair(&registry, &[]),
            (prefill.clone(), decode.clone()),
            "with nobody tried the key names one pair"
        );

        let (moved, kept) = keyed_pair(&registry, &[engine(&prefill)]);
        assert_ne!(moved, prefill, "the retry leaves the tried prefill engine");
        assert_eq!(kept, decode, "and keeps the decode nobody tried");

        let (kept, moved) = keyed_pair(&registry, &[engine(&decode)]);
        assert_eq!(kept, prefill, "the prefill nobody tried stays");
        assert_ne!(moved, decode, "the retry leaves the tried decode engine");

        let (other_prefill, other_decode) =
            keyed_pair(&registry, &[engine(&prefill), engine(&decode)]);
        assert!(
            other_prefill != prefill && other_decode != decode,
            "a tried pair moves on both sides"
        );

        let every_prefill = [engine("grpc://p:1"), engine("grpc://p:2")];
        assert_eq!(
            keyed_pair(&registry, &every_prefill),
            (prefill.clone(), decode.clone()),
            "with every prefill tried the prefill side is placed over all of them"
        );
        let everyone = [
            engine("grpc://p:1"),
            engine("grpc://p:2"),
            engine("grpc://d:1"),
            engine("grpc://d:2"),
        ];
        assert_eq!(
            keyed_pair(&registry, &everyone),
            (prefill, decode),
            "with every engine tried the key names its pair again"
        );
    }

    /// The narrowing is a preference and refuses nobody: a tried worker that
    /// is the only one open on its side takes the retry, whether it is the
    /// only one registered or the untried one beside it is not ready.
    #[test]
    fn a_pairs_retry_goes_back_to_a_tried_worker_that_is_the_only_one_open() {
        let alone = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, None),
            ("grpc://d:1", WorkerType::Decode, None),
        ]);
        let tried = [
            engine_of(&alone, "grpc://p:1"),
            engine_of(&alone, "grpc://d:1"),
        ];
        assert_eq!(
            keyed_pair(&alone, &tried),
            ("grpc://p:1".to_string(), "grpc://d:1".to_string())
        );

        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, None),
            ("grpc://p:2", WorkerType::Prefill, None),
            ("grpc://d:1", WorkerType::Decode, None),
            ("grpc://d:2", WorkerType::Decode, None),
        ]);
        for untried in ["grpc://p:2", "grpc://d:2"] {
            let worker = registry.get_by_url(untried).expect("registered");
            worker.set_status(WorkerStatus::NotReady);
        }
        let tried = [
            engine_of(&registry, "grpc://p:1"),
            engine_of(&registry, "grpc://d:1"),
        ];
        assert_eq!(
            keyed_pair(&registry, &tried),
            ("grpc://p:1".to_string(), "grpc://d:1".to_string())
        );
    }

    /// A retry's decode side reads the rooms before it steps aside from the
    /// tried engines: a failed attempt lists both its engines whichever side
    /// failed, and a tried decode with a free room keeps the retry while the
    /// untried partner is full, where the retry would wait at a gate. With a
    /// room on each, or on neither, the retry leaves the tried decode.
    #[test]
    fn a_pairs_retry_keeps_a_tried_decode_with_a_room_while_the_untried_one_is_full() {
        let registry = gated_pd_registry(2);
        let policies = cohort_policies();
        let pairs = pairs_of(&registry, &policies);
        let tried = [engine_of(&registry, "grpc://d:1")];
        let retried_decode = || {
            let pair = select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                None,
                PlacementInputs {
                    tried: &tried,
                    ..Default::default()
                },
                Stated::nothing,
                None,
            )
            .expect("a pair is open");
            pair.decode.url().to_string()
        };
        let tried_decode = registry.get_by_url("grpc://d:1").expect("registered");
        let untried_decode = registry.get_by_url("grpc://d:2").expect("registered");

        for _ in 0..4 {
            assert_eq!(retried_decode(), "grpc://d:2", "a room on each");
        }

        assert!(untried_decode.try_admit_pd(2, 2), "both rooms claimed");
        for _ in 0..4 {
            assert_eq!(
                retried_decode(),
                "grpc://d:1",
                "the tried decode has the only room"
            );
        }

        assert!(tried_decode.try_admit_pd(2, 2), "both rooms claimed");
        for _ in 0..4 {
            assert_eq!(
                retried_decode(),
                "grpc://d:2",
                "a room on neither: the retry waits at the untried decode's gate"
            );
        }
    }

    /// An explicit target under consistent hashing holds a pair's retry to
    /// the targeted worker on the side whose policy it is, though that
    /// worker was tried: the target indexes the candidates, and a narrowed
    /// list would put another worker at its index. A side under another
    /// policy still steps aside.
    #[test]
    fn an_explicit_target_under_consistent_hashing_keeps_its_side_of_a_pair_on_retry() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, None),
            ("grpc://p:2", WorkerType::Prefill, None),
            ("grpc://d:1", WorkerType::Decode, None),
            ("grpc://d:2", WorkerType::Decode, None),
        ]);
        let place = |policies: &PolicyRegistry, index: usize, tried: &[String]| {
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-target-worker", index.to_string().parse().unwrap());
            let pair = select_pair(
                &registry,
                policies,
                MODEL,
                &pairs_of(&registry, policies),
                None,
                None,
                PlacementInputs {
                    headers: Some(&headers),
                    tried,
                    ..Default::default()
                },
                Stated::nothing,
                None,
            )
            .expect("the targeted pair is open");
            (pair.prefill.into_worker(), pair.decode.into_worker())
        };

        let both = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        for index in 0..2 {
            let (prefill, decode) = place(&both, index, &[]);
            let tried = [
                prefill.base_url().to_string(),
                decode.base_url().to_string(),
            ];
            let (again_prefill, again_decode) = place(&both, index, &tried);
            assert_eq!(
                (again_prefill.url(), again_decode.url()),
                (prefill.url(), decode.url()),
                "target {index}: the retry stays on the targeted pair"
            );
        }

        // The prefill side alone is held: the decode side, under a policy
        // that takes no target, leaves the tried engine on every retry.
        let prefill_only = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        prefill_only.set_decode_policy(Arc::new(RoundRobinPolicy::new()));
        let (prefill, decode) = place(&prefill_only, 0, &[]);
        let tried = [
            prefill.base_url().to_string(),
            decode.base_url().to_string(),
        ];
        for _ in 0..4 {
            let (again_prefill, again_decode) = place(&prefill_only, 0, &tried);
            assert_eq!(again_prefill.url(), prefill.url());
            assert_ne!(again_decode.url(), decode.url());
        }
    }

    /// A pair's ring read is the single placement's: for the policies that
    /// walk the ring alone. A pair of other policies reads none, and so
    /// fills the ring of no generation.
    #[test]
    fn a_pair_reads_the_hash_ring_for_a_policy_that_walks_it_alone() {
        // A pair is placed under `prefill` and `decode`: whether the
        // generation's ring was filled for it.
        type Policy = Arc<dyn LoadBalancingPolicy>;
        let fills_the_ring = |prefill: Policy, decode: Policy| {
            let registry = gated_pd_registry(2);
            let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
            policies.set_prefill_policy(prefill);
            policies.set_decode_policy(decode);
            let pairs = pairs_of(&registry, &policies);
            select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                None,
                PlacementInputs::default(),
                Stated::nothing,
                None,
            )
            .expect("a pair is open");
            registry.get_routing_snapshot(MODEL).hash_ring_is_filled()
        };

        let walks_none = || -> Policy { Arc::new(RoundRobinPolicy::new()) };
        let walks_the_ring = || -> Policy { Arc::new(ConsistentHashingPolicy::new()) };
        assert!(
            !fills_the_ring(walks_none(), walks_none()),
            "no policy of the pair walks the ring"
        );
        assert!(
            fills_the_ring(walks_none(), walks_the_ring()),
            "the decode policy walks the ring"
        );
        assert!(
            fills_the_ring(walks_the_ring(), walks_none()),
            "the prefill policy walks the ring"
        );
    }

    /// The load-scoring decode policies price a side by its report and
    /// their own dispatch credit, neither of which holds a request parked at
    /// the gate, and a fuller batch reports the higher aggregate rate, so a
    /// full decode side read as the cheaper pick while its queue grew. With
    /// the gate's rooms in the selection the full side is not offered.
    #[test]
    fn the_load_scoring_policies_are_not_offered_a_full_decode_window() {
        let scorers: [Arc<dyn LoadBalancingPolicy>; 2] = [
            Arc::new(LeastLoadPolicy::new()),
            Arc::new(PowerOfTwoPolicy::new()),
        ];
        for decode_policy in scorers {
            let name = decode_policy.name();
            let registry = gated_pd_registry(8);
            let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
            policies.set_prefill_policy(Arc::new(RoundRobinPolicy::new()));
            let feed = TestFeed::attached_to(|rx| decode_policy.as_ref().set_load_receiver(rx));
            policies.set_decode_policy(decode_policy);
            // d:1 runs its whole window of eight at 160 tokens/s and holds
            // every room; d:2 runs one request at 20 tokens/s.
            let mut full_report = one_rank_load(0, 0.0, 160.0);
            full_report.loads[0].num_running_reqs = 8;
            feed.publish(&HashMap::from([
                ("grpc://d:1".to_string(), full_report),
                ("grpc://d:2".to_string(), one_rank_load(0, 0.0, 20.0)),
            ]));
            let full = registry.get_by_url("grpc://d:1").expect("registered");
            assert!(full.try_admit_pd(8, 8));
            let tokens: Vec<u32> = (0..512).collect();
            let pairs = pairs_of(&registry, &policies);
            for _ in 0..20 {
                let pair = select_pair(
                    &registry,
                    &policies,
                    MODEL,
                    &pairs,
                    None,
                    None,
                    PlacementInputs {
                        tokens: Some(&tokens),
                        ..Default::default()
                    },
                    Stated::nothing,
                    None,
                )
                .expect("a pair is open");
                assert_eq!(
                    pair.decode.url(),
                    "grpc://d:2",
                    "{name} picked the full side"
                );
            }
        }
    }

    #[test]
    fn two_cohorts_of_one_prefill_and_two_decodes_use_every_decode() {
        // 1P2D beside 1P2D. Round robin over the two prefills alternates the
        // cohorts; the decode rotation must be each cohort's own, or the
        // alternation pins every cohort to one of its two decodes (reported
        // from a rollout: 120 requests, decodes 60/0 and 60/0).
        let registry = pd_registry(&[
            ("grpc://p:a", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:b", WorkerType::Prefill, Some("MooncakeConnector")),
            ("grpc://d:a1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:a2", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:b1", WorkerType::Decode, Some("MooncakeConnector")),
            ("grpc://d:b2", WorkerType::Decode, Some("MooncakeConnector")),
        ]);
        let hits = hits(&registry, &cohort_policies(), 120);
        assert_eq!(hits["grpc://p:a"], 60, "{hits:?}");
        assert_eq!(hits["grpc://p:b"], 60, "{hits:?}");
        for decode in ["grpc://d:a1", "grpc://d:a2", "grpc://d:b1", "grpc://d:b2"] {
            assert_eq!(
                hits.get(decode).copied().unwrap_or(0),
                30,
                "{decode}: {hits:?}"
            );
        }
    }

    #[test]
    fn a_two_prefill_cohort_beside_a_one_prefill_cohort_keeps_each_decode_pool_even() {
        // 2P1D beside 1P2D. Today the prefill policy sees all three prefills,
        // so the cohorts split 2:1 by prefill count (the decode pools then
        // carry 120 and 30/30 of 180); weighting cohorts by their bottleneck
        // pool is a separate change. Whatever the split, a cohort's decodes
        // must share its traffic evenly and the pools must balance.
        let registry = pd_registry(&[
            ("grpc://p:a1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:a2", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:b", WorkerType::Prefill, Some("MooncakeConnector")),
            ("grpc://d:a", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:b1", WorkerType::Decode, Some("MooncakeConnector")),
            ("grpc://d:b2", WorkerType::Decode, Some("MooncakeConnector")),
        ]);
        let hits = hits(&registry, &cohort_policies(), 180);
        let cohort_a = hits["grpc://p:a1"] + hits["grpc://p:a2"];
        let cohort_b = hits["grpc://p:b"];
        assert_eq!(cohort_a + cohort_b, 180, "{hits:?}");
        assert_eq!(hits["grpc://p:a1"], hits["grpc://p:a2"], "{hits:?}");
        assert_eq!(hits["grpc://d:a"], cohort_a, "{hits:?}");
        assert_eq!(hits["grpc://d:b1"], cohort_b / 2, "{hits:?}");
        assert_eq!(hits["grpc://d:b2"], cohort_b / 2, "{hits:?}");
    }

    #[test]
    fn a_pair_shares_its_kv_transport() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("MooncakeConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:2", WorkerType::Decode, Some("MooncakeConnector")),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);

        // The snapshot's index pairs each prefill with the decode that
        // speaks its transport, once, for every request to read.
        let pairs = pairs_of(&registry, &policies);
        assert_eq!(pairs.prefill.len(), 2);
        for (prefill, partners) in pairs.prefill.iter().zip(&pairs.partners) {
            assert_eq!(partners.len(), 1, "{}", prefill.url());
            assert_eq!(
                prefill.pd_pairing().transport(),
                partners[0].pd_pairing().transport()
            );
        }
        assert!(Arc::ptr_eq(&pairs, &pairs_of(&registry, &policies)));

        // And a placement lands on a matching pair.
        let pair = pair_from(&registry, &policies).expect("the fleet has matching pairs");
        assert_eq!(
            pair.prefill.pd_pairing().transport(),
            pair.decode.pd_pairing().transport()
        );
    }

    #[test]
    fn a_pair_on_one_known_runtime_goes_before_a_pair_with_an_unknown_one() {
        // P1 (NIXL) pairs only with D1, whose runtime probe failed; P2
        // (Mooncake) pairs with D1 and D2. On the gRPC wire a pair on one
        // known runtime goes first: while P2/D2 is open P1 is no candidate
        // and D1 no partner, and every placement lands on P2/D2.
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("MooncakeConnector")),
            ("grpc://d:2", WorkerType::Decode, Some("MooncakeConnector")),
        ]);
        registry
            .register(Arc::new(
                BasicWorkerBuilder::new("grpc://d:1")
                    .model(ModelCard::new(MODEL))
                    .worker_type(WorkerType::Decode)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Unspecified)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ))
            .expect("worker registers");
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);

        for _ in 0..4 {
            let pair = pair_from(&registry, &policies).expect("P2 and D2 pair on one runtime");
            assert_eq!(pair.prefill.url(), "grpc://p:2");
            assert_eq!(pair.decode.url(), "grpc://d:2");
            assert_eq!(pair.runtime, RuntimeType::Vllm);
        }

        // With D2 down no pair on a known runtime is open, and the pairs
        // with D1 serve: both prefills take a turn.
        registry
            .get_by_url("grpc://d:2")
            .expect("registered")
            .set_status(WorkerStatus::NotReady);
        let mut prefills: Vec<String> = (0..4)
            .map(|_| {
                let pair = pair_from(&registry, &policies).expect("D1 pairs with either prefill");
                assert_eq!(pair.decode.url(), "grpc://d:1");
                pair.prefill.url().to_string()
            })
            .collect();
        prefills.sort();
        prefills.dedup();
        assert_eq!(
            prefills,
            ["grpc://p:1", "grpc://p:2"],
            "P1 and P2 both pair with D1"
        );
    }

    /// A fleet with a complete pair on each of two runtimes: both pairs
    /// serve, under the lenient pairing mode and under off, and no pair
    /// crosses the runtimes. The selection used to hand every request to
    /// the runtime of the first open prefill.
    #[test]
    fn pairs_on_two_runtimes_both_take_requests() {
        let registry = registry_of(&[
            (
                "grpc://p:vllm",
                WorkerType::Prefill,
                ConnectionMode::Grpc,
                RuntimeType::Vllm,
            ),
            (
                "grpc://p:sglang",
                WorkerType::Prefill,
                ConnectionMode::Grpc,
                RuntimeType::Sglang,
            ),
            (
                "grpc://d:vllm",
                WorkerType::Decode,
                ConnectionMode::Grpc,
                RuntimeType::Vllm,
            ),
            (
                "grpc://d:sglang",
                WorkerType::Decode,
                ConnectionMode::Grpc,
                RuntimeType::Sglang,
            ),
        ]);
        for mode in [PdPairingMode::Lenient, PdPairingMode::Off] {
            let policies = cohort_policies().with_pd_pairing_mode(mode);
            let pairs = pairs_of(&registry, &policies);
            let mut served = BTreeMap::new();
            for _ in 0..8 {
                let pair = select_pair(
                    &registry,
                    &policies,
                    MODEL,
                    &pairs,
                    None,
                    None,
                    PlacementInputs::default(),
                    Stated::nothing,
                    None,
                )
                .expect("a pair is open");
                assert_eq!(
                    pair.decode.metadata().spec.runtime_type,
                    pair.runtime,
                    "{mode:?}: a pair is on one runtime"
                );
                *served.entry(pair.runtime.as_str()).or_insert(0) += 1;
            }
            assert_eq!(
                served,
                BTreeMap::from([("sglang", 4), ("vllm", 4)]),
                "{mode:?}: both pairs serve"
            );
        }
    }

    /// A pair of two workers whose runtimes are unknown waits behind a pair
    /// on a known runtime, wherever the pool lists it.
    #[test]
    fn a_pair_of_unknown_runtimes_waits_behind_a_pair_on_a_known_one() {
        let unknown = [
            (
                "grpc://p:unknown",
                WorkerType::Prefill,
                ConnectionMode::Grpc,
                RuntimeType::Unspecified,
            ),
            (
                "grpc://d:unknown",
                WorkerType::Decode,
                ConnectionMode::Grpc,
                RuntimeType::Unspecified,
            ),
        ];
        let known = [
            (
                "grpc://p:vllm",
                WorkerType::Prefill,
                ConnectionMode::Grpc,
                RuntimeType::Vllm,
            ),
            (
                "grpc://d:vllm",
                WorkerType::Decode,
                ConnectionMode::Grpc,
                RuntimeType::Vllm,
            ),
        ];
        // Listed before the known pair, then after it.
        for listed in [[unknown, known].concat(), [known, unknown].concat()] {
            let registry = registry_of(&listed);
            let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
            for _ in 0..4 {
                let pair = pair_from(&registry, &policies).expect("the vLLM pair is open");
                assert_eq!(pair.prefill.url(), "grpc://p:vllm");
                assert_eq!(pair.decode.url(), "grpc://d:vllm");
            }
        }
    }

    #[test]
    fn a_pair_whose_partners_are_down_does_not_shut_out_a_healthy_pair_on_another_runtime() {
        // One model served by a vLLM pair and an SGLang pair mid-migration.
        // The vLLM decode goes down: the vLLM prefill, first in pool order,
        // must not dictate the runtime, so the SGLang pair keeps serving.
        let registry = registry_of(&[
            (
                "grpc://p:vllm",
                WorkerType::Prefill,
                ConnectionMode::Grpc,
                RuntimeType::Vllm,
            ),
            (
                "grpc://p:sglang",
                WorkerType::Prefill,
                ConnectionMode::Grpc,
                RuntimeType::Sglang,
            ),
            (
                "grpc://d:vllm",
                WorkerType::Decode,
                ConnectionMode::Grpc,
                RuntimeType::Vllm,
            ),
            (
                "grpc://d:sglang",
                WorkerType::Decode,
                ConnectionMode::Grpc,
                RuntimeType::Sglang,
            ),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let vllm_decode = registry
            .get_all()
            .into_iter()
            .find(|w| w.url() == "grpc://d:vllm")
            .expect("registered");
        vllm_decode.set_status(WorkerStatus::NotReady);

        for _ in 0..3 {
            let pair = pair_from(&registry, &policies).expect("the SGLang pair is healthy");
            assert_eq!(pair.prefill.url(), "grpc://p:sglang");
            assert_eq!(pair.decode.url(), "grpc://d:sglang");
            assert_eq!(pair.runtime, RuntimeType::Sglang);
        }
    }

    #[test]
    fn a_fleet_without_a_shared_transport_names_both_roles() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("MooncakeConnector")),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);

        let failure = pair_from(&registry, &policies)
            .err()
            .expect("no pair shares a transport");
        assert_eq!(failure.role, WorkerRole::Decode);
        match failure.verdict {
            PlacementFailure::NoCompatiblePair {
                prefill,
                decode,
                mismatches,
            } => {
                assert_eq!(prefill, ["vllm/nixl/?"]);
                assert_eq!(decode, ["vllm/mooncake/?"]);
                assert_eq!(mismatches, ["transport"]);
            }
            _ => panic!("expected NoCompatiblePair"),
        }

        // `off` restores pre-pairing placement for the same fleet.
        let off =
            PolicyRegistry::new(PolicyConfig::RoundRobin).with_pd_pairing_mode(PdPairingMode::Off);
        assert!(pair_from(&registry, &off).is_ok());
    }

    /// A fleet with no pair on one runtime is refused by name under pairing
    /// off, in the words the lenient mode refuses it with, and the
    /// least-loaded default has no pair to steer to either once the prefill
    /// is over the thresholds.
    #[test]
    fn pairing_off_refuses_a_fleet_with_no_shared_runtime_by_name() {
        let registry = registry_of(&[
            (
                "grpc://p:1",
                WorkerType::Prefill,
                ConnectionMode::Grpc,
                RuntimeType::Vllm,
            ),
            (
                "grpc://d:1",
                WorkerType::Decode,
                ConnectionMode::Grpc,
                RuntimeType::Sglang,
            ),
        ]);
        let off =
            PolicyRegistry::new(PolicyConfig::RoundRobin).with_pd_pairing_mode(PdPairingMode::Off);
        let lenient = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let refused = |policies: &PolicyRegistry, path: &str| {
            let failure = pair_from(&registry, policies)
                .err()
                .unwrap_or_else(|| panic!("{path}: no pair shares a runtime"));
            assert_eq!(failure.role, WorkerRole::Decode, "{path}");
            match failure.verdict {
                PlacementFailure::NoCompatiblePair {
                    prefill,
                    decode,
                    mismatches,
                } => {
                    assert_eq!(prefill, ["vllm/?/?"], "{path}");
                    assert_eq!(decode, ["sglang/?/?"], "{path}");
                    assert_eq!(mismatches, ["runtime"], "{path}");
                }
                _ => panic!("{path}: expected NoCompatiblePair"),
            }
        };
        refused(&lenient, "lenient");
        refused(&off, "off, the open path");

        let prefill = registry.get_by_url("grpc://p:1").expect("registered");
        registry.set_worker_overloaded(&prefill, true);
        refused(&off, "off, the prefill over the thresholds");
    }

    /// The HTTP wire forwards one body to both sides, so no pair on it has
    /// to share a runtime: with pairing off a prefill pairs with a decode of
    /// another runtime, and keeps its turn. The selection reads the wire's
    /// fact from the index.
    #[test]
    fn the_http_wire_does_not_narrow_its_pairs_to_one_runtime() {
        let registry = registry_of(&[
            (
                "http://p:vllm",
                WorkerType::Prefill,
                ConnectionMode::Http,
                RuntimeType::Vllm,
            ),
            (
                "http://p:sglang",
                WorkerType::Prefill,
                ConnectionMode::Http,
                RuntimeType::Sglang,
            ),
            (
                "http://d:vllm",
                WorkerType::Decode,
                ConnectionMode::Http,
                RuntimeType::Vllm,
            ),
        ]);
        let policies = cohort_policies().with_pd_pairing_mode(PdPairingMode::Off);
        let pairs = registry
            .get_routing_snapshot(MODEL)
            .pd_pairs(PdWire::Http, policies.pd_pairing_mode());
        let mut prefills: Vec<String> = (0..4)
            .map(|_| {
                select_pair(
                    &registry,
                    &policies,
                    MODEL,
                    &pairs,
                    None,
                    None,
                    PlacementInputs::default(),
                    Stated::nothing,
                    None,
                )
                .map(|pair| pair.prefill.url().to_string())
                .unwrap_or_default()
            })
            .collect();
        prefills.sort();
        prefills.dedup();
        assert_eq!(
            prefills,
            ["http://p:sglang", "http://p:vllm"],
            "both prefills take a turn"
        );
    }

    /// With pairing off a prefill of a runtime-specific wire is still listed
    /// only the decodes of its runtime, and every placement reads that list:
    /// the open path, and the least-loaded default once the prefill is over
    /// the thresholds, though the decode on the other runtime is the idle
    /// one. With its one partner not ready the request has no pair on
    /// either path; the other runtime's decode is never handed out. Every
    /// ordered pair of the wire's runtimes is a row.
    #[test]
    fn pairing_off_never_pairs_two_known_runtimes_on_either_path() {
        let runtimes = [
            RuntimeType::Vllm,
            RuntimeType::Sglang,
            RuntimeType::TokenSpeed,
            RuntimeType::Trtllm,
            RuntimeType::Mlx,
        ];
        for own in runtimes {
            for other in runtimes.into_iter().filter(|other| *other != own) {
                let registry = registry_of(&[
                    (
                        "grpc://p:own",
                        WorkerType::Prefill,
                        ConnectionMode::Grpc,
                        own,
                    ),
                    (
                        "grpc://d:own",
                        WorkerType::Decode,
                        ConnectionMode::Grpc,
                        own,
                    ),
                    (
                        "grpc://d:other",
                        WorkerType::Decode,
                        ConnectionMode::Grpc,
                        other,
                    ),
                ]);
                let off = PolicyRegistry::new(PolicyConfig::RoundRobin)
                    .with_pd_pairing_mode(PdPairingMode::Off);
                let decode_of = |path: &str| {
                    let pair = pair_from(&registry, &off)
                        .unwrap_or_else(|_| panic!("{path} pairs ({own:?}, {other:?})"));
                    assert_eq!(pair.runtime, own, "{path} ({own:?}, {other:?})");
                    pair.decode.url().to_string()
                };
                for _ in 0..4 {
                    assert_eq!(decode_of("the open path"), "grpc://d:own");
                }

                let prefill = registry.get_by_url("grpc://p:own").expect("registered");
                registry.set_worker_overloaded(&prefill, true);
                let partner = registry.get_by_url("grpc://d:own").expect("registered");
                for _ in 0..10 {
                    partner.increment_load();
                }
                for _ in 0..4 {
                    assert_eq!(decode_of("the default"), "grpc://d:own");
                }

                partner.set_status(WorkerStatus::NotReady);
                assert!(
                    pair_from(&registry, &off).is_err(),
                    "the default has no pair ({own:?}, {other:?})"
                );
                registry.set_worker_overloaded(&prefill, false);
                assert!(
                    pair_from(&registry, &off).is_err(),
                    "the open path has no pair ({own:?}, {other:?})"
                );
            }
        }
    }

    /// A pair over a pool whose only decode is not ready is the decode
    /// role's unavailability.
    #[test]
    fn a_pair_whose_only_decode_is_not_ready_is_the_decode_roles_unavailability() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let decode = registry.get_by_url("grpc://d:1").expect("registered");
        decode.set_status(WorkerStatus::NotReady);
        let failure = pair_from(&registry, &cohort_policies())
            .err()
            .expect("no partner is open");
        assert_eq!(failure.role, WorkerRole::Decode);
        assert!(matches!(failure.verdict, PlacementFailure::Unavailable));
    }

    #[test]
    fn an_unknown_transport_pairs_leniently_and_fails_strictly() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, None),
        ]);

        let lenient = PolicyRegistry::new(PolicyConfig::RoundRobin);
        assert!(pair_from(&registry, &lenient).is_ok());

        let strict = PolicyRegistry::new(PolicyConfig::RoundRobin)
            .with_pd_pairing_mode(PdPairingMode::Strict);
        let failure = pair_from(&registry, &strict)
            .err()
            .expect("strict mode refuses an unknown transport");
        assert!(matches!(
            failure.verdict,
            PlacementFailure::NoCompatiblePair { .. }
        ));
    }

    /// Beside the default settings, whose pairing mode is lenient, the
    /// registry of a gateway that runs a supplied document reads its pair
    /// index by that document's pairing. Under a document that says
    /// `strict`, the pair of an unknown transport, which the lenient rule
    /// forms, is not formed.
    #[test]
    fn a_supplied_documents_strict_pairing_forms_no_pair_of_an_unknown_transport() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, None),
        ]);
        let can_pair = |pairing: smg_grand_central::document::Pairing| {
            let mut document =
                PolicySpec::pair_presets("round_robin", "round_robin").expect("paired presets");
            document.plans.pd_pair.pairing = pairing;
            let settings = crate::config::RouterConfig {
                mode: crate::config::RoutingMode::PrefillDecode {
                    prefill_urls: Vec::new(),
                    decode_urls: Vec::new(),
                    prefill_policy: None,
                    decode_policy: None,
                },
                grand_central: true,
                policy_spec: Some(document),
                ..Default::default()
            };
            pairs_of(&registry, &PolicyRegistry::of_config(&settings)).can_pair()
        };
        assert!(can_pair(smg_grand_central::document::Pairing::Lenient));
        assert!(!can_pair(smg_grand_central::document::Pairing::Strict));
    }

    fn registry_with(workers: &[(&str, ConnectionMode, RuntimeType)]) -> WorkerRegistry {
        let typed: Vec<_> = workers
            .iter()
            .map(|(url, connection, runtime)| (*url, WorkerType::Regular, *connection, *runtime))
            .collect();
        registry_of(&typed)
    }

    fn registry_of(workers: &[(&str, WorkerType, ConnectionMode, RuntimeType)]) -> WorkerRegistry {
        let registry = WorkerRegistry::new();
        for (url, worker_type, connection, runtime) in workers {
            registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(*url)
                        .model(ModelCard::new(MODEL))
                        .worker_type(*worker_type)
                        .connection_mode(*connection)
                        .runtime_type(*runtime)
                        .health_config(HealthCheckConfig {
                            disable_health_check: true,
                            ..Default::default()
                        })
                        .build(),
                ))
                .expect("worker registers");
        }
        registry
    }

    fn urls(candidates: &Candidates) -> Vec<String> {
        let mut urls: Vec<String> = candidates
            .as_slice()
            .iter()
            .map(|w| w.url().to_string())
            .collect();
        urls.sort();
        urls
    }

    #[test]
    fn each_pool_sees_only_its_own_transport() {
        let registry = registry_with(&[
            ("http://h:1", ConnectionMode::Http, RuntimeType::Sglang),
            ("grpc://g:1", ConnectionMode::Grpc, RuntimeType::Sglang),
            ("zmq://z:1", ConnectionMode::Zmq, RuntimeType::Vllm),
        ]);

        assert_eq!(
            urls(&candidates(
                &registry,
                MODEL,
                RoutingPool::HttpRegular,
                None
            )),
            ["http://h:1"]
        );
        // The gRPC pipeline serves both gRPC and direct-ZMQ workers.
        assert_eq!(
            urls(&candidates(
                &registry,
                MODEL,
                RoutingPool::GrpcPipelineRegular,
                None
            )),
            ["grpc://g:1", "zmq://z:1"]
        );
    }

    #[test]
    fn a_pinned_wire_narrows_to_its_runtime_and_transport() {
        let registry = registry_with(&[
            ("grpc://g:1", ConnectionMode::Grpc, RuntimeType::Sglang),
            ("grpc://g:2", ConnectionMode::Grpc, RuntimeType::Vllm),
            ("zmq://z:1", ConnectionMode::Zmq, RuntimeType::Vllm),
        ]);
        let wire = Some(WireConstraint {
            runtime: RuntimeType::Vllm,
            connection: ConnectionMode::Grpc,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
        });

        assert_eq!(
            urls(&candidates(
                &registry,
                MODEL,
                RoutingPool::GrpcPipelineRegular,
                wire
            )),
            ["grpc://g:2"]
        );
    }

    #[test]
    fn a_pair_shares_the_first_prefill_runtime_and_names_a_missing_role() {
        let registry = registry_of(&[
            (
                "grpc://p:1",
                WorkerType::Prefill,
                ConnectionMode::Grpc,
                RuntimeType::Sglang,
            ),
            (
                "grpc://p:2",
                WorkerType::Prefill,
                ConnectionMode::Grpc,
                RuntimeType::Vllm,
            ),
            (
                "grpc://d:1",
                WorkerType::Decode,
                ConnectionMode::Grpc,
                RuntimeType::Vllm,
            ),
            (
                "grpc://d:2",
                WorkerType::Decode,
                ConnectionMode::Grpc,
                RuntimeType::Sglang,
            ),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);

        let pair = pair_from(&registry, &policies).expect("a pair exists under either runtime");
        assert_eq!(pair.prefill.metadata().spec.runtime_type, pair.runtime);
        assert_eq!(pair.decode.metadata().spec.runtime_type, pair.runtime);

        // A model with no decode worker at all names the role.
        let only_prefill = registry_of(&[(
            "grpc://p:1",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
            RuntimeType::Sglang,
        )]);
        let failure = pair_from(&only_prefill, &policies)
            .err()
            .expect("no decode worker exists");
        assert_eq!(failure.role, WorkerRole::Decode);
        assert!(matches!(failure.verdict, PlacementFailure::NoCandidates));
    }

    #[test]
    fn a_pinned_pair_keeps_the_retained_runtime_and_transport() {
        // Same runtime on both pools, but the only decode worker speaks ZMQ.
        let registry = registry_of(&[
            (
                "grpc://p:1",
                WorkerType::Prefill,
                ConnectionMode::Grpc,
                RuntimeType::Sglang,
            ),
            (
                "zmq://d:1",
                WorkerType::Decode,
                ConnectionMode::Zmq,
                RuntimeType::Sglang,
            ),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let by_type = |worker_type: WorkerType| -> Vec<Arc<dyn Worker>> {
            registry
                .get_all()
                .into_iter()
                .filter(|w| *w.worker_type() == worker_type)
                .collect()
        };
        // Built from raw pools, as a caller with its own candidate lists would.
        let pairs = PdPairIndex::build(
            by_type(WorkerType::Prefill).into(),
            by_type(WorkerType::Decode).into(),
            PdWire::Http,
            policies.pd_pairing_mode(),
        );

        // Unpinned, the ZMQ decode worker is a candidate like any other.
        assert!(select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing,
            None,
        )
        .is_ok());

        // A retry that retained a gRPC plan must not land on it.
        let failure = select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            Some(WireConstraint {
                runtime: RuntimeType::Sglang,
                connection: ConnectionMode::Grpc,
                requires_media_refs: false,
                pipeline: PipelinePin::Any,
                hints: false,
            }),
            None,
            PlacementInputs::default(),
            Stated::nothing,
            None,
        )
        .err()
        .expect("the retained transport has no decode worker");
        assert_eq!(failure.role, WorkerRole::Decode);
        assert!(matches!(failure.verdict, PlacementFailure::Unavailable));
    }

    /// A caller's filter narrows the veto fallback and the verdict too: a
    /// decode pool whose only admitted worker is over the thresholds is
    /// steered to it by default and shed under `--worker-overload-shed`,
    /// instead of being refused as unavailable because a worker the request
    /// may not use is idle.
    #[test]
    fn a_filtered_decode_pool_is_judged_over_the_workers_the_request_may_use() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let d1 = registry.get_by_url("grpc://d:1").expect("registered");
        let not_d2 = |w: &dyn Worker| w.url() != "grpc://d:2";
        let inputs = PlacementInputs {
            candidate_filter: Some(&not_d2),
            ..Default::default()
        };
        let place = |inputs: PlacementInputs<'_>| {
            select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs_of(&registry, &policies),
                None,
                None,
                inputs,
                Stated::nothing,
                None,
            )
        };

        let pair = place(inputs).expect("the admitted decode worker is open");
        assert_eq!(pair.decode.url(), "grpc://d:1");

        registry.set_worker_overloaded(&d1, true);
        let pair = place(inputs).expect("the only admitted decode worker is vetoed: steered");
        assert_eq!(pair.decode.url(), "grpc://d:1");
        let pair = place(PlacementInputs::default())
            .expect("the idle worker takes a request without the filter");
        assert_eq!(pair.decode.url(), "grpc://d:2");

        registry.set_overload_shed(true);
        let failure = place(inputs)
            .err()
            .expect("under shedding the admitted pool is all-overloaded");
        assert_eq!(failure.role, WorkerRole::Decode);
        assert!(
            matches!(failure.verdict, PlacementFailure::AllOverloaded(_)),
            "{:?}",
            failure.verdict
        );
        let pair = place(PlacementInputs::default())
            .expect("the idle worker still takes a request without the filter");
        assert_eq!(pair.decode.url(), "grpc://d:2");
    }

    /// The prefill pool's mirror of the case above.
    #[test]
    fn a_filtered_prefill_pool_is_judged_over_the_workers_the_request_may_use() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let p1 = registry.get_by_url("grpc://p:1").expect("registered");
        let not_p2 = |w: &dyn Worker| w.url() != "grpc://p:2";
        let inputs = PlacementInputs {
            candidate_filter: Some(&not_p2),
            ..Default::default()
        };
        let place = |inputs: PlacementInputs<'_>| {
            select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs_of(&registry, &policies),
                None,
                None,
                inputs,
                Stated::nothing,
                None,
            )
        };

        registry.set_worker_overloaded(&p1, true);
        let pair = place(inputs).expect("the only admitted prefill worker is vetoed: steered");
        assert_eq!(pair.prefill.url(), "grpc://p:1");
        let pair = place(PlacementInputs::default())
            .expect("the idle prefill worker takes a request without the filter");
        assert_eq!(pair.prefill.url(), "grpc://p:2");

        registry.set_overload_shed(true);
        let failure = place(inputs)
            .err()
            .expect("under shedding the admitted pool is all-overloaded");
        assert_eq!(failure.role, WorkerRole::Prefill);
        assert!(
            matches!(failure.verdict, PlacementFailure::AllOverloaded(_)),
            "{:?}",
            failure.verdict
        );
    }

    /// A retry whose pinned wire no prefill worker is on keeps the pool's own
    /// verdict (unavailable: nothing the retry can use), whatever the filter
    /// would keep of the other wire's workers: an overloaded worker the retry
    /// cannot use is no reason to shed.
    #[test]
    fn a_pool_with_no_worker_on_the_pinned_wire_keeps_its_verdict_under_a_filter() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let p1 = registry.get_by_url("grpc://p:1").expect("registered");
        registry.set_worker_overloaded(&p1, true);
        registry.set_overload_shed(true);
        // The retry's plan was built for a runtime none of the workers run.
        let other_wire = Some(WireConstraint {
            runtime: RuntimeType::Sglang,
            connection: ConnectionMode::Grpc,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
        });
        let only_p1 = |w: &dyn Worker| w.url() == "grpc://p:1";
        let failure = select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs_of(&registry, &policies),
            other_wire,
            None,
            PlacementInputs {
                candidate_filter: Some(&only_p1),
                ..Default::default()
            },
            Stated::nothing,
            None,
        )
        .err()
        .expect("no worker on the wire: the pair fails");
        assert_eq!(failure.role, WorkerRole::Prefill);
        assert!(
            matches!(failure.verdict, PlacementFailure::Unavailable),
            "the verdict is the pool's own, not a shed over the other wire's overloaded worker: {:?}",
            failure.verdict
        );
    }

    /// The single-worker placement already judges its fallback over the
    /// candidates the filter admits: the only admitted worker, vetoed, is
    /// taken by default.
    #[test]
    fn a_filtered_single_placement_steers_to_its_only_admitted_worker() {
        let registry = registry_with(&[
            ("http://h:1", ConnectionMode::Http, RuntimeType::Sglang),
            ("http://h:2", ConnectionMode::Http, RuntimeType::Sglang),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let h1 = registry.get_by_url("http://h:1").expect("registered");
        registry.set_worker_overloaded(&h1, true);
        let only_h1 = |w: &dyn Worker| w.url() == "http://h:1";
        let selected = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs {
                candidate_filter: Some(&only_h1),
                ..Default::default()
            },
            Stated::nothing,
        )
        .expect("steered to the admitted worker");
        assert_eq!(selected.url(), "http://h:1");
    }

    /// A worker whose overload veto lifts right after selection has read its
    /// routing state a set number of times, as a load record that lands
    /// between the pass's read and the veto fallback's read does. Everything
    /// else is the real worker's.
    #[derive(Debug)]
    struct VetoLiftsAfterARead {
        worker: BasicWorker,
        /// The reads left before the veto lifts.
        reads_left: Mutex<usize>,
    }

    impl VetoLiftsAfterARead {
        /// A ready worker under the overload veto, which lifts behind the
        /// first read.
        fn vetoed(url: &str) -> Arc<dyn Worker> {
            let worker = BasicWorkerBuilder::new(url)
                .model(ModelCard::new(MODEL))
                .worker_type(WorkerType::Regular)
                .build();
            Self::under_veto(worker, 1)
        }

        /// `worker`, ready and under the overload veto, which lifts behind
        /// its `reads`-th read.
        fn under_veto(worker: BasicWorker, reads: usize) -> Arc<dyn Worker> {
            worker.set_status(WorkerStatus::Ready);
            worker.set_overloaded(true);
            Arc::new(Self {
                worker,
                reads_left: Mutex::new(reads),
            })
        }

        /// What `read` sees of the worker; the veto lifts behind the last
        /// read it has left.
        fn read<T>(&self, read: impl FnOnce(&BasicWorker) -> T) -> T {
            let seen = read(&self.worker);
            let mut left = self
                .reads_left
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if *left == 1 {
                self.worker.set_overloaded(false);
            }
            *left = left.saturating_sub(1);
            seen
        }
    }

    #[async_trait::async_trait]
    impl Worker for VetoLiftsAfterARead {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn url(&self) -> &str {
            self.worker.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.worker.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.worker.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.worker.connection_mode()
        }
        fn status(&self) -> WorkerStatus {
            self.worker.status()
        }
        fn set_status(&self, status: WorkerStatus) {
            self.worker.set_status(status);
        }
        fn load(&self) -> usize {
            self.worker.load()
        }
        fn increment_load(&self) {
            self.worker.increment_load();
        }
        fn decrement_load(&self) {
            self.worker.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.worker.routing_key_load()
        }
        fn routing_key_inflight(&self, routing_key: &str) -> usize {
            self.worker.routing_key_inflight(routing_key)
        }
        fn increment_routing_key_load(&self, routing_key: &str) {
            self.worker.increment_routing_key_load(routing_key);
        }
        fn decrement_routing_key_load(&self, routing_key: &str) {
            self.worker.decrement_routing_key_load(routing_key);
        }
        fn processed_requests(&self) -> usize {
            self.worker.processed_requests()
        }
        fn increment_processed(&self) {
            self.worker.increment_processed();
        }
        fn metadata(&self) -> &WorkerMetadata {
            self.worker.metadata()
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.worker.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.worker.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.worker.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.worker.resilience()
        }
        fn http_client(&self) -> &reqwest::Client {
            self.worker.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
            self.worker.http_client_handle_if_initialized()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.worker.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.worker.engine_connection().await
        }
        fn is_available(&self) -> bool {
            self.read(|worker| worker.is_available())
        }
        fn routing_state(&self) -> RoutingState {
            self.read(|worker| worker.routing_state())
        }
        fn is_overloaded(&self) -> bool {
            self.read(|worker| worker.is_overloaded())
        }
        fn stall_reason(&self) -> Option<StallReason> {
            self.worker.stall_reason()
        }
    }

    /// An overload veto that lifts between the pass's read and the veto
    /// fallback's read is no refusal. The pass saw its only worker vetoed,
    /// the fallback then finds a pool that is not all vetoed, and one more
    /// pass takes the worker that came free. Two rows: a policy that filters
    /// availability itself, as the default policy does, and a policy the
    /// placement filters the candidates for.
    #[test]
    fn a_veto_that_lifts_between_the_two_reads_is_no_refusal() {
        let registry = WorkerRegistry::new();
        let mut refused = Vec::new();
        for config in [PolicyConfig::RoundRobin, PolicyConfig::ConsistentHashing] {
            let policies = PolicyRegistry::new(config);
            // One pass alone must find nobody available: were the veto to
            // lift before the pass's own read, the test would pass without
            // the gap between that read and the fallback's.
            let alone = [VetoLiftsAfterARead::vetoed("http://w:1")];
            assert_eq!(
                select_pass(
                    &registry,
                    &policies,
                    MODEL,
                    &alone,
                    None,
                    PlacementInputs::default()
                )
                .err(),
                Some(Miss::NobodyAvailable),
                "one pass alone, under {}",
                policies.get_policy_or_default(MODEL).name()
            );
            let candidates = [VetoLiftsAfterARead::vetoed("http://w:1")];
            let selected = select_among(
                &registry,
                &policies,
                MODEL,
                &candidates,
                None,
                PlacementInputs::default(),
            );
            if selected.is_none() {
                refused.push(policies.get_policy_or_default(MODEL).name());
            }
        }
        assert!(
            refused.is_empty(),
            "refused while its only worker was available, under: {refused:?}"
        );
    }

    /// The pair placement has the same two reads, the pass's and the veto
    /// default's, and a veto that lifts between them is no refusal there
    /// either. Two rows, the prefill side and the decode side: a pool of one
    /// worker under the veto beside a free partner. The pairs are on the
    /// HTTP wire, where the veto lifts behind the worker's third read: two
    /// reads judge its pool's lift, the third is the pass's availability
    /// read. The fourth sees the veto gone: the default's read of the pool
    /// on the prefill side, the vetoed-alone read of the same eligibility
    /// test on the decode side, whose pool the first two reads had lifted.
    #[test]
    fn a_pair_veto_that_lifts_between_the_two_reads_is_no_refusal() {
        let registry = WorkerRegistry::new();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let mut refused = Vec::new();
        for vetoed in [WorkerType::Prefill, WorkerType::Decode] {
            // A fresh pair for every selection: the veto lifts once.
            let pair = || {
                let side = |role: WorkerType, url: &str| -> Arc<[Arc<dyn Worker>]> {
                    let worker = pd_worker(url, role, Some("NixlConnector"));
                    if role == vetoed {
                        Arc::from([VetoLiftsAfterARead::under_veto(worker, 3)])
                    } else {
                        worker.set_status(WorkerStatus::Ready);
                        Arc::from([Arc::new(worker) as Arc<dyn Worker>])
                    }
                };
                PdPairIndex::build(
                    side(WorkerType::Prefill, "grpc://p:1"),
                    side(WorkerType::Decode, "grpc://d:1"),
                    PdWire::Http,
                    policies.pd_pairing_mode(),
                )
            };
            // One pass alone must find nobody open on that side: were the
            // veto to lift before the pass's last read of the worker, the
            // test would pass without the gap between that read and the
            // default's.
            assert!(
                matches!(
                    pair_pass(
                        &registry,
                        &policies,
                        MODEL,
                        &pair(),
                        None,
                        None,
                        &PlacementInputs::default(),
                    ),
                    Err(PairMiss::NobodyOpen(_))
                ),
                "one pass alone, the {vetoed:?} side"
            );
            let placed = select_pair(
                &registry,
                &policies,
                MODEL,
                &pair(),
                None,
                None,
                PlacementInputs::default(),
                Stated::nothing,
                None,
            );
            if placed.is_err() {
                refused.push(vetoed);
            }
        }
        assert!(
            refused.is_empty(),
            "refused while the side's only worker was available: {refused:?}"
        );
    }

    /// Building an overload-shed verdict records the shed, so that verdict
    /// must stand even if the load flag clears immediately afterwards. Both
    /// sides cover the gap between the verdict's read and the retry check.
    #[test]
    fn an_overload_shed_is_final_for_pair_placement() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let mut served = Vec::new();
        metrics::with_local_recorder(&recorder, || {
            for vetoed in [WorkerType::Prefill, WorkerType::Decode] {
                let side = |role: WorkerType, url: &str| -> Arc<[Arc<dyn Worker>]> {
                    let worker = pd_worker(url, role, Some("NixlConnector"));
                    if role == vetoed {
                        // The pass and fallback see the veto. It clears just
                        // after failure classification records the shed.
                        Arc::from([VetoLiftsAfterARead::under_veto(worker, 4)])
                    } else {
                        worker.set_status(WorkerStatus::Ready);
                        Arc::from([Arc::new(worker) as Arc<dyn Worker>])
                    }
                };
                let pairs = PdPairIndex::build(
                    side(WorkerType::Prefill, "grpc://p:1"),
                    side(WorkerType::Decode, "grpc://d:1"),
                    PdWire::Http,
                    policies.pd_pairing_mode(),
                );
                match select_pair(
                    &registry,
                    &policies,
                    MODEL,
                    &pairs,
                    None,
                    None,
                    PlacementInputs::default(),
                    Stated::nothing,
                    None,
                ) {
                    Err(failure)
                        if matches!(failure.verdict, PlacementFailure::AllOverloaded(_)) => {}
                    Err(failure) => panic!("unexpected failure: {failure:?}"),
                    Ok(_) => served.push(vetoed),
                }
                let vetoed_worker = if vetoed == WorkerType::Prefill {
                    &pairs.prefill[0]
                } else {
                    &pairs.decode_pool[0]
                };
                assert!(
                    !vetoed_worker.is_overloaded(),
                    "the veto lifted inside the placement, the {vetoed:?} side"
                );
            }
        });
        assert!(
            served.is_empty(),
            "served after recording a shed: {served:?}"
        );
        assert!(
            handle.render().lines().any(|line| {
                line.starts_with("smg_worker_overload_shed_total{")
                    && line.contains("stage=\"selection\"")
                    && line.ends_with(" 2")
            }),
            "each refused request is counted once:\n{}",
            handle.render()
        );
    }

    #[test]
    fn selection_and_failure_read_the_same_pool() {
        let registry = registry_with(&[("http://h:1", ConnectionMode::Http, RuntimeType::Sglang)]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);

        let selected = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        )
        .expect("the HTTP worker is selectable from its own pool");
        assert_eq!(selected.url(), "http://h:1");

        // The gRPC pool holds nothing for this model, so selection fails and
        // the verdict says why.
        assert!(select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        )
        .is_err());
        assert!(matches!(
            single_failure(
                &registry,
                MODEL,
                RoutingPool::GrpcPipelineRegular,
                None,
                SingleMiss::UNSAID
            ),
            PlacementFailure::NoCandidates
        ));
    }

    fn cache_aware_policy() -> PolicyConfig {
        PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096)
    }

    fn http_registry(urls: &[&str]) -> WorkerRegistry {
        let typed: Vec<_> = urls
            .iter()
            .map(|url| (*url, ConnectionMode::Http, RuntimeType::Sglang))
            .collect();
        registry_with(&typed)
    }

    fn pick(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        inputs: PlacementInputs<'_>,
    ) -> Arc<dyn Worker> {
        answered(registry, policies, inputs).into_worker()
    }

    /// [`pick`] as the placement answers it: the worker with what its load
    /// guard takes from the answer.
    fn answered(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        inputs: PlacementInputs<'_>,
    ) -> Placed {
        select_single(
            registry,
            policies,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            inputs,
            Stated::nothing,
        )
        .expect("a worker is selectable")
    }

    /// A routing key pins consistent hashing to one worker; once that worker
    /// was tried, the retry falls through to the next node on the ring, and
    /// a pool with nothing untried left is used whole.
    #[test]
    fn a_retry_under_consistent_hashing_falls_through_to_the_next_ring_node() {
        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
        let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", "session-7".parse().unwrap());
        let inputs = PlacementInputs {
            headers: Some(&headers),
            ..Default::default()
        };

        let owner = pick(&registry, &policies, inputs);
        assert_eq!(
            pick(&registry, &policies, inputs).url(),
            owner.url(),
            "the key re-selects its owner deterministically"
        );

        let tried = vec![owner.base_url().to_string()];
        let moved = pick(
            &registry,
            &policies,
            PlacementInputs {
                tried: &tried,
                ..inputs
            },
        );
        assert_ne!(
            moved.url(),
            owner.url(),
            "the retry leaves the tried worker"
        );
        assert_eq!(
            pick(
                &registry,
                &policies,
                PlacementInputs {
                    tried: &tried,
                    ..inputs
                },
            )
            .url(),
            moved.url(),
            "the fall-through is deterministic too"
        );

        let all: Vec<String> = ["http://h:1", "http://h:2", "http://h:3"]
            .iter()
            .map(|url| (*url).to_string())
            .collect();
        assert_eq!(
            pick(
                &registry,
                &policies,
                PlacementInputs {
                    tried: &all,
                    ..inputs
                },
            )
            .url(),
            owner.url(),
            "with every worker tried the pool is used whole again"
        );
    }

    /// A policy that places by the model's hash ring is handed it. Under
    /// each of the two a keyed request lands where the policy itself puts it
    /// with the registry's ring in hand, and some key lands elsewhere
    /// without the ring (consistent hashing then counts the key over the
    /// list, prefix hash takes the least loaded worker): a placement that
    /// withheld the ring would move that key.
    #[test]
    fn a_policy_that_reads_the_hash_ring_is_handed_it() {
        let urls: Vec<String> = (1..=8).map(|n| format!("http://h:{n}")).collect();
        let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
        let registry = http_registry(&urls);
        let ring = PolicyRegistry::new(PolicyConfig::ConsistentHashing)
            .hash_ring(&registry, MODEL)
            .expect("the model's ring");
        let pool = candidates(&registry, MODEL, RoutingPool::HttpRegular, None);
        let pool = pool.as_slice();
        let prefix_hash = PolicyConfig::PrefixHash {
            prefix_token_count: 256,
            load_factor: 1.25,
            balance_abs_threshold: 10,
            cache_boundaries: Vec::new(),
        };
        for config in [PolicyConfig::ConsistentHashing, prefix_hash] {
            let policies = PolicyRegistry::new(config);
            let policy = policies.get_policy_or_default(MODEL);
            let mut moved_without_the_ring = 0;
            for session in 0..32 {
                let mut headers = HeaderMap::new();
                headers.insert(
                    "x-smg-routing-key",
                    format!("session-{session}").parse().unwrap(),
                );
                let own_pick = |hash_ring: Option<Arc<HashRing>>| {
                    let info = SelectWorkerInfo {
                        headers: Some(&headers),
                        routing_key: policies.sticky_header_key(Some(&headers)),
                        hash_ring,
                        ..Default::default()
                    };
                    policy
                        .select_worker(pool, &info)
                        .map(|idx| pool[idx].url().to_string())
                };
                let with_the_ring = own_pick(Some(Arc::clone(&ring)));
                let placed = pick(
                    &registry,
                    &policies,
                    PlacementInputs {
                        headers: Some(&headers),
                        ..Default::default()
                    },
                );
                assert_eq!(
                    Some(placed.url().to_string()),
                    with_the_ring,
                    "{} places session {session} by the ring",
                    policy.name()
                );
                moved_without_the_ring += usize::from(own_pick(None) != with_the_ring);
            }
            assert!(
                moved_without_the_ring > 0,
                "{}: no key of the 32 tells a withheld ring",
                policy.name()
            );
        }
    }

    /// Cache-aware routing pins a prompt to the worker holding its prefix;
    /// a retry moves to the next-best worker and comes back only when no
    /// other worker is left.
    #[test]
    fn a_retry_under_cache_aware_routing_moves_to_the_next_best_worker() {
        let registry = http_registry(&["http://h:1", "http://h:2"]);
        let policies = PolicyRegistry::new(cache_aware_policy());
        let text = "the one prompt whose prefix lives on a single worker after the first request";
        let inputs = PlacementInputs {
            text: Some(text),
            ..Default::default()
        };

        let holder = pick(&registry, &policies, inputs);
        assert_eq!(
            pick(&registry, &policies, inputs).url(),
            holder.url(),
            "the prefix pins the prompt to its holder"
        );

        let tried = vec![holder.base_url().to_string()];
        let moved = pick(
            &registry,
            &policies,
            PlacementInputs {
                tried: &tried,
                ..inputs
            },
        );
        assert_ne!(moved.url(), holder.url(), "the retry leaves the holder");

        let both = vec![holder.base_url().to_string(), moved.base_url().to_string()];
        assert!(select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs {
                tried: &both,
                ..inputs
            },
            Stated::nothing,
        )
        .is_ok());
    }

    /// The holder of a prompt's prefix keeps it over repeated placements, and
    /// a retry leaves the holder.
    #[test]
    fn a_cache_aware_prefix_keeps_its_holder() {
        let registry = http_registry(&["http://h:1", "http://h:2"]);
        let policies = PolicyRegistry::new(cache_aware_policy());
        let text = "a prompt long enough to fill a few blocks of the tree on its first request";
        let inputs = PlacementInputs {
            text: Some(text),
            ..Default::default()
        };
        let holder = pick(&registry, &policies, inputs);
        for _ in 0..8 {
            assert_eq!(
                pick(&registry, &policies, inputs).url(),
                holder.url(),
                "the prefix pins the prompt to its holder"
            );
        }
        let tried = vec![holder.base_url().to_string()];
        let moved = pick(
            &registry,
            &policies,
            PlacementInputs {
                tried: &tried,
                ..inputs
            },
        );
        assert_ne!(moved.url(), holder.url(), "the retry leaves the holder");
    }

    /// A retry's pinned wire under round robin rotates the workers on it: a
    /// list of its own, which nobody names. Three workers on the wire
    /// beside one off it, nine picks, three each.
    #[test]
    fn a_pinned_wire_under_round_robin_rotates_the_workers_on_it() {
        let registry = registry_with(&[
            ("grpc://r:1", ConnectionMode::Grpc, RuntimeType::Vllm),
            ("grpc://s:1", ConnectionMode::Grpc, RuntimeType::Sglang),
            ("grpc://r:2", ConnectionMode::Grpc, RuntimeType::Vllm),
            ("grpc://r:3", ConnectionMode::Grpc, RuntimeType::Vllm),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let wire = Some(pinned_to(RuntimeType::Vllm, ConnectionMode::Grpc));
        let mut picks = BTreeMap::new();
        for _ in 0..9 {
            let worker = select_single(
                &registry,
                &policies,
                MODEL,
                RoutingPool::GrpcPipelineRegular,
                wire,
                PlacementInputs::default(),
                Stated::nothing,
            )
            .expect("a worker is picked");
            *picks.entry(worker.url().to_string()).or_insert(0) += 1;
        }
        assert_eq!(picks.into_values().collect::<Vec<usize>>(), [3, 3, 3]);
    }

    /// An explicit target under consistent hashing indexes the unfiltered
    /// set and stays strict: its retry goes back to the targeted worker
    /// (never to whichever worker a narrowed slice puts at that index), even
    /// though that worker was tried.
    #[test]
    fn an_explicit_target_under_consistent_hashing_keeps_its_worker_on_retry() {
        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
        let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        for index in 0..3 {
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-target-worker", index.to_string().parse().unwrap());
            let inputs = PlacementInputs {
                headers: Some(&headers),
                ..Default::default()
            };

            let target = pick(&registry, &policies, inputs);
            let tried = vec![target.base_url().to_string()];
            let retried = pick(
                &registry,
                &policies,
                PlacementInputs {
                    tried: &tried,
                    ..inputs
                },
            );
            assert_eq!(
                retried.url(),
                target.url(),
                "target {index}: the retry stays on the targeted worker"
            );
        }
    }

    /// An explicit target counts the workers available when the request
    /// arrives. With the worker at index 1 out (not ready, overloaded, or
    /// its breaker open), index 1 names the worker that was at index 2 and
    /// index 2 names nobody: the policy declines, and the selection leaves
    /// it at that one pass. Back in, the indexes read as before.
    #[test]
    fn an_explicit_target_indexes_the_available_workers() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
        let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        let target = |index: usize| {
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-target-worker", index.to_string().parse().unwrap());
            select_single(
                &registry,
                &policies,
                MODEL,
                RoutingPool::HttpRegular,
                None,
                PlacementInputs {
                    headers: Some(&headers),
                    ..Default::default()
                },
                Stated::nothing,
            )
        };
        let by_index: Vec<Arc<dyn Worker>> = (0..3)
            .map(|index| target(index).expect("a healthy pool answers every index"))
            .map(Placed::into_worker)
            .collect();
        assert_ne!(by_index[0].url(), by_index[1].url());
        assert_ne!(by_index[1].url(), by_index[2].url());
        assert_ne!(by_index[0].url(), by_index[2].url());

        let out = &by_index[1];
        let shifted = |veto: &str| {
            assert_eq!(
                target(1).map(|worker| worker.url().to_string()),
                Ok(by_index[2].url().to_string()),
                "{veto}: index 1 names the next available worker"
            );
            assert!(
                target(2).is_err(),
                "{veto}: index 2 is past the available workers"
            );
            // That miss is the policy's decline among available workers, and
            // a decline takes one pass: the whole selection asks the filter
            // as often as one pass does.
            let asked = AtomicUsize::new(0);
            let counted = |_: &dyn Worker| {
                asked.fetch_add(1, Ordering::Relaxed);
                true
            };
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-target-worker", "2".parse().unwrap());
            let inputs = PlacementInputs {
                headers: Some(&headers),
                candidate_filter: Some(&counted),
                ..Default::default()
            };
            let pool = candidates(&registry, MODEL, RoutingPool::HttpRegular, None);
            let drawn = pool.as_slice();
            let whole = pool.shared().map(|list| NamedList {
                list,
                positions: None,
            });
            assert_eq!(
                select_pass(&registry, &policies, MODEL, drawn, whole, inputs).err(),
                Some(Miss::Declined),
                "{veto}: one pass declines a target past the available workers"
            );
            let one_pass = asked.swap(0, Ordering::Relaxed);
            let selected = select_among(&registry, &policies, MODEL, drawn, whole, inputs);
            assert!(selected.is_none(), "{veto}: index 2 names nobody");
            assert_eq!(
                asked.load(Ordering::Relaxed),
                one_pass,
                "{veto}: a decline is not asked again"
            );
            assert_eq!(target(0).unwrap().url(), by_index[0].url(), "{veto}");
        };
        out.set_status(WorkerStatus::NotReady);
        shifted("not ready");
        out.set_status(WorkerStatus::Ready);
        assert!(registry.set_worker_overloaded(out, true));
        shifted("overloaded");
        assert!(registry.set_worker_overloaded(out, false));
        for _ in 0..16 {
            out.record_circuit_breaker_outcome(false);
        }
        assert!(!out.circuit_breaker_can_execute());
        shifted("breaker open");
        out.reset_circuit_breaker();
        assert!(out.circuit_breaker_can_execute());
        assert_eq!(target(1).unwrap().url(), by_index[1].url());
        assert_eq!(target(2).unwrap().url(), by_index[2].url());

        // The documented exception: a pool with every worker vetoed is served
        // by the all-vetoed fallback, which does not read the header.
        for worker in &by_index {
            assert!(registry.set_worker_overloaded(worker, true));
        }
        assert!(
            target(5).is_ok(),
            "an all-vetoed pool serves an index past the pool through the fallback"
        );
        for worker in &by_index {
            assert!(registry.set_worker_overloaded(worker, false));
        }
        assert_eq!(target(1).unwrap().url(), by_index[1].url());
    }

    /// Round robin never re-selects a tried worker while another is left,
    /// and a single-worker pool keeps retrying its one worker.
    #[test]
    fn a_retry_under_round_robin_skips_the_tried_worker_and_a_lone_worker_is_kept() {
        let registry = http_registry(&["http://h:1", "http://h:2"]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let tried = vec!["http://h:1".to_string()];
        for _ in 0..4 {
            let selected = pick(
                &registry,
                &policies,
                PlacementInputs {
                    tried: &tried,
                    ..Default::default()
                },
            );
            assert_eq!(selected.url(), "http://h:2");
        }

        let lone = http_registry(&["http://h:9"]);
        let tried = vec!["http://h:9".to_string()];
        let selected = pick(
            &lone,
            &policies,
            PlacementInputs {
                tried: &tried,
                ..Default::default()
            },
        );
        assert_eq!(
            selected.url(),
            "http://h:9",
            "nothing else is left: the one worker takes the retry"
        );
    }

    fn fleet(workers: usize) -> (Arc<WorkerRegistry>, Vec<Arc<dyn Worker>>) {
        let registry = Arc::new(WorkerRegistry::new());
        let fleet: Vec<Arc<dyn Worker>> = (0..workers)
            .map(|at| {
                let worker: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new(format!("http://asked-{at:03}:8000"))
                        .model(ModelCard::new(MODEL))
                        .health_config(no_health_check())
                        .build(),
                );
                worker.set_status(WorkerStatus::Ready);
                assert!(registry.register(Arc::clone(&worker)).is_some());
                worker
            })
            .collect();
        (registry, fleet)
    }

    /// The worker one request is placed on, by its place in `among`.
    fn placed(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        among: &[Arc<dyn Worker>],
        inputs: PlacementInputs<'_>,
    ) -> Option<usize> {
        let pool = RoutingPool::HttpRegular;
        let worker = select_single(
            registry,
            policies,
            MODEL,
            pool,
            None,
            inputs,
            Stated::nothing,
        )
        .ok()?;
        among
            .iter()
            .position(|member| Arc::ptr_eq(member, worker.worker()))
    }

    /// Callers that pick at the same moment do not pile on one worker.
    /// Four callers pick together, a barrier a round, over 256 idle
    /// workers, 64 rounds: every worker takes exactly one request. No lock
    /// orders the callers: a rotation is one atomic step.
    #[test]
    fn callers_that_pick_at_once_take_each_idle_worker_once() {
        use std::{sync::Barrier, thread};

        const CALLERS: usize = 4;
        const ROUNDS: usize = 64;
        let (registry, fleet) = fleet(CALLERS * ROUNDS);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let round = Barrier::new(CALLERS);
        let taken: Vec<usize> = thread::scope(|scope| {
            let callers: Vec<_> = (0..CALLERS)
                .map(|_| {
                    scope.spawn(|| {
                        let pick = |_| {
                            round.wait();
                            placed(&registry, &policies, &fleet, PlacementInputs::default())
                                .expect("an idle fleet takes every request")
                        };
                        (0..ROUNDS).map(pick).collect::<Vec<_>>()
                    })
                })
                .collect();
            callers
                .into_iter()
                .flat_map(|caller| caller.join().expect("a caller ends"))
                .collect()
        });
        let mut times = vec![0usize; fleet.len()];
        for at in taken {
            times[at] += 1;
        }
        let piled = times.iter().filter(|&&times| times != 1).count();
        assert_eq!(piled, 0, "workers that took no request or more than one");
    }

    /// The all-unavailable 503 tells the client when to come back, like the
    /// gateway's other refusals.
    #[test]
    fn no_available_workers_answers_503_with_retry_after() {
        let response = no_available_workers("every worker is down");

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

    // ---- the refusal line -------------------------------------------------------------------

    /// Collects, on this thread's subscriber, the events of one level as
    /// `field=value` renderings (the message among them).
    struct EventLines(tracing::Level, Arc<Mutex<Vec<String>>>);

    impl<S: tracing::Subscriber> Layer<S> for EventLines {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if *event.metadata().level() != self.0 {
                return;
            }
            struct Render(String);
            impl tracing::field::Visit for Render {
                fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
                    use fmt::Write;
                    let _ = write!(self.0, "{}={:?} ", field.name(), value);
                }
            }
            let mut rendered = Render(String::new());
            event.record(&mut rendered);
            self.1.lock().unwrap().push(rendered.0);
        }
    }

    /// The model in the line is the caller's own text, so it is written as a
    /// string field: quoted, a line break in it spelled out, the line one
    /// line.
    #[test]
    fn the_refusal_line_writes_the_callers_model_name_quoted() {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
        let registry = WorkerRegistry::new();
        let site = RefusalSite {
            function: "Router::route_typed_request",
            mode: "Regular",
            pools: &[("regular", RoutingPool::HttpRegular)],
        };
        let throttle = KeyedLogThrottle::new(2, Duration::from_millis(100), REFUSAL_LOG_MODELS);
        let model = "nope\n2026-01-01 00:00:00  WARN forged";

        let refused = report_refusal_under(
            &throttle,
            &registry,
            site,
            None,
            model,
            error::model_not_found(model),
        );

        assert_eq!(refused.status(), StatusCode::NOT_FOUND);
        let lines = lines.lock().unwrap();
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(!lines[0].contains('\n'), "{:?}", lines[0]);
        assert!(
            lines[0].contains(r#"model_id="nope\n2026-01-01 00:00:00  WARN forged""#),
            "{:?}",
            lines[0]
        );
    }

    /// A refusal the gateway answers on its own is marked for the loggers
    /// downstream and written once, at WARN, with the refusing router, the
    /// request id, the model, its reason and the pool's state; past the cap
    /// the lines are counted onto the key's next admitted one: a model's own
    /// for the 503, one for all unknown names for the 404; a refusal already
    /// reported and any other answer pass through silently.
    #[test]
    fn a_refusal_is_marked_and_written_once_at_warn_with_the_pools_state() {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
        let registry = WorkerRegistry::new();
        let down = BasicWorkerBuilder::new("http://worker-down:8080")
            .model(ModelCard::new("m1"))
            .worker_type(WorkerType::Regular)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        down.set_status(WorkerStatus::NotReady);
        registry.register(Arc::new(down)).unwrap();
        let site = RefusalSite {
            function: "Router::route_typed_request",
            mode: "Regular",
            pools: &[("regular", RoutingPool::HttpRegular)],
        };
        let window = Duration::from_millis(100);
        let throttle = KeyedLogThrottle::new(2, window, REFUSAL_LOG_MODELS);
        let refuse = |model: &str, refusal: Response| {
            report_refusal_under(&throttle, &registry, site, Some("req-1"), model, refusal)
        };
        let count = || lines.lock().unwrap().len();
        let line = |i: usize| lines.lock().unwrap()[i].clone();

        // The 503, five times in one window: two lines, the model's own.
        for _ in 0..5 {
            let refused = refuse("m1", no_available_workers("every worker is down"));
            assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert!(
                refused.extensions().get::<ReportedRefusal>().is_some(),
                "the refusal is marked as reported"
            );
        }
        assert_eq!(count(), 2, "two lines per window, not five: {:?}", line(1));
        for expected in [
            "message=No available workers for model",
            "function=\"Router::route_typed_request\"",
            "request_id=\"req-1\"",
            "mode=Regular",
            "model_id=\"m1\"",
            "reason=\"every worker is down\"",
            "workers=1",
            "available=0",
            "pool=regular 0/1 available (0 healthy)",
            "suppressed=0",
        ] {
            assert!(
                line(0).contains(expected),
                "{expected} missing from {:?}",
                line(0)
            );
        }

        // The 404s share one key: m2 and m3 take the window's two lines, m4
        // is counted, whatever the name.
        let gone = report_refusal_under(
            &throttle,
            &registry,
            site,
            None,
            "m2",
            error::model_not_found("m2"),
        );
        assert_eq!(gone.status(), StatusCode::NOT_FOUND);
        assert!(gone.extensions().get::<ReportedRefusal>().is_some());
        assert_eq!(count(), 3, "{:?}", line(2));
        assert!(
            line(2).contains("message=No worker serves model"),
            "{:?}",
            line(2)
        );
        assert!(line(2).contains("model_id=\"m2\""), "{:?}", line(2));
        assert!(
            !line(2).contains("request_id="),
            "no id of its own, no field: {:?}",
            line(2)
        );
        assert!(
            !line(2).contains("reason="),
            "a 404 names no reason: {:?}",
            line(2)
        );
        assert!(
            line(2).contains("pool=regular 0/0 available (0 healthy)"),
            "{:?}",
            line(2)
        );
        refuse("m3", error::model_not_found("m3"));
        assert_eq!(count(), 4);
        refuse("m4", error::model_not_found("m4"));
        assert_eq!(count(), 4, "a new unknown name opens no fresh allowance");

        // The next window: the model's 503 line carries its three hidden
        // refusals, the unknown names' line carries the one of theirs. A full
        // window from here: both keys' windows opened before this point, so
        // both are over however long the assertions above took.
        std::thread::sleep(window + Duration::from_millis(10));
        refuse("m1", no_available_workers("every worker is down"));
        assert!(line(4).contains("suppressed=3"), "{:?}", line(4));
        refuse("m5", error::model_not_found("m5"));
        assert!(line(5).contains("model_id=\"m5\""), "{:?}", line(5));
        assert!(line(5).contains("suppressed=1"), "{:?}", line(5));

        // Already reported: no second line, whatever the throttle says.
        let again = report_refusal(&registry, site, None, "m2", gone);
        assert!(again.extensions().get::<ReportedRefusal>().is_some());
        assert_eq!(count(), 6, "a reported refusal is not reported again");

        // Another answer is neither marked nor written.
        let unrelated = report_refusal(
            &registry,
            site,
            None,
            "m1",
            error::service_unavailable("no_compatible_pd_pair", "no pair"),
        );
        assert!(unrelated.extensions().get::<ReportedRefusal>().is_none());
        assert_eq!(count(), 6);
    }

    /// The refusal for a model that the policy spec binds no plan for is
    /// reported as the pool's 503 is: marked, written at WARN under a
    /// sentence of its own with the cause as its reason, and keyed by the
    /// model where the model has workers, so one model's refusals never
    /// silence another's first line. Its lines stand under an allowance of
    /// their own: a model whose pool's lines of a window are used up still
    /// gets its line.
    #[test]
    fn an_unbound_plans_refusal_is_written_under_its_own_sentence_and_allowance() {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
        let registry = WorkerRegistry::new();
        for model in ["unbound-1", "unbound-2"] {
            let worker = BasicWorkerBuilder::new(format!("http://{model}:8080"))
                .model(ModelCard::new(model))
                .worker_type(WorkerType::Regular)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build();
            registry.register(Arc::new(worker)).unwrap();
        }
        let site = RefusalSite {
            function: "PDRouter::execute_dual_dispatch_attempt",
            mode: "PrefillDecode",
            pools: &[("regular", RoutingPool::HttpRegular)],
        };
        let throttle = KeyedLogThrottle::new(1, Duration::from_secs(60), REFUSAL_LOG_MODELS);
        let refuse = |model: &str| {
            let refusal = no_plan_bound(model, "pair");
            report_refusal_under(&throttle, &registry, site, None, model, refusal)
        };
        let count = || lines.lock().unwrap().len();

        let refused = refuse("unbound-1");
        assert_eq!(refused.status(), StatusCode::NOT_IMPLEMENTED);
        assert!(refused.extensions().get::<ReportedRefusal>().is_some());
        assert_eq!(count(), 1);
        let line = lines.lock().unwrap()[0].clone();
        for expected in [
            "message=No plan of the policy spec in force for model",
            "model_id=\"unbound-1\"",
            "reason=\"the policy spec in force binds no pair plan for model 'unbound-1'\"",
            "suppressed=0",
        ] {
            assert!(line.contains(expected), "{expected} missing from {line:?}");
        }
        refuse("unbound-1");
        assert_eq!(count(), 1, "the model's second refusal is counted");
        refuse("unbound-2");
        assert_eq!(count(), 2, "another model's first line is its own");

        // The kind's own allowance: with the pool's lines of a window used
        // up, the model's unbound refusal is still written.
        let model = "unbound-1";
        for _ in 0..=REFUSAL_LINES_PER_SECOND {
            report_refusal(&registry, site, None, model, no_available_workers("down"));
        }
        let before = count();
        let unbound = no_plan_bound(model, "pair");
        report_refusal(&registry, site, None, model, unbound);
        assert_eq!(count(), before + 1, "an allowance of its own");
    }

    /// A `no_available_workers` 503 for a name with no workers on any role
    /// (the HTTP PD router's answer for a name nobody serves) is an unknown
    /// name: it shares one allowance with every other such name, as the 404
    /// does, so a client rotating names opens no fresh lines per name and
    /// the counts are not lost to the key eviction; a model with workers
    /// keeps a key of its own.
    #[test]
    fn a_503_for_a_name_without_workers_shares_one_allowance_with_the_other_unknown_names() {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
        let registry = WorkerRegistry::new();
        let down = BasicWorkerBuilder::new("http://worker-down:8080")
            .model(ModelCard::new("m1"))
            .worker_type(WorkerType::Regular)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        down.set_status(WorkerStatus::NotReady);
        registry.register(Arc::new(down)).unwrap();
        let site = RefusalSite {
            function: "PDRouter::execute_dual_dispatch_attempt",
            mode: "PrefillDecode",
            pools: &[("regular", RoutingPool::HttpRegular)],
        };
        let window = Duration::from_millis(100);
        let throttle = KeyedLogThrottle::new(2, window, REFUSAL_LOG_MODELS);
        let refuse = |model: &str| {
            report_refusal_under(
                &throttle,
                &registry,
                site,
                None,
                model,
                no_available_workers("No available servers: No prefill workers available"),
            )
        };
        let count = || lines.lock().unwrap().len();
        let line = |i: usize| lines.lock().unwrap()[i].clone();

        // Three names nobody serves in one window: two lines, the third counted.
        for name in ["x1", "x2", "x3"] {
            let refused = refuse(name);
            assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert!(refused.extensions().get::<ReportedRefusal>().is_some());
        }
        assert_eq!(
            count(),
            2,
            "a new name opens no fresh allowance: {:?}",
            line(1)
        );
        assert!(line(0).contains("model_id=\"x1\""), "{:?}", line(0));
        assert!(line(1).contains("model_id=\"x2\""), "{:?}", line(1));
        assert!(
            line(0).contains("pool=regular 0/0 available (0 healthy)"),
            "{:?}",
            line(0)
        );

        // The model with a worker registered keeps an allowance of its own.
        refuse("m1");
        assert_eq!(count(), 3, "{:?}", line(2));
        assert!(line(2).contains("model_id=\"m1\""), "{:?}", line(2));
        assert!(
            line(2).contains("pool=regular 0/1 available (0 healthy)"),
            "{:?}",
            line(2)
        );

        // The next window: the unknown names' line carries the one counted.
        std::thread::sleep(window + Duration::from_millis(10));
        refuse("x4");
        assert!(line(3).contains("model_id=\"x4\""), "{:?}", line(3));
        assert!(line(3).contains("suppressed=1"), "{:?}", line(3));
    }

    /// A refusal's line names the reason the router gives, which may differ
    /// from the message the client reads: the message stays the one under
    /// the code, the line gets the verdict (here the policy that declined a
    /// role), so the reason never contradicts the pool state next to it.
    #[test]
    fn the_refusal_line_names_the_reason_the_router_gives_not_the_clients_message() {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
        let registry = WorkerRegistry::new();
        let idle = BasicWorkerBuilder::new("http://worker-idle:8080")
            .model(ModelCard::new("m1"))
            .worker_type(WorkerType::Regular)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        registry.register(Arc::new(idle)).unwrap();
        let site = RefusalSite {
            function: "WorkerSelectionStage::execute",
            mode: "PrefillDecode",
            pools: &[("regular", RoutingPool::HttpRegular)],
        };
        let throttle = KeyedLogThrottle::new(2, Duration::from_secs(60), REFUSAL_LOG_MODELS);
        let refused = no_available_workers_because(
            "All workers for model 'm1' are unavailable (unhealthy or circuit breaker open)",
            "Policy cache_aware failed to select a prefill worker",
        );
        assert_eq!(
            refusal_reason(&refused),
            Some("Policy cache_aware failed to select a prefill worker")
        );
        assert_eq!(
            refusal_reason(&no_available_workers("every worker is down")),
            Some("every worker is down"),
            "without a reason of its own the line names the message"
        );
        assert_eq!(refusal_reason(&error::model_not_found("m2")), None);

        report_refusal_under(&throttle, &registry, site, Some("req-2"), "m1", refused);
        let line = lines.lock().unwrap()[0].clone();
        assert!(
            line.contains("reason=\"Policy cache_aware failed to select a prefill worker\""),
            "{line:?}"
        );
        assert!(line.contains("workers=1"), "{line:?}");
    }

    /// A 2P1D gRPC fleet under cache-aware routing on both roles, as the
    /// disaggregated benchmarks run it.
    fn cache_aware_pd() -> (WorkerRegistry, PolicyRegistry) {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        policies.set_prefill_policy(Arc::new(CacheAwarePolicy::new()));
        policies.set_decode_policy(Arc::new(CacheAwarePolicy::new()));
        (registry, policies)
    }

    fn place_prompt(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        tokens: &[u32],
    ) -> PlacedPair {
        select_pair(
            registry,
            policies,
            MODEL,
            &pairs_of(registry, policies),
            None,
            None,
            PlacementInputs {
                tokens: Some(tokens),
                ..Default::default()
            },
            Stated::nothing,
            None,
        )
        .expect("a pair")
    }

    /// A session's first turn placed, and its prefill worker made the busier
    /// of the two by three requests: not enough for cache-aware's own spill
    /// gate (a margin of four above a mean of 1.5), so the policy keeps the
    /// next turn there, while a least-loaded pick would take the other
    /// prefill. Returns the session's next turn and its prefill worker.
    fn a_session_on_the_busier_prefill(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
    ) -> (Vec<u32>, Arc<dyn Worker>) {
        let first_turn: Vec<u32> = (0..8_192).collect();
        let next_turn: Vec<u32> = (0..9_216).collect();
        let home = place_prompt(registry, policies, &first_turn)
            .prefill
            .into_worker();
        for _ in 0..3 {
            home.increment_load();
        }
        assert_eq!(
            place_prompt(registry, policies, &next_turn).prefill.url(),
            home.url(),
            "the prefix keeps the session on its prefill worker"
        );
        (next_turn, home)
    }

    /// The only decode worker over the overload thresholds vetoes nothing it
    /// could steer around: the pair still needs it. The veto must not take
    /// the prefill pick from the prefill policy either: the session stays
    /// on the prefill worker holding its prefix, paired with the decode.
    #[test]
    fn an_overloaded_decode_pool_leaves_the_prefill_pick_to_the_prefill_policy() {
        let (registry, policies) = cache_aware_pd();
        let (next_turn, home) = a_session_on_the_busier_prefill(&registry, &policies);
        let decode = registry.get_by_url("grpc://d:1").expect("registered");
        registry.set_worker_overloaded(&decode, true);
        for _ in 0..4 {
            let pair = place_prompt(&registry, &policies, &next_turn);
            assert_eq!(
                pair.prefill.url(),
                home.url(),
                "a decode-side veto re-picked the prefill"
            );
            assert_eq!(pair.decode.url(), "grpc://d:1");
        }
    }

    /// Every prefill worker over the overload thresholds: the veto has
    /// nowhere to steer, so the prefill pool is placed by its policy as if
    /// none were over them, and the session stays on the prefill worker
    /// holding its prefix rather than going to the least-loaded one.
    #[test]
    fn an_all_overloaded_prefill_pool_is_placed_by_the_prefill_policy() {
        let (registry, policies) = cache_aware_pd();
        let (next_turn, home) = a_session_on_the_busier_prefill(&registry, &policies);
        for url in ["grpc://p:1", "grpc://p:2"] {
            let worker = registry.get_by_url(url).expect("registered");
            registry.set_worker_overloaded(&worker, true);
        }
        for _ in 0..4 {
            assert_eq!(
                place_prompt(&registry, &policies, &next_turn).prefill.url(),
                home.url(),
                "an all-overloaded prefill pool was re-picked by load"
            );
        }
        // Both pools over the thresholds: the same.
        let decode = registry.get_by_url("grpc://d:1").expect("registered");
        registry.set_worker_overloaded(&decode, true);
        assert_eq!(
            place_prompt(&registry, &policies, &next_turn).prefill.url(),
            home.url()
        );
    }

    /// One prefill worker over the thresholds beside one under them, as the
    /// two take turns under sustained load: cache-aware prefill placement is
    /// not steered by the veto, so the session stays on the prefill worker
    /// holding its prefix.
    #[test]
    fn an_overloaded_prefill_holding_the_prefix_keeps_the_session_under_cache_aware() {
        let (registry, policies) = cache_aware_pd();
        let (next_turn, home) = a_session_on_the_busier_prefill(&registry, &policies);
        registry.set_worker_overloaded(&home, true);
        for _ in 0..4 {
            assert_eq!(
                place_prompt(&registry, &policies, &next_turn).prefill.url(),
                home.url(),
                "the veto moved the session off the prefill holding its prefix"
            );
        }
    }

    /// The session's prefill worker and the only decode worker over the
    /// thresholds, the other prefill under them: the decode pool pairs by
    /// load, and the cache-aware prefill pick is not steered by the veto, so
    /// the session stays on the prefill worker holding its prefix.
    #[test]
    fn an_overloaded_prefill_holding_the_prefix_keeps_the_session_beside_an_overloaded_decode() {
        let (registry, policies) = cache_aware_pd();
        let (next_turn, home) = a_session_on_the_busier_prefill(&registry, &policies);
        registry.set_worker_overloaded(&home, true);
        let decode = registry.get_by_url("grpc://d:1").expect("registered");
        registry.set_worker_overloaded(&decode, true);
        for _ in 0..4 {
            let pair = place_prompt(&registry, &policies, &next_turn);
            assert_eq!(
                pair.prefill.url(),
                home.url(),
                "the veto moved the session off the prefill holding its prefix"
            );
            assert_eq!(pair.decode.url(), "grpc://d:1");
        }
    }

    /// Cache-aware's own gate still moves a request off an overloaded holder
    /// loaded well past the pool: the spill the veto no longer forces.
    #[test]
    fn a_saturated_overloaded_holder_still_spills_under_cache_aware() {
        let (registry, policies) = cache_aware_pd();
        let (next_turn, home) = a_session_on_the_busier_prefill(&registry, &policies);
        registry.set_worker_overloaded(&home, true);
        for _ in 0..27 {
            home.increment_load();
        }
        assert_ne!(
            place_prompt(&registry, &policies, &next_turn).prefill.url(),
            home.url(),
            "the count-pressure gate spills off the saturated holder"
        );
    }

    /// A prefill policy that does not weigh load against affinity keeps the
    /// veto: with one prefill worker over the thresholds and the other under
    /// them, every pick goes to the one under them.
    #[test]
    fn an_overloaded_prefill_beside_one_under_the_thresholds_is_still_steered_around() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let over = registry.get_by_url("grpc://p:1").expect("registered");
        registry.set_worker_overloaded(&over, true);
        let prompt: Vec<u32> = (0..8_192).collect();
        for _ in 0..4 {
            assert_eq!(
                place_prompt(&registry, &policies, &prompt).prefill.url(),
                "grpc://p:2",
                "the veto steers to the prefill under the thresholds"
            );
        }
    }

    /// A prefill pool the liveness tracker vetoes in full keeps the
    /// least-loaded fallback: a suspected worker is crossed by load, not by
    /// the policy.
    #[test]
    fn a_prefill_pool_vetoed_by_liveness_keeps_the_least_loaded_fallback() {
        let (registry, policies) = cache_aware_pd();
        let (next_turn, home) = a_session_on_the_busier_prefill(&registry, &policies);
        for url in ["grpc://p:1", "grpc://p:2"] {
            let worker = registry.get_by_url(url).expect("registered");
            worker.set_stall(Some(StallReason::Wedged));
        }
        assert_ne!(
            place_prompt(&registry, &policies, &next_turn).prefill.url(),
            home.url(),
            "the least-loaded stalled prefill serves"
        );
    }

    /// Every prefill worker over the thresholds under a load-blind prefill
    /// policy: it has no affinity a load pick would discard, so the pool is
    /// steered to its least-loaded worker as before, and the busier worker
    /// takes none of the placements.
    #[test]
    fn an_all_overloaded_prefill_pool_under_a_load_blind_policy_goes_to_the_least_loaded() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let policies = cohort_policies();
        let busier = registry.get_by_url("grpc://p:1").expect("registered");
        for _ in 0..10 {
            busier.increment_load();
        }
        for url in ["grpc://p:1", "grpc://p:2"] {
            let worker = registry.get_by_url(url).expect("registered");
            registry.set_worker_overloaded(&worker, true);
        }
        let prompt: Vec<u32> = (0..8_192).collect();
        for _ in 0..4 {
            assert_eq!(
                place_prompt(&registry, &policies, &prompt).prefill.url(),
                "grpc://p:2",
                "the least-loaded prefill"
            );
        }
    }

    /// The same under a hash policy, which hashes only over workers under
    /// the thresholds: it is not asked to place a pool all over them (no
    /// `no_healthy_workers` decision of its own), and the least-loaded
    /// default steers the request.
    #[test]
    fn an_all_overloaded_prefill_pool_under_a_hash_policy_goes_to_the_least_loaded() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        policies.set_prefill_policy(Arc::new(ConsistentHashingPolicy::new()));
        registry
            .get_by_url("grpc://p:1")
            .expect("registered")
            .increment_load();
        for url in ["grpc://p:1", "grpc://p:2"] {
            let worker = registry.get_by_url(url).expect("registered");
            registry.set_worker_overloaded(&worker, true);
        }
        let pair = metrics::with_local_recorder(&recorder, || pair_from(&registry, &policies))
            .expect("steered by load");
        assert_eq!(pair.prefill.url(), "grpc://p:2", "the less loaded prefill");
        assert_eq!(pair.decode.url(), "grpc://d:1");
        let rendered = handle.render();
        assert!(
            !rendered.contains("no_healthy_workers"),
            "the hash policy was asked to place a pool all over the thresholds:\n{rendered}"
        );
    }

    /// Both decode workers over the thresholds, the session's decode the
    /// busier: the decode pool is paired by load with the prefill pick, as
    /// before, not by the decode policy's affinity, so every placement goes
    /// to the less loaded decode worker.
    #[test]
    fn an_all_overloaded_decode_pool_pairs_the_prefill_pick_with_its_least_loaded_partner() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        policies.set_prefill_policy(Arc::new(CacheAwarePolicy::new()));
        policies.set_decode_policy(Arc::new(CacheAwarePolicy::new()));
        let first_turn: Vec<u32> = (0..8_192).collect();
        let next_turn: Vec<u32> = (0..9_216).collect();
        let home = place_prompt(&registry, &policies, &first_turn).decode;
        for _ in 0..3 {
            home.increment_load();
        }
        for url in ["grpc://d:1", "grpc://d:2"] {
            let worker = registry.get_by_url(url).expect("registered");
            registry.set_worker_overloaded(&worker, true);
        }
        for _ in 0..4 {
            let pair = place_prompt(&registry, &policies, &next_turn);
            assert_eq!(pair.prefill.url(), "grpc://p:1");
            assert_ne!(
                pair.decode.url(),
                home.url(),
                "the busier decode kept its session over the thresholds"
            );
        }
    }

    /// A cache-aware prefill pool whose only worker is over the thresholds,
    /// and pairs only with a decode worker over them too, while the decode
    /// worker free of them is on another KV transport: no pair is open, and
    /// the least-loaded default pairs the two over the thresholds, as it did
    /// before the veto was lifted, instead of the placement failing on the
    /// decode pool.
    #[test]
    fn a_lifted_prefill_pool_without_an_open_pair_keeps_the_least_loaded_fallback() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:2", WorkerType::Decode, Some("MooncakeConnector")),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        policies.set_prefill_policy(Arc::new(CacheAwarePolicy::new()));
        for url in ["grpc://p:1", "grpc://d:1"] {
            let worker = registry.get_by_url(url).expect("registered");
            registry.set_worker_overloaded(&worker, true);
        }
        let pair = pair_from(&registry, &policies).expect("steered to the overloaded pair");
        assert_eq!(pair.prefill.url(), "grpc://p:1");
        assert_eq!(pair.decode.url(), "grpc://d:1");
    }

    /// A long conversation's next turn, its ~99,000-token context held by
    /// its prefill worker, at 25 requests in flight there against 7 on the
    /// other prefill worker, under the launcher's spill thresholds (64
    /// requests and 1.5 times the mean): the cache-aware prefill policy
    /// keeps the turn with its cache. Priced at 0, the swing-sized margin (8
    /// at a mean of 16) moves it to the other prefill worker, which prefills
    /// the whole context again.
    #[test]
    fn a_cache_aware_prefill_pool_keeps_a_long_session_at_a_small_skew() {
        for (price, stays) in [(1_024, true), (0, false)] {
            let registry = pd_registry(&[
                ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
                ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
                ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
            ]);
            let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
            let config = CacheAwareConfig {
                balance_abs_threshold: 64,
                balance_rel_threshold: 1.5,
                balance_prefix_margin_tokens: price,
                eviction_interval_secs: 0,
                ..Default::default()
            };
            policies.set_prefill_policy(Arc::new(CacheAwarePolicy::with_config(config.clone())));
            policies.set_decode_policy(Arc::new(CacheAwarePolicy::with_config(config)));
            let first_turn: Vec<u32> = (0..99_000).collect();
            let next_turn: Vec<u32> = (0..100_000).collect();
            let home = place_prompt(&registry, &policies, &first_turn).prefill;
            let other_url = if home.url() == "grpc://p:1" {
                "grpc://p:2"
            } else {
                "grpc://p:1"
            };
            let other = registry.get_by_url(other_url).expect("registered");
            for _ in 0..25 {
                home.increment_load();
            }
            for _ in 0..7 {
                other.increment_load();
            }
            let pair = place_prompt(&registry, &policies, &next_turn);
            assert_eq!(
                pair.prefill.url() == home.url(),
                stays,
                "price {price}: the turn went to {}",
                pair.prefill.url()
            );
        }
    }

    fn keyed_headers() -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", "session-7".parse().unwrap());
        headers
    }

    fn with_headers(headers: &HeaderMap) -> PlacementInputs<'_> {
        PlacementInputs {
            headers: Some(headers),
            ..Default::default()
        }
    }

    /// A two-worker fleet and the worker that owns the session in `inputs`.
    fn a_keyed_owner(
        policies: &PolicyRegistry,
        inputs: PlacementInputs<'_>,
    ) -> (WorkerRegistry, Arc<dyn Worker>) {
        let registry = http_registry(&["http://h:1", "http://h:2"]);
        let owner = pick(&registry, policies, inputs);
        (registry, owner)
    }

    /// One worker over the overload thresholds beside one under them, as the
    /// two take turns under sustained load: a session key (the routing-key
    /// header, a configured routing-key header, or the rid-derived key) keeps
    /// its ring owner without counting a fallback, while a request without a
    /// key is still steered around the owner, and so is the session under
    /// `--worker-overload-shed`.
    #[test]
    fn a_session_key_keeps_its_overloaded_owner_under_consistent_hashing() {
        let routing_key = keyed_headers();
        let mut configured = HeaderMap::new();
        configured.insert("x-session-id", "session-7".parse().unwrap());
        let configured_policies = PolicyRegistry::with_override(
            PolicyConfig::ConsistentHashing,
            RoutingKeyOverrideConfig {
                headers: vec!["x-session-id".to_string()],
                ..Default::default()
            },
        );
        let cases = [
            (
                PolicyRegistry::new(PolicyConfig::ConsistentHashing),
                with_headers(&routing_key),
            ),
            (configured_policies, with_headers(&configured)),
            (
                PolicyRegistry::new(PolicyConfig::ConsistentHashing),
                PlacementInputs {
                    rid_key: Some("session-7"),
                    ..Default::default()
                },
            ),
        ];
        for (policies, inputs) in cases {
            let (registry, owner) = a_keyed_owner(&policies, inputs);
            registry.set_worker_overloaded(&owner, true);
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            let selected =
                metrics::with_local_recorder(&recorder, || pick(&registry, &policies, inputs));
            assert_eq!(selected.url(), owner.url(), "the veto moved the session");
            assert!(!handle
                .render()
                .contains("smg_worker_overload_fallback_total"));
            let unkeyed = pick(&registry, &policies, PlacementInputs::default());
            assert_ne!(
                unkeyed.url(),
                owner.url(),
                "an unkeyed request reached the owner"
            );
            registry.set_overload_shed(true);
            assert_ne!(pick(&registry, &policies, inputs).url(), owner.url());
        }
    }

    /// A header key with turn and retry suffixes under the routing-key
    /// override: placement derives the key once, lineage-stripped, so the
    /// policies that place by the key themselves (consistent hashing, the
    /// sticky map) see the key the load guard counts, and every turn of
    /// `conv` lands on the owner of `conv`. Without the override the key is
    /// raw: a new turn is a new key.
    #[test]
    fn a_header_keys_turns_share_one_owner_under_the_override() {
        let keyed = |key: &str| {
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-routing-key", key.parse().unwrap());
            headers
        };
        let manual = || PolicyConfig::Manual {
            eviction_interval_secs: 0,
            max_idle_secs: 0,
            assignment_mode: ManualAssignmentMode::MinLoad,
        };
        let turns = ["conv_t1", "conv_t2", "conv_t3_r1", "conv_r2"];
        for config in [PolicyConfig::ConsistentHashing, manual()] {
            let policies = PolicyRegistry::with_override(
                config,
                RoutingKeyOverrideConfig {
                    enabled: true,
                    ..Default::default()
                },
            );
            let name = policies.get_default_policy().name();
            let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
            let base = keyed("conv");
            let owner = pick(&registry, &policies, with_headers(&base));
            // A vacant sticky key would go to a lighter worker.
            owner.increment_load();
            for turn in turns {
                let headers = keyed(turn);
                assert_eq!(
                    pick(&registry, &policies, with_headers(&headers)).url(),
                    owner.url(),
                    "{name}: {turn} left the owner of conv"
                );
            }
        }

        // Override off: the sticky map pins each raw key on its own.
        let policies = PolicyRegistry::new(manual());
        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
        let first = keyed("conv_t1");
        let owner = pick(&registry, &policies, with_headers(&first));
        owner.increment_load();
        let second = keyed("conv_t2");
        assert_ne!(
            pick(&registry, &policies, with_headers(&second)).url(),
            owner.url(),
            "without the override a new turn is a new key"
        );
    }

    /// Under the override a round-robin default keeps every turn of a
    /// conversation on the owner of its key.
    #[test]
    fn a_round_robin_defaults_turns_share_one_owner_under_the_override() {
        let keyed = |key: &str| {
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-routing-key", key.parse().unwrap());
            headers
        };
        let turns = ["conv_t1", "conv_t2", "conv_t3_r1", "conv_r2"];
        let policies = PolicyRegistry::with_override(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig {
                enabled: true,
                ..Default::default()
            },
        );
        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
        let base = keyed("conv");
        let owner = pick(&registry, &policies, with_headers(&base));
        // A vacant key would go to a lighter worker.
        owner.increment_load();
        for turn in turns {
            let headers = keyed(turn);
            assert_eq!(
                pick(&registry, &policies, with_headers(&headers)).url(),
                owner.url(),
                "{turn} left the owner of conv"
            );
        }
    }

    /// The manual policy reads the `x-smg-routing-key` hint under an
    /// override whose configured list names other headers: a conversation
    /// keyed by the hint alone keeps its owner across turns with fresh
    /// request ids, and across a turn with none.
    #[test]
    fn the_manual_policy_reads_the_hint_under_a_configured_list() {
        let manual = PolicyConfig::Manual {
            eviction_interval_secs: 0,
            max_idle_secs: 0,
            assignment_mode: ManualAssignmentMode::MinLoad,
        };
        let hinted = keyed_headers();
        let policies = PolicyRegistry::with_override(
            manual,
            RoutingKeyOverrideConfig {
                enabled: true,
                headers: vec!["x-session-id".into()],
                ..Default::default()
            },
        );
        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
        let turn = |rid_key: Option<&'static str>| PlacementInputs {
            headers: Some(&hinted),
            rid_key,
            ..Default::default()
        };
        let owner = pick(&registry, &policies, turn(Some("request-1")));
        // A vacant key would go to a lighter worker.
        owner.increment_load();
        for rid_key in [Some("request-2"), Some("request-3"), None] {
            assert_eq!(
                pick(&registry, &policies, turn(rid_key)).url(),
                owner.url(),
                "the turn keyed {rid_key:?} left the owner of the hint"
            );
        }
    }

    /// The hint keys nothing for a default the override places: with the
    /// override's configured list naming other headers, a round-robin
    /// request carrying the hint alone rotates.
    #[test]
    fn the_hint_keys_nothing_under_the_override() {
        let hinted = keyed_headers();
        let policies = PolicyRegistry::with_override(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig {
                enabled: true,
                headers: vec!["x-session-id".into()],
                ..Default::default()
            },
        );
        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..3 {
            seen.insert(
                pick(&registry, &policies, with_headers(&hinted))
                    .url()
                    .to_string(),
            );
        }
        assert_eq!(seen.len(), 3, "the hint alone rotates: {seen:?}");
    }

    /// A key whose owner is not ready takes a failover. Once that worker is
    /// back the key returns to it under the manual policy; under the
    /// override it stays on the failover, as the override pins the newest
    /// worker first.
    #[test]
    fn a_key_recovers_under_manual_and_stays_on_the_failover_under_the_override() {
        let headers = keyed_headers();
        let manual = PolicyConfig::Manual {
            eviction_interval_secs: 0,
            max_idle_secs: 0,
            assignment_mode: ManualAssignmentMode::Random,
        };
        let cases = [
            (manual, false, true),
            (PolicyConfig::RoundRobin, true, false),
        ];
        for (config, override_on, returns) in cases {
            let policies = PolicyRegistry::with_override(
                config.clone(),
                RoutingKeyOverrideConfig {
                    enabled: override_on,
                    ..Default::default()
                },
            );
            let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
            let owner = pick(&registry, &policies, with_headers(&headers));
            owner.set_status(WorkerStatus::NotReady);
            let failover = pick(&registry, &policies, with_headers(&headers));
            assert_ne!(failover.url(), owner.url(), "{}", config.name());
            for _ in 0..3 {
                assert_eq!(
                    pick(&registry, &policies, with_headers(&headers)).url(),
                    failover.url(),
                    "{}: the failover holds the key",
                    config.name()
                );
            }
            owner.set_status(WorkerStatus::Ready);
            let back = pick(&registry, &policies, with_headers(&headers));
            assert_eq!(
                back.url() == owner.url(),
                returns,
                "{}: the key went to {}",
                config.name(),
                back.url()
            );
        }
    }

    /// Every worker over the thresholds, the owner the busier: the session
    /// stays on its owner instead of going to the least-loaded worker, and
    /// the placement counts as the overload fallback it replaces.
    #[test]
    fn a_pool_all_over_the_thresholds_keeps_a_routing_key_on_its_owner() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let headers = keyed_headers();
        let inputs = with_headers(&headers);
        let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        let (registry, owner) = a_keyed_owner(&policies, inputs);
        owner.increment_load();
        for worker in registry.get_all() {
            registry.set_worker_overloaded(&worker, true);
        }
        let selected =
            metrics::with_local_recorder(&recorder, || pick(&registry, &policies, inputs));
        assert_eq!(selected.url(), owner.url(), "the session went by load");
        assert_one_overload_fallback(&handle.render());
    }

    fn assert_one_overload_fallback(rendered: &str) {
        assert!(
            rendered.lines().any(|line| {
                line.starts_with("smg_worker_overload_fallback_total{")
                    && line.contains("stage=\"selection\"")
                    && line.ends_with(" 1")
            }),
            "the placement is not counted as the overload fallback:\n{rendered}"
        );
    }

    /// No worker is fully available, but one is only over the thresholds,
    /// beside one that is not ready: a keyed request takes it, whether it is
    /// the owner or the owner's ring successor, and counts as the overload
    /// fallback.
    #[test]
    fn a_keyed_request_takes_a_worker_only_over_the_thresholds() {
        let headers = keyed_headers();
        let inputs = with_headers(&headers);
        let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        for owner_over_the_thresholds in [true, false] {
            let (registry, owner) = a_keyed_owner(&policies, inputs);
            let other = registry
                .get_all()
                .into_iter()
                .find(|worker| worker.url() != owner.url())
                .expect("a second worker");
            let (over, not_ready) = if owner_over_the_thresholds {
                (&owner, &other)
            } else {
                (&other, &owner)
            };
            registry.set_worker_overloaded(over, true);
            not_ready.set_status(WorkerStatus::NotReady);
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            let selected =
                metrics::with_local_recorder(&recorder, || pick(&registry, &policies, inputs));
            assert_eq!(selected.url(), over.url());
            assert_one_overload_fallback(&handle.render());
        }
    }

    /// Only the overload veto is lifted: an owner over the thresholds that is
    /// also not ready, behind an open circuit breaker, or stalled loses the
    /// session.
    #[test]
    fn a_session_key_still_leaves_an_owner_vetoed_for_another_reason() {
        let headers = keyed_headers();
        let inputs = with_headers(&headers);
        let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        for veto in ["not ready", "circuit open", "stalled"] {
            let (registry, owner) = a_keyed_owner(&policies, inputs);
            registry.set_worker_overloaded(&owner, true);
            match veto {
                "not ready" => owner.set_status(WorkerStatus::NotReady),
                "circuit open" => {
                    for _ in 0..5 {
                        owner.record_circuit_breaker_outcome(false);
                    }
                    assert!(!owner.circuit_breaker_can_execute());
                }
                _ => {
                    owner.set_stall(Some(StallReason::Wedged));
                }
            }
            assert_ne!(
                pick(&registry, &policies, inputs).url(),
                owner.url(),
                "{veto}"
            );
        }
    }

    /// A keyed retry leaves the owner it was tried on for the next worker
    /// even when that worker is over the thresholds, instead of replaying on
    /// the owner.
    #[test]
    fn a_keyed_retry_moves_to_a_worker_over_the_thresholds() {
        let headers = keyed_headers();
        let inputs = with_headers(&headers);
        let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        let (registry, owner) = a_keyed_owner(&policies, inputs);
        for worker in registry.get_all() {
            if worker.url() != owner.url() {
                registry.set_worker_overloaded(&worker, true);
            }
        }
        let tried = vec![owner.base_url().to_string()];
        let retry = PlacementInputs {
            tried: &tried,
            ..inputs
        };
        assert_ne!(pick(&registry, &policies, retry).url(), owner.url());
    }

    /// The lift is for regular workers: a keyed placement over a prefill pool
    /// (the HTTP PD router's token count) keeps the overload veto.
    #[test]
    fn a_session_key_over_a_prefill_pool_keeps_the_overload_veto() {
        let registry = registry_of(&[
            (
                "http://p:1",
                WorkerType::Prefill,
                ConnectionMode::Http,
                RuntimeType::Sglang,
            ),
            (
                "http://p:2",
                WorkerType::Prefill,
                ConnectionMode::Http,
                RuntimeType::Sglang,
            ),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        let headers = keyed_headers();
        let inputs = with_headers(&headers);
        let place = || {
            select_single(
                &registry,
                &policies,
                MODEL,
                RoutingPool::HttpPrefill,
                None,
                inputs,
                Stated::nothing,
            )
            .expect("a prefill worker")
        };
        let owner = place();
        registry.set_worker_overloaded(owner.worker(), true);
        assert_ne!(place().url(), owner.url());
    }

    // ---- Grand Central ----------------------------------------------------------------------

    /// What a stage heard of the leases it was told, in order.
    pub(crate) type Heard = Arc<Mutex<Vec<String>>>;

    /// A scorer that ranks every worker alike and takes every word of a
    /// lease, so the engine leases each pick under it. Where the request it
    /// ranks for states an output limit, it says `limit <tokens>` ahead of
    /// that decision's words: a request that states none adds no word.
    /// With `sides` it names the side at each end (`completed Prefill Ok
    /// 200`, `released Decode Abandoned`), for a case that holds which
    /// side of a pair was told what.
    #[derive(Debug)]
    struct Hears {
        heard: Heard,
        sides: bool,
    }

    impl Hears {
        fn note(&self, word: String) {
            self.heard.lock().expect("the stage heard").push(word);
        }

        /// The side an end is said of, where this stage names sides.
        fn side(&self, lease: &Lease) -> String {
            if self.sides {
                format!(" {:?}", lease.side)
            } else {
                String::new()
            }
        }
    }

    impl Lifecycle for Hears {
        fn hears(&self) -> EventSet {
            EventSet::LEASE
        }

        fn on_decision_issued(&self, _: &Lease, _: &Decision) {
            self.note("issued".to_owned());
        }

        fn on_dispatched(&self, _: &Lease, _: &Target, side: Side, _: u32) {
            self.note(format!("dispatched {side:?}"));
        }

        fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
            // An end nobody reported states no status, and is noted by its
            // class alone. One that states tokens is noted with the two
            // counts behind it (`completed Ok 200 in 7 out 9`), and one
            // that states a cached part with that count behind the two
            // (`completed Ok 200 in 7 out 9 cached 4`).
            let status = match outcome.status {
                0 => String::new(),
                status => format!(" {status}"),
            };
            let tokens = match (outcome.tokens_in, outcome.tokens_out) {
                (0, 0) => String::new(),
                (tokens_in, tokens_out) => format!(" in {tokens_in} out {tokens_out}"),
            };
            let cached = match outcome.tokens_cached {
                0 => String::new(),
                cached => format!(" cached {cached}"),
            };
            let side = self.side(lease);
            self.note(format!(
                "completed{side} {:?}{status}{tokens}{cached}",
                outcome.class
            ));
        }

        fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
            self.note(format!("released{} {reason:?}", self.side(lease)));
        }
    }

    impl Scorer for Hears {
        fn name(&self) -> &'static str {
            "hears"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            if facts.max_output_tokens != 0 {
                self.note(format!("limit {}", facts.max_output_tokens));
            }
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    /// Hands `policies` an engine for the life of the test process, as the
    /// gateway's start hands one.
    pub(crate) fn engine_on(policies: &PolicyRegistry, spec: AppliedSpec) {
        policies.set_engine(Box::leak(Box::new(InProcess::new(spec))));
    }

    /// [`engine_on`] with the caches the gateway's start hands its engine
    /// (`AppContext::engine_caches`): the trees of the prompts this process
    /// sent, which `policies` keeps where `document` reads the prefixes sent
    /// to each worker, over the workers of `registry`. Under a tree index
    /// the engine reads no such record of its own for a request it is
    /// named the holders of.
    fn lending_engine_on(
        policies: &PolicyRegistry,
        document: &PolicySpec,
        registry: &WorkerRegistry,
    ) {
        use crate::policies::EngineCaches;

        let spec = AppliedSpec::validate(document).expect("a valid document");
        if spec.needs().sent_prefixes {
            policies.lend_trees(document, spec.block_size(), registry);
        }
        let engine = InProcess::new(spec);
        // No later spec: this registry holds no maker of one.
        if let Some(caches) = EngineCaches::of(None, policies.lent_cell(), false) {
            engine.affinity().set_indexes(Arc::new(caches));
        }
        policies.set_engine(Box::leak(Box::new(engine)));
    }

    /// Hands `policies` an engine over a stock preset.
    fn preset_on(policies: &PolicyRegistry, preset: &str) {
        let document = PolicySpec::preset(preset).expect("a stock preset");
        engine_on(
            policies,
            AppliedSpec::validate(&document).expect("a valid document"),
        );
    }

    /// Hands `policies` an engine whose one profile ranks by [`Hears`], and
    /// what that stage heard.
    pub(crate) fn hearing_engine_on(policies: &PolicyRegistry) -> Heard {
        let heard = Heard::default();
        let kept = Arc::clone(&heard);
        let mut stages = StageRegistry::builtin();
        let hears = move || Hears {
            heard: Arc::clone(&kept),
            sides: false,
        };
        stages
            .scorer("hears", move || Box::new(hears()))
            .expect("a free name");
        let document: PolicySpec = serde_json::from_str(
            r#"{"apiVersion":"smg.policy/v1","generation":1,"profiles":{"p":{"score":["hears"],"pick":"best"}}}"#,
        )
        .expect("a policy document");
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        engine_on(policies, spec.expect("the stages hold the scorer"));
        heard
    }

    /// A filter that keeps no worker: the engine sheds a request under its
    /// name.
    #[derive(Debug)]
    struct Nobody;

    impl Filter for Nobody {
        fn name(&self) -> &'static str {
            "nobody"
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            false
        }
    }

    /// The engine's three answers that a route answers by, each as a policy
    /// spec that brings it about on a fleet whose every worker is open. For
    /// the cases of this module and of the routes.
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Refusing {
        /// The spec binds no plan of the request's kind for the model.
        Unbound,
        /// The engine refuses the decision: a scorer of the spec panics.
        Faulted,
        /// The filter named `nobody` keeps no worker.
        Nobody,
    }

    impl Refusing {
        /// Hands `policies` an engine that answers a single request so.
        pub(crate) fn single_on(self, policies: &PolicyRegistry) {
            let document = match self {
                // The pair presets bind pairs alone.
                Self::Unbound => Self::pair_presets(),
                Self::Faulted => serde_json::from_str(
                    r#"{"apiVersion":"smg.policy/v1","generation":1,"profiles":{"p":{"score":["faults"],"pick":"best"}}}"#,
                )
                .expect("a policy document"),
                Self::Nobody => {
                    let mut document = PolicySpec::preset("round_robin").expect("a stock preset");
                    for profile in document.profiles.values_mut() {
                        profile.filter.push("nobody".into());
                    }
                    document
                }
            };
            Self::apply(policies, &document);
        }

        /// Hands `policies` an engine that answers a pair so. Under
        /// `Faulted` the scorer that panics ranks the decode side, and
        /// under `Nobody` no prefill passes its profile's filter.
        pub(crate) fn pair_on(self, policies: &PolicyRegistry) {
            let document = match self {
                // A stock preset binds single requests alone.
                Self::Unbound => PolicySpec::preset("round_robin").expect("a stock preset"),
                Self::Faulted => {
                    let mut document = Self::pair_presets();
                    document.generation = 1;
                    let decode = document.profiles.get_mut("decode");
                    let decode = decode.expect("the decode side's profile");
                    decode.score = vec!["faults".into()];
                    decode.pick = "best".into();
                    document
                }
                Self::Nobody => {
                    let mut document = Self::pair_presets();
                    let prefill = document.profiles.get_mut("prefill");
                    let prefill = prefill.expect("the prefill's profile");
                    prefill.filter.push("nobody".into());
                    document
                }
            };
            Self::apply(policies, &document);
        }

        fn pair_presets() -> PolicySpec {
            PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets")
        }

        /// Turns the engine on under `document`, over the stock stages and
        /// the two that refuse.
        fn apply(policies: &PolicyRegistry, document: &PolicySpec) {
            let mut stages = StageRegistry::builtin();
            stages
                .scorer("faults", || Box::new(Faults))
                .expect("a free name");
            stages
                .filter("nobody", || Box::new(Nobody))
                .expect("a free name");
            let spec = AppliedSpec::validate_in(document, &stages, &[]);
            engine_on(policies, spec.expect("the stages hold the two that refuse"));
        }
    }

    /// One request a hearing engine placed, for a case of another module:
    /// what the stage hears, the request's load guard and the handle on its
    /// end.
    pub(crate) fn heard_request() -> (Heard, WorkerLoadGuard, RequestEnd) {
        let registry = http_registry(&["http://h:1"]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_engine_on(&policies);
        let guard = answered(&registry, &policies, PlacementInputs::default()).guard(None);
        let end = RequestEnd::of(&guard);
        (heard, guard, end)
    }

    /// With an engine handed to the registry the placement asks it, and the
    /// engine hears the request by its load guard: the dispatch where the
    /// guard is made and the end where it is dropped. A second guard and the
    /// answer's own drop tell it nothing. This document names no routing
    /// value, so the guard counts the request under its route's own key, as
    /// the guard of a classic policy that names no key does
    /// (`a_classic_answer_counts_under_its_routes_key`).
    #[test]
    fn the_engine_hears_a_placed_request_by_its_load_guard() {
        let registry = http_registry(&["http://h:1", "http://h:2"]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_engine_on(&policies);
        let said = || heard.lock().expect("the stage heard").clone();

        let placed = answered(&registry, &policies, PlacementInputs::default());
        assert_eq!(said(), ["issued"]);
        let guard = placed.guard(Some("the route's own key"));
        let counted = placed.routing_key_inflight("the route's own key");
        assert_eq!((placed.load(), counted), (1, 1));
        assert_eq!(said(), ["issued", "dispatched Single"]);

        let second = placed.guard(None);
        let worker = Arc::clone(placed.worker());
        drop(placed);
        drop(second);
        assert_eq!(worker.load(), 1);
        assert_eq!(said(), ["issued", "dispatched Single"]);

        drop(guard);
        assert_eq!(worker.load(), 0);
        assert_eq!(
            said(),
            ["issued", "dispatched Single", "completed Cancelled"],
            "the end is told at the guard's drop, with no outcome"
        );
    }

    /// A handle on a request's end is asked of the guard that keeps the
    /// engine's side: a classic guard's is empty, and so is one made ahead
    /// of its send until the send hands it the side. An empty handle asks
    /// nothing of its reporter.
    #[test]
    fn a_requests_end_is_asked_of_the_guard_that_keeps_its_side() {
        let registry = http_registry(&["http://h:1"]);
        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let placed = answered(&registry, &classic, PlacementInputs::default());
        let guard = placed.guard(None);
        let end = RequestEnd::of(&guard);
        assert!(end.is_empty(), "a classic guard keeps nothing");
        end.report(200, || panic!("nothing is asked for a classic guard"));
        placed.ended(200, || panic!("nothing is asked for a classic answer"));
        drop((guard, placed));

        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_engine_on(&policies);
        let placed = answered(&registry, &policies, PlacementInputs::default());
        let ahead = placed.ahead(None);
        assert!(
            RequestEnd::of(&ahead).is_empty(),
            "a guard made ahead keeps no side yet"
        );
        let sent = placed.sent(ahead);
        let end = RequestEnd::of(&sent);
        assert!(!end.is_empty(), "the sent guard keeps the side");
        drop(placed);
        drop(sent);
        assert_eq!(
            *heard.lock().expect("the stage heard"),
            ["issued", "dispatched Single"],
            "the end waits for the handle"
        );
        end.report(502, || false);
        drop(end);
        assert_eq!(
            *heard.lock().expect("the stage heard"),
            ["issued", "dispatched Single", "completed ConnectFailed 502"]
        );
    }

    /// An answer reports its request's end once and lets its handle go
    /// there: the end is heard at the guard's drop while the answer still
    /// stands, with the status reported, and a second report says nothing.
    #[test]
    fn an_answer_reports_its_requests_end_and_lets_its_handle_go() {
        let registry = http_registry(&["http://h:1"]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_engine_on(&policies);
        let said = || heard.lock().expect("the stage heard").clone();

        let placed = answered(&registry, &policies, PlacementInputs::default());
        let guard = placed.guard_keeping_end(None);
        placed.ended(500, || true);
        assert_eq!(
            said(),
            ["issued", "dispatched Single"],
            "the guard still stands"
        );
        drop(guard);
        assert_eq!(
            said(),
            ["issued", "dispatched Single", "completed ServerError 500"],
            "the answer holds no end back behind its report"
        );
        placed.ended(200, || panic!("the answer's handle is gone"));
        drop(placed);
        assert_eq!(said().len(), 3, "one end a request");
    }

    /// An answer keeps a handle on its request's end only where its route
    /// made the guard by the keeping call. Behind [`Placed::guard`] it holds
    /// no end back, and a report through it says nothing.
    #[test]
    fn an_answer_keeps_no_handle_behind_a_plain_guard() {
        let registry = http_registry(&["http://h:1"]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_engine_on(&policies);

        let placed = answered(&registry, &policies, PlacementInputs::default());
        let guard = placed.guard(None);
        placed.ended(200, || panic!("the answer keeps no handle"));
        drop(guard);
        assert_eq!(
            *heard.lock().expect("the stage heard"),
            ["issued", "dispatched Single", "completed Cancelled"],
            "the end is told at the guard's drop, while the answer stands"
        );
        drop(placed);
    }

    /// Through the answer only a sent request is reported: an answer whose
    /// guard was never made has no handle, and its drop is a release.
    #[test]
    fn an_answer_that_was_never_sent_reports_nothing() {
        let registry = http_registry(&["http://h:1"]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_engine_on(&policies);

        let placed = answered(&registry, &policies, PlacementInputs::default());
        placed.ended(502, || panic!("an unsent request has no end to report"));
        drop(placed);
        assert_eq!(
            *heard.lock().expect("the stage heard"),
            ["issued", "released Abandoned"]
        );
    }

    /// Under a stock document, none of whose stages takes an end, nothing is
    /// asked or classed for a report, through the answer or through the guard.
    #[test]
    fn nothing_is_classed_where_no_stage_takes_an_end() {
        let registry = http_registry(&["http://h:1"]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        preset_on(&policies, "round_robin");

        let placed = answered(&registry, &policies, PlacementInputs::default());
        let guard = placed.guard_keeping_end(None);
        RequestEnd::of(&guard).report(200, || panic!("no stage takes this end"));
        placed.ended(200, || panic!("no stage takes this end"));
    }

    /// An answer of the engine that no guard was made from gives its lease
    /// up where it is dropped.
    #[test]
    fn an_answer_of_the_engine_that_no_guard_took_is_released() {
        let registry = http_registry(&["http://h:1"]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_engine_on(&policies);
        drop(answered(&registry, &policies, PlacementInputs::default()));
        assert_eq!(
            *heard.lock().expect("the stage heard"),
            ["issued", "released Abandoned"]
        );
    }

    /// What a route states for the engine alone reaches the engine's request
    /// through each single-worker front: the output limit the request states
    /// is the limit its decision reads, and the call that states it is made
    /// once a placement. A classic placement never makes the call.
    #[test]
    fn the_engine_reads_the_output_limit_a_single_request_states() {
        let registry = http_registry(&["http://h:1", "http://h:2"]);
        let pool = RoutingPool::HttpRegular;
        let inputs = PlacementInputs::default();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_engine_on(&policies);
        let stated = std::cell::Cell::new(0);
        let limit = |tokens: u32| {
            let stated = &stated;
            move || {
                stated.set(stated.get() + 1);
                Stated::of_limit(Some(tokens))
            }
        };

        let snapshot = registry.get_routing_snapshot(MODEL);
        drop(select_single(&registry, &policies, MODEL, pool, None, inputs, limit(64)).unwrap());
        drop(
            OwnPlacer(policies.engine())
                .select_single_of(
                    &registry,
                    &policies,
                    MODEL,
                    &snapshot,
                    pool,
                    None,
                    inputs,
                    limit(65),
                    None,
                )
                .unwrap(),
        );
        // A request that states none adds no word.
        drop(
            select_single(
                &registry,
                &policies,
                MODEL,
                pool,
                None,
                inputs,
                Stated::nothing,
            )
            .unwrap(),
        );
        let released = "released Abandoned";
        assert_eq!(
            *heard.lock().expect("the stage heard"),
            ["limit 64", "issued", released, "limit 65", "issued", released, "issued", released]
        );
        assert_eq!(stated.get(), 2, "one call a placement the engine decided");

        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let unread = || -> Stated { panic!("a classic placement is handed nothing of it") };
        assert!(select_single(&registry, &classic, MODEL, pool, None, inputs, unread).is_ok());
        assert!(OwnPlacer(classic.engine())
            .select_single_of(
                &registry, &classic, MODEL, &snapshot, pool, None, inputs, unread, None,
            )
            .is_ok());
        let pairs = one_pair();
        let index = pairs_of(&pairs, &classic);
        let unread = || -> Stated { panic!("a classic pair is handed nothing of it") };
        assert!(
            select_pair(&pairs, &classic, MODEL, &index, None, None, inputs, unread, None).is_ok()
        );
    }

    /// Under a document whose `has-room` names the request's output limit,
    /// the limit a route states reserves room for the answer: a worker the
    /// answer would fill is passed over for one that holds it. A request
    /// that states no limit reserves none and takes its turn on both.
    #[test]
    fn a_stated_output_limit_reserves_room_under_a_rule_that_names_it() {
        let registry = http_registry(&["http://h:1", "http://h:2"]);
        let pool = RoutingPool::HttpRegular;
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        // A worker holds 100 a request in flight and the answer's limit, and
        // has room up to 150.
        let document: PolicySpec = serde_json::from_str(
            r#"{"apiVersion":"smg.policy/v1","generation":1,"profiles":{"p":{
                "filter":[{"has-room":{"used":{"candidate.in_flight":100,"request.max_output_tokens":1},"capacity":150}}],
                "pick":"round-robin"}}}"#,
        )
        .expect("a policy document");
        engine_on(
            &policies,
            AppliedSpec::validate(&document).expect("a valid document"),
        );
        let place = |tokens: u32| {
            let stated = move || Stated::of_limit(Some(tokens));
            let inputs = PlacementInputs::default();
            select_single(&registry, &policies, MODEL, pool, None, inputs, stated)
                .expect("a worker is selectable")
        };

        // One worker holds a request.
        let busy = place(0);
        let _held = busy.guard(None);
        assert_eq!(busy.load(), 1);

        // An answer of up to 100 tokens fits the idle worker alone.
        for _ in 0..4 {
            assert_ne!(place(100).url(), busy.url(), "the busy worker has no room");
        }
        // With no limit stated both have room, and the turn visits both.
        let taken: std::collections::HashSet<String> =
            (0..4).map(|_| place(0).url().to_owned()).collect();
        assert_eq!(
            taken.len(),
            2,
            "a request that states no limit reserves none"
        );
    }

    /// A scorer that panics where the engine asks it: the engine refuses
    /// that decision as its own fault.
    #[derive(Debug)]
    struct Faults;

    impl Lifecycle for Faults {
        fn hears(&self) -> EventSet {
            EventSet::LEASE
        }
    }

    impl Scorer for Faults {
        fn name(&self) -> &'static str {
            "faults"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            _: &mut [f32],
        ) -> TieBand {
            panic!("the test's own stage fails")
        }
    }

    /// A decision the engine refuses is the engine's own fault, not the
    /// fleet's state. The placement answers no worker and says so in its
    /// miss, and writes the refusal at `warn` with the model and the
    /// engine's reason. A single route answers it a 500 under its own code,
    /// marked terminal for the retry layer and with no retry hint, on a
    /// pool whose every worker is open. Judged from the pool, it read as
    /// every worker unavailable, with a retry hint. The gateway's own
    /// selection has no like case: it has no engine to refuse.
    #[test]
    fn a_decision_the_engine_refuses_is_written_at_warn() {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
        let registry = http_registry(&["http://h:1", "http://h:2"]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        Refusing::Faulted.single_on(&policies);

        let placed = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        );
        let miss = placed.expect_err("a refused decision places no worker");
        assert_eq!(miss, SingleMiss::Unnamed(Unnamed::Refused));
        let failure = single_failure(&registry, MODEL, RoutingPool::HttpRegular, None, miss);
        let refusal = match failure {
            PlacementFailure::DecisionFailed(refusal) => refusal,
            other => panic!("{other:?}"),
        };
        assert_eq!(refusal.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            DECISION_FAILED_CODE
        );
        assert!(refusal.headers().get(RETRY_AFTER).is_none());
        assert!(!is_retryable_response(&refusal));
        let lines = lines.lock().unwrap();
        let refused: Vec<_> = lines
            .iter()
            .filter(|line| line.contains("message=Grand Central refused a decision"))
            .collect();
        assert_eq!(refused.len(), 1, "{lines:?}");
        for expected in ["model_id=\"m\"", "refused=Faulted", "suppressed=0"] {
            assert!(
                refused[0].contains(expected),
                "{expected} missing from {:?}",
                refused[0]
            );
        }
    }

    /// The fronts' answer is as large with a miss in it as it was with
    /// none: a placement, the gateway's own or the engine's, writes no word
    /// more for it. The miss is two words.
    #[test]
    fn the_fronts_answer_keeps_its_size_with_a_miss_in_it() {
        assert_eq!(size_of::<SingleMiss>(), 2 * size_of::<usize>());
        assert_eq!(
            size_of::<Result<Placed, SingleMiss>>(),
            size_of::<Option<Placed>>()
        );
    }

    /// A miss holds what a route answers by, of the engine's answer. A
    /// decline under `binding` is a spec that binds no plan, and one under
    /// `profile-override` a name the binding cannot take. A decision the
    /// engine refused is that. Every other shed keeps its name for the
    /// refusal's line, a decline under another name among them. Any other
    /// answer says nothing, as the gateway's own selection says nothing of
    /// a miss (`select_among`, in this file).
    #[test]
    fn a_miss_holds_what_a_route_answers_by_of_the_engines_answer() {
        let shed = |reason, emptied_by| {
            SingleMiss::of(&Unplaced::Shed {
                reason,
                emptied_by,
                retry_after_secs: 1,
                side: None,
            })
        };
        let unbound = SingleMiss::Unnamed(Unnamed::Unbound);
        assert_eq!(shed(ShedReason::PolicyDeclined, BINDING), unbound);
        let profile = SingleMiss::Unnamed(Unnamed::Profile);
        assert_eq!(shed(ShedReason::PolicyDeclined, PROFILE_OVERRIDE), profile);
        let named = SingleMiss::Shed("a-picker");
        assert_eq!(shed(ShedReason::PolicyDeclined, "a-picker"), named);
        let target = SingleMiss::Shed(TARGET_WORKER);
        assert_eq!(shed(ShedReason::NoEndpoints, TARGET_WORKER), target);
        assert_eq!(
            shed(ShedReason::NoEndpoints, "health"),
            SingleMiss::Shed("health")
        );
        // A shed under `binding` for another reason is no unbound plan.
        assert_eq!(
            shed(ShedReason::NoEndpoints, BINDING),
            SingleMiss::Shed(BINDING)
        );
        assert_eq!(SingleMiss::of(&Unplaced::NoWorkers), SingleMiss::UNSAID);
        assert_eq!(SingleMiss::of(&Unplaced::Queued), SingleMiss::UNSAID);
        let refused = Unplaced::Refused(DecisionRefused::PairSide);
        assert_eq!(
            SingleMiss::of(&refused),
            SingleMiss::Unnamed(Unnamed::Refused)
        );
    }

    /// The one function's order for a single route. A pool nobody is in
    /// keeps its answer under every miss, as the gateway's own selection
    /// answers a model nobody serves (`failure_from`, in this file). Then
    /// the engine's own verdict, judged from no pool: no plan bound, or a
    /// decision it refused. The gateway's own selection has no like case
    /// for either: it reads no spec, and it has no engine to refuse. Then
    /// the pool's state, where a miss that says nothing answers what
    /// `failure_from` answers, and a shed's name stands on the verdict of a
    /// pool that is neither empty nor shed whole for overload. A pool shed
    /// whole for overload keeps its shed, whatever the engine named. The
    /// engine's own verdict stands ahead of each state: over an open pool,
    /// over one that is down and over one shed whole for overload.
    #[test]
    fn a_single_miss_is_judged_behind_an_empty_pool_and_ahead_of_the_pools_state() {
        let registry = http_registry(&["http://h:1", "http://h:2"]);
        let pool = candidates(&registry, MODEL, RoutingPool::HttpRegular, None);
        let pool = pool.as_slice();
        let unbound = SingleMiss::Unnamed(Unnamed::Unbound);
        let refused = SingleMiss::Unnamed(Unnamed::Refused);
        let shed = SingleMiss::Shed("a-filter");
        for miss in [SingleMiss::UNSAID, unbound, refused, shed] {
            let verdict = miss_failure(miss, &[], MODEL, false);
            assert!(
                matches!(verdict, PlacementFailure::NoCandidates),
                "{miss:?}: {verdict:?}"
            );
        }
        let verdict = miss_failure(SingleMiss::UNSAID, pool, MODEL, false);
        assert!(
            matches!(verdict, PlacementFailure::Unavailable),
            "{verdict:?}"
        );
        let verdict = miss_failure(shed, pool, MODEL, false);
        assert!(
            matches!(verdict, PlacementFailure::ShedUnder("a-filter")),
            "{verdict:?}"
        );
        let refusal = match miss_failure(unbound, pool, MODEL, false) {
            PlacementFailure::NoPlanBound(refusal) => refusal,
            other => panic!("{other:?}"),
        };
        assert_eq!(refusal.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(
            refusal_reason(&refusal),
            Some("the policy spec in force binds no single-request plan for model 'm'")
        );
        let verdict = miss_failure(refused, pool, MODEL, false);
        assert!(
            matches!(verdict, PlacementFailure::DecisionFailed(_)),
            "{verdict:?}"
        );
        // The engine's own verdict, whatever the pool's state and the shed's
        // switch.
        let engines_own = |state: &str, shedding: bool| {
            let verdict = miss_failure(unbound, pool, MODEL, shedding);
            assert!(
                matches!(verdict, PlacementFailure::NoPlanBound(_)),
                "{state}: {verdict:?}"
            );
            let verdict = miss_failure(refused, pool, MODEL, shedding);
            assert!(
                matches!(verdict, PlacementFailure::DecisionFailed(_)),
                "{state}: {verdict:?}"
            );
        };
        for worker in registry.get_all() {
            worker.set_status(WorkerStatus::NotReady);
        }
        engines_own("a pool that is down", false);
        let verdict = miss_failure(SingleMiss::UNSAID, pool, MODEL, false);
        assert!(
            matches!(verdict, PlacementFailure::Unavailable),
            "{verdict:?}"
        );
        let verdict = miss_failure(shed, pool, MODEL, false);
        assert!(
            matches!(verdict, PlacementFailure::ShedUnder("a-filter")),
            "{verdict:?}"
        );
        for worker in registry.get_all() {
            worker.set_status(WorkerStatus::Ready);
            registry.set_worker_overloaded(&worker, true);
        }
        engines_own("a pool overloaded whole", true);
        for miss in [SingleMiss::UNSAID, shed] {
            let verdict = miss_failure(miss, pool, MODEL, true);
            assert!(
                matches!(verdict, PlacementFailure::AllOverloaded(_)),
                "{miss:?}: {verdict:?}"
            );
        }
        assert_eq!(
            shed_under("a-filter", None),
            "Grand Central shed the request under a-filter"
        );
        assert_eq!(
            shed_under("a-filter", Some("prefill")),
            "Grand Central shed the pair under a-filter, answered for its prefill side"
        );
    }

    /// The client's words for a decision the engine refused name the model
    /// and whose fault it is. They say nothing of a worker: a retry's
    /// decision can fail behind an attempt that asked one.
    #[tokio::test]
    async fn a_refused_decisions_answer_says_whose_fault_it_is() {
        let body = json_of(decision_failed("m")).await;
        assert_eq!(
            body["error"]["message"],
            "Grand Central made no decision for model 'm'. The fault is the gateway's own."
        );
    }

    /// A single request that the policy spec in force binds no plan for is
    /// refused as that, on a pool whose every worker is open: the engine
    /// declines it under `binding`, the placement says so in its miss, and
    /// a route answers the 501 of an unbound plan with no retry hint.
    /// Judged from the pool, it read as every worker unavailable, with a
    /// retry hint, on a fleet with nobody down. A model nobody serves keeps
    /// its answer under the same spec. The gateway's own selection has no
    /// like case: it reads no spec.
    #[test]
    fn a_single_request_the_spec_binds_no_plan_for_is_refused_as_that_on_an_open_pool() {
        let registry = http_registry(&["http://h:1", "http://h:2"]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        Refusing::Unbound.single_on(&policies);
        let placed = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        );
        let miss = placed.expect_err("no single-request plan binds the model");
        assert_eq!(miss, SingleMiss::Unnamed(Unnamed::Unbound));
        let failure = single_failure(&registry, MODEL, RoutingPool::HttpRegular, None, miss);
        let refusal = match failure {
            PlacementFailure::NoPlanBound(refusal) => refusal,
            other => panic!("{other:?}"),
        };
        assert_eq!(refusal.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            NO_PLAN_BOUND_CODE
        );
        assert!(refusal.headers().get(RETRY_AFTER).is_none());
        let nobody = select_single(
            &registry,
            &policies,
            "a-model-nobody-serves",
            RoutingPool::HttpRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        );
        let miss = nobody.expect_err("nobody serves the model");
        let pool = RoutingPool::HttpRegular;
        let failure = single_failure(&registry, "a-model-nobody-serves", pool, None, miss);
        assert!(
            matches!(failure, PlacementFailure::NoCandidates),
            "{failure:?}"
        );
    }

    /// A stage of the spec that keeps nobody, on a pool whose every worker
    /// is open: the engine sheds the request under the stage's name, the
    /// placement keeps the name in its miss, and the route's verdict
    /// carries it for the refusal's line. The client reads the pool's
    /// answer of today. The gateway's own selection names a policy that
    /// picked nobody on a pair's route alone (`pair_failure`, in
    /// `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`):
    /// on a single route it has no like case.
    #[test]
    fn a_stage_that_keeps_nobody_is_named_on_a_single_routes_verdict() {
        let registry = http_registry(&["http://h:1", "http://h:2"]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        Refusing::Nobody.single_on(&policies);
        let placed = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        );
        let miss = placed.expect_err("no worker passes the filter");
        assert_eq!(miss, SingleMiss::Shed("nobody"));
        let failure = single_failure(&registry, MODEL, RoutingPool::HttpRegular, None, miss);
        assert!(
            matches!(failure, PlacementFailure::ShedUnder("nobody")),
            "{failure:?}"
        );
    }

    /// The guard of an engine's answer counts the request under the routing
    /// value the engine names, whatever key its route reads. The document
    /// here reads the value from the body's own id, which the engine keeps
    /// in the clear. The value keeps its worker.
    #[test]
    fn the_engines_routing_value_counts_the_request_on_its_worker() {
        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let mut document = PolicySpec::preset("consistent_hashing").expect("a stock preset");
        let mut source = KeySourceSpec::default();
        source.rid = true;
        document.bindings[0].routing_key = Some(RoutingKeySpec::of(vec![source]));
        let spec = AppliedSpec::validate(&document);
        engine_on(&policies, spec.expect("a valid document"));
        let keyed = PlacementInputs {
            rid: Some("conversation-1"),
            ..Default::default()
        };
        let placed = answered(&registry, &policies, keyed);
        let guard = placed.guard(Some("the route's own key"));
        let under = |key: &str| placed.routing_key_inflight(key);
        assert_eq!(placed.load(), 1);
        assert_eq!(
            (under("conversation-1"), under("the route's own key")),
            (1, 0)
        );
        for _ in 0..4 {
            assert_eq!(pick(&registry, &policies, keyed).url(), placed.url());
        }
        drop(guard);
        assert_eq!((placed.load(), placed.routing_key_load()), (0, 0));
    }

    /// A classic policy's answer makes the guard a route made before: under
    /// the route's own key, and with nothing kept.
    #[test]
    fn a_classic_answer_counts_under_its_routes_key() {
        let registry = http_registry(&["http://h:1"]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let placed = answered(&registry, &policies, PlacementInputs::default());
        let guard = placed.guard(Some("the route's own key"));
        assert_eq!((placed.load(), placed.routing_key_load()), (1, 1));
        let worker = Arc::clone(placed.worker());
        drop(guard);
        let moved = placed.into_guard(None);
        assert_eq!((worker.load(), worker.routing_key_load()), (1, 0));
        drop(moved);
        assert_eq!(worker.load(), 0);
    }

    /// Under the engine the part of a pool on a retry's pinned wire is
    /// placed over the pool's own list, held to by the retry's demand.
    /// Every worker on the wire takes requests and no other worker does.
    /// The list's turn is the pool's: a request placed over the pool whole,
    /// by the snapshot its route read, gives each worker its exact turn. A
    /// pool none of whose workers is ready has no answer.
    #[test]
    fn the_engine_places_a_retrys_wire_over_the_pools_own_list() {
        let registry = registry_with(&[
            ("http://s:1", ConnectionMode::Http, RuntimeType::Sglang),
            ("http://v:1", ConnectionMode::Http, RuntimeType::Vllm),
            ("http://v:2", ConnectionMode::Http, RuntimeType::Vllm),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        preset_on(&policies, "round_robin");
        let pool = RoutingPool::HttpRegular;

        let pinned = WireConstraint {
            runtime: RuntimeType::Vllm,
            connection: ConnectionMode::Http,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
        };
        let mut on_wire = BTreeMap::new();
        let inputs = PlacementInputs::default();
        for _ in 0..16 {
            let placed = select_single(
                &registry,
                &policies,
                MODEL,
                pool,
                Some(pinned),
                inputs,
                Stated::nothing,
            );
            let placed = placed.expect("a ready worker on the wire");
            *on_wire.entry(placed.url().to_owned()).or_insert(0) += 1;
        }
        let on_wire: Vec<String> = on_wire.into_keys().collect();
        assert_eq!(on_wire, ["http://v:1", "http://v:2"]);

        // The request's own rule holds beside the wire: where it refuses
        // one of the wire's two workers, the other takes every request.
        let refuses_one = |worker: &dyn Worker| worker.url() != "http://v:2";
        let ruled = PlacementInputs {
            candidate_filter: Some(&refuses_one),
            ..Default::default()
        };
        for _ in 0..8 {
            let placed = select_single(
                &registry,
                &policies,
                MODEL,
                pool,
                Some(pinned),
                ruled,
                Stated::nothing,
            );
            let placed = placed.expect("the wire's other worker");
            assert_eq!(placed.url(), "http://v:1");
        }

        let snapshot = registry.get_routing_snapshot(MODEL);
        let mut turns = BTreeMap::new();
        for _ in 0..9 {
            let placed = OwnPlacer(policies.engine()).select_single_of(
                &registry,
                &policies,
                MODEL,
                &snapshot,
                pool,
                None,
                inputs,
                Stated::nothing,
                None,
            );
            let placed = placed.expect("a ready candidate");
            *turns.entry(placed.url().to_owned()).or_insert(0) += 1;
        }
        assert_eq!(turns.into_values().collect::<Vec<_>>(), [3, 3, 3]);

        for worker in &registry.get_all() {
            worker.set_status(WorkerStatus::NotReady);
        }
        assert!(select_single(
            &registry,
            &policies,
            MODEL,
            pool,
            None,
            inputs,
            Stated::nothing
        )
        .is_err());
    }

    /// The wire a request is pinned to, of `runtime` over `connection`.
    fn pinned_to(runtime: RuntimeType, connection: ConnectionMode) -> WireConstraint {
        WireConstraint {
            runtime,
            connection,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
        }
    }

    /// A request pinned to a wire is decided once: its demand holds the
    /// engine to the workers on the wire ahead of every stage, so no
    /// decision names a worker the request can not be sent to and none is
    /// given up. The wire's one worker stands behind fifteen others here,
    /// past the four picks of one decision over the whole list: held to the
    /// wire by the route's rule alone, such a decision is given up and the
    /// request decided again, and a decision that is given up keeps what
    /// its stages wrote as they decided. A first attempt its route pins is
    /// such a request, as the gRPC route pins a scoring request and one
    /// that names an adapter
    /// (`routers/grpc/common/stages/worker_selection.rs:486-496` at main
    /// `30f636706`). So is a retry pinned to its retained plan's wire.
    #[test]
    fn the_engine_decides_a_pinned_request_once_among_the_workers_on_its_wire() {
        let others: Vec<String> = (1..=15).map(|at| format!("http://s:{at}")).collect();
        let mut workers: Vec<_> = others
            .iter()
            .map(|url| (url.as_str(), ConnectionMode::Http, RuntimeType::Sglang))
            .collect();
        workers.push(("http://v:1", ConnectionMode::Http, RuntimeType::Vllm));
        let registry = registry_with(&workers);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_engine_on(&policies);
        let pool = RoutingPool::HttpRegular;
        let wire = Some(pinned_to(RuntimeType::Vllm, ConnectionMode::Http));
        let tried = ["http://v:1".to_owned()];
        let retry = PlacementInputs {
            tried: &tried,
            ..Default::default()
        };
        for inputs in [PlacementInputs::default(), retry].repeat(8) {
            let placed = select_single(
                &registry,
                &policies,
                MODEL,
                pool,
                wire,
                inputs,
                Stated::nothing,
            );
            assert_eq!(placed.expect("the wire's worker").url(), "http://v:1");
        }
        assert_eq!(
            *heard.lock().expect("the stage heard"),
            ["issued", "released Abandoned"].repeat(16),
            "one decision a request, and none given up"
        );
    }

    /// A first attempt pinned to a wire that every worker of its list is on
    /// is answered what a plain request is answered: each worker in its
    /// turn. A classic placement narrows such a pool to the pool itself
    /// ([`candidates`]) and takes its policy's turn over it. The engine
    /// takes the list's own turn for both, so a plain request and a pinned
    /// one by turns go round the list once between them.
    #[test]
    fn a_pinned_first_attempt_over_its_own_wire_is_answered_as_a_plain_one() {
        let registry = registry_with(&[
            ("grpc://g:1", ConnectionMode::Grpc, RuntimeType::Sglang),
            ("grpc://g:2", ConnectionMode::Grpc, RuntimeType::Sglang),
            ("grpc://g:3", ConnectionMode::Grpc, RuntimeType::Sglang),
        ]);
        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let engine = PolicyRegistry::new(PolicyConfig::RoundRobin);
        preset_on(&engine, "round_robin");
        let pool = RoutingPool::GrpcPipelineRegular;
        let wire = Some(pinned_to(RuntimeType::Sglang, ConnectionMode::Grpc));
        let turn = |policies: &PolicyRegistry, wire: Option<WireConstraint>| {
            let inputs = PlacementInputs::default();
            let placed = select_single(
                &registry,
                policies,
                MODEL,
                pool,
                wire,
                inputs,
                Stated::nothing,
            );
            placed.expect("a ready worker").url().to_owned()
        };
        for policies in [&classic, &engine] {
            for wire in [None, wire] {
                let mut turns = BTreeMap::new();
                for _ in 0..9 {
                    *turns.entry(turn(policies, wire)).or_insert(0) += 1;
                }
                assert_eq!(turns.into_values().collect::<Vec<_>>(), [3, 3, 3]);
            }
        }
        let seen: Vec<String> = (0..12)
            .map(|at| turn(&engine, if at % 2 == 0 { None } else { wire }))
            .collect();
        for at in 3..seen.len() {
            assert_eq!(seen[at], seen[at - 3], "the turns go round: {seen:?}");
        }
        assert_ne!(seen[0], seen[1], "{seen:?}");
        assert_ne!(seen[1], seen[2], "{seen:?}");
    }

    /// The engine keeps a pinned retry on the workers a classic placement
    /// narrows the pool to
    /// (`a_pinned_wire_narrows_to_its_runtime_and_transport`): those of the
    /// wire's runtime and of its transport, whichever of the two the others
    /// differ by. A wire no worker of the pool is on has no answer under
    /// either.
    #[test]
    fn the_engine_keeps_a_pinned_retry_on_its_runtime_and_transport() {
        let registry = registry_with(&[
            ("grpc://g:1", ConnectionMode::Grpc, RuntimeType::Sglang),
            ("grpc://g:2", ConnectionMode::Grpc, RuntimeType::Vllm),
            ("zmq://z:1", ConnectionMode::Zmq, RuntimeType::Vllm),
        ]);
        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let engine = PolicyRegistry::new(PolicyConfig::RoundRobin);
        preset_on(&engine, "round_robin");
        let pool = RoutingPool::GrpcPipelineRegular;
        for policies in [&classic, &engine] {
            let placed_on = |wire: WireConstraint| {
                let mut seen = std::collections::BTreeSet::new();
                for _ in 0..6 {
                    let inputs = PlacementInputs::default();
                    let wire = Some(wire);
                    let placed = select_single(
                        &registry,
                        policies,
                        MODEL,
                        pool,
                        wire,
                        inputs,
                        Stated::nothing,
                    );
                    seen.insert(placed.ok().map(|placed| placed.url().to_owned()));
                }
                seen.into_iter().collect::<Vec<_>>()
            };
            let only = |url: &str| [Some(url.to_owned())];
            let (grpc, zmq) = (ConnectionMode::Grpc, ConnectionMode::Zmq);
            assert_eq!(
                placed_on(pinned_to(RuntimeType::Vllm, grpc)),
                only("grpc://g:2")
            );
            assert_eq!(
                placed_on(pinned_to(RuntimeType::Sglang, grpc)),
                only("grpc://g:1")
            );
            assert_eq!(placed_on(pinned_to(RuntimeType::Sglang, zmq)), [None]);
            assert_eq!(placed_on(pinned_to(RuntimeType::Trtllm, grpc)), [None]);
        }
    }

    /// A pinned request that names its worker by a number counts the
    /// workers on its wire, as a classic placement counts them over the
    /// pool it narrowed to the wire ([`candidates`]): a worker of another
    /// runtime among them takes no number, and a number past the wire's
    /// workers names nobody. The engine counts the workers that meet the
    /// request's demand.
    #[test]
    fn a_pinned_request_that_names_its_worker_counts_the_workers_on_its_wire() {
        let registry = registry_with(&[
            ("grpc://v:1", ConnectionMode::Grpc, RuntimeType::Vllm),
            ("grpc://s:1", ConnectionMode::Grpc, RuntimeType::Sglang),
            ("grpc://v:2", ConnectionMode::Grpc, RuntimeType::Vllm),
            ("grpc://s:2", ConnectionMode::Grpc, RuntimeType::Sglang),
        ]);
        let classic = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        let engine = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        preset_on(&engine, "consistent_hashing");
        let pool = RoutingPool::GrpcPipelineRegular;
        let wire = Some(pinned_to(RuntimeType::Sglang, ConnectionMode::Grpc));
        let named = |policies: &PolicyRegistry, number: usize| {
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-target-worker", number.to_string().parse().unwrap());
            let inputs = PlacementInputs {
                headers: Some(&headers),
                ..Default::default()
            };
            let placed = select_single(
                &registry,
                policies,
                MODEL,
                pool,
                wire,
                inputs,
                Stated::nothing,
            );
            placed.ok().map(|placed| placed.url().to_owned())
        };
        let by_classic: Vec<_> = (0..3).map(|number| named(&classic, number)).collect();
        let mut on_wire = by_classic[..2].to_vec();
        on_wire.sort();
        let sglang = ["grpc://s:1", "grpc://s:2"].map(|url| Some(url.to_owned()));
        assert_eq!(on_wire, sglang, "the wire's two workers, each by a number");
        assert_eq!(by_classic[2], None, "the wire has two workers");
        let by_engine: Vec<_> = (0..3).map(|number| named(&engine, number)).collect();
        assert_eq!(by_engine, by_classic, "the engine counts as classic does");
    }

    /// A pinned request whose own rule takes only workers off its wire has
    /// no worker, under a classic placement and under the engine alike. A
    /// classic placement narrows the pool to the wire, and the rule
    /// refuses what is left. The engine sheds the request under its
    /// demand, which the workers the rule takes all fail: with the wire
    /// wrapped around the rule it was shed under the rule's own name. The
    /// selection answers no worker either way, and its caller judges the
    /// miss from the pools. The rule alone and the wire alone each keep
    /// their workers.
    #[test]
    fn a_pinned_request_whose_rule_takes_only_workers_off_its_wire_has_no_worker() {
        let registry = registry_with(&[
            ("grpc://v:1", ConnectionMode::Grpc, RuntimeType::Vllm),
            ("grpc://s:1", ConnectionMode::Grpc, RuntimeType::Sglang),
            ("grpc://s:2", ConnectionMode::Grpc, RuntimeType::Sglang),
        ]);
        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let engine = PolicyRegistry::new(PolicyConfig::RoundRobin);
        preset_on(&engine, "round_robin");
        let pool = RoutingPool::GrpcPipelineRegular;
        let wire = Some(pinned_to(RuntimeType::Sglang, ConnectionMode::Grpc));
        let off_wire = |worker: &dyn Worker| worker.url() == "grpc://v:1";
        for policies in [&classic, &engine] {
            let placed = |wire: Option<WireConstraint>, ruled: bool| {
                let inputs = PlacementInputs {
                    candidate_filter: ruled.then_some(&off_wire as CandidateFilter<'_>),
                    ..Default::default()
                };
                let placed = select_single(
                    &registry,
                    policies,
                    MODEL,
                    pool,
                    wire,
                    inputs,
                    Stated::nothing,
                );
                placed.ok().map(|placed| placed.url().to_owned())
            };
            for _ in 0..4 {
                assert_eq!(
                    placed(wire, true),
                    None,
                    "the rule's worker is off the wire"
                );
            }
            assert_eq!(placed(None, true).as_deref(), Some("grpc://v:1"));
            let on_wire = placed(wire, false).expect("a worker of the wire");
            assert!(on_wire.starts_with("grpc://s:"), "{on_wire}");
        }
    }

    /// The engine answers a pinned pair as a classic placement does where
    /// a side has nobody on the wire. The engine sheds such a pair under
    /// its demand, and the gateway judges the miss from its own pools: the
    /// decode's role where the prefills have a worker on the wire
    /// (`a_pinned_pair_keeps_the_retained_runtime_and_transport`), the
    /// prefill's where neither side has one, with the pool's own verdict
    /// and no shed over another wire's overloaded worker
    /// (`a_pool_with_no_worker_on_the_pinned_wire_keeps_its_verdict_under_a_filter`).
    /// The engine's verdict carries the name it shed the pair under, for
    /// the refusal's line, and the client reads the same under both.
    #[test]
    fn the_engine_answers_a_pair_with_nobody_on_its_wire_as_classic_does() {
        let pair_engine_on = |policies: &PolicyRegistry| {
            let document = PolicySpec::pair_presets("round_robin", "round_robin");
            let spec = AppliedSpec::validate(&document.expect("the pair presets"));
            engine_on(policies, spec.expect("a valid document"));
        };
        // Same runtime on both pools, but the only decode worker speaks ZMQ.
        let registry = registry_of(&[
            (
                "grpc://p:1",
                WorkerType::Prefill,
                ConnectionMode::Grpc,
                RuntimeType::Sglang,
            ),
            (
                "zmq://d:1",
                WorkerType::Decode,
                ConnectionMode::Zmq,
                RuntimeType::Sglang,
            ),
        ]);
        let by_type = |worker_type: WorkerType| -> Vec<Arc<dyn Worker>> {
            registry
                .get_all()
                .into_iter()
                .filter(|w| *w.worker_type() == worker_type)
                .collect()
        };
        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let engine = PolicyRegistry::new(PolicyConfig::RoundRobin);
        pair_engine_on(&engine);
        // The pool's verdict, with the name the engine shed the pair under
        // where it shed one.
        let word_of = |failure: &PairFailure| match failure.verdict {
            PlacementFailure::Unavailable => None,
            PlacementFailure::ShedUnder(name) => Some(name),
            ref other => panic!("{other:?}"),
        };
        for (policies, name) in [(&classic, None), (&engine, Some("wires"))] {
            // Built from raw pools, as a caller with its own candidate
            // lists would.
            let pairs = PdPairIndex::build(
                by_type(WorkerType::Prefill).into(),
                by_type(WorkerType::Decode).into(),
                PdWire::Http,
                policies.pd_pairing_mode(),
            );
            let place = |wire: Option<WireConstraint>| {
                let inputs = PlacementInputs::default();
                select_pair(
                    &registry,
                    policies,
                    MODEL,
                    &pairs,
                    wire,
                    None,
                    inputs,
                    Stated::nothing,
                    None,
                )
            };
            assert!(place(None).is_ok(), "unpinned, the pair stands");
            let failure = place(Some(pinned_to(RuntimeType::Sglang, ConnectionMode::Grpc)))
                .err()
                .expect("the retained transport has no decode worker");
            assert_eq!(failure.role, WorkerRole::Decode);
            assert_eq!(word_of(&failure), name);
        }

        // The retry's plan was built for a runtime none of the workers
        // run, and the one prefill its filter keeps is over its thresholds
        // under a gateway that sheds.
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let p1 = registry.get_by_url("grpc://p:1").expect("registered");
        registry.set_worker_overloaded(&p1, true);
        registry.set_overload_shed(true);
        let only_p1 = |w: &dyn Worker| w.url() == "grpc://p:1";
        let engine = PolicyRegistry::new(PolicyConfig::RoundRobin);
        pair_engine_on(&engine);
        for (policies, name) in [(&classic, None), (&engine, Some("wires"))] {
            let failure = select_pair(
                &registry,
                policies,
                MODEL,
                &pairs_of(&registry, policies),
                Some(pinned_to(RuntimeType::Sglang, ConnectionMode::Grpc)),
                None,
                PlacementInputs {
                    candidate_filter: Some(&only_p1),
                    ..Default::default()
                },
                Stated::nothing,
                None,
            )
            .err()
            .expect("no worker on the wire: the pair fails");
            assert_eq!(failure.role, WorkerRole::Prefill);
            assert_eq!(word_of(&failure), name);
        }
    }

    /// A pair that the policy spec in force binds no pair plan for is
    /// refused as that, on a fleet whose every worker is open: a 501 under
    /// its own code, with no retry hint, in words that name the cause. The
    /// engine declines such a pair under `binding`, and no pool is judged.
    /// A classic placement has no like case: it reads no spec. Judged from
    /// the pools, this pair read as the decode's role unavailable, with a
    /// retry hint, on a fleet with nobody down.
    #[test]
    fn a_pair_the_spec_binds_no_plan_for_is_refused_as_that_on_an_open_fleet() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        // A stock preset binds single requests alone.
        preset_on(&policies, "round_robin");
        let failure = pair_from(&registry, &policies)
            .err()
            .expect("no pair plan binds the model");
        assert_eq!(failure.role, WorkerRole::Single);
        let refusal = match failure.verdict {
            PlacementFailure::NoPlanBound(refusal) => refusal,
            other => panic!("{other:?}"),
        };
        assert_eq!(refusal.status(), StatusCode::NOT_IMPLEMENTED);
        // The code by its letters, as a client reads it.
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            "no_policy_plan_for_model"
        );
        assert!(refusal.headers().get(RETRY_AFTER).is_none());
        assert!(!is_retryable_response(&refusal));
        assert_eq!(
            refusal_reason(&refusal),
            Some("the policy spec in force binds no pair plan for model 'm'")
        );
    }

    /// A pair that names its worker by a number is refused for the side
    /// that number reaches nobody on, under the engine as under a classic
    /// placement: a declined policy with that side's role. A classic pass
    /// names its hash policy (`pair_pass`: the prefill's decline, then the
    /// decode's), and the engine the name it sheds such a request under.
    /// Where every prefill is down the request reaches no policy under
    /// either: the prefill's role is unavailable, and nothing declined.
    /// The engine's verdict carries the name it shed the pair under, its
    /// health stage's, for the refusal's line.
    #[test]
    fn a_pair_whose_named_worker_is_nowhere_is_declined_for_the_side_it_missed_on() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, None),
            ("grpc://p:2", WorkerType::Prefill, None),
            ("grpc://d:1", WorkerType::Decode, None),
        ]);
        let classic = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        let engine = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        let document = PolicySpec::pair_presets("consistent_hashing", "consistent_hashing");
        let spec = AppliedSpec::validate(&document.expect("the pair presets"));
        engine_on(&engine, spec.expect("a valid document"));
        let named = |policies: &PolicyRegistry, number: usize| {
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-target-worker", number.to_string().parse().unwrap());
            let failure = select_pair(
                &registry,
                policies,
                MODEL,
                &pairs_of(&registry, policies),
                None,
                None,
                PlacementInputs {
                    headers: Some(&headers),
                    ..Default::default()
                },
                Stated::nothing,
                None,
            )
            .err()
            .expect("the number reaches nobody on a side");
            // What declined, or the name the engine shed the pair under.
            let (declined, word) = match failure.verdict {
                PlacementFailure::PolicyDeclined(name) => (Some(name), None),
                PlacementFailure::Unavailable => (None, None),
                PlacementFailure::ShedUnder(name) => (None, Some(name)),
                other => panic!("{other:?}"),
            };
            (failure.role, declined, word)
        };
        // The second prefill has the one decode, which no second number
        // reaches. No third prefill stands.
        let sides = [(1, WorkerRole::Decode), (2, WorkerRole::Prefill)];
        for (number, role) in sides {
            assert_eq!(
                named(&classic, number),
                (role, Some("consistent_hashing"), None),
                "classic, number {number}"
            );
            assert_eq!(
                named(&engine, number),
                (role, Some("target-worker"), None),
                "the engine, number {number}"
            );
        }
        for worker in registry.get_all() {
            if *worker.worker_type() == WorkerType::Prefill {
                worker.set_status(WorkerStatus::NotReady);
            }
        }
        assert_eq!(named(&classic, 0), (WorkerRole::Prefill, None, None));
        let by_engine = (WorkerRole::Prefill, None, Some("healthy"));
        assert_eq!(named(&engine, 0), by_engine);
    }

    /// A side that a stage of the spec empties is the role the gateway
    /// answers for, though a worker of that side stands open in its pool:
    /// with both sides open the fleet explains nothing, the engine's
    /// refusal names the side, and the pools give the verdict alone. Here
    /// no prefill passes its profile's filter, and the prefill's role is
    /// unavailable. Judged from the pools alone, the open prefill made this
    /// the decode's role. The verdict carries the name the engine shed the
    /// pair under, the filter's, for the refusal's line. The gateway's own
    /// pair selection names a policy that picked nobody (`pair_pass`, in
    /// this file), and no stage: it has none. With the one decode down the
    /// fleet's own state is the answer again, as a classic placement gives
    /// it: the decode's role, whatever side the engine names.
    #[test]
    fn a_side_its_stages_empty_is_the_role_answered_though_its_pool_stands_open() {
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        Refusing::Nobody.pair_on(&policies);
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let failure = pair_from(&registry, &policies)
            .err()
            .expect("no prefill passes its filter");
        assert_eq!(failure.role, WorkerRole::Prefill);
        assert!(
            matches!(failure.verdict, PlacementFailure::ShedUnder("nobody")),
            "{:?}",
            failure.verdict
        );
        let decode = registry.get_by_url("grpc://d:1").expect("registered");
        decode.set_status(WorkerStatus::NotReady);
        let pairs = pairs_of(&registry, &policies);
        let inputs = PlacementInputs::default();
        let read = refused(&registry, &policies, &pairs, None, inputs);
        assert_eq!(read, (WorkerRole::Decode, "unavailable"));
    }

    /// What a pair that is not placed reads: the role, and the verdict by
    /// its kind.
    fn refused(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        pairs: &PdPairIndex,
        wire: Option<WireConstraint>,
        inputs: PlacementInputs<'_>,
    ) -> (WorkerRole, &'static str) {
        let stated = Stated::nothing;
        let placed = select_pair(
            registry, policies, MODEL, pairs, wire, None, inputs, stated, None,
        );
        let failure = placed.err().expect("the fleet takes no pair");
        let kind = match failure.verdict {
            PlacementFailure::NoCandidates => "no candidates",
            PlacementFailure::AllOverloaded(_) => "all overloaded",
            // The engine's word is for the refusal's line alone: the
            // client reads unavailable, as a classic pass's client does.
            PlacementFailure::Unavailable | PlacementFailure::ShedUnder(_) => "unavailable",
            PlacementFailure::PolicyDeclined(_) => "declined",
            other => panic!("{other:?}"),
        };
        (failure.role, kind)
    }

    /// A gateway that sheds an overloaded pool says so in its document: the
    /// stock pair of two rotations under that word, on `policies`.
    fn shedding_pair_engine_on(policies: &PolicyRegistry) {
        let mut sheds = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let mut overload = OverloadSpec::default();
        overload.shed_when_all_vetoed = true;
        sheds.bindings[0].overload = Some(overload);
        engine_on(
            policies,
            AppliedSpec::validate(&sheds).expect("a valid document"),
        );
    }

    /// A fleet's own state is answered as a classic placement answers it,
    /// whatever side the engine's refusal names. This is the recorded line
    /// `pair-every-prefill-over-under-a-weighing-policy-and-every-decode-down`
    /// of classic's pair sheet
    /// (`crates/grand_central/tests/classic/sheets/pair_select.json`), by
    /// its own row: both prefills over their thresholds under a policy that
    /// weighs load itself, every decode down, no shedding. Classic answers
    /// the prefill's role, unavailable. The engine's prefills stand by their
    /// profile's lift, so its refusal names the decode side. No prefill is
    /// open all the same, and the gateway answers the prefill's role.
    #[test]
    fn every_prefill_over_and_every_decode_down_is_the_prefills_role_as_classic_answers() {
        use crate::{
            config::{RouterConfig, RoutingMode},
            policies::PolicyFactory,
        };

        let prefill = PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096);
        let fewest = r#"{"type":"power_of_two","load_metric":"least_requests"}"#;
        let decode: PolicyConfig = serde_json::from_str(fewest).expect("the row's decode policy");
        let settings = RouterConfig {
            mode: RoutingMode::PrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: Some(prefill.clone()),
                decode_policy: Some(decode.clone()),
            },
            policy: prefill.clone(),
            ..Default::default()
        };
        // The row's two prefills and three decodes, on its transports `a`,
        // `b` and none, with its requests in flight.
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("MooncakeConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:2", WorkerType::Decode, Some("MooncakeConnector")),
            ("grpc://d:3", WorkerType::Decode, None),
        ]);
        for (url, in_flight) in [("grpc://p:1", 4), ("grpc://p:2", 2)] {
            let worker = registry.get_by_url(url).expect("registered");
            for _ in 0..in_flight {
                worker.increment_load();
            }
            registry.set_worker_overloaded(&worker, true);
        }
        for worker in registry.get_all() {
            if *worker.worker_type() == WorkerType::Decode {
                worker.set_status(WorkerStatus::NotReady);
            }
        }
        let classic = PolicyRegistry::new(prefill.clone());
        classic.set_prefill_policy(PolicyFactory::create_from_config(&prefill));
        classic.set_decode_policy(PolicyFactory::create_from_config(&decode));
        let engine = PolicyRegistry::for_engine(
            settings.policy.clone(),
            settings.routing_key_override.clone(),
        );
        let document = settings.policy_document().expect("the settings' document");
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        engine_on(&engine, spec);
        for (who, policies) in [("classic", &classic), ("the engine", &engine)] {
            let pairs = pairs_of(&registry, policies);
            let read = refused(
                &registry,
                policies,
                &pairs,
                None,
                PlacementInputs::default(),
            );
            assert_eq!(read, (WorkerRole::Prefill, "unavailable"), "{who}");
        }
    }

    /// The same on a pinned wire. One prefill is on the request's wire and
    /// over its thresholds under a gateway that sheds, and no decode is on
    /// that wire. Classic tests its prefills first and sheds over the
    /// prefills' pool. The engine refuses for the side its wire leaves
    /// nobody, the decodes: the gateway still answers the prefills' shed,
    /// and not the decode pool's verdict over workers of another wire.
    #[test]
    fn an_overloaded_prefill_on_a_wire_with_no_decode_is_shed_as_classic_sheds_it() {
        let registry = registry_of(&[
            (
                "grpc://p:1",
                WorkerType::Prefill,
                ConnectionMode::Grpc,
                RuntimeType::Sglang,
            ),
            (
                "zmq://d:1",
                WorkerType::Decode,
                ConnectionMode::Zmq,
                RuntimeType::Sglang,
            ),
        ]);
        let p1 = registry.get_by_url("grpc://p:1").expect("registered");
        registry.set_worker_overloaded(&p1, true);
        registry.set_overload_shed(true);
        let by_type = |worker_type: WorkerType| -> Vec<Arc<dyn Worker>> {
            registry
                .get_all()
                .into_iter()
                .filter(|w| *w.worker_type() == worker_type)
                .collect()
        };
        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let engine = PolicyRegistry::new(PolicyConfig::RoundRobin);
        shedding_pair_engine_on(&engine);
        let wire = Some(pinned_to(RuntimeType::Sglang, ConnectionMode::Grpc));
        for (who, policies) in [("classic", &classic), ("the engine", &engine)] {
            let pairs = PdPairIndex::build(
                by_type(WorkerType::Prefill).into(),
                by_type(WorkerType::Decode).into(),
                PdWire::Http,
                policies.pd_pairing_mode(),
            );
            let read = refused(
                &registry,
                policies,
                &pairs,
                wire,
                PlacementInputs::default(),
            );
            assert_eq!(read, (WorkerRole::Prefill, "all overloaded"), "{who}");
        }
    }

    /// The same beside a prefill that pairs with nobody. The paired prefill
    /// is over its thresholds under a gateway that sheds, and a prefill of
    /// another transport stands ready with no decode to pair with. Classic
    /// holds the unpaired prefill for no candidate and sheds over the
    /// paired one. The engine counts the unpaired prefill and refuses for
    /// the decode side: the gateway still answers the prefills' shed.
    #[test]
    fn an_overloaded_prefill_beside_an_unpaired_one_is_shed_as_classic_sheds_it() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("MooncakeConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let p1 = registry.get_by_url("grpc://p:1").expect("registered");
        registry.set_worker_overloaded(&p1, true);
        registry.set_overload_shed(true);
        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let engine = PolicyRegistry::new(PolicyConfig::RoundRobin);
        shedding_pair_engine_on(&engine);
        for (who, policies) in [("classic", &classic), ("the engine", &engine)] {
            let pairs = pairs_of(&registry, policies);
            let read = refused(
                &registry,
                policies,
                &pairs,
                None,
                PlacementInputs::default(),
            );
            assert_eq!(read, (WorkerRole::Prefill, "all overloaded"), "{who}");
        }
    }

    /// The same under a route's rule. The rule turns the one prefill away,
    /// and the one decode is down. Classic finds no prefill the request may
    /// use and answers the prefill's role. The engine reads the down decode
    /// ahead of the rule and refuses for the decode side: the gateway still
    /// answers the prefill's role, whose pool a route then reads for the
    /// request's media.
    #[test]
    fn a_prefill_its_rule_turns_away_beside_a_down_decode_is_the_prefills_role_as_classic_answers()
    {
        let registry = one_pair();
        let decode = registry.get_by_url("grpc://d:1").expect("registered");
        decode.set_status(WorkerStatus::NotReady);
        let not_the_prefill = |worker: &dyn Worker| worker.url() != "grpc://p:1";
        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let engine = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let document = PolicySpec::pair_presets("round_robin", "round_robin");
        let spec = AppliedSpec::validate(&document.expect("the pair presets"));
        engine_on(&engine, spec.expect("a valid document"));
        for (who, policies) in [("classic", &classic), ("the engine", &engine)] {
            let pairs = pairs_of(&registry, policies);
            let inputs = PlacementInputs {
                candidate_filter: Some(&not_the_prefill),
                ..Default::default()
            };
            let read = refused(&registry, policies, &pairs, None, inputs);
            assert_eq!(read, (WorkerRole::Prefill, "unavailable"), "{who}");
        }
    }

    /// A decline by name is answered for the side the engine's refusal
    /// names, and for the pair's whole where it names none, whatever the
    /// pools hold: asked of the function that answers a pair not placed,
    /// with the engine's refusal as given.
    #[test]
    fn a_decline_by_name_takes_the_engines_side_and_the_pairs_whole_where_it_names_none() {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let pairs = pairs_of(&registry, &policies);
        let answered = |side: Option<PairSide>| {
            let refusal = Unplaced::Shed {
                reason: ShedReason::PolicyDeclined,
                emptied_by: "a-picker",
                retry_after_secs: 1,
                side,
            };
            let inputs = PlacementInputs::default();
            let failure = pair_unplaced(
                &registry, &policies, MODEL, &pairs, None, &inputs, &refusal, None, None,
            );
            let by = matches!(
                failure.verdict,
                PlacementFailure::PolicyDeclined("a-picker")
            );
            (failure.role, by)
        };
        assert_eq!(answered(None), (WorkerRole::Single, true));
        let prefills = Some(PairSide::Prefill);
        assert_eq!(answered(prefills), (WorkerRole::Prefill, true));
        let decodes = Some(PairSide::Decode);
        assert_eq!(answered(decodes), (WorkerRole::Decode, true));
    }

    /// The one worker a request's rule admits in a pool of sixteen is found
    /// at every request: where the rule refuses the engine's own pick, the
    /// engine asks the rule of the whole list and places within what it
    /// admits.
    #[test]
    fn the_engine_finds_the_one_worker_a_rule_admits_in_a_pool_of_sixteen() {
        let urls: Vec<String> = (1..=16).map(|at| format!("http://h:{at}")).collect();
        let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
        let registry = http_registry(&urls);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        preset_on(&policies, "round_robin");
        let pool = RoutingPool::HttpRegular;
        let admits_one = |worker: &dyn Worker| worker.url() == "http://h:11";
        for _ in 0..16 {
            let inputs = PlacementInputs {
                candidate_filter: Some(&admits_one),
                ..Default::default()
            };
            let placed = select_single(
                &registry,
                &policies,
                MODEL,
                pool,
                None,
                inputs,
                Stated::nothing,
            );
            let placed = placed.expect("the rule's one worker");
            assert_eq!(placed.url(), "http://h:11");
        }
    }

    /// The requests a ring places, each as the one header that keys it: the
    /// routing key header for a session, and the two headers that tell one
    /// client from another.
    fn ring_keyed() -> Vec<HeaderMap> {
        (0..16)
            .flat_map(|at| {
                [
                    ("x-smg-routing-key", format!("session-{at}")),
                    ("x-forwarded-for", format!("10.0.0.{at}")),
                    ("cookie", format!("sid={at}")),
                ]
            })
            .map(|(name, value)| {
                let mut headers = HeaderMap::new();
                headers.insert(name, value.parse().expect("a header value"));
                headers
            })
            .collect()
    }

    /// The classic ring policy's registry beside one whose engine decides
    /// under the stock preset of the same name.
    fn ring_policies() -> (PolicyRegistry, PolicyRegistry) {
        // The engine's registry as a gateway makes it where Grand
        // Central runs: it makes no classic policy object.
        let engine = PolicyRegistry::for_engine(
            PolicyConfig::ConsistentHashing,
            RoutingKeyOverrideConfig::default(),
        );
        preset_on(&engine, "consistent_hashing");
        (PolicyRegistry::new(PolicyConfig::ConsistentHashing), engine)
    }

    /// Under the engine a request a ring places goes to the worker the
    /// classic ring policy sends it to
    /// (`ConsistentHashingPolicy::find_by_consistent_hash`): the gateway
    /// lends the engine the model's hash ring with the request, and the
    /// engine walks it from the place the ring gives the request's key. So
    /// does the request's retry, which leaves the worker it tried for the
    /// next one the ring reaches.
    #[test]
    fn the_engine_places_a_keyed_request_where_the_classic_ring_does() {
        let urls: Vec<String> = (1..=7).map(|at| format!("http://h:{at}")).collect();
        let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
        let registry = http_registry(&urls);
        let (classic, engine) = ring_policies();

        let mut owners = BTreeMap::new();
        for headers in ring_keyed() {
            let inputs = with_headers(&headers);
            let owner = pick(&registry, &classic, inputs);
            let placed = pick(&registry, &engine, inputs);
            assert_eq!(placed.url(), owner.url(), "{headers:?}");
            *owners.entry(owner.url().to_owned()).or_insert(0) += 1;

            let tried = vec![owner.base_url().to_string()];
            let retry = PlacementInputs {
                tried: &tried,
                ..inputs
            };
            let next = pick(&registry, &classic, retry);
            assert_ne!(next.url(), owner.url(), "{headers:?}");
            let placed = pick(&registry, &engine, retry);
            assert_eq!(placed.url(), next.url(), "{headers:?}, its retry");
        }
        assert!(owners.len() > 3, "the keys spread: {owners:?}");
        assert!(registry.get_routing_snapshot(MODEL).hash_ring_is_filled());
        // The model's ring was read from the registry's kept rings: no
        // classic policy object was made for it, and none was asked.
        assert_eq!(engine.classic_made_or_asked(), 0);
    }

    /// The ring is the model's whatever part of a pool a request is held
    /// to, as it is for a classic ring policy over such a list: the part a
    /// request's own rule admits, and the part of a pool on a retry's pinned
    /// wire. A worker of the ring that the part does not hold is passed
    /// over.
    #[test]
    fn the_engine_walks_the_models_ring_over_a_part_of_a_pool() {
        let registry = registry_with(&[
            ("http://s:1", ConnectionMode::Http, RuntimeType::Sglang),
            ("http://v:1", ConnectionMode::Http, RuntimeType::Vllm),
            ("http://s:2", ConnectionMode::Http, RuntimeType::Sglang),
            ("http://v:2", ConnectionMode::Http, RuntimeType::Vllm),
            ("http://v:3", ConnectionMode::Http, RuntimeType::Vllm),
            ("http://s:3", ConnectionMode::Http, RuntimeType::Sglang),
        ]);
        let (classic, engine) = ring_policies();
        let admitted = ["http://v:3", "http://s:1", "http://v:1", "http://s:3"];
        let admits = |worker: &dyn Worker| admitted.contains(&worker.url());
        let pinned = WireConstraint {
            runtime: RuntimeType::Vllm,
            connection: ConnectionMode::Http,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
        };

        let (mut by_rule, mut on_wire) = (BTreeMap::new(), BTreeMap::new());
        for headers in ring_keyed() {
            let inputs = with_headers(&headers);
            let pool = RoutingPool::HttpRegular;
            let ruled = PlacementInputs {
                candidate_filter: Some(&admits),
                ..inputs
            };
            let of = |policies: &PolicyRegistry| {
                select_single(
                    &registry,
                    policies,
                    MODEL,
                    pool,
                    None,
                    ruled,
                    Stated::nothing,
                )
                .expect("a ready candidate")
            };
            let owner = of(&classic);
            assert!(admitted.contains(&owner.url()), "{headers:?}, the rule");
            assert_eq!(of(&engine).url(), owner.url(), "{headers:?}, a rule");
            *by_rule.entry(owner.url().to_owned()).or_insert(0) += 1;

            let on = |policies: &PolicyRegistry| {
                select_single(
                    &registry,
                    policies,
                    MODEL,
                    pool,
                    Some(pinned),
                    inputs,
                    Stated::nothing,
                )
                .expect("a ready worker on the wire")
            };
            let owner = on(&classic);
            assert_eq!(on(&engine).url(), owner.url(), "{headers:?}, a wire");
            *on_wire.entry(owner.url().to_owned()).or_insert(0) += 1;
        }
        assert!(by_rule.len() > 2, "the keys spread: {by_rule:?}");
        assert!(on_wire.len() > 2, "the keys spread: {on_wire:?}");
    }

    /// A model's first requests, before a ring is kept for it, go where the
    /// classic ring policy sends them with no ring: to the worker at the
    /// key's position over the eligible workers. The engine is lent a ring
    /// that holds no worker and gives that position
    /// ([`Unfilled`](crate::policies::hash_ring::Unfilled)). The task that
    /// fills the rings lives here and never runs: nothing drives its
    /// runtime.
    #[test]
    fn the_engine_places_a_models_first_requests_as_with_no_ring() {
        let urls: Vec<String> = (1..=7).map(|at| format!("http://h:{at}")).collect();
        let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
        let registry = Arc::new(http_registry(&urls));
        let (classic, engine) = ring_policies();
        let runtime = tokio::runtime::Builder::new_current_thread().build();
        let runtime = runtime.expect("a runtime");
        classic.keep_rings_warm(&registry, runtime.handle());
        engine.keep_rings_warm(&registry, runtime.handle());

        let mut owners = BTreeMap::new();
        for headers in ring_keyed() {
            let inputs = with_headers(&headers);
            let owner = pick(&registry, &classic, inputs);
            let placed = pick(&registry, &engine, inputs);
            assert_eq!(placed.url(), owner.url(), "{headers:?}");
            *owners.entry(owner.url().to_owned()).or_insert(0) += 1;
        }
        assert!(owners.len() > 3, "the keys spread: {owners:?}");
        assert!(
            !registry.get_routing_snapshot(MODEL).hash_ring_is_filled(),
            "no request fills a ring while the task lives"
        );
    }

    /// The classic `prefix_hash` policy's registry beside one whose engine
    /// decides under the document the same settings mean, with the cache
    /// boundaries given.
    fn prefix_policies(cache_boundaries: &[usize]) -> (PolicyRegistry, PolicyRegistry) {
        prefix_policies_of(256, cache_boundaries)
    }

    /// The same two registries under a ring of `prefix_token_count` tokens.
    fn prefix_policies_of(
        prefix_token_count: usize,
        cache_boundaries: &[usize],
    ) -> (PolicyRegistry, PolicyRegistry) {
        use crate::config::RouterConfig;

        let settings = RouterConfig {
            policy: PolicyConfig::PrefixHash {
                prefix_token_count,
                load_factor: 1.25,
                balance_abs_threshold: 10,
                cache_boundaries: cache_boundaries.to_vec(),
            },
            ..Default::default()
        };
        hosted_ring_policies(&settings)
    }

    /// The classic registry of the settings' main policy beside one whose
    /// engine decides under the document the same settings mean, checked
    /// as the gateway's start checks it: over the gateway's own table of
    /// stages, which says that the gateway lends its ring
    /// (`RouterConfig::stage_table`).
    fn hosted_ring_policies(
        settings: &crate::config::RouterConfig,
    ) -> (PolicyRegistry, PolicyRegistry) {
        let engine = PolicyRegistry::for_engine(
            settings.policy.clone(),
            settings.routing_key_override.clone(),
        );
        let document = settings.policy_document().expect("the settings' document");
        let stages = settings.stage_table(None);
        let spec = settings.hosted_policy(&document, &stages);
        engine_on(
            &engine,
            spec.expect("the gateway's check takes the document"),
        );
        (PolicyRegistry::new(settings.policy.clone()), engine)
    }

    /// A request the `prefix_hash` policy places by a ring: its name, its
    /// token ids, its text and its headers.
    type Prefixed = (String, Option<Vec<u32>>, Option<String>, HeaderMap);

    /// The requests the `prefix_hash` policy places by a ring. Prompts of
    /// token ids: the policy's own recorded set of 70 to 400, and four
    /// around the first boundary. Prompts of text alone, measured at four
    /// characters a token, around both boundaries. A routing key over a
    /// prompt, which the key leads.
    fn prefix_placed() -> Vec<Prefixed> {
        let mut requests = Vec::new();
        for p in 0..32u32 {
            let len = 70 + (p * 37) % 331;
            let step = 1 + p % 3;
            let tokens: Vec<u32> = (0..len).map(|i| (p / 4) * 1_000 + i * step).collect();
            requests.push((
                format!("{len} tokens"),
                Some(tokens),
                None,
                HeaderMap::new(),
            ));
        }
        for len in [5u32, 40, 63, 64] {
            let tokens: Vec<u32> = (0..len).map(|i| 9_000 + i).collect();
            requests.push((
                format!("{len} tokens"),
                Some(tokens),
                None,
                HeaderMap::new(),
            ));
        }
        let lengths = [100usize, 255, 256, 300, 1_023, 1_024, 1_500];
        for (at, len) in lengths.into_iter().enumerate() {
            let letters = "abcdefghijklmnopqrstuvwxy\u{e9}".chars().cycle();
            let text: String = letters.skip(at).take(len).collect();
            requests.push((
                format!("a text of {len}"),
                None,
                Some(text),
                HeaderMap::new(),
            ));
        }
        for at in 0..6 {
            let mut headers = HeaderMap::new();
            let key = format!("session-{at}").parse().expect("a header value");
            headers.insert("x-smg-routing-key", key);
            let tokens: Vec<u32> = (0..300).collect();
            requests.push((format!("key {at}"), Some(tokens), None, headers));
        }
        requests
    }

    /// Under the engine a request the `prefix_hash` policy places by a
    /// ring goes to the worker that policy sends it to. The gateway's ring
    /// answers the engine where each head of the request stands, by the
    /// policy's own recipe (`PrefixHashPolicy::head_position`), and the
    /// engine cuts the request into the heads the policy cuts it into: a
    /// prompt at each cache boundary it reaches, else at the policy's
    /// depth, and a routing key whole. So does the request's retry, which
    /// leaves the worker it tried for the next one the ring reaches, and a
    /// request placed while three workers are not ready. With and without
    /// cache boundaries.
    #[test]
    fn the_engine_places_a_prompt_where_the_classic_prefix_ring_does() {
        let urls: Vec<String> = (0..16).map(|at| format!("http://w{at:02}:8000")).collect();
        let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
        let down = ["http://w03:8000", "http://w07:8000", "http://w11:8000"];
        for boundaries in [&[64usize, 256][..], &[][..]] {
            let registry = http_registry(&urls);
            let (classic, engine) = prefix_policies(boundaries);
            let compared = |round: &str| {
                let mut owners = BTreeMap::new();
                for (name, tokens, text, headers) in prefix_placed() {
                    let inputs = PlacementInputs {
                        tokens: tokens.as_deref(),
                        text: text.as_deref(),
                        headers: Some(&headers),
                        ..Default::default()
                    };
                    let owner = pick(&registry, &classic, inputs);
                    let placed = pick(&registry, &engine, inputs);
                    assert_eq!(placed.url(), owner.url(), "{name}, {round}");
                    *owners.entry(owner.url().to_owned()).or_insert(0) += 1;

                    let tried = vec![owner.base_url().to_string()];
                    let retry = PlacementInputs {
                        tried: &tried,
                        ..inputs
                    };
                    let next = pick(&registry, &classic, retry);
                    assert_ne!(next.url(), owner.url(), "{name}, {round}");
                    let placed = pick(&registry, &engine, retry);
                    assert_eq!(placed.url(), next.url(), "{name}, {round}, its retry");
                }
                owners
            };
            let owners = compared("every worker ready");
            assert!(owners.len() > 8, "the requests spread: {owners:?}");
            for url in down {
                let worker = registry.get_by_url(url).expect("registered");
                worker.set_status(WorkerStatus::NotReady);
            }
            let owners = compared("three workers not ready");
            assert!(owners.len() > 8, "the requests spread: {owners:?}");
            assert!(down.iter().all(|url| !owners.contains_key(*url)));
            assert!(registry.get_routing_snapshot(MODEL).hash_ring_is_filled());
            // The model's ring was read from the registry's kept rings: no
            // classic policy object was made for it, and none was asked.
            assert_eq!(engine.classic_made_or_asked(), 0);
        }
    }

    /// Under the engine a prefix ring of fewer tokens than one cache block
    /// places a prompt where the classic policy's ring does. The settings'
    /// document names the block size such a ring counts in, so the check
    /// takes it and the gateway starts. The gateway's ring answers the
    /// engine by the policy's own recipe: a head of that many tokens, or
    /// of four characters a token of a text. At 8, 12 and 4 tokens, and
    /// for each request's retry.
    #[test]
    fn the_engine_places_a_prompt_by_a_ring_under_one_block_as_the_classic_ring_does() {
        let urls: Vec<String> = (0..16).map(|at| format!("http://w{at:02}:8000")).collect();
        let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
        for depth in [8, 12, 4] {
            let registry = http_registry(&urls);
            let (classic, engine) = prefix_policies_of(depth, &[]);
            let mut owners = BTreeMap::new();
            for (name, tokens, text, headers) in prefix_placed() {
                let inputs = PlacementInputs {
                    tokens: tokens.as_deref(),
                    text: text.as_deref(),
                    headers: Some(&headers),
                    ..Default::default()
                };
                let owner = pick(&registry, &classic, inputs);
                let placed = pick(&registry, &engine, inputs);
                assert_eq!(placed.url(), owner.url(), "{name}, a depth of {depth}");
                *owners.entry(owner.url().to_owned()).or_insert(0) += 1;

                let tried = vec![owner.base_url().to_string()];
                let retry = PlacementInputs {
                    tried: &tried,
                    ..inputs
                };
                let next = pick(&registry, &classic, retry);
                let placed = pick(&registry, &engine, retry);
                assert_eq!(
                    placed.url(),
                    next.url(),
                    "{name}, a depth of {depth}, its retry"
                );
            }
            assert!(owners.len() > 3, "the requests spread: {owners:?}");
        }
    }

    /// Prompts of token ids that reach past the blocks a request carries:
    /// of 4,112 to 9,000 tokens, and a twin of each that keeps its first
    /// 4,104 tokens and differs behind them.
    fn deep_prompts() -> Vec<Prefixed> {
        let mut requests = Vec::new();
        for (len, p) in [4_112u32, 4_200, 8_191, 8_192, 9_000]
            .into_iter()
            .zip(0u32..)
        {
            let tokens: Vec<u32> = (0..len).map(|i| p * 100_000 + i).collect();
            let mut twin = tokens.clone();
            for id in twin.iter_mut().skip(4_104) {
                *id += 1;
            }
            let plain = HeaderMap::new;
            requests.push((format!("{len} tokens"), Some(tokens), None, plain()));
            requests.push((format!("a twin of {len} tokens"), Some(twin), None, plain()));
        }
        requests
    }

    /// Under the engine a prefix ring of any depth places a request where
    /// the classic ring does, beside any block size. The gateway lends the
    /// engine its ring, which reads a prompt's head in tokens and no
    /// block, and its table of stages says so
    /// (`RouterConfig::stage_table`): the settings and the gateway's
    /// check hold the ring to no block size. A ring of 4,112 tokens, more
    /// blocks of 16 than a request carries. A ring of 256 tokens over a
    /// boundary of 8 tokens, under one block, and over one of 8,192, past
    /// those blocks. A main ring in a pair gateway whose sides run
    /// `cache_aware`: of 256 tokens beside blocks of 512, which it holds
    /// none of, and of 100, which it ends on no whole one of, and of 8
    /// tokens beside blocks of 16. Each request's retry too. The stock
    /// check, a controller's, refuses every document but the one beside
    /// blocks of 100, whose key it ends at 200 tokens.
    #[test]
    fn the_engine_places_by_a_ring_of_any_depth_as_the_classic_ring_does() {
        use crate::config::{RouterConfig, RoutingMode};

        let urls: Vec<String> = (0..16).map(|at| format!("http://w{at:02}:8000")).collect();
        let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
        let ring =
            |prefix_token_count: usize, cache_boundaries: &[usize]| PolicyConfig::PrefixHash {
                prefix_token_count,
                load_factor: 1.25,
                balance_abs_threshold: 10,
                cache_boundaries: cache_boundaries.to_vec(),
            };
        let alone = |policy: PolicyConfig| RouterConfig {
            policy,
            ..Default::default()
        };
        let beside = |depth: usize, blocks: usize| {
            let mut sides = cache_aware_policy();
            if let PolicyConfig::CacheAware { block_size, .. } = &mut sides {
                *block_size = blocks;
            }
            RouterConfig {
                mode: RoutingMode::PrefillDecode {
                    prefill_urls: vec![],
                    decode_urls: vec![],
                    prefill_policy: Some(sides.clone()),
                    decode_policy: Some(sides),
                },
                ..alone(ring(depth, &[]))
            }
        };
        let rows = [
            ("a ring of 4,112 tokens", alone(ring(4112, &[])), true),
            ("a boundary of 8 tokens", alone(ring(256, &[8])), true),
            (
                "a boundary of 8,192 tokens",
                alone(ring(256, &[8192])),
                true,
            ),
            ("256 tokens beside blocks of 512", beside(256, 512), true),
            ("256 tokens beside blocks of 100", beside(256, 100), false),
            ("8 tokens beside blocks of 16", beside(8, 16), true),
        ];
        for (row, settings, stock_refuses) in rows {
            let document = settings.policy_document().expect("the settings' document");
            let stock = AppliedSpec::validate(&document);
            assert_eq!(stock.is_err(), stock_refuses, "{row}: the stock check");
            let registry = http_registry(&urls);
            let (classic, engine) = hosted_ring_policies(&settings);
            let mut owners = BTreeMap::new();
            for (name, tokens, text, headers) in prefix_placed().into_iter().chain(deep_prompts()) {
                let inputs = PlacementInputs {
                    tokens: tokens.as_deref(),
                    text: text.as_deref(),
                    headers: Some(&headers),
                    ..Default::default()
                };
                let owner = pick(&registry, &classic, inputs);
                let placed = pick(&registry, &engine, inputs);
                assert_eq!(placed.url(), owner.url(), "{row}: {name}");
                *owners.entry(owner.url().to_owned()).or_insert(0) += 1;

                let tried = vec![owner.base_url().to_string()];
                let retry = PlacementInputs {
                    tried: &tried,
                    ..inputs
                };
                let next = pick(&registry, &classic, retry);
                let placed = pick(&registry, &engine, retry);
                assert_eq!(placed.url(), next.url(), "{row}: {name}, its retry");
            }
            assert!(owners.len() > 3, "{row}: the requests spread: {owners:?}");
            assert_eq!(engine.classic_made_or_asked(), 0, "{row}");
        }
    }

    /// A request the `prefix_hash` policy places keeps classic's worker
    /// through a change of the model's workers: one that leaves, one that
    /// joins, and one replaced by a new worker at its address. The engine
    /// walks the ring the gateway keeps for the model, so after each change
    /// it is lent the ring the classic policy reads. A request whose worker
    /// stayed keeps it, a new worker takes requests from the others and
    /// moves none between them, and a worker replaced at its address hands
    /// its requests to the new one.
    #[test]
    fn the_engine_follows_the_classic_prefix_ring_through_a_membership_change() {
        let urls: Vec<String> = (0..16).map(|at| format!("http://w{at:02}:8000")).collect();
        let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
        let registry = http_registry(&urls);
        let (classic, engine) = prefix_policies(&[64, 256]);
        let register = |url: &str| {
            let worker = BasicWorkerBuilder::new(url)
                .model(ModelCard::new(MODEL))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Sglang)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build();
            registry
                .register(Arc::new(worker))
                .expect("worker registers");
        };
        // Each request's worker under the engine, which is classic's.
        let placed = |round: &str| -> Vec<Arc<dyn Worker>> {
            let place = |(name, tokens, text, headers): Prefixed| {
                let inputs = PlacementInputs {
                    tokens: tokens.as_deref(),
                    text: text.as_deref(),
                    headers: Some(&headers),
                    ..Default::default()
                };
                let owner = pick(&registry, &classic, inputs);
                let by_engine = pick(&registry, &engine, inputs);
                assert_eq!(by_engine.url(), owner.url(), "{name}, {round}");
                assert!(Arc::ptr_eq(&by_engine, &owner), "{name}, {round}");
                by_engine
            };
            prefix_placed().into_iter().map(place).collect()
        };
        let first = placed("sixteen workers");

        // The first request's worker leaves: its requests move, no other's.
        let left = first[0].url().to_owned();
        registry.remove_by_url(&left).expect("registered");
        let without = placed("one worker left");
        for (before, after) in first.iter().zip(&without) {
            assert_ne!(after.url(), left);
            let stays = before.url() == left || Arc::ptr_eq(after, before);
            assert!(stays, "{} to {}", before.url(), after.url());
        }

        let joined = "http://w16:8000";
        register(joined);
        let with = placed("one worker joined");
        let takes = with.iter().filter(|after| after.url() == joined).count();
        assert!(takes > 0, "the new worker takes a request");
        for (before, after) in without.iter().zip(&with) {
            let stays = after.url() == joined || Arc::ptr_eq(after, before);
            assert!(stays, "{} to {}", before.url(), after.url());
        }

        // A new worker at the second request's address: each request stays
        // at its address, and that address's go to the new worker.
        let old = registry.remove_by_url(with[1].url()).expect("registered");
        register(old.url());
        let again = placed("one worker replaced at its address");
        for (before, after) in with.iter().zip(&again) {
            assert_eq!(after.url(), before.url());
            let kept = Arc::ptr_eq(after, before);
            assert_eq!(kept, !Arc::ptr_eq(before, &old), "{}", before.url());
        }
        assert_eq!(engine.classic_made_or_asked(), 0);
    }

    /// The bounded-load rule under the engine is the classic policy's. A
    /// prompt whose deepest head's owner holds more requests than the bound
    /// goes to the owner of its next head: classic tries the next boundary's
    /// key, and the engine the next place its request states. Where every
    /// head's owner is past the bound, it goes to the worker with the
    /// fewest requests, which the loads here leave one of.
    #[test]
    fn the_engine_steps_past_a_loaded_owner_as_the_classic_prefix_ring_does() {
        let urls: Vec<String> = (0..16).map(|at| format!("http://w{at:02}:8000")).collect();
        let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
        let idle = "http://w09:8000";
        let mut stepped = 0;
        for (name, tokens, _, headers) in prefix_placed() {
            // A prompt that reaches both boundaries has two heads, and no
            // routing key leads it.
            let Some(tokens) = tokens.filter(|tokens| tokens.len() >= 256 && headers.is_empty())
            else {
                continue;
            };
            let registry = http_registry(&urls);
            let (classic, engine) = prefix_policies(&[64, 256]);
            let placed = |tokens: &[u32], round: &str| {
                let inputs = PlacementInputs {
                    tokens: Some(tokens),
                    ..Default::default()
                };
                let owner = pick(&registry, &classic, inputs);
                let by_engine = pick(&registry, &engine, inputs);
                assert!(Arc::ptr_eq(&by_engine, &owner), "{name}, {round}");
                owner
            };
            let load = |worker: &Arc<dyn Worker>, requests: usize| {
                for _ in worker.load()..requests {
                    worker.increment_load();
                }
            };
            // With no request in flight the deepest head's owner takes the
            // prompt, and its first boundary's owner takes that head alone.
            let owner = placed(&tokens, "no load");
            let next = placed(&tokens[..64], "the first boundary alone");
            if Arc::ptr_eq(&owner, &next) || owner.url() == idle || next.url() == idle {
                continue;
            }
            // Eleven requests on the owner are past the bound of sixteen
            // workers: the mean with this request, and ten.
            load(&owner, 11);
            let after = placed(&tokens, "the deepest head's owner past the bound");
            assert!(Arc::ptr_eq(&after, &next), "{name}: {}", after.url());
            // Both owners past the bound, and every other worker but one
            // holds a request.
            for worker in &registry.get_all() {
                let own = Arc::ptr_eq(worker, &owner) || Arc::ptr_eq(worker, &next);
                load(
                    worker,
                    if own {
                        13
                    } else {
                        usize::from(worker.url() != idle)
                    },
                );
            }
            let after = placed(&tokens, "every head's owner past the bound");
            assert_eq!(after.url(), idle, "{name}");
            assert_eq!(engine.classic_made_or_asked(), 0);
            stepped += 1;
        }
        assert!(stepped >= 8, "{stepped} prompts stepped past their owner");
    }

    /// A pair under the engine is placed where the classic `prefix_hash`
    /// policies place its two sides. The gateway lends a pair's decision
    /// the model's ring as it lends a single request's, and the ring
    /// answers for the pair's heads too: each side is found among its own
    /// role's workers from the place the classic policy of that role
    /// starts at.
    #[test]
    fn the_engine_places_a_pair_where_the_classic_prefix_ring_does() {
        let prefix = PolicyConfig::PrefixHash {
            prefix_token_count: 256,
            load_factor: 1.25,
            balance_abs_threshold: 10,
            cache_boundaries: vec![64, 256],
        };
        pairs_go_where_the_classic_rings_send_them(prefix.clone(), &prefix);
    }

    /// The same pairs beside a main policy of `cache_aware` over another
    /// block size: blocks of 512 tokens, which the sides' depth of 256
    /// holds none of, and blocks of 100, which it ends on no whole one of.
    /// The gateway lends a pair's decision its ring, which reads no block,
    /// so the settings bind the pair beside either size and each pair goes
    /// where the classic policies send it.
    ///
    /// The gateway's table of stages says that it lends its ring, and the
    /// settings then bind both families under the named size: the pairs,
    /// and a single request under the main policy. A table that did not
    /// say the word would bind the pairs alone, which the rings place all
    /// the same: the two bindings are what holds the word here.
    #[test]
    fn the_engine_places_a_pair_by_its_rings_beside_any_block_size() {
        let prefix = PolicyConfig::PrefixHash {
            prefix_token_count: 256,
            load_factor: 1.25,
            balance_abs_threshold: 10,
            cache_boundaries: vec![],
        };
        for blocks in [512, 100] {
            let mut main = cache_aware_policy();
            if let PolicyConfig::CacheAware { block_size, .. } = &mut main {
                *block_size = blocks;
            }
            let document = pairs_go_where_the_classic_rings_send_them(main, &prefix);
            let bound = (document.bindings.len(), document.view.block_size);
            assert_eq!(bound, (2, u32::try_from(blocks).ok()), "blocks of {blocks}");
        }
    }

    /// A pair gateway of one router whose two sides run `prefix`, a
    /// `prefix_hash` policy, under the main policy `main`: the engine
    /// places each pair where the two classic policies place its sides,
    /// under the document the settings mean, checked as the gateway's
    /// start checks it. It answers that document.
    fn pairs_go_where_the_classic_rings_send_them(
        main: PolicyConfig,
        prefix: &PolicyConfig,
    ) -> PolicySpec {
        use crate::{
            config::{RouterConfig, RoutingMode},
            policies::PolicyFactory,
        };

        let settings = RouterConfig {
            mode: RoutingMode::PrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: Some(prefix.clone()),
                decode_policy: Some(prefix.clone()),
            },
            policy: main,
            ..Default::default()
        };
        let fleet: Vec<(String, WorkerType)> = (0..8)
            .flat_map(|at| {
                [
                    (format!("grpc://p{at}:1"), WorkerType::Prefill),
                    (format!("grpc://d{at}:1"), WorkerType::Decode),
                ]
            })
            .collect();
        let listed: Vec<_> = fleet
            .iter()
            .map(|(url, role)| (url.as_str(), *role, Some("NixlConnector")))
            .collect();
        let registry = pd_registry(&listed);
        let (classic, engine) = hosted_ring_policies(&settings);
        classic.set_prefill_policy(PolicyFactory::create_from_config(prefix));
        classic.set_decode_policy(PolicyFactory::create_from_config(prefix));
        let placed = |policies: &PolicyRegistry, inputs: PlacementInputs<'_>| {
            let pairs = pairs_of(&registry, policies);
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
            let pair = pair.expect("a pair is open");
            (pair.prefill.url().to_owned(), pair.decode.url().to_owned())
        };
        let mut sides = std::collections::BTreeSet::new();
        for (name, tokens, text, headers) in prefix_placed() {
            let inputs = PlacementInputs {
                tokens: tokens.as_deref(),
                text: text.as_deref(),
                headers: Some(&headers),
                ..Default::default()
            };
            let by_classic = placed(&classic, inputs);
            assert_eq!(placed(&engine, inputs), by_classic, "{name}");
            sides.insert(by_classic);
        }
        assert!(sides.len() > 8, "the pairs spread: {sides:?}");
        assert!(registry.get_routing_snapshot(MODEL).hash_ring_is_filled());
        assert_eq!(engine.classic_made_or_asked(), 0);
        settings.policy_document().expect("the settings' document")
    }

    /// An encode request's ring is its generation's own. The request holds
    /// the generation its lists are read from, and its maker lends the
    /// engine that generation's ring, the same object, though the registry
    /// holds another generation by now: the maker reads the registry no
    /// second time.
    #[test]
    fn an_encode_requests_ring_is_the_one_of_the_generation_it_holds() {
        let registry = one_pair();
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        // The encode side places by the ring, so the document reads one.
        let document = PolicySpec::epd_presets("consistent_hashing", "round_robin", "round_robin");
        let mut document = document.expect("the three sides' presets");
        document.generation = 1;
        let spec = AppliedSpec::validate(&document);
        engine_on(&policies, spec.expect("a valid document"));
        let engine = policies.engine().expect("the engine is on");

        let held = registry.get_routing_snapshot(MODEL);
        let pairs = pairs_of(&registry, &policies);
        // The registry moves on: a second prefill registers.
        let second = pd_worker("grpc://p:2", WorkerType::Prefill, Some("NixlConnector"));
        let registered = registry.register(Arc::new(second));
        registered.expect("worker registers");
        let now = registry.get_routing_snapshot(MODEL);

        let encode = EncodeAsk {
            generation: &held,
            columns: held.encode_columns(false, |_| Default::default()),
            items: EncodeItems::default(),
            media: MediaCounts::default(),
            references: References::None,
            kept: None,
        };
        let lent = with_pair_request(
            engine,
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing(),
            Some(encode),
            |request| {
                let ring = request.ring.expect("a ring is lent");
                std::ptr::from_ref(ring).cast::<()>()
            },
            no_id,
        );
        let own = |generation: &ModelWorkerSnapshot| {
            let ring = policies.hash_ring_of(MODEL, generation);
            Arc::as_ptr(&ring.expect("the generation's ring")).cast::<()>()
        };
        assert_eq!(lent, own(&held), "the ring of the generation held");
        assert_ne!(own(&held), own(&now), "two generations, two rings");
    }

    /// A pair whose two sides read the model's ring by two words is placed
    /// where its two classic policies place it. Classic reads the model's
    /// one ring once for a pair and hands it to both policies (lines 3016
    /// to 3031 and 3098 to 3101 of this file at a06805492), and each walks
    /// it from its own place: the ring policy from its key's text
    /// (`find_by_consistent_hash`,
    /// `model_gateway/src/policies/consistent_hashing.rs`, lines 84 to
    /// 140), the prefix policy from a head of the request
    /// (`select_worker_impl` and `find_worker_with_load_balance`,
    /// `model_gateway/src/policies/prefix_hash.rs`, lines 282 to 413), and
    /// two prefix policies of two depths from two heads of one prompt. The
    /// engine states each side its own places on the ring the gateway
    /// lends. Three pairs: the ring policy ahead of the prefix policy, the
    /// reverse, and two prefix policies that cut a prompt at two depths.
    /// Each request carries what both policies place by: a prompt, and a
    /// routing key or its client's address.
    #[test]
    fn the_engine_places_a_pair_of_two_ring_words_where_its_classic_policies_do() {
        use crate::{
            config::{RouterConfig, RoutingMode},
            policies::PolicyFactory,
        };

        let prefix = |prefix_token_count: usize| PolicyConfig::PrefixHash {
            prefix_token_count,
            load_factor: 1.25,
            balance_abs_threshold: 10,
            cache_boundaries: vec![],
        };
        let fleet: Vec<(String, WorkerType)> = (0..8)
            .flat_map(|at| {
                [
                    (format!("grpc://p{at}:1"), WorkerType::Prefill),
                    (format!("grpc://d{at}:1"), WorkerType::Decode),
                ]
            })
            .collect();
        let listed: Vec<_> = fleet
            .iter()
            .map(|(url, role)| (url.as_str(), *role, Some("NixlConnector")))
            .collect();
        // A prompt of the set that carries no routing key is sent by a
        // client of its own: the ring policy places it by that address.
        let requests: Vec<Prefixed> = prefix_placed()
            .into_iter()
            .enumerate()
            .map(|(at, (name, tokens, text, mut headers))| {
                if headers.is_empty() {
                    let client = format!("10.0.1.{at}").parse().expect("a header value");
                    headers.insert("x-forwarded-for", client);
                }
                (name, tokens, text, headers)
            })
            .collect();
        for (pair, prefill, decode) in [
            (
                "the ring ahead of the prefix",
                PolicyConfig::ConsistentHashing,
                prefix(256),
            ),
            (
                "the prefix ahead of the ring",
                prefix(256),
                PolicyConfig::ConsistentHashing,
            ),
            ("two depths", prefix(256), prefix(128)),
        ] {
            let settings = RouterConfig {
                mode: RoutingMode::PrefillDecode {
                    prefill_urls: vec![],
                    decode_urls: vec![],
                    prefill_policy: Some(prefill.clone()),
                    decode_policy: Some(decode.clone()),
                },
                policy: prefill.clone(),
                ..Default::default()
            };
            let registry = pd_registry(&listed);
            let classic = PolicyRegistry::new(prefill.clone());
            classic.set_prefill_policy(PolicyFactory::create_from_config(&prefill));
            classic.set_decode_policy(PolicyFactory::create_from_config(&decode));
            let engine = PolicyRegistry::for_engine(
                settings.policy.clone(),
                settings.routing_key_override.clone(),
            );
            let document = settings.policy_document().expect("the settings' document");
            let spec = AppliedSpec::validate(&document).expect("a valid document");
            engine_on(&engine, spec);
            let placed = |policies: &PolicyRegistry, inputs: PlacementInputs<'_>| {
                let pairs = pairs_of(&registry, policies);
                let placed = select_pair(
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
                let placed = placed.expect("a pair is open");
                (
                    placed.prefill.url().to_owned(),
                    placed.decode.url().to_owned(),
                )
            };
            let mut prefills = std::collections::BTreeSet::new();
            let mut decodes = std::collections::BTreeSet::new();
            for (name, tokens, text, headers) in &requests {
                let inputs = PlacementInputs {
                    tokens: tokens.as_deref(),
                    text: text.as_deref(),
                    headers: Some(headers),
                    ..Default::default()
                };
                let by_classic = placed(&classic, inputs);
                assert_eq!(placed(&engine, inputs), by_classic, "{pair}: {name}");
                prefills.insert(by_classic.0);
                decodes.insert(by_classic.1);
            }
            assert!(
                prefills.len() > 3,
                "{pair}: the prefills spread: {prefills:?}"
            );
            assert!(decodes.len() > 3, "{pair}: the decodes spread: {decodes:?}");
            assert!(registry.get_routing_snapshot(MODEL).hash_ring_is_filled());
            assert_eq!(engine.classic_made_or_asked(), 0, "{pair}");
        }
    }

    /// A model's first prompts, before a ring is kept for it, go where the
    /// `prefix_hash` policy sends them with no ring: to the worker with the
    /// fewest requests. The engine is lent a ring that holds no worker and
    /// places a head ([`Unfilled`](crate::policies::hash_ring::Unfilled)),
    /// so its ring stage ranks nobody and the fewest requests decide. The
    /// task that fills the rings lives here and never runs: nothing drives
    /// its runtime.
    #[test]
    fn the_engine_places_a_models_first_prompts_by_the_fewest_requests() {
        let urls: Vec<String> = (0..8).map(|at| format!("http://w{at:02}:8000")).collect();
        let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
        let registry = Arc::new(http_registry(&urls));
        let (classic, engine) = prefix_policies(&[64, 256]);
        let runtime = tokio::runtime::Builder::new_current_thread().build();
        let runtime = runtime.expect("a runtime");
        classic.keep_rings_warm(&registry, runtime.handle());
        engine.keep_rings_warm(&registry, runtime.handle());
        // Every worker but one holds a request.
        let idle = "http://w05:8000";
        for worker in &registry.get_all() {
            if worker.url() != idle {
                worker.increment_load();
            }
        }

        for (name, tokens, text, headers) in prefix_placed() {
            let inputs = PlacementInputs {
                tokens: tokens.as_deref(),
                text: text.as_deref(),
                headers: Some(&headers),
                ..Default::default()
            };
            assert_eq!(pick(&registry, &classic, inputs).url(), idle, "{name}");
            assert_eq!(pick(&registry, &engine, inputs).url(), idle, "{name}");
        }
        assert!(
            !registry.get_routing_snapshot(MODEL).hash_ring_is_filled(),
            "no request fills a ring while the task lives"
        );
        assert_eq!(engine.classic_made_or_asked(), 0);
    }

    /// The classic `prefix_hash` registry under the routing-key override
    /// beside one whose engine decides under the document the same settings
    /// mean.
    fn overridden_prefix_policies() -> (PolicyRegistry, PolicyRegistry) {
        use crate::config::RouterConfig;

        let settings = RouterConfig {
            policy: PolicyConfig::PrefixHash {
                prefix_token_count: 256,
                load_factor: 1.25,
                balance_abs_threshold: 10,
                cache_boundaries: vec![64, 256],
            },
            routing_key_override: RoutingKeyOverrideConfig {
                enabled: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let engine = PolicyRegistry::for_engine(
            settings.policy.clone(),
            settings.routing_key_override.clone(),
        );
        let document = settings.policy_document().expect("the settings' document");
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        engine_on(&engine, spec);
        let classic = PolicyRegistry::with_override(settings.policy, settings.routing_key_override);
        (classic, engine)
    }

    /// Under the engine a keyed request of a `prefix_hash` gateway with the
    /// routing-key override goes where the gateway's sticky map sends it. A
    /// key's first request goes to the worker the policy picks: by the key
    /// where a header handed it, by the prompt where the request's own id
    /// did. Its next requests follow that pin, whatever their prompts. A
    /// request that finds two of its key's requests on the pin is the
    /// policy's again: a header's key lands on its owner once more, and an
    /// id's key moves its pin to the worker of the new prompt. Each side
    /// counts a key's requests on its own worker objects.
    #[test]
    fn the_engine_pins_a_prefix_rings_key_where_the_sticky_map_does() {
        let urls: Vec<String> = (0..8).map(|at| format!("http://w{at:02}:8000")).collect();
        let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
        let fleets = (http_registry(&urls), http_registry(&urls));
        let (classic, engine) = overridden_prefix_policies();
        let prompt = |seed: u32| -> Vec<u32> { (0..300).map(|i| seed * 1_000 + i).collect() };
        // One request under both registries: the worker both sent it to,
        // and its two load guards.
        let step = |round: &str, header: Option<&str>, rid: Option<&str>, tokens: &[u32]| {
            let mut headers = HeaderMap::new();
            if let Some(key) = header {
                headers.insert("x-smg-routing-key", key.parse().expect("a header value"));
            }
            let inputs = PlacementInputs {
                tokens: Some(tokens),
                headers: Some(&headers),
                rid_key: rid,
                rid,
                ..Default::default()
            };
            let by_classic = answered(&fleets.0, &classic, inputs);
            let by_engine = answered(&fleets.1, &engine, inputs);
            let url = by_classic.worker().url().to_owned();
            let key = header.or(rid);
            assert_eq!(by_engine.worker().url(), url, "{key:?}, {round}");
            (url, (by_classic.into_guard(key), by_engine.into_guard(key)))
        };
        let (mut moved, mut stayed) = (0, 0);
        let mut owners = BTreeMap::new();
        for at in 0..12u32 {
            let by_header = at % 2 == 0;
            let name = if by_header {
                format!("conv-{at}")
            } else {
                format!("req-{at}")
            };
            let (header, rid) = if by_header {
                (Some(name.as_str()), None)
            } else {
                (None, Some(name.as_str()))
            };
            let mut held = Vec::new();
            let (first, guards) = step("its first request", header, rid, &prompt(at));
            held.push(guards);
            let (second, guards) = step("under its pin", header, rid, &prompt(at + 50));
            assert_eq!(second, first, "{name}: the pin");
            held.push(guards);
            let (third, guards) = step("at its pin's cap", header, rid, &prompt(at + 100));
            held.push(guards);
            let (fourth, guards) = step("behind the cap", header, rid, &prompt(at + 150));
            drop(guards);
            if third == first {
                stayed += 1;
            } else {
                moved += 1;
                assert_eq!(fourth, third, "{name}: the moved pin");
            }
            held.clear();
            let (last, _) = step("with no request left", header, rid, &prompt(at + 200));
            *owners.entry(last).or_insert(0) += 1;
        }
        assert!(
            moved >= 2 && stayed >= 2,
            "{moved} pins moved, {stayed} stayed"
        );
        assert!(owners.len() > 3, "the keys spread: {owners:?}");
        assert_eq!(engine.classic_made_or_asked(), 0);
    }

    /// The engine's request reads the model's ring only under a document
    /// that places by one, as a classic placement reads it only for a
    /// policy that walks it: a ring nobody walks is not filled.
    #[test]
    fn the_engine_reads_the_ring_under_a_document_that_places_by_one_alone() {
        let fills_the_ring = |preset: &str| {
            let registry = http_registry(&["http://h:1", "http://h:2"]);
            let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
            preset_on(&policies, preset);
            let headers = keyed_headers();
            pick(&registry, &policies, with_headers(&headers));
            registry.get_routing_snapshot(MODEL).hash_ring_is_filled()
        };
        assert!(!fills_the_ring("round_robin"));
        assert!(fills_the_ring("consistent_hashing"));
    }

    /// The engine's request reads the model's ring for the phases it is
    /// decided in alone. The three-sided settings' document walks a ring on
    /// its encode side, the side's default policy, whatever its other sides
    /// run. A pair is decided in the prefill and the decode phase: it fills
    /// the ring where one of those two sides walks it, and not for the
    /// encode side's sake. A single request of a gateway of many routers is
    /// decided under the main policy: it fills the ring where that policy
    /// walks it.
    #[test]
    fn the_engine_reads_the_ring_for_a_requests_own_phases() {
        use crate::config::{RouterConfig, RoutingMode};

        let ring = || Some(PolicyConfig::ConsistentHashing);
        let turns = || Some(PolicyConfig::RoundRobin);
        let engine_of = |main: PolicyConfig, prefill, decode, many_routers: bool| {
            let settings = RouterConfig {
                mode: RoutingMode::EncodePrefillDecode {
                    encode_urls: vec![],
                    prefill_urls: vec![],
                    decode_urls: vec![],
                    encode_policy: None,
                    prefill_policy: prefill,
                    decode_policy: decode,
                },
                policy: main,
                enable_igw: many_routers,
                ..Default::default()
            };
            let policies = PolicyRegistry::for_engine(
                settings.policy.clone(),
                settings.routing_key_override.clone(),
            );
            let document = settings.policy_document().expect("the settings' document");
            let spec = AppliedSpec::validate(&document).expect("a valid document");
            assert!(spec.needs().ring, "the encode side walks the ring");
            engine_on(&policies, spec);
            policies
        };
        let pair_fills = |prefill, decode| {
            let registry = pd_registry(&[
                ("grpc://p1:1", WorkerType::Prefill, Some("NixlConnector")),
                ("grpc://p2:1", WorkerType::Prefill, Some("NixlConnector")),
                ("grpc://d1:1", WorkerType::Decode, Some("NixlConnector")),
                ("grpc://d2:1", WorkerType::Decode, Some("NixlConnector")),
            ]);
            let policies = engine_of(PolicyConfig::RoundRobin, prefill, decode, false);
            let pairs = pairs_of(&registry, &policies);
            let headers = keyed_headers();
            let pair = select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                None,
                with_headers(&headers),
                Stated::nothing,
                None,
            );
            assert!(pair.is_ok(), "a pair is open");
            assert_eq!(policies.classic_made_or_asked(), 0);
            registry.get_routing_snapshot(MODEL).hash_ring_is_filled()
        };
        assert!(!pair_fills(None, None), "for the encode side's sake");
        assert!(pair_fills(ring(), None), "the prefill side walks it");
        assert!(pair_fills(None, ring()), "the decode side walks it");
        let single_fills = |main: PolicyConfig| {
            let registry = http_registry(&["http://h:1", "http://h:2"]);
            let policies = engine_of(main, turns(), turns(), true);
            let headers = keyed_headers();
            pick(&registry, &policies, with_headers(&headers));
            assert_eq!(policies.classic_made_or_asked(), 0);
            registry.get_routing_snapshot(MODEL).hash_ring_is_filled()
        };
        assert!(
            !single_fills(PolicyConfig::RoundRobin),
            "for the encode side's sake"
        );
        assert!(
            single_fills(PolicyConfig::ConsistentHashing),
            "the main policy walks it"
        );
    }

    /// The selection metric's lines for [`MODEL`] as a recorder renders
    /// them: each line's policy label with its count.
    fn selections_by_policy(rendered: &str) -> BTreeMap<String, u64> {
        let label = "policy=\"";
        let mut counted = BTreeMap::new();
        for line in rendered.lines() {
            if !line.starts_with("smg_worker_selection_total{") {
                continue;
            }
            let (labels, count) = line.rsplit_once(' ').expect("a sample's value");
            let from = labels.find(label).expect("the policy label") + label.len();
            let policy = labels[from..].split('"').next().expect("the label's value");
            let count: u64 = count.parse().expect("a count");
            *counted.entry(policy.to_owned()).or_insert(0) += count;
        }
        counted
    }

    /// The proof's two requests beside the count of classic policy objects:
    /// a keyed request under a ring policy, and a request whose text the
    /// document reads. The registry is the one a gateway makes where
    /// Grand Central runs, and the engine's document is the one the
    /// same settings mean. Each selection is counted under the name the
    /// settings give the policy, which is the label of the profile their
    /// document makes of it. The text questions are the document's. No
    /// classic policy object was made, and none was asked to place.
    #[test]
    fn a_keyed_request_and_a_request_whose_text_is_read_ask_no_classic_policy() {
        use crate::config::RouterConfig;

        let cache_aware = PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096);
        for (policy, reads_text) in [
            (PolicyConfig::ConsistentHashing, false),
            (cache_aware, true),
        ] {
            let name = policy.name();
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
            let settings = RouterConfig {
                policy,
                ..Default::default()
            };
            let policies = PolicyRegistry::for_engine(
                settings.policy.clone(),
                settings.routing_key_override.clone(),
            );
            let document = settings.policy_document().expect("the settings' document");
            lending_engine_on(&policies, &document, &registry);
            assert_eq!(
                policies.any_policy_needs_request_text(None),
                reads_text,
                "{name}"
            );
            assert_eq!(policies.pair_needs_request_text(), reads_text, "{name}");

            let mut headers = HeaderMap::new();
            headers.insert("x-smg-routing-key", HeaderValue::from_static("session-A"));
            let inputs = PlacementInputs {
                text: Some("the words of a prompt its route read for the placement"),
                headers: Some(&headers),
                ..Default::default()
            };
            metrics::with_local_recorder(&recorder, || {
                let first = pick(&registry, &policies, inputs);
                let again = pick(&registry, &policies, inputs);
                assert_eq!(again.url(), first.url(), "{name}: the key's worker");
            });
            let counted = selections_by_policy(&handle.render());
            assert_eq!(counted, BTreeMap::from([(name.to_owned(), 2)]), "{name}");
            assert_eq!(policies.classic_made_or_asked(), 0, "{name}");
        }
    }

    /// While Grand Central decides, a single request's placement
    /// observes the match ratio a classic cache-aware selection observes of
    /// the worker it chose: the share of the request's blocks the engine's
    /// placement states its worker holds. A prompt's first request reads a
    /// miss, and its next request, which goes back to its worker, reads
    /// every block: a prompt held as text and one held as token ids read
    /// the same. Under a document whose stages read no prompt's holder the
    /// series stays silent, as it is under a classic policy that is not
    /// cache-aware. No classic policy object is made or asked.
    #[test]
    fn a_request_the_engine_places_observes_its_match_ratio() {
        use metrics_exporter_prometheus::{Matcher, PrometheusBuilder};

        use crate::{
            config::RouterConfig, observability::metrics::CACHE_AWARE_MATCH_RATIO_BUCKETS,
        };

        const SERIES: &str = "smg_cache_aware_match_ratio";
        let observed = |policy: PolicyConfig, inputs: PlacementInputs<'_>| {
            let recorder = PrometheusBuilder::new()
                .set_buckets_for_metric(
                    Matcher::Full(String::from(SERIES)),
                    CACHE_AWARE_MATCH_RATIO_BUCKETS,
                )
                .expect("the series' buckets")
                .build_recorder();
            let handle = recorder.handle();
            let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
            let settings = RouterConfig {
                policy,
                ..Default::default()
            };
            let policies = PolicyRegistry::for_engine(
                settings.policy.clone(),
                settings.routing_key_override.clone(),
            );
            let document = settings.policy_document().expect("the settings' document");
            lending_engine_on(&policies, &document, &registry);
            let went_back = metrics::with_local_recorder(&recorder, || {
                let first = pick(&registry, &policies, inputs);
                pick(&registry, &policies, inputs).url() == first.url()
            });
            assert_eq!(policies.classic_made_or_asked(), 0);
            let rendered = handle.render();
            let lines = rendered.lines().filter(|line| line.starts_with(SERIES));
            (went_back, lines.map(str::to_owned).collect::<Vec<_>>())
        };
        let text = "the words of one prompt, said twice. ".repeat(8);
        let tokens: Vec<u32> = (0..512).collect();
        let as_text = PlacementInputs {
            text: Some(&text),
            ..Default::default()
        };
        let as_tokens = PlacementInputs {
            tokens: Some(&tokens),
            ..Default::default()
        };
        for inputs in [as_text, as_tokens] {
            let cache_aware = PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096);
            let (went_back, cache_aware) = observed(cache_aware, inputs);
            assert!(went_back, "the prompt's next request goes to its worker");
            for series in [
                "smg_cache_aware_match_ratio_bucket{le=\"0\"} 1",
                "smg_cache_aware_match_ratio_bucket{le=\"0.9\"} 1",
                "smg_cache_aware_match_ratio_bucket{le=\"1\"} 2",
                "smg_cache_aware_match_ratio_sum 1",
                "smg_cache_aware_match_ratio_count 2",
            ] {
                assert!(
                    cache_aware.iter().any(|line| line == series),
                    "missing {series} in {cache_aware:#?}"
                );
            }
        }
        let (went_back, round_robin) = observed(PolicyConfig::RoundRobin, as_text);
        assert!(!went_back, "the list's turn moves on");
        assert_eq!(round_robin, Vec::<String>::new());
    }

    /// While Grand Central decides, a pair observes the match ratio
    /// once: the share of the request's blocks the engine's placement
    /// states its prefill holds. A prompt's first pair reads a miss, and
    /// its next pair, which goes back to its prefill, reads every block.
    /// Both sides read who holds the prompt here, and each pair is one
    /// sample: a classic pair observes each cache-aware side by that side's
    /// own policy, so two samples a pair. Under a document whose prefill
    /// side reads no prompt's holder the series stays silent, whatever its
    /// decode side reads.
    #[test]
    fn a_pair_the_engine_places_observes_its_prefills_match_ratio_once() {
        use metrics_exporter_prometheus::{Matcher, PrometheusBuilder};

        use crate::observability::metrics::CACHE_AWARE_MATCH_RATIO_BUCKETS;

        const SERIES: &str = "smg_cache_aware_match_ratio";
        let observed = |prefill: &str, decode: &str| {
            let recorder = PrometheusBuilder::new()
                .set_buckets_for_metric(
                    Matcher::Full(String::from(SERIES)),
                    CACHE_AWARE_MATCH_RATIO_BUCKETS,
                )
                .expect("the series' buckets")
                .build_recorder();
            let handle = recorder.handle();
            let registry = pd_registry(&[
                ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
                ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
                ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
                ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
            ]);
            let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
            let document = PolicySpec::pair_presets(prefill, decode);
            let spec = AppliedSpec::validate(&document.expect("the pair presets"));
            engine_on(&policies, spec.expect("a valid document"));
            let pairs = pairs_of(&registry, &policies);
            let tokens: Vec<u32> = (0..512).collect();
            let inputs = PlacementInputs {
                tokens: Some(&tokens),
                ..Default::default()
            };
            // One pair placed, and the prefill it went to: its guards end
            // with the statement.
            let prefill_of_a_pair = || {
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
                let pair = pair.expect("the engine places the pair");
                pair.prefill.url().to_owned()
            };
            let went_back = metrics::with_local_recorder(&recorder, || {
                let first = prefill_of_a_pair();
                prefill_of_a_pair() == first
            });
            let rendered = handle.render();
            let lines = rendered.lines().filter(|line| line.starts_with(SERIES));
            (went_back, lines.map(str::to_owned).collect::<Vec<_>>())
        };
        let (went_back, both) = observed("cache_aware", "cache_aware");
        assert!(went_back, "the prompt's next pair goes to its prefill");
        for series in [
            "smg_cache_aware_match_ratio_bucket{le=\"0\"} 1",
            "smg_cache_aware_match_ratio_bucket{le=\"0.9\"} 1",
            "smg_cache_aware_match_ratio_bucket{le=\"1\"} 2",
            "smg_cache_aware_match_ratio_sum 1",
            "smg_cache_aware_match_ratio_count 2",
        ] {
            assert!(
                both.iter().any(|line| line == series),
                "missing {series} in {both:#?}"
            );
        }
        let (_, decode_alone) = observed("round_robin", "cache_aware");
        assert_eq!(decode_alone, Vec::<String>::new());
    }

    // ---- a traced request under Grand Central ------------------------------------------------

    /// One row of a decision record as these cases read it: its policy, its
    /// origin, its worker (empty where the row names none) and its
    /// candidates.
    type TracedRow = (String, String, String, Vec<String>);

    /// The rows of the decision record in scope.
    fn traced_rows() -> Vec<TracedRow> {
        let text = |value: &serde_json::Value| value.as_str().unwrap_or_default().to_owned();
        let rows = cache_trace::captured_selections();
        rows.iter()
            .map(|row| {
                let candidates = row["candidates"].as_array().into_iter().flatten();
                let candidates = candidates.map(|candidate| text(&candidate["worker"]));
                (
                    text(&row["policy"]),
                    text(&row["origin"]),
                    text(&row["worker"]),
                    candidates.collect(),
                )
            })
            .collect()
    }

    /// A row Grand Central's placement writes: under `policy`, with
    /// `worker` picked from `candidates`.
    fn by_engine(policy: &str, worker: &str, candidates: &[&str]) -> TracedRow {
        let candidates = candidates.iter().map(|&url| url.to_owned()).collect();
        (
            policy.to_owned(),
            "engine".to_owned(),
            worker.to_owned(),
            candidates,
        )
    }

    /// The registry of a gateway that was supplied `document` beside its
    /// default settings, as its start makes it of that configuration
    /// (`PolicyRegistry::of_config`); `pair` makes the configuration a pair
    /// gateway's.
    pub(super) fn supplied_with(document: &PolicySpec, pair: bool) -> PolicyRegistry {
        use crate::config::{RouterConfig, RoutingMode};

        let mut config = RouterConfig {
            grand_central: true,
            policy_spec: Some(document.clone()),
            ..Default::default()
        };
        if pair {
            config.mode = RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: None,
                decode_policy: None,
            };
        }
        let policies = PolicyRegistry::of_config(&config);
        assert!(policies.runs_supplied_document());
        policies
    }

    /// A gateway takes a spec that states a sessions rule beside a match on
    /// a fact of the request: its table of stages says the word of the
    /// placing calls, whose sum opens the rule (`RouterConfig::hosted_stages`).
    /// The spec goes the start's own way: the builder reads the file, the
    /// document in force is the supplied one, and the gateway's check takes
    /// it over its stock table. The placement then pins a keyed request
    /// under the binding that takes it. A session's long prompts go under
    /// the first binding and its short ones under the second, to one
    /// worker: the bindings of a model share a key's pin. A request that
    /// carries no key takes the list's turns under either binding, and the
    /// session's pin stands behind them.
    #[test]
    fn a_gateway_takes_a_sessions_rule_beside_a_match_and_pins_a_keyed_request() {
        use crate::config::RouterConfig;

        fn sent(
            registry: &WorkerRegistry,
            policies: &PolicyRegistry,
            tokens: &[u32],
            headers: &HeaderMap,
        ) -> String {
            let inputs = PlacementInputs {
                tokens: Some(tokens),
                headers: Some(headers),
                ..Default::default()
            };
            let placed = answered(registry, policies, inputs);
            let url = placed.worker().url().to_owned();
            // Sent and ended, as a route does: the guard is the send, and
            // its drop the end.
            drop(placed.into_guard(None));
            url
        }

        let text = "apiVersion: smg.policy/v1\n\
                    view:\n  headers: [x-talk]\n\
                    profiles:\n  turns:\n    filter: [healthy]\n    pick: round-robin\n\
                    bindings:\n\
                    - match: {model: \"*\", prompt_tokens: {min: 8}}\n  profile: turns\n  sessions: {sticky_header: x-talk}\n\
                    - match: {model: \"*\"}\n  profile: turns\n  sessions: {sticky_header: x-talk}\n";
        let dir = tempfile::tempdir().expect("a temporary directory");
        let path = dir.path().join("routing.yaml");
        let path = path.to_str().expect("a UTF-8 path");
        std::fs::write(path, text).expect("the document is written");
        let config = RouterConfig::builder()
            .regular_mode(vec!["http://h:1".to_string()])
            .grand_central(true)
            .maybe_policy_spec_path(Some(path))
            .build()
            .expect("the builder takes the supplied spec");
        let in_force = config
            .policy_document_in_force()
            .expect("a document in force");
        assert_eq!(in_force.bindings.len(), 2, "the supplied document");
        assert!(in_force
            .bindings
            .iter()
            .all(|binding| binding.sessions.is_some()));
        let spec = config
            .hosted_policy(&in_force, &config.stage_table(None))
            .expect("the gateway's check takes a rule beside a match");
        let policies = PolicyRegistry::of_config(&config);
        assert!(policies.runs_supplied_document());
        engine_on(&policies, spec);

        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3", "http://h:4"]);
        let mut session = HeaderMap::new();
        session.insert("x-talk", "s-1".parse().expect("a header value"));
        let plain = HeaderMap::new();
        let (long, short): (Vec<u32>, Vec<u32>) = ((0..300).collect(), (0..4).collect());

        let owner = sent(&registry, &policies, &long, &session);
        for turn in 0..8 {
            let again = sent(&registry, &policies, &long, &session);
            assert_eq!(again, owner, "turn {turn} of the session's long prompts");
        }
        for turn in 0..4 {
            let again = sent(&registry, &policies, &short, &session);
            assert_eq!(again, owner, "turn {turn} of the session's short prompts");
        }
        let turns = |tokens: &[u32]| -> std::collections::BTreeSet<String> {
            (0..8)
                .map(|_| sent(&registry, &policies, tokens, &plain))
                .collect()
        };
        let (of_long, of_short) = (turns(&long), turns(&short));
        assert!(of_long.len() > 1, "{of_long:?}");
        assert!(of_short.len() > 1, "{of_short:?}");
        assert_eq!(sent(&registry, &policies, &long, &session), owner);
    }

    /// A request names the profile that decides it by its
    /// `x-smg-policy-profile` header, under a spec whose binding says
    /// `override: allowed`. The gateway's check takes that spec: its table
    /// of stages says that it hands the engine the name
    /// (`RouterConfig::stage_table`). A request that states no such header
    /// goes to the binding's own profile's one worker, and one that names
    /// `turns` takes that profile's turns over the list. A name the binding
    /// cannot take is the request's miss of that kind, which a route
    /// answers 400 under a code of its own ([`unknown_profile`]).
    /// The name is the header's bytes, whole: one of other letters, one
    /// that goes on behind a profile's name and one too long to be a name
    /// are each no profile's.
    ///
    /// Under a spec that says no such word the header is not read, and with
    /// Grand Central off no line reads it: a request that names a profile
    /// nobody wrote is placed as any other.
    #[test]
    fn a_request_names_its_profile_by_its_header() {
        use std::collections::BTreeSet;

        use crate::config::RouterConfig;

        let spec = |binding: &str| -> PolicySpec {
            let text = format!(
                r#"{{"apiVersion":"smg.policy/v1",
                    "profiles":{{
                      "first":{{"filter":["healthy"],"pick":"passthrough"}},
                      "turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
                    "bindings":[{{"match":{{"model":"*"}},{binding}}}]}}"#
            );
            serde_json::from_str(&text).expect("a policy spec")
        };
        let under = |document: &PolicySpec| {
            let policies = supplied_with(document, false);
            let settings = RouterConfig::default();
            let spec = settings.hosted_policy(document, &settings.stage_table(None));
            engine_on(&policies, spec.expect("the gateway's check takes the spec"));
            policies
        };
        let naming = |name: &str| {
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-policy-profile", name.parse().expect("a value"));
            headers
        };
        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
        let placed = |policies: &PolicyRegistry, headers: &HeaderMap| {
            let inputs = PlacementInputs {
                headers: Some(headers),
                ..Default::default()
            };
            let pool = RoutingPool::HttpRegular;
            let stated = Stated::nothing;
            select_single(&registry, policies, MODEL, pool, None, inputs, stated)
                .map(|placed| placed.worker().url().to_owned())
        };
        let turns = |policies: &PolicyRegistry, headers: &HeaderMap| -> BTreeSet<String> {
            let sent = |_| placed(policies, headers).expect("a worker");
            (0..6).map(sent).collect()
        };

        let allowed = under(&spec(r#""profile":"first","override":"allowed""#));
        let own = turns(&allowed, &HeaderMap::new());
        assert_eq!(own.len(), 1, "{own:?}: the binding's own profile");
        assert_eq!(turns(&allowed, &naming("first")), own, "its own by name");
        let turned = turns(&allowed, &naming("turns"));
        assert_eq!(turned.len(), 3, "{turned:?}: the named profile's turns");
        let long = "n".repeat(257);
        let pool = candidates(&registry, MODEL, RoutingPool::HttpRegular, None);
        for name in ["nobody", "Turns", "turns .", long.as_str()] {
            let miss = placed(&allowed, &naming(name)).expect_err(name);
            assert_eq!(miss, SingleMiss::Unnamed(Unnamed::Profile), "{name}");
            let answer = match miss_failure(miss, pool.as_slice(), MODEL, false) {
                PlacementFailure::Refused(answer) => answer,
                other => panic!("{name}: {other:?}"),
            };
            assert_eq!(answer.status(), StatusCode::BAD_REQUEST, "{name}");
        }

        let locked = under(&spec(r#""profile":"first""#));
        assert_eq!(turns(&locked, &naming("turns")).len(), 1, "not read");
        assert_eq!(turns(&locked, &naming("nobody")).len(), 1, "not read");
        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        assert!(classic.engine().is_none(), "Grand Central is off");
        assert!(
            placed(&classic, &naming("nobody")).is_ok(),
            "no line reads it"
        );
    }

    /// A pair's request names its profile by the same header, and the one
    /// name decides both of its sides. Under a pair's binding that says
    /// `override: allowed`, a request that states no such header takes the
    /// binding's own profile's one pair, and one that names `turns` takes
    /// that profile's turns over both lists. A name the binding cannot take
    /// is the pair's miss, answered 400 for no side.
    #[test]
    fn a_pair_names_its_profile_by_its_header() {
        use std::collections::BTreeSet;

        use crate::config::RouterConfig;

        let text = r#"{"apiVersion":"smg.policy/v1",
            "profiles":{
              "first":{"filter":["healthy"],"pick":"passthrough"},
              "turns":{"filter":["healthy"],"pick":"round-robin"}},
            "bindings":[{"match":{"model":"*"},"plan":"pd-pair",
              "profiles":{"prefill":"first","decode":"first"},
              "override":"allowed"}]}"#;
        let document: PolicySpec = serde_json::from_str(text).expect("a policy spec");
        let policies = supplied_with(&document, true);
        let settings = RouterConfig::default();
        let spec = settings.hosted_policy(&document, &settings.stage_table(None));
        engine_on(&policies, spec.expect("the gateway's check takes the spec"));
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let index = pairs_of(&registry, &policies);
        let placed = |headers: &HeaderMap| {
            let inputs = PlacementInputs {
                headers: Some(headers),
                ..Default::default()
            };
            let stated = Stated::nothing;
            select_pair(
                &registry, &policies, MODEL, &index, None, None, inputs, stated, None,
            )
            .ok()
            .map(|pair| (pair.prefill.url().to_owned(), pair.decode.url().to_owned()))
        };
        let naming = |name: &str| {
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-policy-profile", name.parse().expect("a value"));
            headers
        };
        let turns = |headers: &HeaderMap| -> BTreeSet<(String, String)> {
            (0..6).map(|_| placed(headers).expect("a pair")).collect()
        };
        let own = turns(&HeaderMap::new());
        assert_eq!(own.len(), 1, "{own:?}: the binding's own profile");
        let turned = turns(&naming("turns"));
        assert!(turned.len() > 1, "{turned:?}: the named profile's turns");
        let nobody = naming("nobody");
        let inputs = PlacementInputs {
            headers: Some(&nobody),
            ..Default::default()
        };
        let stated = Stated::nothing;
        let failed = select_pair(
            &registry, &policies, MODEL, &index, None, None, inputs, stated, None,
        );
        let PairFailure { role, verdict } = *failed.err().expect("no profile's name");
        assert_eq!(role, WorkerRole::Single);
        let answer = match verdict {
            PlacementFailure::Refused(answer) => answer,
            other => panic!("{other:?}"),
        };
        assert_eq!(answer.status(), StatusCode::BAD_REQUEST);
    }

    /// A traced single request Grand Central placed records one row, as
    /// a classic selection does (`PolicyRegistry::select_worker_for_model`,
    /// `model_gateway/src/policies/registry.rs:711-716`): the pool's list as
    /// the engine was lent it, and the worker picked under the label of the
    /// profile that picked. A request the engine places nowhere records a
    /// row with no worker, where classic writes its policy's row with no
    /// worker: under the name the settings give the main policy in a
    /// gateway of settings alone, and under no name in one that was
    /// supplied its document, where the settings name nothing that runs.
    /// The rows' origin is `engine`, where classic writes `policy`, and
    /// they hold no prediction, score or gate.
    #[tokio::test]
    async fn a_traced_single_of_the_engine_records_its_pick_under_its_profiles_label() {
        let (one, two) = ("http://h:1", "http://h:2");
        let of_settings = PolicyRegistry::new(PolicyConfig::RoundRobin);
        assert!(!of_settings.runs_supplied_document());
        let document = PolicySpec::preset("round_robin").expect("a stock preset");
        let supplied = supplied_with(&document, false);
        assert_ne!(
            supplied.policy_name(),
            "round_robin",
            "the default settings"
        );
        for (policies, preset, unnamed) in [
            (of_settings, "random", "round_robin"),
            (supplied, "round_robin", ""),
        ] {
            let registry = http_registry(&[one, two]);
            preset_on(&policies, preset);
            let nobody = |_: &dyn Worker| false;
            let refused = PlacementInputs {
                candidate_filter: Some(&nobody),
                ..Default::default()
            };
            let (picked, rows, whole) = cache_trace::scope(true, async {
                let picked = pick(&registry, &policies, PlacementInputs::default());
                let pool = RoutingPool::HttpRegular;
                let stated = Stated::nothing;
                let none = select_single(&registry, &policies, MODEL, pool, None, refused, stated);
                assert!(none.is_err(), "the request's rule takes no worker");
                (picked, traced_rows(), cache_trace::captured_selections())
            })
            .await;
            assert_eq!(
                rows,
                [
                    by_engine(preset, picked.url(), &[one, two]),
                    by_engine(unnamed, "", &[one, two]),
                ],
                "{preset}"
            );
            for row in &whole {
                let stated = (&row["prediction"], &row["scores"], &row["gates"]);
                let nothing = serde_json::json!([]);
                assert_eq!(stated, (&serde_json::Value::Null, &nothing, &nothing));
            }
        }
    }

    /// `stock` with the two profiles it names `prefill` and `decode` under
    /// the names `first` and `second`, and each binding's word for a side
    /// turned to the new name. Its other profiles stand as they are.
    fn with_sides_renamed(stock: &PolicySpec) -> PolicySpec {
        let mut renamed = stock.clone();
        for (side, name) in [("prefill", "first"), ("decode", "second")] {
            let profile = renamed.profiles.remove(side).expect("the side's profile");
            renamed.profiles.insert(name.to_owned(), profile);
            for binding in &mut renamed.bindings {
                if let Some(of_side) = binding.profiles.get_mut(side) {
                    name.clone_into(of_side);
                }
            }
        }
        renamed
    }

    /// A traced pair Grand Central placed records the two rows a
    /// classic pair's selections write, the prefill's and then the decode's
    /// (`PolicyRegistry::select_worker_for_model`,
    /// `model_gateway/src/policies/registry.rs:711-716`, asked once a side):
    /// each side's pool as it stood ahead of the engine's call, and the
    /// side's worker. The rows' origin is `engine`, where classic writes
    /// `policy`.
    ///
    /// In a gateway of settings alone the document is the one the settings
    /// mean, whose two profiles are named for their sides: each row is
    /// under the name the settings give its side's policy, as classic's.
    /// Under profiles with names of their own, each row is under its
    /// profile's label, which is its name unless the profile is a labelled
    /// model's. In a gateway that was supplied its document, the
    /// same profiles named for their sides stand under their own labels:
    /// the settings name nothing that runs. Under a supplied document that
    /// picks the decode behind its prefill the record of such a pair, which
    /// names no worker, holds the prefill's row alone, because that decode
    /// may be decided again after the record is written. A decode the
    /// engine booked with its prefill has its row under that document too.
    #[tokio::test]
    async fn a_traced_pair_of_the_engine_records_both_picks_each_under_its_sides_policy() {
        use crate::{
            config::{RouterConfig, RoutingMode},
            policies::Side as PairSide,
        };

        let settings = RouterConfig {
            mode: RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: Some(PolicyConfig::Random),
                decode_policy: Some(PolicyConfig::RoundRobin),
            },
            ..Default::default()
        };
        // A gateway of these settings, its sides named as its routers name
        // them at their build.
        let of_settings = || {
            let (main, mode) = (&settings.policy, &settings.mode);
            let policies = PolicyRegistry::new(main.clone());
            policies.set_side_policy(PairSide::Prefill, mode.get_prefill_policy(main));
            policies.set_side_policy(PairSide::Decode, mode.get_decode_policy(main));
            assert!(!policies.runs_supplied_document());
            policies
        };
        let stock = settings.policy_document().expect("the settings' document");
        let renamed = with_sides_renamed(&stock);
        let mut later = stock.clone();
        later.plans.pd_pair.decode = DecodePick::AfterPrefill;
        let (prefill, decode) = ("grpc://p:1", "grpc://d:1");
        let both = |names: [&str; 2]| {
            vec![
                by_engine(names[0], prefill, &[prefill]),
                by_engine(names[1], decode, &[decode]),
            ]
        };
        for (document, policies, expected) in [
            (&stock, of_settings(), both(["random", "round_robin"])),
            (&renamed, of_settings(), both(["first", "second"])),
            (
                &stock,
                supplied_with(&stock, true),
                both(["prefill", "decode"]),
            ),
            (
                &later,
                supplied_with(&later, true),
                vec![by_engine("prefill", prefill, &[prefill])],
            ),
        ] {
            let registry = one_pair();
            let spec = AppliedSpec::validate(document);
            engine_on(&policies, spec.expect("a valid document"));
            registry
                .get_by_url(prefill)
                .expect("registered")
                .increment_load();
            let (rows, whole) = cache_trace::scope(true, async {
                let pair = pair_from(&registry, &policies).expect("the engine places the pair");
                assert_eq!((pair.prefill.url(), pair.decode.url()), (prefill, decode));
                (traced_rows(), cache_trace::captured_selections())
            })
            .await;
            assert_eq!(rows, expected);
            let loads = whole.iter().map(|row| row["candidates"][0]["load"].clone());
            let loads: Vec<_> = loads.collect();
            assert_eq!(loads, [1, 0][..expected.len()], "each pool as it stood");
        }
    }

    /// The selection metric's lines as a recorder renders them: the count
    /// under each worker type with its policy label. A line's labels are
    /// read between its commas, each by its whole name, and a value between
    /// its quotes: no value of these cases holds a comma or a quote.
    fn selections_by_side(rendered: &str) -> BTreeMap<(String, String), u64> {
        let mut counted = BTreeMap::new();
        for line in rendered.lines() {
            let Some(sample) = line.strip_prefix("smg_worker_selection_total{") else {
                continue;
            };
            let (labels, count) = sample.rsplit_once("} ").expect("a sample's value");
            let labelled = |name: &str| {
                let value = labels.split(',').find_map(|label| {
                    let (key, value) = label.split_once('=')?;
                    (key == name).then(|| value.trim_matches('"').to_owned())
                });
                value.expect("the label")
            };
            let under = (labelled("worker_type"), labelled("policy"));
            let count: u64 = count.parse().expect("a count");
            *counted.entry(under).or_insert(0) += count;
        }
        counted
    }

    /// A placed pair's two selections are counted under the names of its two
    /// rows, each side's under its own, on both roads and traced or not. The
    /// settings name the prefill side's policy `random` and the decode
    /// side's `round_robin`. Each registry is the one a gateway's start
    /// makes of them (`PolicyRegistry::of_config`), with the option off for
    /// the classic pair and on for the engine's.
    ///
    /// Each cell places the pair twice, untraced and then traced. It reads
    /// what each placement added to the counter, one under each line, and
    /// the traced request's rows.
    ///
    /// A classic pair is counted under its two policies' names, and its
    /// rows are under them. Grand Central under the document those settings
    /// mean, whose two profiles are named for their sides, counts each side
    /// under the name the settings give that side's policy, as its row
    /// reads: the lines a classic pair counts. In a gateway that was
    /// supplied that document, the profiles named for their sides stand
    /// under their own labels in the rows and in the counter.
    ///
    /// Two cells hand a gateway that was supplied no document a copy of the
    /// settings' document turned by hand: the settings write neither. Under
    /// the copy whose profiles have names of their own, each side is counted
    /// under its profile's name. Under the copy that picks the decode behind
    /// its prefill, the decode has no row, and it is counted under the name
    /// the settings give its side's policy all the same. That cell stops at
    /// the pair's first decision: it asks no decode again.
    #[tokio::test]
    async fn a_placed_pair_is_counted_under_each_sides_row_name() {
        use crate::{
            config::{RouterConfig, RoutingMode},
            policies::Side as PairSide,
        };

        let settings = RouterConfig {
            mode: RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: Some(PolicyConfig::Random),
                decode_policy: Some(PolicyConfig::RoundRobin),
            },
            ..Default::default()
        };
        // The registry a gateway's start makes of these settings, with the
        // option on or off and a document supplied or not, its sides named
        // as its routers name them at their build.
        let gateway = |grand_central: bool, supplied: Option<&PolicySpec>| {
            let config = RouterConfig {
                grand_central,
                policy_spec: supplied.cloned(),
                ..settings.clone()
            };
            let (main, mode) = (&config.policy, &config.mode);
            let policies = PolicyRegistry::of_config(&config);
            policies.set_side_policy(PairSide::Prefill, mode.get_prefill_policy(main));
            policies.set_side_policy(PairSide::Decode, mode.get_decode_policy(main));
            assert_eq!(policies.keeps_classic_policies(), !grand_central);
            assert_eq!(policies.runs_supplied_document(), supplied.is_some());
            policies
        };
        let stock = settings.policy_document().expect("the settings' document");
        let renamed = with_sides_renamed(&stock);
        let mut later = stock.clone();
        later.plans.pd_pair.decode = DecodePick::AfterPrefill;
        let (prefill, decode) = ("grpc://p:1", "grpc://d:1");
        let as_classic = ["random", "round_robin"];
        let (classic, of_settings) = (gateway(false, None), || gateway(true, None));
        let supplied = gateway(true, Some(&stock));
        // A cell: the document its engine runs, none for the classic pair,
        // its registry, the names of its two lines and the count of rows
        // its traced request writes.
        let cells = [
            (None, classic, as_classic, 2),
            (Some(&stock), of_settings(), as_classic, 2),
            (Some(&renamed), of_settings(), ["first", "second"], 2),
            (Some(&stock), supplied, ["prefill", "decode"], 2),
            (Some(&later), of_settings(), as_classic, 1),
        ];
        // One recorder for every cell, and what the counter gained since
        // its last read.
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let mut counted = BTreeMap::new();
        let mut gained = || {
            let now = selections_by_side(&handle.render());
            let since = |(line, count): (&(String, String), &u64)| {
                let before = counted.get(line).copied().unwrap_or(0);
                (*count != before).then(|| (line.clone(), count - before))
            };
            let fresh: BTreeMap<_, _> = now.iter().filter_map(since).collect();
            counted = now;
            fresh
        };
        for (document, policies, names, written) in cells {
            let origin = document.map_or("policy", |_| "engine");
            let cell = format!("{origin}, {written} rows: {names:?}");
            let registry = one_pair();
            if let Some(document) = document {
                let spec = AppliedSpec::validate(document);
                engine_on(&policies, spec.expect("a valid document"));
            }
            let place = || {
                let placed = || pair_from(&registry, &policies);
                let pair = metrics::with_local_recorder(&recorder, placed);
                let pair = pair.expect("the pair is placed");
                assert_eq!((pair.prefill.url(), pair.decode.url()), (prefill, decode));
            };
            // One under each line a placement, untraced and traced.
            let line = |side: &str, name: &str| ((side.to_owned(), name.to_owned()), 1);
            let lines = [line("prefill", names[0]), line("decode", names[1])];
            let lines = BTreeMap::from(lines);
            place();
            assert_eq!(gained(), lines, "{cell}, untraced");
            let rows = cache_trace::scope(true, async {
                place();
                traced_rows()
            })
            .await;
            assert_eq!(gained(), lines, "{cell}, traced");
            let row = |name: &str, worker: &str| -> TracedRow {
                let (worker, origin) = (worker.to_owned(), origin.to_owned());
                (name.to_owned(), origin, worker.clone(), vec![worker])
            };
            let stated = [row(names[0], prefill), row(names[1], decode)];
            assert_eq!(rows, stated[..written], "{cell}");
        }
    }

    /// A traced pair Grand Central did not place records one row, with
    /// no worker, where its refusal is judged from the pools: the pool of
    /// the side judged to have nobody the request may use. A decline that
    /// names no side, as an unbound plan's, records none. In a gateway of
    /// settings alone the row is under the name the
    /// settings give that side's policy, and in one that was supplied its
    /// document under no name. A classic pair whose decode selection names
    /// nobody leaves the prefill's row and then the decode's
    /// (`model_gateway/src/policies/registry.rs:711-716`, once a side): the
    /// engine's call names no prefill where it names no pair.
    #[tokio::test]
    async fn a_traced_pair_the_engine_did_not_place_records_the_side_that_had_nobody() {
        let (prefill, decode) = ("grpc://p:1", "grpc://d:1");
        let document = PolicySpec::pair_presets("random", "round_robin");
        let document = document.expect("the pair presets");
        let of_settings = PolicyRegistry::new(PolicyConfig::RoundRobin);
        of_settings.set_side_policy(crate::policies::Side::Prefill, &PolicyConfig::Random);
        for (policies, names) in [
            (of_settings, ["round_robin", "random"]),
            (supplied_with(&document, true), ["", ""]),
        ] {
            let registry = one_pair();
            let spec = AppliedSpec::validate(&document);
            engine_on(&policies, spec.expect("a valid document"));
            let no_decode = |worker: &dyn Worker| worker.url() != decode;
            let no_prefill = |worker: &dyn Worker| worker.url() != prefill;
            let refused = |rule: CandidateFilter<'_>| {
                let inputs = PlacementInputs {
                    candidate_filter: Some(rule),
                    ..Default::default()
                };
                let pairs = pairs_of(&registry, &policies);
                let stated = Stated::nothing;
                let placed = select_pair(
                    &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
                );
                placed.err().expect("the engine places no pair").role
            };
            let (roles, rows) = cache_trace::scope(true, async {
                let roles = [refused(&no_decode), refused(&no_prefill)];
                (roles, traced_rows())
            })
            .await;
            assert_eq!(roles, [WorkerRole::Decode, WorkerRole::Prefill]);
            assert_eq!(
                rows,
                [
                    by_engine(names[0], "", &[decode]),
                    by_engine(names[1], "", &[prefill]),
                ],
                "{names:?}"
            );
        }
    }

    /// A traced pair the engine declined by name records one row with no
    /// worker too: the pool of the side its refusal names. Two prefills and
    /// one decode under the stock pair of two hash rings: the number `1`
    /// reaches the second prefill and none of its partners, so the engine
    /// declines for the decode side and the row is the decodes'. The number
    /// `2` reaches no prefill: the engine declines for the prefill side,
    /// and the row is the prefills'.
    #[tokio::test]
    async fn a_traced_pair_the_engine_declined_records_the_side_its_refusal_names() {
        let (prefills, decode) = (["grpc://p:1", "grpc://p:2"], "grpc://d:1");
        let registry = pd_registry(&[
            (prefills[0], WorkerType::Prefill, None),
            (prefills[1], WorkerType::Prefill, None),
            (decode, WorkerType::Decode, None),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
        let document = PolicySpec::pair_presets("consistent_hashing", "consistent_hashing");
        let spec = AppliedSpec::validate(&document.expect("the pair presets"));
        engine_on(&policies, spec.expect("a valid document"));
        for (number, role, pool) in [
            ("1", WorkerRole::Decode, &[decode][..]),
            ("2", WorkerRole::Prefill, &prefills[..]),
        ] {
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-target-worker", number.parse().expect("a value"));
            let (failure, rows) = cache_trace::scope(true, async {
                let inputs = PlacementInputs {
                    headers: Some(&headers),
                    ..Default::default()
                };
                let pairs = pairs_of(&registry, &policies);
                let stated = Stated::nothing;
                let placed = select_pair(
                    &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
                );
                let failure = placed.err().expect("the number reaches nobody on a side");
                (failure, traced_rows())
            })
            .await;
            assert_eq!(failure.role, role, "number {number}");
            assert!(
                matches!(
                    failure.verdict,
                    PlacementFailure::PolicyDeclined("target-worker")
                ),
                "{:?}",
                failure.verdict
            );
            assert_eq!(
                rows,
                [by_engine("consistent_hashing", "", pool)],
                "number {number}"
            );
        }
    }

    /// A traced pair whose decision the engine refuses keeps its one row,
    /// with no worker, though no pool is judged for its answer: the row of
    /// the side the fleet's state names, as for a refusal the pools judge,
    /// and the decodes' where both sides stand open. Without it the record
    /// of a decision that failed named no candidate at all, where a single
    /// request's names its pool.
    #[tokio::test]
    async fn a_traced_pair_whose_decision_the_engine_refuses_keeps_its_row() {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        Refusing::Faulted.pair_on(&policies);
        let (failure, rows) = cache_trace::scope(true, async {
            let placed = pair_from(&registry, &policies);
            let failure = placed.err().expect("a refused decision places no pair");
            (failure, traced_rows())
        })
        .await;
        assert_eq!(failure.role, WorkerRole::Single);
        assert!(
            matches!(failure.verdict, PlacementFailure::DecisionFailed(_)),
            "{:?}",
            failure.verdict
        );
        assert_eq!(rows, [by_engine("round_robin", "", &["grpc://d:1"])]);
    }

    // ---- a pair under Grand Central ----------------------------------------------------------

    /// One prefill and one decode on one KV transport.
    pub(crate) fn one_pair() -> WorkerRegistry {
        pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ])
    }

    /// Hands `policies` an engine under the stock pair document with
    /// [`Hears`] ranking its decode side, which hears the words of both
    /// sides, and what that stage heard. The document picks a pair's decode
    /// with its prefill, or behind it where `later`.
    pub(crate) fn hearing_pairs_on(policies: &PolicyRegistry, later: bool) -> Heard {
        hearing_pairs(policies, later, false)
    }

    /// [`hearing_pairs_on`] under a stage that names the side at each end,
    /// where the document picks a pair's decode with its prefill.
    pub(crate) fn hearing_pair_sides_on(policies: &PolicyRegistry) -> Heard {
        hearing_pairs(policies, false, true)
    }

    /// [`hearing_pair_sides_on`] where the document picks a pair's decode
    /// behind its prefill: a decode asked again there may move.
    pub(crate) fn hearing_later_pair_sides_on(policies: &PolicyRegistry) -> Heard {
        hearing_pairs(policies, true, true)
    }

    /// One pair a hearing engine placed, for a case of another module. Its
    /// stage names the side at each end. Answers what the stage hears and the
    /// pair's two answers, neither sent yet.
    pub(crate) fn heard_pair() -> (Heard, PlacedPair) {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_pair_sides_on(&policies);
        let pair = pair_from(&registry, &policies).expect("the engine places the pair");
        (heard, pair)
    }

    fn hearing_pairs(policies: &PolicyRegistry, later: bool, sides: bool) -> Heard {
        let document = PolicySpec::pair_presets("round_robin", "round_robin");
        let mut document = document.expect("the pair presets");
        if later {
            document.plans.pd_pair.decode = DecodePick::AfterPrefill;
        }
        hearing_under(policies, document, sides)
    }

    /// [`hearing_pairs_on`] under an encode gateway's stock document for
    /// round robin, its decode side ranked by [`Hears`] and picked as the
    /// best: the stage hears the pair of a request with an item, and of
    /// one with none.
    pub(crate) fn hearing_encode_on(policies: &PolicyRegistry) -> Heard {
        let document = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
        hearing_under(policies, document.expect("the three sides' presets"), false)
    }

    /// Hands `policies` an engine under `document` with [`Hears`] ranking
    /// its decode side, and what that stage heard.
    fn hearing_under(policies: &PolicyRegistry, mut document: PolicySpec, sides: bool) -> Heard {
        let heard = Heard::default();
        let kept = Arc::clone(&heard);
        let mut stages = StageRegistry::builtin();
        let hears = move || Hears {
            heard: Arc::clone(&kept),
            sides,
        };
        stages
            .scorer("hears", move || Box::new(hears()))
            .expect("a free name");
        document.generation = 1;
        let decode = document.profiles.get_mut("decode");
        let decode = decode.expect("the decode side's profile");
        decode.score = vec!["hears".into()];
        decode.pick = "best".into();
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        engine_on(policies, spec.expect("the stages hold the scorer"));
        heard
    }

    /// Hands `policies` an engine under the stock pair document, with a
    /// request's routing value read from the body's own id, which the
    /// engine keeps in the clear: the engine names that value for a pair.
    pub(crate) fn keyed_pairs_on(policies: &PolicyRegistry) {
        let document = PolicySpec::pair_presets("round_robin", "round_robin");
        let mut document = document.expect("the pair presets");
        document.generation = 1;
        let mut source = KeySourceSpec::default();
        source.rid = true;
        document.bindings[0].routing_key = Some(RoutingKeySpec::of(vec![source]));
        let spec = AppliedSpec::validate(&document);
        engine_on(policies, spec.expect("a valid document"));
    }

    /// With an engine handed to the registry the pair placement asks it,
    /// and the engine hears each side of the pair by that side's own guard.
    /// The prefill's guard says its dispatch where it is made. The decode's
    /// is made ahead of its send: it counts the decode from then, under the
    /// route's own key where the engine names no routing value, and tells
    /// the engine nothing until the send is said. Each guard's drop is its
    /// side's end, the answers' own drop says nothing, and nothing is
    /// released.
    #[test]
    fn the_engine_hears_each_side_of_a_placed_pair_by_that_sides_guard() {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_pairs_on(&policies, false);
        let said = || heard.lock().expect("the stage heard").clone();

        let pair = pair_from(&registry, &policies).expect("the engine places the pair");
        assert_eq!(
            (pair.prefill.url(), pair.decode.url()),
            ("grpc://p:1", "grpc://d:1")
        );
        assert_eq!(said(), ["issued", "issued"]);

        let prefill = pair.prefill.guard(Some("the route's own key"));
        assert_eq!(said()[2..], ["dispatched Prefill"]);
        let ahead = pair.decode.ahead(Some("the route's own key"));
        let counted = pair.decode.routing_key_inflight("the route's own key");
        assert_eq!((pair.decode.load(), counted), (1, 1));
        assert_eq!(
            said().len(),
            3,
            "a guard made ahead of its send says nothing"
        );
        let decode = pair.decode.sent(ahead);
        assert_eq!(pair.decode.load(), 1, "the send counts nothing more");
        assert_eq!(said()[3..], ["dispatched Decode"]);

        let workers = [&pair.prefill, &pair.decode].map(|side| Arc::clone(side.worker()));
        drop(pair);
        assert_eq!(said().len(), 4, "each side is with its guard");
        drop(prefill);
        assert_eq!(said()[4..], ["completed Cancelled"]);
        drop(decode);
        assert_eq!(said()[4..], ["completed Cancelled", "completed Cancelled"]);
        assert_eq!(workers.map(|worker| worker.load()), [0, 0]);
    }

    /// Hands `policies` an engine under the stock pair document as it
    /// stands: none of its stages takes a word of a lease.
    fn stock_pairs_on(policies: &PolicyRegistry) {
        let document = PolicySpec::pair_presets("round_robin", "round_robin");
        let mut document = document.expect("the pair presets");
        document.generation = 1;
        let spec = AppliedSpec::validate(&document);
        engine_on(policies, spec.expect("a valid document"));
    }

    /// A pair the engine placed under a document that takes no word of a
    /// lease holds none, and the gateway keeps no side of it. Where the
    /// engine names no routing value and the request stated nothing, each
    /// worker's answer is a classic pick's, and each guard counts its
    /// worker as a classic pair's does. What the request stated is kept by
    /// the decode's answer alone, with no side, for the retry that states
    /// it again. Before, every pair held a lease and each answer a side.
    #[test]
    fn a_pair_the_engine_is_owed_nothing_of_keeps_no_side() {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        stock_pairs_on(&policies);
        let pair = pair_from(&registry, &policies).expect("the engine places the pair");
        assert_eq!(
            (pair.prefill.url(), pair.decode.url()),
            ("grpc://p:1", "grpc://d:1")
        );
        assert!(!pair.prefill.owed_behind_prefill() && !pair.decode.owed_behind_prefill());
        let prefill = pair.prefill.guard(Some("the route's own key"));
        let ahead = pair.decode.ahead(Some("the route's own key"));
        let decode = pair.decode.sent(ahead);
        assert_eq!((pair.prefill.load(), pair.decode.load()), (1, 1));
        drop((prefill, decode));
        assert_eq!((pair.prefill.load(), pair.decode.load()), (0, 0));

        let limit = || Stated::of_limit(Some(64));
        let pairs = pairs_of(&registry, &policies);
        let inputs = PlacementInputs::default();
        let stated = select_pair(
            &registry, &policies, MODEL, &pairs, None, None, inputs, limit, None,
        );
        let stated = stated.expect("the engine places the pair");
        assert!(!stated.prefill.owed_behind_prefill(), "asked nothing again");
        assert_eq!(stated.decode.stated(), limit());
        assert!(
            stated.decode.owed_behind_prefill(),
            "what the request stated"
        );
        assert!(!stated.decode.keeps_side(), "and no side of the pair");
    }

    /// A pair of the engine that no guard was made from gives each side up
    /// where that side's answer is dropped. A decode's guard made ahead and
    /// dropped unsent says nothing of its own: the decode's answer still
    /// holds the side, and gives it up.
    #[test]
    fn a_pair_of_the_engine_that_no_guard_took_is_released_a_side_at_a_time() {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_pairs_on(&policies, false);
        let said = || heard.lock().expect("the stage heard").clone();

        let pair = pair_from(&registry, &policies).expect("the engine places the pair");
        drop(pair.decode.ahead(None));
        assert_eq!(pair.decode.load(), 0);
        assert_eq!(said(), ["issued", "issued"]);
        let PlacedPair {
            prefill, decode, ..
        } = pair;
        drop(decode);
        assert_eq!(said()[2..], ["released Abandoned"]);
        drop(prefill);
        assert_eq!(said()[2..], ["released Abandoned", "released Abandoned"]);
    }

    /// A pair's decision the engine refuses is written at `warn` as a
    /// single request's is, with the model and the engine's reason, and the
    /// pair placement answers no pair. The stage that fails here ranks the
    /// decode side. The failure is no side's and no pool's: the 500 of a
    /// decision the engine refused, where the decode's role read as
    /// unavailable on a fleet with nobody down. The gateway's own pair
    /// selection has no like case: it has no engine to refuse.
    #[test]
    fn a_pairs_decision_the_engine_refuses_is_written_at_warn() {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        Refusing::Faulted.pair_on(&policies);

        let failure = pair_from(&registry, &policies)
            .err()
            .expect("a refused decision places no pair");
        assert_eq!(failure.role, WorkerRole::Single);
        let refusal = match failure.verdict {
            PlacementFailure::DecisionFailed(refusal) => refusal,
            other => panic!("{other:?}"),
        };
        assert_eq!(refusal.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            error::extract_error_code_from_response(&refusal),
            DECISION_FAILED_CODE
        );
        let lines = lines.lock().unwrap();
        let refused: Vec<_> = lines
            .iter()
            .filter(|line| line.contains("message=Grand Central refused a decision"))
            .collect();
        assert_eq!(refused.len(), 1, "{lines:?}");
        for expected in ["model_id=\"m\"", "refused=Faulted"] {
            assert!(
                refused[0].contains(expected),
                "{expected} missing from {:?}",
                refused[0]
            );
        }
    }

    /// Under a document that picks a pair's decode behind its prefill the
    /// placement books the prefill alone, and names the decode all the
    /// same. A route that asks nothing more sends that decode, and the
    /// engine books it at that send. A prefill's guard dropped ahead of
    /// that send holds its end back for it, so a stage hears the pair's
    /// words in their order.
    #[test]
    fn a_pair_whose_decode_is_picked_later_books_it_at_the_decodes_send() {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_pairs_on(&policies, true);
        let said = || heard.lock().expect("the stage heard").clone();

        let pair = pair_from(&registry, &policies).expect("the engine places the pair");
        assert_eq!(pair.decode.url(), "grpc://d:1");
        assert_eq!(said(), ["issued"], "the prefill alone is booked");
        let prefill = pair.prefill.guard(None);
        let ahead = pair.decode.ahead(None);
        drop(prefill);
        assert_eq!(said()[1..], ["dispatched Prefill"], "its end waits");
        let decode = pair.decode.sent(ahead);
        assert_eq!(
            said()[2..],
            ["issued", "dispatched Decode", "completed Cancelled"],
            "the decode is booked at its send, and the prefill's end follows"
        );
        drop(decode);
        assert_eq!(said()[5..], ["completed Cancelled"]);
    }

    /// A retry pinned to its retained plan's wire, and its route's own rule,
    /// hold the engine's pair as they hold a classic one: both workers are
    /// on the wire, and neither is one the rule refuses.
    #[test]
    fn the_engines_pair_keeps_to_a_retrys_wire_and_to_its_routes_rule() {
        let grpc = ConnectionMode::Grpc;
        let registry = registry_of(&[
            ("grpc://p:1", WorkerType::Prefill, grpc, RuntimeType::Sglang),
            ("grpc://d:1", WorkerType::Decode, grpc, RuntimeType::Sglang),
            ("grpc://p:2", WorkerType::Prefill, grpc, RuntimeType::Vllm),
            ("grpc://d:2", WorkerType::Decode, grpc, RuntimeType::Vllm),
            ("grpc://d:3", WorkerType::Decode, grpc, RuntimeType::Vllm),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let document = PolicySpec::pair_presets("round_robin", "round_robin");
        let spec = AppliedSpec::validate(&document.expect("the pair presets"));
        engine_on(&policies, spec.expect("a valid document"));
        let pairs = pairs_of(&registry, &policies);
        let pinned = WireConstraint {
            runtime: RuntimeType::Vllm,
            connection: grpc,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
        };
        let refuses_one = |worker: &dyn Worker| worker.url() != "grpc://d:2";
        let placed_over = |wire: Option<WireConstraint>, rule: Option<CandidateFilter<'_>>| {
            let mut seen = std::collections::BTreeSet::new();
            for _ in 0..12 {
                let inputs = PlacementInputs {
                    candidate_filter: rule,
                    ..Default::default()
                };
                let pair = select_pair(
                    &registry,
                    &policies,
                    MODEL,
                    &pairs,
                    wire,
                    None,
                    inputs,
                    Stated::nothing,
                    None,
                );
                let pair = pair.expect("a pair the request may use");
                seen.insert((pair.prefill.url().to_owned(), pair.decode.url().to_owned()));
            }
            seen.into_iter().collect::<Vec<_>>()
        };
        let pair = |prefill: &str, decode: &str| (prefill.to_owned(), decode.to_owned());

        assert_eq!(
            placed_over(Some(pinned), Some(&refuses_one)),
            [pair("grpc://p:2", "grpc://d:3")]
        );
        assert_eq!(
            placed_over(Some(pinned), None),
            [
                pair("grpc://p:2", "grpc://d:2"),
                pair("grpc://p:2", "grpc://d:3")
            ]
        );
        let unpinned = placed_over(None, Some(&refuses_one));
        assert!(
            unpinned.contains(&pair("grpc://p:1", "grpc://d:1")),
            "{unpinned:?}"
        );
        assert!(
            unpinned.iter().all(|(_, decode)| decode != "grpc://d:2"),
            "{unpinned:?}"
        );
    }

    /// A route's rule that takes one worker of each pool finds that pair,
    /// by the engine's one call. Where a decision's picks miss the rule's
    /// two workers, the call asks the rule of each pool and decides again
    /// among the workers it takes, a stalled prefill or decode among
    /// them. That decision answers as any does: with the rule's prefill at
    /// its admission limit the request waits for a slot, and with the
    /// rule's decode not ready the decode side has nobody.
    #[test]
    fn the_engines_pair_finds_the_one_decode_its_routes_rule_takes() {
        let grpc = ConnectionMode::Grpc;
        let side = |name: &str| -> Vec<String> {
            (0..13).map(|at| format!("grpc://{name}:{at}")).collect()
        };
        let (prefills, decodes) = (side("p"), side("d"));
        let mut workers: Vec<_> = prefills
            .iter()
            .map(|url| (url.as_str(), WorkerType::Prefill, grpc, RuntimeType::Sglang))
            .collect();
        workers.extend(
            decodes
                .iter()
                .map(|url| (url.as_str(), WorkerType::Decode, grpc, RuntimeType::Sglang)),
        );
        let registry = registry_of(&workers);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let document = PolicySpec::pair_presets("passthrough", "passthrough");
        let spec = AppliedSpec::validate(&document.expect("the pair presets"));
        engine_on(&policies, spec.expect("a valid document"));
        let pairs = pairs_of(&registry, &policies);
        let (prefill, decode) = (&pairs.prefill[12], &pairs.decode_pool[12]);
        let takes = |worker: &dyn Worker| [prefill.url(), decode.url()].contains(&worker.url());
        let inputs = PlacementInputs {
            candidate_filter: Some(&takes),
            ..Default::default()
        };
        let pick = |limit: Option<&PrefillSelectionContext<'_>>| {
            select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                limit,
                inputs,
                Stated::nothing,
                None,
            )
        };
        let placed = pick(None).ok().map(|pair| pair.decode.url().to_owned());
        assert_eq!(placed.as_deref(), Some(decode.url()));

        // A stalled prefill is found too, and so is a stalled decode: the
        // engine lifts the liveness veto of a side whose workers are all
        // stalled.
        let placed = || {
            let pair = pick(None).ok()?;
            Some((pair.prefill.url().to_owned(), pair.decode.url().to_owned()))
        };
        let expected = Some((prefill.url().to_owned(), decode.url().to_owned()));
        prefill.set_stall(Some(StallReason::Wedged));
        assert_eq!(placed(), expected);
        prefill.set_stall(None);
        decode.set_stall(Some(StallReason::Wedged));
        assert_eq!(placed(), expected);
        decode.set_stall(None);

        let admission = PrefillAdmission::new(1, 0, Duration::ZERO);
        let runtime = tokio::runtime::Builder::new_current_thread().build();
        let runtime = runtime.expect("a runtime");
        // Which side refused the request, and whether it waits for a slot.
        let refused = || {
            let mut failure = None;
            let asked = admission.admit(None, |limit: &PrefillSelectionContext<'_>| {
                failure = pick(Some(limit)).err();
                PrefillAdmissionAttempt::<()>::Unavailable
            });
            assert!(runtime.block_on(asked).is_err());
            failure.map(|failure| (failure.role, failure.is_at_capacity()))
        };
        prefill.increment_load();
        assert_eq!(refused(), Some((WorkerRole::Prefill, true)));
        decode.set_status(WorkerStatus::NotReady);
        assert_eq!(refused(), Some((WorkerRole::Decode, false)));
    }

    /// The engine steers a pair to the one decode its route's rule takes
    /// where that decode is over the thresholds, as a classic policy does:
    /// an idle decode the rule refuses, here one no prefill pairs with,
    /// keeps the request from no steer. A gateway that sheds an overloaded
    /// pool steers nobody. A rule that takes the idle decode has no pool to
    /// steer: its request waits for no slot of a prefill at its limit.
    #[test]
    fn the_engine_steers_a_pair_to_the_overloaded_decode_its_rule_takes() {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:2", WorkerType::Decode, Some("MooncakeConnector")),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let document = PolicySpec::pair_presets("round_robin", "round_robin");
        let spec = AppliedSpec::validate(&document.expect("the pair presets"));
        engine_on(&policies, spec.expect("a valid document"));
        let d1 = registry.get_by_url("grpc://d:1").expect("registered");
        registry.set_worker_overloaded(&d1, true);
        // A gateway that sheds an overloaded pool says so in its document,
        // and its engine decides under that word.
        let shedding = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let mut sheds = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let mut overload = OverloadSpec::default();
        overload.shed_when_all_vetoed = true;
        sheds.bindings[0].overload = Some(overload);
        engine_on(
            &shedding,
            AppliedSpec::validate(&sheds).expect("a valid document"),
        );
        // A pair under `policies` for a request whose rule refuses the one
        // worker at `refused`.
        let pick = |policies: &PolicyRegistry,
                    refused: &str,
                    limit: Option<&PrefillSelectionContext<'_>>| {
            let takes = |worker: &dyn Worker| worker.url() != refused;
            let inputs = PlacementInputs {
                candidate_filter: Some(&takes),
                ..Default::default()
            };
            let pairs = pairs_of(&registry, policies);
            select_pair(
                &registry,
                policies,
                MODEL,
                &pairs,
                None,
                limit,
                inputs,
                Stated::nothing,
                None,
            )
        };
        let steered = pick(&policies, "grpc://d:2", None).ok();
        let decode = steered.map(|pair| pair.decode.url().to_owned());
        assert_eq!(decode.as_deref(), Some("grpc://d:1"));

        registry.set_overload_shed(true);
        let shed = pick(&shedding, "grpc://d:2", None).err();
        let shed = shed.map(|failure| failure.verdict);
        assert!(matches!(shed, Some(PlacementFailure::AllOverloaded(_))));
        registry.set_overload_shed(false);

        let p1 = registry.get_by_url("grpc://p:1").expect("registered");
        p1.increment_load();
        let admission = PrefillAdmission::new(1, 0, Duration::ZERO);
        let runtime = tokio::runtime::Builder::new_current_thread().build();
        let mut failure = None;
        let asked = admission.admit(None, |limit: &PrefillSelectionContext<'_>| {
            failure = pick(&policies, "grpc://p:2", Some(limit)).err();
            PrefillAdmissionAttempt::<()>::Unavailable
        });
        assert!(runtime.expect("a runtime").block_on(asked).is_err());
        let refused = failure.map(|failure| (failure.role, failure.is_at_capacity()));
        assert_eq!(refused, Some((WorkerRole::Decode, false)));
    }

    /// A pinned pair asked again under its route's rule is held to both at
    /// once: to the workers the rule takes, and among them to those on its
    /// wire. The rule takes one prefill and one decode on the request's
    /// wire, past the pairs a first decision names, and one of each on
    /// another wire, which stand first in their pools. The engine's call
    /// asks the rule of each pool and decides again among the four, the
    /// wire still the request's demand, and answers the pair on the wire,
    /// as classic does. Held to the places alone it would be free to
    /// answer the pair off the wire.
    #[test]
    fn a_pinned_pair_asked_again_is_held_to_its_wire_and_to_its_routes_rule() {
        let grpc = ConnectionMode::Grpc;
        let side = |name: &str| -> Vec<String> {
            (0..13).map(|at| format!("grpc://{name}:{at}")).collect()
        };
        let (prefills, decodes) = (side("p"), side("d"));
        let mut workers = vec![
            ("grpc://pv:0", WorkerType::Prefill, grpc, RuntimeType::Vllm),
            ("grpc://dv:0", WorkerType::Decode, grpc, RuntimeType::Vllm),
        ];
        let on_wire = RuntimeType::Sglang;
        workers.extend(
            prefills
                .iter()
                .map(|url| (url.as_str(), WorkerType::Prefill, grpc, on_wire)),
        );
        workers.extend(
            decodes
                .iter()
                .map(|url| (url.as_str(), WorkerType::Decode, grpc, on_wire)),
        );
        let registry = registry_of(&workers);
        let pinned = WireConstraint {
            runtime: on_wire,
            connection: grpc,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
        };
        let taken = ["grpc://pv:0", "grpc://dv:0", "grpc://p:12", "grpc://d:12"];
        let takes = |worker: &dyn Worker| taken.contains(&worker.url());
        let inputs = PlacementInputs {
            candidate_filter: Some(&takes),
            ..Default::default()
        };
        let placed = |policies: &PolicyRegistry| {
            let pairs = pairs_of(&registry, policies);
            let mut seen = std::collections::BTreeSet::new();
            for _ in 0..8 {
                let pair = select_pair(
                    &registry,
                    policies,
                    MODEL,
                    &pairs,
                    Some(pinned),
                    None,
                    inputs,
                    Stated::nothing,
                    None,
                );
                let pair = pair.expect("the pair the rule takes on the wire");
                seen.insert((pair.prefill.url().to_owned(), pair.decode.url().to_owned()));
            }
            seen.into_iter().collect::<Vec<_>>()
        };
        let on_the_wire = [("grpc://p:12".to_owned(), "grpc://d:12".to_owned())];
        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        assert_eq!(placed(&classic), on_the_wire);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let document = PolicySpec::pair_presets("passthrough", "passthrough");
        let spec = AppliedSpec::validate(&document.expect("the pair presets"));
        engine_on(&policies, spec.expect("a valid document"));
        assert_eq!(placed(&policies), on_the_wire);
    }

    /// A guard sent on another answer than the one it was made ahead of
    /// stops a debug build: it counts another worker than the answer's.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "a guard is sent on the answer it was made ahead of")]
    fn a_guard_sent_on_another_answer_stops_a_debug_build() {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let pair = pair_from(&registry, &policies).expect("a classic pair");
        let ahead = pair.decode.ahead(None);
        drop(pair.prefill.sent(ahead));
    }

    /// A pair's prefill is handed on behind its guard by a call of its own
    /// name. The side is the guard's by then, so the engine hears nothing
    /// of the hand-over, and a classic answer passes it for nothing.
    #[test]
    fn a_worker_handed_on_behind_its_guard_tells_the_engine_nothing() {
        let registry = one_pair();
        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let pair = pair_from(&registry, &classic).expect("a classic pair");
        assert_eq!(pair.prefill.into_guarded_worker().url(), "grpc://p:1");

        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_pairs_on(&policies, false);
        let said = || heard.lock().expect("the stage heard").clone();
        let pair = pair_from(&registry, &policies).expect("the engine places the pair");
        let guard = pair.prefill.guard(None);
        assert_eq!(said()[2..], ["dispatched Prefill"]);
        let worker = pair.prefill.into_guarded_worker();
        assert_eq!((worker.url(), worker.load()), ("grpc://p:1", 1));
        assert_eq!(said().len(), 3, "the hand-over says nothing");
        drop(guard);
        assert_eq!(said()[3..], ["completed Cancelled"]);
    }

    /// An answer of the engine handed on before its guard was made stops a
    /// debug build: its request would go out under no guard of its own, and
    /// the engine would hear a release.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "a worker is handed on behind its guard")]
    fn a_worker_handed_on_ahead_of_its_guard_stops_a_debug_build() {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let _heard = hearing_pairs_on(&policies, false);
        let pair = pair_from(&registry, &policies).expect("the engine places the pair");
        drop(pair.prefill.into_guarded_worker());
    }

    /// One prefill and two decodes on one KV transport, under an engine
    /// whose document picks a pair's decode behind its prefill, with the
    /// pair's first placement: its prefill sent and its guard let go, as a
    /// route that sends the two sides one behind the other leaves it, and
    /// the decode's guard made ahead of its send under the key `"key"`.
    fn a_pair_behind_its_prefill() -> (
        WorkerRegistry,
        PolicyRegistry,
        Heard,
        PlacedPair,
        WorkerLoadGuard,
    ) {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_pairs_on(&policies, true);
        let pair = pair_from(&registry, &policies).expect("the engine places the pair");
        assert!(
            pair.decode.owed_behind_prefill(),
            "a route holds the engine's decode for its ask and its send"
        );
        drop(pair.prefill.guard(None));
        let ahead = pair.decode.ahead(Some("key"));
        assert_eq!(
            *heard.lock().expect("the stage heard"),
            ["issued", "dispatched Prefill"],
            "the prefill's end waits for the decode's word"
        );
        (registry, policies, heard, pair, ahead)
    }

    /// The decode of `pair` asked again with `rule` as the route's own.
    fn asked_again(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        rule: Option<CandidateFilter<'_>>,
        pair: &PlacedPair,
        ahead: WorkerLoadGuard,
    ) -> (Option<Placed>, WorkerLoadGuard) {
        let pairs = || pairs_of(registry, policies);
        asked_again_over(registry, policies, &pairs, rule, pair, ahead)
    }

    /// [`asked_again`] over the caller's own read of the pair index.
    fn asked_again_over(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        pairs: PairsAgain<'_>,
        rule: Option<CandidateFilter<'_>>,
        pair: &PlacedPair,
        ahead: WorkerLoadGuard,
    ) -> (Option<Placed>, WorkerLoadGuard) {
        let inputs = PlacementInputs {
            candidate_filter: rule,
            ..Default::default()
        };
        decode_again(
            registry,
            policies,
            MODEL,
            pairs,
            None,
            inputs,
            &pair.decode,
            ahead,
            false,
        )
    }

    /// A pair's decode asked again behind its prefill moves the request to
    /// the decode the engine takes then: here the first decode is no longer
    /// ready. The answer is that decode with the engine's decode side, and
    /// a guard that counts it under the key the first guard counted under,
    /// while the first decode is counted no more. A stage hears the
    /// decode's issue at the ask, then the prefill's end that was held
    /// back, and the decode's dispatch where the route says its send. The
    /// first decode's answer keeps nothing of the engine.
    #[test]
    fn a_decode_asked_again_moves_the_request_and_its_guard_to_the_decode_the_engine_takes() {
        let (registry, policies, heard, pair, ahead) = a_pair_behind_its_prefill();
        let said = || heard.lock().expect("the stage heard").clone();
        let first = Arc::clone(pair.decode.worker());
        first.set_status(WorkerStatus::NotReady);

        let (moved, guard) = asked_again(&registry, &policies, None, &pair, ahead);
        let moved = moved.expect("the decode moved");
        assert_ne!(moved.url(), first.url());
        assert_eq!((first.load(), moved.load()), (0, 1));
        assert_eq!(
            (
                first.routing_key_inflight("key"),
                moved.routing_key_inflight("key")
            ),
            (0, 1)
        );
        assert_eq!(said()[2..], ["issued", "completed Cancelled"]);

        let guard = moved.sent(guard);
        assert_eq!(said()[4..], ["dispatched Decode"]);
        drop(pair);
        assert_eq!(said().len(), 5, "the first decode's answer says nothing");
        drop(guard);
        assert_eq!(said()[5..], ["completed Cancelled"]);
        assert_eq!(moved.load(), 0);
    }

    /// The first decision's decode stands wherever the second ask takes no
    /// other worker, and the guard handed in is the guard to keep: where
    /// the engine names the same decode again, where the route's own rule
    /// refuses every decode, and where the decode's send was said already.
    /// The route sends the decode it has, and the engine books it at that
    /// send.
    #[test]
    fn a_decode_asked_again_that_takes_no_other_worker_leaves_the_first_standing() {
        // The engine names the first decode again: the other is not ready.
        let (registry, policies, heard, pair, ahead) = a_pair_behind_its_prefill();
        let said = || heard.lock().expect("the stage heard").clone();
        for worker in &registry.get_all() {
            let decode = *worker.worker_type() == WorkerType::Decode;
            if decode && worker.url() != pair.decode.url() {
                worker.set_status(WorkerStatus::NotReady);
            }
        }
        let (moved, guard) = asked_again(&registry, &policies, None, &pair, ahead);
        assert!(moved.is_none());
        assert!(guard.counts(pair.decode.worker()));
        assert_eq!(said()[2..], ["issued", "completed Cancelled"]);
        let guard = pair.decode.sent(guard);
        assert_eq!(said()[4..], ["dispatched Decode"]);
        drop(guard);
        assert_eq!(said()[5..], ["completed Cancelled"]);

        // The route's rule refuses every decode: nothing is taken.
        let (registry, policies, heard, pair, ahead) = a_pair_behind_its_prefill();
        let said = || heard.lock().expect("the stage heard").clone();
        let nobody = |_: &dyn Worker| false;
        let (moved, guard) = asked_again(&registry, &policies, Some(&nobody), &pair, ahead);
        assert!(moved.is_none());
        assert!(guard.counts(pair.decode.worker()));
        let before = said().len();
        let guard = pair.decode.sent(guard);
        let told = said()[before..].to_vec();
        assert!(
            told.contains(&"dispatched Decode".to_owned()),
            "the first decision's decode is booked at its send: {told:?}"
        );
        drop(guard);

        // An answer whose send was said is asked nothing: its pair index
        // is not read.
        let (registry, policies, heard, pair, ahead) = a_pair_behind_its_prefill();
        let sent = pair.decode.sent(ahead);
        let before = heard.lock().expect("the stage heard").len();
        let unread: PairsAgain<'_> = &|| panic!("a sent decode reads no pair index");
        let inputs = PlacementInputs::default();
        let (moved, guard) = decode_again(
            &registry,
            &policies,
            MODEL,
            unread,
            None,
            inputs,
            &pair.decode,
            sent,
            false,
        );
        assert!(moved.is_none());
        assert!(guard.counts(pair.decode.worker()));
        assert_eq!(heard.lock().expect("the stage heard").len(), before);
        drop(guard);
    }

    /// A pair's request states its output limit once, at its first
    /// decision, and the decode's answer keeps it. Under a document that
    /// picks the decode with its prefill that decision reads the limit.
    /// Under one that picks it behind the prefill the first decision reads
    /// it where it ranks the decodes, and the decode asked again reads the
    /// same limit. The ask is handed no statement: its route may hold the
    /// body no more by then.
    #[test]
    fn a_pairs_second_ask_reads_the_output_limit_its_first_decision_stated() {
        let stated = || Stated::of_limit(Some(64));
        let inputs = PlacementInputs::default();

        // The decode picked with its prefill: the one decision reads it.
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_pairs_on(&policies, false);
        let pairs = pairs_of(&registry, &policies);
        let pair = select_pair(
            &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
        );
        drop(pair.expect("the engine places the pair"));
        assert_eq!(
            heard.lock().expect("the stage heard")[..2],
            ["limit 64", "issued"]
        );

        // The decode picked behind its prefill: each of the two decisions
        // reads it.
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_pairs_on(&policies, true);
        let said = || heard.lock().expect("the stage heard").clone();
        let pairs = pairs_of(&registry, &policies);
        let pair = select_pair(
            &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
        );
        let pair = pair.expect("the engine places the pair");
        drop(pair.prefill.guard(None));
        let ahead = pair.decode.ahead(None);
        assert_eq!(said(), ["limit 64", "issued", "dispatched Prefill"]);

        let (_moved, guard) = asked_again(&registry, &policies, None, &pair, ahead);
        assert_eq!(said()[3..5], ["limit 64", "issued"]);
        drop(guard);
    }

    /// A pair's decode keeps what its request stated, for a retry whose
    /// route holds the body no more: the answer of the first decision keeps
    /// it, and so does the answer of the decode the request moved to behind
    /// its prefill. The prefill's answer keeps nothing, and neither answer
    /// of a classic pair does.
    #[test]
    fn a_pairs_decode_keeps_what_its_request_stated_through_a_move() {
        let stated = || Stated::of_limit(Some(64));
        let fleet = || {
            pd_registry(&[
                ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
                ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
                ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
            ])
        };
        let inputs = PlacementInputs::default();

        // A classic pair: no answer keeps anything.
        let registry = fleet();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let pairs = pairs_of(&registry, &policies);
        let pair = select_pair(
            &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
        );
        let pair = pair.expect("a classic pair");
        assert_eq!(pair.prefill.stated(), Stated::nothing());
        assert_eq!(pair.decode.stated(), Stated::nothing());

        // The engine's pair: the decode's answer keeps it.
        let registry = fleet();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let _heard = hearing_pairs_on(&policies, true);
        let pairs = pairs_of(&registry, &policies);
        let pair = select_pair(
            &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
        );
        let pair = pair.expect("the engine places the pair");
        assert_eq!(pair.prefill.stated(), Stated::nothing());
        assert_eq!(pair.decode.stated(), stated());

        // The decode the request moves to keeps it too.
        drop(pair.prefill.guard(None));
        let ahead = pair.decode.ahead(None);
        pair.decode.worker().set_status(WorkerStatus::NotReady);
        let (moved, guard) = asked_again(&registry, &policies, None, &pair, ahead);
        let moved = moved.expect("the decode moved");
        assert_ne!(moved.url(), pair.decode.url());
        assert_eq!(moved.stated(), stated());
        drop(guard);
    }

    /// A classic pair's decode is owed nothing behind its prefill, so a
    /// route that asks its answer first holds nothing for it. Asked again
    /// all the same, it keeps the guard it was handed, by the one test of
    /// the front: the route's read of the pair index is never made.
    #[test]
    fn a_classic_decode_asked_again_reads_no_pair_index() {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let pair = pair_from(&registry, &policies).expect("a classic pair");
        assert!(
            !pair.decode.owed_behind_prefill(),
            "a classic decode is owed no ask and no send of its own"
        );
        let ahead = pair.decode.ahead(None);
        let unread: PairsAgain<'_> = &|| panic!("a classic pair reads no pair index");
        let inputs = PlacementInputs::default();
        let (moved, guard) = decode_again(
            &registry,
            &policies,
            MODEL,
            unread,
            None,
            inputs,
            &pair.decode,
            ahead,
            false,
        );
        assert!(moved.is_none());
        assert!(guard.counts(pair.decode.worker()));
        assert_eq!(pair.decode.load(), 1);
        drop(guard);
        assert_eq!(pair.decode.load(), 0);
    }

    /// A document that picks a pair's decode with its prefill booked the
    /// decode at the pair's one decision, so that decode does not stand
    /// chosen and its ask is answered at the answer's own test: the pair
    /// index is not read and no request is stated again, where a decode
    /// that stands chosen reads the index once. It is no failure of the
    /// request: the guard handed in is the guard to keep, the ask says
    /// nothing, and the route sends the first decode. The engine hears
    /// that decode's dispatch at its send and its end at the guard's drop.
    /// Every pair is placed so under the stock document.
    #[test]
    fn a_decode_booked_with_its_prefill_answers_the_ask_as_the_first_decode_standing() {
        // The pair index is read once for each request an ask states again.
        let reads = std::cell::Cell::new(0_usize);
        let asked =
            |registry: &WorkerRegistry, policies: &PolicyRegistry, pair: &PlacedPair, ahead| {
                let counted = || {
                    reads.set(reads.get() + 1);
                    pairs_of(registry, policies)
                };
                asked_again_over(registry, policies, &counted, None, pair, ahead)
            };

        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_pairs_on(&policies, false);
        let said = || heard.lock().expect("the stage heard").clone();
        let pair = pair_from(&registry, &policies).expect("the engine places the pair");
        drop(pair.prefill.guard(None));
        let ahead = pair.decode.ahead(None);
        assert_eq!(
            said(),
            [
                "issued",
                "issued",
                "dispatched Prefill",
                "completed Cancelled"
            ]
        );

        let (moved, guard) = asked(&registry, &policies, &pair, ahead);
        assert!(moved.is_none());
        assert!(guard.counts(pair.decode.worker()));
        assert_eq!(said().len(), 4, "the ask says nothing");
        assert_eq!(reads.get(), 0, "no request is stated for this decode");

        let guard = pair.decode.sent(guard);
        assert_eq!(said()[4..], ["dispatched Decode"]);
        drop(guard);
        assert_eq!(said()[5..], ["completed Cancelled"]);
        assert_eq!(pair.decode.load(), 0);

        // A decode that stands chosen is decided again by one request.
        let (registry, policies, _heard, pair, ahead) = a_pair_behind_its_prefill();
        let (_moved, guard) = asked(&registry, &policies, &pair, ahead);
        assert_eq!(reads.get(), 1, "the one request reads the pair index");
        drop(guard);
    }

    /// A gateway takes a sessions rule on a `pd-pair` binding of a spec that
    /// matches on a fact of the request, and a pair's later decode finds the
    /// binding its request names. Here the short prompts' binding states a
    /// rule, and the long prompts' binding states none. A session's first
    /// short pair is sent on both sides, and pins its key there. Its next
    /// one asks its decode again behind the prefill, when the other decode
    /// holds the fewest requests: the key's pin answers the ask, and the
    /// decode stands. A long pair of the same header runs under no rule at
    /// both asks, and its decode moves to the decode that holds the fewest
    /// requests.
    #[test]
    fn a_later_decode_under_a_sessions_rule_beside_a_match_finds_its_requests_binding() {
        use crate::config::RouterConfig;

        fn inputs_of<'a>(tokens: &'a [u32], headers: &'a HeaderMap) -> PlacementInputs<'a> {
            PlacementInputs {
                tokens: Some(tokens),
                headers: Some(headers),
                ..Default::default()
            }
        }

        let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
        document.plans.pd_pair.decode = DecodePick::AfterPrefill;
        document.view.headers = vec!["x-talk".to_owned()];
        let mut long = document.bindings[0].clone();
        let sized = serde_json::json!({"min": 8});
        long.matcher.prompt_tokens = serde_json::from_value(sized).expect("a size's bounds");
        // The rule states no cap: a session's pairs are in flight together.
        let rule = r#"{"sticky_header":"x-talk","inflight_cap":65535}"#;
        document.bindings[0].sessions = Some(serde_json::from_str(rule).expect("a sessions rule"));
        document.bindings.insert(0, long);
        let policies = supplied_with(&document, true);
        let settings = RouterConfig::default();
        let spec = settings.hosted_policy(&document, &settings.stage_table(None));
        engine_on(
            &policies,
            spec.expect("the gateway's check takes the rule on a pair's binding"),
        );

        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let worker = |url: &str| registry.get_by_url(url).expect("registered");
        let (named, other) = (worker("grpc://d:1"), worker("grpc://d:2"));
        let mut session = HeaderMap::new();
        session.insert("x-talk", "s-1".parse().expect("a header value"));
        let (long, short): (Vec<u32>, Vec<u32>) = ((0..8).collect(), (0..4).collect());
        let placed = |tokens: &[u32]| {
            let pairs = pairs_of(&registry, &policies);
            let pair = select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                None,
                inputs_of(tokens, &session),
                Stated::nothing,
                None,
            );
            pair.expect("the engine places the pair")
        };
        let again = |tokens: &[u32], pair: &PlacedPair, ahead: WorkerLoadGuard| {
            let pairs = || pairs_of(&registry, &policies);
            decode_again(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                inputs_of(tokens, &session),
                &pair.decode,
                ahead,
                false,
            )
        };

        // The session's first pair: the second decode holds a request, so
        // the first is picked at both asks. Each side's send pins the key.
        other.increment_load();
        let first = placed(&short);
        assert_eq!(first.decode.url(), "grpc://d:1");
        drop(first.prefill.guard(None));
        let ahead = first.decode.ahead(None);
        let (moved, guard) = again(&short, &first, ahead);
        assert!(moved.is_none(), "the session's first decode stands");
        drop(first.decode.sent(guard));
        other.decrement_load();

        for (tokens, moves) in [(&short, None), (&long, Some("grpc://d:2"))] {
            let size = tokens.len();
            // At the first ask the second decode holds a request. Behind
            // the prefill the two change places.
            other.increment_load();
            let pair = placed(tokens);
            assert_eq!(pair.decode.url(), "grpc://d:1", "{size} token ids");
            drop(pair.prefill.guard(None));
            let ahead = pair.decode.ahead(None);
            other.decrement_load();
            named.increment_load();
            let (moved, guard) = again(tokens, &pair, ahead);
            let moved_to = moved.as_ref().map(|decode| decode.url().to_owned());
            assert_eq!(moved_to.as_deref(), moves, "{size} token ids");
            let decode = moved.as_ref().unwrap_or(&pair.decode);
            drop(decode.sent(guard));
            named.decrement_load();
        }
    }

    /// A request's headers as the gateway's layers hand them on: `own`, the
    /// gateway's own id of the request under its private name, and `key`,
    /// the session's key under `x-talk`. Each where one is given.
    fn talking(own: Option<&str>, key: Option<&str>) -> HeaderMap {
        let own_name = OWN_REQUEST_ID.as_str();
        let mut headers = HeaderMap::new();
        for (name, value) in [(own_name, own), ("x-talk", key)] {
            if let Some(value) = value {
                let name = HeaderName::try_from(name).expect("a header name");
                headers.insert(name, value.parse().expect("a header value"));
            }
        }
        headers
    }

    /// The spec `document` under a sessions rule of the header `x-talk` on
    /// its first binding, which says `issue_session_id` where `issues`.
    fn under_a_rule(mut document: PolicySpec, issues: bool) -> PolicySpec {
        document.view.headers = vec!["x-talk".to_owned()];
        let rule = serde_json::json!({"sticky_header": "x-talk", "issue_session_id": issues});
        document.bindings[0].sessions = serde_json::from_value(rule).expect("a rule");
        document
    }

    /// A gateway issues a session id to a request that brings no key, under
    /// a spec whose sessions rule says `issue_session_id`: its table of
    /// stages says the word (`RouterConfig::hosted_stages`). The id is
    /// derived of the gateway's own id of the request, so each call of one
    /// request is issued one id: a first attempt, and a retry behind it.
    /// The answer says the id and the header it goes back under, and the
    /// response bears both. A request that brings the id back follows its
    /// pin and is issued none. A request that bears no own id is issued
    /// none. So is a realtime session's set-up, whose answer no response
    /// bears and which is lent no value, and every request under a spec
    /// that does not say the word: the engine asks no value there. A
    /// classic answer says none, and its response gains no header.
    #[test]
    fn a_gateway_issues_a_request_that_brings_no_key_one_session_id() {
        use crate::config::RouterConfig;

        // A gateway under the round robin preset, its binding under a
        // sessions rule of the header `x-talk`.
        let gateway = |issues: bool| {
            let preset = PolicySpec::preset("round_robin").expect("a preset");
            let document = under_a_rule(preset, issues);
            let policies = supplied_with(&document, false);
            let settings = RouterConfig::default();
            let spec = settings.hosted_policy(&document, &settings.stage_table(None));
            engine_on(&policies, spec.expect("the gateway's check takes the word"));
            policies
        };
        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3", "http://h:4"]);
        let request = talking;
        let placed = |policies: &PolicyRegistry, headers: &HeaderMap, tried: &[String]| {
            let inputs = PlacementInputs {
                headers: Some(headers),
                tried,
                ..Default::default()
            };
            answered(&registry, policies, inputs)
        };
        // Sent and ended, as a route does.
        let sent = |placed: Placed| {
            let url = placed.worker().url().to_owned();
            drop(placed.into_guard(None));
            url
        };

        let policies = gateway(true);
        let first = placed(&policies, &request(Some("req-1"), None), &[]);
        let id = first.issued_session().expect("an id is issued").to_owned();
        let hex = |byte: u8| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte);
        assert!(id.len() == 32 && id.bytes().all(hex), "{id}");
        assert_eq!(first.issued_session_header(), Some("x-talk"));
        // The response bears the id under the binding's header, over what an
        // upstream set there.
        let mut response = request(None, Some("an-upstream's"));
        insert_issued_session(&mut response, &first);
        let shown = response.get("x-talk").and_then(|value| value.to_str().ok());
        assert_eq!(shown, Some(id.as_str()));
        let owner = sent(first);
        // A request that brings the id back follows its pin, and is issued
        // none.
        for turn in 0..4 {
            let back = placed(&policies, &request(Some("req-2"), Some(&id)), &[]);
            assert_eq!(back.issued_session(), None, "turn {turn}");
            assert_eq!(sent(back), owner, "turn {turn}");
        }
        // Each call of one request is issued one id: a retry behind a failed
        // attempt reads the id its first attempt read. Another request is
        // issued another.
        let attempt = placed(&policies, &request(Some("req-3"), None), &[]);
        let other = attempt
            .issued_session()
            .expect("an id is issued")
            .to_owned();
        assert_ne!(other, id);
        let tried = [sent(attempt)];
        let retry = placed(&policies, &request(Some("req-3"), None), &tried);
        assert_eq!(retry.issued_session(), Some(other.as_str()));
        drop(sent(retry));
        // No own id, no issued id.
        let bare = placed(&policies, &request(None, None), &[]);
        assert_eq!(bare.issued_session(), None);
        drop(sent(bare));
        // A realtime session's set-up is counted nowhere, and no response
        // bears its answer: it is issued none.
        let stated = request(Some("req-4"), None);
        let inputs = PlacementInputs {
            headers: Some(&stated),
            ..Default::default()
        };
        let own = OwnPlacer(policies.engine());
        let pool = RoutingPool::HttpRegular;
        let nothing = Stated::nothing;
        let setup =
            own.select_single_uncounted(&registry, &policies, MODEL, pool, inputs, nothing, None);
        let setup = setup.expect("an engine").expect("a worker");
        assert_eq!(setup.issued_session(), None);
        drop(sent(setup));
        // A spec that does not say the word issues none.
        let policies = gateway(false);
        let plain = placed(&policies, &request(Some("req-1"), None), &[]);
        assert_eq!(plain.issued_session(), None);
        assert_eq!(plain.issued_session_header(), None);
        let mut response = HeaderMap::new();
        insert_issued_session(&mut response, &plain);
        assert!(response.is_empty());
        // A classic answer says no id, and its response gains no header.
        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let plain = placed(&classic, &request(Some("req-1"), None), &[]);
        assert_eq!(plain.issued_session(), None);
        let mut response = HeaderMap::new();
        insert_issued_session(&mut response, &plain);
        assert!(response.is_empty());
    }

    /// A pair that brings no key is issued one session id, which the
    /// decode's answer says: a pair's route keeps that answer to its
    /// response, and reads the response's header off it. The prefill's
    /// answer says none. A pair that brings the id back follows the pin on
    /// both sides and is issued none.
    #[test]
    fn a_gateway_says_a_pairs_issued_session_id_on_the_decodes_answer() {
        use crate::config::RouterConfig;

        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let document = under_a_rule(presets, true);
        let policies = supplied_with(&document, true);
        let settings = RouterConfig::default();
        let spec = settings.hosted_policy(&document, &settings.stage_table(None));
        engine_on(
            &policies,
            spec.expect("the gateway's check takes the word on a pair's binding"),
        );
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let placed = |headers: &HeaderMap| {
            let pairs = pairs_of(&registry, &policies);
            let inputs = PlacementInputs {
                headers: Some(headers),
                ..Default::default()
            };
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
            pair.expect("the engine places the pair")
        };
        // Both sides sent and ended, as a route does.
        let sent = |pair: PlacedPair| {
            let urls = [&pair.prefill, &pair.decode].map(|side| side.worker().url().to_owned());
            drop(pair.prefill.guard(None));
            let ahead = pair.decode.ahead(None);
            drop(pair.decode.sent(ahead));
            urls
        };

        let first = placed(&talking(Some("req-1"), None));
        let id = first.decode.issued_session().expect("an id is issued");
        let id = id.to_owned();
        assert_eq!(first.decode.issued_session_header(), Some("x-talk"));
        assert_eq!(first.prefill.issued_session(), None);
        let issued = issued_session_header(&first.decode).expect("the response's header");
        assert_eq!(
            (issued.0.as_str(), issued.1.to_str().ok()),
            ("x-talk", Some(id.as_str()))
        );
        let owners = sent(first);
        for turn in 0..4 {
            let back = placed(&talking(Some("req-2"), Some(&id)));
            assert_eq!(back.decode.issued_session(), None, "turn {turn}");
            assert_eq!(sent(back), owners, "turn {turn}");
        }
    }
}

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
#[path = "../../../tests/unit/routers/common/placement/limit_refusal.rs"]
mod limit_refusal;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/placement/unknown_profile.rs"]
mod unknown_profile;
