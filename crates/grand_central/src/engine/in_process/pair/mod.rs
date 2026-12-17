//! Decide a prefill/decode pair over the host's two lists, or choose a decode again
//! behind a held prefill. See [`PairLists::decide`], [`decided`] and [`decided_again`].
//!
//! The request guard holds the pick, the issued prefill lease, the target taken and
//! each side's obligations. The in-process engine keeps no lease file.
//!
//! - Each side's lease names its booked worker until dispatch, then the worker it went to.
//! - Issue both sides together unless the decode is deferred to a later call
//!   or, without a call, to dispatch. If placement cannot send to any decode
//!   from that call, it gives up the side by name. The next call or dispatch
//!   of the original decode issues it again.
//! - A session rule may place a side alone and keep it from the profile. No stage hears
//!   that side before its end ([`lease_events::stages_hear`]).
//!
//! Read each list cell once per pass. Only worker reads may wait on locks during
//! row writes (see [`PoolRecords::write`]). Converting reports allocates rows at most once
//! per list per published snapshot. Try the list's claim without waiting. If both sides
//! build private signal cells, the second allocates. Stages manage their own state.
//! A shadow may call the request maker inside the decision. The stock maker stores
//! up to eight ring places inline and longer lists on the heap.
//!
//! See [`side_shadows`] for eligibility. A first decision can compare both sides,
//! a later decode only its own. The leasing encode entry compares eligible sides
//! after its pass under the pair's constraints. Its later decode counts separately
//! as `DecodeAgain`. The encode lists' own decision asks no shadows.

use std::{
    cell::{Cell, RefCell},
    fmt,
    num::NonZeroU32,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::{atomic::Ordering, Arc},
    time::Instant,
};

use smg_worker::{identity::basic::Worker, load::state::LoadSnapshot};

use self::side_shadows::ask_sides;
pub(super) use self::side_shadows::{count_sides, sides_under, Room, SidesSaid};
use super::{
    admitted,
    document::PairBeside,
    hold::{self, Step},
    made::Made,
    overlap, signals, single, InProcess, Loaded, PoolMembers,
};
pub(super) use crate::engine::framework::undecided;
use crate::{
    engine::{
        affinity_feed::Feed,
        decision::{
            shed, Decision, PairSide, ShedReason, Target, BINDING_LABELS, SUBSET_HINT,
            TARGET_WORKER, WIRES,
        },
        decision_engine::{DecideOutcome, HeldDecision, HeldDecode, Leased, Request},
        demands::{Demands, UnmetDemand},
        framework::{
            admission::LoadLimits, limits::Charged, pair_classes::PartnerClasses, written, Apart,
            Engine, FollowsBy, Issuing, PairPools, PrefillHolders, Scratch, SessionHitCanary,
            ShedOver, UNWRITTEN_ROOM,
        },
        in_process::lists::LentList,
        lease_events,
        prompt_hashes::PromptHashes,
        records::{vetoes, with_shadow::Lends, HeldCells, KeptRows, Live, PoolRecords},
        sticky_sessions::{DecodeVerdict, SessionVerdict},
        view::{
            AffinityFacts, Candidate, Constraints, Identity, Phase, PoolFacts, RequestFacts, Role,
            Session, SessionCountedUnder, WireModes, WorkerId,
        },
        RefusedPlaces, TokenKey,
    },
    stages::Lifecycle,
    tracking::lease::{Lease, LeaseId, LeaseKind, Side, DISPATCH_TTL},
};

mod partners;
mod side_shadows;

const HAS_CAPACITY: &str = "has-capacity";

/// True for a `has-capacity` shed. Wait for prefill room and decide again.
/// On a first decision, this can happen when filtering leaves no prefill and
/// capacity alone blocked one with an open partner, or when the default picks
/// a full prefill by load under a hard capacity filter.
#[must_use]
pub fn prefills_full(decision: &Decision) -> bool {
    matches!(decision, Decision::Shed(shed) if shed.emptied_by == HAS_CAPACITY)
}

/// Live admission gates by list position. Ask at most once per place per
/// decision and never reuse an answer in another decision.
pub trait PairAdmission: fmt::Debug {
    /// Whether this prefill can take one more request under the host's limit.
    fn has_capacity(&self, prefill: usize) -> bool;

    /// Whether this decode has room unclaimed by waiters at its gate,
    /// or the request already holds room there.
    fn has_room(&self, decode: usize) -> bool;

    /// Report whether all prefills have capacity and all decodes have room, respectively.
    /// A true answer must agree with every per-place answer on that side. Report true
    /// for an ungated side. The default leaves both sides to individual checks.
    /// A full pass asks once and skips open sides' gates unless reusing draw answers.
    fn open_sides(&self) -> (bool, bool) {
        (false, false)
    }

    /// Borrowed prefill and decode hints from the worker snapshot, in list order.
    /// A draw uses a hint only for a gate it tests, then checks the live gate.
    /// `open_sides` requires an authoritative answer independently of these hints.
    fn refused_places(&self) -> (Option<&dyn RefusedPlaces>, Option<&dyn RefusedPlaces>) {
        (None, None)
    }
}

/// A draw asks only for places whose rows it writes. If it asked any gates,
/// the whole pass on fallback must reuse those answers and ask for the remaining
/// places individually, even if the host could answer a whole side.
#[derive(Debug, Default)]
pub(super) struct GatesRead {
    prefills: Vec<(u32, bool)>,
    decodes: Vec<(u32, bool)>,
}

/// Mask only the fallback after a retried draw. Reusing draws spent on a refused row or lost
/// rank biases picks among open places. Keep the trace seed for replay (see [`crate::Draw`]).
const REFUSED_DRAW_STREAM: u64 = 0x6a09_e667_f3bc_c908;

impl GatesRead {
    fn asked(&self) -> bool {
        !(self.prefills.is_empty() && self.decodes.is_empty())
    }

    fn refused(&self) -> bool {
        let refused = |asked: &[(u32, bool)]| asked.iter().any(|&(_, has)| !has);
        refused(&self.prefills) || refused(&self.decodes)
    }

    /// A draw asks about few enough places per side for a linear search.
    fn answered(asked: &[(u32, bool)], at: u32) -> Option<bool> {
        let answer = asked.iter().find(|(place, _)| *place == at);
        answer.map(|&(_, has)| has)
    }

    fn once(asked: &mut Vec<(u32, bool)>, at: u32, ask: impl FnOnce() -> bool) -> bool {
        if let Some(has) = Self::answered(asked, at) {
            return has;
        }
        let has = ask();
        asked.push((at, has));
        has
    }

    fn stamp(
        &self,
        prefills: &mut [Candidate],
        decodes: &mut [Candidate],
        classes: &PartnerClasses,
        admission: &dyn PairAdmission,
    ) {
        let (capacity, room) = (&self.prefills[..], &self.decodes[..]);
        stamp_with(
            prefills,
            decodes,
            classes,
            |at| match Self::answered(capacity, at as u32) {
                Some(has) => has,
                None => admission.has_capacity(at),
            },
            |at| match Self::answered(room, at as u32) {
                Some(has) => has,
                None => admission.has_room(at),
            },
        );
    }
}

/// Lists lent for one decision. Picks, classes, places and vetoes use positions
/// in each original list, even when the host restricts just one side.
/// Supply standing vetoes here if the worker objects lack them. A live or shadow
/// profile that shows rows to a plugin needs the vetoes in those rows.
///
/// Allowed places constrain the request under any spec. There is no fallback
/// to the full list on a shed. For the gateway selection filter with fallback,
/// state it as a route rule instead.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct PairLists<'a> {
    pub prefill: LentList<'a>,
    pub decode: LentList<'a>,
    /// Each worker's class by list position and the table of compatible classes.
    pub classes: &'a PartnerClasses,
    pub admission: &'a dyn PairAdmission,
    /// Allowed prefill positions in ascending order, without duplicates. `None` allows all.
    pub prefill_places: Option<&'a [u32]>,
    /// Like [`Self::prefill_places`], independently. A later decode still uses these places
    /// but looks for the held prefill anywhere in its list.
    pub decode_places: Option<&'a [u32]>,
    /// Prefill vetoes as in [`Constraints::stalled`], ascending and unique. Empty for none.
    pub prefill_stalled: &'a [u32],
    /// Positions in [`Self::prefill_stalled`] that no rule may unmask.
    pub prefill_held: &'a [u32],
    /// Like [`Self::prefill_stalled`] for decodes, including a later decode.
    /// A later call still looks for its held prefill regardless of prefill vetoes.
    pub decode_stalled: &'a [u32],
    /// The places of [`Self::decode_stalled`] a hold of the host stands on.
    pub decode_held: &'a [u32],
}

impl<'a> PairLists<'a> {
    /// Start with all positions allowed (`None`) and no vetoes or holds.
    /// Set any restrictions per side. This constructor does no validation.
    /// Use it outside the crate because the struct is non-exhaustive.
    #[inline]
    #[must_use]
    pub const fn of(
        prefill: LentList<'a>,
        decode: LentList<'a>,
        classes: &'a PartnerClasses,
        admission: &'a dyn PairAdmission,
    ) -> Self {
        Self {
            prefill,
            decode,
            classes,
            admission,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        }
    }
}

/// Among these failures, declaration order takes precedence across both sides.
/// Prefills break ties. [`by_labels`] must preserve this order because
/// [`decide_records`] checks prefills first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unmet {
    /// A numbered decode under labels needs explicit host places to count among.
    Number,
    /// The binding's labels eliminated the side.
    Labels,
    /// The demand that eliminated the side's last worker.
    Demand(UnmetDemand),
}

impl Unmet {
    /// A number without host places is declined without naming a side.
    /// Labels and demands name the side they emptied.
    #[cold]
    #[inline(never)]
    fn answer(self, side: PairSide, seed: u64, generation: u64) -> Decision {
        let left = |stage| shed(ShedReason::NoEndpoints, stage, seed, generation).of_side(side);
        match self {
            Self::Number => shed(ShedReason::PolicyDeclined, TARGET_WORKER, seed, generation),
            Self::Labels => left(BINDING_LABELS),
            Self::Demand(demand) => left(demand.stage()),
        }
    }
}

/// One list's allowed places, vetoes and holds. Apply binding labels before
/// role-specific demands. Keep the places a decode number counts separately
/// (see [`held_to_labels`]) to avoid two extra words per side on every binding.
#[derive(Clone, Copy, Debug)]
struct Beside<'a> {
    places: Option<&'a [u32]>,
    stalled: &'a [u32],
    held: &'a [u32],
    unmet: Option<Unmet>,
}

impl<'a> Beside<'a> {
    const fn states_nothing(&self) -> bool {
        self.places.is_none() && self.stalled.is_empty() && self.held.is_empty()
    }

    /// Intersect the host's places with the precomputed cut for all labels in `mask`.
    /// An empty list or an explicitly empty selection stays empty for its own
    /// reason. Only blame labels if they eliminate the last eligible worker.
    fn carrying(self, records: &'a PoolRecords, mask: u64, kept: &'a mut Vec<u32>) -> Self {
        if self.places.is_some_and(<[u32]>::is_empty) || records.is_empty() {
            return self;
        }
        let places = records.carrying_among(mask, self.places, kept);
        Self {
            places: Some(places),
            unmet: places.is_empty().then_some(Unmet::Labels),
            ..self
        }
    }

    /// Pass only this role's demands. As in [`single::held_in`], keep the incoming
    /// selection if all eligible workers qualify. No demand or a list-wide match
    /// leaves `kept` untouched. Preserve any earlier failure under [`Unmet`].
    #[inline(never)]
    fn meeting(self, records: &PoolRecords, demands: Demands, kept: &'a mut Vec<u32>) -> Self {
        if demands.is_none() || records.all_meet(demands) {
            return self;
        }
        self.walked(records, demands, kept)
    }

    #[inline(never)]
    fn walked(self, records: &PoolRecords, demands: Demands, kept: &'a mut Vec<u32>) -> Self {
        let stated = Constraints {
            demands,
            places: self.places,
            ..Constraints::default()
        };
        match single::walked_in(records, stated, kept) {
            Ok(held) => Self {
                places: held.places,
                ..self
            },
            Err(unmet) => Self {
                unmet: self.unmet.or(Some(Unmet::Demand(unmet))),
                ..self
            },
        }
    }

    fn of(self, cx: &Constraints<'a>) -> Constraints<'a> {
        Constraints {
            places: self.places,
            stalled: self.stalled,
            held: self.held,
            ..*cx
        }
    }

    /// Clear places and masks for shadows when the live pass supplied no side constraints.
    fn unstated(cx: &Constraints<'a>) -> Constraints<'a> {
        let nothing = Self {
            places: None,
            stalled: &[],
            held: &[],
            unmet: None,
        };
        nothing.of(cx)
    }

    /// Plugins see row fields. If the live or shadow profile exposes rows to one,
    /// move vetoes into the rows since the engine declines an external mask there.
    fn written(self, engine: &Engine, model: &str, phase: Phase, rows: &mut [Candidate]) -> Self {
        if self.stalled.is_empty() {
            return self;
        }
        let beside = Constraints {
            stalled: self.stalled,
            held: self.held,
            ..Constraints::default()
        };
        let read = vetoes::written(engine, model, phase, rows, &beside);
        Self {
            stalled: read.stalled,
            held: read.held,
            ..self
        }
    }
}

/// Use the nonzero mask from [`Engine::pair_labels_lent`] for the request's binding
/// or, if none takes it, the model's first pair binding. `asks` means first decision
/// and numbered decode, respectively. Return whether we supplied places to scratch.
/// Skip the prefill demand on a decode number or label failure to preserve [`Unmet`] order.
#[cold]
#[inline(never)]
fn by_labels<'a>(
    mask: u64,
    sides: &[Beside<'a>; 2],
    records: (&'a PoolRecords, &'a PoolRecords),
    (carrying, meeting, scratch): (&'a mut [Vec<u32>; 3], &'a mut [Vec<u32>; 2], &mut Scratch),
    demands: &Demands,
    asks: (bool, bool),
) -> ([Beside<'a>; 2], bool) {
    let [prefill_kept, decode_kept, counted_kept] = carrying;
    let kept = [prefill_kept, decode_kept];
    let ([prefills, decodes], counted) = held_to_labels(*sides, mask, records, kept, asks);
    let [prefill_kept, decode_kept] = meeting;
    let prefills = if asks.0 && decodes.unmet.is_none() {
        prefills.meeting(records.0, demands.held_by(Role::Prefill), prefill_kept)
    } else {
        prefills
    };
    let decode_demands = demands.held_by(Role::Decode);
    let decodes = decodes.meeting(records.1, decode_demands, decode_kept);
    let counted = counting(counted, records.1, decode_demands, counted_kept);
    if let Some(places) = counted {
        scratch.count_among(places);
    }
    ([prefills, decodes], counted.is_some())
}

/// Decode numbers skip workers that fail decode demands, with or without labels.
/// If none qualify, keep the original count. The side itself reports the failure.
fn counting<'a>(
    counted: Option<&'a [u32]>,
    records: &PoolRecords,
    demands: Demands,
    kept: &'a mut Vec<u32>,
) -> Option<&'a [u32]> {
    if counted.is_none() || demands.is_none() {
        return counted;
    }
    let stated = Constraints {
        demands,
        places: counted,
        ..Constraints::default()
    };
    let held = single::held_in(records, stated, kept);
    held.map_or(counted, |held| held.places)
}

/// For labelled bindings, count numbered decodes among the host's places before
/// labels, subject to [`counting`]. The chosen worker must still carry every label.
/// The pair default for a vetoed pool ignores the number but respects the labels.
/// Without explicit decode places, reject a number before either label cut.
/// A later decode skips the prefill cut because that side already ran.
fn held_to_labels<'a>(
    [prefills, decodes]: [Beside<'a>; 2],
    mask: u64,
    (prefill_records, decode_records): (&'a PoolRecords, &'a PoolRecords),
    [prefill_kept, decode_kept]: [&'a mut Vec<u32>; 2],
    (first, numbered): (bool, bool),
) -> ([Beside<'a>; 2], Option<&'a [u32]>) {
    let counted = decodes.places.filter(|_| numbered);
    if numbered && counted.is_none() {
        let unmet = Some(Unmet::Number);
        return ([prefills, Beside { unmet, ..decodes }], None);
    }
    let prefills = if first {
        prefills.carrying(prefill_records, mask, prefill_kept)
    } else {
        prefills
    };
    let decodes = decodes.carrying(decode_records, mask, decode_kept);
    ([prefills, decodes], counted)
}

impl<'a> PairLists<'a> {
    /// Prefill then decode. Reject request-level places and masks first (see [`not_decided`]).
    /// The encode pass can narrow each side to workers admitted for the items.
    pub(super) fn sides_of(&self, cx: &Constraints<'a>) -> [Constraints<'a>; 2] {
        let side = |places, stalled, held| {
            let side = Beside {
                places,
                stalled,
                held,
                unmet: None,
            };
            side.of(cx)
        };
        [
            side(self.prefill_places, self.prefill_stalled, self.prefill_held),
            side(self.decode_places, self.decode_stalled, self.decode_held),
        ]
    }

    /// Apply the pair's label rule to an encode request. Supply records and buffers
    /// prefill first. Report the first side emptied by labels, preferring prefill.
    /// If either list has no workers, return `None` for the pair's no-candidate answer.
    pub(super) fn carrying<'s>(
        &self,
        mask: u64,
        records: (&'s PoolRecords, &'s PoolRecords),
        kept: [&'s mut Vec<u32>; 2],
    ) -> Option<(PairLists<'s>, Option<PairSide>)>
    where
        'a: 's,
    {
        if records.0.is_empty() || records.1.is_empty() {
            return None;
        }
        let side = |places| Beside {
            places,
            stalled: &[],
            held: &[],
            unmet: None,
        };
        let sides = [side(self.prefill_places), side(self.decode_places)];
        // The encode entry itself puts the host's decode places in scratch for numbering.
        let ([prefills, decodes], _) = held_to_labels(sides, mask, records, kept, (true, false));
        let lists = PairLists {
            prefill_places: prefills.places,
            decode_places: decodes.places,
            ..*self
        };
        let left = match (prefills.unmet, decodes.unmet) {
            (Some(_), _) => Some(PairSide::Prefill),
            (None, Some(_)) => Some(PairSide::Decode),
            (None, None) => None,
        };
        Some((lists, left))
    }

    /// Like [`Self::sides_of`] with the same role-specific demands as a pair.
    /// Supply `kept` in prefill, decode order. An unconstrained role leaves its buffer
    /// untouched. Errors identify the side and demand that removed its last worker,
    /// preferring prefill if both fail.
    pub(super) fn sides_meeting<'s>(
        &self,
        cx: &Constraints<'s>,
        demands: Demands,
        (prefill, decode): (&PoolRecords, &PoolRecords),
        [prefill_kept, decode_kept]: [&'s mut Vec<u32>; 2],
    ) -> Result<[Constraints<'s>; 2], (UnmetDemand, PairSide)>
    where
        'a: 's,
    {
        let side = |places, stalled, held| Beside {
            places,
            stalled,
            held,
            unmet: None,
        };
        let prefills = side(self.prefill_places, self.prefill_stalled, self.prefill_held);
        let prefills = prefills.meeting(prefill, demands.held_by(Role::Prefill), prefill_kept);
        let decodes = side(self.decode_places, self.decode_stalled, self.decode_held);
        let decodes = decodes.meeting(decode, demands.held_by(Role::Decode), decode_kept);
        // Only demands can set `unmet` on these newly built sides.
        match (prefills.unmet, decodes.unmet) {
            (Some(Unmet::Demand(unmet)), _) => Err((unmet, PairSide::Prefill)),
            (_, Some(Unmet::Demand(unmet))) => Err((unmet, PairSide::Decode)),
            _ => Ok([prefills.of(cx), decodes.of(cx)]),
        }
    }

    /// Pass a prefill request and `now` on the engine's sample clock. An omitted budget
    /// means unbounded time. For specs that set or read priority, supply the whole band
    /// in the facts. Its tenant cap applies before admission without reading a priority
    /// header. A cut counts on a first decision at attempt zero. See [`prefills_full`].
    ///
    /// Omit `held` for a first decision. For a later decode, pass the original target.
    /// A profile that keeps its pick reuses the first decode while it remains a
    /// partner and passes the profile's filters. A new key, tenant or header cannot
    /// change the first pick's canary bit. Use the current binding's canary decode
    /// profile if the bit is set and the binding names one. Otherwise use its own.
    /// Rebuilding from IDs clears the bit. See `Engine::decide_decode_held` for the first seed.
    ///
    /// # Invariants
    /// - A side reading named signals uses its own list positions in this call's `loads`.
    ///   Neither side reads signal cells on the request. No snapshot means no signal values.
    /// - Apply binding labels before hard demands within each side's allowed places.
    ///   Each role meets its own demands. A later decode applies both rules only to decodes.
    /// - A demand that eliminates the last worker yields no endpoints under its stage,
    ///   prefill first on ties. Request-level places are declined even alongside a demand.
    pub fn decide(
        &self,
        engine: &InProcess,
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        request: &mut Request<'_>,
        held: Option<&Target>,
    ) -> Decision {
        let document = engine.in_force();
        let engine = engine.under(&document);
        if engine.cuts_bands() {
            engine.cut_made(request, held.is_none());
        }
        let sides = (
            engine.members_of(self.prefill),
            engine.members_of(self.decode),
        );
        let mut decision = undecided();
        self.decide_over(engine, sides, loads, now, request, held, &mut decision);
        debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
        decision
    }

    /// Supply the engine's views from both list cells. This entry has no maker
    /// to supply a token tree and performs no wire check of its own.
    #[expect(
        clippy::too_many_arguments,
        reason = "a pair's own decision over its two lists, and its room"
    )]
    pub(super) fn decide_over(
        &self,
        engine: Loaded<'_, '_>,
        sides: (&PoolMembers, &PoolMembers),
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        request: &mut Request<'_>,
        held: Option<&Target>,
        room: &mut Decision,
    ) {
        if held.is_none() {
            let (facts, lists) = (&request.facts, [sides.0, sides.1]);
            if let Some(sized) = hold::pair_inside(engine, facts, lists, None, loads, now) {
                self.decide_sizing_over(engine, sides, loads, now, request, sized, room);
                return;
            }
        }
        let (facts, first) = (&request.facts, held.is_none());
        let refused = judge_first(engine, self, facts, WireModes::NONE, first, loads, now);
        if let Some(refused) = refused {
            *room = refused;
            return;
        }
        let counted = SessionCountedUnder::default;
        self.decide_sides::<false>(
            engine,
            sides,
            loads,
            now,
            request,
            (held, None),
            |_| None,
            overlap::no_list,
            |_| true,
            counted,
            None,
            false,
            false,
            NoStep,
            room,
        );
    }

    /// Match [`decided_sizing`] after charging limits. An enforcing limit's refusal
    /// ends the call. Enforcing load limits take no step here. Under `count-only`,
    /// take one step at the estimate or, if declined before the columns, afterwards
    /// at the whole prompt size. Release any booking after the decision since
    /// there is no lease to end it.
    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "a pair's own decision over its two lists, its load limits and its room"
    )]
    fn decide_sizing_over(
        &self,
        engine: Loaded<'_, '_>,
        sides: (&PoolMembers, &PoolMembers),
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        request: &mut Request<'_>,
        load_limits: &Arc<LoadLimits>,
        room: &mut Decision,
    ) {
        if let Some(refused) = admitted::charged_first(engine, &request.facts, None, None, now) {
            *room = refused;
            return;
        }
        let mut taken = load_limits.hold().enforce.then_some(Step::Go);
        let stepped = StepBy(
            |facts: &RequestFacts<'_>, prefills: &[AffinityFacts], cx: &Constraints<'_>| {
                hold::once(&mut taken, || {
                    let left = hold::pair_estimate(engine, load_limits, facts, prefills, cx);
                    hold::pair_step(engine, load_limits, facts, None, now, left)
                })
            },
        );
        self.decide_sides::<false>(
            engine,
            sides,
            loads,
            now,
            request,
            (None, None),
            |_| None,
            overlap::no_list,
            |_| true,
            SessionCountedUnder::default,
            None,
            false,
            false,
            stepped,
            room,
        );
        let (facts, whole) = (
            &request.facts,
            load_limits.left(request.facts.prompt_size(), 0),
        );
        let behind = || hold::pair_step(engine, load_limits, facts, None, now, whole);
        drop(taken.unwrap_or_else(behind));
    }

    /// Write the decision into the caller's `room`. For a later decode, pass the target
    /// and, if available, the first decision with its counted session (see [`counted_as`]).
    /// `unread` permits skipping the prefill trace's best rows for a placement with
    /// no trace consumer, sample or issue stage. Decode adds no best row to a pair's
    /// trace. A request passed by the controller skips worker verdicts.
    #[expect(
        clippy::too_many_arguments,
        reason = "a pair's decision over its two lists, where its caller sends it, its hashes where its making left them out, its shadows' room, its trace's word, its controller's word and its own room"
    )]
    fn decide_sides<'p, 'h, const TREES: bool>(
        &self,
        engine: Loaded<'_, '_>,
        (prefill, decode): (&PoolMembers, &PoolMembers),
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        request: &mut Request<'_>,
        (held, decided): (Option<&Target>, Option<&HeldDecision<'_>>),
        token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
        hashed: impl FnOnce() -> Option<&'h PromptHashes>,
        sends_to: impl Fn(&Target) -> bool,
        counted: impl FnOnce() -> SessionCountedUnder,
        said: Option<Room<'_, '_>>,
        unread: bool,
        passed: bool,
        mut stepped: impl PairStep,
        room: &mut Decision,
    ) {
        let (spec, clock) = (&engine.document.spec, &engine.clock);
        let loaded = engine;
        // Only ask `counted` when the spec reads session counts. Key text is shared,
        // but session numbers are per side. Without a maker, use the key's text.
        let mut names;
        let [prefill_key, decode_key] = if spec.engine().needs().session_in_flight {
            names = [[0; Session::TEXT_LEN]; 2];
            counted().sides(&request.facts, &mut names)
        } else {
            [None; 2]
        };
        let read = || engine.worker_verdicts(&request.facts, &[prefill, decode], loads, now);
        let verdicts = (!passed).then(read).flatten();
        let live = Live::of_front(spec.engine(), clock, now, loads, prefill_key)
            .judged_by(Role::Prefill, verdicts.as_ref())
            .unread(unread);
        request.facts.now_micros = live.now_micros();
        request.facts.budget_micros = super::budget::shown(request.facts.budget_micros);
        let (facts, cx) = (&request.facts, &request.constraints);
        // See `tried_engines` for retry exclusions by list.
        let tried = if facts.tried.is_empty() {
            None
        } else {
            tried_engines(engine, facts.tried, &[prefill, decode])
        };
        let widened;
        let facts = match &tried {
            Some(tried) => {
                widened = RequestFacts { tried, ..*facts };
                &widened
            }
            None => facts,
        };
        let sides = [
            Beside {
                places: self.prefill_places,
                stalled: self.prefill_stalled,
                held: self.prefill_held,
                unmet: None,
            },
            Beside {
                places: self.decode_places,
                stalled: self.decode_stalled,
                held: self.decode_held,
                unmet: None,
            },
        ];
        let decide = |buffers: &mut Buffers, room: &mut Decision| {
            // Scratch retains the last decision's flag. Set it even when false.
            buffers.scratch.unread(live.is_unread());
            let [prefills, decodes] = &mut buffers.rows;
            let (workers, prefill_records) = (prefill.workers(), prefill.records(spec, clock));
            let (decode_workers, decode_records) = (decode.workers(), decode.records(spec, clock));
            // At rest, fill rows without reading worker objects (see `Live::rested_where`).
            // A later decode checks only saved prefill availability under the same
            // published state, since it normally needs just one prefill.
            let stands = spec.engine().pair_rows_stand(facts);
            let mut live = live.rested_where(stands, |word| {
                self.prefill_stalled.is_empty()
                    && self.decode_stalled.is_empty()
                    && match held {
                        Some(_) => prefill_records.stood(word),
                        None => prefill_records.stands(workers, word),
                    }
                    && decode_records.stands(decode_workers, word)
            });
            let mut decode_live = live.for_side(Role::Decode, decode_key);
            // Check `PoolRecords::pair_drawn_now` before asking for sets. Draws require
            // all prefills to pair with all decodes. Tried workers force a full pass even
            // without ranks. A gate refusal can pause draws on the prefill list for 100 ms.
            let mut read = None;
            let apart;
            let came = facts.seed;
            let mut facts = facts;
            if spec.engine().pairs_drawn()
                && held.is_none()
                && PoolRecords::pair_drawn_now(
                    spec.engine(),
                    live.rests(),
                    [prefill_records, decode_records],
                    facts,
                    cx,
                    self.classes,
                )
                && said.is_none()
                && facts.tried.is_empty()
                && cx.excluded.is_empty()
                && cx.places.is_none()
                && cx.stalled.is_empty()
                && cx.held.is_empty()
                && cx.subset_hint.is_none()
                && cx.demands.is_none()
                && self.prefill_places.is_none()
                && self.decode_places.is_none()
                && self.prefill_stalled.is_empty()
                && self.decode_stalled.is_empty()
                && self.prefill_held.is_empty()
                && self.decode_held.is_empty()
                && !spec.needs().signal_cells
                && !spec.engine().needs_for_phase(Phase::Prefill).affinity
                && !spec.engine().needs_for_phase(Phase::Decode).affinity
            {
                let (classes, admission) = (self.classes, self.admission);
                let GatesRead {
                    prefills: asked_prefills,
                    decodes: asked_decodes,
                } = &mut buffers.gates;
                asked_prefills.clear();
                asked_decodes.clear();
                let mut prefill_stamp = |row: &mut Candidate| {
                    let at = row.position as usize;
                    row.pair_class = classes.prefills().get(at).copied().unwrap_or(0);
                    let asks = || admission.has_capacity(at);
                    row.has_capacity = GatesRead::once(asked_prefills, row.position, asks);
                };
                let mut decode_stamp = |row: &mut Candidate| {
                    let at = row.position as usize;
                    row.pair_class = classes.decodes().get(at).copied().unwrap_or(0);
                    let asks = || admission.has_room(at);
                    row.has_room = GatesRead::once(asked_decodes, row.position, asks);
                };
                let Err(fallback) = PoolRecords::decide_pair_drawn(
                    spec.engine(),
                    facts,
                    cx,
                    [
                        (prefill_records, (workers, &live, &mut prefill_stamp)),
                        (
                            decode_records,
                            (decode_workers, &decode_live, &mut decode_stamp),
                        ),
                    ],
                    || admission.refused_places(),
                    [prefills.taken(), decodes.taken()],
                    (&mut buffers.scratch, room),
                ) else {
                    // Neither phase reads holders here. Clear both columns and
                    // record no sent prefixes.
                    buffers.columns.iter_mut().for_each(overlap::Column::rest);
                    return;
                };
                if buffers.gates.asked() {
                    read = Some(&buffers.gates);
                    // Gate calls can change availability on either list.
                    live = live.rested_where(live.rests(), |word| {
                        prefill_records.stands(workers, word)
                            && decode_records.stands(decode_workers, word)
                    });
                    decode_live = live.for_side(Role::Decode, decode_key);
                    if buffers.gates.refused() {
                        prefill_records.refused_draw(&fallback, facts.now_micros);
                    }
                }
                if fallback.retried() {
                    apart = RequestFacts {
                        seed: facts.seed ^ REFUSED_DRAW_STREAM,
                        ..*facts
                    };
                    facts = &apart;
                }
            }
            // At rest, recheck both lists after any intervening host call before
            // writing rows. Never reuse a single held row or the adjusted decode
            // rows below for another decision.
            let turns = spec.engine().turns_a_set();
            let (prefills, prefill_facts) = match held {
                Some(held) => held_prefill(prefill_records, workers, &live, held, prefills.taken()),
                None => {
                    let written = prefill_records.write_kept(workers, &live, prefills);
                    if turns {
                        let scratch = &mut buffers.scratch;
                        prefill_records.say_whole_side(PairSide::Prefill, written.0, scratch);
                    }
                    written
                }
            };
            let counted = held
                .filter(|_| cx.counted_on_decode)
                .and_then(|held| held.pair);
            let (decodes, decode_facts) = match counted {
                Some(_) => decode_records.write(decode_workers, &decode_live, decodes.taken()),
                None => {
                    let written = decode_records.write_kept(decode_workers, &decode_live, decodes);
                    if turns {
                        let scratch = &mut buffers.scratch;
                        decode_records.say_whole_side(PairSide::Decode, written.0, scratch);
                    }
                    written
                }
            };
            // Exclude the request from the original decode's in-flight count
            // if counted there. Its worker may have moved within the list.
            if let Some(first) = counted {
                let is_first = |row: &Candidate| row.id == first.decode_id;
                let place = Some(first.decode_position as usize)
                    .filter(|&place| decodes.get(place).is_some_and(is_first))
                    .or_else(|| decodes.iter().position(is_first));
                if let Some(row) = place.and_then(|place| decodes.get_mut(place)) {
                    row.in_flight = row.in_flight.saturating_sub(1);
                    // With a held decision, subtract only from its counted session.
                    // A changed binding or spec may give this call another key.
                    let counted_under =
                        |lent: &HeldDecision<'_>| lent.decode.session == decode_session(facts);
                    if row.session_in_flight != 0 && decided.is_none_or(counted_under) {
                        row.session_in_flight -= 1;
                    }
                }
            }
            match read {
                Some(read) => read.stamp(prefills, decodes, self.classes, self.admission),
                None => stamp(prefills, decodes, self.classes, self.admission),
            }
            let (engine, scratch) = (spec.engine(), &mut buffers.scratch);
            let cut;
            let lending;
            let lent = if loaded.document.asks_ahead {
                let labelled = loaded.document.holds_labels;
                if labelled && prefill.asks_ahead(spec, facts.model, Phase::Prefill) {
                    // Lend a binding hit through the decision, even if it has no labels.
                    let mut stated = None;
                    let mask = engine.pair_labels_lent(facts, &mut stated);
                    lending = stated;
                    cut = if mask == 0 {
                        None
                    } else {
                        let records = (prefill_records, decode_records);
                        let rooms = (&mut buffers.carrying, &mut buffers.meeting, &mut *scratch);
                        let asks = (held.is_none(), cx.target_worker.is_some());
                        Some(by_labels(mask, &sides, records, rooms, &cx.demands, asks))
                    };
                } else {
                    cut = None;
                    lending = None;
                }
                loaded.document.signals.then(|| {
                    let first = held.is_none();
                    signals::sides([prefill, decode], spec, clock, &live, facts.model, first)
                })
            } else {
                cut = None;
                lending = None;
                None
            };
            let _lending = lending;
            let [prefill_signal_cells, decode_signal_cells] = match &lent {
                Some(lent) => lent
                    .each_ref()
                    .map(|side| side.as_ref().and_then(HeldCells::cells)),
                None => [None; 2],
            };
            // Pass the surviving places with demands cleared. Neither path sets
            // `PairPools::part`. The gateway also judges the remaining workers when
            // one worker on the list uses the request's wire.
            let spent;
            let (cx, prefill_side, decode_side) = match cut {
                Some(([prefill_side, decode_side], counted)) => {
                    // `counted` tells the decision to read numbering places from scratch.
                    spent = Constraints {
                        demands: Demands::default(),
                        counted,
                        ..*cx
                    };
                    (&spent, prefill_side, decode_side)
                }
                None => {
                    let demanded = !cx.demands.is_none();
                    if demanded {
                        let [prefill_side, decode_side] = sides;
                        let [prefill_kept, decode_kept] = &mut buffers.meeting;
                        // Leave a number without host places for the engine to decline.
                        // A demand cut could invent places for that number to count.
                        let unlent = cx.target_worker.is_some() && decode_side.places.is_none();
                        let demands = if unlent {
                            Demands::default()
                        } else {
                            cx.demands
                        };
                        let prefill_side = match held {
                            None => {
                                let demands = demands.held_by(Role::Prefill);
                                prefill_side.meeting(prefill_records, demands, prefill_kept)
                            }
                            Some(_) => prefill_side,
                        };
                        let demands = demands.held_by(Role::Decode);
                        let decode_side = decode_side.meeting(decode_records, demands, decode_kept);
                        spent = Constraints {
                            demands: Demands::default(),
                            ..*cx
                        };
                        (&spent, prefill_side, decode_side)
                    } else {
                        let [prefill_side, decode_side] = sides;
                        (cx, prefill_side, decode_side)
                    }
                }
            };
            let decode_side = decode_side.written(engine, facts.model, Phase::Decode, decodes);
            let prefill_side = match held {
                None => prefill_side.written(engine, facts.model, Phase::Prefill, prefills),
                Some(_) => prefill_side,
            };
            // Share the live constraints with shadows. A later decode needs only
            // the decode side's constraints because the prefill already ran.
            let (prefill_own, decode_own);
            let stated = match held {
                None if prefill_side.states_nothing() && decode_side.states_nothing() => None,
                None => {
                    prefill_own = prefill_side.of(cx);
                    decode_own = decode_side.of(cx);
                    Some([&prefill_own, &decode_own])
                }
                Some(_) if decode_side.states_nothing() => None,
                Some(_) => {
                    decode_own = decode_side.of(cx);
                    Some([cx, &decode_own])
                }
            };
            let unmet = [prefill_side.unmet, decode_side.unmet];
            if engine.reads_session_hit() && !facts.session_key.is_none() {
                let unstated = Beside::unstated(cx);
                let [prefill_cx, decode_cx] = match stated {
                    Some([prefill_cx, decode_cx]) => [prefill_cx, decode_cx],
                    None => [&unstated, &unstated],
                };
                let prefill_arg = held.is_none().then_some((prefill_records, prefill_cx));
                buffers.session_hits = stamp_pair_hits(
                    engine,
                    facts,
                    prefill_arg,
                    (decode_records, decode_cx),
                    prefills,
                    decodes,
                );
            }
            // Read class tables separately for the live decision and shadows
            // to avoid retaining them across the decision.
            let lists = PairPools {
                prefills,
                decodes,
                prefill_signal_cells,
                decode_signal_cells,
                ..PairPools::default()
            };
            let over_columns = |scratch: &mut Scratch,
                                prefill_column: &[AffinityFacts],
                                decode_column: &[AffinityFacts],
                                room: &mut Decision| {
                let pools = PairPools {
                    prefill_affinity: prefill_column,
                    decode_affinity: decode_column,
                    table: self.classes.table(),
                    first: self.classes.first(),
                    ..lists
                };
                match held {
                    None => {
                        let sides = stated.unwrap_or([cx, cx]);
                        if let Some(answer) = stepped.take(facts, prefill_column, sides[0]) {
                            *room = answer;
                            return;
                        }
                        let (sides, pool) = ((cx, sides), &prefill_facts);
                        decide_records(engine, facts, sides, unmet, pool, pools, scratch, room);
                        if facts.seed != came {
                            match room {
                                Decision::Pick(pick) => pick.trace.seed = came,
                                Decision::Shed(shed) => shed.trace.seed = came,
                                Decision::Queue(queue) => queue.trace.seed = came,
                            }
                        }
                    }
                    Some(held) => {
                        let side = (cx, stated.map_or(cx, |[_, decodes]| decodes), unmet[1]);
                        let pool = &decode_facts;
                        *room =
                            decide_decode_records(engine, facts, side, pool, pools, held, scratch);
                    }
                }
            };
            let holders = if held.is_some() {
                PrefillHolders::Unnamed
            } else {
                engine.prefill_holders(facts)
            };
            // When request matching selects a prefill profile that reads no holders,
            // skip its column and record no prefill send. A later decode reads only
            // its own column. Only a first pick can state overlap, for prefill alone.
            let mut said = said;
            let turned = |scratch: &mut Scratch,
                          decision: &mut Decision,
                          prefill_column: &[AffinityFacts],
                          decode_column: &[AffinityFacts]| {
                // Ask eligible shadows on the live inputs before changing scratch
                // or recording sent prefixes. Borrow the room for callbacks inside
                // a tree walk. See `ask_sides`.
                if let Some((said, lends)) = said.as_mut() {
                    if scratch.sides_shadowed() {
                        let pools = PairPools {
                            prefill_affinity: prefill_column,
                            decode_affinity: decode_column,
                            table: self.classes.table(),
                            first: self.classes.first(),
                            ..lists
                        };
                        let pool = match held {
                            None => &prefill_facts,
                            Some(_) => &decode_facts,
                        };
                        let (request, sides) = ((facts, *lends), (cx, stated));
                        let read = (pool, &pools);
                        ask_sides(loaded, request, sides, read, held, decision, scratch, said);
                    }
                }
                if holders == PrefillHolders::Stated {
                    let column = Feed::Column(prefill_column);
                    overlap::state(decision, column, facts, spec.block_size());
                }
                // If the decode stays put, preserve who placed it before recording the send.
                if let (Decision::Pick(pick), Some(held)) =
                    (decision, held.and_then(|held| held.pair))
                {
                    pick.targets.decode_placed_as(&held);
                }
            };
            let first =
                (holders != PrefillHolders::Unnamed).then_some(|| listed(prefill, prefill_records));
            // Only the tree path may ask `hashed` for the whole list of omitted
            // block hashes when a side ends up walking no tree.
            if TREES {
                *room = overlap::decide_in_trees(
                    &loaded.affinity,
                    spec,
                    facts,
                    first,
                    || listed(decode, decode_records),
                    &mut buffers.columns,
                    scratch,
                    token_key,
                    hashed,
                    &sends_to,
                    over_columns,
                    turned,
                );
                return;
            }
            overlap::decide_by_columns(
                &loaded.affinity,
                spec,
                facts,
                first,
                || listed(decode, decode_records),
                &mut buffers.columns,
                scratch,
                &sends_to,
                over_columns,
                turned,
                room,
            );
        };
        BUFFERS.with(|buffers| match buffers.try_borrow_mut() {
            Ok(mut buffers) => {
                buffers.scratch.no_whole_sides();
                if spec.engine().reads_session_hit() && !facts.session_key.is_none() {
                    clearing_session_hits(&mut buffers, |b| decide(b, room));
                } else {
                    decide(&mut buffers, room);
                }
                // Clear `Turnless` before issue. An issue stage may place another request here.
                buffers.scratch.turnless([false; 2]);
            }
            // A nested decision needs separate buffers and a separate shed result.
            Err(_) => {
                let mut own = Buffers::default();
                decide(&mut own, room);
                said_apart(&own.scratch);
            }
        });
        if let Some(tried) = tried {
            single::TRIED.set(tried);
        }
    }
}

/// When [`hold::pair_inside`] selects sizing by tokens left to prefill,
/// use the first decision's prefill column and allowed prefill places (`cx`).
/// Take the step before any stage. A ticket or refusal ends the decision
/// without running stages. Other pairs use [`NoStep`].
pub(super) trait PairStep {
    fn take(
        &mut self,
        facts: &RequestFacts<'_>,
        prefills: &[AffinityFacts],
        cx: &Constraints<'_>,
    ) -> Option<Decision>;

    /// A sizing step implies that the profile reads prefill holders. Encode can
    /// then call [`overlap::state`] without checking the profile. Other encode
    /// decisions must check, as pairs do.
    #[inline(always)]
    fn sizes(&self) -> bool {
        false
    }
}

pub(super) struct NoStep;

impl PairStep for NoStep {
    #[inline(always)]
    fn take(
        &mut self,
        _: &RequestFacts<'_>,
        _: &[AffinityFacts],
        _: &Constraints<'_>,
    ) -> Option<Decision> {
        None
    }
}

pub(super) struct StepBy<F>(pub(super) F);

impl<F> PairStep for StepBy<F>
where
    F: FnMut(&RequestFacts<'_>, &[AffinityFacts], &Constraints<'_>) -> Option<Decision>,
{
    #[inline(always)]
    fn take(
        &mut self,
        facts: &RequestFacts<'_>,
        prefills: &[AffinityFacts],
        cx: &Constraints<'_>,
    ) -> Option<Decision> {
        (self.0)(facts, prefills, cx)
    }

    #[inline(always)]
    fn sizes(&self) -> bool {
        true
    }
}

#[inline]
pub(super) fn listed<'a>(side: &'a PoolMembers, records: &'a PoolRecords) -> overlap::SideList<'a> {
    overlap::SideList {
        pool: side.affinity(),
        workers: side.workers(),
        ids: records.ids(),
    }
}

/// Keep the host's tried IDs first. Add workers sharing a tried engine within
/// each list (two for pairs, three for encode). See [`PoolRecords::tried_engines`]
/// for missing and duplicate IDs. `None` means no list has a multi-worker engine.
/// Return the vector to [`single::TRIED`] after the decision to reuse its capacity.
#[cold]
#[inline(never)]
pub(super) fn tried_engines(
    engine: Loaded<'_, '_>,
    tried: &[WorkerId],
    lists: &[&PoolMembers],
) -> Option<Vec<WorkerId>> {
    let (spec, clock) = (&engine.document.spec, &engine.clock);
    let records = lists.iter().map(|list| list.records(spec, clock));
    PoolRecords::tried_engines(records, tried, || single::TRIED.take())
}

/// Read just the held prefill if possible. Reading another worker can move
/// its breaker from open to half-open at timeout. If the lookup or read fails
/// (e.g. a departed worker or duplicate ID), look for it in the full write.
#[inline(never)]
fn held_prefill<'a, 'f>(
    records: &'f PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'f>,
    held: &Target,
    rows: &'a mut Vec<Candidate>,
) -> (&'a mut [Candidate], PoolFacts<'f>) {
    let place = records.place_of(held.id);
    match place.and_then(|place| records.read(workers, live, place)) {
        Some(row) => {
            rows.clear();
            rows.push(row);
            (rows.as_mut_slice(), PoolFacts::default())
        }
        None => records.write(workers, live, rows),
    }
}

/// Thread-local storage shared by pair and encode decisions, prefill first.
/// [`KeptRows`] can survive across decisions on the same list. Taking the
/// underlying rows invalidates that reuse. Place buffers grow to fit each
/// side. Read only those written for this request, since an unconstrained
/// side can leave old results in place. The third `carrying` buffer holds
/// encoder places or, for a labelled pair with a numbered decode, the
/// numbering places narrowed by decode demands.
#[derive(Debug, Default)]
pub(super) struct Buffers {
    pub(super) rows: [KeptRows; 2],
    pub(super) encoders: Vec<Candidate>,
    pub(super) scratch: Scratch,
    pub(super) gates: GatesRead,
    pub(super) meeting: [Vec<u32>; 2],
    pub(super) columns: [overlap::Column; 2],
    pub(super) carrying: [Vec<u32>; 3],
    pub(super) session_hits: [Option<NonZeroU32>; 2],
}

/// Stamps `Candidate::session_hit` on prefill (when deciding both sides) and decode rows,
/// returning each side's stamped place (+1) for cleanup by [`clearing_session_hits`].
#[cold]
#[inline(never)]
pub(super) fn stamp_pair_hits(
    engine: &Engine,
    facts: &RequestFacts<'_>,
    prefill_side: Option<(&PoolRecords, &Constraints<'_>)>,
    (decode_records, decode_cx): (&PoolRecords, &Constraints<'_>),
    prefills: &mut [Candidate],
    decodes: &mut [Candidate],
) -> [Option<NonZeroU32>; 2] {
    let prefill_hit = prefill_side
        .and_then(|(pool, cx)| {
            pool.stamp_session_hit_fresh(
                engine,
                facts,
                Phase::Prefill,
                SessionHitCanary::Asked,
                cx,
                prefills,
            )
        })
        .and_then(|place| NonZeroU32::new(place.saturating_add(1)));
    let decode_hit = decode_records
        .stamp_session_hit_fresh(
            engine,
            facts,
            Phase::Decode,
            SessionHitCanary::Asked,
            decode_cx,
            decodes,
        )
        .and_then(|place| NonZeroU32::new(place.saturating_add(1)));
    [prefill_hit, decode_hit]
}

/// Runs `run` and clears any stamped `Candidate::session_hit` bits recorded in
/// `buffers.session_hits` on both normal return and unwind.
#[cold]
#[inline(never)]
pub(super) fn clearing_session_hits(buffers: &mut Buffers, run: impl FnOnce(&mut Buffers)) {
    let result = catch_unwind(AssertUnwindSafe(|| run(buffers)));
    for (rows, hit) in buffers.rows.iter_mut().zip(&mut buffers.session_hits) {
        if let Some(place) = hit.take() {
            rows.clear_session_hit(place.get() - 1);
        }
    }
    if let Err(payload) = result {
        resume_unwind(payload);
    }
}

thread_local! {
    pub(super) static BUFFERS: RefCell<Buffers> = RefCell::new(Buffers::default());

    static SAID_APART: Cell<Option<ShedOver>> = const { Cell::new(None) };
}

/// Suppress list turns per side on a first pair or encode placement nobody
/// can take. Clear the flags before issue and on unwind. A nested call while
/// the thread's buffers are borrowed uses its own buffers and takes normal turns.
pub(super) struct Turnless(());

impl Turnless {
    /// Pass prefill first, as in [`Engine::pair_sides_turn_a_set`].
    pub(super) fn said(sides: [bool; 2]) -> Self {
        Self::state(sides);
        Self(())
    }

    fn state(sides: [bool; 2]) {
        BUFFERS.with(|buffers| {
            if let Ok(mut buffers) = buffers.try_borrow_mut() {
                buffers.scratch.turnless(sides);
            }
        });
    }
}

impl Drop for Turnless {
    fn drop(&mut self) {
        Self::state([false; 2]);
    }
}

/// Save a nested decision's shed result before its private scratch goes away.
#[cold]
#[inline(never)]
pub(super) fn said_apart(scratch: &Scratch) {
    SAID_APART.set(scratch.shed_over());
}

/// Read only after a pair or encode saturation shed or an encode shed under
/// the places name, before any other call on this thread. An answer before
/// the decision can leave the previous result. See [`said_apart`] for nested calls.
pub(super) fn shed_over() -> Option<ShedOver> {
    BUFFERS.with(|buffers| match buffers.try_borrow() {
        Ok(buffers) => buffers.scratch.shed_over(),
        Err(_) => SAID_APART.get(),
    })
}

/// Use original list positions even for a lone held prefill. Missing classes
/// default to zero, which pairs with nobody. The stock pair spec filters on
/// `has-capacity` and `has-room`. See [`PairAdmission::open_sides`] for whole sides.
#[inline(always)]
pub(super) fn stamp(
    prefills: &mut [Candidate],
    decodes: &mut [Candidate],
    classes: &PartnerClasses,
    admission: &dyn PairAdmission,
) {
    match admission.open_sides() {
        (false, false) => stamp_with(
            prefills,
            decodes,
            classes,
            |at| admission.has_capacity(at),
            |at| admission.has_room(at),
        ),
        (true, true) => {
            std::hint::cold_path();
            stamp_open(prefills, decodes, classes);
        }
        (capacity, room) => {
            std::hint::cold_path();
            stamp_one_open(prefills, decodes, classes, admission, capacity, room);
        }
    }
}

#[inline(never)]
fn stamp_open(prefills: &mut [Candidate], decodes: &mut [Candidate], classes: &PartnerClasses) {
    stamp_with(prefills, decodes, classes, |_| true, |_| true);
}

#[inline(never)]
fn stamp_one_open(
    prefills: &mut [Candidate],
    decodes: &mut [Candidate],
    classes: &PartnerClasses,
    admission: &dyn PairAdmission,
    capacity: bool,
    room: bool,
) {
    stamp_with(
        prefills,
        decodes,
        classes,
        |at| capacity || admission.has_capacity(at),
        |at| room || admission.has_room(at),
    );
}

fn stamp_with(
    prefills: &mut [Candidate],
    decodes: &mut [Candidate],
    classes: &PartnerClasses,
    capacity: impl Fn(usize) -> bool,
    room: impl Fn(usize) -> bool,
) {
    let class = |classes: &[u32], at: usize| classes.get(at).copied().unwrap_or(0);
    for row in prefills.iter_mut() {
        let at = row.position as usize;
        row.pair_class = class(classes.prefills(), at);
        row.has_capacity = capacity(at);
    }
    for row in decodes.iter_mut() {
        let at = row.position as usize;
        row.pair_class = class(classes.decodes(), at);
        row.has_room = room(at);
    }
}

/// No stage here takes a subset hint. Records lack demand facts, so pair and
/// encode passes must resolve demands first. Reject any that reach the records
/// to avoid placing outside the demand. One set of request places cannot
/// describe two lists.
fn not_narrowed_by(cx: &Constraints<'_>) -> Option<(ShedReason, &'static str)> {
    match cx.subset_hint {
        Some(0) => Some((ShedReason::NoEndpoints, SUBSET_HINT)),
        Some(_) => Some((ShedReason::PolicyDeclined, SUBSET_HINT)),
        None if !cx.demands.is_none() => Some((ShedReason::NoEndpoints, WIRES)),
        None if cx.places.is_some() => Some((ShedReason::PolicyDeclined, single::PLACES)),
        None => None,
    }
}

/// Reject request masks after [`not_narrowed_by`]. Only per-list masks have
/// unambiguous positions. Apply the same rule to the first encode pass and
/// its later decode.
pub(super) fn not_decided(cx: &Constraints<'_>) -> Option<(ShedReason, &'static str)> {
    let masked = !cx.stalled.is_empty() || !cx.held.is_empty();
    let declined = (ShedReason::PolicyDeclined, single::PLACES);
    not_narrowed_by(cx).or_else(|| masked.then_some(declined))
}

pub(super) fn decode_session(facts: &RequestFacts<'_>) -> Session {
    RequestFacts {
        phase: Phase::Decode,
        ..*facts
    }
    .session()
}

/// Override the first decision's decode session with the load guard's key
/// fingerprint (`0` for none) under the request's model. The guard may count
/// the route's key when the decision named none. Without an override, lend
/// the original decision directly.
pub(super) fn counted_as<'a>(
    held: &HeldDecision<'a>,
    facts: &RequestFacts<'_>,
    hash: u64,
) -> HeldDecision<'a> {
    let session_key = Identity::hashed(hash);
    let session = decode_session(&RequestFacts {
        session_key,
        ..*facts
    });
    let decode = HeldDecode {
        session,
        ..held.decode
    };
    HeldDecision { decode, ..*held }
}

/// Supply stamped rows, prefill pool facts and each side's constraints, using
/// the request's when neither side states places or masks. An empty list means
/// no pair. If the shed names a side, prefer the empty prefill list over decode.
/// Check request refusals before [`Unmet`] on nonempty lists.
#[expect(
    clippy::too_many_arguments,
    reason = "a pair's records, each side's constraints, what keeps a side from them, and the room"
)]
fn decide_records(
    engine: &Engine,
    facts: &RequestFacts<'_>,
    (cx, [prefill_cx, decode_cx]): (&Constraints<'_>, [&Constraints<'_>; 2]),
    [prefills, decodes]: [Option<Unmet>; 2],
    pool: &PoolFacts<'_>,
    pools: PairPools<'_>,
    scratch: &mut Scratch,
    room: &mut Decision,
) {
    if pools.prefills.is_empty() || pools.decodes.is_empty() {
        let prefills = !pools.prefills.is_empty();
        *room = engine.decide_over_an_empty_list(facts, pool, prefills, cx, scratch);
        return;
    }
    if let Some((reason, stage)) = not_decided(cx) {
        *room = shed(reason, stage, facts.seed, pool.generation);
        return;
    }
    if let Some(unmet) = prefills.or(decodes) {
        let side = if prefills.is_some() {
            PairSide::Prefill
        } else {
            PairSide::Decode
        };
        *room = unmet.answer(side, facts.seed, pool.generation);
        return;
    }
    engine.decide_pair_into(facts, pool, pools, prefill_cx, decode_cx, scratch, room);
}

/// Build both leases before notifying stages under one catch, prefill first.
/// A stage panic increments [`InProcess::unheard`] and skips the rest of that
/// notification and any pending decode notification in the same catch.
/// The guard still reports dispatch and end for issued sides. A decision
/// panic instead costs the request its decision (see [`InProcess::caught`]).
#[inline(always)]
fn issue_caught(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    decision: &Decision,
    id: LeaseId,
    later: bool,
) -> Option<(Lease, Session)> {
    let (lease, decode, session) = first_sides(facts, decision, id)?;
    let engine = own.document.spec.engine();
    let told = first_told(decision, later);
    own.word_caught(|| tell_first(engine, &lease, &decode, decision, told));
    Some((lease, session))
}

/// Return the prefill lease for the guard, the decode lease for notification
/// and the decode session for later events. No pair means no issue.
#[inline(always)]
fn first_sides(
    facts: &RequestFacts<'_>,
    decision: &Decision,
    id: LeaseId,
) -> Option<(Lease, Lease, Session)> {
    let pick = decision.pick()?;
    let first = pick.targets.first()?;
    let session = decode_session(facts);
    let lease = Lease {
        id,
        kind: LeaseKind::Credit,
        side: Side::Prefill,
        target_index: 0,
        booked: first.id,
        generation: pick.trace.generation,
        session: facts.session(),
        session_verdict: pick.session_verdict,
        issued_micros: facts.now_micros,
        tokens: facts.prompt_tokens,
        chars: facts.prompt_chars,
        bytes: facts.prompt_bytes,
    };
    let decode = lease_events::decode_as_issued(&lease, first, session)?;
    Some((lease, decode, session))
}

/// Check session placement independently per side. Defer notification
/// for a later decode until its own issue.
#[inline]
fn first_told(decision: &Decision, later: bool) -> [bool; 2] {
    [
        lease_events::stages_hear(decision, Side::Prefill),
        !later && lease_events::stages_hear(decision, Side::Decode),
    ]
}

/// When stages should hear the decode issue, count it before either stage call
/// so a panic cannot lose the count. Dispatch to the first target must not recount it.
#[inline]
fn tell_first(
    engine: &Engine,
    lease: &Lease,
    decode: &Lease,
    decision: &Decision,
    [prefill_told, decode_told]: [bool; 2],
) {
    if decode_told {
        if let Some(target) = lease_events::decode_target(decision) {
            engine.decode_issued(decode, &target, || true);
        }
    }
    if prefill_told {
        engine.on_decision_issued(lease, decision);
    }
    if decode_told {
        engine.on_decision_issued(decode, decision);
    }
}

/// Request constraints, decode constraints (the same if no decode places
/// or mask are stated) and any [`Unmet`] on that side.
type DecodeSide<'c, 'a> = (&'c Constraints<'a>, &'c Constraints<'a>, Option<Unmet>);

/// Supply stamped rows and decode pool facts. Use only the decode mask and
/// places since the held prefill already ran.
fn decide_decode_records(
    engine: &Engine,
    facts: &RequestFacts<'_>,
    side: DecodeSide<'_, '_>,
    pool: &PoolFacts<'_>,
    pools: PairPools<'_>,
    held: Held<'_>,
    scratch: &mut Scratch,
) -> Decision {
    let at_decode = RequestFacts {
        phase: Phase::Decode,
        ..*facts
    };
    if engine.pair_lent(facts) {
        let both = (facts, &at_decode);
        return decode_lent(engine, both, side, pool, pools, held, scratch);
    }
    decode_records(engine, &at_decode, side, pool, pools, held, scratch)
}

/// The lent binding is tied to the facts' address. Lend it to the decode
/// copy as well and keep the guard until the entry returns.
#[cold]
#[inline(never)]
fn decode_lent(
    engine: &Engine,
    (own, facts): (&RequestFacts<'_>, &RequestFacts<'_>),
    side: DecodeSide<'_, '_>,
    pool: &PoolFacts<'_>,
    pools: PairPools<'_>,
    held: Held<'_>,
    scratch: &mut Scratch,
) -> Decision {
    let _lending = engine.lend_prefill_on(own, facts);
    decode_records(engine, facts, side, pool, pools, held, scratch)
}

/// With decode-phase facts and a resolved profile, `prefill-gone` precedes
/// constraint and [`Unmet`] failures. Keep a nonempty prefill list even with
/// no decodes so the engine can distinguish missing partners.
#[inline(always)]
fn decode_records(
    engine: &Engine,
    facts: &RequestFacts<'_>,
    (cx, decode_cx, unmet): DecodeSide<'_, '_>,
    pool: &PoolFacts<'_>,
    pools: PairPools<'_>,
    held: Held<'_>,
    scratch: &mut Scratch,
) -> Decision {
    let prefill = held.id;
    let follows = FollowsBy::Pair(under_canary(held));
    if pools.prefills.is_empty() {
        let none = PoolFacts {
            generation: pool.generation,
            ..PoolFacts::default()
        };
        let (no_lists, held) = (PairPools::default(), (prefill, None, follows));
        return engine.decode_again(facts, &none, no_lists, held, cx, scratch);
    }
    let listed = || pools.prefills.iter().any(|row| row.id == prefill);
    if let Some((reason, stage)) = not_decided(cx).filter(|_| listed()) {
        return shed(reason, stage, facts.seed, pool.generation);
    }
    if let Some(unmet) = unmet.filter(|_| listed()) {
        return unmet.answer(PairSide::Decode, facts.seed, pool.generation);
    }
    let held = (prefill, first_decode(held), follows);
    engine.decode_again(facts, pool, pools, held, decode_cx, scratch)
}

/// The target taken from the first pick, including both workers and the
/// canary choice. See [`PairLists::decide`] for the rule across spec changes.
pub(super) type Held<'a> = &'a Target;

/// The later decode and its shadow both follow the held choice.
#[inline]
pub(super) fn under_canary(held: &Target) -> bool {
    held.pair
        .is_some_and(|pair| pair.decode_placing.under_canary())
}

fn first_decode(held: &Target) -> Option<(WorkerId, u16)> {
    held.pair.map(|pair| (pair.decode_id, pair.decode_dp_rank))
}

/// Issue a later decode under the prefill's lease ID and generation.
/// Use the call time (`now_micros`) for issue notifications and send counts.
/// The returned lease and later events keep the first decision's time.
/// If this pick's session rule hides the decode from the profile, still
/// issue the lease but skip stage notifications and send counts at issue.
/// Otherwise the current engine counts the send before stages hear it,
/// even for an older lease. See [`tell_first`] for dispatch accounting.
/// Return `None` without a pair.
pub(super) fn issue_decode(
    counts: &Engine,
    engine: impl Issuing,
    facts: &RequestFacts<'_>,
    decision: &Decision,
    prefill: &Lease,
    now_micros: u64,
) -> Option<Lease> {
    let decode = decode_side(facts, decision, prefill)?;
    if lease_events::stages_hear(decision, Side::Decode) {
        let issued = Lease {
            issued_micros: now_micros,
            ..decode
        };
        if let Some(target) = lease_events::decode_target(decision) {
            counts.decode_issued(&issued, &target, || true);
        }
        engine.decision_issued(&issued, decision);
    }
    Some(decode)
}

/// Use this call's prompt sizes. Its text may differ from the first decision's.
fn decode_side(facts: &RequestFacts<'_>, decision: &Decision, prefill: &Lease) -> Option<Lease> {
    let first = decision.pick()?.targets.first()?;
    Some(Lease {
        tokens: facts.prompt_tokens,
        chars: facts.prompt_chars,
        bytes: facts.prompt_bytes,
        ..lease_events::decode_as_issued(prefill, first, decode_session(facts))?
    })
}

/// As in [`issue_caught`], a stage panic skips later listeners but preserves
/// the send count, pick and guard obligations. Rebuild the lease in that case.
fn issue_decode_caught(
    own: Loaded<'_, '_>,
    engine: impl Issuing,
    facts: &RequestFacts<'_>,
    decision: &Decision,
    prefill: &Lease,
) -> Option<Lease> {
    let (counts, now) = (own.document.spec.engine(), facts.now_micros);
    let told = own.word_caught(|| issue_decode(counts, engine, facts, decision, prefill, now));
    told.unwrap_or_else(|| decode_side(facts, decision, prefill))
}

/// Notify only the issuing generation's stages. Use this path for all decode
/// issues if an admission keeps bookings. For a current lease, end the decode
/// booking if send counts take it at issue. A side hidden from its profile by
/// a session rule stays booked until send. With token limits, also record the
/// current generation's issue for settlement.
#[cold]
#[inline(never)]
fn issue_decode_apart(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    decision: &Decision,
    first: &Decision,
    lease: &Lease,
) -> Option<Lease> {
    let document = own.document;
    if lease.generation != document.spec.generation() {
        let stood = document.stood_at(lease.generation);
        return issue_decode_caught(own, stood, facts, decision, lease);
    }
    let engine = Apart(document.spec.engine());
    let issued = issue_decode_caught(own, engine, facts, decision, lease);
    if issued.is_some() {
        if document.settles {
            let kept = !lease_events::stages_hear(decision, Side::Decode);
            hold::decode_taken_charged(own, first, lease, kept);
        } else if lease_events::stages_hear(decision, Side::Decode) {
            hold::decode_taken(own, first, lease);
        } else {
            hold::decode_kept(own, first, lease);
        }
    }
    issued
}

/// Decide without taking an ID, issuing a lease or notifying stages of issue.
/// The caller handles admission before a first decision and before any hold.
/// For a later decode, pass the target the pair holds. If the request restricts
/// wires, supply compatible lists (see [`decide_with`]). Both use this call's `loads`.
///
/// `sends_to` tests whether the caller takes a target. See [`overlap::decide_by_columns`]
/// for which sides record the first accepted target. A later decode can add a send
/// without removing the first entry. Both sides share the model's record and bound.
/// `counted` names the worker's session count (see [`PairLists::decide_sides`]).
/// Lend `said` for the caller to count shadows via [`Loaded::count_sides`].
/// Without room no shadows run. For a later decode pass on any room supplied.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "a pair's decision as its host takes it, its maker's two words and its shadows' room"
)]
pub(super) fn decide<'p>(
    own: Loaded<'_, '_>,
    lists: &PairLists<'_>,
    request: &mut Request<'_>,
    target: Option<&Target>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    sends_to: impl Fn(&Target) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    said: Option<Room<'_, '_>>,
) -> Decision {
    // The host's maker supplied hashes and the caller may read the trace.
    let hashed = overlap::no_list;
    let held = (target, None);
    let mut decision = undecided();
    let room = &mut decision;
    decide_with(
        own, lists, request, held, loads, now, token_key, hashed, sends_to, counted, said, false,
        false, NoStep, room,
    );
    debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
    decision
}

#[inline(always)]
pub(super) fn unanswered() -> DecideOutcome {
    DecideOutcome {
        decision: undecided(),
        lease: None,
        decode_session: Session::NONE,
    }
}

/// For unleased first decisions, return an enforcing limit's refusal in
/// place of the decision. Pass `WireModes::NONE` if wires cannot cause a refusal.
/// See [`admitted::pair_unleased`] for charging and judging. No lease end
/// adjusts token charges. A `count-only` booking uses remaining room and ends
/// immediately. Entries that hold requests handle those holds separately.
/// Column sizing uses [`PairLists::decide_sizing_over`] instead.
/// A controller uses its own admission entry to keep charges for filing.
/// Its pair sides have no load limit that requires column sizing.
#[inline(always)]
pub(super) fn judge_first(
    own: Loaded<'_, '_>,
    lists: &PairLists<'_>,
    facts: &RequestFacts<'_>,
    wires: WireModes,
    first: bool,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Option<Decision> {
    let admits = matches!(
        own.document.pair_beside,
        PairBeside::Judges | PairBeside::Holds
    );
    if admits && first {
        return admitted::pair_unleased(own, facts, lists, wires, None, loads, now);
    }
    None
}

/// Reject disallowed wires on either list before the lists' decision.
/// No profile ran on such a refusal, so there is no shadow.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "a pair's decision as its entries ask it, its shadows' room, its trace's word, its controller's word and its own room"
)]
fn decide_with<'p, 'h>(
    own: Loaded<'_, '_>,
    lists: &PairLists<'_>,
    request: &mut Request<'_>,
    held: (Option<&Target>, Option<&HeldDecision<'_>>),
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    sends_to: impl Fn(&Target) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    said: Option<Room<'_, '_>>,
    unread: bool,
    passed: bool,
    stepped: impl PairStep,
    room: &mut Decision,
) {
    let sides = (own.members_of(lists.prefill), own.members_of(lists.decode));
    let wires = request.constraints.wire_modes;
    let dialed = sides.0.wires().union(sides.1.wires());
    if !wires.is_empty() && !wires.contains(dialed) {
        *room = single::declined(own, request, WIRES);
        return;
    }
    // Only token-block hashes can use a tree lent by the host.
    let (prefill, decode) = (sides.0.affinity(), sides.1.affinity());
    let kind = request.facts.hash_kind;
    if overlap::PoolAffinity::sides_may_walk(&own.document.spec, kind, prefill, decode) {
        lists.decide_sides::<true>(
            own, sides, loads, now, request, held, token_key, hashed, sends_to, counted, said,
            unread, passed, stepped, room,
        );
        return;
    }
    // A confirmed tree flag stays set, so requests that skipped hashing take the tree path.
    let hashed = overlap::no_list;
    lists.decide_sides::<false>(
        own, sides, loads, now, request, held, token_key, hashed, sends_to, counted, said, unread,
        passed, stepped, room,
    );
}

/// A decode reads its key and may claim at `at` (call time in microseconds).
/// Dispatch and release use the first lease's `issued_micros`. Tell the table
/// that date for the read and any current claim, so dispatch can be recorded
/// and a refused commit or dispatch elsewhere can withdraw the claim.
/// With `issued_micros` zero, events reach claims by worker without dating them.
/// Without a verdict, skip the table and key lookup. Use the issued decode
/// session, or [`decode_session`] from the request for an unleased call.
/// Only a claiming call asks for `first_claim`, the first decode's session and
/// claimed worker (`WorkerId(0)` for none). For different workers under the same
/// key the table can tie the claims to one lease so dispatch selects the final
/// worker. A fault after claiming but before dating leaves the claim at call
/// time, beyond the lease's reach, until dispatch there or the key goes idle.
#[inline]
pub(super) fn date_decode_claim(
    own: Loaded<'_, '_>,
    decision: &Decision,
    key: impl FnOnce() -> Session,
    at: u64,
    first_claim: impl FnOnce() -> (Session, WorkerId),
    issued_micros: u64,
) {
    let first = decision.pick().and_then(|pick| pick.targets.first());
    let Some(pair) = first.and_then(|first| first.pair) else {
        return;
    };
    // Every byte that names no verdict reads as none.
    let claimed = match pair.decode_verdict.on(pair.decode_id) {
        SessionVerdict::None => return,
        SessionVerdict::Claimed(claimed) => Some(claimed),
        _ => None,
    };
    let key = key();
    let first = claimed.map_or(WorkerId(0), |_| {
        let (first_key, first) = first_claim();
        if first_key == key {
            first
        } else {
            WorkerId(0)
        }
    });
    let engine = own.document.spec.engine();
    engine.told_under(key, claimed, at, issued_micros, first);
}

impl Loaded<'_, '_> {
    /// For an unleased decision, count shadows once after successfully filing
    /// the pick's leases, or after a shed. Skip this call if filing fails.
    /// Count prefill before decode. With `again`, count the later decode separately.
    /// A side without a result contributes nothing.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's deciding thread calls it")
    )]
    #[inline]
    pub(crate) fn count_sides(self, said: SidesSaid, again: bool) {
        count_sides(self, &said, again);
    }
}

#[inline]
fn claimed_decode(decision: &Decision) -> WorkerId {
    decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .and_then(|first| first.pair)
        .filter(|pair| pair.decode_verdict == DecodeVerdict::CLAIMED)
        .map_or(WorkerId(0), |pair| pair.decode_id)
}

/// First decision with issue. Use the request's snapshot for this call or
/// the latest available from the engine's task. Initialize `answer` with
/// [`unanswered`] so [`issued`] can read the decision in place and add the lease.
/// See [`decide`] for `sends_to` and `counted`, and [`PairLists::decide_sides`]
/// for `unread`.
///
/// `late` tells admission whether this is the first ask, supplies any returned
/// ticket and indicates whether the controller passed the request. See
/// [`judged_first`] for admission. Only shadow runs ask for `lends`.
/// Use [`decided_again`] for a later decode.
#[expect(
    clippy::too_many_arguments,
    reason = "a pair's decision as its host takes it, its maker's three words, its trace's word, its call's request and its answer's room"
)]
pub(super) fn decided<'p, 'h>(
    own: Loaded<'_, '_>,
    lists: &PairLists<'_>,
    request: &mut Request<'_>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    sends_to: impl Fn(&Target) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    lends: Lends<'_>,
    unread: bool,
    late: Option<&Made<'_, '_>>,
    answer: &mut DecideOutcome,
) {
    let shadowed = match own.document.pair_beside {
        PairBeside::Nothing => false,
        PairBeside::Shadows => true,
        PairBeside::Judges | PairBeside::Holds => {
            match judged_first(own, lists, request, loads, now, late, answer) {
                Road::On => own.document.any_shadow,
                Road::Refused => return,
                Road::Settling(word) => {
                    decided_settling(
                        own, lists, request, loads, now, token_key, hashed, sends_to, counted,
                        lends, unread, late, word, answer,
                    );
                    return;
                }
                Road::Sizing(sized, kept) => {
                    decided_sizing(
                        own, lists, request, sized, loads, now, token_key, hashed, sends_to,
                        counted, lends, unread, late, kept, answer,
                    );
                    return;
                }
                Road::Holding => {
                    decided_holding(
                        own, lists, request, loads, now, token_key, hashed, sends_to, counted,
                        lends, unread, late, answer,
                    );
                    return;
                }
            }
        }
    };
    let passed = late.is_some_and(Made::passed);
    decided_beside(
        own, lists, request, None, loads, now, token_key, hashed, sends_to, counted, lends, unread,
        passed, shadowed, answer,
    );
}

enum Road<'m> {
    /// Continue with the ordinary decision.
    On,
    /// The answer already holds the refusal without a lease.
    Refused,
    /// Keep the token charge after issue (see [`decided_settling`]).
    Settling(Charged),
    /// Size inside the decision, carrying any token charge (see [`decided_sizing`]).
    Sizing(&'m Arc<LoadLimits>, Option<Charged>),
    /// An admission that keeps bookings may hold this band.
    Holding,
}

/// With admission enabled, wire refusals skip charging and judging. The judge
/// counts pairs whose admission keeps no booking. Preserve any token charge
/// even when sizing moves the load step into the decision. Keep this out of
/// line so the guarded pass can still inline for single requests.
#[cold]
#[inline(never)]
fn judged_first<'m>(
    own: Loaded<'_, '_>,
    lists: &PairLists<'m>,
    request: &Request<'_>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    late: Option<&Made<'_, '_>>,
    answer: &mut DecideOutcome,
) -> Road<'m> {
    let (facts, wires) = (&request.facts, request.constraints.wire_modes);
    let mut kept = None;
    let judged = if own.document.settles {
        match admitted::pair_keeping(own, facts, lists, wires, late, loads, now) {
            Ok((word, None)) if word.any() => return Road::Settling(word),
            Ok((word, inside)) => {
                kept = word.any().then_some(word);
                Ok(inside)
            }
            Err(refused) => Err(refused),
        }
    } else {
        admitted::pair(own, facts, lists, wires, late, loads, now)
    };
    let inside = match judged {
        Ok(inside) => inside,
        Err(refused) => {
            answer.decision = refused;
            issued(own, request, answer, None, now, false);
            return Road::Refused;
        }
    };
    if let Some(sized) = inside {
        return Road::Sizing(sized, kept);
    }
    if own.document.holds_band(facts.priority) {
        return Road::Holding;
    }
    Road::On
}

/// Pass the guard's first decision twice, first as issued and then as counted
/// by the host (see [`counted_as`]). Reuse the reference without a key override.
/// See [`issue_decode_apart`] for the booking's lifetime.
#[expect(
    clippy::too_many_arguments,
    reason = "a pair's decode call as its host takes it, its maker's three words and its trace's word"
)]
pub(super) fn decided_again<'p, 'h>(
    own: Loaded<'_, '_>,
    lists: &PairLists<'_>,
    request: &mut Request<'_>,
    held: (&HeldDecision<'_>, &HeldDecision<'_>),
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    sends_to: impl Fn(&Target) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    lends: Lends<'_>,
    unread: bool,
) -> DecideOutcome {
    let shadowed = own.document.any_shadow;
    let mut answer = unanswered();
    let (held, into) = (Some(held), &mut answer);
    decided_beside(
        own, lists, request, held, loads, now, token_key, hashed, sends_to, counted, lends, unread,
        false, shadowed, into,
    );
    answer
}

/// For a later decode, use the original target and issue against the original
/// decision, but adjust session counts using the second view from [`decided_again`].
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "a pair's decision as its host takes it, its maker's three words, its trace's word, its controller's word, its shadows' word and its answer's room"
)]
fn decided_beside<'p, 'h>(
    own: Loaded<'_, '_>,
    lists: &PairLists<'_>,
    request: &mut Request<'_>,
    held: Option<(&HeldDecision<'_>, &HeldDecision<'_>)>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    sends_to: impl Fn(&Target) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    lends: Lends<'_>,
    unread: bool,
    passed: bool,
    shadowed: bool,
    answer: &mut DecideOutcome,
) {
    let (held, lent) = held.unzip();
    let target = held.map(|held| held.target);
    let mut said: SidesSaid = [None; 2];
    let room = shadowed.then_some((&mut said, lends));
    let pair = (target, lent);
    let into = &mut answer.decision;
    decide_with(
        own, lists, request, pair, loads, now, token_key, hashed, sends_to, counted, room, unread,
        passed, NoStep, into,
    );
    if shadowed {
        count_sides(own, &said, held.is_some());
    }
    let keyed = !request.facts.session_key.is_none();
    let owed = request.constraints.decode_later || own.document.hears_leases_of_pair(keyed);
    issued(own, request, answer, held, now, owed);
}

/// If an admission that keeps bookings may hold this band, an enforcing hold
/// can return a ticket or refusal before the decision, without a lease.
/// Keep any booking under the issued lease. Without a lease, end it.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "a pair's decision as its host takes it, its maker's three words, its trace's word, its call's request and its answer's room"
)]
fn decided_holding<'p, 'h>(
    own: Loaded<'_, '_>,
    lists: &PairLists<'_>,
    request: &mut Request<'_>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    sends_to: impl Fn(&Target) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    lends: Lends<'_>,
    unread: bool,
    late: Option<&Made<'_, '_>>,
    answer: &mut DecideOutcome,
) {
    let sides = [own.members_of(lists.prefill), own.members_of(lists.decode)];
    let booking = match hold::pair(own, &request.facts, sides, late, None, loads, now) {
        Step::Go => None,
        Step::Answer(decision) => {
            answer.decision = decision;
            issued(own, request, answer, None, now, false);
            return;
        }
        Step::Booked(booked) => Some(booked),
    };
    let shadowed = own.document.any_shadow;
    let mut said: SidesSaid = [None; 2];
    let room = shadowed.then_some((&mut said, lends));
    // A distinct closure type keeps this decision separate so the common path can inline.
    let counted = move || counted();
    let first = (None, None);
    let into = &mut answer.decision;
    let passed = late.is_some_and(Made::passed);
    decide_with(
        own, lists, request, first, loads, now, token_key, hashed, sends_to, counted, room, unread,
        passed, NoStep, into,
    );
    if shadowed {
        count_sides(own, &said, false);
    }
    let keyed = !request.facts.session_key.is_none();
    let owed = request.constraints.decode_later || own.document.hears_leases_of_pair(keyed);
    issued(own, request, answer, None, now, owed);
    if let Some(booking) = booking {
        let later = request.constraints.decode_later;
        booking.keep_pair(own, later, answer);
    }
}

/// Size one request by [`hold::pair_estimate`] in [`PairStep`], without a second
/// walk. A lent tree may ask again. Reuse the answer to count only once.
/// If declined before the columns, take the step afterwards at the whole prompt.
/// A ticket or refusal from the step leaves no shadow count or sent prefix.
/// Keep any token charge on a pick as in [`decided_settling`].
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "a pair's decision as its host takes it, its load limits, its maker's three words, its trace's word, its call's request, the word of its charge and its answer's room"
)]
fn decided_sizing<'p, 'h>(
    own: Loaded<'_, '_>,
    lists: &PairLists<'_>,
    request: &mut Request<'_>,
    load_limits: &Arc<LoadLimits>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    sends_to: impl Fn(&Target) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    lends: Lends<'_>,
    unread: bool,
    late: Option<&Made<'_, '_>>,
    word: Option<Charged>,
    answer: &mut DecideOutcome,
) {
    let shadowed = own.document.any_shadow;
    let mut said: SidesSaid = [None; 2];
    let room = shadowed.then_some((&mut said, lends));
    let counted = move || counted();
    let mut taken = None;
    let stepped = StepBy(
        |facts: &RequestFacts<'_>, prefills: &[AffinityFacts], cx: &Constraints<'_>| {
            hold::once(&mut taken, || {
                let left = hold::pair_estimate(own, load_limits, facts, prefills, cx);
                hold::pair_step(own, load_limits, facts, late, now, left)
            })
        },
    );
    let first = (None, None);
    let into = &mut answer.decision;
    let passed = late.is_some_and(Made::passed);
    decide_with(
        own, lists, request, first, loads, now, token_key, hashed, sends_to, counted, room, unread,
        passed, stepped, into,
    );
    let facts = &request.facts;
    let step = taken.unwrap_or_else(|| {
        let whole = load_limits.left(facts.prompt_size(), 0);
        hold::pair_step(own, load_limits, facts, late, now, whole)
    });
    let booking = match step {
        Step::Answer(decision) => {
            answer.decision = decision;
            issued(own, request, answer, None, now, false);
            return;
        }
        Step::Go => None,
        Step::Booked(booked) => Some(booked),
    };
    if shadowed {
        count_sides(own, &said, false);
    }
    let later = request.constraints.decode_later;
    match word {
        None => {
            let keyed = !request.facts.session_key.is_none();
            let owed = later || own.document.hears_leases_of_pair(keyed);
            issued(own, request, answer, None, now, owed);
            if let Some(booking) = booking {
                booking.keep_pair(own, later, answer);
            }
        }
        Some(word) => {
            issued(own, request, answer, None, now, true);
            hold::keep_pair_charged(own, booking, later, answer, word);
        }
    }
}

/// The hold works as in [`decided_holding`]. A ticket or refusal here still
/// incurs the earlier charge. Lease every charged pick. Save its charge
/// alone or with the booking under one lock for settlement at decode end.
/// See [`hold::keep_pair_charged`] if a deferred decode never goes.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "a pair's decision as its host takes it, its maker's three words, its trace's word, its call's request, the word of its charge and its answer's room"
)]
fn decided_settling<'p, 'h>(
    own: Loaded<'_, '_>,
    lists: &PairLists<'_>,
    request: &mut Request<'_>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    sends_to: impl Fn(&Target) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    lends: Lends<'_>,
    unread: bool,
    late: Option<&Made<'_, '_>>,
    word: Charged,
    answer: &mut DecideOutcome,
) {
    let sides = [own.members_of(lists.prefill), own.members_of(lists.decode)];
    let booking = match hold::pair(own, &request.facts, sides, late, None, loads, now) {
        Step::Go => None,
        Step::Answer(decision) => {
            answer.decision = decision;
            issued(own, request, answer, None, now, false);
            return;
        }
        Step::Booked(booked) => Some(booked),
    };
    let shadowed = own.document.any_shadow;
    let mut said: SidesSaid = [None; 2];
    let room = shadowed.then_some((&mut said, lends));
    let counted = move || counted();
    let first = (None, None);
    let into = &mut answer.decision;
    let passed = late.is_some_and(Made::passed);
    decide_with(
        own, lists, request, first, loads, now, token_key, hashed, sends_to, counted, room, unread,
        passed, NoStep, into,
    );
    if shadowed {
        count_sides(own, &said, false);
    }
    issued(own, request, answer, None, now, true);
    let later = request.constraints.decode_later;
    hold::keep_pair_charged(own, booking, later, answer, word);
}

/// Issue the pick in place. Callers count shadows by side first to avoid copying
/// the outcome. Issue catches stage panics, so either order preserves the counts.
/// Set `owed` on a first pick for deferred decode, encode, a token charge or a spec
/// that takes lease events. A session table alone needs a request key. Check the key
/// to avoid copying the decision to read both verdicts. Without `owed`, a first pick
/// takes no ID, sends no issue notice and leaves no lease obligation. No pair means no issue.
///
/// A later decode uses the held lease (see [`issue_decode_caught`] and
/// [`issue_decode_apart`]). Dispatch is due as for a single request.
/// Only the pick records who placed the prefill. Copy that from the first
/// pick after decode issue. At issue, stages still see the engine's default
/// attribution to stages for a prefill this call did not place.
#[inline(always)]
pub(super) fn issued(
    own: Loaded<'_, '_>,
    request: &Request<'_>,
    outcome: &mut DecideOutcome,
    held: Option<&HeldDecision<'_>>,
    now: Instant,
    owed: bool,
) {
    let (facts, later) = (&request.facts, request.constraints.decode_later);
    let decision = &outcome.decision;
    debug_assert!(written(decision), "{UNWRITTEN_ROOM}");
    let issued = match held {
        None => decision.pick().filter(|_| owed).and_then(|_| {
            let id = LeaseId(own.leases.0.fetch_add(1, Ordering::Relaxed) + 1);
            issue_caught(own, facts, decision, id, later)
        }),
        Some(held) => {
            let document = own.document;
            let issued = if held.lease.generation == document.tells_in_line() {
                issue_decode_caught(own, document.spec.engine(), facts, decision, held.lease)
            } else {
                issue_decode_apart(own, facts, decision, held.decision, held.lease)
            };
            issued.map(|decode| (decode, decode.session))
        }
    };
    outcome.lease = issued.map(|(lease, _)| Leased {
        lease,
        due: now + DISPATCH_TTL,
    });
    outcome.decode_session = issued.map_or(Session::NONE, |(_, session)| session);
    let first = held.and_then(|held| held.decision.pick());
    if let (Decision::Pick(pick), Some(first)) = (&mut outcome.decision, first) {
        pick.targets.placed_as(&first.targets);
    }
    // Reuse the key from issue when dating the claim.
    if let Some(held) = held {
        let (key, at) = (outcome.decode_session, facts.now_micros);
        date_decode_claim(
            own,
            &outcome.decision,
            || key,
            at,
            || (held.decode.session, claimed_decode(held.decision)),
            held.lease.issued_micros,
        );
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/in_process/pair/tests/mod.rs"]
mod tests;
