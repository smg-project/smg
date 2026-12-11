//! A pair's decision and the decode asked again, over two lists of records
//! written for one decision.
//!
//! The engine of a gateway's own process keeps no file of leases. A pair's
//! note is what the request's guard holds ([`HeldDecision`]): the pick, the
//! prefill side's lease as issued, the target its host took and what each
//! side still owes. The functions here make a pair's two decisions over
//! the records of its host's two lists, and tell the document's stages each
//! word of a pair's lease, a side at a time.
//!
//! **The lists.** A host lends its two lists for one decision
//! ([`PairLists`]): each list with its cell, the pair class of every
//! worker, and its own reads of its admission. The engine asks each side's
//! cell for its own value of the list, once a decision. A pair's first
//! decision writes one record for each worker of the prefill list and of
//! the decode list, each in its list's order, as the workers stand at that
//! call ([`PoolRecords::write_kept`](crate::engine::records::PoolRecords::write_kept)).
//! The records stand in the thread's buffers for its next decision over
//! the same list: one that reads its workers writes over them, and one
//! whose records rest behind another that rested copies none again.
//! A pair each side of which is asked by its draw writes the records of
//! the workers its draws ask about alone.
//! The decode decided again writes the decodes' records and, of the
//! prefills', the held prefill's alone where its list names its place
//! ([`PoolRecords::read`](crate::engine::records::PoolRecords::read)): it
//! reads no other prefill's worker. It is handed the decode its pair's
//! first decision named: a decode profile that keeps its pick answers that
//! decode while its filters keep it
//! ([`Engine::decide_decode`](crate::engine::framework::Engine::decide_decode)).
//!
//! **The records.** [`stamp`] writes on them what a pair reads beside a
//! single: each record's pair class, and its side's admission bit as the
//! host reads it at that instant ([`PairAdmission`]). The stock pair
//! document filters by both bits (`has-capacity`, `has-room`).
//!
//! **A hard demand** ([`Demands`]). A pair's request that states one is
//! held to it a side at a time: each side to the places of its list whose
//! worker meets the demand as that side's role is held to it
//! ([`Demands::held_by`]), among the places its host states for the side,
//! by a single request's own rule ([`single::held_in`]). A side the demand
//! leaves nobody sheds the pair with no endpoint, under the stage of the
//! demand that took that side's last worker, the prefills' first. The
//! decode asked again judges its decodes alone. An encode request's pair
//! is held by this rule too ([`PairLists::sides_meeting`]), and its
//! encoders by the engine's encode pass ([`super::encode`]).
//!
//! **A binding's labels.** A pair whose binding lists `labels`
//! is held to them a side at a time, ahead of its demand:
//! each side to the places of its list whose worker carries every label,
//! among the places its host states for the side ([`Beside::carrying`]).
//! The places are the list's own cut, made once a list. A side the labels
//! leave nobody sheds the pair with no endpoint under the engine's own
//! name for them ([`BINDING_LABELS`]), ahead of a demand's shed of either
//! side. The decode asked again holds its decodes alone. A decode the
//! request names by a number is counted among the places its host states,
//! whatever their labels, and taken where its worker carries them
//! ([`held_to_labels`]). Those places go to the decision's scratch, for
//! the engine's count ([`Scratch::count_among`]).
//!
//! **The words.** A side is told its issue once: with the prefill's
//! ([`issue_caught`]), or, where its decode is sent later, at the decode
//! call ([`issue_decode`]) or at the dispatch that sends the decode with no
//! call ([`lease_events::pair`]). A decode call whose placement can send to
//! none of its decodes gives the side up by name, and the next call, or the
//! dispatch of the first decode, issues it again
//! ([`Placement::decode_again`](crate::tracking::Placement::decode_again)).
//! A side's dispatch and its end are told under that
//! side's lease. It names the worker the side booked at its issue until
//! the side's dispatch, and the worker it went to from there. A side its
//! sessions rule placed alone and keeps from the profile is told to no
//! stage ahead of its end, each side by its own word
//! ([`lease_events::stages_hear`]). The decode asked again that names the
//! decode its pair holds keeps that pair's word of the side: the decision
//! that put the request there stands
//! ([`Targets::decode_placed_as`](crate::engine::decision::Targets::decode_placed_as)).
//!
//! **The answer.** The engine asks through [`decided`], for a pair's first
//! decision and for its decode asked again: the decision ([`decide`]), with
//! the lease a pick issued.
//!
//! No function here waits for a lock. A decision's records are written into
//! buffers of the calling thread, so it allocates nothing once they have
//! grown to the lists. The one exception stands under a snapshot of load
//! reports: one decision converts a list's reports, at most once a
//! published snapshot a list. It allocates the converted rows, under the
//! list's claim, which is tried and never waited for
//! ([`PoolRecords::write`](crate::engine::records::PoolRecords::write)). A
//! stage takes what it takes of its own state, where it scores a record by
//! its report and where it hears a word. So does a request's maker, where
//! a side's shadow asks it for a place of its own inside the decision
//! ([`RequestMaker::shadow_ring`](crate::engine::RequestMaker::shadow_ring)):
//! the stock maker keeps eight places of a list in the list itself and a
//! longer list on the heap.
//!
//! **Who holds the prompt.** A side whose phase reads affinity is handed
//! its own list's column for the decision: what each worker of the side
//! holds of the request, by the host's index of cache events and by the
//! record of sent prefixes, read at the side's phase. The record is read
//! by the side's own profile's word of it: for every worker where that
//! profile reads sent prefixes alone. Behind a pick its profile is told
//! of, each side's record keeps where the prompt went. One function reads
//! the two columns and writes the two records around the decision
//! ([`overlap::decide_by_columns`]). A pair's first pick
//! states what its prefill holds of the request, by the prefills' column
//! ([`overlap::state`]): a host observes its cache series from it. Nothing
//! is stated of the decode. The decode asked again
//! reads the decodes' column alone. The two sides write into the model's
//! one record under its one bound: a pair's request spends a placement a
//! block for each side, where a single's spends one.
//!
//! **Named signals.** Under a document a stage of which reads a named
//! signal, a side whose profile reads one is lent its own list's signal
//! cells, of the snapshot the decision holds ([`signals::sides`]). They are
//! made by the conversion above. A decision that was not the one to
//! convert writes its own into a buffer of the calling thread, and where
//! both sides do, the second side's are allocated.
//!
//! **A side's shadow.** A pair's binding may name a shadow profile a side.
//! A pair's first decision made through the entry that issues its lease
//! ([`decided`]) decides each such side once more by that profile
//! ([`side_shadows`]), inside the calling thread's buffers and behind the
//! live decision, which it changes nothing of. The decode decided again
//! through that entry decides its decode side once more
//! ([`later_shadow`](side_shadows)). What each said is counted by its side, a decode
//! decided again apart, ahead of the issue
//! ([`InProcess::shadow_counts`]). A document that names no shadow pays
//! the test of that word at the entry, the hand-on of what the request
//! lends a side's shadow, and one test of the room in the decision, and
//! no call. An encode request's first decision made through the entry
//! that issues its lease asks each such side too, right behind its pass
//! and under the constraints its pair's decision read
//! ([`sides_under`], [`super::encode::decided`]), and counts each under
//! its side. Its decode decided again comes through this entry: its
//! decode side is asked as a pair's is and counted under
//! [`ShadowSide::DecodeAgain`](crate::engine::explain::shadow::ShadowSide::DecodeAgain).
//! The decision alone ([`decide`]) asks a pair's sides where its caller
//! lends room for their words: the entry that issues no lease lends it at
//! a pair's first decision, for a host that files the pair's leases
//! itself and counts each word behind that filing
//! ([`Loaded::count_sides`]).
//! No other entry asks a side's shadow: not the lists' own decision of an
//! encode request, nor one made with no lease.

use std::{
    cell::{Cell, RefCell},
    fmt,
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
// What a decision's room holds ahead of its decision is the engine's own
// value: a pair's decision is written into a room that its caller lends
// ([`PairLists::decide_sides`]), and the engine's pair entry writes it.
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
            Engine, FollowsBy, Issuing, PairPools, Scratch, ShedOver, UNWRITTEN_ROOM,
        },
        in_process::lists::LentList,
        lease_events,
        prompt_hashes::PromptHashes,
        records::{vetoes, with_shadow::Lends, HeldCells, KeptRows, Live, PoolRecords},
        sticky_sessions::{DecodeVerdict, SessionVerdict},
        view::{
            AffinityFacts, Candidate, Constraints, Identity, Phase, PoolFacts, RefusedPlaces,
            RequestFacts, Role, Session, SessionCountedUnder, WireModes, WorkerId,
        },
        TokenKey,
    },
    stages::Lifecycle,
    tracking::lease::{Lease, LeaseId, LeaseKind, Side, DISPATCH_TTL},
};

mod partners;
mod side_shadows;

/// The filter a pair's shed names where the admission limit alone holds
/// back a prefill with an open partner, or the one prefill the pair's
/// default took.
const HAS_CAPACITY: &str = "has-capacity";

/// Whether `decision` sheds a pair at the prefill admission limit: the
/// capacity bit its host stated ([`PairAdmission::has_capacity`]) alone
/// left the prefills with an open partner nobody, or the one prefill the
/// pair's default took by load is at its limit. Such a request is not
/// refused. Its host makes it wait for a prefill's room and decides it
/// again.
#[must_use]
pub fn prefills_full(decision: &Decision) -> bool {
    matches!(decision, Decision::Shed(shed) if shed.emptied_by == HAS_CAPACITY)
}

/// What the host of a pair reads of its own admission at a decision's
/// instant, a worker at a time. Each answer is a live read of the host's
/// own gate: a decision asks a place once at most, and nothing of an
/// answer is kept past it.
pub trait PairAdmission: fmt::Debug {
    /// Whether the prefill at place `prefill` of the prefill list can take
    /// one more request by the host's prefill limit.
    fn has_capacity(&self, prefill: usize) -> bool;

    /// Whether the decode at place `decode` of the decode list has a room
    /// for this request: one that nothing waiting at its gate is in line
    /// for, or the room the request holds there already.
    fn has_room(&self, decode: usize) -> bool;

    /// The sides the host answers whole at this instant: whether every
    /// prefill of the prefill list has capacity, and whether every decode
    /// of the decode list has a room. A decision that reads its lists
    /// whole asks it once, and asks no place of a side it says is open:
    /// each row of that side reads as [`Self::has_capacity`] or
    /// [`Self::has_room`] would answer it, with no call a row. A host that
    /// keeps no gate on a side says so here. The provided body says
    /// neither side, and every place is asked.
    fn open_sides(&self) -> (bool, bool) {
        (false, false)
    }

    /// Each list's places the host holds refused, where it keeps them: a
    /// pick of two draws among the others. The host flips a place where its
    /// counter crosses the limit, then reads the counter again; a host that
    /// answers [`Self::open_sides`] from a count of zero owns that lag.
    fn refused_places(&self) -> (Option<&RefusedPlaces>, Option<&RefusedPlaces>) {
        (None, None)
    }
}

/// What a pair's host answered of the places one decision's draws asked
/// it about: a prefill's capacity bit and a decode's room bit, each with
/// its place. A pair decided by each side's draw asks its host of a place
/// where the draw writes that place's record, once a place, and of no
/// other place: a place its draws name no record of costs it nothing.
/// Where the draws give up, the whole pass that follows stamps those
/// places' rows from these answers and asks the host of every other
/// place ([`Self::stamp`]).
#[derive(Debug, Default)]
pub(super) struct GatesRead {
    prefills: Vec<(u32, bool)>,
    decodes: Vec<(u32, bool)>,
}

/// The mask of the stream a pair's whole pass draws from behind a draw of
/// the pair that its host's admission refused: the request's seed under
/// it. The refused draw read the seed's own stream, and a whole pass that
/// read the same values again would pick by the place that draw named:
/// with several places refused, the places the host admits would not be
/// picked alike. The mask is that pass's alone: the decision's trace keeps
/// the request's seed. No other site derives that stream.
/// [`Draw`](crate::Draw) lists every stream a decision opens.
const REFUSED_DRAW_STREAM: u64 = 0x6a09_e667_f3bc_c908;

impl GatesRead {
    /// Whether the decision asked its host of a place.
    fn asked(&self) -> bool {
        !(self.prefills.is_empty() && self.decodes.is_empty())
    }

    /// Whether the host refused a place the decision asked it of.
    fn refused(&self) -> bool {
        let refused = |asked: &[(u32, bool)]| asked.iter().any(|&(_, has)| !has);
        refused(&self.prefills) || refused(&self.decodes)
    }

    /// What the host answered of the place `at`, where the decision asked
    /// it of that place already. A draw asks of a handful of places a
    /// side, so the answers are read one behind the other.
    fn answered(asked: &[(u32, bool)], at: u32) -> Option<bool> {
        let answer = asked.iter().find(|(place, _)| *place == at);
        answer.map(|&(_, has)| has)
    }

    /// The host's answer of the place `at`, asked once a decision: `ask`
    /// runs where `asked` keeps no answer of the place, and its answer is
    /// kept there. A draw that lands on one place twice asks once.
    fn once(asked: &mut Vec<(u32, bool)>, at: u32, ask: impl FnOnce() -> bool) -> bool {
        if let Some(has) = Self::answered(asked, at) {
            return has;
        }
        let has = ask();
        asked.push((at, has));
        has
    }

    /// [`stamp`] with the answers kept here: a record takes the answer its
    /// place was given, and `admission` is asked of every other place.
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

/// A pair's two lists as their host lends them for one decision: each list
/// with its cell, the pair class of every worker of the two, and the
/// host's reads of its own admission. A decision names a prefill by
/// its place in the prefill list and a decode by its place in the decode
/// list, so the host finds both workers with no lookup by id.
///
/// A host that holds the request to a part of a pool states the places of
/// that side's list it may take ([`Self::prefill_places`],
/// [`Self::decode_places`]). The lists stay the pools' own, with their
/// records and their pair classes: nothing is made for a part of a list.
///
/// A host whose worker objects do not carry its own standing vetoes states
/// them beside each list too, by place ([`Self::prefill_stalled`],
/// [`Self::prefill_held`], [`Self::decode_stalled`],
/// [`Self::decode_held`]): a place of one list says nothing of the other.
/// A side whose profile shows its rows to a plugin, or whose shadow
/// profile does, reads them in the rows written for the decision.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct PairLists<'a> {
    /// The prefills.
    pub prefill: LentList<'a>,
    /// The decodes.
    pub decode: LentList<'a>,
    /// The pair class of each worker by its place in its list, and the
    /// table of the classes that pair.
    pub classes: &'a PartnerClasses,
    /// The host's reads of its prefill limit and of its decode rooms.
    pub admission: &'a dyn PairAdmission,
    /// The places of the prefill list the request may take, ascending,
    /// each once; `None` for every place. The request's own fact and no
    /// veto of a worker: the prefill side's set opens with them under any
    /// document ([`Constraints::places`]). Places are judged as stated,
    /// with no fallback to the list whole: a shed is made over the
    /// workers at them. A host that wants the gateway's own selection's
    /// filter, with its fallback, states it as the route's rule.
    pub prefill_places: Option<&'a [u32]>,
    /// The places of the decode list the request may take, stated and
    /// judged as the prefills' are. The two stand apart: a host may hold
    /// one side alone.
    /// The decode asked again behind a held prefill is held to them too,
    /// and its held prefill is found wherever it stands in its list.
    pub decode_places: Option<&'a [u32]>,
    /// The places of the prefill list a standing veto of the host masks,
    /// ascending, each once; empty for none ([`Constraints::stalled`]). The
    /// prefill side reads them as a single request's list reads its own.
    pub prefill_stalled: &'a [u32],
    /// The places of [`Self::prefill_stalled`] a hold of the host stands
    /// on, which no rule lifts ([`Constraints::held`]).
    pub prefill_held: &'a [u32],
    /// The places of the decode list a standing veto of the host masks,
    /// stated as the prefills' are. The decode asked again behind a held
    /// prefill reads them too, and its held prefill is found whatever
    /// masks it by then.
    pub decode_stalled: &'a [u32],
    /// The places of [`Self::decode_stalled`] a hold of the host stands on.
    pub decode_held: &'a [u32],
}

impl<'a> PairLists<'a> {
    /// A pair's two lists, their pair classes and the host's reads of its
    /// admission, with every place of each list open and none masked: the
    /// places are `None`, the stalled and the held are empty. A host that
    /// holds a side to a part of its list or masks a place assigns it. It
    /// checks nothing. Code outside this crate starts here: the record gains
    /// fields, so no literal of it builds there.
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

/// What keeps a pair from its records' decision ahead of it, a side at a
/// time ([`Beside::unmet`]). The kinds answer in this order, whichever
/// side states one: the labels' road judges no demand of the prefills
/// where the decodes state an earlier kind ([`by_labels`]). Of two sides
/// that state one kind the prefills' answers ([`decide_records`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unmet {
    /// The pair's binding lists labels and the request names its decode by
    /// a number beside no places of its decodes: no decision here counts
    /// it ([`held_to_labels`]).
    Number,
    /// The labels of the pair's binding left the side nobody
    /// ([`Beside::carrying`]).
    Labels,
    /// The request's demand left the side nobody: the demand that took its
    /// last worker ([`Beside::meeting`]).
    Demand(UnmetDemand),
}

impl Unmet {
    /// The pair's answer where this kept `side` from its records. A side
    /// left nobody is shed with no endpoint, for that side, under the
    /// labels' name or the demand's stage. The number is declined under
    /// its own name for neither side, as the engine declines one that
    /// stands beside no places. Cold and out of line: a pair put to its
    /// records runs none of it.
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

/// What a host states of one side's list beside the list: the places the
/// request may take, and the places its standing vetoes mask and hold.
/// Where the request's binding lists labels, the places are those of them
/// whose worker carries every one ([`Self::carrying`]). Where the request
/// states a hard demand, the places are those of them whose worker meets
/// it ([`Self::meeting`]). A side either leaves nobody says which did
/// ([`Unmet`]). The places that the number of a labelled pair's decode
/// counts stand beside the two sides and in neither
/// ([`held_to_labels`]), less the ones the request's demand refuses
/// ([`counting`]): a side that kept them was two words longer under every
/// binding.
#[derive(Clone, Copy, Debug)]
struct Beside<'a> {
    places: Option<&'a [u32]>,
    stalled: &'a [u32],
    held: &'a [u32],
    unmet: Option<Unmet>,
}

impl<'a> Beside<'a> {
    /// Whether the side states nothing: the request's constraints are then
    /// the side's as they stand.
    const fn states_nothing(&self) -> bool {
        self.places.is_none() && self.stalled.is_empty() && self.held.is_empty()
    }

    /// The side held to the places of its list whose worker carries every
    /// label of `mask`, its binding's ([`Engine::hold_to_labels`]), among
    /// the places it states: the list's own cut, or its meet with those
    /// places, written into `kept`, a list the calling thread keeps for
    /// the side ([`PoolRecords::carrying_among`]). Where none of the
    /// workers the side may take carries them, the labels left it nobody
    /// ([`Unmet::Labels`]).
    ///
    /// Two sides are not the labels' to name, and stand as they were
    /// stated: one its host already holds to no place, and one over a list
    /// of no worker. Each reads what it reads under any binding.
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

    /// The side held to the places of its list whose worker meets
    /// `demands`, among the places it states, by a single request's own
    /// rule ([`single::held_in`]): they are written into `kept`, a list
    /// the calling thread keeps for the side. Where every worker the side
    /// may take meets the demands it stands as it was stated, and where
    /// none does it names the demand that took the last one. `demands` is
    /// the side's own part ([`Demands::held_by`]): where it states nothing
    /// no record is judged, as under a single request's rule. The side
    /// then stands as it was stated, and `kept` as it was. So it does
    /// where every worker of the list meets the demands, by the list's
    /// own entry ([`PoolRecords::all_meet`]): the entry is asked ahead of
    /// the constraints the walk reads, and none are stated for it. A side
    /// that already says what keeps it from its records keeps that word:
    /// the demand is judged among the workers its binding's labels left
    /// it.
    ///
    /// Out of line: its code stays off the path of a pair that states no
    /// demand. Its two tests laid into the pass made the pass's own loop
    /// an instruction a worker longer for such a pair, counted with
    /// Callgrind. The walk stands in a function of its own
    /// ([`Self::walked`]): a side whose list's entry meets the demands
    /// runs the two tests and none of it.
    #[inline(never)]
    fn meeting(self, records: &PoolRecords, demands: Demands, kept: &'a mut Vec<u32>) -> Self {
        if demands.is_none() || records.all_meet(demands) {
            return self;
        }
        self.walked(records, demands, kept)
    }

    /// [`Self::meeting`] behind the list's entry, for a side a worker of
    /// whose list may fail `demands`: the rule's walk
    /// ([`single::walked_in`]), over the constraints stated here for it.
    /// Out of line: its code stays off the path of every side that is
    /// not walked.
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

    /// The request's constraints with this side's places and mask.
    fn of(self, cx: &Constraints<'a>) -> Constraints<'a> {
        Constraints {
            places: self.places,
            stalled: self.stalled,
            held: self.held,
            ..*cx
        }
    }

    /// [`Self::of`] for a side that states nothing: the request's
    /// constraints with no place and no mask. A pair's side shadows read
    /// them where the pass stated no side's own
    /// ([`side_shadows::ask_sides`]).
    fn unstated(cx: &Constraints<'a>) -> Constraints<'a> {
        let nothing = Self {
            places: None,
            stalled: &[],
            held: &[],
            unmet: None,
        };
        nothing.of(cx)
    }

    /// The side as its decision of `phase` reads it over `rows`, the
    /// side's records written for that decision. Where the side's profile
    /// or its shadow's shows its rows to a plugin, the mask is written
    /// into them and the side states none ([`vetoes::written`]): a plugin
    /// is shown a record's own fields, and the engine declines such a
    /// profile over a mask beside its rows. A side under no veto pays one
    /// test.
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

/// The labels' road of a pair's decision: the two sides of a pair as the
/// labels of its request's own binding hold them ([`held_to_labels`]),
/// with the request's demand judged among the workers the labels left
/// ([`Beside::meeting`]), each side by what its role is held to. `mask` is
/// that binding's: the one the request takes, at a pair's first decision
/// and at its decode asked again, and the model's first pair binding where
/// none takes it. The pass finds it ahead of this road
/// ([`Engine::pair_labels_lent`]), and a request whose binding lists no
/// label does not come here: its sides stand as they are, and their demand
/// is the door's to judge.
///
/// `rooms` are the lists the calling thread keeps for each side's places:
/// what the labels left, the prefills' first and the decodes' behind it,
/// and what the demand left of those. The third list of the labels' is an
/// encode request's own, and a pair has no encoder: it keeps what the
/// demand leaves of the places a decode's number counts
/// ([`counting`]). With them comes the decision's scratch. `asks` says
/// whether the decision is the pair's first, and whether its request names
/// its decode by a number. The decode asked again holds and judges its
/// decodes alone.
///
/// Where the request names its decode by a number, the places that
/// number counts ([`held_to_labels`]) are stated to the decision's
/// scratch here ([`Scratch::count_among`]). Beside the sides comes the
/// word that they stand there, for the decision's constraints
/// ([`Constraints::counted`]). The door holds none of that code: a
/// labelled pair that names its decode by a number pays the copy.
///
/// The number's word and the labels' answer ahead of a demand's, whichever
/// side states them ([`Unmet`]), and the pair's decision reads the
/// prefills' word first ([`decide_records`]). So the prefills' demand is
/// judged where the decodes state neither: a pair whose decodes its
/// binding's labels left nobody and whose prefills its demand would leave
/// nobody is shed under the labels' name, for the decodes.
///
/// Cold and out of line: asked for a pair whose own binding lists a
/// label. A pair of a binding that lists none runs none of it, and neither
/// does a pair under a document that lists no label, whatever its request
/// states.
///
/// The two sides and the request's demand come by reference. The pass
/// keeps both where they stand for the road every other pair takes, and
/// handed over by value each was copied for this call: 19 instructions
/// a labelled pair's decision, counted with Callgrind.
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

/// The places a decode's number counts ([`held_to_labels`]) held to those
/// whose worker meets `demands`, the decode side's own part of the
/// request's. Under a binding that lists no label the number counts the
/// places the demand leaves, and under labels it counts them too. They
/// are written into `kept`, a list the calling thread keeps for the
/// count. Three counts stand as they were: one of no places, one whose
/// demand states nothing, and one whose places all meet the demand. So
/// does one none of whose places meets it: none of the side's own places
/// does then, and the side says so ([`Beside::meeting`]).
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

/// The two sides of a pair whose binding holds its workers to the labels of
/// `mask`, the prefills' and then the decodes', each held to the places of
/// its list whose worker carries them ([`Beside::carrying`]): `records`
/// and `kept` are each side's, in that order. `first` says the decision is
/// the pair's first. The decode decided again holds its decodes alone: the
/// held prefill ran already.
///
/// `numbered` says the request names its decode by a number
/// ([`Constraints::target_worker`]). The number counts the decodes its
/// host states, whatever their labels, as under a binding that lists
/// none. So those places come back beside the two sides, for the count
/// ([`Constraints::counted`]): the number reaches a decode among them, and
/// the pair takes it only where its worker carries the labels. The
/// request's demand cuts the count's places as it cuts the side's
/// ([`counting`]): the number passes over a decode the demand
/// refuses, under labels as under none. Everything else of the decision
/// reads the cut. The pair's default for a pool its vetoes refuse pairs
/// among it and reads no number: it hands no decode the labels leave out.
/// A number beside no places has no places to count among: the decode side
/// says so ([`Unmet::Number`]), and neither side is cut. That word answers
/// ahead of a demand, whose cut would state places that the labels never
/// held.
///
/// Asked for a pair whose binding lists a label, and for no other.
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
    /// The request's constraints as each side reads them: the prefills',
    /// then the decodes'. A side reads the places and the mask its host
    /// states beside its list and no other: a request that states places
    /// or a mask of its own is declined ahead of this ([`not_decided`]).
    /// An encode request's decision hands them to the engine, whose pass
    /// narrows each side's places to the workers it admits for the items.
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

    /// The lists with each side held to the places whose worker carries
    /// every label of `mask`, the mask of the request's binding, among the
    /// places its host states ([`held_to_labels`]): `records` and `kept`
    /// are each side's, the prefills' first. With them comes the side the
    /// labels left nobody, the prefills' first. `None` where either list
    /// holds no worker: one list alone is no pair, the labels name no side
    /// of it, and the answer is the pair's own over no candidate. An
    /// encode request's decision holds its pair's two lists here, so a
    /// side is held one way under a pair's decision and under its.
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
        // An encode request's door states the places its number counts
        // to the decision's scratch itself, the decodes its host lent:
        // nothing is counted beside its sides here.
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

    /// [`Self::sides_of`] for a request that states a hard demand: each
    /// side held to the places of its list whose worker meets `demands` as
    /// that side's role is held to it, among the places its host states
    /// ([`Beside::meeting`]). `kept` takes the places of each side that is
    /// judged, the prefills' first: a side whose part of the demand is
    /// empty leaves its list as it was. `Err` names the demand that left a
    /// side nobody, the prefills' first, and that side. An encode request's
    /// decision holds its pair's two lists here, so a side is held one way
    /// under a pair's decision and under its.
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
        // Each side was made here and judged by its demand alone: it
        // says a demand or nothing.
        match (prefills.unmet, decodes.unmet) {
            (Some(Unmet::Demand(unmet)), _) => Err((unmet, PairSide::Prefill)),
            (_, Some(Unmet::Demand(unmet))) => Err((unmet, PairSide::Decode)),
            _ => Ok([prefills.of(cx), decodes.of(cx)]),
        }
    }

    /// One decision for a pair at `now`, over records written for it from
    /// both lists' worker objects and from `loads`, the host's snapshot of
    /// its workers' reports, with each record's pair class and its side's
    /// admission bit as the host reads it at this call. With no `held`
    /// target it is the pair's first decision: the engine's pair entry.
    /// With one, the target the pair's guard holds, it is the decode
    /// decided again behind that target's prefill: the engine's decode
    /// entry over the prefill's partners, handed the decode the target
    /// names, which a profile that keeps its pick answers again.
    ///
    /// Under a binding that names a canary the pair's first decision asks
    /// the canary once, of that call's request, and writes the answer on
    /// the pair's target
    /// ([`DecodePlacing::under_canary`](crate::engine::DecodePlacing::under_canary)).
    /// The decode decided again follows what `held` says, whatever this
    /// call's request states: another key, tenant or header moves no pair.
    /// So `held` is the first decision's own target. One made again from
    /// ids (`Target::paired`, `Pair::of`) says no canary's bit and reads
    /// as a pair its canary left: a host that keeps ids alone asks by
    /// `Engine::decide_decode_held`.
    /// The document in force names the profile. A pair its canary took is
    /// decided by the canary's decode profile as that document names it,
    /// and by the binding's own where it names no canary. Every other pair
    /// is decided by the binding's own, also under a new document whose
    /// canary would take the request.
    ///
    /// `engine` decides it: under its document, on its clock, and over its
    /// own value of each list, which it asks of the list's cell.
    ///
    /// `request` is the pair's, as its host made it for the prefill phase.
    /// This call's instant is written into its facts: `now` on the engine's
    /// clock, the clock the records' sample instants stand on.
    ///
    /// A side whose profile reads a named signal reads each worker's value
    /// in `loads`, by the worker's place in that side's list: its stages
    /// find their list's signal cells in their facts
    /// ([`RequestFacts::signal_cells`]). The decode decided again reads
    /// the values of this call's snapshot. Cells on `request` are read by
    /// neither side, and under no snapshot every worker reads no value.
    ///
    /// A request that states a hard demand ([`Constraints::demands`]) is
    /// decided with each side held to the places of its list whose worker
    /// meets the demand as that side's role is held to it
    /// ([`Demands::held_by`]), among the places stated for the side here.
    /// The decode decided again judges its decodes alone. A side the
    /// demand leaves nobody sheds the pair with no endpoint under the
    /// stage of the demand that took that side's last worker, the
    /// prefills' first. A request that states places of its own beside a
    /// demand is declined under the places' name.
    ///
    /// Where the prefill side's filters leave its run nobody and a prefill
    /// with an open partner stands but for its admission limit, a first
    /// decision is shed under that limit's name, which reads as a request
    /// that waits ([`prefills_full`]). So is one whose pair's default takes
    /// a prefill at that limit, under a profile that lists it as a hard
    /// filter.
    ///
    /// The call writes the widest budget into the facts of a request that
    /// states none: a decision in process is unbounded
    /// ([`Request::facts`]), and a stage reads the number as the time left.
    ///
    /// Under a document that states a tenant's highest band (`tenants`)
    /// the call cuts the band in the request's facts to it, ahead of the
    /// admission's judge. A first decision whose band it lowers is counted.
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
        // The decision's room is this entry's own, which answers it as a
        // value.
        let mut decision = undecided();
        self.decide_over(engine, sides, loads, now, request, held, &mut decision);
        debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
        decision
    }

    /// [`Self::decide`] over the engine's values of the two lists, which
    /// its caller asked of their cells. The decision is written into
    /// `room`, which the caller lends.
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
        // A first decision of a pair that is sized by its prefills' column
        // is judged inside that decision, on a road of its own. Every other
        // pair pays one test of the document's word for it.
        if held.is_none() {
            let (facts, lists) = (&request.facts, [sides.0, sides.1]);
            if let Some(sized) = hold::pair_inside(engine, facts, lists, None, loads, now) {
                self.decide_sizing_over(engine, sides, loads, now, request, sized, room);
                return;
            }
        }
        // A first decision is judged here where its document turns an
        // admission on: the decision below holds no judge, and declines no
        // request for its wires. A pair that a limit of its admission
        // refuses is answered here, shed, and is decided no further.
        let (facts, first) = (&request.facts, held.is_none());
        let refused = judge_first(engine, self, facts, WireModes::NONE, first, loads, now);
        if let Some(refused) = refused {
            *room = refused;
            return;
        }
        let counted = SessionCountedUnder::default;
        // No maker names an entry in a tree here: no tree is asked for.
        // The caller is handed the decision and may read its trace. The
        // entry is handed the target its pair holds, which says whether
        // the pair is its canary's, and no first decision.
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
            NoStep,
            room,
        );
    }

    /// [`Self::decide_over`] for the first decision of a pair that takes
    /// its admission step inside its decision, under `load_limits`
    /// ([`hold::pair_inside`]). The pair is sized by its prefills' column,
    /// as the placing call sizes it ([`decided_sizing`]): the two entries
    /// count one pair alike. The limits charge it first, and the shed of a
    /// pair that a limit in `enforce` refuses is its answer.
    ///
    /// This entry issues no lease whose word would end a booking, and
    /// keeps none ([`admitted::unleased`]). Under `count-only` the step is
    /// taken once, at the pair's estimate ([`hold::once`]). What it books
    /// stands through the decision, as at the placing call, and ends
    /// behind it. A decision that is declined ahead of its columns takes
    /// the step behind it, at the whole prompt. Load limits under `enforce`
    /// take no step here.
    ///
    /// Out of line and cold, with a closure of its own: no other pair runs
    /// its copy of the decision.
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
        // Under `enforce` the step reads as taken from the start.
        let mut taken = load_limits.hold().enforce.then_some(Step::Go);
        let stepped = StepBy(
            |facts: &RequestFacts<'_>, prefills: &[AffinityFacts], cx: &Constraints<'_>| {
                hold::once(&mut taken, || {
                    let left = hold::pair_estimate(engine, load_limits, facts, prefills, cx);
                    hold::pair_step(engine, load_limits, facts, None, now, left)
                })
            },
        );
        // No tree is asked for, and the entry is handed no target: this
        // decision is a first one.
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
            stepped,
            room,
        );
        // A decision that reached no column was declined ahead of it, and
        // takes the step here. What the step booked ends at this drop.
        let (facts, whole) = (
            &request.facts,
            load_limits.left(request.facts.prompt_size(), 0),
        );
        let behind = || hold::pair_step(engine, load_limits, facts, None, now, whole);
        drop(taken.unwrap_or_else(behind));
    }

    /// [`Self::decide_over`], and where the request's caller sends it:
    /// `sends_to` says whether it sends to a target of the pick
    /// ([`RequestMaker::sends_to`]), and each side's record of sent
    /// prefixes is written for the first target it takes. `counted` says
    /// where a worker's object counts the requests of the request's
    /// session key ([`RequestMaker::session_counted_under`]): it is asked
    /// under a document that reads the count and under no other, and the
    /// entry above, which holds no maker, answers the key's own text.
    ///
    /// `said` is the room an entry lends for its sides' shadows. A
    /// decision lent one leaves there what its shadows said beside it,
    /// ahead of the records of sent prefixes, which keep the live pick: a
    /// first decision each side's, and the decode decided again its
    /// decode side's ([`ask_sides`]). The decision itself is made as one
    /// lent no room is. Its shadows are asked right behind it, where the
    /// decision stands, and only where the binding it ran under names a
    /// side's shadow: one read of the scratch says so
    /// ([`Scratch::sides_shadowed`]). So a pair whose binding names none
    /// pays that read and the test of its room, whatever another binding
    /// of the document names. A decision lent none asks no shadow and
    /// pays one test of its room.
    ///
    /// `hashed` answers the request's whole list of block hashes where its
    /// making left the list out: the road that asks for the trees asks it
    /// for a side that walks none after all ([`overlap::decide_in_trees`]),
    /// and the other road never does.
    ///
    /// A first decision's pick states what its prefill holds of the request
    /// ([`overlap::state`]), where the request's own profile reads who
    /// holds the prompt at the prefill phase. The decode decided again
    /// states nothing.
    ///
    /// `unread` says that nobody reads the best rows of the decision's
    /// trace: it is kept behind a placement, which hands out no trace,
    /// under a document that keeps no sample and none of whose stages
    /// takes the issue
    /// ([`InForce::reads_best_rows`](super::document::InForce::reads_best_rows)).
    /// The word is stated to the engine's scratch as a single request's
    /// is ([`Live::unread`]), for the prefill side's run: a pair's trace
    /// is that side's. The decode side's pick is joined under it and
    /// names no best row of its own under any document.
    ///
    /// The decode decided again is handed `held`, the target its pair
    /// holds, and `decided`, the pair's first decision where its caller
    /// holds one, a guard's call. The target says whether the pair is its
    /// canary's ([`Held`]), and a binding's canary is asked nothing again.
    /// The count of the request's key reads the decode session of
    /// `decided`: a call that reads another key than that decision read
    /// takes the request off no count of the key.
    ///
    /// The decision is written into `room`, which the caller lends, and
    /// each road here writes it once. Answered as a value, a pair's
    /// decision was copied out of the columns' road and twice out of the
    /// thread's buffers: 30 instructions a copy, counted with Callgrind.
    ///
    /// [`RequestMaker::sends_to`]: crate::engine::RequestMaker::sends_to
    /// [`RequestMaker::session_counted_under`]: crate::engine::RequestMaker::session_counted_under
    #[expect(
        clippy::too_many_arguments,
        reason = "a pair's decision over its two lists, where its caller sends it, its hashes where its making left them out, its shadows' room, its trace's word and its own room"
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
        mut stepped: impl PairStep,
        room: &mut Decision,
    ) {
        let (spec, clock) = (&engine.document.spec, &engine.clock);
        // The engine as a shadowed decision takes it, and what it keeps
        // beside its lists for the two columns: the name stands for the
        // document's engine inside the decision below.
        let loaded = engine;
        // The name each side's records read the count of the key's
        // requests under, on a worker's object: the one its side's session
        // is counted under, as the request's maker states it. One text
        // names both sides where the key's own text is the name, and a
        // session's number is each side's own. Named under a document that
        // reads the count and under no other, by the one function that
        // names an encode request's sides too.
        let mut names;
        let [prefill_key, decode_key] = if spec.engine().needs().session_in_flight {
            names = [[0; Session::TEXT_LEN]; 2];
            counted().sides(&request.facts, &mut names)
        } else {
            [None; 2]
        };
        // One value for both lists' records: this call's instant on the
        // clock and the host's snapshot, as the host holds it.
        let live = Live::of_front(spec.engine(), clock, now, loads, prefill_key).unread(unread);
        request.facts.now_micros = live.now_micros();
        request.facts.budget_micros = super::budget::shown(request.facts.budget_micros);
        let (facts, cx) = (&request.facts, &request.constraints);
        // A retry leaves every worker of the engines it tried, each list by
        // its own engines: where a list holds several workers of one
        // engine, the facts name them all, as a single request's do. A
        // first attempt runs nine instructions for it: the test of its
        // empty list, and behind its decision the test of a list to hand
        // back.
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
            // Whether nobody reads the best rows of this decision's trace.
            // The thread's scratch keeps the word of its last decision, so
            // every decision states its own.
            buffers.scratch.unread(live.is_unread());
            let [prefills, decodes] = &mut buffers.rows;
            let (workers, prefill_records) = (prefill.workers(), prefill.records(spec, clock));
            let (decode_workers, decode_records) = (decode.workers(), decode.records(spec, clock));
            // The rows are filled with no read of a worker object where
            // both lists are wholly available and the host states no veto
            // beside either. The decode asked again writes one prefill: it
            // takes the prefills' kept answer and asks no prefill. The
            // word is the binding's this decision runs under: the one its
            // request takes, at a first decision and at the decode asked
            // again.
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
            // The decodes' records read the key's count under their own
            // name, and are written at rest where the prefills' are.
            let mut decode_live = live.counted_under(decode_key);
            // Each side is asked by its draw where some binding's pair
            // draws (one byte of the engine, asked first), the decision is
            // the pair's first (a decode asked again is no draw's, and
            // leaves at that one test, ahead of the word), in this kind of
            // decision over lists of a pair's floor and of one partner
            // class a side, for a request with no session key, column,
            // named rows or number beside no places, and no draws over
            // the prefill list gave up behind its host within the last
            // tenth of a second (the records' word, one call, which asks
            // the engine's own first), the request
            // states nothing else beside its two lists and every row of
            // a side pairs with every row of the other.
            // A decision that does not rest under a document whose pairs
            // draw at rest alone, a pair under the floor and a request
            // with a session key ask nothing more: none pays the
            // question that would refuse it. A retry
            // names the workers it tried on any list, with ranks or
            // without, and is decided whole. The admission is asked
            // behind the word, which read the classes' own, and behind the
            // engine's own question and the lists': of each place a draw
            // names a record of, where that record is written, and of no
            // other place. A pair no draw is asked of pays none of it, and
            // a pair whose draws give up leaves for the whole pass, which
            // stamps the rows asked from the answers and asks the host of
            // every other place. The refusal is written on the prefill
            // list's records, and the list's pairs behind it are told no at
            // the word. A place no draw names is not asked: where the host
            // would refuse it, the pair is the draws' all the same.
            //
            // The whole pass behind a refused draw reads the request's
            // facts with a seed of its own (`apart`): by the seed as it
            // came, its picker would read the values the refused draw
            // read, and pick by the place that draw named. The trace
            // keeps the seed as it came (`came`), which is written back
            // behind that pass.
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
                // A row a draw writes takes its host's answer of its place,
                // asked there and once: the host is asked of the places the
                // draws name and of no other. Where the draws give up, the
                // whole pass below reads the answers kept here.
                let mut prefill_stamp = |row: &mut Candidate| {
                    let at = row.position as usize;
                    row.pair_class = classes.prefills().get(at).copied().unwrap_or(0);
                    let asks = || admission.has_capacity(at);
                    row.has_capacity = GatesRead::once(asked_prefills, row.position, asks);
                    row.has_capacity
                };
                let mut decode_stamp = |row: &mut Candidate| {
                    let at = row.position as usize;
                    row.pair_class = classes.decodes().get(at).copied().unwrap_or(0);
                    let asks = || admission.has_room(at);
                    row.has_room = GatesRead::once(asked_decodes, row.position, asks);
                    row.has_room
                };
                let (prefills_refused, decodes_refused) = admission.refused_places();
                let drawn = PoolRecords::decide_pair_drawn(
                    spec.engine(),
                    facts,
                    cx,
                    [
                        (
                            prefill_records,
                            (workers, &live, &mut prefill_stamp, prefills_refused),
                        ),
                        (
                            decode_records,
                            (
                                decode_workers,
                                &decode_live,
                                &mut decode_stamp,
                                decodes_refused,
                            ),
                        ),
                    ],
                    [prefills.taken(), decodes.taken()],
                    &mut buffers.scratch,
                    room,
                );
                if drawn {
                    // The draws wrote the pair's decision into the room: as
                    // their value it was copied there once more. A draw
                    // that gave up leaves the room to the pass below, which
                    // writes it on every road.
                    //
                    // Neither side's phase reads who holds the prompt here,
                    // by the test above: no column is read and no record
                    // of sent prefixes is written. Each column shows no
                    // row, as a side that reads none is shown.
                    buffers.columns.iter_mut().for_each(overlap::Column::rest);
                    return;
                }
                if buffers.gates.asked() {
                    read = Some(&buffers.gates);
                    // The host's admission was asked of a place ahead of
                    // the rows the whole pass now writes, and takes its own
                    // time.
                    // The decision rests on where both lists stand when
                    // asked again behind it: anywhere else every record
                    // is read from its worker object.
                    live = live.rested_where(live.rests(), |word| {
                        prefill_records.stands(workers, word)
                            && decode_records.stands(decode_workers, word)
                    });
                    decode_live = live.counted_under(decode_key);
                    if buffers.gates.refused() {
                        // The copy of the facts is this road's alone: a
                        // pair no drawn place of which is refused runs
                        // none of it.
                        apart = RequestFacts {
                            seed: facts.seed ^ REFUSED_DRAW_STREAM,
                            ..*facts
                        };
                        facts = &apart;
                    }
                }
            }
            // No call of the host stands between the word's read
            // ([`Live::rested_where`]) and this write of the rows: at rest
            // that stretch is the engine's own code, which no host's call
            // lengthens. A call that must stand there reads the word again
            // behind it, as the draw's admission does above and as an
            // encode request's does for its encoders
            // ([`Live::stands_still`]).
            //
            // The decode asked again reads one prefill, the held one.
            //
            // Each list is written into the buffer the thread keeps for
            // it: rows that stand there from the decision before are not
            // copied again ([`PoolRecords::write_kept`]). The held
            // prefill's one row and a decode's rows that are written over
            // below stand for no later decision.
            let (prefills, prefill_facts) = match held {
                Some(held) => held_prefill(prefill_records, workers, &live, held, prefills.taken()),
                None => prefill_records.write_kept(workers, &live, prefills),
            };
            let counted = held
                .filter(|_| cx.counted_on_decode)
                .and_then(|held| held.pair);
            let (decodes, decode_facts) = match counted {
                Some(_) => decode_records.write(decode_workers, &decode_live, decodes.taken()),
                None => decode_records.write_kept(decode_workers, &decode_live, decodes),
            };
            // A host that counts the request on its first decode
            // ([`Constraints::counted_on_decode`]) is answered over that
            // decode's record without the request. The decode is read at
            // its first place, and looked for where the list moved.
            if let Some(first) = counted {
                let is_first = |row: &Candidate| row.id == first.decode_id;
                let place = Some(first.decode_position as usize)
                    .filter(|&place| decodes.get(place).is_some_and(is_first))
                    .or_else(|| decodes.iter().position(is_first));
                if let Some(row) = place.and_then(|place| decodes.get_mut(place)) {
                    row.in_flight = row.in_flight.saturating_sub(1);
                    // The host's count of the request there is under its
                    // key too: a capped rule reads the key's other
                    // requests, as a first decision does. That key is the
                    // one the held decision states ([`counted_as`]): the
                    // one the pair's first decision read, or the one the
                    // holder of the host's guard says, which is the
                    // route's own where the first decision named none. A
                    // call that reads another, since its request takes
                    // another binding or a document came in force between
                    // the two, reads the count of a key the request was
                    // never counted under: nothing is taken off it.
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
            // One test of the document's word for the two things a pair is
            // asked ahead of its records' decision
            // ([`InForce::asks_ahead`](super::document::InForce::asks_ahead)).
            // Under a document a binding of which lists labels, a pair
            // whose model such a binding can take, by its list's own word
            // ([`PoolMembers::asks_ahead`]), has its own binding found
            // here, and takes the labels' road ([`by_labels`]) where that
            // binding lists a label: each side is held there to the workers
            // that carry the labels, and its demand is judged among them.
            // The binding found is lent to the decision behind, which so
            // runs no lookup of its own. Under a document a stage of which
            // reads a named signal, each side that reads one is lent its
            // list's cells for this call. A document that asks neither and
            // names no admission that is on leaves by the one test with
            // nothing made, and what follows is then a pair's path as it
            // stood under any document.
            let cut;
            let lending;
            let lent = if loaded.document.asks_ahead {
                // A document that asks a word ahead lists a label, reads a
                // named signal, or names an admission that is on. The
                // labels and the signal have each a word of the document's
                // own, tested here: under labels or an admission alone
                // neither list is asked for its signal cells
                // ([`InForce::signals`](super::document::InForce::signals)).
                let labelled = loaded.document.holds_labels;
                if labelled && prefill.asks_ahead(spec, facts.model, Phase::Prefill) {
                    // The request's own binding is found here, once, and
                    // stated for the decision behind
                    // ([`Engine::pair_labels_lent`]): its labels hold the
                    // sides, and the decision takes it by the thread's
                    // word in the place of a lookup of its own. A pair
                    // whose binding lists no label takes no road.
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
            // The word stands until the pair's decision has ended.
            let _lending = lending;
            let [prefill_signal_cells, decode_signal_cells] = match &lent {
                Some(lent) => lent
                    .each_ref()
                    .map(|side| side.as_ref().and_then(HeldCells::cells)),
                None => [None; 2],
            };
            // A hard demand the request states is judged here, a side at a
            // time, by what each side's role is held to. The records'
            // decision is handed the places and no demand. The decode
            // asked again judges no prefill: the held one ran already. A
            // request that names its decode by a number beside no places
            // has no demand judged: the engine declines it as it stands. A
            // pair of the labels' road comes with its demand judged, among
            // the workers its labels left. Neither road says a part
            // ([`PairPools::part`]): the decision asks its one question
            // among the workers a side keeps, which the gateway's own pair
            // selection judges too where one of the list is on the
            // request's wire.
            //
            // The labels' road stands beside the demand's own join, not in
            // it as a third way, and each way reads the stated sides where
            // it uses them. Joined as three ways, a side its demand's judge
            // wrote was copied once more. Read once ahead of the join, a
            // side that states no demand was. Each was 16 instructions a
            // pair, counted with Callgrind.
            let spent;
            let (cx, prefill_side, decode_side) = match cut {
                Some(([prefill_side, decode_side], counted)) => {
                    // The labels' road stated the places a decode's
                    // number counts to the decision's scratch, and the
                    // constraints say that they stand there
                    // ([`Constraints::counted`]).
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
                        // A number beside no places is the engine's to
                        // decline, as where the request states no demand
                        // ([`Constraints::target_worker`]). A demand's cut
                        // would state places that the decodes' host never
                        // lent, and the number would count them.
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
            // A side whose profile shows its rows, or whose shadow's does,
            // is handed its mask in them. The decode asked again reads no
            // mask of the prefills.
            let decode_side = decode_side.written(engine, facts.model, Phase::Decode, decodes);
            let prefill_side = match held {
                None => prefill_side.written(engine, facts.model, Phase::Prefill, prefills),
                Some(_) => prefill_side,
            };
            // Each side's constraints where a side states a place or a mask
            // of its own ([`Beside::of`]), and none where the request's
            // stand for both as they are. They are stated here once, ahead
            // of the decision. The decision reads them, and its sides'
            // shadows read them again behind it, by reference. Stated
            // behind the decision out of the two sides, they had every
            // pair keep both sides whole through its decision, fourteen
            // words, for shadows that few pairs ask. A first decision
            // states both sides' where either states something. The decode
            // asked again states the decodes' alone: the held prefill ran
            // already, and its set is read by nobody.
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
            // What keeps each side from its records.
            let unmet = [prefill_side.unmet, decode_side.unmet];
            // What the pair's pools hold beside the two columns of who
            // holds the prompt and the classes' two tables. The decision
            // states its pools over it, and its sides' shadows state theirs
            // again behind it. Each reads the classes' tables where it
            // states them: read here once, the tables were kept through
            // the decision for the shadows, eight words a pair.
            let lists = PairPools {
                prefills,
                decodes,
                prefill_signal_cells,
                decode_signal_cells,
                ..PairPools::default()
            };
            // The decision over the two columns of who holds the prompt, on
            // the scratch its road hands it. Each arm is the decision's own
            // call and nothing behind it: the room an entry lends for the
            // sides' shadows is not asked for here. A pair's first decision
            // is written into the decision's own room by the engine's
            // entry. A decode asked again answers a value, which is
            // written there here.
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
                        // The admission's step of a pair that is sized by
                        // its prefills' column stands here, ahead of every
                        // stage ([`PairStep`]). A step that answers is the
                        // decision.
                        if let Some(answer) = stepped.take(facts, prefill_column, sides[0]) {
                            *room = answer;
                            return;
                        }
                        let (sides, pool) = ((cx, sides), &prefill_facts);
                        decide_records(engine, facts, sides, unmet, pool, pools, scratch, room);
                        // The trace keeps the request's seed, from which
                        // the whole decision replays: the pass behind a
                        // refused draw decided under that seed masked.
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
            // What a pair turns in its pick where the pick stands, ahead of
            // the records' writes. Handed beside the decision: turned inside
            // the closure that makes it, the decision was copied once more
            // on its way out, for every pair the whole pass decides.
            let mut said = said;
            let turned = |scratch: &mut Scratch,
                          decision: &mut Decision,
                          prefill_column: &[AffinityFacts],
                          decode_column: &[AffinityFacts]| {
                // An entry that lends room for them is left what each
                // side's shadow said beside the pair, and beside a decode
                // decided again the decode's alone: its prefill ran
                // already. They are asked first, beside the decision as
                // its profiles made it and on the scratch as it left it.
                // The decision kept its binding's place where that binding
                // names a side's shadow, and one read of the scratch says
                // so: a pair of any other binding leaves by that test,
                // whatever another binding of the document names. The road
                // on which a side walks its lent tree calls this inside
                // the walk, so the room is borrowed here and not taken.
                //
                // The shadows are handed what the decision read by
                // reference: the pools stated again over the same lists
                // and columns, and each side's constraints as they were
                // stated ahead. Nothing of it is kept for them through
                // the decision.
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
                // A pair states what its prefill holds of the request: its
                // first target is that prefill, and the prefills' column is
                // the one this decision was given. Stated at a first
                // decision alone, where the request's own profile reads who
                // holds the prompt at the prefill phase: the decode asked
                // again has no prefill to state of, and a shadow's rows say
                // nothing of the live pick. The document's own word of
                // that profile stands ahead of the model's lookup.
                if held.is_none()
                    && engine.needs_for_phase(Phase::Prefill).affinity
                    && engine.states_prefill(facts.model)
                {
                    let column = Feed::Column(prefill_column);
                    overlap::state(decision, column, facts, spec.block_size());
                }
                // The decode the pair holds, named again: the decision that
                // put the request there stands, and its word of the side
                // with it, ahead of the record's write.
                if let (Decision::Pick(pick), Some(held)) =
                    (decision, held.and_then(|held| held.pair))
                {
                    pick.targets.decode_placed_as(&held);
                }
            };
            // A side whose phase reads who holds the prompt is handed its
            // own list's column, and its record keeps where the prompt went
            // behind the pick. The decode asked again reads the decodes'
            // alone: its prefill ran already.
            let first = held
                .is_none()
                .then_some(|| listed(prefill, prefill_records));
            // The road that asks each side's tree is an instance of this
            // function of its own: on the other, each closure handed here
            // is called at one place, as before. That road answers a value,
            // which is written into the room here.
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
        // The buffers' closure answers nothing: a decision it answered was
        // copied out of the thread's cell twice.
        BUFFERS.with(|buffers| match buffers.try_borrow_mut() {
            Ok(mut buffers) => {
                decide(&mut buffers, room);
                // The word that a decision's picks take no turn of a list
                // is this decision's alone ([`Turnless`]), and goes back
                // with the buffers: a stage that hears the issue may place
                // a request on this thread.
                buffers.scratch.turnless([false; 2]);
            }
            // A stage asked for a decision from inside its own, on this
            // thread: that decision takes buffers of its own, and its word
            // of a shed is kept for its call ([`said_apart`]).
            Err(_) => {
                let mut own = Buffers::default();
                decide(&mut own, room);
                said_apart(&own.scratch);
            }
        });
        // The thread's list goes back for its next retry.
        if let Some(tried) = tried {
            single::TRIED.set(tried);
        }
    }
}

/// What a pair's first decision is asked where it is handed its prefills'
/// column, ahead of every stage: the admission's step of a pair whose load
/// limits read the tokens left to prefill, which sizes the pair by that
/// column. An answer is the pair's decision: a ticket or a refusal, with no
/// stage asked. `facts` are the request's as the decision reads them,
/// `prefills` the column, and `cx` the prefill side's constraints, which
/// state the prefills the request can go to.
///
/// Every other pair hands [`NoStep`], which answers nothing: its decision
/// holds no instruction of the step.
pub(super) trait PairStep {
    /// The step's answer, where it answers.
    fn take(
        &mut self,
        facts: &RequestFacts<'_>,
        prefills: &[AffinityFacts],
        cx: &Constraints<'_>,
    ) -> Option<Decision>;

    /// Whether the step sizes its request by its prefills' column. Such a
    /// request's own profile reads who holds the prompt at the prefill
    /// phase, so an encode request's pass states what its prefill holds
    /// for it ([`overlap::state`]) with no test of that profile. For every
    /// other encode request the pass tests it, as a pair's pass does for
    /// every pair. A step of [`NoStep`]'s type sizes none.
    #[inline(always)]
    fn sizes(&self) -> bool {
        false
    }
}

/// No step: the word of a pair that takes none inside its decision.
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

/// The step `F` takes ([`PairStep`]): the holding road's own closure.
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

/// One list of a pair as its side's column is read from it
/// ([`overlap::decide_by_columns`]): what is kept beside the list, its
/// workers and their ids. A pair's decision over its columns and an
/// encode request's name their lists here, so the two read one way.
#[inline]
pub(super) fn listed<'a>(side: &'a PoolMembers, records: &'a PoolRecords) -> overlap::SideList<'a> {
    overlap::SideList {
        pool: side.affinity(),
        workers: side.workers(),
        ids: records.ids(),
    }
}

/// The workers of the engines a retry tried: `tried` as its host named
/// them, and behind them every other worker of an engine of one of
/// `lists` that holds a tried worker, each list read by its own engines.
/// The lists' records say it in one operation
/// ([`PoolRecords::tried_engines`]). A pair hands its two lists and an
/// encode request its three. `None` where no list holds several workers
/// of one engine: the request's own list stands.
///
/// The workers stand in the calling thread's own list ([`single::TRIED`]),
/// taken only where a list holds such an engine. The caller puts it back
/// behind its decision: a retry allocates nothing once the list has
/// grown. Out of line and cold: a first attempt runs none of it.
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

/// The record of the prefill `held` names, written alone into `rows` for
/// the decode asked again, which reads no other prefill and no fact of the
/// prefills' list ([`PoolRecords::read`]). No other prefill's worker is
/// read: a circuit breaker that such a read moves from open to half-open
/// at its timeout waits for the next first decision. Where the list names
/// no place of the held prefill, because it left or because an id stands
/// twice in the list ([`PoolRecords::place_of`]), it is looked for in the
/// list's whole write. Out of line: its code stays off the path of a
/// pair's first decision.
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

/// What one thread keeps for its pair decisions: each list's records, the
/// prefills' first, and the engine's scratch. The records of a list stand
/// for the thread's next decision over that list, a pair's or an encode
/// request's, with the word of which rows they are ([`KeptRows`]): a
/// writer that is handed the rows themselves takes the word back. An
/// encode request's decision
/// keeps its encoders' records here too ([`super::encode`]): a pair's
/// leaves them as they were. A request that states a hard demand keeps
/// here the places that meet it of each side it judges, the prefills'
/// first, a pair's and an encode request's alike: such a request allocates
/// nothing once each list has grown to its side. A side the demand does
/// not hold leaves its list as an earlier request wrote it, and nothing
/// reads a list that its own request did not write. A request whose
/// binding lists labels keeps here, by the same rule, the places of each
/// list its host holds to places of its own, the encoders' last: the meet
/// of those with the labels'. A pair of such a binding that names its
/// decode by a number keeps in the encoders' list the places its number
/// counts, where its demand refuses one of them: a pair has no encoder.
/// A side whose phase reads who holds the prompt keeps its list's column
/// here, the prefills' first. A pair asked by its draws keeps here, for
/// that decision, what its host's admission answered of the places its
/// draws asked about.
#[derive(Debug, Default)]
pub(super) struct Buffers {
    pub(super) rows: [KeptRows; 2],
    pub(super) encoders: Vec<Candidate>,
    pub(super) scratch: Scratch,
    pub(super) gates: GatesRead,
    pub(super) meeting: [Vec<u32>; 2],
    pub(super) columns: [overlap::Column; 2],
    pub(super) carrying: [Vec<u32>; 3],
}

thread_local! {
    /// The calling thread's own buffers, so a pair's decision allocates
    /// nothing after a thread's first decisions over lists of a size.
    pub(super) static BUFFERS: RefCell<Buffers> = RefCell::new(Buffers::default());

    /// The word of the list it shed over that the thread's last decision
    /// on buffers of its own left ([`said_apart`]).
    static SAID_APART: Cell<Option<ShedOver>> = const { Cell::new(None) };
}

/// The word that a decision's picks take no turn of a list
/// ([`Scratch::turnless`]), as it stands on the calling thread's scratch
/// for one decision: the placing call's, for the first decision of a pair
/// or an encode request that nobody can take ([`place`](super::place)). A
/// value of this type is the word said. The decision takes the word back
/// where it gives the thread's buffers back, ahead of its issue: a
/// request that a stage places on this thread at that issue is decided
/// under no word. Where the value is dropped the word is taken back too:
/// behind a panic that leaves the decision by any road.
///
/// A call that stands inside a decision of this thread, which holds the
/// buffers, says nothing: its decision is made on buffers of its own, and
/// takes the turn any decision takes.
pub(super) struct Turnless(());

impl Turnless {
    /// Says the word a side of a pair, the prefill side's first
    /// ([`Engine::pair_sides_turn_a_set`](crate::engine::framework::Engine::pair_sides_turn_a_set)).
    pub(super) fn said(sides: [bool; 2]) -> Self {
        Self::state(sides);
        Self(())
    }

    /// States `sides` to the thread's scratch, where no decision of this
    /// thread holds it.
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

/// Keeps the word of a decision made on buffers of its own, with `scratch`:
/// the list it shed its request over, where it says one
/// ([`Scratch::shed_over`]). A stage asked for that decision from inside
/// another of this thread, which holds the thread's buffers, and the
/// scratch goes with the decision: its call reads the word here
/// ([`shed_over`]). Out of line: a decision on the thread's buffers runs
/// none of it.
#[cold]
#[inline(never)]
pub(super) fn said_apart(scratch: &Scratch) {
    SAID_APART.set(scratch.shed_over());
}

/// The list the calling thread's last pair's decision or encode decision
/// shed its request over, by that decision's own word
/// ([`Scratch::shed_over`]). The call that asked for the decision reads it
/// behind that decision's shed as saturated, behind an encode decision's
/// shed under the places' name, and behind nothing else, ahead of anything
/// else it asks on this thread ([`place`](super::place)): a request
/// answered ahead of its decision leaves the word of the decision before.
pub(super) fn shed_over() -> Option<ShedOver> {
    BUFFERS.with(|buffers| match buffers.try_borrow() {
        Ok(buffers) => buffers.scratch.shed_over(),
        // The call stands inside a decision of this thread, which holds
        // the buffers: its own decision was made on buffers of its own.
        Err(_) => SAID_APART.get(),
    })
}

/// Writes on the two lists' records what a pair's decision reads beside a
/// single's: each record's pair class, a prefill's capacity bit and a
/// decode's room bit, as `admission` reads them now, each by the record's
/// place in its list ([`Candidate::position`]): the decode asked again
/// hands its one prefill's record. A record past the classes takes class
/// `0`, which pairs with nobody.
///
/// The host is asked once for the sides it answers whole
/// ([`PairAdmission::open_sides`]), ahead of the first record: a side it
/// says is open is asked of no place, and each of its records takes the
/// bit with no call. Laid in line: a host that says neither side is
/// asked of its places in the caller's own two loops.
///
/// The line is that host's. A host that says a side open leaves it by a
/// call whichever way the test is laid, so its two arms are marked as the
/// roads off the line: the two loops in line keep their registers as they
/// do with no test ahead of them.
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

/// [`stamp`] for a host that says both sides open: every record takes
/// its bit, and the host is asked of no place. Kept out of line: its two
/// loops hold no call, and one body serves every caller.
#[inline(never)]
fn stamp_open(prefills: &mut [Candidate], decodes: &mut [Candidate], classes: &PartnerClasses) {
    stamp_with(prefills, decodes, classes, |_| true, |_| true);
}

/// [`stamp`] for a host that says one side open: that side's records
/// take the bit with no call, and the host is asked of each place of the
/// other. Kept out of line, as [`stamp_open`] is.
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

/// [`stamp`] with each place's two bits as `capacity` and `room` answer
/// them: the host itself, a side it says is open, or what a decision
/// read of it already ([`GatesRead::stamp`]). No side is taken whole
/// behind a draw: the answers a draw was given stand.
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

/// How a pair's request is shed where it states what a pair's records are
/// not narrowed by, and the stage it is shed under: a subset hint, a hard
/// demand, or places of its list. A pair's records keep no demand fact. A
/// pair's own decision judges a demand ahead of them, a side at a time
/// ([`PairLists::decide`]), and hands them none, and so does an encode
/// request's. A demand that reaches them was judged by no decision: it is
/// shed, and the request is never placed past its demand. A hint of some
/// records is declined: no stage here takes a part of a list. So are
/// places the request states itself ([`single::PLACES`]): one set cannot
/// hold two lists, and each side's places are its lists' to state
/// ([`PairLists::prefill_places`], [`PairLists::decode_places`]).
fn not_narrowed_by(cx: &Constraints<'_>) -> Option<(ShedReason, &'static str)> {
    match cx.subset_hint {
        Some(0) => Some((ShedReason::NoEndpoints, SUBSET_HINT)),
        Some(_) => Some((ShedReason::PolicyDeclined, SUBSET_HINT)),
        None if !cx.demands.is_none() => Some((ShedReason::NoEndpoints, WIRES)),
        None if cx.places.is_some() => Some((ShedReason::PolicyDeclined, single::PLACES)),
        None => None,
    }
}

/// How a pair's own decision answers a request it is not narrowed by
/// ([`not_narrowed_by`]) or one that states a mask of its own
/// ([`Constraints::stalled`], [`Constraints::held`]). Such a mask is
/// declined under the places' name ([`single::PLACES`]): it names places
/// of one list, and each side's are stated beside its list
/// ([`PairLists::prefill_stalled`], [`PairLists::decode_stalled`]). What
/// a pair is not narrowed by is answered first. An encode request is the
/// pair's too: its three lists' decision asks this ahead of its own pass,
/// so the same request is answered alike at its first decision and at its
/// decode asked again.
pub(super) fn not_decided(cx: &Constraints<'_>) -> Option<(ShedReason, &'static str)> {
    let masked = !cx.stalled.is_empty() || !cx.held.is_empty();
    let declined = (ShedReason::PolicyDeclined, single::PLACES);
    not_narrowed_by(cx).or_else(|| masked.then_some(declined))
}

/// The request's session under the decode phase: each side of a pair keeps
/// its own.
pub(super) fn decode_session(facts: &RequestFacts<'_>) -> Session {
    RequestFacts {
        phase: Phase::Decode,
        ..*facts
    }
    .session()
}

/// A pair's first decision as its decode decided again reads it: `held`,
/// with the session its host counts the request under on its first decode.
/// That is the first decision's own where nobody says another: the decode
/// entry then hands the first decision itself, and makes no copy here. The
/// holder of the host's load guard says the key that guard counts under by
/// its fingerprint, `hash`, `0` for no key
/// ([`Placed::decode_again`](crate::tracking::Placed::decode_again)): the
/// session is then that key's, under the request's model. A route's guard
/// counts under the route's own key where the first decision named none,
/// so the two can differ.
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

/// A pair's decision over the records of its two lists, stamped
/// ([`stamp`]): the engine's pair entry. `pool` holds the prefill list's
/// facts. The request's constraints are read by both sides, each with
/// the places its list states and the places its host's vetoes mask and
/// hold in it: beside the request's own come the prefills' and the
/// decodes', as the pass stated them ahead ([`Beside::of`]), and they are
/// the request's own where neither side states a place or a mask. A side
/// whose mask was written into its records states none
/// ([`Beside::written`]). Then comes what keeps each side from its
/// records, the prefills' and the decodes' ([`Unmet`]).
///
/// One side alone is no pair: where either list holds no record the engine
/// answers over no candidate. A hard demand that reaches the records, or a
/// subset hint of none, is shed, and a hint of some records is declined,
/// each under a stage's name ([`not_decided`]). A side the labels of the
/// pair's binding left nobody ([`Beside::carrying`]), or the request's
/// demand ([`Beside::meeting`]), sheds the pair with no endpoint under the
/// labels' name or that demand's stage, behind what the records decline by
/// name: the labels' shed first, whichever side it is of ([`by_labels`]),
/// and the prefills' first of two alike. The refusal over no
/// candidate names the side of the list that holds no record, the
/// prefills' first, and a side left nobody is the side its refusal names
/// ([`Shed::side`](crate::engine::decision::Shed::side)).
///
/// The decision is written into `room`, which the caller lends, and the
/// engine's pair entry writes it there ([`Engine::decide_pair_into`]).
/// Answered as a value, it was copied once more on its way to the room.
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
    // What keeps a side from its records: the prefills' first.
    if let Some(unmet) = prefills.or(decodes) {
        let side = if prefills.is_some() {
            PairSide::Prefill
        } else {
            PairSide::Decode
        };
        *room = unmet.answer(side, facts.seed, pool.generation);
        return;
    }
    // Each side's set opens with its own places, under its own mask, where
    // a side states any, and else with the request's.
    engine.decide_pair_into(facts, pool, pools, prefill_cx, decode_cx, scratch, room);
}

/// What a pair's first pick ([`PairLists::decide`]) issues, for a first
/// decision of `own`: the prefill side's lease under `id`, which is the
/// answer's lease, and the request's session under the decode phase, which
/// its guard keeps for the decode side's words ([`first_sides`]). The
/// stages hear the prefill's issue, and the decode's behind it unless the
/// request sends its decode `later` ([`first_told`], [`tell_first`]): such
/// a side stands chosen and is told at its own issue ([`issue_decode`],
/// [`lease_events::pair`]).
///
/// The two issues are told under one catch of their own
/// ([`InProcess::word_caught`]). A stage that panics at a side's issue
/// is held and counted, as at a later word of the lease, and the stages
/// behind it do not hear that issue, nor the decode side's where the
/// prefill side's panicked. The pick stands: the leases are made ahead of
/// the catch, so the decision answers its lease all the same, and its guard
/// holds the pair as issued and tells each side's dispatch and its end. A
/// stage that heard an issue then hears that side end.
///
/// A panic in the decision itself is not held here: it costs the request
/// its decision ([`InProcess::caught`]).
///
/// `None` for a decision that picks no pair: it issues nothing.
// In line in the one issue of a pair: as a call it costs a pair's first
// decision about 44 instructions, counted with Callgrind.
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
    // Read ahead of the catch, which holds the stages' calls alone: with
    // the two reads inside it the catch stood as a call of its own, 46
    // instructions a pair, counted with Callgrind.
    let told = first_told(decision, later);
    own.word_caught(|| tell_first(engine, &lease, &decode, decision, told));
    Some((lease, session))
}

/// The two sides of a pair's first pick, and no word to a stage: the
/// prefill side's lease under `id`, the decode side's as it is told with
/// the pair, and the request's session under the decode phase.
///
/// `None` for a decision that picks no pair.
// In line in the one issue of a pair: as a call of its own it cost a pair
// that an admission's band holds 71 instructions by the placing call,
// counted with Callgrind.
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

/// Whether the stages hear the issue of each side of a pair's first pick,
/// the prefill side's first: the decode side's is told with the pair
/// unless the request sends its decode `later`. A side its sessions rule
/// keeps from the profile is issued too, and no stage hears its issue, as
/// of a single ([`lease_events::stages_hear`]): each side by its own word.
#[inline]
fn first_told(decision: &Decision, later: bool) -> [bool; 2] {
    [
        lease_events::stages_hear(decision, Side::Prefill),
        !later && lease_events::stages_hear(decision, Side::Decode),
    ]
}

/// The issue of a pair's first pick told to the stages of `engine`: the
/// prefill side's `lease`, then the `decode` side's, each where `told`
/// says its stages hear it ([`first_told`]).
///
/// The counts of sends take the decode side ahead of both, where its issue
/// is told ([`Engine::decode_issued`]): a stage that panics at an issue
/// costs the counts nothing. Its dispatch counts no more.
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

/// What the decode asked again reads of its side: the request's
/// constraints, the decodes' own as the pass stated them ahead, which are
/// the request's where the decodes state no place and no mask
/// ([`Beside::of`]), and what keeps the decodes from their records
/// ([`Unmet`]).
type DecodeSide<'c, 'a> = (&'c Constraints<'a>, &'c Constraints<'a>, Option<Unmet>);

/// The decode asked again over the records of the two lists, stamped
/// ([`stamp`]): the engine's decode entry over the partners of the prefill
/// of `held`, the target the pair holds, handed the decode that target
/// names. `pool` holds the decode list's facts. The decodes are held to
/// the decode list's places and read under its mask (`side`). The prefill
/// list's mask is not read: the held prefill ran already.
///
/// A prefill list with no record holds no held prefill: the entry answers
/// over no list, is handed no decode and names the prefill that left,
/// whatever the request states. A decode list with no record is read as
/// it stands. The entry finds the held prefill in its list and refuses
/// the call for the partners it lacks.
///
/// The held prefill is looked for before what the request states is
/// judged: a call whose prefill is in no list of records reads
/// `prefill-gone` from the engine's entry too, whatever it states. Behind
/// a prefill that stands in its list, decodes the labels of the pair's
/// binding left nobody of shed the call under the labels' name, and
/// decodes the request's demand left nobody of under that demand's stage
/// ([`Unmet`]).
///
/// The entry is asked over a copy of the request's facts at the decode
/// phase. Where the pass found the request's binding ahead of the labels'
/// road and stated it for the request's own facts
/// ([`PairLists::decide_sides`], [`Engine::pair_lent`]), the word is
/// stated for the copy too, out of line ([`decode_lent`]), and the entry
/// looks nothing up. Under a document that lists no label the call pays
/// one test of the document's flag for it.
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

/// [`decode_records`] with the binding the pass found for `own`, the
/// request's own facts, stated for `facts` too, their copy at the decode
/// phase ([`Engine::lend_prefill_on`]): the copy stands elsewhere and
/// would read no word. The word stands until the entry has answered.
///
/// Cold and out of line: the span of a word keeps its caller's frame until
/// the entry returns, and a decode asked again that no word names holds
/// none of it.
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

/// What [`decide_decode_records`] decides, over `facts`, the request's at
/// the decode phase. In line in its two callers: the one that states no
/// word runs it as its own body.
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
    // The decode follows its pair: what the pair's first decision wrote on
    // the target it holds, and no test of this call's request.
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
    // What keeps the decodes from their records.
    if let Some(unmet) = unmet.filter(|_| listed()) {
        return unmet.answer(PairSide::Decode, facts.seed, pool.generation);
    }
    let held = (prefill, first_decode(held), follows);
    // The decodes' set opens with their own places, under their own mask,
    // where they state any, and else with the request's.
    engine.decode_again(facts, pool, pools, held, decode_cx, scratch)
}

/// What a decode decided again holds of its pair: the target the pair
/// holds. It names the pair's prefill and the decode its first decision
/// named, and it says whether the canary of the pair's binding decided
/// the pair ([`under_canary`]). Under a binding that names a canary the
/// decode follows that word, and asks the canary nothing: a guard's call
/// and a caller that hands a target alone are decided alike.
pub(super) type Held<'a> = &'a Target;

/// Whether the canary of its binding decided the pair `held`, the target
/// the pair holds: what the pair's first decision wrote on it
/// ([`DecodePlacing::under_canary`](crate::engine::DecodePlacing::under_canary)).
/// A decode decided again follows it, whatever its own request states, and
/// so does that decode's shadow.
#[inline]
pub(super) fn under_canary(held: &Target) -> bool {
    held.pair
        .is_some_and(|pair| pair.decode_placing.under_canary())
}

/// The decode the pair's first decision named, of `held`, the target the
/// pair holds: its worker and its rank, as the decode decided again is
/// handed them ([`decide_decode_records`]) and its shadow beside it
/// ([`later_shadow`](side_shadows)).
fn first_decode(held: &Target) -> Option<(WorkerId, u16)> {
    held.pair.map(|pair| (pair.decode_id, pair.decode_dp_rank))
}

/// What a pick of the decode decided again ([`PairLists::decide`] behind a
/// held prefill) issues: the decode side's lease, under the id and the
/// generation of `prefill`, the prefill side's lease as issued. The stages
/// hear the side's issue dated `now_micros`, the instant of the call. The
/// lease handed back keeps the instant of the pair's first decision, as
/// every later word of the side does. A decode its sessions rule keeps
/// from the profile is issued too, and no stage hears its issue: the call
/// asks its own pick's word of the decode side
/// ([`lease_events::stages_hear`]).
///
/// The counts of sends of `counts`, the engine in force, take the side
/// where its stages hear it, dated the same and ahead of them
/// ([`Engine::decode_issued`]). A send is its host's, whatever document
/// issued the pair. The side's dispatch counts no more.
///
/// `None` for a decision that picks no pair.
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

/// The decode side's lease for a pick of the decode decided again, as
/// [`issue_decode`] hands it back, and no word to a stage: under the id and
/// the generation of `prefill`, with the three sizes the call states: its
/// token count and its text's two lengths. A call may state another text
/// than the first decision did, and its side reads the call's.
///
/// `None` for a decision that picks no pair.
fn decode_side(facts: &RequestFacts<'_>, decision: &Decision, prefill: &Lease) -> Option<Lease> {
    let first = decision.pick()?.targets.first()?;
    Some(Lease {
        tokens: facts.prompt_tokens,
        chars: facts.prompt_chars,
        bytes: facts.prompt_bytes,
        ..lease_events::decode_as_issued(prefill, first, decode_session(facts))?
    })
}

/// [`issue_decode`] for the decode call of `own`, told to `engine`'s
/// stages and dated at the call, under a catch of its own
/// ([`InProcess::word_caught`]). A stage that panics at the side's
/// issue is held and counted, as at a later word of the lease, and the
/// stages behind it do not hear the issue. The pick stands: the call
/// answers the side's lease all the same, so its guard holds the side as
/// issued and tells its dispatch and its end. A stage that heard the issue
/// then hears the side end.
///
/// A panic in the decision itself is not held here: it costs the call its
/// decision, as a first decision's does.
///
/// The counts of sends of the engine in force take the side inside that
/// call, ahead of the stages ([`issue_decode`]): a stage that panics
/// leaves the count written.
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

/// [`issue_decode_caught`] behind a held lease whose side the document
/// does not issue in line
/// ([`InForce::tells_in_line`](super::document::InForce)).
/// Behind a lease of an earlier document the side's issue is told as its
/// later words are: to the stages that stood under that document. Under a
/// document one of whose admissions keeps a booking every lease comes
/// here. The issue behind that document's own lease is told as ever, and
/// where it issues a side its stages hear of, the pair's booking ends on
/// the decodes' load limits ([`hold::decode_taken`]): a count of sends took
/// the decode at that issue. A side its sessions rule keeps from the
/// profile books on to its send ([`hold::decode_kept`]). Under a document
/// that states a limit of tokens the call says too that it issued the
/// side ([`hold::decode_taken_charged`]).
///
/// That word of the document is tested first, ahead of the booking's
/// word, and each arm is one call with the call's words as they stand:
/// the one test of a limit a decode call pays here under a document that
/// states none.
///
/// Out of line and cold: a decode call under a document that keeps no
/// booking, behind that document's lease, runs none of it. The issue is
/// told here to the engine itself by this road's own type ([`Apart`]), so
/// the issue in line keeps its one caller.
///
/// `first` and `lease` are the decision the pair holds and the lease it
/// was issued, each handed by itself. Handed the held decision whole, by
/// its address, the decode call builds that value in memory on the road
/// in line too: 14 instructions a decode call, counted with Callgrind.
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
        // A count of sends took the decode at this issue where its stages
        // hear of it. One its sessions rule keeps from the profile is
        // counted at its send, by the admissions' own count: its part
        // books on to that send. Under a document that states a limit of
        // tokens the call says too that it issued the side.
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

/// One decision of a pair by `own` over the `lists` its host handed, and
/// nothing its host hears of later: no lease is issued, no id is taken and
/// no stage is told. With no `target` it is the pair's first decision. With
/// the target the pair holds it is the decode decided again behind that
/// target's prefill ([`PairLists::decide`]). Both lists' records read their
/// workers' reports in `loads`, as a single's do.
///
/// The decision holds no judge. Its caller judges a first decision ahead
/// of it, and ahead of the hold where it asks one
/// ([`Loaded::decide_without_lease_beside`]).
///
/// A request held to wires is its host's to hand lists for. Where a worker
/// of either list is dialed on a wire the request does not state, the
/// request is declined under the wires' name, ahead of every test the
/// lists' own decision makes.
///
/// `sends_to` says whether the request's caller sends it to a target of
/// the pick ([`RequestMaker::sends_to`]): each side's record of sent
/// prefixes is written for the first target it takes. A decode decided
/// again is asked the same of its decode, and writes the decodes' record
/// for the first decode it takes. The entry its first decision wrote, for
/// the decode chosen then, stands beside it.
///
/// `counted` says where a worker's object counts the requests of the
/// request's session key ([`RequestMaker::session_counted_under`]). It is
/// asked under a document one of whose stages reads that count, and each
/// side's records then read it under the name of the side's own session.
///
/// `said` is the room the entry's caller lends for what the sides' shadows
/// say beside the decision ([`decide_with`]). Nothing is counted here: the
/// caller counts each word behind its own filing of the pick's leases
/// ([`Loaded::count_sides`]). Lent none, the decision asks no side's
/// shadow: nobody would count what one said. The caller of a decode
/// decided again lends room where its own caller lent it
/// ([`Loaded::decide_decode_without_lease_beside`]).
///
/// [`RequestMaker::sends_to`]: crate::engine::RequestMaker::sends_to
/// [`RequestMaker::session_counted_under`]: crate::engine::RequestMaker::session_counted_under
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
    // A host's own maker hashes its request itself, and its caller is
    // handed the decision: its trace may be read.
    let hashed = overlap::no_list;
    // The entry is handed the target its pair holds, and no first
    // decision. The decision's room is this entry's own, which answers it
    // as a value.
    let held = (target, None);
    let mut decision = undecided();
    let room = &mut decision;
    decide_with(
        own, lists, request, held, loads, now, token_key, hashed, sends_to, counted, said, false,
        NoStep, room,
    );
    debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
    decision
}

/// A pair's answer ahead of its decision: [`undecided`], with no lease.
/// The answer of a pair is built where its caller keeps it
/// ([`decided`]), around the room of its decision.
#[inline(always)]
pub(super) fn unanswered() -> DecideOutcome {
    DecideOutcome {
        decision: undecided(),
        lease: None,
        decode_session: Session::NONE,
    }
}

/// Judges a pair's first decision at the entry that is handed no call's
/// request and no asker's word: the lists' own decision
/// ([`PairLists::decide_over`]), ahead of [`decide`]. The pair's decision
/// holds no judge, and the entry of the engine's own call judges by the
/// byte it reads for its shadows ([`decided`]). The entry here reads that
/// byte for the judge alone: one test, which a pair under a document that
/// turns no admission on pays too. No call says here that it decides
/// again, so each first decision is judged ([`admitted::pair_unleased`]).
/// The judge counts for an admission that keeps no booking. A pair whose
/// admission keeps one under `count-only` is counted against the room that
/// the kept bookings leave, and its own part ends there: no lease is
/// issued here whose word would end it. A request whose admission holds
/// requests is the hold's, at the entries that ask it
/// ([`decided_holding`]). `wires` are the wires the entry's decision
/// declines a request for, and none where it declines nobody so.
///
/// The answer is the shed of a pair that a limit of its admission
/// refuses ([`admitted::pair_unleased`]): the entry answers it in the
/// place of its decision. `None` for every other pair.
///
/// The entry here issues its pair no lease. So under a document that
/// states a limit of tokens its pair is judged as under any other
/// admission: the limits charge it, and no end trues that charge up.
///
/// The entry that a deciding thread asks states who asks, and asks its
/// pair's admission by a function of its own, behind the same byte
/// ([`Loaded::decide_without_lease_beside`]): the judge and the hold's
/// step, and the word of a charge that its host's filing keeps.
///
/// The lists' own decision does not ask here for a pair that is sized by
/// its prefills' column: it judges that pair inside its decision
/// ([`PairLists::decide_sizing_over`]). A deciding thread brings no such
/// pair: under a controller no load limit of a pair's side takes the term.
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

/// [`decide`], lent the room its caller has for the sides' shadows
/// ([`SidesSaid`]): a first decision lent one leaves there what each
/// side's shadow said beside it, and a decode decided again what its
/// decode side's said, for the caller to count. A request declined for
/// its wires has no shadow: no profile decided it. `unread` is the word
/// of the decision's trace, and `room` is where the decision is written
/// ([`PairLists::decide_sides`]).
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "a pair's decision as its entries ask it, its shadows' room, its trace's word and its own room"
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
    stepped: impl PairStep,
    room: &mut Decision,
) {
    // The engine's own value of each list, asked of the list's cell once.
    let sides = (own.members_of(lists.prefill), own.members_of(lists.decode));
    let wires = request.constraints.wire_modes;
    let dialed = sides.0.wires().union(sides.1.wires());
    if !wires.is_empty() && !wires.contains(dialed) {
        *room = single::declined(own, request, WIRES);
        return;
    }
    // A side that may be decided inside a token tree its host lends is
    // asked for its tree on a road of its own, which the lists' tables
    // open for a request of token ids: a pair they do not open it for
    // pays their two words.
    let (prefill, decode) = (sides.0.affinity(), sides.1.affinity());
    let kind = request.facts.hash_kind;
    if overlap::PoolAffinity::sides_may_walk(&own.document.spec, kind, prefill, decode) {
        lists.decide_sides::<true>(
            own, sides, loads, now, request, held, token_key, hashed, sends_to, counted, said,
            unread, stepped, room,
        );
        return;
    }
    // The other road reads the list in the request's facts: a request made
    // with none comes here never, since a list's word never goes down.
    let hashed = overlap::no_list;
    lists.decide_sides::<false>(
        own, sides, loads, now, request, held, token_key, hashed, sends_to, counted, said, unread,
        stepped, room,
    );
}

/// A decode call's words take the date of its pair's lease. The call's
/// decision reads its key and claims at its own instant. Each dispatch
/// and release of the side it issues is told under the lease the pair's
/// first decision issued, at `issued_micros`.
///
/// Where `decision` states a verdict of the request's key for its decode,
/// the engine takes that lease's date as a reader's of the key
/// ([`Engine::told_under`]). The side's dispatch is then written. A claim
/// the call made is dated by the lease too: the pair's refused commit, or
/// the side's dispatch elsewhere, then takes the claim back.
///
/// A lease that states no instant (`0`) dates nothing, and its words
/// reach a claim by its worker. A decode that states no verdict tells the
/// table nothing, and the engine is not asked.
///
/// `key` makes the decode side's key, and is asked only where the engine
/// is. A guard's call hands the key its side's issue made. A call with no
/// lease makes it from the request ([`decode_session`]). `at` is the
/// call's own instant.
///
/// A call that faults behind its claim dates nothing. The claim then keeps
/// the call's instant, as the claim of any decision that faults stands.
/// The lease's words do not reach it: it ends at a dispatch on its worker
/// or with the key's idle time.
///
/// `first_claim` is the claim the pair's first decision made for its
/// decode side: the key, and the worker, `WorkerId(0)` where it claimed
/// none. A call that claims another worker under the same key hands that
/// worker on: the table then holds the two claims as one lease's, and the
/// decode's dispatch leaves the key on the worker the decode went to.
/// It is asked behind the call's own claim: a call that claims nothing
/// reads none.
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
    /// Counts what each side's shadow said beside a pair's first decision
    /// of the entry that issues no lease
    /// ([`Self::decide_without_lease_beside`]), the prefill's word then the
    /// decode's, each under its side. It is that entry's caller's one call,
    /// made once its own filing of the pick's leases stands, and behind a
    /// shed all the same, as it counts a single's word
    /// ([`Self::count_shadow`]). A caller whose filing fails calls nothing,
    /// so that decision's shadows count none. A decision that left no word
    /// counts nothing, behind one test.
    ///
    /// `again` says that the words are of a decode decided again
    /// ([`Self::decide_decode_without_lease_beside`]): the decode's word is
    /// then counted apart from a pair's first decision's.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's deciding thread calls it")
    )]
    #[inline]
    pub(crate) fn count_sides(self, said: SidesSaid, again: bool) {
        count_sides(self, &said, again);
    }
}

/// The decode `decision` claimed for its key: the decode of its pick's
/// first target, where that side's verdict is a claim. `WorkerId(0)` where
/// it claimed none.
#[inline]
fn claimed_decode(decision: &Decision) -> WorkerId {
    decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .and_then(|first| first.pair)
        .filter(|pair| pair.decode_verdict == DecodeVerdict::CLAIMED)
        .map_or(WorkerId(0), |pair| pair.decode_id)
}

/// A pair's first decision by `own`, the engine of a gateway's own
/// process, over the `lists` its host handed, as the host takes it: the
/// pair's decision alone ([`decide`]), the wires' test in it, with the
/// lease a pick issued ([`issued`]). The decode asked again behind the
/// prefill a guard holds has an entry of its own ([`decided_again`]), and
/// both stand on one body ([`decided_beside`]). The decision reads the
/// reports in `loads`: the snapshot the request gives for this call, or
/// the newest the engine's own task keeps at hand. `sends_to` and `counted`
/// are handed to [`decide`] as they stand. `lends` is what the request
/// lends a side's shadow profile alone, asked inside a shadow's run
/// ([`Room`]): a document that names no shadow never asks it.
///
/// Under a document that names a shadow, a pair's decision is lent room
/// for what its shadows say: a first decision's two sides
/// ([`side_shadows`]), and the decode asked again its decode side's
/// ([`later_shadow`](side_shadows)). Each word is counted in its own table
/// ([`count_sides`]). The count stands ahead of the issue: an outcome
/// held across the count is copied once more for every pair, and a stage
/// that panics at that issue is held ([`issue_caught`],
/// [`issue_decode_caught`]), so the decision stands and its shadows are
/// counted in either order. The decision and the issue are the ones of a
/// document that names no shadow, which pays the test of that word here,
/// the hand-on of `lends` and one test of the room in the decision.
///
/// The word is one byte of the document, which says too what an
/// admission of it does with a pair ([`PairBeside`]). Under a document
/// that turns an admission on, a first decision is judged out of line
/// ([`judged_first`]), ahead of the decision, and is then decided here
/// as any pair is, by its draws where its binding's pair draws. One that
/// the decision declines for its wires is not judged, as it was not
/// where the decision held the judge. One that a limit of its admission
/// refuses is not decided: its shed is answered with no lease, as a
/// hold's refusal is ([`issued`]). Under a document one of
/// whose admissions keeps a booking, a first decision of a band they hold
/// is the admission's to answer, by a road of its own
/// ([`decided_holding`]). So is a pair that is sized by its prefills'
/// column, under either kind of admission: its step stands inside its
/// decision ([`decided_sizing`]). The pair's decision itself holds no
/// judge.
///
/// Under a document that states a limit of tokens a first decision is
/// judged by the step that keeps the word of its charge
/// ([`admitted::pair_keeping`]). A pair that such a limit charged is its
/// admission's to answer, by a road of its own ([`decided_settling`]): it
/// holds the pair where an admission holds its band, issues its pick a
/// lease whatever the document hears of one, and keeps the pair's charge
/// until its decode ends. A pair that none charged goes on by the two
/// roads above: its binding names no admission, or one whose limits count
/// no token. That word of the document is tested once, ahead of the
/// judge, under a document that turns an admission on: 3 to 6
/// instructions a pair, counted with Callgrind. A pair of any other
/// document tests nothing for it, and the two roads above run as they
/// stood.
///
/// The answer is written into `answer`, its caller's room for it, which
/// holds an answer that nobody reads ([`unanswered`]). A pair's decision
/// is written there once, where its sides are decided, and its issue
/// reads it there and writes the lease beside it ([`issued`]). The roads
/// of an admission write the same room. As one value this function
/// answered by either road, the outcome reached its caller by way of a
/// copy: 65 instructions a pair, counted with Callgrind. Handed to its
/// caller as a value and built around a decision that was a value, it was
/// copied twice: 30 instructions each.
///
/// `unread` says that nobody reads the best rows of the decision's trace
/// ([`PairLists::decide_sides`]): the engine's own call says it of a first
/// decision it keeps behind a placement. `late` is the request as that
/// call made it, for an admission's two roads alone: each reads off it
/// whether the decision is its call's first ask, and the hold the ticket
/// the pair's host hands back. The decision is handed the word and not
/// the request: handed the request, it kept one register more through the
/// placing call, 1 to 7 instructions a decision, counted with Callgrind.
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
    // One byte says what the document does beside the decision: a
    // document that names no shadow and turns no admission on pays this
    // one test of it for the two.
    let shadowed = match own.document.pair_beside {
        PairBeside::Nothing => false,
        PairBeside::Shadows => true,
        PairBeside::Judges | PairBeside::Holds => {
            // An admission is on. The pair is judged first, out of line,
            // and the judge's step names the road it takes
            // ([`judged_first`]). A pair that a limit of its admission
            // refuses is answered there as a hold's refusal is: shed, with
            // no lease, by no road. A pair that a limit of tokens charged,
            // a pair that is sized by its prefills' column and a pair of a
            // band that an admission which keeps a booking holds are their
            // admission's to answer, each by a road of its own. Every
            // other pair is decided here.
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
    decided_beside(
        own, lists, request, None, loads, now, token_key, hashed, sends_to, counted, lends, unread,
        shadowed, answer,
    );
}

/// The road a pair takes behind the step that judges it ahead of its
/// first decision ([`judged_first`]).
enum Road<'m> {
    /// No admission answers the pair: its entry decides it as it decides a
    /// pair of any other document.
    On,
    /// A limit of the pair's admission refused it: its shed stands in the
    /// answer's room, issued with no lease, and nothing is left to decide.
    Refused,
    /// A limit of tokens charged the pair this word: the pair goes by the
    /// road that keeps the word behind its issue ([`decided_settling`]).
    Settling(Charged),
    /// The pair is sized by its prefills' column: it takes its step inside
    /// its decision, under these load limits ([`decided_sizing`]), with
    /// what a limit of tokens charged it.
    Sizing(&'m Arc<LoadLimits>, Option<Charged>),
    /// An admission that keeps a booking holds the pair's band: the pair
    /// goes by the hold's road ([`decided_holding`]).
    Holding,
}

/// The step that judges a pair ahead of its first decision, under a
/// document that turns an admission on ([`decided`]). The pair is charged
/// and judged ([`admitted::pair`]), by the step that keeps the word of its
/// charge under a document that states a limit of tokens
/// ([`admitted::pair_keeping`]): the judge counts a pair whose own
/// admission keeps no booking. A pair that a limit of its admission
/// refuses is answered here as a hold's refusal is: its shed is written
/// into `answer` and issued with no lease ([`issued`]). Of every other
/// pair the answer names the road, and the pair's entry takes it
/// ([`Road`]).
///
/// Out of line and cold: a pair of a document that turns no admission on
/// runs none of it, and no single request does. It is one function of no
/// type parameter, and the judge stands in line in it: a pair under an
/// admission pays one call for the step, as it paid one for its judge.
///
/// In line, the step stood in every entry's pass
/// ([`Loaded::placed_or`]), a single request's too. The catch of a host's
/// own entry ([`InProcess::decide_at`]) is built into its caller only
/// while the compiler counts the guarded pass small enough. With one road
/// more behind the judge the pass was past that count, and the guarded
/// decision stood out of line: a single request's decision by that entry
/// ran 89 to 121 instructions more, counted with Callgrind.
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
    // What a limit of tokens charged a pair that takes its step inside
    // its decision.
    let mut kept = None;
    // Under a document that states a limit of tokens the judge is the one
    // that keeps the word of the pair's charge. A pair that such a limit
    // charged is its admission's to answer, by the road that keeps the
    // word behind the pair's issue. A pair that none charged goes on as
    // under any other document.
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
    // The judge's answer is read where it was written: a refusal is
    // copied once, into the answer's room.
    let inside = match judged {
        Ok(inside) => inside,
        Err(refused) => {
            answer.decision = refused;
            issued(own, request, answer, None, now, false);
            return Road::Refused;
        }
    };
    // A pair that is sized by its prefills' column takes its step inside
    // its decision, under either kind of admission: the judge answered
    // its load limits.
    if let Some(sized) = inside {
        return Road::Sizing(sized, kept);
    }
    // A pair of a band that an admission which keeps a booking holds is
    // theirs to answer. A document none of whose admissions keeps a
    // booking has no such band.
    if own.document.holds_band(facts.priority) {
        return Road::Holding;
    }
    Road::On
}

/// The decode call of a pair behind `held`: the first decision its guard
/// lends, as it stands and as its host counts the request
/// ([`counted_as`]). It is the decode decided again and its side's issue
/// ([`decided_beside`]). The call has one road, and answers by its own
/// value, as it did before an admission held a request. Through the first
/// decision's entry, whose answer goes by a continuation ([`decided`]), it
/// cost a decode call 12 instructions, counted with Callgrind. A pair that
/// booked its part ends that booking where its side's issue is told
/// ([`issue_decode_apart`]).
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
    // The call's answer is built here, and answered as a value.
    let mut answer = unanswered();
    decided_beside(
        own,
        lists,
        request,
        Some(held),
        loads,
        now,
        token_key,
        hashed,
        sends_to,
        counted,
        lends,
        unread,
        shadowed,
        &mut answer,
    );
    answer
}

/// A pair's decision and its issue, as every pair takes them but a first
/// decision that an admission answers. `held` is the first decision a
/// decode call stands behind, and `shadowed` says whether the document
/// lends the decision room for what its shadows say. The decision is
/// written into the room of `answer`, and its issue beside it. In line at
/// its two callers, a first decision's entry and a decode call's.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "a pair's decision as its host takes it, its maker's three words, its trace's word, its shadows' word and its answer's room"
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
    shadowed: bool,
    answer: &mut DecideOutcome,
) {
    // A guard's decode call holds its pair's decision. The target taken is
    // handed on: it says whether the pair is its canary's ([`Held`]). The
    // decision itself is handed on for the session its host counts the
    // request under. It is handed twice. The decision reads the second,
    // which states that session as the holder of the host's guard says it
    // ([`counted_as`]). The pick's issue reads the first, the decision as
    // it stands. The two are one where nobody says another key. Both are
    // references: a copy made here would be moved at a pair's first
    // decision too, which holds none.
    let (held, lent) = held.unzip();
    let target = held.map(|held| held.target);
    let mut said: SidesSaid = [None; 2];
    let room = shadowed.then_some((&mut said, lends));
    let pair = (target, lent);
    let into = &mut answer.decision;
    decide_with(
        own, lists, request, pair, loads, now, token_key, hashed, sends_to, counted, room, unread,
        NoStep, into,
    );
    if shadowed {
        count_sides(own, &said, held.is_some());
    }
    // A pair's first pick takes a lease where a word of it reaches
    // somebody: a stage or a count of sends of the document, its session
    // table where the request states a session key, or the decode decided
    // again under it. The key is the request's own word. The pick's two
    // verdicts say the same of a pair with no key, but a read of the
    // decision ahead of its issue costs every pair a copy of it: 87
    // instructions read in line and 35 out of line, counted with
    // Callgrind.
    let keyed = !request.facts.session_key.is_none();
    let owed = request.constraints.decode_later || own.document.hears_leases_of_pair(keyed);
    issued(own, request, answer, held, now, owed);
}

/// [`decided`] for a pair's first decision of a band that an admission
/// which keeps a booking may hold. The admission answers ahead of the
/// decision ([`hold::pair`]): under `enforce` a ticket or a refusal is the
/// answer, with no lease, and a pair that books its part is decided as
/// ever and keeps its booking behind its issue, under its lease
/// ([`hold::Booking::keep_pair`]). `late` names the ticket the pair's host
/// hands back with it, and says whether the decision is its call's first
/// ask. What each side's shadow said is counted behind the decision, as
/// under any document that names one. The answer is written into
/// `answer`, the room its caller was lent ([`decided`]).
///
/// Out of line and cold: a document none of whose admissions keeps a
/// booking runs none of it, and neither does a pair of a band none of
/// them holds.
///
/// It decides by a copy of the decision of its own. The decision stands
/// in line at the one caller every other pair has ([`decided`]), and a
/// second caller of that copy puts it out of line for both: 106
/// instructions a pair, counted with Callgrind. So this road hands the
/// decision one closure of its own, and the decision is compiled for it
/// apart.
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
    // The closure is this road's own: its type makes the decision
    // behind it a copy no other pair runs.
    let counted = move || counted();
    let first = (None, None);
    let into = &mut answer.decision;
    decide_with(
        own, lists, request, first, loads, now, token_key, hashed, sends_to, counted, room, unread,
        NoStep, into,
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

/// [`decided_holding`] and [`decided_settling`] for a pair that is sized by
/// its prefills' column, as its judge answered ([`hold::pair_inside`]):
/// `load_limits` read the tokens left to prefill, and its own profile reads
/// who holds the prompt at the prefill phase. Its entry sends it here
/// itself ([`decided`]). The pair's part is one request and its estimate
/// ([`hold::pair_estimate`]), so its step stands inside its decision,
/// where the decision is handed that column, ahead of every stage
/// ([`PairStep`]): no road takes a second walk. A pair that the step
/// answers has no stage asked and no shadow counted, and nothing is kept
/// of where its prompt would go: it leaves its ticket or its refusal, and
/// its count.
///
/// The step is taken once ([`hold::once`]): a side that walks a tree its
/// host lends may ask it again, and reads the first answer. A decision
/// that is declined ahead of its columns takes the step behind it at the
/// whole prompt, so every first ask is judged and counted once.
///
/// `word` is what a limit of tokens charged the pair, which is kept behind
/// its issue as [`decided_settling`] keeps it, and none for a pair that
/// none charged. Out of line and cold, with a closure of its own: no other
/// pair runs its copy of the decision.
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
    decide_with(
        own, lists, request, first, loads, now, token_key, hashed, sends_to, counted, room, unread,
        stepped, into,
    );
    // A decision that reached no column was declined ahead of it.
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
        // The engine is owed a word of this pick's lease, whatever the
        // document hears of one: the end of the pair's decode trues the
        // limits up.
        Some(word) => {
            issued(own, request, answer, None, now, true);
            hold::keep_pair_charged(own, booking, later, answer, word);
        }
    }
}

/// [`decided`] for the first decision of a pair that a limit of tokens
/// charged: the hold's road ([`decided_holding`]) with what the limits
/// charged the pair, `word`, kept behind its issue.
///
/// The pair was charged and judged ahead of this road, by the judge's
/// step that keeps the word of the charge ([`admitted::pair_keeping`]).
/// The admission answers here as on the hold's road, where one holds the
/// pair's band ([`hold::pair`]), and the pair is decided as ever. Its
/// pick is issued a lease whatever the document hears of one. The word is
/// kept behind that issue, under the pair's lease: with its booking,
/// under one lock, or alone ([`hold::keep_pair_charged`]). The end of the
/// pair's decode takes it there, and trues the limits up. The answer is
/// written into `answer`, the room its caller was lent ([`decided`]).
///
/// A function of its own, and no word of the hold's road: a pair that no
/// limit of tokens charged runs that road as it stood. As one function
/// behind a test of the document's word, the two cost a pair under a
/// hold 10 to 14 instructions, counted with Callgrind. Out of line and
/// cold: a document that states no limit of tokens runs none of it.
///
/// It decides by a copy of the decision of its own, as the hold's road
/// does and for the same price: the closure it hands the decision is this
/// road's own.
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
    // The limits and the judge stood ahead of the hold: a pair that takes
    // a ticket or is shed here was charged.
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
    // The closure is this road's own, as the hold's road has its own.
    let counted = move || counted();
    let first = (None, None);
    let into = &mut answer.decision;
    decide_with(
        own, lists, request, first, loads, now, token_key, hashed, sends_to, counted, room, unread,
        NoStep, into,
    );
    if shadowed {
        count_sides(own, &said, false);
    }
    // The engine is owed a word of this pick's lease, whatever the
    // document hears of one: the end of the pair's decode trues the
    // limits up.
    issued(own, request, answer, None, now, true);
    // The word of the pair's charge is kept with its booking, or alone
    // where it booked none.
    let later = request.constraints.decode_later;
    hold::keep_pair_charged(own, booking, later, answer, word);
}

/// A pair's decision as its host takes it, with the lease its pick is
/// issued: the one issue of a pair, for its own decision and for an encode
/// request's ([`super::encode::decided`]). With no `held` decision the pick
/// is a pair's first, issued under the engine's next id
/// ([`issue_caught`]) where the engine is `owed` a word of it: a pair's own
/// decision where the document takes a word on its lease (a session table
/// alone takes one of a pair that states a session key), or of a request
/// that states a later decode, and every encode request's. A first pick of
/// which nothing is owed has no lease, as a single request's has none: no
/// id is taken, no lease is made and no issue is told, and its guard owes
/// the engine nothing. With the view of the guard that holds the first,
/// the pick issues the decode side under the held lease, dated at this
/// call ([`issue_decode_caught`]). Either issue is told under a catch of
/// its own: a stage that panics at it costs the call nothing. A lease's
/// dispatch is due as a single's. A decision that picks no pair issues
/// nothing. Behind a held lease of an earlier document than the one that
/// decides, the side's issue is told as each later word of that lease
/// is: to the stages that stood under that document, and to no stage built
/// since ([`InProcess::apply`]).
///
/// The pick of a decode asked again decided no prefill. It keeps the held
/// pick's word of who placed the prefill side
/// ([`Targets::placed_as`](crate::engine::decision::Targets::placed_as)):
/// that word is on no lease, so the pick alone states it to the guard that
/// takes this pick and to its host. The word is written where the answer
/// stands, behind the decode's issue: a stage that reads
/// [`Pick::placed_by`](crate::engine::decision::Pick::placed_by) at that
/// issue reads the stages, as the engine's decode entry states of a
/// prefill it did not place.
///
/// The decision is issued where the answer stands: `outcome` holds the
/// decision its road wrote into its room ([`decided_beside`]), and the
/// lease its pick is issued is written beside it. Built around a decision
/// that was a value, the answer copied its decision once more: 30
/// instructions a pair, counted with Callgrind.
// In line at its callers: as a call it costs a pair's decision 33
// instructions, counted with Callgrind.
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
        // A shed writes no word that every pick shares.
        None => decision.pick().filter(|_| owed).and_then(|_| {
            let id = LeaseId(own.leases.0.fetch_add(1, Ordering::Relaxed) + 1);
            issue_caught(own, facts, decision, id, later)
        }),
        Some(held) => {
            // The side's issue is told here behind a lease whose side the
            // document issues in line: its own, unless an admission of it
            // holds requests. Every other lease's is told out of line.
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
    // The prefill side's word of the pair's first decision, kept where the
    // answer stands, behind its issue. The decode's issue reads the decode
    // side's word, which the pick's pairs state.
    let first = held.and_then(|held| held.decision.pick());
    if let (Decision::Pick(pick), Some(first)) = (&mut outcome.decision, first) {
        pick.targets.placed_as(&first.targets);
    }
    // A decode asked again decides under the pair's lease: a claim it made
    // takes that lease's date. The decision is read where the answer
    // stands, as it is written above: read ahead of its issue, it cost a
    // decode call 160 instructions more, counted with Callgrind. The
    // side's issue made the decode's key: the answer keeps it, and it is
    // not made again.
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
