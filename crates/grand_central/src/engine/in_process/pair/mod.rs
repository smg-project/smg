//! Decide a prefill/decode pair over the host's two lists, or choose a decode again behind a held
//! prefill.

use std::{
    cell::{Cell, RefCell},
    fmt,
    sync::{atomic::Ordering, Arc},
    time::Instant,
};

use smg_worker::{
    identity::basic::Worker,
    load::state::LoadSnapshot,
    overflow::{PoolOverflowIndex, PoolOverflowSnapshot, PrefillVerdicts, SnapshotLookup},
};

use self::side_shadows::ask_sides;
pub(super) use self::side_shadows::{count_sides, sides_under, Room, SidesSaid};
use super::{
    admitted,
    document::PairBeside,
    hold::{self, Step},
    made::{AskFlags, Made},
    overlap, signals, single, InProcess, Loaded, PoolMembers,
};
pub(super) use crate::engine::framework::undecided;
use crate::{
    engine::{
        affinity_feed::Feed,
        decision::{
            shed, Decision, PairSide, Pick, ShedReason, Target, BINDING_LABELS, SUBSET_HINT,
            TARGET_WORKER, WIRES,
        },
        decision_engine::{DecideOutcome, HeldDecision, HeldDecode, Leased, Request},
        demands::{Demands, UnmetDemand},
        framework::{
            admission::{LoadLimits, WorkerVerdicts},
            limits::Charged,
            pair_classes::PartnerClasses,
            prefill_row, written, Apart, Engine, FollowsBy, Issuing, LocalAdmits, OverflowLookup,
            PairOverflow, PairPools, PairTurns, PrefillHolders, Scratch, ShedOver, UNWRITTEN_ROOM,
        },
        in_process::lists::LentList,
        lease_events,
        prompt_hashes::PromptHashes,
        records::{vetoes, with_shadow::Lends, HeldCells, KeptRows, Live, PoolRecords},
        sticky_sessions::{DecodeVerdict, SessionVerdict},
        view::{
            AffinityFacts, Candidate, Constraints, Identity, Phase, PoolFacts, RequestFacts, Role,
            Session, SessionCountedUnder, WorkerId,
        },
        RefusedPlaces,
    },
    stages::Lifecycle,
    tracking::lease::{Lease, LeaseId, LeaseKind, ReleaseReason, Side, DISPATCH_TTL},
};

mod partners;
mod side_shadows;

const HAS_CAPACITY: &str = "has-capacity";

/// True for a `has-capacity` shed: wait for prefill room and decide again.
#[must_use]
pub fn prefills_full(decision: &Decision) -> bool {
    matches!(decision, Decision::Shed(shed) if shed.emptied_by == HAS_CAPACITY)
}

/// Ask at most once per place per decision and never reuse an answer in another decision.
pub trait PairAdmission: fmt::Debug {
    /// Whether this prefill can take one more request under the host's limit.
    fn has_capacity(&self, prefill: usize) -> bool;

    /// Whether this decode has room unclaimed by waiters at its gate,
    /// or the request already holds room there.
    fn has_room(&self, decode: usize) -> bool;

    /// Whether this pair can wait in local decode admission when `has_room` is false.
    fn waits_for_room(&self, _prefill: usize, _decode: usize) -> bool {
        false
    }

    /// A true answer must agree with every per-place answer on that side; report true for an
    /// ungated side.
    fn open_sides(&self) -> (bool, bool) {
        (false, false)
    }

    /// Borrowed prefill and decode hints from the worker snapshot, in list order.
    fn refused_places(&self) -> (Option<&dyn RefusedPlaces>, Option<&dyn RefusedPlaces>) {
        (None, None)
    }
}

/// If a draw asked any gates, the fallback pass must reuse those answers and ask the remaining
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

    #[inline(never)]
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

struct BuiltPairOverflow<'a> {
    prefill: Option<Arc<PoolOverflowSnapshot>>,
    prefill_retired: bool,
    decode: Option<Arc<PoolOverflowSnapshot>>,
    decode_retired: bool,
    retry_on_retired: bool,
    prefill_records: &'a PoolRecords,
    decode_records: &'a PoolRecords,
    prefill_workers: &'a [Arc<dyn Worker>],
    decode_workers: &'a [Arc<dyn Worker>],
    prefill_vetoes: (&'a [u32], &'a [u32]),
    decode_vetoes: (&'a [u32], &'a [u32]),
    prefill_verdicts: PrefillVerdicts,
    local_demands: Demands,
    overflow_prompt_tokens: Option<u32>,
    local_admits: Option<LocalAdmits<'a>>,
}

impl<'a> BuiltPairOverflow<'a> {
    fn as_pair_overflow(&self) -> PairOverflow<'_> {
        PairOverflow {
            prefill_overflow: Some(OverflowLookup {
                records: self.prefill_records,
                workers: self.prefill_workers,
                snapshot: self.prefill.as_deref(),
                retired: self.prefill_retired,
                stalled: self.prefill_vetoes.0,
                held: self.prefill_vetoes.1,
                prefill_verdicts: self.prefill_verdicts,
            }),
            decode_overflow: Some(OverflowLookup {
                records: self.decode_records,
                workers: self.decode_workers,
                snapshot: self.decode.as_deref(),
                retired: self.decode_retired,
                stalled: self.decode_vetoes.0,
                held: self.decode_vetoes.1,
                prefill_verdicts: PrefillVerdicts::None,
            }),
            prefill_demands: (!self.prefill_records.demand_facts().is_empty())
                .then_some(self.prefill_records.demand_facts()),
            decode_demands: (!self.decode_records.demand_facts().is_empty())
                .then_some(self.decode_records.demand_facts()),
            local_demands: self.local_demands,
            overflow_prompt_tokens: self.overflow_prompt_tokens,
            local_admits: self.local_admits,
            retry_on_retired: self.retry_on_retired,
        }
    }
}

type OverflowSideInput<'a> = (
    &'a [Arc<dyn Worker>],
    &'a PoolRecords,
    (&'a [u32], &'a [u32]),
);

const MAX_OVERFLOW_RETIRE_RETRIES: u8 = 2;

fn unpack_snapshot_lookup(lookup: SnapshotLookup) -> (Option<Arc<PoolOverflowSnapshot>>, bool) {
    match lookup {
        SnapshotLookup::Matched(snap) => (Some(snap), false),
        SnapshotLookup::Retired => (None, true),
        SnapshotLookup::Unavailable => (None, false),
    }
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "gathers both pool overflow snapshots and request-local overflow inputs on the cold path"
)]
fn build_pair_overflow<'a>(
    object: &InProcess,
    loads: Option<&'a Arc<LoadSnapshot>>,
    demands: Demands,
    (workers, prefill_records, prefill_vetoes): OverflowSideInput<'a>,
    (decode_workers, decode_records, decode_vetoes): OverflowSideInput<'a>,
    prefill_verdicts: PrefillVerdicts,
    local: Option<&'a super::request::LocalOverflow<'a>>,
    retry_on_retired: bool,
) -> BuiltPairOverflow<'a> {
    if let Some(index) = prefill_records.overflow_index() {
        object.register_overflow_pool(index);
    }
    if let Some(index) = decode_records.overflow_index() {
        object.register_overflow_pool(index);
    }
    let (prefill, prefill_retired) =
        unpack_snapshot_lookup(prefill_records.overflow_snapshot_status(workers, loads));
    let (decode, decode_retired) =
        unpack_snapshot_lookup(decode_records.overflow_snapshot_status(decode_workers, loads));
    BuiltPairOverflow {
        prefill,
        prefill_retired,
        decode,
        decode_retired,
        retry_on_retired,
        prefill_records,
        decode_records,
        prefill_workers: workers,
        decode_workers,
        prefill_vetoes,
        decode_vetoes,
        prefill_verdicts,
        local_demands: demands.held_by_local(),
        overflow_prompt_tokens: local.and_then(|ov| ov.prompt_tokens),
        local_admits: local.and_then(|ov| ov.admits).map(|rule| LocalAdmits {
            prefills: workers,
            decodes: decode_workers,
            rule,
        }),
    }
}

/// The newest loads a retired decision can retry on: later than `current` on its stream. Behind a
/// feed, only the kept snapshot qualifies, since the indexes read a report before the stages do.
#[cold]
#[inline(never)]
fn next_overflow_loads(
    loaded: Loaded<'_, '_>,
    prefill_records: &PoolRecords,
    decode_records: &PoolRecords,
    current: Option<&Arc<LoadSnapshot>>,
) -> Option<Arc<LoadSnapshot>> {
    let is_newer = PoolOverflowIndex::is_newer_loads;
    let advances = |next: &Arc<LoadSnapshot>| current.is_none_or(|current| is_newer(next, current));
    if loaded.has_load_feed() {
        return loaded.latest_loads().filter(advances);
    }
    let indexed = |records: &PoolRecords| {
        let newest = records.overflow_index()?.current_loads();
        newest.filter(advances)
    };
    match (indexed(prefill_records), indexed(decode_records)) {
        (Some(prefill), Some(decode)) if is_newer(&decode, &prefill) => Some(decode),
        (prefill, decode) => prefill.or(decode),
    }
}

struct OverflowRetryContext<'a, 'l> {
    prefill: &'a PoolMembers,
    decode: &'a PoolMembers,
    prefill_records: &'a PoolRecords,
    decode_records: &'a PoolRecords,
    prefill_workers: &'a [Arc<dyn Worker>],
    decode_workers: &'a [Arc<dyn Worker>],
    now: Instant,
    flags: AskFlags,
    unread: bool,
    stands: bool,
    keys: [Option<&'a str>; 2],
    raw_cx: &'a Constraints<'a>,
    raw_sides: [Beside<'a>; 2],
    original_demands: Demands,
    local_overflow: Option<&'l super::request::LocalOverflow<'l>>,
    loads: Option<&'a Arc<LoadSnapshot>>,
}

/// Asks the side shadows here: they must read the rows and facts of the generation that decided.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "retries a pair decision coherently on a fresher load generation after snapshot retirement"
)]
fn retry_overflow_retired(
    loaded: Loaded<'_, '_>,
    lists: &PairLists<'_>,
    ctx: &OverflowRetryContext<'_, '_>,
    mut loads: Arc<LoadSnapshot>,
    facts: &RequestFacts<'_>,
    stamped_prefills: &[Candidate],
    stamped_decodes: &[Candidate],
    prefill_column: &[AffinityFacts],
    decode_column: &[AffinityFacts],
    said: Option<Room<'_, '_>>,
    scratch: &mut Scratch,
    room: &mut Decision,
) {
    let (spec, clock) = (&loaded.document.spec, &loaded.clock);
    let engine = spec.engine();
    let mut retry_rows = [KeptRows::default(), KeptRows::default()];
    let [prefill_key, decode_key] = ctx.keys;
    let (pk, dk) = (prefill_key.is_some(), decode_key.is_some());
    let turns = engine.turns_a_set();

    for attempt in 0..=MAX_OVERFLOW_RETIRE_RETRIES {
        let loads_ref = Some(&loads);
        let verdicts = (!ctx.flags.passed())
            .then(|| {
                loaded.worker_verdicts(facts, &[ctx.prefill, ctx.decode], loads_ref, ctx.now, true)
            })
            .flatten();
        let mut live = Live::of_front(engine, clock, ctx.now, loads_ref, prefill_key)
            .judged_by(Role::Prefill, verdicts.as_ref().map(|v| v.as_dyn()))
            .unread(ctx.unread);
        let view = live.decode_kv(engine, ctx.decode_records, facts.model);
        let mut fresh_facts = RequestFacts {
            decode_kv: view.as_ref(),
            ..*facts
        };
        live.date(&mut fresh_facts);
        let [prefill_kept, decode_kept] = &mut retry_rows;
        let decode_prep = ctx
            .decode_records
            .prepare_kept((ctx.decode_workers, &live), (decode_kept, dk, false));
        let prefill_prep = ctx
            .prefill_records
            .prepare_kept((ctx.prefill_workers, &live), (prefill_kept, pk, false));
        stamp_with(
            prefill_kept.stamp_rows(),
            decode_kept.stamp_rows(),
            lists.classes,
            |at| stamped_prefills.get(at).is_some_and(|r| r.has_capacity),
            |at| stamped_decodes.get(at).is_some_and(|r| r.has_room),
        );
        live = live.rested_where(ctx.stands, || {
            ctx.prefill_records.both_stand(ctx.decode_records)
        });
        let named;
        let d_live = if verdicts.is_some() || pk || dk {
            named = live.for_side(Role::Decode, decode_key);
            &named
        } else {
            &live
        };
        scratch.no_whole_sides();
        let (prefills, prefill_reported) = ctx.prefill_records.finish_kept(
            (ctx.prefill_workers, &live),
            prefill_kept,
            prefill_prep,
        );
        if turns {
            ctx.prefill_records
                .say_whole_side(PairSide::Prefill, prefills, scratch);
        }
        let (decodes, _) =
            ctx.decode_records
                .finish_kept((ctx.decode_workers, d_live), decode_kept, decode_prep);
        if turns {
            ctx.decode_records
                .say_whole_side(PairSide::Decode, decodes, scratch);
        }
        let pool = ctx.prefill_records.facts(&live, prefill_reported);
        let lent = loaded.document.signals.then(|| {
            signals::sides(
                [ctx.prefill, ctx.decode],
                spec,
                clock,
                &live,
                fresh_facts.model,
                true,
            )
        });
        let [prefill_signal_cells, decode_signal_cells] = match &lent {
            Some(lent) => lent
                .each_ref()
                .map(|side| side.as_ref().and_then(HeldCells::cells)),
            None => [None; 2],
        };
        let overflow_built = build_pair_overflow(
            loaded.object,
            loads_ref,
            ctx.original_demands,
            (
                ctx.prefill_workers,
                ctx.prefill_records,
                (lists.prefill_stalled, lists.prefill_held),
            ),
            (
                ctx.decode_workers,
                ctx.decode_records,
                (lists.decode_stalled, lists.decode_held),
            ),
            verdicts
                .as_ref()
                .map_or(PrefillVerdicts::None, WorkerVerdicts::prefill_verdicts),
            ctx.local_overflow,
            attempt < MAX_OVERFLOW_RETIRE_RETRIES,
        );
        let overflow_ctx = overflow_built.as_pair_overflow();
        let decode_side =
            ctx.raw_sides[1].written(engine, fresh_facts.model, Phase::Decode, decodes);
        let prefill_side =
            ctx.raw_sides[0].written(engine, fresh_facts.model, Phase::Prefill, prefills);
        let (prefill_own, decode_own);
        let stated = if prefill_side.states_nothing() && decode_side.states_nothing() {
            None
        } else {
            prefill_own = prefill_side.of(ctx.raw_cx);
            decode_own = decode_side.of(ctx.raw_cx);
            Some([&prefill_own, &decode_own])
        };
        let unmet = [prefill_side.unmet, decode_side.unmet];
        let pools = PairPools {
            prefills,
            decodes,
            prefill_affinity: prefill_column,
            decode_affinity: decode_column,
            prefill_signal_cells,
            decode_signal_cells,
            table: lists.classes.table(),
            first: lists.classes.first(),
            prefill_places: ctx.prefill_records.places_by_id(),
            decode_places: ctx.decode_records.places_by_id(),
            classes: Some(lists.classes),
            overflow: Some(&overflow_ctx),
            ..PairPools::default()
        };
        let sides = stated.unwrap_or([ctx.raw_cx, ctx.raw_cx]);
        decide_records(
            engine,
            &fresh_facts,
            (ctx.raw_cx, sides),
            unmet,
            &pool,
            pools,
            scratch,
            room,
        );
        if scratch.take_overflow_retired() {
            let (prefill_records, decode_records) = (ctx.prefill_records, ctx.decode_records);
            if let Some(next) =
                next_overflow_loads(loaded, prefill_records, decode_records, loads_ref)
            {
                loads = next;
                continue;
            }
            let last = PairOverflow {
                retry_on_retired: false,
                ..overflow_ctx
            };
            let pools = PairPools {
                overflow: Some(&last),
                ..pools
            };
            decide_records(
                engine,
                &fresh_facts,
                (ctx.raw_cx, sides),
                unmet,
                &pool,
                pools,
                scratch,
                room,
            );
        }
        if let Some((said, lends)) = said.filter(|_| scratch.sides_shadowed()) {
            let request = (&fresh_facts, lends);
            let read = (&pool, &pools);
            ask_sides(
                loaded,
                request,
                (ctx.raw_cx, stated),
                read,
                None,
                room,
                scratch,
                said,
            );
        }
        break;
    }
    scratch.no_whole_sides();
}

/// Allowed places constrain the request under any spec, with no fallback to the full list on a
/// shed.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct PairLists<'a> {
    pub prefill: LentList<'a>,
    pub decode: LentList<'a>,
    pub classes: &'a PartnerClasses,
    pub admission: &'a dyn PairAdmission,
    /// Allowed prefill positions in ascending order, without duplicates. `None` allows all.
    pub prefill_places: Option<&'a [u32]>,
    pub decode_places: Option<&'a [u32]>,
    /// Prefill vetoes as in [`Constraints::stalled`], ascending and unique. Empty for none.
    pub prefill_stalled: &'a [u32],
    pub prefill_held: &'a [u32],
    pub decode_stalled: &'a [u32],
    pub decode_held: &'a [u32],
}

impl<'a> PairLists<'a> {
    /// The pair's lists with all positions allowed (`None`) and no vetoes or holds.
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

/// Declaration order takes precedence across both sides and prefills break ties; [`by_labels`] must
/// preserve this order because [`decide_records`] checks prefills first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unmet {
    Number,
    Labels,
    Demand(UnmetDemand),
}

impl Unmet {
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

    fn unstated(cx: &Constraints<'a>) -> Constraints<'a> {
        let nothing = Self {
            places: None,
            stalled: &[],
            held: &[],
            unmet: None,
        };
        nothing.of(cx)
    }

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
        match (prefills.unmet, decodes.unmet) {
            (Some(Unmet::Demand(unmet)), _) => Err((unmet, PairSide::Prefill)),
            (_, Some(Unmet::Demand(unmet))) => Err((unmet, PairSide::Decode)),
            _ => Ok([prefills.of(cx), decodes.of(cx)]),
        }
    }

    /// One decision for a pair's prefill `request` at `now` on the engine's sample clock; pass
    /// `held` only for a later decode.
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
        let room = &mut decision;
        self.decide_over(engine, (sides, None), loads, now, request, held, room);
        debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
        decision
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "a pair's own decision over its two lists, and its room"
    )]
    pub(super) fn decide_over(
        &self,
        engine: Loaded<'_, '_>,
        (sides, encoders): ((&PoolMembers, &PoolMembers), Option<LentList<'_>>),
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        request: &mut Request<'_>,
        held: Option<&Target>,
        room: &mut Decision,
    ) {
        if held.is_none() && engine.document.admits {
            let facts = &request.facts;
            if let Some(refused) = admitted::charged_first(engine, facts, None, None, now) {
                *room = refused;
                return;
            }
            let pair = [sides.0, sides.1];
            let pools = (&pair[..], encoders);
            if let Some(sized) = hold::pair_inside(engine, facts, pools, None, loads, now) {
                self.decide_sizing_over(engine, sides, loads, now, request, sized, room);
                return;
            }
            let road = (pools, hold::PAIR);
            let _ = admitted::unleased(engine, facts, road, (None, true), None, loads, now);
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
            None,
            NoStep,
            room,
        );
    }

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
        let mut taken = load_limits.hold().enforce.then_some(Step::Go);
        let stepped = StepBy(
            |facts: &RequestFacts<'_>, prefills: &overlap::Column, _: &Constraints<'_>| {
                hold::once(&mut taken, || {
                    let left = hold::pair_estimate(engine, load_limits, facts, prefills);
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
            None,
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

    #[expect(
        clippy::too_many_arguments,
        reason = "a pair's decision over its two lists, where its caller sends it, its hashes where its making left them out, its shadows' room, its trace's word, its controller's word and its own room"
    )]
    #[inline(always)]
    fn decide_sides<'p, 'h, const TREES: bool>(
        &self,
        engine: Loaded<'_, '_>,
        sides: (&PoolMembers, &PoolMembers),
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        request: &mut Request<'_>,
        held: (Option<&Target>, Option<&HeldDecision<'_>>),
        token_key: impl overlap::SideKeys<'p>,
        hashed: impl FnOnce() -> Option<&'h PromptHashes>,
        sends_to: impl Fn(&Target) -> bool,
        counted: impl FnOnce() -> SessionCountedUnder,
        said: Option<Room<'_, '_>>,
        unread: bool,
        late: Option<&Made<'_, '_>>,
        stepped: impl PairStep,
        room: &mut Decision,
    ) {
        if engine.document.spec.has_pd_overflow() {
            self.decide_sides_overflow::<TREES>(
                engine, sides, loads, now, request, held, token_key, hashed, sends_to, counted,
                said, unread, late, stepped, room,
            );
        } else {
            self.decide_sides_in::<TREES, false>(
                engine, sides, loads, now, request, held, token_key, hashed, sends_to, counted,
                said, unread, late, stepped, room,
            );
        }
    }

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "cold trampoline keeping overflow locals and retry logic off the non-overflow hot path"
    )]
    fn decide_sides_overflow<'p, 'h, const TREES: bool>(
        &self,
        engine: Loaded<'_, '_>,
        sides: (&PoolMembers, &PoolMembers),
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        request: &mut Request<'_>,
        held: (Option<&Target>, Option<&HeldDecision<'_>>),
        token_key: impl overlap::SideKeys<'p>,
        hashed: impl FnOnce() -> Option<&'h PromptHashes>,
        sends_to: impl Fn(&Target) -> bool,
        counted: impl FnOnce() -> SessionCountedUnder,
        said: Option<Room<'_, '_>>,
        unread: bool,
        late: Option<&Made<'_, '_>>,
        stepped: impl PairStep,
        room: &mut Decision,
    ) {
        self.decide_sides_in::<TREES, true>(
            engine, sides, loads, now, request, held, token_key, hashed, sends_to, counted, said,
            unread, late, stepped, room,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "a pair's decision over its two lists, where its caller sends it, its hashes where its making left them out, its shadows' room, its trace's word, its controller's word and its own room"
    )]
    fn decide_sides_in<'p, 'h, const TREES: bool, const OVERFLOW: bool>(
        &self,
        engine: Loaded<'_, '_>,
        (prefill, decode): (&PoolMembers, &PoolMembers),
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        request: &mut Request<'_>,
        (held, decided): (Option<&Target>, Option<&HeldDecision<'_>>),
        token_key: impl overlap::SideKeys<'p>,
        hashed: impl FnOnce() -> Option<&'h PromptHashes>,
        sends_to: impl Fn(&Target) -> bool,
        counted: impl FnOnce() -> SessionCountedUnder,
        said: Option<Room<'_, '_>>,
        unread: bool,
        late: Option<&Made<'_, '_>>,
        mut stepped: impl PairStep,
        room: &mut Decision,
    ) {
        let flags = late.map_or(AskFlags::NONE, Made::flags);
        let (spec, clock) = (&engine.document.spec, &engine.clock);
        let loaded = engine;
        let mut names;
        let [prefill_key, decode_key] = if spec.engine().needs().session_in_flight {
            names = [[0; Session::TEXT_LEN]; 2];
            counted().sides(&request.facts, &mut names)
        } else {
            [None; 2]
        };
        let read = || {
            engine.worker_verdicts(
                &request.facts,
                &[prefill, decode],
                loads,
                now,
                held.is_none(),
            )
        };
        let verdicts = (!flags.passed()).then(read).flatten();
        let live = Live::of_front(spec.engine(), clock, now, loads, prefill_key)
            .judged_by(Role::Prefill, verdicts.as_ref().map(|v| v.as_dyn()))
            .unread(unread);
        live.date(&mut request.facts);
        request.facts.budget_micros = super::budget::shown(request.facts.budget_micros);
        let (facts, cx) = (&request.facts, &request.constraints);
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
            // Scratch retains the last decision's flags. Set them even when false.
            buffers.scratch.unread(live.is_unread());
            buffers.scratch.turnless(flags.turnless());
            let [prefills, decodes] = &mut buffers.rows;
            let (workers, prefill_records) = (prefill.workers(), prefill.records(spec, clock));
            let (decode_workers, decode_records) = (decode.workers(), decode.records(spec, clock));
            let mut live = live;
            let stands = spec.engine().pair_rows_stand(facts)
                && self.prefill_stalled.is_empty()
                && self.decode_stalled.is_empty();
            let mut read = None;
            let apart;
            let came = facts.seed;
            let view = live.decode_kv(spec.engine(), decode_records, facts.model);
            let measured = view.as_ref().map(|kv| RequestFacts {
                decode_kv: Some(kv),
                ..*facts
            });
            let mut facts = measured.as_ref().unwrap_or(facts);
            if spec.engine().pairs_drawn()
                && held.is_none()
                && {
                    if stands {
                        live =
                            live.rested_where(true, || prefill_records.both_stand(decode_records));
                    }
                    true
                }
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
                let decode_live = live.for_side(Role::Decode, decode_key);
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
                    buffers.columns.iter_mut().for_each(overlap::Column::rest);
                    return;
                };
                if buffers.gates.asked() {
                    read = Some(&buffers.gates);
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
            let counted = held.filter(|_| cx.counted_on_decode).and_then(|h| h.pair);
            let keep = counted.is_none();
            let (pk, dk) = (prefill_key.is_some(), decode_key.is_some());
            let decode_prep =
                decode_records.prepare_kept((decode_workers, &live), (decodes, dk, keep));
            let prefill_prep = match held {
                Some(h) => {
                    let rows = prefills.taken();
                    rows.clear();
                    if let Some(i) = prefill_records.held_place(h.id, h.position) {
                        rows.extend(prefill_records.fixed().get(i as usize));
                    }
                    None
                }
                None => Some(prefill_records.prepare_kept((workers, &live), (prefills, pk, true))),
            };
            let (p, d) = (prefills.stamp_rows(), decodes.stamp_rows());
            match read {
                Some(read) => read.stamp(p, d, self.classes, self.admission),
                None => stamp(p, d, self.classes, self.admission),
            }
            live = live.rested_where(stands, || prefill_records.both_stand(decode_records));
            let named;
            let d_live = if verdicts.is_some() || pk || dk {
                named = live.for_side(Role::Decode, decode_key);
                &named
            } else {
                &live
            };
            // Never reuse a single held row or the adjusted decode rows below for another decision.
            let turns = spec.engine().turns_a_set();
            let (prefills, prefill_reported) = match prefill_prep {
                None => (
                    held_prefill(prefill_records, workers, &live, prefills.taken()),
                    false,
                ),
                Some(prep) => {
                    let (written, reported) =
                        prefill_records.finish_kept((workers, &live), prefills, prep);
                    if turns {
                        let scratch = &mut buffers.scratch;
                        prefill_records.say_whole_side(PairSide::Prefill, written, scratch);
                    }
                    (written, reported)
                }
            };
            let (decodes, decode_reported) =
                decode_records.finish_kept((decode_workers, d_live), decodes, decode_prep);
            if keep && turns {
                decode_records.say_whole_side(PairSide::Decode, decodes, &mut buffers.scratch);
            }
            let pool = match held {
                None => prefill_records.facts(&live, prefill_reported),
                Some(_) => decode_records.facts(d_live, decode_reported),
            };
            // The counted decode's worker may have moved within the list.
            if let Some(first) = counted {
                let is_first = |row: &Candidate| row.id == first.decode_id;
                let place = Some(first.decode_position as usize)
                    .filter(|&place| decodes.get(place).is_some_and(is_first))
                    .or_else(|| decodes.iter().position(is_first));
                if let Some(row) = place.and_then(|place| decodes.get_mut(place)) {
                    row.in_flight = row.in_flight.saturating_sub(1);
                    // A changed binding or spec may give this call another key.
                    let counted_under =
                        |lent: &HeldDecision<'_>| lent.decode.session == decode_session(facts);
                    if row.session_in_flight != 0 && decided.is_none_or(counted_under) {
                        row.session_in_flight -= 1;
                    }
                }
            }
            let (engine, scratch) = (spec.engine(), &mut buffers.scratch);
            let cut;
            let lending;
            let lent = if loaded.document.asks_ahead {
                let labelled = loaded.document.holds_labels;
                if labelled && prefill.asks_ahead(spec, facts.model, Phase::Prefill) {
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
            let original_demands = cx.demands;
            let overflow_built = (OVERFLOW && cx.allow_local_overflow).then(|| {
                build_pair_overflow(
                    loaded.object,
                    loads,
                    original_demands,
                    (
                        workers,
                        prefill_records,
                        (self.prefill_stalled, self.prefill_held),
                    ),
                    (
                        decode_workers,
                        decode_records,
                        (self.decode_stalled, self.decode_held),
                    ),
                    verdicts
                        .as_ref()
                        .map_or(PrefillVerdicts::None, WorkerVerdicts::prefill_verdicts),
                    late.and_then(Made::local_overflow),
                    held.is_none(),
                )
            });
            let overflow_ctx = overflow_built
                .as_ref()
                .map(BuiltPairOverflow::as_pair_overflow);
            let spent;
            let (cx, prefill_side_raw, decode_side_raw) = match cut {
                Some(([prefill_side, decode_side], counted)) => {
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
            let decode_side = decode_side_raw.written(engine, facts.model, Phase::Decode, decodes);
            let prefill_side = match held {
                None => prefill_side_raw.written(engine, facts.model, Phase::Prefill, prefills),
                Some(_) => prefill_side_raw,
            };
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
            let lists = PairPools {
                prefills,
                decodes,
                prefill_signal_cells,
                decode_signal_cells,
                prefill_places: if held.is_none() {
                    prefill_records.places_by_id()
                } else {
                    None
                },
                decode_places: decode_records.places_by_id(),
                classes: Some(self.classes),
                overflow: overflow_ctx.as_ref(),
                ..PairPools::default()
            };
            let p = stated
                .map_or(cx.places, |s| s[0].places)
                .filter(|_| stepped.sizes());
            let places = overlap::Eligible::from_places(p, prefill_records);
            let said = Cell::new(said);
            let retry_ctx = OVERFLOW.then(|| OverflowRetryContext {
                prefill,
                decode,
                prefill_records,
                decode_records,
                prefill_workers: workers,
                decode_workers,
                now,
                flags,
                unread,
                stands,
                keys: [prefill_key, decode_key],
                raw_cx: cx,
                raw_sides: [prefill_side_raw, decode_side_raw],
                original_demands,
                local_overflow: late.and_then(Made::local_overflow),
                loads,
            });
            let over_columns = |scratch: &mut Scratch,
                                prefill_column: &overlap::Column,
                                decode_column: &[AffinityFacts],
                                room: &mut Decision| {
                let pools_with = |overflow| PairPools {
                    prefill_affinity: prefill_column.rows(),
                    decode_affinity: decode_column,
                    table: self.classes.table(),
                    first: self.classes.first(),
                    overflow,
                    ..lists
                };
                let pools = pools_with(lists.overflow);
                match held {
                    None => {
                        let sides = stated.unwrap_or([cx, cx]);
                        if let Some(answer) = stepped.take(facts, prefill_column, sides[0]) {
                            *room = answer;
                            return;
                        }
                        let (sides, pool) = ((cx, sides), &pool);
                        decide_records(engine, facts, sides, unmet, pool, pools, scratch, room);
                        // Before the pick's prefix is recorded and its shadows are asked.
                        if OVERFLOW && scratch.take_overflow_retired() {
                            let next = retry_ctx.as_ref().and_then(|ctx| {
                                let (prefills, decodes) = (ctx.prefill_records, ctx.decode_records);
                                let next =
                                    next_overflow_loads(loaded, prefills, decodes, ctx.loads);
                                Some((ctx, next?))
                            });
                            if let Some((ctx, next)) = next {
                                retry_overflow_retired(
                                    loaded,
                                    self,
                                    ctx,
                                    next,
                                    facts,
                                    lists.prefills,
                                    lists.decodes,
                                    prefill_column.rows(),
                                    decode_column,
                                    said.take(),
                                    scratch,
                                    room,
                                );
                            } else {
                                let last = lists.overflow.map(|overflow| PairOverflow {
                                    retry_on_retired: false,
                                    ..*overflow
                                });
                                let pools = pools_with(last.as_ref());
                                decide_records(
                                    engine, facts, sides, unmet, pool, pools, scratch, room,
                                );
                            }
                        }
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
                        *room =
                            decide_decode_records(engine, facts, side, &pool, pools, held, scratch);
                    }
                }
            };
            let holders = if held.is_some() {
                PrefillHolders::Unnamed
            } else {
                engine.prefill_holders(facts)
            };
            let turned = |scratch: &mut Scratch,
                          decision: &mut Decision,
                          prefill_column: &[AffinityFacts],
                          decode_column: &[AffinityFacts]| {
                // Ask eligible shadows on the live inputs before changing scratch or recording sent
                // prefixes.
                if let Some((said, lends)) = said.take() {
                    if scratch.sides_shadowed() {
                        let pools = PairPools {
                            prefill_affinity: prefill_column,
                            decode_affinity: decode_column,
                            table: self.classes.table(),
                            first: self.classes.first(),
                            ..lists
                        };
                        let (request, sides) = ((facts, lends), (cx, stated));
                        let read = (&pool, &pools);
                        ask_sides(loaded, request, sides, read, held, decision, scratch, said);
                    }
                }
                if holders == PrefillHolders::Stated
                    && (!OVERFLOW
                        || !matches!(
                            decision.pick().and_then(Pick::local_side),
                            Some(PairSide::Decode)
                        ))
                {
                    let column = Feed::Column(prefill_column);
                    overlap::state(decision, column, facts, spec.block_size());
                }
                if let (Decision::Pick(pick), Some(held)) =
                    (decision, held.and_then(|held| held.pair))
                {
                    pick.targets.decode_placed_as(&held);
                }
            };
            let first =
                (holders != PrefillHolders::Unnamed).then_some(|| listed(prefill, prefill_records));
            if TREES {
                *room = overlap::decide_in_trees(
                    &loaded.affinity,
                    spec,
                    facts,
                    first,
                    || listed(decode, decode_records),
                    (&mut buffers.columns, places),
                    scratch,
                    token_key,
                    hashed,
                    &sends_to,
                    over_columns,
                    turned,
                );
            } else {
                overlap::decide_by_columns(
                    &loaded.affinity,
                    spec,
                    facts,
                    first,
                    || listed(decode, decode_records),
                    (&mut buffers.columns, places),
                    scratch,
                    token_key,
                    &sends_to,
                    over_columns,
                    turned,
                    room,
                );
            }
        };
        BUFFERS.with(|buffers| match buffers.try_borrow_mut() {
            Ok(mut buffers) => {
                buffers.scratch.no_whole_sides();
                buffers.scratch.set_decode_turn(None);
                decide(&mut buffers, room);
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

pub(super) trait PairStep {
    fn take(
        &mut self,
        facts: &RequestFacts<'_>,
        prefills: &overlap::Column,
        cx: &Constraints<'_>,
    ) -> Option<Decision>;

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
        _: &overlap::Column,
        _: &Constraints<'_>,
    ) -> Option<Decision> {
        None
    }
}

pub(super) struct StepBy<F>(pub(super) F);

impl<F> PairStep for StepBy<F>
where
    F: FnMut(&RequestFacts<'_>, &overlap::Column, &Constraints<'_>) -> Option<Decision>,
{
    #[inline(always)]
    fn take(
        &mut self,
        facts: &RequestFacts<'_>,
        prefills: &overlap::Column,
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

/// Read only the held prefill in O(1) via [`PoolRecords::held_place`]. Reading another
/// worker can move its breaker from open to half-open at timeout.
#[inline(never)]
fn held_prefill<'a>(
    records: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    rows: &'a mut Vec<Candidate>,
) -> &'a mut [Candidate] {
    if let Some(row) = rows.first_mut() {
        let (class, capacity) = (row.pair_class, row.has_capacity);
        if let Some(mut fresh) = records.read(workers, live, row.position) {
            (fresh.pair_class, fresh.has_capacity) = (class, capacity);
            *row = fresh;
        }
    }
    rows.as_mut_slice()
}

/// Read only place buffers written for this request, since an unconstrained side can leave old
/// results in place.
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
    pub(super) static BUFFERS: RefCell<Buffers> = RefCell::new(Buffers::default());

    static SAID_APART: Cell<Option<ShedOver>> = const { Cell::new(None) };
    static SAID_APART_TURN: Cell<PairTurns> = const { Cell::new((None, None)) };
}

/// Save a nested decision's shed result before its private scratch goes away.
#[cold]
#[inline(never)]
pub(super) fn said_apart(scratch: &Scratch) {
    SAID_APART.set(scratch.shed_over());
    SAID_APART_TURN.set(scratch.pair_turns());
}

/// Read only after a pair or encode saturation shed or an encode shed under the places name, before
/// any other call on this thread.
pub(super) fn shed_over() -> Option<ShedOver> {
    BUFFERS.with(|buffers| match buffers.try_borrow() {
        Ok(buffers) => buffers.scratch.shed_over(),
        Err(_) => SAID_APART.get(),
    })
}

pub(super) fn pair_turns() -> Option<PairTurns> {
    Result::ok(BUFFERS.try_with(|buffers| match buffers.try_borrow() {
        Ok(buffers) => buffers.scratch.pair_turns(),
        Err(_) => SAID_APART_TURN.get(),
    }))
}

fn restore_pair_turns(turns: PairTurns) {
    let _ = BUFFERS.try_with(|buffers| match buffers.try_borrow_mut() {
        Ok(mut buffers) => buffers.scratch.set_pair_turns(turns),
        Err(_) => SAID_APART_TURN.set(turns),
    });
}

struct PairTurnsGuard(Option<PairTurns>);

impl Drop for PairTurnsGuard {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(turns) = self.0 {
            restore_pair_turns(turns);
        }
    }
}

/// A host callback or a synchronous `Waker` in `run` can place another request on this thread,
/// and that decision resets the turns the placing call reads once `run` returns.
#[inline(always)]
pub(super) fn keeping_turns<T>(engine: &Engine, run: impl FnOnce() -> T) -> T {
    let _saved = PairTurnsGuard(engine.some_take_turns().then(pair_turns).flatten());
    run()
}

/// Missing classes default to zero, which pairs with nobody.
#[inline(never)]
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

/// Records lack demand facts, so reject any demands that reach them to avoid placing outside the
/// demand.
fn not_narrowed_by(cx: &Constraints<'_>) -> Option<(ShedReason, &'static str)> {
    match cx.subset_hint {
        Some(0) => Some((ShedReason::NoEndpoints, SUBSET_HINT)),
        Some(_) => Some((ShedReason::PolicyDeclined, SUBSET_HINT)),
        None if !cx.demands.is_none() => Some((ShedReason::NoEndpoints, WIRES)),
        None if cx.places.is_some() => Some((ShedReason::PolicyDeclined, single::PLACES)),
        None => None,
    }
}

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

#[cold]
#[inline(never)]
fn issued_locally(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    outcome: &mut DecideOutcome,
    now: Instant,
) -> bool {
    let decision = &outcome.decision;
    let local = decision.pick().filter(|pick| pick.local_side().is_some());
    let Some((pick, first)) = local.and_then(|pick| Some((pick, pick.targets.first()?))) else {
        return false;
    };
    let lease = Lease {
        id: LeaseId(own.leases.0.fetch_add(1, Ordering::Relaxed) + 1),
        kind: LeaseKind::Credit,
        side: Side::Single,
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
    if lease_events::stages_hear(decision, Side::Single) {
        let engine = own.document.spec.engine();
        keeping_turns(engine, || {
            own.word_caught(|| engine.on_decision_issued(&lease, decision))
        });
    }
    outcome.lease = Some(Leased {
        lease,
        due: now + DISPATCH_TTL,
    });
    outcome.decode_session = Session::NONE;
    true
}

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
    keeping_turns(engine, || {
        own.word_caught(|| tell_first(engine, &lease, &decode, decision, told))
    });
    Some((lease, session))
}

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

type DecodeSide<'c, 'a> = (&'c Constraints<'a>, &'c Constraints<'a>, Option<Unmet>);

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

/// The lent binding is tied to the facts' address; keep the guard until the entry returns.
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
    let prefill = (held.id, held.position);
    let follows = FollowsBy::Pair(under_canary(held));
    if pools.prefills.is_empty() {
        let none = PoolFacts {
            generation: pool.generation,
            ..PoolFacts::default()
        };
        let (no_lists, held) = (PairPools::default(), (prefill, None, follows));
        return engine.decode_again(facts, &none, no_lists, held, cx, scratch);
    }
    let listed = || prefill_row(pools.prefills, prefill).is_some();
    if let Some((reason, stage)) = not_decided(cx).filter(|_| listed()) {
        return shed(reason, stage, facts.seed, pool.generation);
    }
    if let Some(unmet) = unmet.filter(|_| listed()) {
        return unmet.answer(PairSide::Decode, facts.seed, pool.generation);
    }
    let held = (prefill, first_decode(held), follows);
    engine.decode_again(facts, pool, pools, held, decode_cx, scratch)
}

pub(super) type Held<'a> = &'a Target;

#[inline]
pub(super) fn under_canary(held: &Target) -> bool {
    held.pair
        .is_some_and(|pair| pair.decode_placing.under_canary())
}

fn first_decode(held: &Target) -> Option<(WorkerId, u16)> {
    held.pair.map(|pair| (pair.decode_id, pair.decode_dp_rank))
}

fn credit_decode(
    (counts, issued): (&Engine, &Lease),
    decision: &Decision,
    booked: Option<lease_events::BookingKey>,
) {
    if let Some(target) = lease_events::decode_target(decision) {
        match booked {
            Some(key) => counts.decode_issued_booked(issued, &target, || true, key),
            None => counts.decode_issued(issued, &target, || true),
        }
    }
}

pub(super) fn issue_decode(
    counts: &Engine,
    engine: impl Issuing,
    facts: &RequestFacts<'_>,
    decision: &Decision,
    (prefill, booked): (&Lease, Option<lease_events::BookingKey>),
    now_micros: u64,
) -> Option<Lease> {
    let decode = decode_side(facts, decision, prefill)?;
    if lease_events::stages_hear(decision, Side::Decode) {
        let issued = Lease {
            issued_micros: now_micros,
            ..decode
        };
        credit_decode((counts, &issued), decision, booked);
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

fn issue_decode_caught(
    own: Loaded<'_, '_>,
    engine: impl Issuing,
    facts: &RequestFacts<'_>,
    decision: &Decision,
    prefill: (&Lease, Option<lease_events::BookingKey>),
) -> Option<Lease> {
    let (counts, now) = (own.document.spec.engine(), facts.now_micros);
    let told = own.word_caught(|| issue_decode(counts, engine, facts, decision, prefill, now));
    told.unwrap_or_else(|| decode_side(facts, decision, prefill.0))
}

fn decode_held(own: Loaded<'_, '_>, first: &Decision, lease: &Lease, current: bool, heard: bool) {
    let (doc, engine) = (own.document, own.document.spec.engine());
    if current && doc.settles {
        hold::decode_taken_charged(own, first, lease, !heard);
    } else if heard {
        if current || !engine.admitted().is_some_and(|a| a.reads_sends()) {
            hold::decode_taken(own, first, lease);
        }
    } else {
        hold::decode_kept(own, first, lease);
    }
}

/// Notify only the issuing generation's stages on direct (`DEFER = false`) decode
/// calls; deferred calls use [`commit_decode`]. In the lease's own document, end the decode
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
    let current = lease.generation == document.spec.generation();
    let engine = document.spec.engine();
    let booked = lease_events::booked(first, lease).map(|key| (lease.generation, key));
    let issued = if current {
        issue_decode_caught(own, Apart(engine), facts, decision, (lease, booked))
    } else {
        let stood = document.stood_at(lease.generation);
        issue_decode_caught(own, stood, facts, decision, (lease, booked))
    };
    if issued.is_some() {
        let heard = lease_events::stages_hear(decision, Side::Decode);
        decode_held(own, first, lease, current, heard);
        own.word_caught(|| own.wake_owed(document));
    }
    issued
}

#[cold]
#[inline(never)]
fn issue_decode_stages(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    decision: &Decision,
    prefill: &Lease,
) -> Option<Lease> {
    let decode = decode_side(facts, decision, prefill)?;
    if lease_events::stages_hear(decision, Side::Decode) {
        let issued = Lease {
            issued_micros: facts.now_micros,
            ..decode
        };
        let doc = own.document;
        own.word_caught(|| {
            if prefill.generation == doc.spec.generation() {
                doc.spec.engine().decision_issued(&issued, decision);
            } else {
                doc.stood_at(prefill.generation)
                    .decision_issued(&issued, decision);
            }
        });
    }
    Some(decode)
}

/// Completes a decode call decided under `DEFER` once its walk accepts; a rejected walk calls
/// [`release_decode`] instead, under the same document.
#[cold]
#[inline(never)]
pub(super) fn commit_decode(
    own: Loaded<'_, '_>,
    answer: &DecideOutcome,
    (first, lease): (&Decision, &Lease),
    now_micros: u64,
) {
    let Some(leased) = answer.lease else { return };
    let (doc, engine, decision) = (own.document, own.document.spec.engine(), &answer.decision);
    let in_line = lease.generation == doc.tells_in_line();
    let heard = lease_events::stages_hear(decision, Side::Decode);
    if heard {
        let issued = Lease {
            issued_micros: now_micros,
            ..leased.lease
        };
        let booked = (!in_line)
            .then(|| lease_events::booked(first, lease).map(|key| (lease.generation, key)))
            .flatten();
        own.word_caught(|| credit_decode((engine, &issued), decision, booked));
    }
    if !in_line {
        let current = lease.generation == doc.spec.generation();
        own.word_caught(|| decode_held(own, first, lease, current, heard));
    }
    own.word_caught(|| own.decode_listed(answer));
    if !in_line {
        own.word_caught(|| own.wake_owed(doc));
    }
}

#[cold]
#[inline(never)]
pub(super) fn release_decode(own: Loaded<'_, '_>, unsent: &HeldDecision<'_>) {
    let Some(decode) = lease_events::decode_lent(unsent) else {
        return;
    };
    let (doc, reason) = (own.document, ReleaseReason::CommitFailed);
    own.word_caught(|| match unsent.lease.generation == doc.spec.generation() {
        true if doc.hears_leases() => doc.spec.engine().released(&decode, reason),
        true => {}
        false => doc
            .stood_at(unsent.lease.generation)
            .released(&decode, reason),
    });
}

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
    token_key: impl overlap::SideKeys<'p>,
    sends_to: impl Fn(&Target) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    said: Option<Room<'_, '_>>,
) -> Decision {
    let hashed = overlap::no_list;
    let held = (target, None);
    let mut decision = undecided();
    let room = &mut decision;
    decide_with(
        own, lists, request, held, loads, now, token_key, hashed, sends_to, counted, said, false,
        None, NoStep, room,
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

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "a pair's decision as its entries ask it, its shadows' room, its trace's word, its controller's word and its own room"
)]
pub(super) fn decide_with<'p, 'h>(
    own: Loaded<'_, '_>,
    lists: &PairLists<'_>,
    request: &mut Request<'_>,
    held: (Option<&Target>, Option<&HeldDecision<'_>>),
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    token_key: impl overlap::SideKeys<'p>,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    sends_to: impl Fn(&Target) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    said: Option<Room<'_, '_>>,
    unread: bool,
    late: Option<&Made<'_, '_>>,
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
    let (prefill, decode) = (sides.0.affinity(), sides.1.affinity());
    let kind = request.facts.hash_kind;
    if overlap::PoolAffinity::sides_may_walk(&own.document.spec, kind, prefill, decode) {
        lists.decide_sides::<true>(
            own, sides, loads, now, request, held, token_key, hashed, sends_to, counted, said,
            unread, late, stepped, room,
        );
        return;
    }
    // A confirmed tree flag stays set, so requests that skipped hashing take the tree path.
    let hashed = overlap::no_list;
    lists.decide_sides::<false>(
        own, sides, loads, now, request, held, token_key, hashed, sends_to, counted, said, unread,
        late, stepped, room,
    );
}

/// With `issued_micros` zero, events reach claims by worker without dating them; `WorkerId(0)`
/// means no claimed worker.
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
    /// Skip this call if filing fails; count prefill before decode.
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

#[expect(
    clippy::too_many_arguments,
    reason = "a pair's decision as its host takes it, its maker's three words, its trace's word, its call's request and its answer's room"
)]
pub(super) fn decided<'p, 'h>(
    own: Loaded<'_, '_>,
    lists: &PairLists<'_>,
    encoders: Option<LentList<'_>>,
    request: &mut Request<'_>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    token_key: impl overlap::SideKeys<'p>,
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
            match judged_first(own, (lists, encoders), request, loads, now, late, answer) {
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
    decided_beside::<false>(
        own, lists, request, None, loads, now, token_key, hashed, sends_to, counted, lends, unread,
        late, shadowed, answer,
    );
}

enum Road<'m> {
    On,
    Refused,
    Settling(Charged),
    Sizing(&'m Arc<LoadLimits>, Option<Charged>),
    Holding,
}

#[cold]
#[inline(never)]
fn judged_first<'m>(
    own: Loaded<'_, '_>,
    lists: (&PairLists<'m>, Option<LentList<'m>>),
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
    if own.document.pair_beside == PairBeside::Holds {
        return Road::Holding;
    }
    Road::On
}

#[expect(
    clippy::too_many_arguments,
    reason = "a pair's decode call as its host takes it, its maker's three words and its trace's word"
)]
pub(super) fn decided_again<'p, 'h, const DEFER: bool>(
    own: Loaded<'_, '_>,
    lists: &PairLists<'_>,
    request: &mut Request<'_>,
    held: (&HeldDecision<'_>, &HeldDecision<'_>),
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    token_key: impl overlap::SideKeys<'p>,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    sends_to: impl Fn(&Target) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    lends: Lends<'_>,
    unread: bool,
) -> DecideOutcome {
    let shadowed = own.document.any_shadow;
    let mut answer = unanswered();
    let (held, into) = (Some(held), &mut answer);
    decided_beside::<DEFER>(
        own, lists, request, held, loads, now, token_key, hashed, sends_to, counted, lends, unread,
        None, shadowed, into,
    );
    answer
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "a pair's decision as its host takes it, its maker's three words, its trace's word, its controller's word, its shadows' word and its answer's room"
)]
fn decided_beside<'p, 'h, const DEFER: bool>(
    own: Loaded<'_, '_>,
    lists: &PairLists<'_>,
    request: &mut Request<'_>,
    held: Option<(&HeldDecision<'_>, &HeldDecision<'_>)>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    token_key: impl overlap::SideKeys<'p>,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    sends_to: impl Fn(&Target) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    lends: Lends<'_>,
    unread: bool,
    late: Option<&Made<'_, '_>>,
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
        late, NoStep, into,
    );
    if shadowed {
        count_sides(own, &said, held.is_some());
    }
    let keyed = !request.facts.session_key.is_none();
    let owed = request.constraints.decode_later || own.document.hears_leases_of_pair(keyed);
    issued(own, request, answer, held.map(|h| (h, DEFER)), now, owed);
}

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
    token_key: impl overlap::SideKeys<'p>,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    sends_to: impl Fn(&Target) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    lends: Lends<'_>,
    unread: bool,
    late: Option<&Made<'_, '_>>,
    answer: &mut DecideOutcome,
) {
    let step = if own.document.holds_band(request.facts.priority) {
        admitted::pair_sides(own, lists, request.constraints.wire_modes).map_or(Step::Go, |sides| {
            hold::pair(own, &request.facts, sides, late, None, loads, now)
        })
    } else {
        Step::Go
    };
    let booking = match step {
        Step::Go => None,
        Step::Answer(decision) => {
            answer.decision = decision;
            issued(own, request, answer, None, now, false);
            return;
        }
        Step::Booked(booked) => Some(booked),
    };
    let own = booking.as_ref().map_or(own, |booking| booking.loaded(own));
    let shadowed = own.document.any_shadow;
    let mut said: SidesSaid = [None; 2];
    let room = shadowed.then_some((&mut said, lends));
    let counted = move || counted();
    let first = (None, None);
    let into = &mut answer.decision;
    decide_with(
        own, lists, request, first, loads, now, token_key, hashed, sends_to, counted, room, unread,
        late, NoStep, into,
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
    own.wake_owed(own.document);
}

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
    token_key: impl overlap::SideKeys<'p>,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    sends_to: impl Fn(&Target) -> bool,
    counted: impl FnOnce() -> SessionCountedUnder,
    lends: Lends<'_>,
    unread: bool,
    late: Option<&Made<'_, '_>>,
    word: Option<Charged>,
    answer: &mut DecideOutcome,
) {
    let own = match hold::prepare_ticket(
        own,
        load_limits,
        &request.facts,
        hold::PAIR,
        late,
        None,
        now,
    ) {
        Ok(own) => own,
        Err(decision) => {
            answer.decision = decision;
            issued(own, request, answer, None, now, false);
            return;
        }
    };
    let shadowed = own.document.any_shadow;
    let mut said: SidesSaid = [None; 2];
    let room = shadowed.then_some((&mut said, lends));
    let counted = move || counted();
    let mut taken = None;
    let stepped = StepBy(
        |facts: &RequestFacts<'_>, prefills: &overlap::Column, _: &Constraints<'_>| {
            hold::once(&mut taken, || {
                let left = hold::pair_estimate(own, load_limits, facts, prefills);
                hold::pair_step(own, load_limits, facts, late, now, left)
            })
        },
    );
    let first = (None, None);
    let into = &mut answer.decision;
    decide_with(
        own, lists, request, first, loads, now, token_key, hashed, sends_to, counted, room, unread,
        late, stepped, into,
    );
    let facts = &request.facts;
    let step = taken.unwrap_or_else(|| {
        let whole = load_limits.left(facts.prompt_size(), 0);
        hold::pair_step(own, load_limits, facts, late, now, whole)
    });
    let booking = match step {
        Step::Answer(decision) => {
            hold::ticket_keeps(own, &decision, word.unwrap_or_default());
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
    own.wake_owed(own.document);
}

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
    token_key: impl overlap::SideKeys<'p>,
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
            hold::ticket_keeps(own, &decision, word);
            answer.decision = decision;
            issued(own, request, answer, None, now, false);
            return;
        }
        Step::Booked(booked) => Some(booked),
    };
    let own = booking.as_ref().map_or(own, |booking| booking.loaded(own));
    let shadowed = own.document.any_shadow;
    let mut said: SidesSaid = [None; 2];
    let room = shadowed.then_some((&mut said, lends));
    let counted = move || counted();
    let first = (None, None);
    let into = &mut answer.decision;
    decide_with(
        own, lists, request, first, loads, now, token_key, hashed, sends_to, counted, room, unread,
        late, NoStep, into,
    );
    if shadowed {
        count_sides(own, &said, false);
    }
    issued(own, request, answer, None, now, true);
    let later = request.constraints.decode_later;
    hold::keep_pair_charged(own, booking, later, answer, word);
    own.wake_owed(own.document);
}

#[inline(always)]
pub(super) fn issued(
    own: Loaded<'_, '_>,
    request: &Request<'_>,
    outcome: &mut DecideOutcome,
    held: Option<(&HeldDecision<'_>, bool)>,
    now: Instant,
    owed: bool,
) {
    let (facts, later) = (&request.facts, request.constraints.decode_later);
    // Apart from the pair's road below, whose lease would otherwise be copied once more.
    if own.document.spec.has_pd_overflow()
        && held.is_none()
        && owed
        && issued_locally(own, facts, outcome, now)
    {
        return;
    }
    let decision = &outcome.decision;
    debug_assert!(written(decision), "{UNWRITTEN_ROOM}");
    let issued = match held {
        None => decision.pick().filter(|_| owed).and_then(|_| {
            let id = LeaseId(own.leases.0.fetch_add(1, Ordering::Relaxed) + 1);
            issue_caught(own, facts, decision, id, later)
        }),
        Some((held, true)) => issue_decode_stages(own, facts, decision, held.lease)
            .map(|decode| (decode, decode.session)),
        Some((held, false)) => {
            let document = own.document;
            let issued = if held.lease.generation == document.tells_in_line() {
                let engine = document.spec.engine();
                issue_decode_caught(own, engine, facts, decision, (held.lease, None))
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
    let first = held.and_then(|(held, _)| held.decision.pick());
    if let (Decision::Pick(pick), Some(first)) = (&mut outcome.decision, first) {
        pick.targets.placed_as(&first.targets);
    }
    if let Some((held, _)) = held {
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
