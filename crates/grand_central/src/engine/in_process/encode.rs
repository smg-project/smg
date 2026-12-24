//! An encode request's decision over its pair's two lists and its items' encoders, in one engine
//! call; the pair's pick is issued a lease, no encoder is.

use std::{
    cell::{OnceCell, RefCell},
    ptr,
    sync::Arc,
    time::Instant,
};

use smg_worker::load::state::LoadSnapshot;

pub(super) use self::decision::decided;
use self::decision::{
    asked_of_its_admission, asked_sizing, asks_its_admission, charge_unleased, decide,
    decided_keeping, decided_unfiled, left_to_its_pair, sized_unleased, Entry, SizedRoad,
};
use super::{
    hold::Step,
    made::{AskFlags, Made},
    overlap,
    pair::{
        listed, said_apart, sides_under, stamp, tried_engines, unanswered, undecided, Buffers,
        NoStep, PairLists, PairStep, Room, StepBy, BUFFERS,
    },
    signals, single, InProcess, LendsLists, Loaded, PoolMembers, WorkerLists,
};
#[cfg(test)]
use crate::engine::decision_engine::RequestMaker;
use crate::engine::{
    affinity_feed::Feed,
    decision::{shed, Decision, PairSide, ShedReason, Target, BINDING_LABELS},
    decision_engine::{DecideOutcome, DecisionRefused, Request},
    demands::{Demands, UnmetDemand},
    explain::shadow::Shadowed,
    framework::{
        limits::Charged, written, EncodeItems, EncodePlaced, EncodePool, EncoderFacts, PairPools,
        Scratch, VisionPlaces, UNWRITTEN_ROOM,
    },
    in_process::lists::LentList,
    records::{with_shadow::Lends, HeldCells, Live, PoolRecords},
    view::{AffinityFacts, Constraints, Phase, RequestFacts, Role, Session, SessionCountedUnder},
};

mod decision;

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/encode/tests/mod.rs"]
mod tests;

/// Whether the items' encoders meet a part of the hard demand in the pair's stead. A decode asked
/// again takes no items and would be held to the whole demand, so such a request's decode is not
/// asked again.
pub(super) fn splits(items: &EncodeItems<'_>, demands: Demands) -> bool {
    !items.keys.is_empty() && demands != demands.beside_encoders()
}

fn pair_demands(stated: Demands, items: bool) -> Demands {
    if items {
        stated.beside_encoders()
    } else {
        stated
    }
}

/// The engine holds every encoder and decode to the `vision` its host said with the list, with no
/// runtime's rule of its own.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct EncodeLists<'a> {
    pub pair: PairLists<'a>,
    pub encoders: LentList<'a>,
    pub encoders_places: Option<&'a [u32]>,
    /// One past the end is passed by: a veto may name an older list's.
    pub encoders_stalled: &'a [u32],
    pub encoders_held: &'a [u32],
    pub facts: &'a [EncoderFacts],
    pub prefill_classes: &'a [u32],
    /// `true` is always safe; `false` is valid only where no encoder in [`Self::facts`] uses
    /// prepared input.
    pub prepared_input: bool,
}

impl<'a> EncodeLists<'a> {
    /// An encode request's pair, its encoders, what the encode side reads of each encoder and the
    /// class each prefill names, with every place of the encoder list open and none masked.
    #[inline]
    #[must_use]
    pub const fn of(
        pair: PairLists<'a>,
        encoders: LentList<'a>,
        facts: &'a [EncoderFacts],
        prefill_classes: &'a [u32],
    ) -> Self {
        Self {
            pair,
            encoders,
            encoders_places: None,
            encoders_stalled: &[],
            encoders_held: &[],
            facts,
            prefill_classes,
            prepared_input: true,
        }
    }

    fn asked(&self, engine: Loaded<'_, '_>) -> (&'a PoolMembers, &'a PoolMembers) {
        let pair = &self.pair;
        (
            engine.members_of(pair.prefill),
            engine.members_of(pair.decode),
        )
    }
}

impl EncodeLists<'_> {
    /// One decision for an encode request at `now`: its pair, and the encoder of each key of
    /// `items`, which `placed` takes.
    pub fn decide(
        &self,
        engine: &InProcess,
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        request: &mut Request<'_>,
        items: EncodeItems<'_>,
        placed: &mut EncodePlaced,
    ) -> Decision {
        let document = engine.in_force();
        let engine = engine.under(&document);
        if engine.cuts_bands() {
            engine.cut_made(request, true);
        }
        if asks_its_admission(engine, self, &request.facts) {
            let (asked, mut sized) = ((&items, Entry::Lists), None);
            let step = asked_sizing(engine, self, request, asked, loads, None, now, &mut sized);
            if let Some(sized) = sized {
                return self.decide_sizing(engine, loads, now, request, items, placed, sized);
            }
            if let Step::Answer(refused) = step {
                placed.clear();
                return refused;
            }
        }
        let sides = self.asked(engine);
        let mut decision = undecided();
        self.decide_over_vision::<false>(
            engine,
            sides,
            None,
            loads,
            now,
            request,
            items,
            None,
            placed,
            |_| None,
            |_| true,
            |_| true,
            SessionCountedUnder::default,
            None,
            AskFlags::NONE,
            NoStep,
            &mut decision,
        );
        debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
        decision
    }

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the lists' own decision of an encode request, its load limits and their road"
    )]
    fn decide_sizing(
        &self,
        engine: Loaded<'_, '_>,
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        request: &mut Request<'_>,
        items: EncodeItems<'_>,
        placed: &mut EncodePlaced,
        (load_limits, road): SizedRoad<'_>,
    ) -> Decision {
        // Under `enforce` the step reads as taken from the start.
        let mut taken = load_limits.hold().enforce.then_some(Step::Go);
        let stepped = StepBy(
            |facts: &RequestFacts<'_>, prefills: &overlap::Column, _: &Constraints<'_>| {
                super::hold::once(&mut taken, || {
                    let left = super::hold::pair_estimate(engine, load_limits, facts, prefills);
                    super::hold::sized_step(engine, load_limits, facts, road, None, now, left)
                })
            },
        );
        let sides = self.asked(engine);
        let mut decision = undecided();
        self.decide_over_vision::<false>(
            engine,
            sides,
            None,
            loads,
            now,
            request,
            items,
            None,
            placed,
            |_| None,
            |_| true,
            |_| true,
            SessionCountedUnder::default,
            None,
            AskFlags::NONE,
            stepped,
            &mut decision,
        );
        debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
        // A decision that reached no column was declined ahead of it, and
        // takes the step here. What the step booked ends at this drop.
        let facts = &request.facts;
        let whole = load_limits.left(facts.prompt_size(), 0);
        let behind = || super::hold::sized_step(engine, load_limits, facts, road, None, now, whole);
        drop(taken.unwrap_or_else(behind));
        decision
    }

    #[cold]
    #[inline(never)]
    fn held_to_labels<'s>(
        &self,
        mask: u64,
        [prefills, decodes, encoders]: [&'s PoolRecords; 3],
        kept: &'s mut [Vec<u32>; 3],
        items: bool,
    ) -> Result<Option<EncodeLists<'s>>, Option<PairSide>>
    where
        Self: 's,
    {
        let [prefill_kept, decode_kept, encoders_kept] = kept;
        let kept = [prefill_kept, decode_kept];
        let Some((pair, left)) = self.pair.carrying(mask, (prefills, decodes), kept) else {
            return Ok(None);
        };
        if let Some(side) = left {
            return Err(Some(side));
        }
        let held = EncodeLists { pair, ..*self };
        let stated = self.encoders_places;
        if !items || stated.is_some_and(<[u32]>::is_empty) || encoders.is_empty() {
            return Ok(Some(held));
        }
        let places = encoders.carrying_among(mask, stated, encoders_kept);
        if places.is_empty() {
            return Err(None);
        }
        Ok(Some(EncodeLists {
            encoders_places: Some(places),
            ..held
        }))
    }

    #[inline(never)]
    fn meeting<'s>(
        &self,
        cx: &Constraints<'s>,
        lists: (&PoolRecords, &PoolRecords),
        items: bool,
        kept: &'s mut [Vec<u32>; 2],
    ) -> ([Constraints<'s>; 3], Option<(UnmetDemand, PairSide)>)
    where
        Self: 's,
    {
        let stated = cx.demands;
        let spent = Constraints {
            demands: Demands::default(),
            ..*cx
        };
        let mut encode_cx = Constraints {
            places: self.encoders_places,
            stalled: self.encoders_stalled,
            held: self.encoders_held,
            ..spent
        };
        let sides = pair_demands(stated, items);
        if items {
            encode_cx.demands = stated.beside_pair();
        }
        let [prefill_kept, decode_kept] = kept;
        let kept = [prefill_kept, decode_kept];
        match self.pair.sides_meeting(&spent, sides, lists, kept) {
            Ok([prefill_cx, decode_cx]) => ([prefill_cx, decode_cx, encode_cx], None),
            // With a side left nobody, the decode side states no number: beside the places the
            // demand took, the pass would decline that number ahead of the demand's own answer.
            Err(unmet) => {
                let unnamed = Constraints {
                    target_worker: None,
                    ..spent
                };
                ([spent, unnamed, encode_cx], Some(unmet))
            }
        }
    }

    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "a pair's inputs, the encode side's, the controller's word, the admission's step and the decision's room"
    )]
    fn decide_over<'p, const TREES: bool>(
        &self,
        engine: Loaded<'_, '_>,
        sides: (&PoolMembers, &PoolMembers),
        encoders: Option<&PoolMembers>,
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        request: &mut Request<'_>,
        items: EncodeItems<'_>,
        placed: &mut EncodePlaced,
        token_key: impl overlap::SideKeys<'p>,
        sends_to: impl Fn(&Target) -> bool,
        sends_to_encoder: impl Fn(u32) -> bool,
        counted: impl FnOnce() -> SessionCountedUnder,
        room: Option<Room<'_, '_>>,
        flags: AskFlags,
        stepped: impl PairStep,
        into: &mut Decision,
    ) {
        self.decide_over_vision::<TREES>(
            engine,
            sides,
            encoders,
            loads,
            now,
            request,
            items,
            None,
            placed,
            token_key,
            sends_to,
            sends_to_encoder,
            counted,
            room,
            flags,
            stepped,
            into,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "a pair's inputs, the encode side's, the controller's word, the admission's step and the decision's room"
    )]
    fn decide_over_vision<'p, const TREES: bool>(
        &self,
        engine: Loaded<'_, '_>,
        (prefill, decode): (&PoolMembers, &PoolMembers),
        encoders: Option<&PoolMembers>,
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        request: &mut Request<'_>,
        items: EncodeItems<'_>,
        vision_places: Option<&VisionPlaces<'_>>,
        placed: &mut EncodePlaced,
        token_key: impl overlap::SideKeys<'p>,
        sends_to: impl Fn(&Target) -> bool,
        sends_to_encoder: impl Fn(u32) -> bool,
        counted: impl FnOnce() -> SessionCountedUnder,
        mut room: Option<Room<'_, '_>>,
        flags: AskFlags,
        mut stepped: impl PairStep,
        into: &mut Decision,
    ) {
        let (spec, clock) = (&engine.document.spec, &engine.clock);
        let loaded = engine;
        let pair = &self.pair;
        let demanded = !request.constraints.demands.is_none();
        if left_to_its_pair(&request.constraints) {
            debug_assert!(
                flags == AskFlags::NONE,
                "a made request states no hint, places or mask of its own"
            );
            placed.clear();
            let enc = engine
                .document
                .load_limits_encoders
                .then_some(self.encoders);
            let sides = ((prefill, decode), enc);
            pair.decide_over(engine, sides, loads, now, request, None, into);
            return;
        }
        let mut names;
        let [prefill_key, decode_key] = if spec.engine().needs().session_in_flight {
            names = [[0; Session::TEXT_LEN]; 2];
            counted().sides(&request.facts, &mut names)
        } else {
            [None; 2]
        };
        let encoders = encoders.unwrap_or_else(|| engine.members_of(self.encoders));
        let pools = [prefill, decode, encoders];
        let read = || engine.worker_verdicts(&request.facts, &pools, loads, now, true);
        let verdicts = (!flags.passed()).then(read).flatten();
        let live = Live::of_front(spec.engine(), clock, now, loads, prefill_key)
            .judged_by(Role::Prefill, verdicts.as_ref().map(|v| v.as_dyn()));
        request.facts.now_micros = live.now_micros();
        request.facts.budget_micros = super::budget::shown(request.facts.budget_micros);
        let (facts, cx) = (&request.facts, &request.constraints);
        let [prefill_cx, decode_cx] = pair.sides_of(cx);
        let encode_cx = Constraints {
            places: self.encoders_places,
            stalled: self.encoders_stalled,
            held: self.encoders_held,
            ..*cx
        };
        let tried = if facts.tried.is_empty() {
            None
        } else {
            tried_engines(engine, facts.tried, &[prefill, decode, encoders])
        };
        let widened;
        let facts = match &tried {
            Some(tried) => {
                widened = RequestFacts { tried, ..*facts };
                &widened
            }
            None => facts,
        };
        let decide = |buffers: &mut Buffers, into: &mut Decision| {
            buffers.scratch.unread(false);
            buffers.scratch.turnless(flags.turnless());
            let [prefills, decodes] = &mut buffers.rows;
            let (workers, prefill_records) = (prefill.workers(), prefill.records(spec, clock));
            let (decode_workers, decode_records) = (decode.workers(), decode.records(spec, clock));
            let (encode_workers, records) = (encoders.workers(), encoders.records(spec, clock));
            let laid = || items.lays_a_pass(facts.media.holds_pixels());
            let stands = spec.engine().rows_stand_under(facts, laid);
            let view = live.decode_kv(spec.engine(), decode_records, facts.model);
            let measured = view.as_ref().map(|kv| RequestFacts {
                decode_kv: Some(kv),
                ..*facts
            });
            let facts = measured.as_ref().unwrap_or(facts);
            let (pk, dk) = (prefill_key.is_some(), decode_key.is_some());
            let prefill_prep = prefill_records.prepare_kept((workers, &live), (prefills, pk, true));
            let decode_prep =
                decode_records.prepare_kept((decode_workers, &live), (decodes, dk, true));
            let (p, d) = (prefills.stamp_rows(), decodes.stamp_rows());
            stamp(p, d, pair.classes, pair.admission);
            // Rows skip the worker objects only without a spread (several items, a prepared-input
            // encoder): the spread reads each encoder's count, which such rows lack.
            let live = live.rested_where(stands, || {
                (items.keys.len() < 2 || !self.prepared_input)
                    && pair.prefill_stalled.is_empty()
                    && pair.decode_stalled.is_empty()
                    && self.encoders_stalled.is_empty()
                    && prefill_records.all_three_stand(decode_records, records)
            });
            let named;
            let [decode_live, encode_live] =
                if verdicts.is_some() || prefill_key.is_some() || decode_key.is_some() {
                    named = [
                        live.for_side(Role::Decode, decode_key),
                        live.for_side(Role::Encode, None),
                    ];
                    [&named[0], &named[1]]
                } else {
                    [&live; 2]
                };
            let (prefills, prefill_reported) =
                prefill_records.finish_kept((workers, &live), prefills, prefill_prep);
            let pool = prefill_records.facts(&live, prefill_reported);
            let (decodes, _) =
                decode_records.finish_kept((decode_workers, decode_live), decodes, decode_prep);
            let (rows, _) = records.write(encode_workers, encode_live, &mut buffers.encoders);
            let limit = |at: usize| {
                let stated = encode_workers
                    .get(at)
                    .and_then(|worker| worker.max_running_requests());
                stated.map_or(u32::MAX, u32::from)
            };
            let held;
            let lending;
            let mut counting = None;
            let lent = if engine.document.asks_ahead {
                let labelled = engine.document.holds_labels;
                let mask;
                if labelled
                    && prefill.asks_ahead(spec, facts.model, Phase::Prefill)
                    && (cx.target_worker.is_none() || decode_cx.places.is_some())
                {
                    let mut stated = None;
                    mask = spec.engine().pair_labels_lent(facts, &mut stated);
                    lending = stated;
                } else {
                    mask = 0;
                    lending = None;
                }
                held = if mask == 0 {
                    None
                } else {
                    let carries = !items.keys.is_empty();
                    let three = [prefill_records, decode_records, records];
                    let kept = &mut buffers.carrying;
                    match self.held_to_labels(mask, three, kept, carries) {
                        Ok(None) => None,
                        Ok(Some(cut)) => {
                            let lists = (prefill_records, decode_records);
                            let mut judged = cut.meeting(cx, lists, carries, &mut buffers.meeting);
                            if let (Some((demand, side)), false) = (judged.1, carries) {
                                placed.clear();
                                let (seed, generation) = (facts.seed, pool.generation);
                                let stage = demand.stage();
                                *into = shed(ShedReason::NoEndpoints, stage, seed, generation)
                                    .of_side(side);
                                return;
                            }
                            if cx.target_worker.is_some() {
                                judged.0[1].counted = true;
                                let sides = pair_demands(cx.demands, carries);
                                counting = Some(sides.held_by(Role::Decode));
                            }
                            Some(judged)
                        }
                        Err(side) => {
                            placed.clear();
                            let (seed, generation) = (facts.seed, pool.generation);
                            let none =
                                shed(ShedReason::NoEndpoints, BINDING_LABELS, seed, generation);
                            *into = side.map_or(none, |side| none.of_side(side));
                            return;
                        }
                    }
                };
                (!labelled || spec.needs().signal_cells).then(|| {
                    let members = [prefill, decode, encoders];
                    signals::three(members, spec, clock, &live, facts.model)
                })
            } else {
                held = None;
                lending = None;
                None
            };
            // The word stands until the request's pass has ended.
            let _lending = lending;
            let [prefill_signal_cells, decode_signal_cells, signal_cells] = match &lent {
                Some(lent) => lent
                    .each_ref()
                    .map(|side| side.as_ref().and_then(HeldCells::cells)),
                None => [None; 3],
            };
            let met;
            let mut unmet = None;
            let ([prefill_cx, decode_cx, encode_cx], part) = match held {
                Some(judged) => {
                    (met, unmet) = judged;
                    (met.each_ref(), demanded)
                }
                None if demanded => {
                    let lists = (prefill_records, decode_records);
                    let carries = !items.keys.is_empty();
                    let judged = self.meeting(cx, lists, carries, &mut buffers.meeting);
                    (met, unmet) = judged;
                    if let Some((demand, side)) = unmet.filter(|_| !carries) {
                        placed.clear();
                        if prefills.is_empty() || decodes.is_empty() {
                            let (engine, scratch) = (spec.engine(), &mut buffers.scratch);
                            let (prefills, own) = (!prefills.is_empty(), &met[0]);
                            *into = engine
                                .decide_over_an_empty_list(facts, &pool, prefills, own, scratch);
                            return;
                        }
                        let (stage, seed, generation) =
                            (demand.stage(), facts.seed, pool.generation);
                        *into =
                            shed(ShedReason::NoEndpoints, stage, seed, generation).of_side(side);
                        return;
                    }
                    let [prefill_met, decode_met, encode_met] = met.each_ref();
                    if cx.target_worker.is_some() && decode_cx.places.is_none() {
                        ([prefill_met, &decode_cx, encode_met], demanded)
                    } else {
                        ([prefill_met, decode_met, encode_met], demanded)
                    }
                }
                None => ([&prefill_cx, &decode_cx, &encode_cx], demanded),
            };
            let placed = RefCell::new(&mut *placed);
            let places = overlap::Eligible::from_places(
                prefill_cx.places.filter(|_| stepped.sizes()),
                prefill_records,
            );
            let over_columns = |scratch: &mut Scratch,
                                prefill_column: &overlap::Column,
                                decode_column: &[AffinityFacts],
                                answer: &mut Decision| {
                if let Some(answered) = stepped.take(facts, prefill_column, prefill_cx) {
                    placed.borrow_mut().clear();
                    *answer = answered;
                    return;
                }
                let prefill_column = prefill_column.rows();
                let pools = PairPools {
                    prefills,
                    decodes,
                    prefill_signal_cells,
                    decode_signal_cells,
                    prefill_affinity: prefill_column,
                    decode_affinity: decode_column,
                    table: pair.classes.table(),
                    first: pair.classes.first(),
                    part,
                    prefill_places: prefill_records.places_by_id(),
                    decode_places: decode_records.places_by_id(),
                    classes: Some(pair.classes),
                };
                let encode = EncodePool {
                    encoders: rows,
                    signal_cells,
                    facts: self.facts,
                    prefill_classes: self.prefill_classes,
                    demands: records.demand_facts(),
                    limit: Some(&limit),
                    ..EncodePool::default()
                };
                if let Some(demands) = counting {
                    let places = pair.decode_places.unwrap_or_default();
                    if demands.is_none() {
                        scratch.count_among(places);
                    } else {
                        scratch.count_meeting(decode_records, demands, places);
                    }
                }
                let mut placed = placed.borrow_mut();
                let (engine, placed) = (spec.engine(), &mut **placed);
                engine.decide_encode_pair_into(
                    facts,
                    &pool,
                    pools,
                    encode,
                    items,
                    prefill_cx,
                    decode_cx,
                    encode_cx,
                    unmet,
                    vision_places,
                    scratch,
                    placed,
                    answer,
                );
                if stepped.sizes()
                    || (engine.needs_for_phase(Phase::Prefill).affinity
                        && engine.encode_states_prefill(facts.model))
                {
                    let column = Feed::Column(prefill_column);
                    overlap::state(answer, column, facts, spec.block_size());
                }
                let decision = &*answer;
                let due = scratch.sides_shadowed();
                if let Some((said, lends)) = room.as_mut().filter(|_| due) {
                    let sides = (prefill_cx, decode_cx);
                    let asked = scratch.beside_encode_pair(sides, |cx, decode_cx, scratch| {
                        let (request, sides) = ((facts, *lends), (cx, decode_cx));
                        sides_under(loaded, request, sides, &pool, pools, decision, scratch)
                    });
                    if let Some(asked) = asked {
                        **said = asked;
                    }
                }
            };
            let every_encoder = OnceCell::new();
            let sends = |target: &Target| {
                let asked = || {
                    let placed = placed.borrow();
                    let encoders = placed.encoders();
                    encoders.iter().enumerate().all(|(at, encoder)| {
                        let place = encoder.position;
                        let repeats = encoders.iter().take(at).any(|one| one.position == place);
                        repeats || sends_to_encoder(place)
                    })
                };
                *every_encoder.get_or_init(asked) && sends_to(target)
            };
            if TREES {
                *into = overlap::decide_in_trees(
                    &engine.affinity,
                    spec,
                    facts,
                    Some(|| listed(prefill, prefill_records)),
                    || listed(decode, decode_records),
                    (&mut buffers.columns, places),
                    &mut buffers.scratch,
                    token_key,
                    // An encode request is hashed at its making.
                    overlap::no_list,
                    sends,
                    over_columns,
                    |_, _, _, _| {},
                );
                return;
            }
            overlap::decide_by_columns(
                &engine.affinity,
                spec,
                facts,
                Some(|| listed(prefill, prefill_records)),
                || listed(decode, decode_records),
                (&mut buffers.columns, places),
                &mut buffers.scratch,
                token_key,
                sends,
                over_columns,
                |_, _, _, _| {},
                into,
            );
        };
        BUFFERS.with(|buffers| match buffers.try_borrow_mut() {
            Ok(mut buffers) => {
                buffers.scratch.no_whole_sides();
                buffers.scratch.set_decode_turn(None);
                decide(&mut buffers, into);
            }
            // A stage asked for a decision from inside its own, on this thread: that decision takes
            // buffers of its own, and its word of a shed is kept for its call.
            Err(_) => {
                let mut own = Buffers::default();
                decide(&mut own, into);
                said_apart(&own.scratch);
            }
        });
        if let Some(tried) = tried {
            single::TRIED.set(tried);
        }
    }
}

impl InProcess {
    /// One encode request's decision over its host's three lists ([`WorkerLists::Encode`]): the
    /// pair, the encoders of `items` into `placed`, and whether the request stated its later
    /// decode.
    pub fn decide_encode_at(
        &self,
        #[cfg(not(test))] maker: &impl LendsLists,
        #[cfg(test)] maker: &dyn LendsLists,
        items: EncodeItems<'_>,
        placed: &mut EncodePlaced,
        clock: impl FnOnce() -> Instant,
    ) -> Result<(DecideOutcome, bool), DecisionRefused> {
        #[cfg(test)]
        let maker = &super::Handed(maker);
        // The clock is read once at the most, as its type above says: a
        // second read would read the clock itself.
        #[cfg(test)]
        let mut clock = Some(clock);
        #[cfg(test)]
        let clock: &mut dyn FnMut() -> Instant =
            &mut || clock.take().map_or_else(Instant::now, |reads| reads());
        let mut whole = None;
        let document = self.in_force();
        let decided = self
            .under(&document)
            .decide_encode_into(maker, items, placed, clock, None, &mut whole);
        drop(document);
        decided?;
        let (answer, later) = whole.ok_or(DecisionRefused::Faulted)?;
        // Rebuilt from the room's parts, so the decision is copied out of the room once: handed
        // on whole, the room was copied at each move its host made.
        let DecideOutcome {
            decision,
            lease,
            decode_session,
        } = answer;
        let answer = DecideOutcome {
            decision,
            lease,
            decode_session,
        };
        Ok((answer, later))
    }
}

impl Loaded<'_, '_> {
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(
            dead_code,
            reason = "a controller's deciding thread calls it, and no build without one does"
        )
    )]
    pub(crate) fn decide_encode_without_lease(
        self,
        #[cfg(not(test))] maker: &impl LendsLists,
        #[cfg(test)] maker: &dyn LendsLists,
        items: EncodeItems<'_>,
        placed: &mut EncodePlaced,
        asker: Option<&super::hold::Asker>,
        now: Instant,
        sides: Option<&mut [Option<Shadowed>; 2]>,
    ) -> Result<Decision, DecisionRefused> {
        self.decide_encode_without_lease_vision(maker, (items, None), placed, asker, now, sides)
    }

    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(
            dead_code,
            reason = "a controller's deciding thread calls it, and no build without one does"
        )
    )]
    pub(crate) fn decide_encode_without_lease_vision(
        self,
        #[cfg(not(test))] maker: &impl LendsLists,
        #[cfg(test)] maker: &dyn LendsLists,
        (items, vision_places): (EncodeItems<'_>, Option<&VisionPlaces<'_>>),
        placed: &mut EncodePlaced,
        asker: Option<&super::hold::Asker>,
        now: Instant,
        sides: Option<&mut [Option<Shadowed>; 2]>,
    ) -> Result<Decision, DecisionRefused> {
        #[cfg(test)]
        let maker = &super::Handed(maker);
        self.over_three(maker, None, placed, |lists, request, loads, placed| {
            self.cut_asked(request, asker);
            let sends_to = |target: &_| maker.sends_to(target);
            let encoder = |place| maker.sends_to_encoder(place);
            let token_key = overlap::MakerKeys(maker);
            let counted = || maker.session_counted_under();
            let spec = &self.document.spec;
            let lends: Lends<'_> = &|shadow| maker.shadow_ring(spec, shadow);
            if asks_its_admission(self, lists, &request.facts) {
                let word = match charge_unleased(self, lists, request, &items, asker, now) {
                    Ok(word) => word,
                    Err(refused) => {
                        placed.clear();
                        return refused;
                    }
                };
                let sized = self.document.sizes_encode;
                if let Some((limits, road)) = sized
                    .then(|| sized_unleased(self, lists, (request, &items), loads, now))
                    .flatten()
                {
                    let (any, by) = (self.document.any_shadow, (self, limits, road, now));
                    let (room, at) = (
                        sides.filter(|_| any).map(|s| (s, lends)),
                        (true, asker, word),
                    );
                    let d = super::hold::sized_unleased(by, request, at, |o, r, f| {
                        let (mut d, step) = (undecided(), StepBy(f));
                        decide(
                            o,
                            lists,
                            r,
                            items,
                            vision_places,
                            loads,
                            placed,
                            now,
                            token_key,
                            sends_to,
                            encoder,
                            counted,
                            room,
                            None,
                            step,
                            &mut d,
                        );
                        d
                    });
                    if d.pick().is_none() {
                        placed.clear();
                    }
                    return d;
                }
                if let Some(asker) = asker.filter(|_| self.document.settles) {
                    let room = sides
                        .filter(|_| self.document.any_shadow)
                        .map(|said| (said, lends));
                    let calls = (token_key, sends_to, encoder, counted);
                    let by = (self, lists, loads, now);
                    let of = (request, items, vision_places, placed, room);
                    let word = word.unwrap_or(Charged::NONE);
                    return decided_keeping(by, of, calls, (asker, word));
                }
                let copy = items;
                let asked = (&copy, Entry::Unleased);
                match asked_of_its_admission(self, lists, request, asked, loads, None, asker, now) {
                    Step::Go => {}
                    Step::Answer(refused) => {
                        placed.clear();
                        return refused;
                    }
                    Step::Booked(booked) => {
                        let room = sides
                            .filter(|_| self.document.any_shadow)
                            .map(|said| (said, lends));
                        let calls = (token_key, sends_to, encoder, counted);
                        let by = (self, lists, loads, now);
                        let of = (request, items, vision_places, placed, room);
                        return decided_unfiled(by, of, calls, booked);
                    }
                }
            }
            let room = sides
                .filter(|_| self.document.any_shadow)
                .map(|said| (said, lends));
            let mut decision = undecided();
            let into = &mut decision;
            decide(
                self,
                lists,
                request,
                items,
                vision_places,
                loads,
                placed,
                now,
                token_key,
                sends_to,
                encoder,
                counted,
                room,
                None,
                NoStep,
                into,
            );
            debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
            decision
        })
    }

    pub(super) fn decide_encode_into(
        self,
        maker: &impl LendsLists,
        items: EncodeItems<'_>,
        placed: &mut EncodePlaced,
        clock: impl FnOnce() -> Instant,
        late: Option<&Made<'_, '_>>,
        whole: &mut Option<(DecideOutcome, bool)>,
    ) -> Result<(), DecisionRefused> {
        self.decide_encode_into_vision(maker, (items, None), placed, clock, late, whole)
    }

    pub(super) fn decide_encode_into_vision(
        self,
        maker: &impl LendsLists,
        (items, vision_places): (EncodeItems<'_>, Option<&VisionPlaces<'_>>),
        placed: &mut EncodePlaced,
        clock: impl FnOnce() -> Instant,
        late: Option<&Made<'_, '_>>,
        whole: &mut Option<(DecideOutcome, bool)>,
    ) -> Result<(), DecisionRefused> {
        self.over_three(maker, late, placed, |lists, request, loads, placed| {
            if late.is_none() && self.cuts_bands() {
                self.cut_made(request, true);
            }
            let later = request.constraints.decode_later;
            let sends_to = |target: &_| maker.sends_to(target);
            let encoder = |place| maker.sends_to_encoder(place);
            let token_key = overlap::MakerKeys(maker);
            let counted = || maker.session_counted_under();
            let spec = &self.document.spec;
            let lends = |shadow| maker.shadow_ring(spec, shadow);
            let answer = &mut whole.insert((unanswered(), later)).0;
            decided(
                self,
                lists,
                request,
                items,
                vision_places,
                loads,
                placed,
                clock(),
                token_key,
                sends_to,
                encoder,
                counted,
                &lends,
                late,
                answer,
            );
            if let Some(made) = late {
                made.note_shed_over(&answer.decision, super::pair::shed_over);
            }
            // A host's own maker's shed is counted here; the engine's own call counts its answer at
            // its door.
            if let (None, Decision::Shed(shed)) = (late, &answer.decision) {
                self.object.count_shed(shed.reason, shed.emptied_by);
            }
        })
    }

    fn over_three<R>(
        self,
        maker: &impl LendsLists,
        late: Option<&Made<'_, '_>>,
        placed: &mut EncodePlaced,
        decide: impl FnOnce(
            &EncodeLists<'_>,
            &mut Request<'_>,
            Option<&Arc<LoadSnapshot>>,
            &mut EncodePlaced,
        ) -> R,
    ) -> Result<R, DecisionRefused> {
        let decided = self.caught(|| {
            // Each caller cuts the request's band by its own word of the
            // request's first decision, where it decides the request.
            let mut request = self.made(maker, true, false);
            let own;
            let lent = match late {
                Some(made) => {
                    debug_assert!(ptr::addr_eq(made, maker), "`late` is the maker itself");
                    made.lists()
                }
                None => {
                    own = maker.workers();
                    &own
                }
            };
            let (Phase::Prefill, WorkerLists::Encode(lists)) = (request.facts.phase, lent) else {
                return Err(DecisionRefused::PairSide);
            };
            let read = self.loads_read(maker);
            Ok(decide(lists, &mut request, read.snapshot(), placed))
        });
        if decided.is_err() {
            placed.clear();
        }
        decided
    }
}
