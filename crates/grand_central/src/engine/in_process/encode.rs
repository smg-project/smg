//! An encode request's decision over three lists, its pair's two and the encoders of its
//! media items, in the one call the engine decides them in
//! ([`Engine::decide_encode_pair`](crate::engine::Engine::decide_encode_pair)). A host asks
//! through [`InProcess::decide_encode_at`]; the pair's pick is issued a lease, no encoder is.
//!
//! - No affinity column stands beside the encoders. Where the encode profile reads a ring
//!   lent for the items ([`EncodeItems::ring`]) and its lender places what it is asked, an
//!   item that carries its text goes where that ring's walk reaches among the encoders
//!   offered. Every other item is placed as with no ring lent: a ring stage uses its own.
//! - A request whose binding lists `labels` has each list held to the workers that carry
//!   them, ahead of its demand and the engine's pass ([`EncodeLists::held_to_labels`]). A
//!   list they leave nobody sheds it with no endpoint under the labels' name: the prefills'
//!   first, then the decodes', then the encoders' (that shed names no side). A request with
//!   no item takes no encoder, so no encoder's labels shed it. One that names its decode by a
//!   number beside no places is not held to them: the pass declines it under the number's name.
//! - Under a document a stage of which reads a named signal, each of the three sides whose
//!   profile reads one is lent its own list's signal cells of the decision's snapshot
//!   ([`signals::three`]); the decode asked again is a pair's and is lent as one
//!   ([`PairLists::decide`]).
//! - Each side of the pair is handed its own list's column of who holds the prompt and
//!   writes its pick behind the decision, as at a pair's first decision
//!   ([`overlap::decide_by_columns`]).

use std::{
    cell::{OnceCell, RefCell},
    ptr,
    sync::Arc,
    time::Instant,
};

use smg_worker::load::state::LoadSnapshot;

pub(super) use self::decision::decided;
use self::decision::{
    asked_of_its_admission, asked_sizing, asks_its_admission, decide, decided_keeping,
    decided_unfiled, left_to_its_pair, Entry, SizedRoad,
};
use super::{
    hold::Step,
    made::Made,
    overlap,
    pair::{
        clearing_session_hits, listed, said_apart, sides_under, stamp, stamp_pair_hits,
        tried_engines, unanswered, undecided, Buffers, NoStep, PairLists, PairStep, Room, StepBy,
        BUFFERS,
    },
    signals, single, InProcess, LendsLists, Loaded, PoolMembers, WorkerLists,
};
// The maker's trait is named only by doc links of this module, and by the
// one type the crate's own test program hands its makers through.
#[cfg(any(doc, test))]
use crate::engine::decision_engine::RequestMaker;
use crate::engine::{
    affinity_feed::Feed,
    decision::{shed, Decision, PairSide, ShedReason, Target, BINDING_LABELS},
    decision_engine::{DecideOutcome, DecisionRefused, Request},
    demands::{Demands, UnmetDemand},
    explain::shadow::Shadowed,
    framework::{
        written, EncodeItems, EncodePlaced, EncodePool, EncoderFacts, PairPools, Scratch,
        UNWRITTEN_ROOM,
    },
    in_process::lists::LentList,
    records::{with_shadow::Lends, HeldCells, Live, PoolRecords},
    view::{AffinityFacts, Constraints, Phase, RequestFacts, Role, Session, SessionCountedUnder},
    TokenKey,
};

mod decision;

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/encode/tests/mod.rs"]
mod tests;

/// Whether an encode request leaves a part of its hard demand to its
/// encoders: it carries items, and `demands` name its media, which the
/// encoders meet in its pair's stead ([`Demands::beside_encoders`]). Its
/// first decision then holds its pair's sides to the rest. A decode asked
/// again takes no items, so it would hold the decode to the whole demand:
/// the decode of such a request is not asked again.
pub(super) fn splits(items: &EncodeItems<'_>, demands: Demands) -> bool {
    !items.keys.is_empty() && demands != demands.beside_encoders()
}

/// The part of a request's hard demand that its pair's two sides are held
/// to. A request with items (`items`) leaves its media's demands to its
/// encoders ([`Demands::beside_encoders`]), and one with none holds its
/// pair to all of them. The sides' cut and the places a decode's number
/// counts read the one part ([`EncodeLists::meeting`]).
fn pair_demands(stated: Demands, items: bool) -> Demands {
    if items {
        stated.beside_encoders()
    } else {
        stated
    }
}

/// An encode request's three lists as their host lends them for one decision: the pair's
/// two, the encoders with their cell, and what the encode side reads of the workers beside
/// their records. A decision names each placed key's encoder by its place in the encoder list.
///
/// The engine holds every encoder and decode to the `vision` its host said with the list
/// ([`FixedFacts::vision`](crate::engine::view::FixedFacts::vision)), with no runtime's rule
/// of its own: a host that holds only some decodes to a label says the others take images.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct EncodeLists<'a> {
    /// The pair's two lists, with their pair classes and the host's reads
    /// of its admission.
    pub pair: PairLists<'a>,
    /// The encoders.
    pub encoders: LentList<'a>,
    /// Encoder places the request may take, ascending, each once (`None`: all), as
    /// [`PairLists::prefill_places`]; items go only to them, and a place past the end names none.
    pub encoders_places: Option<&'a [u32]>,
    /// Places a standing veto of the host masks for the health filter, ascending, each once
    /// ([`Constraints::stalled`]). One past the end is passed by: a veto may name an older list's.
    pub encoders_stalled: &'a [u32],
    /// The places of [`Self::encoders_stalled`] a host's hold stands on, which no rule lifts
    /// ([`Constraints::held`]); a place past the list's end is passed by here too.
    pub encoders_held: &'a [u32],
    /// What the encode side reads of each encoder, by its place in the encoder list
    /// ([`EncodeClasses::encoder_facts`](crate::engine::EncodeClasses::encoder_facts)).
    pub facts: &'a [EncoderFacts],
    /// The encode class each prefill names, by its place in the prefill list
    /// ([`EncodeClasses::prefill_class`](crate::engine::EncodeClasses::prefill_class)).
    pub prefill_classes: &'a [u32],
}

impl<'a> EncodeLists<'a> {
    /// An encode request's pair, its encoders, what the encode side reads of
    /// each encoder and the class each prefill names, with every place of the
    /// encoder list open and none masked. It takes the two tables: one entry a
    /// worker has no neutral value. A host that holds the request to some
    /// encoders or masks one assigns it. It checks nothing. Code outside this
    /// crate starts here: the record gains fields, so no literal of it builds
    /// there.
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
        }
    }

    /// The engine's own value of each of the pair's two lists, asked of
    /// the list's cell: the prefills', the decodes'. Each lives as long as
    /// the lists do, so an admission's step may keep what it reads of them.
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
    /// `items`, which `placed` takes. One record is written per worker of the three lists, in list
    /// order as the workers stand at the call, with `loads` read as a pair's decision reads them.
    /// `engine` decides under its document and clock, over its own value of each list. `request` is
    /// the pair's, made for the prefill phase; `now`, and the widest budget where it states none,
    /// are written into its facts ([`PairLists::decide`]). No lease is issued and a request held to
    /// wires is not declined here: the entry does both ([`InProcess::decide_encode_at`]). Under a
    /// document that states a priority or reads one, the request's band is cut first to its
    /// tenant's cap, as a pair's lists cut it; each call on a first attempt whose band this lowers
    /// is counted. What the engine's pass answers, places included, is stated at
    /// [`Engine::decide_encode_pair`](crate::engine::Engine::decide_encode_pair).
    ///
    /// # Invariants
    ///
    /// - A subset hint, or places or a mask of the request's own, is answered as its pair answers
    ///   it, and no key is placed.
    /// - A hard demand ([`Constraints::demands`]) holds each side here among its host's places;
    ///   with items the pass holds encoders to [`Demands::beside_pair`], the sides here the rest.
    /// - Without items, a side the demand leaves nobody sheds the request with no endpoint under
    ///   that demand's stage, the prefills' first, or as its pair alone where a pair list is empty.
    /// - With items, the encoders' membership gap, none open and saturation answer ahead of a
    ///   side's unmet demand, and that ahead of the encoders' `places`.
    /// - A request of a model a binding of which names an admission that is on is asked it once
    ///   a call, before deciding; a limit in `enforce` that refuses is the answer, `placed` empty.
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
        // The decision below asks no admission and declines no request ahead of its pass, so
        // the ask is here. A request sized by its prefills' column is judged inside that
        // decision, on a road of its own, and the ask says which request is.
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
        // No maker names an entry in a tree here: no tree is asked for.
        // The decision's room is this entry's own, which answers a value.
        let mut decision = undecided();
        self.decide_over::<false>(
            engine,
            sides,
            None,
            loads,
            now,
            request,
            items,
            placed,
            |_| None,
            |_| true,
            |_| true,
            SessionCountedUnder::default,
            None,
            false,
            NoStep,
            &mut decision,
        );
        debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
        decision
    }

    /// [`Self::decide`] for a request sized by its prefills' column as [`decided`] sizes it,
    /// whose admission step runs inside the decision over the road of `sized` ([`asked_sizing`]).
    /// The limits charge it first; a limit in `enforce` that refuses is the answer. Under
    /// `count-only` the step is taken once, at the estimate, or at the whole prompt behind a
    /// decision declined ahead of its columns; what it books ends behind it. No lease is issued.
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
        if let Some(refused) =
            super::admitted::charged_first(engine, &request.facts, None, None, now)
        {
            placed.clear();
            return refused;
        }
        // Under `enforce` the step reads as taken from the start.
        let mut taken = load_limits.hold().enforce.then_some(Step::Go);
        let stepped = StepBy(
            |facts: &RequestFacts<'_>, prefills: &[AffinityFacts], cx: &Constraints<'_>| {
                super::hold::once(&mut taken, || {
                    let left = super::hold::pair_estimate(engine, load_limits, facts, prefills, cx);
                    super::hold::sized_step(engine, load_limits, facts, road, None, now, left)
                })
            },
        );
        let sides = self.asked(engine);
        // No tree is asked for, as at the entry above.
        let mut decision = undecided();
        self.decide_over::<false>(
            engine,
            sides,
            None,
            loads,
            now,
            request,
            items,
            placed,
            |_| None,
            |_| true,
            |_| true,
            SessionCountedUnder::default,
            None,
            false,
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

    /// The lists held to the workers carrying every label of `mask`, the request's binding's: each
    /// side among its host's places ([`PairLists::carrying`]), the encoders among theirs
    /// ([`PoolRecords::carrying_among`]) unless there are no `items`, their host holds them to no
    /// place, or their list is empty. `Ok(None)` where a list of the pair holds no worker; `Err`
    /// names the list left nobody, a side (the prefills' first) or `None` for the encoders.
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
        // One list alone is no pair: the lists stand, and the answer is
        // the pair's own over no candidate, as under any binding.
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

    /// The three lists' constraints under the request's hard demand: each side held to the places
    /// meeting its part, among its host's ([`PairLists::sides_meeting`], into `kept`), stating no
    /// demand; with `items` the encoders state [`Demands::beside_pair`] for the pass to judge.
    /// A side left nobody (the prefills' first) comes back with its demand, and each side then
    /// reads the request's own constraints less the demand, the decode's with no number.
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
        // The sides' demand is judged here and the pass is handed none of
        // it, as a pair's records are.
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
            // A side the demand left nobody has no pair's decision to count a number, so the
            // decode's side states none: beside the places the demand took, the pass would
            // decline that number ahead of the demand's own answer.
            Err(unmet) => {
                let unnamed = Constraints {
                    target_worker: None,
                    ..spent
                };
                ([spent, unnamed, encode_cx], Some(unmet))
            }
        }
    }

    /// [`Self::decide`] over the pair's lists as its caller asked them, and the encoders' where it
    /// read them (else asked here, behind the answers that read no encoder). Over an empty pair
    /// list, a request with its own subset hint, places or mask, or a demand leaving a side nobody,
    /// is answered as its pair alone and counts no side (a pair's own counts each side as skipped).
    ///
    /// # Invariants
    ///
    /// - Each side's sent-prefix record is written for the first target the caller sends to,
    ///   none where it no longer sends to an encoder placed (`sends_to`, `sends_to_encoder`).
    /// - `room`'s side shadows are asked right behind the pass, under the constraints it decided
    ///   the pair under ([`sides_under`], [`Room`]); an entry that lends no room asks none.
    /// - An answer made ahead of the pair's decision asks no shadow: an encode-side decline or
    ///   shed, a limit, an unmet demand, or what is left to the pair.
    /// - Where a key finds no encoder behind its pair's pick, that is the answer and each side
    ///   due is said as skipped, as beside a pair that was shed.
    /// - `stepped` steps a request sized by its prefills' column ([`PairStep`]): a step that
    ///   answers is the decision, with no encoder placed. Every other request hands [`NoStep`].
    /// - `passed` says that the request's controller admitted it ([`Made::passed`]): such a
    ///   request reads no worker verdict. A request the engine's own call made states no hint,
    ///   places or mask of its own, so none is left to its pair.
    #[expect(
        clippy::too_many_arguments,
        reason = "a pair's inputs, the encode side's, the controller's word, the admission's step and the decision's room"
    )]
    fn decide_over<'p, const TREES: bool>(
        &self,
        engine: Loaded<'_, '_>,
        (prefill, decode): (&PoolMembers, &PoolMembers),
        encoders: Option<&PoolMembers>,
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
        request: &mut Request<'_>,
        items: EncodeItems<'_>,
        placed: &mut EncodePlaced,
        token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
        sends_to: impl Fn(&Target) -> bool,
        sends_to_encoder: impl Fn(u32) -> bool,
        counted: impl FnOnce() -> SessionCountedUnder,
        mut room: Option<Room<'_, '_>>,
        passed: bool,
        mut stepped: impl PairStep,
        into: &mut Decision,
    ) {
        let (spec, clock) = (&engine.document.spec, &engine.clock);
        // The engine as its pair's side shadows take it: the name stands
        // for the document's engine inside the decision below.
        let loaded = engine;
        let pair = &self.pair;
        // A hard demand is judged below for each side it holds, and kept by the pass for the
        // encoders. A subset hint, and places or a mask of the request's own, are the pair's
        // to answer.
        let demanded = !request.constraints.demands.is_none();
        if left_to_its_pair(&request.constraints) {
            debug_assert!(
                !passed,
                "a made request states no hint, places or mask of its own"
            );
            placed.clear();
            pair.decide_over(engine, (prefill, decode), loads, now, request, None, into);
            return;
        }
        // Each side reads the count of the key's requests under the name its session is
        // counted under, as the maker states it and a pair's own decision names it; named
        // under a document that reads the count and under no other.
        let mut names;
        let [prefill_key, decode_key] = if spec.engine().needs().session_in_flight {
            names = [[0; Session::TEXT_LEN]; 2];
            counted().sides(&request.facts, &mut names)
        } else {
            [None; 2]
        };
        // One value for the three lists' records, as a pair's decision
        // takes one for its two.
        let encoders = encoders.unwrap_or_else(|| engine.members_of(self.encoders));
        let pools = [prefill, decode, encoders];
        let read = || engine.worker_verdicts(&request.facts, &pools, loads, now);
        let verdicts = (!passed).then(read).flatten();
        let live = Live::of_front(spec.engine(), clock, now, loads, prefill_key)
            .judged_by(Role::Prefill, verdicts.as_ref());
        request.facts.now_micros = live.now_micros();
        request.facts.budget_micros = super::budget::shown(request.facts.budget_micros);
        // Each side reads the places and mask its host states beside its list; the pass decides
        // the pair over both lists whole, with the prefills and decodes it admits for the
        // items as each side's places.
        let (facts, cx) = (&request.facts, &request.constraints);
        let [prefill_cx, decode_cx] = pair.sides_of(cx);
        // The encoders read their own list's places and vetoes: the
        // request states none of its own here.
        let encode_cx = Constraints {
            places: self.encoders_places,
            stalled: self.encoders_stalled,
            held: self.encoders_held,
            ..*cx
        };
        // A retry leaves every worker of the engines it tried, each of the
        // three lists by its own engines, as a pair's retry does over its
        // two. The pair's pass and the encoders' profile read one list.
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
            // An encode request's trace names its best rows. The thread's scratch may keep a
            // pair's word of its last decision ([`PairLists::decide_sides`]): this states its own.
            buffers.scratch.unread(false);
            let [prefills, decodes] = &mut buffers.rows;
            let (workers, prefill_records) = (prefill.workers(), prefill.records(spec, clock));
            let (decode_workers, decode_records) = (decode.workers(), decode.records(spec, clock));
            let (encode_workers, records) = (encoders.workers(), encoders.records(spec, clock));
            // A request the encode side lays no pass for is its pair's alone
            // ([`EncodeItems::lays_a_pass`]): it runs no encode-profile stage and is asked the
            // pair's word.
            let laid = || items.lays_a_pass(facts.media.holds_pixels());
            let stands = spec.engine().rows_stand_under(facts, laid);
            // The word the lists were asked under is kept for the encoders, which are written
            // behind the host's admission.
            let mut asked_under = 0;
            let prepared =
                |of: &EncoderFacts| of.handoff == crate::store::EncodeHandoff::PreparedInput;
            // Rows are filled with no read of a worker object where all three lists stand and no
            // veto is stated, except for a request the pass may spread (several items, a
            // prepared-input encoder): the spread reads each encoder's count, which such rows lack.
            let live = live.rested_where(stands, |word| {
                asked_under = word;
                (items.keys.len() < 2 || !self.facts.iter().any(prepared))
                    && pair.prefill_stalled.is_empty()
                    && pair.decode_stalled.is_empty()
                    && self.encoders_stalled.is_empty()
                    && prefill_records.stands(workers, word)
                    && decode_records.stands(decode_workers, word)
                    && records.stands(encode_workers, word)
            });
            let (prefills, pool) = prefill_records.write_kept(workers, &live, prefills);
            // The decodes' records read the key's count under their own name and the encoders'
            // under none; under a load limit each side reads its own role's overload verdicts. With
            // neither, all three read one value. Each is written at rest where the prefills' are.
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
            let (decodes, _) = decode_records.write_kept(decode_workers, decode_live, decodes);
            stamp(prefills, decodes, pair.classes, pair.admission);
            // The host's admission was asked between the word's read and
            // this write: where a published state moved meanwhile, the
            // encoders are read whole.
            let moved;
            let encode_live = if encode_live.stands_still(asked_under) {
                encode_live
            } else {
                moved = encode_live.read_whole();
                &moved
            };
            let (rows, _) = records.write(encode_workers, encode_live, &mut buffers.encoders);
            // An encoder's limit of running requests as its registration states it, read from the
            // worker object only where the pass holds a prepared-input encoder to it.
            let limit = |at: usize| {
                let stated = encode_workers
                    .get(at)
                    .and_then(|worker| worker.max_running_requests());
                stated.map_or(u32::MAX, u32::from)
            };
            // One test of the document's word for what a request is asked ahead of the pass, as
            // a pair's decision asks it ([`PairLists::decide_sides`]): its binding's labels and the
            // named signals. A document asking neither, with no admission on, leaves by that test.
            let held;
            let lending;
            // The decode side's part of the request's demand, where the
            // request names its decode by a number on the labels' road:
            // the number then counts the places its host lent that meet it.
            let mut counting = None;
            let lent = if engine.document.asks_ahead {
                // A document that asks ahead and lists no label reads a named signal or names an
                // admission that is on; neither is asked a second word, and a side that reads no
                // signal is lent nothing.
                let labelled = engine.document.holds_labels;
                // The binding is found here once, for a model a labelled binding can take, and lent
                // to the passes behind in place of their lookups ([`Engine::pair_labels_lent`]).
                // A decode number beside no places skips it: the pass declines it under its name.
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
                            // A request with no item reads no encoder: a side its demand
                            // leaves nobody sheds it, as below. No list of the pair is empty here.
                            if let (Some((demand, side)), false) = (judged.1, carries) {
                                placed.clear();
                                let (seed, generation) = (facts.seed, pool.generation);
                                let stage = demand.stage();
                                *into = shed(ShedReason::NoEndpoints, stage, seed, generation)
                                    .of_side(side);
                                return;
                            }
                            // A number counts the decodes its host lent that meet the decode
                            // side's demand, whatever their labels ([`Constraints::counted`]): one
                            // reaching a decode the labels leave out, or past the count, misses.
                            if cx.target_worker.is_some() {
                                judged.0[1].counted = true;
                                let sides = pair_demands(cx.demands, carries);
                                counting = Some(sides.held_by(Role::Decode));
                            }
                            Some(judged)
                        }
                        // The labels left a list nobody.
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
                // Under a document a stage of which reads a named signal, each side that reads
                // one is lent its list's cells for this call.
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
            // A hard demand is judged here for each side it holds, and the pass is handed the
            // places that meet it; the encoders' part is the pass's. On the labels' road it comes
            // judged among the workers the labels left ([`PairPools::part`]).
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
                    // Without items a side the demand leaves nobody sheds the request here, naming
                    // that side; with a list of the pair empty the answer is its pair's own over no
                    // candidate. With items the pass says either, behind the encoders' answers.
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
                    // A number beside no places is the pass's to decline: the demand's cut states
                    // places the decodes' host never lent, so the decode side goes as stated, its
                    // number kept even where a side was left nobody, and declined first there.
                    let [prefill_met, decode_met, encode_met] = met.each_ref();
                    if cx.target_worker.is_some() && decode_cx.places.is_none() {
                        ([prefill_met, &decode_cx, encode_met], demanded)
                    } else {
                        ([prefill_met, decode_met, encode_met], demanded)
                    }
                }
                None => ([&prefill_cx, &decode_cx, &encode_cx], demanded),
            };
            // The pass writes the encoders it placed, and the caller's
            // word of an encoder reads them behind the pick: one at a time,
            // so the two hold the list by a cell.
            let placed = RefCell::new(&mut *placed);
            if spec.engine().reads_session_hit() && !facts.session_key.is_none() {
                // Encoder rows come from PoolRecords::write (copied whole each decision), so no clear is needed.
                let _ = records.stamp_session_hit_fresh(
                    spec.engine(),
                    facts,
                    Phase::Encode,
                    encode_cx,
                    rows,
                );
                buffers.session_hits = stamp_pair_hits(
                    spec.engine(),
                    facts,
                    Some((prefill_records, prefill_cx)),
                    (decode_records, decode_cx),
                    prefills,
                    decodes,
                );
            }
            let (prefills, decodes, rows) = (&*prefills, &*decodes, &*rows);
            // The decision over the two columns of who holds the prompt, on the scratch its road
            // hands it, written into `answer`. The engine keeps a column's entries beside the
            // rows it admits.
            let over_columns = |scratch: &mut Scratch,
                                prefill_column: &[AffinityFacts],
                                decode_column: &[AffinityFacts],
                                answer: &mut Decision| {
                // A sized request's admission step stands here, ahead of every stage, as a pair's
                // does ([`PairStep`]): a step that answers (a ticket or a refusal) is the decision,
                // and no encoder is placed.
                if let Some(answered) = stepped.take(facts, prefill_column, prefill_cx) {
                    placed.borrow_mut().clear();
                    *answer = answered;
                    return;
                }
                let pools = PairPools {
                    prefills,
                    decodes,
                    prefill_signal_cells,
                    decode_signal_cells,
                    prefill_affinity: prefill_column,
                    decode_affinity: decode_column,
                    table: pair.classes.table(),
                    first: pair.classes.first(),
                    // A demand left each side the workers that meet it.
                    part,
                };
                let encode = EncodePool {
                    encoders: rows,
                    signal_cells,
                    facts: self.facts,
                    prefill_classes: self.prefill_classes,
                    // What each encoder states for a demand, as its list
                    // keeps it: read where the encode side states one.
                    demands: records.demand_facts(),
                    limit: Some(&limit),
                    ..EncodePool::default()
                };
                // On the labels' road a number counts the decodes its host lent that meet the
                // decode side's demand, whatever their labels ([`Scratch::count_meeting`]); the
                // pass holds them to the decodes it admits.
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
                    facts, &pool, pools, encode, items, prefill_cx, decode_cx, encode_cx, unmet,
                    scratch, placed, answer,
                );
                // An encode request states what its prefill holds of it, as a pair does, where its
                // own profile reads who holds the prompt at the prefill phase or its step sizes it:
                // a count crediting a remainder then takes its prefill's send less what that holds.
                if stepped.sizes()
                    || (engine.needs_for_phase(Phase::Prefill).affinity
                        && engine.encode_states_prefill(facts.model))
                {
                    let column = Feed::Column(prefill_column);
                    overlap::state(answer, column, facts, spec.block_size());
                }
                let decision = &*answer;
                // Each side shadow an entry lent room for is asked here, behind the pass, under
                // the constraints and scratch the pair's decision left; none where the pass decided
                // no pair or its binding names no side's shadow (one read of the scratch says so).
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
            // Behind the pick, each side's record keeps where the prompt went, as a pair's does:
            // nowhere where the caller cannot send to an encoder placed. Each encoder place is
            // asked once, ahead of the first target.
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
            // Each side is handed its own list's column of who holds the prompt, as at a pair's
            // first decision; the road that asks each side's tree is its own instance.
            if TREES {
                *into = overlap::decide_in_trees(
                    &engine.affinity,
                    spec,
                    facts,
                    Some(|| listed(prefill, prefill_records)),
                    || listed(decode, decode_records),
                    &mut buffers.columns,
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
                &mut buffers.columns,
                &mut buffers.scratch,
                sends,
                over_columns,
                // An encode request turns nothing in its pick here.
                |_, _, _, _| {},
                into,
            );
        };
        BUFFERS.with(|buffers| match buffers.try_borrow_mut() {
            Ok(mut buffers) => {
                buffers.scratch.no_whole_sides();
                if spec.engine().reads_session_hit() && !facts.session_key.is_none() {
                    clearing_session_hits(&mut buffers, |b| decide(b, into));
                } else {
                    decide(&mut buffers, into);
                }
                // The word that a decision's picks take no turn of a list
                // goes back with the buffers, as a pair's does
                // ([`pair::Turnless`]).
                buffers.scratch.turnless([false; 2]);
            }
            // A stage asked for a decision from inside its own, on this
            // thread: that decision takes buffers of its own, and its word
            // of a shed is kept for its call ([`said_apart`]).
            Err(_) => {
                let mut own = Buffers::default();
                decide(&mut own, into);
                said_apart(&own.scratch);
            }
        });
        // The thread's list goes back for its next retry.
        if let Some(tried) = tried {
            single::TRIED.set(tried);
        }
    }
}

impl InProcess {
    /// One encode request's decision over its host's three lists ([`WorkerLists::Encode`]): the
    /// pair, with its pick's lease issued as at a pair's first decision, and the encoders of
    /// `items` into `placed`; also whether the request stated the later decode, which a guard
    /// holds the answer by. `clock` is read once, to date the decision; the load reports read
    /// are a pair's first decision's ([`RequestMaker::loads`]). No lease is issued for an
    /// encoder and no stage is told of one. A shed is counted by reason and name as at
    /// [`InProcess::decide_at`]. Each side shadow a binding names is asked once behind the
    /// decision, over the workers its live side read, and counted as [`Self::shadow_counts`]
    /// says, once for each decision the pair's profiles made.
    ///
    /// # Invariants
    ///
    /// - A request held to wires is declined under their name where a worker of its pair's lists
    ///   is dialed on a wire it does not state; its items go to encoders on a stated wire.
    /// - A request with items is declined so too where the list holds encoders and none is on a
    ///   stated wire. A request with no item reads no encoder's wire.
    /// - A request stating the later decode is declined under `decode-later` where it asks images
    ///   of its decode, or has references beside an image or video ([`EncodeItems::references`]).
    /// - A request stating the later decode, with items and a demand of vision or of a way of
    ///   processing references ([`Constraints::demands`]), is declined so too; neither reads lists.
    /// - Where an item finds no encoder behind the pick, the request is turned away and each side
    ///   shadow due is counted as skipped, as beside a pair that was shed.
    ///
    /// # Errors
    ///
    /// [`DecisionRefused::PairSide`] for a request of any phase but
    /// `Prefill`, and for a maker that hands other lists than an encode
    /// request's three. [`DecisionRefused::Faulted`] where the decision
    /// panicked. `placed` is left empty where no decision is made.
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
        // The document is let go ahead of the answer's making, as a pair's
        // entry lets it go ([`Self::decide_at`]).
        drop(document);
        decided?;
        // A decision that was made wrote its answer.
        let (answer, later) = whole.ok_or(DecisionRefused::Faulted)?;
        // Rebuilt from the room's parts, so the decision is copied out of the room once: handed
        // on whole, the room was copied at each move its host made (four moves: 61 instructions).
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
    /// [`InProcess::decide_encode_at`] with nothing its host hears of later: no lease is issued,
    /// no id is taken and no stage is told. For a host that files the pick's lease itself, as
    /// [`Self::decide_without_lease`] is for a single request and a pair, under this value's
    /// document. The wires' test stands in it; the admission is asked at each call where a
    /// binding of the model names one that is on ([`asked_of_its_admission`]).
    ///
    /// `sides` takes what each side's shadow says (the prefill's, then the decode's) where its
    /// binding names one, asked right behind the pass ([`decide`]); the caller counts them once its
    /// filing of the leases stands, a shed's too ([`Self::count_sides`]). `asker` is a
    /// controller's word ([`Asker`](super::hold::Asker)): the frame's body size
    /// (`DecideRequest.body_tokens`), its ticket, and whether its gateway holds requests.
    ///
    /// # Invariants
    ///
    /// - A limit of tokens charges the request the asker's body size at its first ask; a caller
    ///   that hands no asker has its request take no step under `enforce`.
    /// - A request of a band an admission holds takes the pair's step by the asker's word: a
    ///   ticket or a refusal is its answer, and no encoder is placed.
    /// - A part that books is kept under the request's seed behind the decision
    ///   ([`decided_unfiled`]); the controller files the lease and moves the booking under it.
    /// - Under a limit of tokens, a request with an asker is charged by the step keeping its
    ///   charge's word, which waits with the thread under no seed ([`decided_keeping`]).
    /// - A pass that ends ahead of its pair, or a document naming no shadow, leaves `sides` as it
    ///   was; a caller that lends none has no side asked.
    ///
    /// # Errors
    ///
    /// As [`InProcess::decide_encode_at`].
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
        #[cfg(test)]
        let maker = &super::Handed(maker);
        self.over_three(maker, None, placed, |lists, request, loads, placed| {
            // A controller's frame is cut here, ahead of its admission.
            self.cut_asked(request, asker);
            let sends_to = |target: &_| maker.sends_to(target);
            let encoder = |place| maker.sends_to_encoder(place);
            let token_key = |page| maker.token_key(page);
            let counted = || maker.session_counted_under();
            // The room for the sides' shadows is the caller's, lent on
            // under a document that names a shadow, with what the request
            // lends a side's shadow profile.
            let spec = &self.document.spec;
            let lends: Lends<'_> = &|shadow| maker.shadow_ring(spec, shadow);
            // The decision below asks no admission: a first decision is
            // asked here, as a pair's is at this thread's entry, for a
            // request of a model a binding of which names an admission.
            if asks_its_admission(self, lists, &request.facts) {
                // Under a document that states a limit of tokens, a controller's request is
                // charged by the step that keeps the word of its charge, and is decided out of
                // line with that word.
                if let Some(asker) = asker.filter(|_| self.document.settles) {
                    let room = sides
                        .filter(|_| self.document.any_shadow)
                        .map(|said| (said, lends));
                    let calls = (token_key, sends_to, encoder, counted);
                    let (by, of) = ((self, lists, loads, now), (request, items, placed, room));
                    return decided_keeping(by, of, calls, asker);
                }
                // The ask reads a copy: the decision's own items are
                // lent to no call, and stay where the pass keeps them.
                let copy = items;
                let asked = (&copy, Entry::Unleased);
                match asked_of_its_admission(self, lists, request, asked, loads, None, asker, now) {
                    Step::Go => {}
                    // Answered as a pair is: no encoder is placed.
                    Step::Answer(refused) => {
                        placed.clear();
                        return refused;
                    }
                    // A part that booked beside an asker's word is kept
                    // behind the decision, out of line: this pass keeps
                    // no place for it across its decision.
                    Step::Booked(booked) => {
                        let room = sides
                            .filter(|_| self.document.any_shadow)
                            .map(|said| (said, lends));
                        let calls = (token_key, sends_to, encoder, counted);
                        let (by, of) = ((self, lists, loads, now), (request, items, placed, room));
                        return decided_unfiled(by, of, calls, booked);
                    }
                }
            }
            let room = sides
                .filter(|_| self.document.any_shadow)
                .map(|said| (said, lends));
            // The decision's room is this entry's own, which answers a
            // value.
            let mut decision = undecided();
            let into = &mut decision;
            decide(
                self, lists, request, items, loads, placed, now, token_key, sends_to, encoder,
                counted, room, None, NoStep, into,
            );
            debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
            decision
        })
    }

    /// [`InProcess::decide_encode_at`] under this value's document, for a caller that keeps the
    /// answer's room and reads that document behind the decision, as the placing call does. The
    /// answer and whether the request stated the later decode go into `whole`, which the caller
    /// hands empty and only a decision fills ([`Self::decide_into`]).
    ///
    /// `late` is the request as the engine's own call made it, and is `maker` itself: the request
    /// is asked of its admission at that call's first ask alone ([`asked_of_its_admission`]), and
    /// the lists are read where they stand ([`Self::over_three`]). With no `late` (a host's own
    /// maker) each call is a first ask, and a shed is counted here by reason and name.
    pub(super) fn decide_encode_into(
        self,
        maker: &impl LendsLists,
        items: EncodeItems<'_>,
        placed: &mut EncodePlaced,
        clock: impl FnOnce() -> Instant,
        late: Option<&Made<'_, '_>>,
        whole: &mut Option<(DecideOutcome, bool)>,
    ) -> Result<(), DecisionRefused> {
        self.over_three(maker, late, placed, |lists, request, loads, placed| {
            // A maker's request is cut here: the engine's own call makes
            // its request in the band that it made, cut already.
            if late.is_none() && self.cuts_bands() {
                self.cut_made(request, true);
            }
            let later = request.constraints.decode_later;
            let sends_to = |target: &_| maker.sends_to(target);
            let encoder = |place| maker.sends_to_encoder(place);
            let token_key = |page| maker.token_key(page);
            let counted = || maker.session_counted_under();
            let spec = &self.document.spec;
            let lends = |shadow| maker.shadow_ring(spec, shadow);
            // The answer is built in the caller's room, as a pair's is.
            let answer = &mut whole.insert((unanswered(), later)).0;
            decided(
                self,
                lists,
                request,
                items,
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
            // A host's own maker is handed the room's decision as it stands, so its shed is counted
            // here; the engine's own call counts its answer at its door. Counted at the entry, the
            // host copied the answer once more (15 to 28 instructions a decision).
            if let (None, Decision::Shed(shed)) = (late, &answer.decision) {
                self.object.count_shed(shed.reason, shed.emptied_by);
            }
        })
    }

    /// The request `maker` makes, decided by `decide` over the three lists it hands, with the
    /// load reports a pair's first decision reads ([`Self::loads_read`]), under the engine's
    /// catch. Another phase than `Prefill`, or other lists, is refused as a side sent on its own;
    /// `placed` is left empty where no decision is made. A `late` handed is `maker` itself (a
    /// debug build checks), and its lists are read where they stand ([`super::made::Made::lists`]).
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
        // A refusal, and a decision that panicked, leave no key placed.
        if decided.is_err() {
            placed.clear();
        }
        decided
    }
}
