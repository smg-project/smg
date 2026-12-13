//! An encode request's decision over three lists of records written for
//! it: its pair and the encoder of each of its media items, in the one call
//! the engine decides them in
//! ([`Engine::decide_encode_pair`](crate::engine::Engine::decide_encode_pair)).
//!
//! No affinity column stands beside the encoders. A ring lent for the
//! items ([`EncodeItems::ring`]) places an item that carries its text
//! where that ring's walk reaches among the encoders offered, where the
//! encode profile reads that ring and its lender places what it is
//! asked. Every other item is placed as with no ring lent: an encode
//! profile's stage that places by a ring places it by its own.
//!
//! **A binding's labels.** A request whose binding lists `labels`
//! is held to them a list at a time, ahead of its demand
//! and of the engine's pass ([`EncodeLists::held_to_labels`]): each side
//! of its pair as a pair's own is ([`PairLists::carrying`]), and its
//! encoders to the places of their list whose worker carries every label.
//! A list the labels leave nobody sheds the request with no endpoint
//! under the labels' name: the prefills' first, then the decodes', then
//! the encoders', whose shed names no side. A request with no item takes
//! no encoder, and no encoder's labels shed it. A request that names its
//! decode by a number is declined by the pass under the number's name,
//! as under any binding.
//!
//! **Named signals.** Under a document a stage of which reads a named
//! signal, each of the three sides whose profile reads one is lent its own
//! list's signal cells, of the snapshot the decision holds
//! ([`signals::three`]). The decode asked again is a pair's
//! ([`PairLists::decide`]) and is lent as one.
//!
//! **Who holds the prompt.** Each side of the pair is handed its own
//! list's column and writes its pick behind the decision, as a pair's
//! first decision does ([`overlap::decide_by_columns`]).
//!
//! **The entries.** A host asks through
//! [`InProcess::decide_encode_at`]: the three lists' decision, with the
//! pair's lease a pick is issued. No lease is issued for an encoder.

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
    overlap,
    pair::{
        listed, said_apart, sides_under, stamp, tried_engines, unanswered, undecided, Buffers,
        NoStep, PairLists, PairStep, Room, StepBy, BUFFERS,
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

/// An encode request's three lists as their host lends them for one
/// decision: the pair's two lists, the encoders with their cell, and what
/// the encode side reads of the workers beside their records. A decision names each placed
/// key's encoder by its place in the encoder list, so the host finds it
/// with no lookup by id.
///
/// What a worker takes is its host's word. The engine holds every encoder
/// and every decode to the `vision` its host said with the list
/// ([`FixedFacts::vision`](crate::engine::view::FixedFacts::vision)) and
/// applies no rule of a runtime's own: a host that holds only some of its
/// decodes to a label says of the others that they take images.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct EncodeLists<'a> {
    /// The pair's two lists, with their pair classes and the host's reads
    /// of its admission.
    pub pair: PairLists<'a>,
    /// The encoders.
    pub encoders: LentList<'a>,
    /// The places of the encoder list the request may take, ascending,
    /// each once; `None` for every place. The request's own fact and no
    /// veto of a worker, stated as the pair's are
    /// ([`PairLists::prefill_places`]): an item is placed on an encoder at
    /// one of them under any document, and a prefill that only other
    /// encoders hand to is not the pair's. A place past the list's end
    /// names no encoder.
    pub encoders_places: Option<&'a [u32]>,
    /// The places of the encoder list a standing veto of the host masks,
    /// ascending, each once; empty for none ([`Constraints::stalled`]). The
    /// encode side reads them as a single request's list reads its own. A
    /// place past the list's end names no encoder and is passed by without
    /// a word: a host's standing veto may name a place of an older list.
    pub encoders_stalled: &'a [u32],
    /// The places of [`Self::encoders_stalled`] a hold of the host stands
    /// on, which no rule lifts ([`Constraints::held`]). A place past the
    /// list's end is passed by here too.
    pub encoders_held: &'a [u32],
    /// What the encode side reads of each encoder beside its record, by its
    /// place in the encoder list
    /// ([`EncodeClasses::encoder_facts`](crate::engine::EncodeClasses::encoder_facts)).
    pub facts: &'a [EncoderFacts],
    /// The encode class each prefill names, one entry a prefill, by its
    /// place in the prefill list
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
    /// One decision for an encode request at `now`: its pair, and the
    /// encoder of each key of `items`, which `placed` takes. One record is
    /// written for each worker of the three lists, in its list's order, as
    /// the workers stand at the call, with `loads` as a pair's decision
    /// reads them; the pair's records are stamped as a pair's
    /// ([`PairLists::decide`]). Whether an encoder or a decode takes images
    /// is on its record as its host lends it with the list
    /// ([`LentList::facts`]).
    ///
    /// `engine` decides it: under its document, on its clock, and over its
    /// own value of each of the three lists, which it asks of the list's
    /// cell.
    ///
    /// `request` is the pair's, as its host made it for the prefill phase.
    /// This call's instant is written into its facts: `now` on the engine's
    /// clock.
    ///
    /// A request that states no budget is decided with the widest one
    /// written into its facts too, as a pair's is ([`PairLists::decide`]).
    ///
    /// These lists are narrowed by no subset hint, and a request's own
    /// places and its own mask name places of no one list: a request that
    /// states one of these is shed or declined as its pair answers it
    /// ([`PairLists::decide`]), and no key is placed.
    ///
    /// A request that states a hard demand
    /// ([`Constraints::demands`]) is held to it a list at a time. An
    /// encoder takes the media of a request that carries items: the
    /// encoders are then held to the runtime and the media's demands
    /// ([`Demands::beside_pair`]), and the pair's two sides to the rest,
    /// each as its role is held to it ([`Demands::beside_encoders`],
    /// [`Demands::held_by`]). A request with no item takes no encoder: its
    /// pair's sides are held as a pair's own, and no encoder is judged.
    ///
    /// Each side of the pair is held ahead of the engine's pass, as a
    /// pair's own request is a side at a time: it is held to the places
    /// whose worker meets its part of the demand, among the places its
    /// host states for it, and a side left nobody sheds the request with
    /// no endpoint under the stage of the demand that took its last
    /// worker, the prefills' first. Where the pair's other list holds no
    /// worker, the request is shed as its pair alone is: one side alone
    /// is no pair, and the engine answers over no candidate, for the side
    /// of the list with no worker. The encoders' part is the pass's own
    /// to keep, in its one test of an encoder: one that fails a part of
    /// it is no member of its class, and what the encoders lack is named
    /// in the pass's order, a demand's part with the request's own facts
    /// ([`Engine::decide_encode_pair`](crate::engine::Engine::decide_encode_pair)).
    /// So no encoder is shed under a demand's own stage. Three answers for
    /// the encoders stand ahead of a side's: a gap of their membership,
    /// none open, a saturated fleet. The pass says a side's stage behind
    /// them and ahead of the encoders' `places` answer, and no key is
    /// placed.
    ///
    /// One side of the pair
    /// alone is no pair, and the engine says so behind the encoders: a
    /// request that no encoder is ready for is shed under the encode side's
    /// stage. For a request with items, facts or classes of another length
    /// than their list are declined by the engine under the column's name:
    /// a request with none reads neither.
    ///
    /// Each list's host may hold the request to places of that list: the
    /// pair's two ([`PairLists::prefill_places`],
    /// [`PairLists::decode_places`]) and the encoders'
    /// ([`Self::encoders_places`]). Each side of the pair is decided among
    /// its own, of which the engine keeps the workers it admits for the
    /// items, and each item's encoder is one at the encoders' places. A list
    /// whose places name workers and none that takes the request, though a
    /// worker outside them does, sheds it under the places' name, and no
    /// key is placed: the request is held off every worker that takes it.
    /// A side's places are its host's, or the ones its demand leaves, and
    /// the encoders' are their host's alone. A gap of
    /// the pairs' membership the engine's pass reads (`ec-compatible`,
    /// `decode-vision`) is answered ahead of every list's places.
    /// Places that name no worker of a list are no such case. Such places
    /// of a side shed the request as they shed its pair alone, and such
    /// places of the encoders shed it as a list with no open encoder does.
    ///
    /// Each side of the pair reads the places its host's standing vetoes
    /// mask and hold beside that side's list
    /// ([`PairLists::prefill_stalled`], [`PairLists::decode_stalled`]),
    /// numbered the same way. A side whose host states none reads no mask.
    /// A side whose profile shows its rows to a plugin is declined beside
    /// a mask, under the stage `written-rows`.
    ///
    /// The encoders read their own list's vetoes the same way
    /// ([`Self::encoders_stalled`], [`Self::encoders_held`]). A stage of
    /// the encode profile reads the two numbered with the rows it is
    /// handed: by the list where the engine asks which encoders are open,
    /// and with the encoders offered where a key is placed. The mask is
    /// the health filter's to read, as a single request's is: under a
    /// profile that lists it, a masked encoder is turned away as one that
    /// is not ready is. It takes no key, a prefill whose class's encoders
    /// are all masked is not admitted, and with every encoder masked the
    /// request is shed as with none ready. No rule of the encode side
    /// lifts a veto, so a hold answers as a mask does. A profile that
    /// lists no health filter reads no mask. No mask is written into an
    /// encoder's record: an encode profile that shows its rows to a plugin
    /// is declined for a request with items, under the stage
    /// `encode-scope`, with a veto as without.
    ///
    /// A side of the pair whose phase reads affinity is handed its own
    /// list's column of who holds the prompt. Behind a pick the profile is
    /// told of, that side's record of sent prefixes keeps where the prompt
    /// went, as at a pair's first decision ([`PairLists::decide`]).
    ///
    /// No lease is issued here and no stage is told of one: the engine's
    /// entry issues the pair's
    /// ([`InProcess::decide_encode_at`](super::InProcess::decide_encode_at)).
    /// A request held to wires is not declined here: that entry tests the
    /// lists' wires ahead of this call. The decision itself leaves out an
    /// encoder dialed on none of them.
    ///
    /// Under a document that turns an admission on, a request of a model
    /// a binding of which names one that is on is asked of its binding's
    /// admission ahead of the decision, as a pair is at its lists' own
    /// decision ([`PairLists::decide`]). A request of a model whose
    /// bindings name none is asked nothing, by the word of its prefills'
    /// list (`decision::asks_its_admission`). No call says here that it
    /// decides again, so each call is charged and judged once. A request
    /// that a limit in `enforce` refuses is answered with the limits'
    /// shed, and `placed` is left empty.
    ///
    /// Under a document that states a priority or reads one the call cuts
    /// the band in the request's facts to its tenant's cap, ahead of that
    /// ask, as a pair's lists do ([`PairLists::decide`]). Each call whose
    /// band it lowers is counted, on a first attempt.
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
        // The decision below asks no admission, and declines no request
        // ahead of its pass: the ask stands here, for a request of a model
        // a binding of which names an admission. A request that is sized
        // by its prefills' column is judged inside that decision, on a
        // road of its own, and the ask says which request is.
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
            NoStep,
            &mut decision,
        );
        debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
        decision
    }

    /// [`Self::decide`] for a request that takes its admission step inside
    /// its decision, under the load limits and over the road of `sized`
    /// ([`asked_sizing`]). The request is sized by its prefills' column, as
    /// the placing call sizes it ([`decided`]): the two entries count one
    /// request alike. The limits charge it first, and the shed of a request
    /// that a limit in `enforce` refuses is its answer.
    ///
    /// This entry issues no lease whose word would end a booking, and keeps
    /// none, as a pair's lists do ([`PairLists::decide`]). Under
    /// `count-only` the step is taken once, at the request's estimate
    /// ([`once`](super::hold::once)). What it books stands through the
    /// decision and ends behind it. A decision that is declined ahead of
    /// its columns takes the step behind it, at the whole prompt. Load
    /// limits under `enforce` take no step here.
    ///
    /// Out of line and cold, with a closure of its own: no other request
    /// runs its copy of the decision.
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

    /// The lists as the labels of the request's binding hold them, each to
    /// the workers that carry every one: each side of the pair among the
    /// places its host states ([`PairLists::carrying`]), and the encoders
    /// among theirs, by their list's own cut
    /// ([`PoolRecords::carrying_among`]). `lists` and `kept` are each
    /// list's: the prefills', the decodes', the encoders'. `mask` is that
    /// of the binding the request takes, as a pair's is: the pass finds it
    /// ahead of this road
    /// ([`Engine::pair_labels_lent`](crate::engine::Engine::pair_labels_lent)),
    /// and a request whose binding lists no label does not come here.
    /// `Ok(None)` where a list of the pair holds no worker: the lists then
    /// stand as they are.
    ///
    /// `Err` names what the labels left nobody: a side of the pair, the
    /// prefills' first, or with `None` the encoders. `items` says whether
    /// the request carries items. One with none takes no encoder, and the
    /// encoders stand as their host stated them. So they do where that
    /// host already holds them to no place and over a list of no encoder:
    /// each reads what it reads under any binding.
    ///
    /// Cold and out of line: asked for a request whose own binding lists a
    /// label. A request of a binding that lists none runs none of it, and
    /// neither does one under a document that lists no label, whatever it
    /// states.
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

    /// The request's constraints as each of the three lists reads them
    /// under the hard demand it states: the prefills', the decodes', the
    /// encoders'. Each side of the pair is held to the places whose worker
    /// meets what the side is held to, among the places its host states
    /// ([`PairLists::sides_meeting`]): `kept` takes the places of each side
    /// that is judged, the prefills' first. The two sides state no demand:
    /// theirs is judged here.
    ///
    /// `items` says the request carries items. An encoder then takes its
    /// media: the encoders are held to the runtime and the media's demands
    /// ([`Demands::beside_pair`]), and the pair's sides to the rest
    /// ([`Demands::beside_encoders`]). No encoder is judged here: the
    /// encoders' constraints state their part of the demand, and the
    /// engine's pass keeps it in its one test of an encoder. A request
    /// with no item takes no encoder: its pair's sides are held as a
    /// pair's own, and the encoders state no demand.
    ///
    /// With them comes the demand that left a side of the pair nobody,
    /// the prefills' first, where one did, and that side. Each side's
    /// constraints are then the request's own less its demand, with no
    /// list's places or mask, as a pair's records are handed them: they
    /// are read for a list of the pair that holds no worker alone. The
    /// decode's state no number of the request's either: the demand
    /// answers there, and no number is declined for the places it took.
    /// Out of line: its code stays off the path of a request that states
    /// no demand.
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
            // A side the demand left nobody has no pair's decision to count
            // a number: the decode's side states none here. Beside the
            // places the demand took, the pass would decline that number
            // ahead of the demand's own answer.
            Err(unmet) => {
                let unnamed = Constraints {
                    target_worker: None,
                    ..spent
                };
                ([spent, unnamed, encode_cx], Some(unmet))
            }
        }
    }

    /// [`Self::decide`] over the engine's values of the pair's two lists,
    /// which its caller asked of their cells, and of the encoders' where
    /// its caller read it. The encoders' cell is else asked here, behind
    /// every answer that reads no row of an encoder: a decision fills no
    /// cell it does not read. `sends_to` says whether the request's caller
    /// sends it to a target of the pick: each side's record of sent
    /// prefixes is written for the first target it takes, as a pair's is
    /// ([`overlap::decide_by_columns`]). `sends_to_encoder` says the same
    /// of an encoder the decision placed, by its place in the encoders'
    /// list: the record is written for no target where the caller sends to
    /// one of them no more, since it then sends the request to no target
    /// of the pick.
    ///
    /// `counted` says where a worker's object counts the requests of the
    /// request's session key ([`RequestMaker::session_counted_under`]). It
    /// is asked under a document one of whose stages reads that count. Each
    /// side of the pair then reads it under the name of the side's own
    /// session, as a pair's own decision does. The encoders' records read
    /// it under no name: an item goes by its side's policy, whatever the
    /// request's key. Every entry hands its maker's word, and the lists' own
    /// decision, which holds no maker, the key's own text ([`Self::decide`]).
    ///
    /// `room` is what an entry lends for its pair's side shadows
    /// ([`Room`]). Each side's shadow is then asked right behind the
    /// engine's pass, under the constraints the pass decided its pair
    /// under, which the pass's own buffers keep ([`sides_under`]). The pass
    /// is handed nothing for it. What each said is left in the room. An
    /// entry that lends none asks none, and pays one test of its room.
    ///
    /// The shadows are held against the pass's answer. Where a key finds no
    /// encoder behind its pair's pick, that answer is the key's shed, and
    /// each side that is due is said as skipped, as beside a pair that was
    /// shed.
    ///
    /// An answer made ahead of the pass's pair decision asks no side's
    /// shadow, as a pair's refusal ahead of its profiles asks none: a
    /// decline or a shed of the encode side, a hard demand that left a side
    /// nobody, and what these lists hand to their pair's own decision to
    /// refuse (a subset hint, or places or a mask of the request's own).
    /// A limit stands among them. Over a list of the pair that holds no
    /// worker, an encode request that states a subset hint, places or a
    /// mask of its own, or a hard demand that leaves a side nobody, is
    /// answered as its pair alone and counts no side. A pair's own request
    /// there counts each side as skipped.
    ///
    /// The decision is written into `into`, which the caller lends, as a
    /// pair's is into its room ([`PairLists::decide_sides`]): each road
    /// here writes it once, and the thread's buffers answer nothing.
    ///
    /// `stepped` is the admission's step of a request that is sized by its
    /// prefills' column, taken where the pass is handed that column, ahead
    /// of every stage, as a pair's is ([`PairStep`]). A step that answers
    /// is the decision, and no encoder is placed. Every other request
    /// hands [`NoStep`], and its pass holds no instruction of the step.
    #[expect(
        clippy::too_many_arguments,
        reason = "a pair's inputs, the encode side's, the admission's step and the decision's room"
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
        mut stepped: impl PairStep,
        into: &mut Decision,
    ) {
        let (spec, clock) = (&engine.document.spec, &engine.clock);
        // The engine as its pair's side shadows take it: the name stands
        // for the document's engine inside the decision below.
        let loaded = engine;
        let pair = &self.pair;
        // A hard demand is judged below for each side of the pair that it
        // holds, and kept by the pass for the encoders. What these lists do
        // not decide beside it is the pair's to answer: a subset hint, and
        // places or a mask of the request's own.
        let demanded = !request.constraints.demands.is_none();
        if left_to_its_pair(&request.constraints) {
            placed.clear();
            pair.decide_over(engine, (prefill, decode), loads, now, request, None, into);
            return;
        }
        // The name each side of the pair reads the count of the key's
        // requests under, as a pair's own decision names it. It is the one
        // its side's session is counted under, as the request's maker
        // states it. Named under a document that reads the count and under
        // no other, by the one function that names a pair's sides.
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
        let verdicts = engine.worker_verdicts(&request.facts, &pools, loads, now);
        let live = Live::of_front(spec.engine(), clock, now, loads, prefill_key)
            .judged_by(Role::Prefill, verdicts.as_ref());
        request.facts.now_micros = live.now_micros();
        request.facts.budget_micros = super::budget::shown(request.facts.budget_micros);
        // Each side reads the places and the mask its host states beside
        // its list. The engine's pass decides the pair over both lists
        // whole, with the prefills and the decodes it admits for the items
        // as each side's places.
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
            // An encode request's trace names its best rows. The thread's
            // scratch keeps the word of its last decision, which a pair's
            // may have been ([`PairLists::decide_sides`]): this one states
            // its own.
            buffers.scratch.unread(false);
            let [prefills, decodes] = &mut buffers.rows;
            let (workers, prefill_records) = (prefill.workers(), prefill.records(spec, clock));
            let (decode_workers, decode_records) = (decode.workers(), decode.records(spec, clock));
            let (encode_workers, records) = (encoders.workers(), encoders.records(spec, clock));
            // The rows are filled with no read of a worker object where
            // the three lists are wholly available and the host states no
            // veto beside any. A request the encode side lays no pass for
            // is its pair's alone ([`EncodeItems::lays_a_pass`]): it runs
            // no stage of the encode profile, and is asked the pair's word.
            // The engine asks which only where a binding answers: the one
            // the request takes, as its decision finds it. The word
            // the lists were asked under is kept for the encoders, which
            // are written behind the host's admission. A request the pass
            // may spread is read from the objects all the same: it states
            // several items, and an encoder hands a prepared input on. The
            // spread takes the encoders by their count of requests under
            // every profile, and a row filled so states no count.
            let laid = || items.lays_a_pass(facts.media.holds_pixels());
            let stands = spec.engine().rows_stand_under(facts, laid);
            let mut asked_under = 0;
            let prepared =
                |of: &EncoderFacts| of.handoff == crate::store::EncodeHandoff::PreparedInput;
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
            // The decodes' records read the key's count under their own
            // name, and the encoders' under none. A request that names no
            // count reads its three lists by the one value. Each is
            // written at rest where the prefills' are.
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
            // An encoder's limit of running requests, as its registration
            // states it: the worker object's own, read in place where the
            // pass holds an encoder of a prepared input to it, and for no
            // other request.
            let limit = |at: usize| {
                let stated = encode_workers
                    .get(at)
                    .and_then(|worker| worker.max_running_requests());
                stated.map_or(u32::MAX, u32::from)
            };
            // One test of the document's word for the two things a request
            // is asked ahead of the engine's pass, as a pair's decision asks
            // it ([`PairLists::decide_sides`]). Under a document a binding
            // of which lists labels, a request whose model such a binding
            // can take, by its prefill list's own word
            // ([`PoolMembers::asks_ahead`]), has its own binding found
            // here, and takes the labels' road where that binding lists a
            // label: each of its lists is held to the workers that carry
            // the labels ([`Self::held_to_labels`]), and its demand is
            // judged among the places they left. The binding found is lent
            // to the pass behind, which so runs no lookup of its own. Under
            // a document a stage of which reads a named signal, each of the
            // three sides that reads one is lent its list's cells for this
            // call. A document that asks neither and names no admission
            // that is on leaves by the one test with nothing made, and what
            // follows is then a request's path as it stood under any
            // document.
            let held;
            let lending;
            // The decode side's part of the request's demand, where the
            // request names its decode by a number on the labels' road:
            // the number then counts the places its host lent that meet it.
            let mut counting = None;
            let lent = if engine.document.asks_ahead {
                // A document that asks a word ahead and lists no label
                // reads a named signal, or names an admission that is on.
                // Neither is asked a second word: a side that reads no
                // signal is lent nothing.
                let labelled = engine.document.holds_labels;
                // The request's own binding is found here, once, and
                // stated for the passes behind
                // ([`Engine::pair_labels_lent`](crate::engine::Engine::pair_labels_lent)).
                // Its labels hold the three lists, and the engine's pass
                // and the pair's decision inside it take it by the thread's
                // word in the place of a lookup each. A request whose
                // binding lists no label takes no road. One that names its
                // decode by a number beside no places is declined by the
                // engine's pass under the number's name, whatever its
                // binding: its labels are not asked, and nothing is looked
                // up for it here.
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
                            // A request with no item reads no encoder: a
                            // side its demand leaves nobody sheds it, as
                            // below. Neither list of the pair is empty on
                            // this road.
                            if let (Some((demand, side)), false) = (judged.1, carries) {
                                placed.clear();
                                let (seed, generation) = (facts.seed, pool.generation);
                                let stage = demand.stage();
                                *into = shed(ShedReason::NoEndpoints, stage, seed, generation)
                                    .of_side(side);
                                return;
                            }
                            // A number goes on counting the decodes its
                            // host lent, whatever their labels, as a
                            // labelled pair's does. The decode's side says
                            // so ([`Constraints::counted`]), and the
                            // places are stated to the decision's scratch
                            // below, held to that side's part of the
                            // request's demand. So a number that reaches a
                            // decode the labels leave out, or goes past
                            // the count, misses its worker.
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
            // A hard demand the request states is judged here for each side
            // of the pair that it holds, and the engine's pass is handed the
            // places that meet it. The encoders' part is the pass's to keep.
            // A request that states none pays one test. A request of the
            // labels' road comes with its demand judged, among the workers
            // its labels left: its sides are a part of their lists where it
            // states one, as any encode request's are ([`PairPools::part`]).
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
                    // A request with no item reads no encoder: a side its
                    // demand leaves nobody sheds it here, as its pair alone
                    // is shed, and the shed names that side. One list alone is
                    // no pair, whatever the demand left of the other: the
                    // answer is then its pair's own over no candidate, under
                    // the constraints its judge hands for such a side. With
                    // items the pass says either, behind its answers for the
                    // encoders.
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
                    // A number beside no places is the pass's to decline, as
                    // a pair's is ([`Constraints::target_worker`]). The
                    // demand's cut states places that the decodes' host
                    // never lent, and the number would count them: the pass
                    // is handed the decode side as its host stated it. That
                    // side keeps its number where a demand left a side
                    // nobody too, so this number is declined first there.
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
            // The decision over the two columns of who holds the prompt, on
            // the scratch its road hands it, written where that road keeps
            // it (`answer`). The engine keeps a column's entries beside the
            // rows it admits.
            let over_columns = |scratch: &mut Scratch,
                                prefill_column: &[AffinityFacts],
                                decode_column: &[AffinityFacts],
                                answer: &mut Decision| {
                // The admission's step of a request that is sized by its
                // prefills' column stands here, ahead of every stage, as a
                // pair's does ([`PairStep`]). A step that answers is the
                // decision: a ticket or a refusal, and no encoder.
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
                // The places a number counts on the labels' road: the
                // decodes its host lent that meet the decode side's part of
                // the demand, whatever their labels, written where the
                // decision reads them ([`Scratch::count_meeting`]). The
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
                // An encode request states what its prefill holds of it, as
                // a pair does: its first target is that prefill, and the
                // prefills' column is the one this decision was given.
                // Stated where the request's own profile reads who holds
                // the prompt at the prefill phase, in every band: a count
                // that credits a remainder then takes its prefill's send
                // less what that worker holds. A request that its step
                // sizes is such a request by its sizing, and pays no test
                // of the two words. The document's own word of that
                // profile stands ahead of the model's lookup, in a call
                // that stands out of line.
                if stepped.sizes()
                    || (engine.needs_for_phase(Phase::Prefill).affinity
                        && engine.encode_states_prefill(facts.model))
                {
                    let column = Feed::Column(prefill_column);
                    overlap::state(answer, column, facts, spec.block_size());
                }
                let decision = &*answer;
                // An entry that lent room for its pair's side shadows: each
                // is asked here, right behind the pass, under the
                // constraints the pass decided its pair under and on the
                // scratch as that decision left it. What each said is left
                // in the room. A pass that decided no pair asks none, and
                // neither does one whose pair ran under a binding that
                // names no side's shadow: the pair's decision kept no
                // place, and one read of the scratch says so.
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
            // Behind the pick, each side's record keeps where the prompt
            // went, as behind a pair's: nowhere, where the request's caller
            // cannot send to an encoder the decision placed. The encoders
            // are asked ahead of the first target, each place once.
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
            // Each side of the pair is handed its own list's column of who
            // holds the prompt, as a pair's first decision is.
            // The road that asks each side's tree is an instance of this
            // function of its own, as a pair's is.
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
                decide(&mut buffers, into);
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
    /// One encode request's decision over its host's three lists
    /// ([`WorkerLists::Encode`]), as its host takes it: the pair, with the
    /// lease its pick is issued as a pair's first decision is, and the
    /// encoders of `items`, which `placed` takes. With the answer comes
    /// whether the request made stated the later decode: what
    /// a guard holds the answer by. `clock` is read once, where the
    /// decision is dated.
    ///
    /// The decision reads the load reports a pair's first decision reads:
    /// the snapshot the request gives for this call, or the newest the
    /// engine's own task keeps at hand
    /// ([`RequestMaker::loads`]).
    ///
    /// No lease is issued for an encoder and no stage is told of one. A
    /// request held to wires is declined under the wires' name where a
    /// worker of its pair's two lists is dialed on a wire it does not
    /// state. Its items are placed on the encoders dialed on a wire it
    /// states, and a request with items is declined under that name too
    /// where the list holds encoders and none of them is. A request with
    /// no item reads no encoder's wire.
    ///
    /// Under a document whose binding names a shadow for a side of the
    /// pair, that side's shadow is asked once, behind the decision, and
    /// counted under its side as beside a pair's first decision
    /// ([`Self::shadow_counts`]): once for each decision the pair's
    /// profiles made. A side's shadow reads the workers its live side
    /// read. Where an item then finds no encoder the request is turned
    /// away, and each such side is counted as skipped, as beside a pair
    /// that was shed.
    ///
    /// A request that states the later decode is declined under
    /// `decode-later` where it asks images of its decode
    /// ([`EncodeItems::decode_images`]), and where it carries references
    /// beside an image or a video ([`EncodeItems::references`]), which
    /// prefer a decode that takes images: a decode asked again takes no
    /// items, so nothing there holds it to such a decode. The decline reads
    /// the request's own facts and no list: it stands also where no decode
    /// of the lists takes images. A request with items that demands vision
    /// or a way of processing its references
    /// ([`Constraints::demands`]) is declined so too: its encoders meet
    /// that part of the demand, and a decode asked again would hold the
    /// decode to it.
    ///
    /// A decision that sheds the request is counted by its reason and by
    /// the name it was shed under, as a whole decision of
    /// [`InProcess::decide_at`] is.
    ///
    /// In the crate's own test program the maker and the clock go on behind
    /// one type each, as [`InProcess::decide_at`]'s do and for its reason.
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
        // The value is made of the room's parts: the decision is copied
        // out of the room once, and the lease's words leave it as values.
        // Handed on whole, the room was copied whole at each move its host
        // made of the answer: a host that moved it four times read 61
        // instructions more a request, counted with Callgrind.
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
    /// [`InProcess::decide_encode_at`] with nothing its host hears of later: no
    /// lease is issued, no id is taken and no stage is told. For a host
    /// that files a pick's lease itself, as [`Self::decide_without_lease`]
    /// is for a single request and for a pair, under the document this
    /// value holds. The wires' test stands in it. Under a document that
    /// turns an admission on, a request is asked of its admission ahead
    /// of the decision, at each call ([`asked_of_its_admission`]), where a
    /// binding of its model names one that is on. A request of a model
    /// whose bindings name none is asked nothing, by the word of its
    /// prefills' list ([`asks_its_admission`]).
    ///
    /// It hands its maker's word of where a key's requests are counted, as
    /// the entry that issues a lease does. Under a document that reads the
    /// count each side's records carry it, and an encoder's carry none. A
    /// host that serves no request counts by the leases it holds on file
    /// ([`RequestMaker::session_counted_under`]).
    ///
    /// `sides` is the room its caller lends for what the pair's sides'
    /// shadows say beside the request's first decision. Under a document
    /// that names a shadow, each side of the pair whose binding names one
    /// is decided once more by it, right behind the engine's pass
    /// ([`decide`]), and what the two said is left there, the prefill's
    /// word then the decode's. They are counted nowhere here: the caller
    /// counts them once its own filing of the pick's leases stands, and a
    /// shed's all the same ([`Self::count_sides`]). A pass that ends ahead
    /// of its pair leaves the room as it found it, and so does every
    /// request under a document that names no shadow, which pays one test
    /// of that word. A caller that lends none has no side asked.
    ///
    /// `asker` is what a controller says of the ask
    /// ([`Asker`](super::hold::Asker)): its deciding thread hands the size
    /// its frame states of the request's body (`DecideRequest.body_tokens`).
    /// A limit of tokens charges the request that size at its first ask
    /// ([`asked_of_its_admission`]), as a host's own placing call charges
    /// its own. The word bears the ticket that the frame states, too, and
    /// says whether its gateway holds requests. A request of a band that
    /// an admission holds takes the pair's step by that word: a ticket or
    /// a refusal is its answer, and no encoder is placed. A part that
    /// books is kept under the request's seed behind the decision
    /// ([`decided_unfiled`]): the controller files the pick's lease and
    /// moves the booking under it. A caller that is no controller hands
    /// none, and its request takes no step under `enforce`.
    ///
    /// Under a document that states a limit of tokens, a request that is
    /// handed an asker's word is charged by the step that keeps the word
    /// of its charge, and the word waits with the calling thread behind
    /// the decision, under no seed ([`decided_keeping`]). The controller
    /// files the pair's lease on that thread, and its filing takes the
    /// word: the good end of the pair's decode trues the limits up by it,
    /// as a pair's does. A request of any other document leaves none, and
    /// pays one test of the document's byte for it.
    ///
    /// In the crate's own test program the entry takes its maker behind
    /// `dyn`, as [`InProcess::decide_at`] does and for its reason.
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
                // Under a document that states a limit of tokens, a
                // controller's request is charged by the step that keeps
                // the word of its charge and is decided out of line, with
                // that word: one test of the document's byte stands here
                // for it.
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
                counted, room, NoStep, into,
            );
            debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
            decision
        })
    }

    /// [`InProcess::decide_encode_at`] under the document this value
    /// holds, for a caller that keeps the answer's room itself and reads
    /// that document further behind the decision, as the call that places
    /// a request does. The answer is written into `whole` beside whether
    /// the request stated the later decode, as a pair's is
    /// ([`Self::decide_into`]). Its caller hands `whole` empty, and only a
    /// decision fills it.
    ///
    /// `late` is the request as the engine's own call made it, which names
    /// its call: the request is asked of its admission at that call's
    /// first ask alone ([`asked_of_its_admission`]). A host's own maker
    /// hands none, and its decision is asked. That decision's shed is
    /// counted here, by its reason and its name: the entry hands the room's
    /// decision on as it stands ([`InProcess::decide_encode_at`]). Where a
    /// request is handed it is `maker` itself, and the three lists are read
    /// from it where they stand ([`Self::over_three`]): `maker` is not
    /// asked for them.
    pub(super) fn decide_encode_into(
        self,
        maker: &impl LendsLists,
        items: EncodeItems<'_>,
        placed: &mut EncodePlaced,
        clock: impl FnOnce() -> Instant,
        late: Option<&super::made::Made<'_, '_>>,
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
            // A host's own maker is handed the room's decision as it
            // stands, so its shed is counted here, behind one test of the
            // room: the engine's own call counts its answer at its door.
            // Counted at the entry, behind the answer's making, the count
            // had the host copy the answer once more: 15 to 28 instructions
            // a decision, counted with Callgrind.
            if let (None, Decision::Shed(shed)) = (late, &answer.decision) {
                self.object.count_shed(shed.reason, shed.emptied_by);
            }
        })
    }

    /// The request `maker` makes, decided by `decide` over the three lists
    /// the maker hands, with the load reports a pair's first decision
    /// reads ([`Self::loads_read`]), under the engine's catch. A request
    /// of another phase than `Prefill`, or other lists, is a side sent on
    /// its own. `placed` is left empty where no decision is made.
    ///
    /// `late` is the request as the engine's own call made it, which is
    /// the maker itself: it lends its lists where they stand
    /// ([`super::made::Made::lists`]), as it lends a pair's. A maker
    /// asked for them hands them by value, and the three are read where
    /// that answer stands. Bound by value, the lists' whole record was
    /// copied into the pass once more. A debug build checks that a `late`
    /// handed is `maker` itself: another's lists would be decided over
    /// with no word.
    fn over_three<R>(
        self,
        maker: &impl LendsLists,
        late: Option<&super::made::Made<'_, '_>>,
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
