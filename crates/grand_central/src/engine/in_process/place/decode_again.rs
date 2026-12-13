//! A pair's decode decided again and placed: one decode decision behind the
//! prefill that was sent, and the first of the decodes it names that can be
//! sent to ([`Placement::decode_again`](crate::tracking::Placement::decode_again)).
//!
//! The decision is the engine's decode entry, asked under the guard that
//! holds the pair's first decision
//! ([`DecisionGuard::decode_placed_under`]). Each of its targets names the
//! prefill that was sent, and a decode by its place in the decode list its
//! caller hands at this call. The targets are walked best first, and a
//! decode is read once, by the one read a worker gets at a first placement
//! ([`sendable`]): ready, and admitted by the route's own rule as the
//! request states it at this call. A decision that keeps where the prompt
//! went asks that of its decodes itself ([`Made`]), and the walk takes its
//! answers.
//!
//! The pair's prefill is held by its worker object, the one the placement
//! names ([`Placement::worker`](crate::tracking::Placement::worker)). A
//! worker registered again at its address is another object, with pairing
//! facts of its own, and the engine's entry would find it under the held
//! prefill's id. So a call whose prefill list lends that object no more,
//! and another under its id, is answered as the engine answers a held
//! prefill that left its list, and no decode is picked among that list's
//! partners ([`InProcess::prefill_replaced`]).

use std::{num::NonZeroU16, panic::resume_unwind, sync::Arc, time::Instant};

use smg_worker::identity::basic::Worker;

use super::{picked, sendable, Made, PlaceRequest, Unplaced};
use crate::{
    engine::{
        decision::{PairSide, ShedReason, Target, PREFILL_GONE, PROFILE_OVERRIDE},
        decision_engine::{DecideOutcome, DecisionRefused, DecodeRefused, HeldDecision},
        framework::admission::booked::Key,
        in_process::{
            encode::EncodeLists, hold, lists::LentList, single, InProcess, LendsLists, WorkerLists,
        },
        lease_events,
        records::worker_id,
    },
    tracking::DecisionGuard,
};

/// Whether `list`, the prefill list a decode call hands, holds `object` at
/// `place`: the worker object the pair's placement holds as its prefill,
/// where the pair's first pick read it. One read of the list and one
/// compare, with no id made: a call over a list that stands as the first
/// pick read it asks nothing more of its prefill.
///
/// The test stands on that place alone. A list that holds the object there
/// and its id at an earlier row too is not looked for: the decode's
/// decision reads the earlier row of such a list.
fn stands_at(list: LentList<'_>, place: u32, object: &Arc<dyn Worker>) -> bool {
    let held = |lent: &Arc<dyn Worker>| Arc::ptr_eq(lent, object);
    list.workers.get(place as usize).is_some_and(held)
}

impl InProcess {
    /// A pair's decode decided again for the placement whose guard, `held`,
    /// holds the pair's first decision: one decode decision of the engine
    /// for `request`, made again, and the first of the decodes it names
    /// that can be sent to, as the caller's decode list holds it at this
    /// call. The guard is then on that decode. Beside the decode stands
    /// the routing value this call's making named in the clear, as a first
    /// call's placement names its own: the key the decision read, under
    /// the binding that takes the request as this call states it.
    ///
    /// `named` is the number of the profile the pair named, its binding's
    /// own profile's too ([`Self::place_overriding`]): the decision is
    /// then made under the document held for that name
    /// ([`Self::decode_named`]).
    ///
    /// `counted` is the fingerprint of the routing key the host's load
    /// guard counts the request under on its first decode, `0` for a guard
    /// under no key, where the holder of that guard said it
    /// ([`Placed::decode_again`](crate::tracking::Placed::decode_again)).
    /// The decision reads that decode's count of this call's key without
    /// the request where that key is this call's, and whole where it is
    /// another. With `None` it goes by the key the pair's first decision
    /// read: a host that drives the placement itself states no other.
    ///
    /// `prefill` is the worker object the placement holds as the pair's
    /// prefill, as its first pick placed it. The call is in its turn
    /// first. Then, where the request's prefill list lends that object no
    /// more, and another under the held prefill's id, the engine's entry
    /// is not asked: the call is shed as one whose held prefill left its
    /// list ([`Self::prefill_replaced`]).
    ///
    /// # Errors
    ///
    /// The decision's shed or its queue, by its own name. A decision none
    /// of whose decodes can be sent to answers [`Unplaced::NoWorkers`], and
    /// the side it issued is given up by name. After each of them the
    /// guard stands as it stood before the call. A call out of turn is
    /// refused by the guard's word, with no decision made. A shed of this
    /// call counts nothing among the refusals a scrape reads
    /// ([`Self::render_series`]): the guard stands as it stood, so the
    /// call refused no request.
    pub(crate) fn decode_placed<'a>(
        held: &mut DecisionGuard<&'static Self>,
        request: &PlaceRequest<'a>,
        prefill: &Arc<dyn Worker>,
        named: Option<NonZeroU16>,
        counted: Option<u64>,
    ) -> Result<(Arc<dyn Worker>, Option<&'a str>), Unplaced> {
        // The engine's own call places no decode of a guard over a link:
        // that decode is asked again over the link.
        let Some(&engine) = held.door() else {
            let refused = DecisionRefused::Decode(DecodeRefused::NotChosen);
            return Err(Unplaced::Refused(refused));
        };
        // The call takes no estimate of the request's uncached tokens: its
        // maker states the count the guard keeps of the pair's first call.
        let mut made = Made {
            decode_alone: true,
            held_first: held.held_blocks(),
            ..Made::new(engine, request, &[])
        };
        // A request that hands no pair's lists is decided over no worker.
        // An encode request's three lists are its pair's two for a decode
        // decided again, as they are for the engine's decode entry.
        let (prefills, decodes) = match request.lists {
            WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }) => {
                (Some(lists.prefill), Some(lists.decode))
            }
            WorkerLists::None | WorkerLists::Single(_) => (None, None),
        };
        let mut taken = None;
        let now = Instant::now();
        let decide = |door: &Self, _, lease: &HeldDecision<'_>| {
            // The held prefill is the object the placement holds. A list
            // whose row under its id holds another object lends another
            // registration of that worker, whose partners are not the
            // sent prefill's. The list is asked for that row only where
            // the place the first pick read holds another worker.
            let (first, sent) = (lease.target, prefill);
            let moved = prefills.filter(|&list| !stands_at(list, first.position, sent));
            if let Some(list) = moved {
                if let Some(gone) = door.prefill_replaced(list, (first, sent), &made, now)? {
                    return Ok(gone);
                }
            }
            let held = (lease, counted);
            let answer = match named {
                None => door.decode_decided(&door.in_force(), &made, held, now),
                Some(named) => door.decode_named(named, request, &made, held, now),
            }?;
            door.decode_listed(&answer);
            Ok(answer)
        };
        let walk = |target: &Target| {
            let place = target.pair.map(|pair| pair.decode_position);
            let worker = place.and_then(|place| decodes?.workers.get(place as usize));
            debug_assert_eq!(
                worker.map(|worker| worker_id(worker.as_ref())),
                worker.and(target.pair).map(|pair| pair.decode_id),
                "the decode stands at the target's position"
            );
            // A decode the decision asked is taken by the answer it was
            // given there. A rule that panicked there holds no decode.
            let kept = place.and_then(|place| made.decodes.get().answer(place));
            let sends = |worker: &&Arc<dyn Worker>| {
                made.panicked.get().is_none()
                    && kept.unwrap_or_else(|| sendable(request, worker.as_ref()))
            };
            taken = worker.filter(sends).cloned();
            taken.is_some()
        };
        // A call that takes no decode leaves the pair as before the call,
        // its decode chosen again: a part its request booked on an
        // admission's load limits stands there again. One test of the pick's
        // word for a pair that booked none.
        let stands_again = |held: &HeldDecision<'_>| {
            if let Some(key) = lease_events::booked(held.decision, held.lease) {
                engine.decode_stands_again(key);
            }
        };
        let first = held.decision().trace().lifted;
        let placed = held.decode_placed_under(now, decide, walk, stands_again);
        // The route's rule panicked inside the decision, at the question
        // of where the prompt goes. The walk held no decode, the guard
        // stands as it stood before the call, and the panic is the
        // caller's.
        if let Some(panic) = made.panicked.take() {
            resume_unwind(panic);
        }
        match placed.map_err(Unplaced::Refused)? {
            None => {
                let decode = taken.ok_or(Unplaced::NoWorkers)?;
                request.note_decode(first, held.decision().trace().lifted);
                Ok((decode, made.key()))
            }
            // A pick none of whose decodes holds names workers and no
            // reason.
            Some(unplaced) => Err(picked(&unplaced).err().unwrap_or(Unplaced::NoWorkers)),
        }
    }

    /// Behind a decode call of a placement that took no decode: the part
    /// the pair booked under `key` stands on its admission's load limits again
    /// ([`hold::decode_stands_again`]), by the document in force. Out of
    /// line and cold: a call that takes its decode runs none of it, and
    /// neither does a pair that booked no part.
    #[cold]
    #[inline(never)]
    fn decode_stands_again(&self, key: Key) {
        let document = self.in_force();
        hold::decode_stands_again(self.under(&document), key);
    }

    /// The answer of a placement's decode call over a prefill list whose
    /// row under the id of `first`, the pair's first target, holds another
    /// worker object than `sent`, the object the placement holds as its
    /// prefill: the engine's answer for a held prefill that left its list.
    /// A shed with no endpoint under `prefill-gone`, of the prefill side,
    /// made by the document in force with no stage asked, as a controller
    /// answers a decode call whose prefill's row was written again. It
    /// issues nothing, so the guard stands as it stood before the call and
    /// the pair keeps the decode its first decision chose.
    ///
    /// `None` where the engine's entry is to be asked: that row holds
    /// `sent`, at another place than the first pick read, or the list
    /// holds no worker under the id, and the entry names a prefill that
    /// left.
    ///
    /// The row is the one the entry reads as the held prefill. That is
    /// the id's place, read off the list's records by one search and no
    /// walk ([`PoolRecords::place_of`](crate::engine::records::PoolRecords::place_of)).
    /// A list that holds an id twice names no id's place: the entry then
    /// takes the first row that carries the id, and the test finds that
    /// row by one walk of the list's ids
    /// ([`PoolRecords::ids`](crate::engine::records::PoolRecords::ids)).
    /// The list's value may be made by this read, so it stands under the
    /// engine's catch, as inside a decision. Out of line and cold: a call
    /// whose list holds its prefill where the first pick read it runs none
    /// of this.
    #[cold]
    #[inline(never)]
    fn prefill_replaced(
        &self,
        list: LentList<'_>,
        (first, sent): (&Target, &Arc<dyn Worker>),
        maker: &Made<'_, '_>,
        now: Instant,
    ) -> Result<Option<DecideOutcome>, DecisionRefused> {
        let document = self.in_force();
        let own = self.under(&document);
        self.caught(|| {
            let records = own.members_of(list).records(&own.document.spec, &own.clock);
            let named = records.place_of(first.id).map(|place| place as usize);
            let place = named.or_else(|| records.ids().iter().position(|&id| id == first.id));
            let lent = place.and_then(|place| list.workers.get(place));
            if lent.is_none_or(|lent| Arc::ptr_eq(lent, sent)) {
                return Ok(None);
            }
            let request = own.made(maker, false, false);
            let gone = single::shed(own, &request, ShedReason::NoEndpoints, PREFILL_GONE);
            let gone = gone.of_side(PairSide::Prefill);
            Ok(Some(single::issued(own, gone, &request, now)))
        })
    }

    /// The engine's decode entry
    /// ([`Decides::decide_decode_under`](crate::engine::decision_engine::Decides::decide_decode_under))
    /// for a pair that named its profile, whose placement kept the name by
    /// `named`. The call reads the document in force once, and decides
    /// under the document that one holds for the name, as a first call
    /// does ([`Self::place_overriding`]): the named profile decides the
    /// decode again, whatever document placed the pair. The pair's two
    /// lists are read under the document in force first, as that call
    /// reads them ([`Self::in_force_first`]). Under a binding that no
    /// longer says `override: allowed`, or whose own two sides hold that
    /// profile now, the document in force decides.
    ///
    /// The binding is the one that takes `request` as this call states it.
    /// Where no one binding answers for the request's model, it is found
    /// by what a match reads of the request, off the call's own `maker`
    /// ([`Self::taker_by`]), as the pair's first call found it. Where none
    /// takes the request, the document in force decides.
    ///
    /// A binding that says the word and cannot take the name declines the
    /// call under [`PROFILE_OVERRIDE`]: the request takes the profile it
    /// named or none. `held` is the pair's first decision beside the decode
    /// entry's `counted` ([`Self::decode_placed`]).
    fn decode_named(
        &self,
        named: NonZeroU16,
        request: &PlaceRequest<'_>,
        maker: &Made<'_, '_>,
        held: (&HeldDecision<'_>, Option<u64>),
        now: Instant,
    ) -> Result<DecideOutcome, DecisionRefused> {
        let document = self.in_force();
        let engine = document.spec.engine();
        let binding = match engine.binding_position(request.model, request.phase()) {
            // No one binding answers for a model whose first binding asks a
            // fact of the request: the call's request finds its own. It is
            // looked up under a document a binding of which says the word.
            // Under any other the document in force decides, whichever
            // binding takes the request.
            None if engine.names_any() && engine.matches_requests() => {
                self.taker_by(&document, maker)?
            }
            found => found,
        };
        match binding.map(|binding| document.kept(binding, named)) {
            Some(Ok(Some(kept))) => {
                // The caller may hand this call lists no call has read:
                // the document in force reads each first, as at a first
                // call.
                let sides = match maker.workers() {
                    WorkerLists::Pair(lists)
                    | WorkerLists::Encode(EncodeLists { pair: lists, .. }) => {
                        Some([lists.prefill, lists.decode])
                    }
                    WorkerLists::None | WorkerLists::Single(_) => None,
                };
                self.in_force_first(&document, sides.into_iter().flatten())?;
                self.decode_decided(kept, maker, held, now)
            }
            Some(Ok(None)) | None => self.decode_decided(&document, maker, held, now),
            Some(Err(_)) => {
                let own = self.under(&document);
                self.caught(|| {
                    let request = own.made(maker, false, false);
                    let declined = single::declined(own, &request, PROFILE_OVERRIDE);
                    Ok(single::issued(own, declined, &request, now))
                })
            }
        }
    }
}
