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

use std::{num::NonZeroU16, panic::resume_unwind, sync::Arc, time::Instant};

use smg_worker::identity::basic::Worker;

use super::{picked, sendable, Made, PlaceRequest, Unplaced};
use crate::{
    engine::{
        decision::{Target, PROFILE_OVERRIDE},
        decision_engine::{DecideOutcome, DecisionRefused, DecodeRefused, HeldDecision},
        framework::admission::booked::Key,
        in_process::{encode::EncodeLists, hold, single, InProcess, LendsLists, WorkerLists},
        lease_events,
        records::worker_id,
    },
    tracking::DecisionGuard,
};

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
    /// # Errors
    ///
    /// The decision's shed or its queue, by its own name. A decision none
    /// of whose decodes can be sent to answers [`Unplaced::NoWorkers`], and
    /// the side it issued is given up by name. After each of them the
    /// guard stands as it stood before the call. A call out of turn is
    /// refused by the guard's word, with no decision made.
    pub(crate) fn decode_placed<'a>(
        held: &mut DecisionGuard<&'static Self>,
        request: &PlaceRequest<'a>,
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
        let decodes = match request.lists {
            WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }) => {
                Some(lists.decode)
            }
            WorkerLists::None | WorkerLists::Single(_) => None,
        };
        let mut taken = None;
        let now = Instant::now();
        let decide = |door: &Self, _, lease: &HeldDecision<'_>| {
            let held = (lease, counted);
            match named {
                None => door.decode_decided(&door.in_force(), &made, held, now),
                Some(named) => door.decode_named(named, request, &made, held, now),
            }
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
        // admission's lines stands there again. One test of the pick's
        // word for a pair that booked none.
        let stands_again = |held: &HeldDecision<'_>| {
            if let Some(key) = lease_events::booked(held.decision, held.lease) {
                engine.decode_stands_again(key);
            }
        };
        let placed = held.decode_placed_under(now, decide, walk, stands_again);
        // The route's rule panicked inside the decision, at the question
        // of where the prompt goes. The walk held no decode, the guard
        // stands as it stood before the call, and the panic is the
        // caller's.
        if let Some(panic) = made.panicked.take() {
            resume_unwind(panic);
        }
        match placed.map_err(Unplaced::Refused)? {
            None => taken
                .map(|decode| (decode, made.key()))
                .ok_or(Unplaced::NoWorkers),
            // A pick none of whose decodes holds names workers and no
            // reason.
            Some(unplaced) => Err(picked(&unplaced).err().unwrap_or(Unplaced::NoWorkers)),
        }
    }

    /// Behind a decode call of a placement that took no decode: the part
    /// the pair booked under `key` stands on its admission's lines again
    /// ([`hold::decode_stands_again`]), by the document in force. Out of
    /// line and cold: a call that takes its decode runs none of it, and
    /// neither does a pair that booked no part.
    #[cold]
    #[inline(never)]
    fn decode_stands_again(&self, key: Key) {
        let document = self.in_force();
        hold::decode_stands_again(self.under(&document), key);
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
                    let request = own.made(maker);
                    let declined = single::declined(own, &request, PROFILE_OVERRIDE);
                    Ok(single::issued(own, declined, &request, now))
                })
            }
        }
    }
}
