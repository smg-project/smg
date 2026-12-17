//! Decide decode again under the pair's guard after sending prefill. Each target pairs
//! that prefill with a position in the decode list supplied for this call.
//!
//! Walk best first. Check each decode once for readiness and admission by this call's
//! route rule. Reuse any answers the decision obtained when checking the prompt's destination.
//!
//! The sent prefill is a worker object. Another registration at the same address may
//! have different partners even though the engine would find it by the same id.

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

/// Check only the original position. If it still holds `object`, this test misses an
/// earlier duplicate of its id, even though the decode decision reads the earlier row.
fn stands_at(list: LentList<'_>, place: u32, object: &Arc<dyn Worker>) -> bool {
    let held = |lent: &Arc<dyn Worker>| Arc::ptr_eq(lent, object);
    list.workers.get(place as usize).is_some_and(held)
}

impl InProcess {
    /// Pass the pair's first decision in `held` and its original prefill object in `prefill`.
    /// Check the turn before testing for a replacement ([`Self::prefill_replaced`]). On success
    /// the guard holds the first sendable decode. Return its worker and any cleartext routing
    /// key derived under the binding for this call.
    ///
    /// `named` identifies the profile kept by the pair, even when it was the binding's own.
    /// `counted` identifies the key under which the host counts this request on the first
    /// decode. Supply its fingerprint, zero for no key, or `None` to use the first decision's
    /// key. Subtract this request from that decode's count only if this call's key matches.
    ///
    /// # Errors
    ///
    /// An out-of-turn call is refused without a decision. Propagate the decision's shed or
    /// queue. For a pick with no sendable decode, release any issued side by name and return
    /// [`Unplaced::NoWorkers`]. These failures leave the guard unchanged. A shed here refuses
    /// no request and adds nothing to the refusal count in [`Self::render_series`].
    pub(crate) fn decode_placed<'a>(
        held: &mut DecisionGuard<&'static Self>,
        request: &PlaceRequest<'a>,
        prefill: &Arc<dyn Worker>,
        named: Option<NonZeroU16>,
        counted: Option<u64>,
    ) -> Result<(Arc<dyn Worker>, Option<&'a str>), Unplaced> {
        // A linked guard must ask again over its link.
        let Some(&engine) = held.door() else {
            let refused = DecisionRefused::Decode(DecodeRefused::NotChosen);
            return Err(Unplaced::Refused(refused));
        };
        // Reuse the first call's block count. This call takes no uncached-token estimate.
        let mut made = Made {
            decode_alone: true,
            held_first: held.held_blocks(),
            ..Made::new(engine, request, &[])
        };
        let (prefills, decodes) = match request.lists {
            WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }) => {
                (Some(lists.prefill), Some(lists.decode))
            }
            WorkerLists::None | WorkerLists::Single(_) => (None, None),
        };
        let mut taken = None;
        let now = Instant::now();
        let decide = |door: &Self, _, lease: &HeldDecision<'_>| {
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
            let kept = place.and_then(|place| made.decodes.get().answer(place));
            let sends = |worker: &&Arc<dyn Worker>| {
                made.panicked.get().is_none()
                    && kept.unwrap_or_else(|| sendable(request, worker.as_ref()))
            };
            taken = worker.filter(sends).cloned();
            taken.is_some()
        };
        // On a failed walk, restore any load-limit booking for the original decode.
        let stands_again = |held: &HeldDecision<'_>| {
            if let Some(key) = lease_events::booked(held.decision, held.lease) {
                engine.decode_stands_again(key);
            }
        };
        let first = held.decision().trace().lifted;
        let placed = held.decode_placed_under(now, decide, walk, stands_again);
        // If the route rule panicked during the decision, let the walk reject every decode
        // and the guard recover before propagating the panic.
        if let Some(panic) = made.panicked.take() {
            resume_unwind(panic);
        }
        match placed.map_err(Unplaced::Refused)? {
            None => {
                let decode = taken.ok_or(Unplaced::NoWorkers)?;
                request.note_decode(first, held.decision().trace().lifted);
                Ok((decode, made.key()))
            }
            Some(unplaced) => Err(picked(&unplaced).err().unwrap_or(Unplaced::NoWorkers)),
        }
    }

    /// Restore the booking under the document in force.
    #[cold]
    #[inline(never)]
    fn decode_stands_again(&self, key: Key) {
        let document = self.in_force();
        hold::decode_stands_again(self.under(&document), key);
    }

    /// Match the engine's id lookup, taking the first row when duplicates prevent an indexed
    /// lookup. Reading the records may build them, so stay inside the engine's catch.
    /// Let the engine handle a moved object or absent id. A different object under that id
    /// gets the controller's prefill-side `prefill-gone` treatment under the current spec.
    /// Run no stage and issue no side, so the pair keeps its original decode.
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

    /// Read the current document once. Use the document it holds for the kept profile under
    /// this call's binding, regardless of which document placed the pair. The current document
    /// decides if no binding takes the request, overrides are locked or both sides already
    /// use that profile. An `override: allowed` binding that cannot take the name declines
    /// under `PROFILE_OVERRIDE`.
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
            // When the model alone cannot select a binding, match this request's facts
            // only if the document allows overrides somewhere.
            None if engine.names_any() && engine.matches_requests() => {
                self.taker_by(&document, maker)?
            }
            found => found,
        };
        match binding.map(|binding| document.kept(binding, named)) {
            Some(Ok(Some(kept))) => {
                // The lists may be new. As on the first call, the document in force must read
                // both before the override does.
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
