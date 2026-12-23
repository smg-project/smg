//! The sent prefill is a worker object; another registration at the same address may have different
//! partners even though the engine finds it by the same id.

use std::{cell::RefCell, num::NonZeroU16, panic::resume_unwind, sync::Arc, time::Instant};

use smg_worker::identity::basic::Worker;

use super::{picked, sendable, Made, PlaceRequest, Unplaced};
use crate::{
    engine::{
        decision::{PairSide, ShedReason, Target, PREFILL_GONE, PROFILE_OVERRIDE},
        decision_engine::{DecideOutcome, DecisionRefused, DecodeRefused, HeldDecision},
        in_process::{
            document::{AtEntry, InForce},
            encode::EncodeLists,
            lists::LentList,
            pair, single, InProcess, LendsLists, WorkerLists,
        },
        records::worker_id,
    },
    tracking::DecisionGuard,
};

fn stands_at(list: LentList<'_>, place: u32, object: &Arc<dyn Worker>) -> bool {
    let held = |lent: &Arc<dyn Worker>| Arc::ptr_eq(lent, object);
    list.workers.get(place as usize).is_some_and(held)
}

fn decided_doc(doc: &InForce, binding: Option<u32>, named: Option<NonZeroU16>) -> &InForce {
    binding
        .zip(named)
        .and_then(|(b, n)| doc.kept(b, n).ok().flatten())
        .unwrap_or(doc)
}

impl InProcess {
    /// Check the turn before testing for a replacement; `counted` is a key fingerprint, zero for no
    /// key, or `None` for the first decision's key.
    pub(crate) fn decode_placed<'a>(
        held: &mut DecisionGuard<&'static Self>,
        request: &PlaceRequest<'a>,
        prefill: &Arc<dyn Worker>,
        decode: Option<&Arc<dyn Worker>>,
        named: Option<NonZeroU16>,
        counted: Option<u64>,
        encode_overload: bool,
    ) -> Result<(Arc<dyn Worker>, Option<&'a str>), Unplaced> {
        // A linked guard must ask again over its link.
        let Some(&engine) = held.door() else {
            let refused = DecisionRefused::Decode(DecodeRefused::NotChosen);
            return Err(Unplaced::Refused(refused));
        };
        // Reuse the first call's held tokens. This call takes no uncached-token estimate.
        let mut made = Made {
            decode_alone: true,
            held_tokens_first: held.held_tokens(),
            ..Made::new(engine, request, &[])
        };
        let (prefills, decodes) = match request.lists {
            WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }) => {
                (Some(lists.prefill), Some(lists.decode))
            }
            WorkerLists::None | WorkerLists::Single(_) => (None, None),
        };
        let mut taken = None;
        let pending = RefCell::new(None);
        let now = Instant::now();
        let decide = |door: &Self, _, lease: &HeldDecision<'_>| {
            let (first, sent) = (lease.target, prefill);
            let moved = prefills.filter(|&list| !stands_at(list, first.position, sent));
            if let Some(list) = moved {
                if let Some(gone) = door.prefill_replaced(list, (first, sent), &made, now)? {
                    return Ok(gone);
                }
            }
            let held = (lease, counted, decode);
            let mut used = None;
            let answer = match named {
                None => {
                    let doc = door.in_force_for(lease.lease.generation);
                    let answer = door.decode_decided::<true>(&doc, &made, held, now)?;
                    used = Some((doc, None));
                    answer
                }
                Some(named) => door.decode_named(named, request, &made, held, now, &mut used)?,
            };
            if let (Some((doc, binding)), true) = (used, answer.lease.is_some()) {
                let copy = DecideOutcome { ..answer };
                *pending.borrow_mut() = Some((doc, binding, *lease.decision, *lease.lease, copy));
            }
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
            taken = worker.filter(sends).map(|w| (*target, Arc::clone(w)));
            taken.is_some()
        };
        let stands_again = |unsent: &HeldDecision<'_>| {
            if let Some((doc, binding, ..)) = pending.borrow_mut().take() {
                pair::release_decode(engine.under(decided_doc(&doc, binding, named)), unsent);
            }
        };
        let first = held.decision().trace().lifted;
        let placed = held.decode_placed_under(decide, walk, stands_again);
        // If the route rule panicked during the decision, let the walk reject every decode
        // and the guard recover before propagating the panic.
        if let Some(panic) = made.panicked.take() {
            resume_unwind(panic);
        }
        match placed.map_err(Unplaced::Refused)? {
            None => {
                let (accepted, decode) = taken.ok_or(Unplaced::NoWorkers)?;
                if let Some((doc, binding, first_dec, first_lease, answer)) = pending.into_inner() {
                    let own = engine.under(decided_doc(&doc, binding, named));
                    let at = engine.clock.micros(now);
                    pair::commit_decode(
                        own,
                        &answer,
                        (&first_dec, &first_lease),
                        (&accepted, &decode),
                        at,
                    );
                }
                request.note_decode(first, encode_overload, held.decision().trace().lifted);
                Ok((decode, made.key()))
            }
            Some(unplaced) => Err(picked(&unplaced).err().unwrap_or(Unplaced::NoWorkers)),
        }
    }

    /// Reading the records may build them, so stay inside the engine's catch.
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
            let place = records.held_place(first.id, first.position);
            let lent = place.and_then(|place| list.workers.get(place as usize));
            if lent.is_none_or(|lent| Arc::ptr_eq(lent, sent)) {
                return Ok(None);
            }
            let request = own.made(maker, false, false);
            let gone = single::shed(own, &request, ShedReason::NoEndpoints, PREFILL_GONE);
            let gone = gone.of_side(PairSide::Prefill);
            Ok(Some(single::issued(own, gone, &request, now)))
        })
    }

    fn decode_named(
        &self,
        named: NonZeroU16,
        request: &PlaceRequest<'_>,
        maker: &Made<'_, '_>,
        held: (&HeldDecision<'_>, Option<u64>, Option<&Arc<dyn Worker>>),
        now: Instant,
        used: &mut Option<(AtEntry, Option<u32>)>,
    ) -> Result<DecideOutcome, DecisionRefused> {
        let document = self.in_force_for(held.0.lease.generation);
        let engine = document.spec.engine();
        let binding = match engine.binding_position(request.model, request.phase()) {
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
                let answer = self.decode_decided::<true>(kept, maker, held, now)?;
                *used = Some((document, binding));
                Ok(answer)
            }
            Some(Ok(None)) | None => {
                let answer = self.decode_decided::<true>(&document, maker, held, now)?;
                *used = Some((document, None));
                Ok(answer)
            }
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
