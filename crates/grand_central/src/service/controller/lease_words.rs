use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    time::Instant,
};

use crate::{
    engine::{
        decision::{Decision, Pair, Target},
        decision_engine::HeldDecision,
        decision_slot::DecisionSlot,
        framework::{
            admission::{booked::Key, Admitted},
            release, Engine, Issuing, Stood,
        },
        in_process::sent_no_byte,
        lease_events::{self, Hearers},
        view::WorkerId,
    },
    store::{DecodeSide, LeaseState, MemoryStore, Sides, StoreSnapshot},
    tracking::lease::{Dispatch, Lease, LeaseId, Said, Side},
};

/// Returns `true` where a stage's call panicked and was held, for the first of a streak. It runs
/// under the turn of the leases' file: what it calls is bounded and takes no door of the leases.
pub(crate) fn told(
    store: &MemoryStore,
    world: &StoreSnapshot,
    found: &Sides,
    said: Said,
    by: Option<DecisionSlot>,
    listed: impl Fn(WorkerId, u16) -> bool,
) -> bool {
    let _acting = by.map(DecisionSlot::enter);
    let mirror = found.record.picked.is_mirror();
    // Read the generation off a world, never the engine's cell: the store's writer keeps a
    // replaced world a reader holds, so no telling frees a replaced generation's stages here.
    let word = || {
        let dispatch = |standing: &StoreSnapshot| {
            if mirror {
                if let Some(copies) = standing.copies_world() {
                    tell(copies, found, said, &listed);
                }
            } else {
                tell(standing, found, said, &listed);
            }
        };
        if world.front().still_in_force() {
            dispatch(world);
        } else {
            store.with_snapshot(dispatch);
        }
    };
    let told = catch_unwind(AssertUnwindSafe(word));
    let Err(payload) = told else {
        if !mirror {
            store.call_returned();
        }
        return false;
    };
    // A payload's own drop can panic: the engine's helper frees it under a catch of its own.
    release(payload);
    !mirror && store.call_faulted()
}

/// `None` for a lease of a generation above the world's.
#[inline]
pub(crate) fn issuing<'a>(world: &'a StoreSnapshot, lease: &Lease) -> Option<Stood<'a>> {
    world.front().hearing(lease.generation)
}

fn tell(world: &StoreSnapshot, found: &Sides, said: Said, listed: &impl Fn(WorkerId, u16) -> bool) {
    if let Some(at) = found.filed_again_by(said) {
        return tell_again(world, found, said, at, listed);
    }
    let engine = issuing(world, &found.record.lease);
    tell_once(world, found, said, listed, engine);
}

fn tell_once(
    world: &StoreSnapshot,
    found: &Sides,
    said: Said,
    listed: &impl Fn(WorkerId, u16) -> bool,
    issuing: Option<Stood<'_>>,
) {
    let booked = found.record.picked.booked();
    let replayed = found.decode.and_then(|decode| {
        decode
            .replayed_at()
            .or_else(|| decode.reissued_at(found.record.issued_at))
    });
    let hearers = Hearers {
        issuing,
        sends: world.spec().engine(),
        listed,
        dispatched: |side| {
            let untaken = match side {
                Side::Decode => found.decode.is_some_and(|decode| decode.picked.untaken()),
                Side::Single | Side::Prefill | Side::Encode => found.record.picked.untaken(),
            };
            !untaken && found.side(side).is_none_or(|(_, state)| !state.is_issued())
        },
        // A single's record says whether the counts took its send at its issue: its dispatch
        // to the pick's first target then counts nothing. A pair's record never says so.
        single_issued: found.decode.is_none() && found.record.picked.issue_counted(),
        booked_by_lease: booked,
        decode_at: replayed.map(|at| world.micros(at)),
    };
    let lease = (found.record.lease.generation, found.record.lease.id);
    // A release behind a dispatch ends a send: the counts hear it first.
    // A release alone reads a state, each side's own, and the end is told
    // out of line.
    if matches!(said, Said::Released(..)) {
        let went = |state| matches!(state, LeaseState::Dispatched { .. });
        if went(found.record.state) || found.decode.is_some_and(|decode| went(decode.state)) {
            end_released(world, found, &said);
        }
    }
    let _wake = (booked || hearers.sends.ends_sends()).then(|| WakeOwed(world));
    if found.decode.is_none() {
        let settles = Settles::of(hearers.sends, said);
        let pools = if booked { lease_events::FIRST_POOL } else { 0 };
        let ends = booked || settles.is_some();
        // Made first, the value drops behind the word and behind the booking's end.
        let outs = booked && hearers.sends.puts_out();
        let _out = outs.then(|| OutWord(world, found, said));
        let _ends = ends.then(|| Unbooks(world, lease, pools, settles));
        found.with_held_single(said, |held| lease_events::single(&hearers, held, said));
        return;
    }
    let trues = hearers.sends.admitted().is_some_and(|on| on.trues_up());
    let outs = booked && hearers.sends.puts_out();
    let _out = outs.then(|| OutWord(world, found, said));
    let _ends = (booked || trues).then(|| PairEnds(world, found, said));
    let micros = |at| world.micros(at);
    found.with_held_pair(said, |held, said| {
        lease_events::pair(&hearers, held, said, micros);
    });
}

pub(super) struct WakeOwed<'a>(pub(super) &'a StoreSnapshot);

impl Drop for WakeOwed<'_> {
    fn drop(&mut self) {
        self.0.front().wake_owed_orders();
    }
}

/// Ends at its drop the booking of a lease whose request booked its part on an admission's load
/// limits ([`PickRecord::booked`](crate::store::PickRecord)), on the pools it names, then the
/// limits' part of a single's end or release ([`Settles`]). [`tell`] makes it ahead of the word,
/// so both end behind the word, and all the same where a stage's call unwinds the telling. A
/// value made for the limits alone names no pool. A single's lease ends its one pool at every
/// word; a pair's has [`PairEnds`]. The lease's own table is asked by generation: behind a later
/// document the booking ends there while it lives or still holds bookings.
struct Unbooks<'a>(&'a StoreSnapshot, (u64, LeaseId), u8, Option<Settles<'a>>);

impl Drop for Unbooks<'_> {
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {
        let (world, (generation, lease), pools, settles) = (self.0, self.1, self.2, self.3);
        let key = Key::Lease(lease.0);
        // A value made for the limits alone names no pool: its lease
        // keeps no booking to end.
        if pools != 0 || settles.is_none() {
            world
                .front()
                .booked_under(generation, |on| on.unbook(key, pools));
        }
        if let Some(settles) = settles {
            settles.end(world, key);
        }
    }
}

struct OutWord<'a>(&'a StoreSnapshot, &'a Sides, Said);

impl Drop for OutWord<'_> {
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {
        let (world, found, said) = (self.0, self.1, self.2);
        let record = &found.record;
        let lease = (record.gateway, record.lease.id.0);
        if let Some(side) = ended_alone(found, said) {
            if let Some(admitted) = world.spec().engine().admitted() {
                admitted.ended_side(lease.1, side);
            }
            return;
        }
        let sent = |dispatch| sent_on_file(found, said, dispatch);
        world
            .front()
            .lease_said(lease, &said, || stood_on(found, said), sent);
    }
}

/// `None` for a send counted nowhere; the bool marks a newly counted decode send.
fn sent_on_file(found: &Sides, said: Said, dispatch: Dispatch) -> (Side, Option<(u32, u32)>, bool) {
    let index = dispatch.target_index;
    let Some(decode) = found.decode else {
        let single = lease_events::SINGLE_SEND;
        let of = |held: &HeldDecision<'_>| lease_events::held_at_send(held, single, index);
        return (single, found.with_held_single(said, of), false);
    };
    let side = dispatch.side;
    if side == Side::Decode {
        let at_issue = decode.state.is_issued() && !decode.untold;
        let newly_counted = decode.target_at(index).is_some() && !(at_issue && index == 0);
        let counted = at_issue || newly_counted;
        return (side, counted.then_some((decode.tokens, 0)), newly_counted);
    }
    let mut held = None;
    found.with_held_pair(said, |lent, _| {
        held = Some(lease_events::held_at_send(lent, side, index));
    });
    (side, held, false)
}

fn stood_on(found: &Sides, said: Said) -> Target {
    let record = &found.record;
    // `found` stands as before the word: a dispatch names its worker by its own index.
    let dispatched = match said {
        Said::Dispatched(dispatch, _) => Some(dispatch),
        _ => None,
    };
    let own = dispatched
        .filter(|_| found.decode.is_none())
        .and_then(|dispatch| record.target_at(dispatch.target_index))
        .or_else(|| record.target_at(record.lease.target_index));
    let (id, dp_rank) = own.unwrap_or((record.target, 0));
    let pair = found.decode.map(|decode| {
        let stands = dispatched
            .filter(|dispatch| dispatch.side == Side::Decode)
            .and_then(|dispatch| decode.target_at(dispatch.target_index))
            .or_else(|| decode.target_at(decode.target_index));
        let (decode_id, decode_dp_rank) = stands.unwrap_or((decode.target, 0));
        Pair {
            decode_id,
            decode_dp_rank,
            ..Pair::default()
        }
    });
    Target {
        id,
        dp_rank,
        pair,
        ..Target::default()
    }
}

/// The side that ended while its pair stays eligible. A decode that sent a byte
/// takes the whole pair off the list, even with its prefill still live.
fn ended_alone(found: &Sides, said: Said) -> Option<Side> {
    let decode = found.decode?;
    let side = match said {
        Said::Dispatched(..) => return None,
        Said::Completed(outcome) if outcome.side == Side::Decode && !sent_no_byte(&said) => {
            return None;
        }
        Said::Completed(outcome) => outcome.side,
        Said::Released(side, _) => side?,
    };
    match side {
        Side::Prefill => decode.state.is_live().then_some(side),
        Side::Decode => found.record.state.is_live().then_some(side),
        Side::Single | Side::Encode => Some(side),
    }
}

struct PairEnds<'a>(&'a StoreSnapshot, &'a Sides, Said);

impl Drop for PairEnds<'_> {
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {
        let (world, found, said) = (self.0, self.1, self.2);
        let key = Key::Lease(found.record.lease.id.0);
        let engine = world.spec().engine();
        let decode = found.decode.as_ref();
        if found.record.picked.booked() {
            let pools = ended_by(said, decode);
            world
                .front()
                .booked_under(found.record.lease.generation, |on| on.unbook(key, pools));
        }
        if let Some(settles) = Settles::of_pair(engine, said, decode) {
            settles.end_pair(world, key);
        }
    }
}

#[derive(Clone, Copy)]
struct Settles<'a> {
    admitted: &'a Admitted,
    said: Said,
}

impl<'a> Settles<'a> {
    #[inline]
    fn of(engine: &'a Engine, said: Said) -> Option<Self> {
        let admitted: &Admitted = engine.admitted().filter(|on| on.trues_up())?;
        if matches!(said, Said::Dispatched(..)) {
            return None;
        }
        Some(Self { admitted, said })
    }

    #[inline]
    fn of_pair(engine: &'a Engine, said: Said, decode: Option<&DecodeSide>) -> Option<Self> {
        let admitted: &Admitted = engine.admitted().filter(|on| on.trues_up())?;
        if let Said::Dispatched(dispatch, _) = said {
            let went = decode.is_some_and(|side| {
                side.state.is_chosen() && side.target_at(dispatch.target_index).is_some()
            });
            if dispatch.side != Side::Decode || !went {
                return None;
            }
        }
        Some(Self { admitted, said })
    }

    fn end(self, world: &StoreSnapshot, key: Key) {
        match self.said {
            Said::Completed(outcome) => {
                let clock = || world.front().clock().micros(Instant::now());
                self.admitted.settled_under(key, &outcome, clock);
            }
            Said::Released(..) => {
                self.admitted.given_up_under(key);
            }
            Said::Dispatched(..) => {}
        }
    }

    fn end_pair(self, world: &StoreSnapshot, key: Key) {
        let admitted = self.admitted;
        match self.said {
            Said::Dispatched(..) => admitted.went(key),
            Said::Completed(outcome) => match outcome.side {
                Side::Prefill => admitted.never_went_under(key),
                Side::Decode => {
                    let clock = || world.front().clock().micros(Instant::now());
                    admitted.settled_under(key, &outcome, clock);
                }
                Side::Single | Side::Encode => {}
            },
            Said::Released(Some(Side::Prefill), _) => admitted.never_went_under(key),
            Said::Released(Some(Side::Decode), _) => admitted.decode_given_up_under(key),
            Said::Released(Some(Side::Single | Side::Encode), _) => {}
            Said::Released(None, _) => {
                admitted.given_up_under(key);
            }
        }
    }
}

fn ended_by(said: Said, decode: Option<&DecodeSide>) -> u8 {
    const BOTH: u8 = lease_events::FIRST_POOL | lease_events::DECODE_POOL;
    let side = match said {
        Said::Dispatched(dispatch, _) => {
            return match dispatch.side {
                Side::Prefill => lease_events::FIRST_POOL,
                Side::Decode => lease_events::DECODE_POOL,
                Side::Single | Side::Encode => 0,
            };
        }
        Said::Completed(outcome) => Some(outcome.side),
        Said::Released(side, _) => side,
    };
    match side {
        None => BOTH,
        Some(Side::Prefill) => {
            let waits = decode.is_some_and(|side| side.untold && side.state.is_issued());
            if waits {
                lease_events::FIRST_POOL
            } else {
                BOTH
            }
        }
        Some(Side::Decode) => lease_events::DECODE_POOL,
        Some(Side::Single | Side::Encode) => 0,
    }
}

/// A side whose dispatch named no target of its pick ends no send: no count took it, and an end
/// would take another request's off its worker's load limit.
#[cold]
#[inline(never)]
fn end_released(world: &StoreSnapshot, found: &Sides, said: &Said) {
    let sends = world.spec().engine();
    if !sends.ends_sends() {
        return;
    }
    let said = *said;
    let went = |state| matches!(state, LeaseState::Dispatched { .. });
    let own = went(found.record.state) && !found.record.picked.untaken();
    let Some(decode) = found.decode else {
        if own {
            found.with_held_single(said, |held| {
                lease_events::released_send_ended(sends, held, Side::Single);
            });
        }
        return;
    };
    let kept = decode.untold && went(decode.state) && !decode.picked.untaken();
    if !own && !kept {
        return;
    }
    found.with_held_pair(said, |held, said| {
        if own && matches!(said, Said::Released(None | Some(Side::Prefill), _)) {
            lease_events::released_send_ended(sends, held, Side::Prefill);
        }
        if kept && matches!(said, Said::Released(None | Some(Side::Decode), _)) {
            lease_events::released_send_ended(sends, held, Side::Decode);
        }
    });
}

struct CountOnUnwind<'a, L: Fn(WorkerId, u16) -> bool> {
    world: &'a StoreSnapshot,
    again: &'a Sides,
    said: Said,
    listed: &'a L,
    armed: bool,
}

impl<L: Fn(WorkerId, u16) -> bool> Drop for CountOnUnwind<'_, L> {
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {
        if self.armed {
            tell_once(self.world, self.again, self.said, self.listed, None);
        }
    }
}

#[cold]
#[inline(never)]
fn tell_again(
    world: &StoreSnapshot,
    found: &Sides,
    said: Said,
    at: Instant,
    listed: &impl Fn(WorkerId, u16) -> bool,
) {
    let engine = issuing(world, &found.record.lease);
    let again = found.issued_again();
    let mut unwind = CountOnUnwind {
        world,
        again: &again,
        said,
        listed,
        armed: false,
    };
    issued_again(world, engine, &again, said, at, listed, &mut unwind.armed);
    unwind.armed = false;
    tell_once(world, &again, said, listed, engine);
}

fn issued_again(
    world: &StoreSnapshot,
    engine: Option<Stood<'_>>,
    again: &Sides,
    said: Said,
    at: Instant,
    listed: &impl Fn(WorkerId, u16) -> bool,
    armed: &mut bool,
) {
    let index_zero = matches!(
        said,
        Said::Dispatched(d, _) if d.side == Side::Decode && d.target_index == 0
    );
    // The counts first, whoever hears: a stage that unwinds below leaves
    // the decode counted, and `CountOnUnwind` tells the counts its dispatch.
    again.with_issues(|lease, decision| {
        if lease.side != Side::Decode || !lease_events::stages_hear(decision, Side::Decode) {
            return;
        }
        if let Some(target) = lease_events::decode_target(decision) {
            let issued = Lease {
                issued_micros: world.micros(at),
                ..*lease
            };
            let counts = world.spec().engine();
            counts.decode_issued(&issued, &target, || listed(target.id, target.dp_rank));
            if index_zero && again.record.picked.booked() && counts.puts_out() {
                let first = decision.pick().and_then(|pick| pick.targets.first());
                if let (Some(admitted), Some(first)) = (counts.admitted(), first) {
                    admitted.counted_decode(issued.id.0, first, issued.tokens);
                }
            }
        }
    });
    *armed = true;
    if let Some(engine) = engine {
        again.with_issues(|lease, decision| {
            if lease_events::stages_hear(decision, lease.side) {
                issued_later(world, engine, lease, decision, at);
            }
        });
    }
}

/// A stage reads a date far behind its newest issue as a clock that went back, so a later issue
/// bears neither the first decision's instant nor a gateway's dispatch date.
#[inline(always)]
pub(crate) fn issued_later(
    world: &StoreSnapshot,
    engine: Stood<'_>,
    lease: &Lease,
    decision: &Decision,
    at: Instant,
) {
    let issued = Lease {
        issued_micros: world.micros(at),
        ..*lease
    };
    engine.decision_issued(&issued, decision);
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/lease_words/tests.rs"]
mod tests;
