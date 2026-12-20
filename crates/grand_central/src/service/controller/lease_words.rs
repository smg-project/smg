use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    time::Instant,
};

use super::frame_loads;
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
    tracking::lease::{Dispatch, Lease, LeaseId, Outcome, Said, Side, TransportClass},
    worker_host::{Members, Objects},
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
    // Read the generation off a world, never the engine's cell: the store's writer keeps a
    // replaced world a reader holds, so no telling frees a replaced generation's stages here.
    let word = || {
        if world.front().still_in_force() {
            tell(world, found, said, &listed);
        } else {
            store.with_snapshot(|standing| tell(standing, found, said, &listed));
        }
    };
    let told = catch_unwind(AssertUnwindSafe(word));
    let Err(payload) = told else {
        store.call_returned();
        return false;
    };
    // A payload's own drop can panic: the engine's helper frees it under a catch of its own.
    release(payload);
    store.call_faulted()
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
    let hearers = Hearers {
        issuing: issuing(world, &found.record.lease),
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
    };
    // A request that booked its part on an admission's load limits: its booking
    // ends behind the word, at the drop of the value made below.
    let booked = found.record.picked.booked();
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

struct WakeOwed<'a>(&'a StoreSnapshot);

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
                admitted.counted_side(lease.1, side, None);
            }
            return;
        }
        let sent = |dispatch| sent_on_file(found, said, dispatch);
        world
            .front()
            .lease_said(lease, &said, || stood_on(found), sent);
    }
}

/// `None` for a send counted nowhere.
fn sent_on_file(found: &Sides, said: Said, dispatch: Dispatch) -> (Side, Option<(u32, u32)>) {
    let index = dispatch.target_index;
    let Some(decode) = found.decode else {
        let single = lease_events::SINGLE_SEND;
        let of = |held: &HeldDecision<'_>| lease_events::held_at_send(held, single, index);
        return (single, found.with_held_single(said, of));
    };
    let side = dispatch.side;
    if side == Side::Decode {
        let counted =
            (decode.state.is_issued() && !decode.untold) || decode.target_at(index).is_some();
        return (side, counted.then_some((decode.tokens, 0)));
    }
    let mut held = None;
    found.with_held_pair(said, |lent, _| {
        held = Some(lease_events::held_at_send(lent, side, index));
    });
    (side, held)
}

fn stood_on(found: &Sides) -> Target {
    let record = &found.record;
    let own = record.target_at(record.lease.target_index);
    let (id, dp_rank) = own.unwrap_or((record.target, 0));
    let pair = found.decode.map(|decode| {
        let stands = decode.target_at(decode.target_index);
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

pub(crate) fn count_ended(
    store: &MemoryStore,
    world: &StoreSnapshot,
    objects: &Objects<Members>,
    found: &Sides,
    outcome: &Outcome,
) {
    if outcome.class != TransportClass::Ok || !matches!(outcome.side, Side::Single | Side::Decode) {
        return;
    }
    let on = stood_on(found);
    let (picked, went) = match (found.decode, on.pair) {
        (Some(d), Some(p)) if outcome.side == Side::Decode => {
            (d.picked, (p.decode_id, p.decode_dp_rank))
        }
        _ => (found.record.picked, (on.id, on.dp_rank)),
    };
    let skip = picked.untaken() || picked.restored();
    let (Some((_, LeaseState::Dispatched { at })), false) = (found.side(outcome.side), skip) else {
        return;
    };
    let span = u64::from(outcome.duration_micros);
    let record = |w: &StoreSnapshot| {
        let (sent, ended) = (
            w.micros(at),
            w.micros(found.record.issued_at).saturating_add(span),
        );
        let mut seeded = None;
        let mut seed = || *seeded.get_or_insert_with(|| frame_loads::seed_rank(w, objects, went));
        for (count, delay) in w.spec().engine().counting_ended() {
            count.completed(went, sent, ended, delay, &mut seed);
        }
    };
    if world.front().still_in_force() {
        record(world);
    } else {
        store.with_snapshot(record);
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
    let again = issued_again(world, engine, found, at, listed);
    tell(world, &again, said, listed);
}

fn issued_again(
    world: &StoreSnapshot,
    engine: Option<Stood<'_>>,
    found: &Sides,
    at: Instant,
    listed: &impl Fn(WorkerId, u16) -> bool,
) -> Sides {
    let again = found.issued_again();
    // The counts first, whoever hears: a stage that unwinds below leaves
    // the decode counted, and its dispatch enters no count.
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
        }
    });
    if let Some(engine) = engine {
        again.with_issues(|lease, decision| {
            if lease_events::stages_hear(decision, lease.side) {
                issued_later(world, engine, lease, decision, at);
            }
        });
    }
    again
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
