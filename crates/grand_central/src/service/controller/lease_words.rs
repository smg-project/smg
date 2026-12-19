//! What is said of a lease on file, told to the stages that issued it.
//!
//! A dispatch, a completion or a release reaches the stages that stood
//! when the lease was issued, on the lease's record as the store found it:
//! the generation's own, or the ones a later generation kept of them
//! ([`issuing`]). The generation asked is the one in force at the word
//! ([`told`]). Whoever applies the report calls [`told`]: a decider, a
//! session, the gateways' sweep.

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
    tracking::lease::{Dispatch, Lease, LeaseId, Outcome, Said, Side, TransportClass},
};

/// Tells the engine what was said of a lease, from the record found on file and the report,
/// entered as the decider `by` names on whichever thread applies the report. Each word goes by
/// the rule of a host that holds its decisions ([`lease_events::single`], [`lease_events::pair`])
/// over the lease as the file lends it ([`Sides::with_held_single`], [`Sides::with_held_pair`]);
/// [`tell`] says what this file adds. A dispatch is told on the target its report names by
/// index; one that names no target of the pick tells nothing. A count of sends enters a rank it
/// does not know only where `listed` says the worker stands there. A known rank takes it unasked:
/// a removal forgets the worker's ranks, and a stale rank of a listed worker may take a late
/// send that no row reads. Returns `true` where a stage's call panicked and was held, for the
/// first of a streak: its host may write a line for that one.
///
/// # Invariants
/// - A word is told by the generation in force at it: by `world` where it still holds that
///   generation (`Loaded::still_in_force`, one atomic load), else by the store's standing world.
/// - Between an apply's engine turn and the publication of its world, a word is told by the
///   generation before; no lease of the new one exists by then (decisions read published worlds).
/// - The generation is read off a world, never the engine's cell: the store's writer keeps a
///   replaced world a reader holds: no telling frees a replaced generation's stages on its thread.
/// - A stage's call that panics is held, costs no request its decision, ends no thread: the
///   event stands applied, fault counted ([`MemoryStore::lifecycle_faults`]); no later call runs.
/// - It runs under the turn of the leases' file: what it calls is bounded and takes no door of
///   the leases.
pub(crate) fn told(
    store: &MemoryStore,
    world: &StoreSnapshot,
    found: &Sides,
    said: Said,
    by: Option<DecisionSlot>,
    listed: impl Fn(WorkerId, u16) -> bool,
) -> bool {
    // The lease's own decider acts while its event is told, whichever
    // thread applies the report.
    let _acting = by.map(DecisionSlot::enter);
    // By the generation in force at the word: the caller's world where
    // it holds that generation still, and the standing world otherwise.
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
    // A payload's own drop can panic: the engine's helper frees it under a
    // catch of its own.
    release(payload);
    store.call_faulted()
}

/// The engine that hears a lease's words under `world` (`Loaded::hearing`): for a lease of the
/// world's own generation, that generation's engine; for an earlier one, what the world's
/// generation kept of the stages that stood at the issue, over the session table, which is the
/// store's engine's for every generation (the lease's claim was made in it). A stage the
/// generation built new heard no issue of the lease and hears nothing of it (no dispatch, no end,
/// no issue of a side a call decides later), but for its part that forwards to what outlived a
/// stage that stood. `None` for a lease of a generation above the world's; on one replica none
/// is on file, as a run loads its world behind every issue on its file and generations only rise.
#[inline]
pub(crate) fn issuing<'a>(world: &'a StoreSnapshot, lease: &Lease) -> Option<Stood<'a>> {
    world.front().hearing(lease.generation)
}

/// What [`told`] tells under its catch, by the generation `world` holds. It picks who hears
/// (stages by [`issuing`], counts of sends by the engine in force), dates a chosen decode's issue
/// by the read of the dispatch's frame on the store's clock, and adds the file's own parts: a
/// lease filed again ([`tell_again`]), a release's end of a send ([`end_released`]), and values
/// that act at their drop, behind the word ([`Unbooks`], [`PairEnds`], [`OutWord`]).
fn tell(world: &StoreSnapshot, found: &Sides, said: Said, listed: &impl Fn(WorkerId, u16) -> bool) {
    if let Some(at) = found.filed_again_by(said) {
        return tell_again(world, found, said, at, listed);
    }
    let hearers = Hearers {
        issuing: issuing(world, &found.record.lease),
        sends: world.spec().engine(),
        listed,
        // Dispatched with a send: not issued as the file found it, and its dispatch named a
        // target of its pick (one that named none entered no count). Each side's own record
        // keeps that.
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
    if let Said::Completed(outcome) = &said {
        count_ended(world, found, outcome);
    }
    // A request that booked its part on an admission's load limits: its booking
    // ends behind the word, at the drop of the value made below.
    let booked = found.record.picked.booked();
    let lease = found.record.lease.id;
    // A release behind a dispatch ends a send: the counts hear it first.
    // A release alone reads a state, each side's own, and the end is told
    // out of line.
    if matches!(said, Said::Released(..)) {
        let went = |state| matches!(state, LeaseState::Dispatched { .. });
        if went(found.record.state) || found.decode.is_some_and(|decode| went(decode.state)) {
            end_released(world, found, &said);
        }
    }
    if found.decode.is_none() {
        // Under a document that states a limit of tokens, a single's end and release also end
        // its charge's word, at the same drop: the value is made whether or not it booked.
        let settles = Settles::of(hearers.sends, said);
        let pools = if booked { lease_events::FIRST_POOL } else { 0 };
        let ends = booked || settles.is_some();
        // Under a document that lets an arrival put a request out (such a request stands
        // booked), a booked lease's word moves what its controller keeps of it for an arrival.
        // Made first, the value drops behind the word and behind the booking's end.
        let outs = booked && hearers.sends.puts_out();
        let _out = outs.then(|| OutWord(world, found, said));
        let _ends = ends.then(|| Unbooks(world, lease, pools, settles));
        found.with_held_single(said, |held| lease_events::single(&hearers, held, said));
        return;
    }
    // Under a document that states a limit of tokens, a pair's words also move or end the word
    // of its charge, at the same drop ([`PairEnds`]).
    let trues = hearers.sends.admitted().is_some_and(|on| on.trues_up());
    // A booked pair's word moves what its controller keeps of the lease
    // for an arrival too, as a single's does, by a value made first.
    let outs = booked && hearers.sends.puts_out();
    let _out = outs.then(|| OutWord(world, found, said));
    let _ends = (booked || trues).then(|| PairEnds(world, found, said));
    let micros = |at| world.micros(at);
    found.with_held_pair(said, |held, said| {
        lease_events::pair(&hearers, held, said, micros);
    });
}

/// Ends at its drop the booking of a lease whose request booked its part on an admission's load
/// limits ([`PickRecord::booked`](crate::store::PickRecord)), on the pools it names, then the
/// limits' part of a single's end or release ([`Settles`]). [`tell`] makes it ahead of the word,
/// so both end behind the word, and all the same where a stage's call unwinds the telling. A
/// value made for the limits alone names no pool. A single's lease ends its one pool at every
/// word; a pair's has [`PairEnds`]. The engine in force is asked: a lease of an earlier document
/// keeps no booking there, as that document's load limits went with it.
struct Unbooks<'a>(&'a StoreSnapshot, LeaseId, u8, Option<Settles<'a>>);

impl Drop for Unbooks<'_> {
    /// Cold and out of line: a lease whose request booked nothing, and
    /// whose document trues nothing up, makes no such value.
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {
        let (world, lease, pools, settles) = (self.0, self.1, self.2, self.3);
        let key = Key::Lease(lease.0);
        // A value made for the limits alone names no pool: its lease
        // keeps no booking to end.
        if pools != 0 || settles.is_none() {
            if let Some(admitted) = world.spec().engine().admitted() {
                admitted.unbook(key, pools);
                // A part that came off a worker may give it room again.
                world.front().wake_owed_orders();
            }
        }
        if let Some(settles) = settles {
            settles.end(world, key);
        }
    }
}

/// Moves, at its drop, what a controller keeps of a booked lease for an arrival that may put its
/// request out (`can_preempt`), under a document whose admission states that right. Made ahead of
/// [`Unbooks`] and [`PairEnds`], it reads the word (`Loaded::lease_said`) behind the word's
/// telling and the booking's end. A send lists the lease; its end or release takes it off. One that
/// ends with no byte sent after an arrival named it was put out: counted, and its room goes to the
/// order of tickets once the workers its sides stood on are restated ([`stood_on`]). A pair's
/// first end can leave its other side listed ([`ended_alone`]). The engine in force is asked: a
/// lease of an earlier document stands on no list there.
struct OutWord<'a>(&'a StoreSnapshot, &'a Sides, Said);

impl Drop for OutWord<'_> {
    /// Cold and out of line, as [`Unbooks`]' is.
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

/// The counted side and its tokens with what its worker holds of them, or `None` for a send
/// counted nowhere. A decode counts its own tokens.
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

/// The workers the sides of `found` stand on, as one target: a single's worker, or a pair's
/// prefill with its decode. Each is the worker its side books as the file found it ahead of the
/// word: the one a dispatch took, or the pick's first where none was sent. The end of a lease
/// that was put out restates them, and no other ([`OutWord`]). A chosen decode was sent
/// nothing, and its restate reads what stood.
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

/// Counts a good end of a single or a decode on the rank its dispatch named among its pick's
/// targets, dated by the read of that dispatch's frame plus the span its gateway states: later
/// than the true end by that frame's lag. A prefill's end and an encode's are left out: no stage
/// prices one yet.
fn count_ended(world: &StoreSnapshot, found: &Sides, outcome: &Outcome) {
    let priced = matches!(outcome.side, Side::Single | Side::Decode);
    if outcome.class != TransportClass::Ok || !priced {
        return;
    }
    let on = stood_on(found);
    let (untaken, went) = match (found.decode, on.pair) {
        (Some(decode), Some(pair)) if outcome.side == Side::Decode => (
            decode.picked.untaken(),
            (pair.decode_id, pair.decode_dp_rank),
        ),
        _ => (found.record.picked.untaken(), (on.id, on.dp_rank)),
    };
    if let (Some((_, LeaseState::Dispatched { at })), false) = (found.side(outcome.side), untaken) {
        let sent = world.micros(at);
        for count in world.spec().engine().counting_ended() {
            count.completed(went, sent, sent + u64::from(outcome.duration_micros));
        }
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

/// [`Unbooks`] for a word of a pair's lease. At its drop the booking ends on the pools the word
/// names ([`ended_by`]), then the word of the pair's charge moves or ends by the pair's rule
/// ([`Settles::of_pair`], [`Settles::end_pair`]), both by the decode side as the file found it
/// ahead of the word. [`tell`] makes it where the request booked a part or the document states a
/// limit of tokens; it holds what the teller was handed, and its drop reads the rest.
struct PairEnds<'a>(&'a StoreSnapshot, &'a Sides, Said);

impl Drop for PairEnds<'_> {
    /// Cold and out of line, as [`Unbooks`]' is.
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {
        let (world, found, said) = (self.0, self.1, self.2);
        let key = Key::Lease(found.record.lease.id.0);
        let engine = world.spec().engine();
        let decode = found.decode.as_ref();
        if found.record.picked.booked() {
            if let Some(admitted) = engine.admitted() {
                admitted.unbook(key, ended_by(said, decode));
                // A part that came off a worker may give it room again.
                world.front().wake_owed_orders();
            }
        }
        if let Some(settles) = Settles::of_pair(engine, said, decode) {
            settles.end_pair(world, key);
        }
    }
}

/// The limits' part of a lease's word under a document that states a limit of tokens: the word
/// of the request's charge ([`Admitted::charged`]) is moved or ended at the drop of [`Unbooks`]
/// or [`PairEnds`], even where a stage's call unwinds the telling. Of a single's: a good end
/// trues the limits up by its frame's counts at a read of the engine's clock, a failed one keeps
/// the charge untrued ([`Admitted::settled_under`]), a release ends it untrued, the charge kept
/// ([`Admitted::given_up_under`]), and a dispatch has none; a pair's goes by [`Self::end_pair`].
/// The engine in force is asked: a lease of an earlier document trues nothing up, nor one filed
/// again behind its deadline's release (that release took the word).
#[derive(Clone, Copy)]
struct Settles<'a> {
    /// What the engine in force keeps of its admissions.
    admitted: &'a Admitted,
    /// The word told, as it was said to the file: an end or a release,
    /// and of a pair's lease the dispatch of a decode that stood chosen.
    said: Said,
}

impl<'a> Settles<'a> {
    /// The limits' part of `said`, a word of a single's lease, where
    /// `engine` is the engine in force. `None` for a dispatch, and under
    /// a document that states no limit of tokens.
    #[inline]
    fn of(engine: &'a Engine, said: Said) -> Option<Self> {
        // The document's word first: under a document that turns no
        // admission on, a word of any kind pays this one test.
        let admitted: &Admitted = engine.admitted().filter(|on| on.trues_up())?;
        if matches!(said, Said::Dispatched(..)) {
            return None;
        }
        Some(Self { admitted, said })
    }

    /// The limits' part of `said`, a word of a pair's lease, under `engine` (the engine in force),
    /// by `decode` as the file found it ahead of the word. `None` under a document that states no
    /// limit of tokens, and for any dispatch but a chosen decode's to a target of its pick (that
    /// one says the side went with no decode call). A dispatch that names no target sends
    /// nothing: the file leaves the side chosen, and the word stays with it.
    #[inline]
    fn of_pair(engine: &'a Engine, said: Said, decode: Option<&DecodeSide>) -> Option<Self> {
        // The document's word first, as for a single's lease.
        let admitted: &Admitted = engine.admitted().filter(|on| on.trues_up())?;
        if let Said::Dispatched(dispatch, _) = said {
            // The file's own test of a chosen decode's dispatch.
            let went = decode.is_some_and(|side| {
                side.state.is_chosen() && side.target_at(dispatch.target_index).is_some()
            });
            if dispatch.side != Side::Decode || !went {
                return None;
            }
        }
        Some(Self { admitted, said })
    }

    /// Ends the word kept under `key`, the number of a single's lease, by
    /// the word told. `world` lends the engine's clock for a true-up.
    fn end(self, world: &StoreSnapshot, key: Key) {
        match self.said {
            Said::Completed(outcome) => {
                let clock = || world.front().clock().micros(Instant::now());
                self.admitted.settled_under(key, &outcome, clock);
            }
            Said::Released(..) => {
                // A controller's word holds no estimate: nothing moves.
                self.admitted.given_up_under(key);
            }
            Said::Dispatched(..) => {}
        }
    }

    /// [`Self::end`] for a pair's lease, by `InProcess::told_settling`'s rule. Each word goes by
    /// its `Admitted` rule: a dispatch by [`Admitted::went`], the decode's end by
    /// [`Admitted::settled_under`], the prefill's end or release by [`Admitted::never_went_under`],
    /// a decode's release by [`Admitted::decode_given_up_under`], and a no-side release by
    /// [`Admitted::given_up_under`], which gives the pair up and keeps the request's charge.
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

/// The pools on which a pair's booking ends behind `said`. A dispatch ends its own side's part (a
/// count took the send: a profile's, or the admissions' own for a side its sessions rule keeps);
/// a decode's end or release ends the decodes' part; a release naming no side ends both. The
/// prefill's end or release ends both too, but for an issued decode its sessions rule keeps
/// ([`DecodeSide::untold`]): no count took it, so its part books on to its own next word.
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

/// Ends the send of each side that `said`, a release, ends behind its dispatch, as the engine's
/// rule does not (no guard says such a release): a single's, a pair's prefill's, and a decode's
/// its sessions rule keeps (the rule ends an issued decode's). A side read again as still waiting
/// ends no send, nor does one whose dispatch named no target of its pick: no count took that
/// send, and an end would take another request's off its worker's load limit.
#[cold]
#[inline(never)]
fn end_released(world: &StoreSnapshot, found: &Sides, said: &Said) {
    let sends = world.spec().engine();
    if !sends.ends_sends() {
        return;
    }
    let said = *said;
    let went = |state| matches!(state, LeaseState::Dispatched { .. });
    // A dispatch that named no target of the pick entered no count.
    let own = went(found.record.state) && !found.record.picked.untaken();
    let Some(decode) = found.decode else {
        if own {
            found.with_held_single(said, |held| {
                lease_events::released_send_ended(sends, held, Side::Single);
            });
        }
        return;
    };
    // A kept decode alone: the rule ends a decode its stages heard of.
    let kept = decode.untold && went(decode.state) && !decode.picked.untaken();
    if !own && !kept {
        return;
    }
    // A release of a pair ends the send of each side it names, and of
    // both where it names none: the file lends it a side at a time, or
    // once under the word that names none where both sides are live.
    found.with_held_pair(said, |held, said| {
        if own && matches!(said, Said::Released(None | Some(Side::Prefill), _)) {
            lease_events::released_send_ended(sends, held, Side::Prefill);
        }
        if kept && matches!(said, Said::Released(None | Some(Side::Decode), _)) {
            lease_events::released_send_ended(sends, held, Side::Decode);
        }
    });
}

/// [`tell`] for the dispatch `said` that filed its lease again ([`Sides::filed_again_by`]), read
/// at `at`: the issue of each side its deadline's end took is told first ([`issued_again`]), then
/// the dispatch goes by [`tell`]'s rule over the lease as its file holds it again, where no side
/// stands released as abandoned, so it comes here once. A dispatch that found its lease on file
/// never comes here.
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

/// Tells the stages each side's issue of a lease its late dispatch filed again, so every dispatch
/// and end they hear follows an issue; returns the lease as its file holds it ahead of that
/// dispatch ([`Sides::issued_again`]). Hearers: `engine` ([`issuing`]) and the stages each side's
/// word names ([`lease_events::stages_hear`]), under the file's pick, dated `at`.
///
/// # Invariants
/// - The session table hears no issue (the first decision's claim stands through the deadline's
///   end), and a side its sessions rule keeps from the profile is told none, as at its first.
/// - The counts of sends in force take a pair's decode here unless its sessions rule keeps it,
///   ahead of every stage, so a stage that unwinds leaves it counted; its dispatch enters none.
/// - A count that still holds the side's first issue holds the decode twice, until its worker's
///   next report or the count's time limit.
/// - A single is counted at the dispatch that filed it again, not here: the lease this returns
///   says no issue of its was counted ([`Sides::issued_again`]). A count that still holds its
///   first issue holds it twice, as it holds such a decode.
/// - A stage's call that unwinds here comes ahead of the dispatch's telling: no count takes that
///   dispatch and the table hears none; the lease stands on file as dispatched, fault counted.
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

/// Tells `engine`'s stages an issue the store files behind a lease's first decision: of a pair's
/// decode side a decode call files, or of a side a late dispatch files again ([`issued_again`]).
/// An issue is dated when the store files the side, on the store's clock: a side filed in its
/// decision bears that decision's instant; here `at` is the decider's read at a decode call, or
/// the read of the dispatch's frame that filed the side again. A chosen side sent with no call is
/// told by [`lease_events::pair`], dated by the read of its dispatch's frame ([`tell`]). The lease
/// on file keeps the first decision's instant for its other words.
///
/// A stage that dates its bookings by its issues reads a date far behind its newest as a clock
/// that went back, and ends what it passed: so a later issue bears neither the first decision's
/// instant nor a gateway's dispatch date. Inline at each caller: a decode call tells its issue
/// here at each decision.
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
