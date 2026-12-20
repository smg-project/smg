//! The one rule that tells a lease's events ([`Said`]) to those who hear them.
//!
//! The lease's host lends back what the decision's holder kept
//! ([`HeldDecision`]): the pick, the lease as issued and the target taken.
//! [`single`] and [`pair`] build from it the lease and the target each hearer
//! is told under, a pair a side at a time. They take no lock and keep nothing.
//! A request's guard and a controller's file of leases lend in the same form
//! (`Sides::with_held_single`, `Sides::with_held_pair`), so both hosts run
//! this one rule; the host names the hearers ([`Hearers`], [`of_host`]).
//!
//! - The counts of sends are the engine in force's, whatever spec issued the
//!   lease, and are told ahead of the issuing engine. A pair's decode, and a
//!   single a controller's file says its counts took at its issue
//!   ([`Hearers::single_issued`]), are not told again at a dispatch to the
//!   pick's first target.
//! - The session table and the stages are the issuing engine's ([`Issuing`]):
//!   behind a later spec's start, the stages it kept, for the event kinds they
//!   name. Only the engine itself is told where a booking on an admission's
//!   load limits ends ([`Issuing::BOOKS`]).
//! - A side its sessions rule keeps from the profile is told to the session
//!   table at its dispatch and to no stage ahead of its end ([`stages_hear`]).
//!   Under a spec that turns an admission on, the admissions' own count takes
//!   its dispatch ([`Engine::dispatched_untold`]) and its end
//!   ([`Engine::untold_ended`]).
//! - A send's end is told only under a spec whose admission states a load
//!   limit ([`Engine::send_ended`]), and only for a send a count took
//!   ([`ends_a_send`], [`pair_send_ended`], `released_send_ended`).

use std::time::Instant;

pub(crate) use super::framework::admission::booked::{booked, key, DECODE_POOL, FIRST_POOL};
use super::{
    decision::{Decision, Target},
    decision_engine::HeldDecision,
    framework::{
        admission::{booked::Key, Admitted},
        Engine, Issuing, Stated,
    },
    view::{tokens_or_text, Session, WorkerId},
};
use crate::tracking::{
    lease::{Lease, ReleaseReason, Said, Side},
    rank_credit::RankSend,
};

/// Whether the stages hear the issue and the dispatch of `side` of
/// `decision`, and the profile counts that side among its sends: true but
/// for a side its binding's sessions rule placed alone (following a pin of
/// the key, or by its own assignment) and keeps from the profile
/// ([`RulePlaced::Untold`](crate::document::spec::RulePlaced::Untold)).
/// Such a side is told to the session table at its dispatch, where the
/// key's pin moves, and to no stage ahead of its end. A stage that prices
/// what it sent a worker still reads it in its host's count of requests on
/// that worker. A pair is asked a side at a time, each side placed under
/// its own key: the pick states the prefill side's answer, and its pairs
/// the decode side's
/// ([`Pair::decode_placing`](super::decision::Pair::decode_placing)).
#[inline]
pub(crate) fn stages_hear(decision: &Decision, side: Side) -> bool {
    decision.pick().is_none_or(|pick| match side {
        Side::Decode => !pick.decode_untold(),
        Side::Single | Side::Prefill | Side::Encode => !pick.untold(),
    })
}

/// The tokens of its prompt the dispatch's worker holds: the decision's
/// share ([`Pick::share_at`](super::decision::Pick::share_at)) of the size
/// `lease` states ([`Lease::prompt_size`]). Zero for a dispatch to any
/// target but the pick's first, or where no share or no size is stated.
/// Only a count of sends that credits a send's remainder reads it, at the
/// dispatch or, for a single a controller counts there, at the issue.
pub(crate) fn holding(decision: &Decision, lease: &Lease) -> u32 {
    held_at(decision, lease, usize::from(lease.target_index))
}

/// [`holding`] for a send that took the target at `index` of its pick,
/// under a lease that may name another: a single request's lease as it
/// was issued, at the request's end.
fn held_at(decision: &Decision, lease: &Lease, index: usize) -> u32 {
    let Some(pick) = decision.pick() else {
        return 0;
    };
    pick.share_at(index).held_of(lease.prompt_size())
}

/// The prompt size and its held prefix as charged at dispatch. A decode
/// carries its own prompt size and takes no credit for the cached prefix.
pub(crate) fn held_at_send(held: &HeldDecision<'_>, side: Side, index: u8) -> (u32, u32) {
    if side == Side::Decode {
        return (tokens_or_text(held.decode.tokens, held.decode.bytes), 0);
    }
    let cached = if stages_hear(held.decision, side) {
        held_at(held.decision, held.lease, usize::from(index))
    } else {
        0
    };
    (held.lease.prompt_size(), cached)
}

/// The side the counts take a single's send on, whatever side its frame
/// names: its end gives back what its dispatch took, and its listing frees
/// what their sums hold (`lease_words::sent_on_file`).
pub(crate) const SINGLE_SEND: Side = Side::Single;

/// What a single's dispatch states of its request ([`Stated`]) where the
/// requests of its engine book their parts on an admission's load limits
/// ([`Issuing::BOOKS`]): what its host lends of the decision the dispatch
/// is held under, and the lease it is told under. It states what the
/// send's worker holds as every dispatch does, and the word of the part
/// its request booked. Under any other hearer a dispatch states the first
/// word alone, by a closure.
struct SingleSend<'a, 'h> {
    held: &'a HeldDecision<'h>,
    lease: &'a Lease,
}

impl Stated for SingleSend<'_, '_> {
    #[inline(always)]
    fn holding(&self) -> u32 {
        holding(self.held.decision, self.lease)
    }

    #[inline(always)]
    fn booked(&self) -> Option<Key> {
        booked(self.held.decision, self.held.lease)
    }
}

/// What the dispatch of a pair's side states of its request
/// ([`Stated`]) where the requests of its engine book their parts, as a
/// single's does ([`SingleSend`]). A pair's pick states what its prefill
/// holds, and nothing of its decode: a count counts a decode's send
/// whole. The pair's booking is kept under its lease, whose number both
/// sides' leases bear.
struct PairSend<'a> {
    decision: &'a Decision,
    lease: &'a Lease,
}

impl Stated for PairSend<'_> {
    #[inline(always)]
    fn holding(&self) -> u32 {
        match self.lease.side {
            Side::Decode => 0,
            Side::Single | Side::Prefill | Side::Encode => holding(self.decision, self.lease),
        }
    }

    #[inline(always)]
    fn booked(&self) -> Option<Key> {
        let pick = self.decision.pick()?;
        pick.targets.booked().then_some(Key::Lease(self.lease.id.0))
    }
}

/// Who hears a lease's words, as the lease's host says it. The rule tells
/// them in its one order ([`single`], [`pair`]): a host says which engine
/// is which.
pub(crate) struct Hearers<'a, I, L, D> {
    /// The issuing engine, whose session table and stages hear the lease, or behind a
    /// later spec's start the stages it kept ([`Issuing`]). `None`: no table or stage hears.
    pub issuing: Option<I>,
    /// The engine in force, whatever spec decided the lease: its counts of sends take a
    /// dispatch, and the send's end where its admission states a load limit.
    pub sends: &'a Engine,
    /// Whether a worker stands at a rank. A count of sends asks it of a
    /// rank it does not know ([`Engine::dispatched_sent`]).
    pub listed: L,
    /// Whether the host heard the dispatch of a side ahead of the event. Asked only of
    /// a completion's side, under a load limit ([`ends_a_send`]).
    pub dispatched: D,
    /// Whether the counts of sends took the lease's single where its issue was told
    /// ([`Engine::single_issued`]): a controller's file says so of a record that bears the word
    /// (`PickRecord::issue_counted`). A host that holds its decisions says no: its guard tells the
    /// dispatch where the guard is made.
    pub single_issued: bool,
}

/// The hearers of a host that holds its decisions. `issuing` is what stood
/// when the lease was issued and hears its words: the engine in force, or
/// behind a later document the stages that document kept. `sends` is the
/// engine in force: each of its counts of sends takes the dispatch once,
/// and a count takes a send at a rank it does not know yet. The test is a
/// type of no size: such a host pays for none. So is the word of a
/// side's dispatch: a guard says the dispatch first where an end comes
/// with none
/// ([`DecisionGuard::completed`](crate::tracking::DecisionGuard::completed)),
/// so each side such a host ends was dispatched.
pub(crate) fn of_host<I: Issuing>(
    issuing: I,
    sends: &Engine,
) -> Hearers<'_, I, impl Fn(WorkerId, u16) -> bool + Copy, impl Fn(Side) -> bool> {
    Hearers {
        issuing: Some(issuing),
        sends,
        listed: |_, _| true,
        dispatched: |_| true,
        single_issued: false,
    }
}

/// The counts' part of a dispatch, for a send that no lease states: the
/// send of a placement that owes it under no lease
/// ([`Placement::sent`](crate::tracking::Placement::sent)), told by a host
/// that holds its decisions. Each count of sends of `sends`, the engine in
/// force, takes it once, and a count takes it at a rank it does not know
/// yet: what [`of_host`] says of a lease's dispatch. No session table and
/// no stage is told: such a placement is made only under a document where
/// a count alone takes a lease's word
/// ([`Engine::owes_sends_alone`]).
pub(crate) fn sent_of_host(sends: &Engine, sent: RankSend) {
    sends.sent(sent, || true);
}

/// The counts' part of an end, for a send that no lease states
/// ([`sent_of_host`]): each count of sends of `sends` is told the end, as
/// it is told the end of a single's send under a lease ([`send_ended`]).
/// `sends` is the engine whose document counted the send, and that
/// document still stands (`InProcess::sent_ended`).
pub(crate) fn sent_ended_of_host(sends: &Engine, sent: RankSend) {
    sends.sent_ended(sent);
}

/// Tells one event of a single's lease, as its host lends it back, to those
/// who hear it: a dispatch under the lease as issued with the event's index,
/// on the target taken; an end under the lease moved to that target; a
/// release under the lease as issued.
///
/// A dispatch goes to the counts of sends, the session table, then the
/// stages: a stage that unwinds leaves the count and the table written. A
/// single whose issue the counts took ([`Hearers::single_issued`]) and that
/// went to the pick's first target goes to no count of sends: they hold it
/// since that issue. A kept pick ([`stages_hear`]) goes to the table and to no
/// count of sends or stage; under a spec that turns an admission on, the
/// admissions' own count takes it and its booked part ends there
/// ([`Engine::dispatched_untold`]).
/// An end and a release reach no stage but the issuing engine's; an end
/// goes first to the engine in force's counts ([`send_ended`]).
pub(crate) fn single<I: Issuing, L: Fn(WorkerId, u16) -> bool + Copy, D: Fn(Side) -> bool>(
    hearers: &Hearers<'_, I, L, D>,
    held: &HeldDecision<'_>,
    said: Said,
) {
    match said {
        Said::Dispatched(dispatch, _) => {
            let lease = Lease {
                target_index: dispatch.target_index,
                ..*held.lease
            };
            let target = Target {
                id: held.target.id,
                dp_rank: held.target.dp_rank,
                ..Target::default()
            };
            let (side, since) = (dispatch.side, dispatch.since_decision_micros);
            let counted = SINGLE_SEND;
            let own = stages_hear(held.decision, counted);
            // A single sent to the pick's first target was counted where its
            // issue was told on a controller's file: this dispatch tells the
            // counts nothing. One sent to another target is counted here.
            let issued = hearers.single_issued && dispatch.target_index == 0;
            if own && !issued {
                // The test goes to the count by value, with the worker and
                // the rank it is asked of: a test of no size leaves the
                // count no hearer to reach.
                let (listed, id, dp_rank) = (hearers.listed, target.id, target.dp_rank);
                let listed = move || listed(id, dp_rank);
                if I::BOOKS {
                    // The lease's engine may book parts on load limits: the
                    // dispatch also states its request's part, which only
                    // those load limits ask.
                    let stated = SingleSend {
                        held,
                        lease: &lease,
                    };
                    hearers
                        .sends
                        .dispatched_held(&lease, &target, counted, since, listed, stated);
                } else {
                    // What the worker holds of the prompt is the decision's
                    // own statement: a count that credits a send's remainder
                    // asks for it, and no other does.
                    let stated = || holding(held.decision, &lease);
                    hearers
                        .sends
                        .dispatched_held(&lease, &target, counted, since, listed, stated);
                }
            } else if !own {
                // A kept pick: no count of sends takes its send. The part
                // its request booked ([`SingleSend`]) is read behind the
                // admission's test, so a spec with no admission never reads it.
                let (listed, id, dp_rank) = (hearers.listed, target.id, target.dp_rank);
                let listed = move || listed(id, dp_rank);
                if I::BOOKS {
                    let stated = SingleSend {
                        held,
                        lease: &lease,
                    };
                    hearers
                        .sends
                        .dispatched_untold(&lease, &target, counted, since, listed, stated);
                } else {
                    // A hearer whose requests book no part states none.
                    hearers
                        .sends
                        .dispatched_untold(&lease, &target, counted, since, listed, || 0);
                }
            }
            let Some(engine) = hearers.issuing else {
                return;
            };
            engine.dispatched_table(&lease, &target, side);
            if own {
                engine.dispatched_stages(&lease, &target, side, since);
            }
        }
        Said::Completed(outcome) => {
            // The request's one send ended: the counts of the engine in
            // force take it, ahead of what the issuing engine hears. A
            // request that no count took ends none (`ends_a_send`).
            if hearers.sends.ends_sends()
                && ends_a_send(&hearers.dispatched, held.decision, SINGLE_SEND)
            {
                let went = (held.target.id, held.target.dp_rank);
                let index = usize::from(held.index);
                let sent = Sent {
                    lease: held.lease,
                    went,
                    side: SINGLE_SEND,
                    index,
                };
                send_ended(hearers.sends, held.decision, sent);
            }
            let Some(engine) = hearers.issuing else {
                return;
            };
            let lease = Lease {
                target_index: held.index,
                booked: held.target.id,
                ..*held.lease
            };
            engine.completed(&lease, &outcome);
        }
        // A guard says a release in place of a dispatch: no count took a
        // send, so none ends here. A file that releases behind a dispatch
        // ends that send ahead of this event (`released_send_ended`).
        Said::Released(_, reason) => {
            if let Some(engine) = hearers.issuing {
                if I::BOOKS {
                    // A request given up ahead of its send books no part
                    // from here. The booking ends ahead of the stages'
                    // word: a stage that panics at it leaves none.
                    engine.unbooked(held, FIRST_POOL);
                }
                engine.released(held.lease, reason);
            }
        }
    }
}

/// The decode side's lease as issued beside `prefill`, the prefill side's:
/// it books the decode of `first`, the pick's first target, and states the
/// decode side's own session verdict, which that target's pair keeps
/// ([`Pair::decode_verdict`](super::decision::Pair::decode_verdict)).
/// `None` where that target names no pair.
pub(crate) fn decode_as_issued(prefill: &Lease, first: &Target, session: Session) -> Option<Lease> {
    let pair = first.pair?;
    Some(Lease {
        side: Side::Decode,
        target_index: 0,
        booked: pair.decode_id,
        session,
        session_verdict: pair.decode_verdict.on(pair.decode_id),
        ..*prefill
    })
}

/// The decode side as its host lends it with a pair's lease: as issued
/// beside the prefill's ([`decode_as_issued`]), under the sizes the side
/// itself was issued under. `None` where the pick's first target names no
/// pair. Inlined, so a pair's event builds it only where it reads it.
#[inline(always)]
fn decode_lent(held: &HeldDecision<'_>) -> Option<Lease> {
    let first = held.decision.pick()?.targets.first()?;
    let issued = decode_as_issued(held.lease, first, held.decode.session)?;
    Some(Lease {
        tokens: held.decode.tokens,
        chars: held.decode.chars,
        bytes: held.decode.bytes,
        ..issued
    })
}

/// The decode a pair's pick names first, as the target a count of sends
/// takes the side's issue under ([`Engine::decode_issued`]): the decode's
/// worker and the rank of it. `None` for a decision that picks no pair.
pub(crate) fn decode_target(decision: &Decision) -> Option<Target> {
    let pair = decision.pick()?.targets.first()?.pair?;
    Some(Target {
        id: pair.decode_id,
        dp_rank: pair.decode_dp_rank,
        ..Target::default()
    })
}

/// Tells one event of a pair's lease, as its host lends it back, to those
/// who hear it ([`Hearers`], as a single's), a side at a time. An event on a
/// side the lease does not hold tells nothing.
///
/// - A dispatch goes to the counts of sends, the session table, then the
///   stages, under the side's lease as issued with the dispatch's index, on
///   the worker the side went to. A kept side ([`stages_hear`]) goes as a
///   single's does, a decode's to whichever target it goes.
/// - A completion ends the side its outcome names, the counts first
///   ([`send_ended`]); one that no count and no stage takes is told to nobody.
/// - A release ends the side it names, or both where it names none ([`pair_released`]).
///
/// # Invariants
/// - A decode not kept, issued with its prefill or by a decode call, was counted at that issue
///   ([`Engine::decode_issued`]): its dispatch to the pick's first target tells the counts nothing.
/// - A decode not kept that stands chosen (`held.decode.chosen`) is issued by its dispatch: the
///   counts take it there, and the stages hear its issue first, dated by `micros`.
/// - No stage hears of a decode while it stands chosen: it leaves with its prefill, or by a
///   release naming it alone, and either release ends it for the session table and no stage.
/// - A guard says no event for a chosen decode its host gives up by name: its booked part
///   leaves with its prefill's last event, its end or its release ([`Issuing::unbooked`]).
/// - Every event after a side's issue carries the pair's first decision's instant, as a filed
///   lease does. A decode's end names the index its host holds, the one its dispatch took.
pub(crate) fn pair<I: Issuing, L: Fn(WorkerId, u16) -> bool + Copy, D: Fn(Side) -> bool>(
    hearers: &Hearers<'_, I, L, D>,
    held: &HeldDecision<'_>,
    said: Said,
    micros: impl Fn(Instant) -> u64,
) {
    let prefill = held.lease;
    let chosen = held.decode.chosen;
    match said {
        Said::Dispatched(dispatch, at) => {
            let taken = held.target;
            let (lease, target) = match dispatch.side {
                Side::Prefill => (
                    *prefill,
                    Target {
                        id: taken.id,
                        dp_rank: taken.dp_rank,
                        ..Target::default()
                    },
                ),
                Side::Decode => {
                    let (Some(decode), Some(pair)) = (decode_lent(held), taken.pair) else {
                        return;
                    };
                    let target = Target {
                        id: pair.decode_id,
                        dp_rank: pair.decode_dp_rank,
                        ..Target::default()
                    };
                    (decode, target)
                }
                Side::Single | Side::Encode => return,
            };
            let lease = Lease {
                target_index: dispatch.target_index,
                ..lease
            };
            let since = dispatch.since_decision_micros;
            // The side's own word: the rule may keep one side of a pair
            // from the profile and leave the other to its stages.
            let own = stages_hear(held.decision, dispatch.side);
            if !own {
                // A kept side: the admissions' own count takes its send, as a
                // single's, a decode's at any target since no issue counted it.
                // The session table hears the side; no stage does.
                let (listed, id, dp_rank) = (hearers.listed, target.id, target.dp_rank);
                let listed = move || listed(id, dp_rank);
                let side = dispatch.side;
                if I::BOOKS {
                    let stated = PairSend {
                        decision: held.decision,
                        lease: &lease,
                    };
                    hearers
                        .sends
                        .dispatched_untold(&lease, &target, side, since, listed, stated);
                } else {
                    hearers
                        .sends
                        .dispatched_untold(&lease, &target, side, since, listed, || 0);
                }
                if let Some(engine) = hearers.issuing {
                    engine.dispatched_table(&lease, &target, side);
                }
                return;
            }
            // A decode sent to the pick's first target was counted where
            // its issue was told, unless it stood chosen: this dispatch is
            // then its issue.
            let counted = dispatch.side == Side::Decode && !chosen && dispatch.target_index == 0;
            if !counted {
                // The test goes to the count by value, as a single's does.
                let (listed, id, dp_rank) = (hearers.listed, target.id, target.dp_rank);
                let listed = move || listed(id, dp_rank);
                // The pick states what its prefill holds and nothing of its
                // decode, whose send a count takes whole. The side is read off
                // the lease, so the closure passes two words by value, not three.
                let (decision, told) = (held.decision, &lease);
                // A pair's decode alone is told under a decode's lease.
                debug_assert_eq!(told.side == Side::Decode, dispatch.side == Side::Decode);
                if I::BOOKS {
                    // The side states the word of its pair's part too
                    // ([`PairSend`]).
                    let stated = PairSend {
                        decision,
                        lease: told,
                    };
                    hearers.sends.dispatched_held(
                        told,
                        &target,
                        dispatch.side,
                        since,
                        listed,
                        stated,
                    );
                } else {
                    let stated = move || match told.side {
                        Side::Decode => 0,
                        Side::Single | Side::Prefill | Side::Encode => holding(decision, told),
                    };
                    hearers.sends.dispatched_held(
                        told,
                        &target,
                        dispatch.side,
                        since,
                        listed,
                        stated,
                    );
                }
            }
            let Some(engine) = hearers.issuing else {
                return;
            };
            engine.dispatched_table(&lease, &target, dispatch.side);
            if dispatch.side == Side::Decode && chosen {
                // No call issued the side: this dispatch books it, so the
                // stages hear its issue first, under the worker that serves.
                let sent = Lease {
                    booked: target.id,
                    ..lease
                };
                let issued = Lease {
                    issued_micros: micros(at),
                    ..sent
                };
                engine.decision_issued(&issued, held.decision);
                engine.dispatched_stages(&sent, &target, dispatch.side, since);
            } else {
                engine.dispatched_stages(&lease, &target, dispatch.side, since);
            }
        }
        Said::Completed(outcome) => {
            // The side's send ended: the engine in force's counts are told
            // first, behind one test of its byte. A side that no count took
            // ends none (`ends_a_send`).
            let counts = hearers.sends.ends_sends();
            // The stages hear the end where one of the issuing engine takes
            // completions. An end that no count and no stage takes stops here,
            // ahead of building the decode's lent lease.
            let stages = hearers.issuing.filter(|engine| engine.takes_completed());
            if !counts && stages.is_none() {
                return;
            }
            // The decode's lent lease is read at a decode's end alone, by
            // the count's call and by the stages' word: one build serves
            // both, ahead of the call. A prefill's end builds none.
            let decode = if outcome.side == Side::Decode {
                decode_lent(held)
            } else {
                None
            };
            if counts {
                if ends_a_send(&hearers.dispatched, held.decision, outcome.side) {
                    pair_send_ended(hearers.sends, held, said, decode);
                }
                // At the prefill's end the booked part of a decode that never
                // went leaves with it (`Issuing::left`), ahead of the stages'
                // event; behind the load-limit test, as only the engine in force books.
                if I::BOOKS && outcome.side == Side::Prefill {
                    if let Some(engine) = hearers.issuing {
                        engine.left(held);
                    }
                }
            }
            match (stages, outcome.side) {
                (Some(engine), Side::Prefill) => engine.completed(prefill, &outcome),
                (Some(engine), Side::Decode) => {
                    let (Some(decode), Some(pair)) = (decode, held.target.pair) else {
                        return;
                    };
                    if chosen {
                        return;
                    }
                    let ended = Lease {
                        target_index: held.index,
                        booked: pair.decode_id,
                        ..decode
                    };
                    engine.completed(&ended, &outcome);
                }
                (None, _) | (_, Side::Single | Side::Encode) => {}
            }
        }
        Said::Released(side, reason) => pair_released(hearers, held, said, side, reason),
    }
}

/// A pair's release ([`pair`]): the session table hears each side it ends,
/// then the stages (none for a chosen decode), the prefill's first. An issued
/// decode's send ends first where a count took it ([`pair_send_ended`]). The
/// decode's lease is the one its host lends for the pick's first target,
/// under index 0. Cold: a pair normally ends by its sides' completions.
#[cold]
#[inline(never)]
fn pair_released<I: Issuing, L: Fn(WorkerId, u16) -> bool + Copy, D: Fn(Side) -> bool>(
    hearers: &Hearers<'_, I, L, D>,
    held: &HeldDecision<'_>,
    said: Said,
    side: Option<Side>,
    reason: ReleaseReason,
) {
    let prefill = held.lease;
    let chosen = held.decode.chosen;
    let decode = decode_lent(held);
    // A release can end a decode's send: the counts are told
    // first here too, under the same test.
    if hearers.sends.ends_sends() {
        pair_send_ended(hearers.sends, held, said, decode);
    }
    let Some(engine) = hearers.issuing else {
        return;
    };
    let (pools, leaves) = released_pools(side, chosen);
    let (ends_prefill, ends_decode) = (pools & FIRST_POOL != 0, pools & DECODE_POOL != 0);
    let decode = decode.filter(|_| ends_decode);
    if I::BOOKS {
        // Each side the release ends books no part from here. The
        // booking ends ahead of the stages' words: a stage that
        // panics at one leaves none.
        engine.unbooked(held, pools);
        if leaves {
            engine.left(held);
        }
    }
    if ends_prefill {
        engine.released_table(prefill, reason);
    }
    if let Some(decode) = &decode {
        engine.released_table(decode, reason);
    }
    if ends_prefill {
        engine.released_stages(prefill, reason);
    }
    if let Some(decode) = decode.filter(|_| !chosen) {
        engine.released_stages(&decode, reason);
    }
}

/// The pools a pair's release naming `side` ends its booking on, one for each side it ends, and
/// whether the decodes' part then leaves as at the prefill's end ([`Issuing::left`]): at the
/// prefill's release alone, where one given up by name leaves and an issued kept decode's stays.
fn released_pools(side: Option<Side>, chosen: bool) -> (u8, bool) {
    let ends_prefill = matches!(side, None | Some(Side::Prefill));
    // A decode that stood chosen leaves with its prefill too.
    let ends_decode = matches!(side, None | Some(Side::Decode)) || (chosen && ends_prefill);
    let first = if ends_prefill { FIRST_POOL } else { 0 };
    let second = if ends_decode { DECODE_POOL } else { 0 };
    (first | second, ends_prefill && !ends_decode)
}

/// What a word told behind a later document ends of its request's booking: the key, the pools
/// ended, and whether the decodes' part leaves as at the prefill's end. `None` for a word that
/// ends no part, so the caller reads no index and enters no catch.
#[cold]
pub(crate) fn ends_behind(held: &HeldDecision<'_>, said: Said) -> Option<(Key, u8, bool)> {
    let pair = match held.lease.side {
        Side::Single => false,
        Side::Prefill => true,
        Side::Decode | Side::Encode => return None,
    };
    let (pools, leaves) = match said {
        Said::Dispatched(dispatch, _) => match (pair, dispatch.side) {
            (false, _) | (true, Side::Prefill) => (FIRST_POOL, false),
            (true, Side::Decode) => (DECODE_POOL, false),
            (true, Side::Single | Side::Encode) => return None,
        },
        Said::Completed(outcome) if pair && outcome.side == Side::Prefill => (0, true),
        Said::Completed(_) => return None,
        Said::Released(..) if !pair => (FIRST_POOL, false),
        Said::Released(side, _) => match released_pools(side, held.decode.chosen) {
            (0, false) => return None,
            ended => ended,
        },
    };
    Some((booked(held.decision, held.lease)?, pools, leaves))
}

/// Ends what [`ends_behind`] found of a request's booking in `admitted`, its lease's own
/// document's, as [`single`] and [`pair`] do. A dispatch ends its side's part with no send:
/// the engine in force counts that send.
#[cold]
#[inline(never)]
pub(crate) fn unbooked_behind(
    admitted: &Admitted,
    held: &HeldDecision<'_>,
    said: Said,
    (key, pools, leaves): (Key, u8, bool),
) {
    match said {
        Said::Dispatched(..) => admitted.unbook(key, pools),
        Said::Completed(_) => {}
        Said::Released(..) => admitted.ended(held, pools),
    }
    if leaves {
        admitted.left(held);
    }
}

/// Whether the completion of `side` ends a send a count took, asked under a
/// load limit. A count takes a single, a prefill and a kept side at its
/// dispatch, so the host is asked first whether the side was dispatched (a
/// guard answers by a constant). The one exception is a decode its stages
/// heard of: counted at its issue, its completion ends that send regardless.
#[inline(always)]
fn ends_a_send(dispatched: &impl Fn(Side) -> bool, decision: &Decision, side: Side) -> bool {
    dispatched(side) || (side == Side::Decode && stages_hear(decision, Side::Decode))
}

/// Ends a pair's send for `said` at the counts of `sends` ([`send_ended`]);
/// `decode` is the decode side's lent lease. A completion ends its side's send
/// on the worker it went to. A release ends no send but an issued decode's that
/// its stages heard of; a file ends a prefill or kept decode it releases behind
/// its dispatch first (`released_send_ended`). No event of a chosen decode does.
#[inline(never)]
fn pair_send_ended(sends: &Engine, held: &HeldDecision<'_>, said: Said, decode: Option<Lease>) {
    if held.decode.chosen {
        // The prefill's own end is a completion's alone.
        if let Said::Completed(outcome) = said {
            if outcome.side == Side::Prefill {
                let went = (held.target.id, held.target.dp_rank);
                send_ended(
                    sends,
                    held.decision,
                    Sent::of(held.lease, went, Side::Prefill),
                );
            }
        }
        return;
    }
    match said {
        Said::Completed(outcome) => match (outcome.side, decode, held.target.pair) {
            (Side::Prefill, ..) => {
                let went = (held.target.id, held.target.dp_rank);
                send_ended(
                    sends,
                    held.decision,
                    Sent::of(held.lease, went, Side::Prefill),
                );
            }
            (Side::Decode, Some(decode), Some(pair)) => {
                let went = (pair.decode_id, pair.decode_dp_rank);
                send_ended(sends, held.decision, Sent::of(&decode, went, Side::Decode));
            }
            _ => {}
        },
        Said::Released(None | Some(Side::Decode), _) => {
            // Of a decode its stages heard of alone: no count took a
            // kept decode ahead of its dispatch.
            let told = stages_hear(held.decision, Side::Decode);
            let first = held.decision.pick().and_then(|pick| pick.targets.first());
            let first = first.filter(|_| told);
            if let (Some(decode), Some(pair)) = (decode, first.and_then(|first| first.pair)) {
                let issued_on = (pair.decode_id, pair.decode_dp_rank);
                send_ended(
                    sends,
                    held.decision,
                    Sent::of(&decode, issued_on, Side::Decode),
                );
            }
        }
        Said::Released(..) | Said::Dispatched(..) => {}
    }
}

/// One send as its end names it: the lease it went under, the worker and
/// the rank its dispatch counted it on, its side, and the place in its
/// pick of the target it took. A count that credits a send's remainder
/// asks what that target held of the prompt, as the send's dispatch did
/// ([`held_at`]): a pair's decode states nothing held. A single's end
/// states [`SINGLE_SEND`], as its dispatch's count did ([`single`]).
struct Sent<'a> {
    lease: &'a Lease,
    went: (WorkerId, u16),
    side: Side,
    index: usize,
}

impl<'a> Sent<'a> {
    /// A send that took the target its lease names: a pair's side.
    fn of(lease: &'a Lease, went: (WorkerId, u16), side: Side) -> Self {
        let index = usize::from(lease.target_index);
        Self {
            lease,
            went,
            side,
            index,
        }
    }
}

/// Tells the counts of `sends`, the engine in force, that `sent` ended. The
/// caller has checked [`Engine::ends_sends`], and at a completion
/// [`ends_a_send`]. A side its stages hear of goes to the counts of sends
/// ([`Engine::send_ended`]); a kept side ([`stages_hear`]) to the admissions'
/// own counts, which took its send, and to none of those ([`Engine::untold_ended`]).
#[inline(always)]
fn send_ended(sends: &Engine, decision: &Decision, sent: Sent<'_>) {
    let Sent {
        lease,
        went,
        side,
        index,
    } = sent;
    if stages_hear(decision, side) {
        // What the send's worker held of its prompt is read where a count
        // gives a remainder back, and by no other end: one test of the
        // engine's byte, and a plain number to the call.
        let stated = match side {
            Side::Decode => false,
            Side::Single | Side::Prefill | Side::Encode => sends.ends_by_holding(),
        };
        let held = if stated {
            held_at(decision, lease, index)
        } else {
            0
        };
        sends.send_ended(lease, went, side, held);
    } else {
        sends.untold_ended(lease, went, side);
    }
}

/// Tells the counts of `sends`, the engine in force, the end of a send whose
/// lease a controller's file releases behind its dispatch: a single's, a
/// pair's prefill's, or a kept decode's, by `side`. No completion follows, so
/// the send ends here as one would ([`send_ended`]): on the worker the lease
/// books, under the lease `held` lends with the release. No guard says such a
/// release: a guard ends a side it sent by a completion.
///
/// The caller calls only where [`Engine::ends_sends`] holds, only for a side
/// it found dispatched to a target of its pick (a dispatch that named none
/// entered no count), and ahead of the rule's own release event ([`single`],
/// [`pair`]). Not for a decode its stages heard of: the rule ends the send of
/// an issued decode at any release ([`pair_send_ended`]).
#[cfg(feature = "controller")]
#[cold]
#[inline(never)]
pub(crate) fn released_send_ended(sends: &Engine, held: &HeldDecision<'_>, side: Side) {
    if side == Side::Decode {
        // The decode side as its host lends it ([`decode_lent`]), on the
        // decode it went to.
        if let (Some(decode), Some(pair)) = (decode_lent(held), held.target.pair) {
            let went = (pair.decode_id, pair.decode_dp_rank);
            send_ended(sends, held.decision, Sent::of(&decode, went, Side::Decode));
        }
        return;
    }
    let sent = Sent {
        lease: held.lease,
        went: (held.target.id, held.target.dp_rank),
        side,
        index: usize::from(held.index),
    };
    send_ended(sends, held.decision, sent);
}

#[cfg(test)]
#[path = "../../tests/unit/engine/lease_events/tests.rs"]
mod tests;
