//! The one rule that tells a lease's events ([`Said`]) to those who hear them.

use std::time::Instant;

pub(crate) use super::framework::admission::booked::{
    booked, key, BookingKey, DECODE_POOL, FIRST_POOL,
};
use super::{
    decision::{Decision, Target},
    decision_engine::HeldDecision,
    framework::{
        admission::booked::{Bookings, Key},
        Engine, Issuing, Stated,
    },
    view::{tokens_or_text, Session, WorkerId},
};
use crate::tracking::{
    lease::{Lease, ReleaseReason, Said, Side},
    rank_credit::RankSend,
};

/// True but for a side its binding's sessions rule placed alone and keeps from the profile; such a
/// side is told to the session table at its dispatch and to no stage ahead of its end.
#[inline]
pub(crate) fn stages_hear(decision: &Decision, side: Side) -> bool {
    decision.pick().is_none_or(|pick| match side {
        Side::Decode => !pick.decode_untold(),
        Side::Single | Side::Prefill | Side::Encode => !pick.untold(),
    })
}

/// Zero for a dispatch to any target but the pick's first, or where no share or no size is stated.
pub(crate) fn holding(decision: &Decision, lease: &Lease) -> u32 {
    held_at(decision, lease, usize::from(lease.target_index))
}

fn held_at(decision: &Decision, lease: &Lease, index: usize) -> u32 {
    let Some(pick) = decision.pick() else {
        return 0;
    };
    pick.share_at(index).held_of(lease.prompt_size())
}

/// A decode carries its own prompt size and takes no credit for the cached prefix.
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

/// The side the counts take a single's send on, whatever side its frame names: its end gives back
/// what its dispatch took.
pub(crate) const SINGLE_SEND: Side = Side::Single;

struct SingleSend<'a, 'h> {
    held: &'a HeldDecision<'h>,
    lease: &'a Lease,
    booked_by_lease: bool,
}

impl Stated for SingleSend<'_, '_> {
    #[inline(always)]
    fn holding(&self) -> u32 {
        holding(self.held.decision, self.lease)
    }

    #[inline(always)]
    fn booked(&self) -> Option<BookingKey> {
        let key = if self.booked_by_lease {
            Key::Lease(self.held.lease.id.0)
        } else {
            booked(self.held.decision, self.held.lease)?
        };
        Some((self.held.lease.generation, key))
    }
}

struct PairSend<'a> {
    decision: &'a Decision,
    lease: &'a Lease,
    booked_by_lease: bool,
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
    fn booked(&self) -> Option<BookingKey> {
        let booked =
            self.booked_by_lease || self.decision.pick().is_some_and(|p| p.targets.booked());
        booked.then_some((self.lease.generation, Key::Lease(self.lease.id.0)))
    }
}

pub(crate) struct Hearers<'a, I, L, D> {
    /// `None`: no session table or stage hears.
    pub issuing: Option<I>,
    pub sends: &'a Engine,
    pub listed: L,
    pub dispatched: D,
    pub single_issued: bool,
    pub booked_by_lease: bool,
    pub decode_at: Option<u64>,
}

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
        booked_by_lease: false,
        decode_at: None,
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

/// `sends` is the engine whose document counted the send, and that document still stands.
pub(crate) fn sent_ended_of_host(sends: &Engine, sent: RankSend) {
    sends.sent_ended(sent);
}

/// A dispatch goes to the counts of sends, the session table, then the stages: a stage that unwinds
/// leaves the count and the table written.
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
            // A single sent to the pick's first target was counted where its issue was told on a
            // controller's file; one sent to another target is counted here.
            let issued = hearers.single_issued && dispatch.target_index == 0;
            if own && !issued {
                let (listed, id, dp_rank) = (hearers.listed, target.id, target.dp_rank);
                let listed = move || listed(id, dp_rank);
                if I::BOOKS {
                    let stated = SingleSend {
                        held,
                        lease: &lease,
                        booked_by_lease: hearers.booked_by_lease,
                    };
                    hearers
                        .sends
                        .dispatched_held(&lease, &target, counted, since, listed, stated);
                } else {
                    let stated = || holding(held.decision, &lease);
                    hearers
                        .sends
                        .dispatched_held(&lease, &target, counted, since, listed, stated);
                }
            } else if !own {
                let (listed, id, dp_rank) = (hearers.listed, target.id, target.dp_rank);
                let listed = move || listed(id, dp_rank);
                if I::BOOKS {
                    let stated = SingleSend {
                        held,
                        lease: &lease,
                        booked_by_lease: hearers.booked_by_lease,
                    };
                    hearers
                        .sends
                        .dispatched_untold(&lease, &target, counted, since, listed, stated);
                } else {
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
        // No count took a send, so none ends here; a file that releases behind a dispatch ends that
        // send ahead of this event (`released_send_ended`).
        Said::Released(_, reason) => {
            if let Some(engine) = hearers.issuing {
                if I::BOOKS {
                    // The booking ends ahead of the stages' word: a stage that panics at it leaves
                    // none.
                    engine.unbooked(held, FIRST_POOL);
                }
                engine.released(held.lease, reason);
            }
        }
    }
}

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

#[inline(always)]
pub(crate) fn decode_lent(held: &HeldDecision<'_>) -> Option<Lease> {
    let first = held.decision.pick()?.targets.first()?;
    let issued = decode_as_issued(held.lease, first, held.decode.session)?;
    Some(Lease {
        tokens: held.decode.tokens,
        chars: held.decode.chars,
        bytes: held.decode.bytes,
        ..issued
    })
}

pub(crate) fn decode_target(decision: &Decision) -> Option<Target> {
    let pair = decision.pick()?.targets.first()?.pair?;
    Some(Target {
        id: pair.decode_id,
        dp_rank: pair.decode_dp_rank,
        ..Target::default()
    })
}

pub(crate) fn booked_decode_in_flight(decision: &Decision) -> bool {
    decision
        .pick()
        .is_some_and(|pick| pick.targets.booked_decode_in_flight())
}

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
            let own = stages_hear(held.decision, dispatch.side);
            if !own {
                let (listed, id, dp_rank) = (hearers.listed, target.id, target.dp_rank);
                let listed = move || listed(id, dp_rank);
                let side = dispatch.side;
                if I::BOOKS {
                    let stated = PairSend {
                        decision: held.decision,
                        lease: &lease,
                        booked_by_lease: hearers.booked_by_lease,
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
            // A decode sent to the pick's first target was counted where its issue was told, unless
            // it stood chosen: this dispatch is then its issue.
            let counted = dispatch.side == Side::Decode && !chosen && dispatch.target_index == 0;
            if !counted {
                let (listed, id, dp_rank) = (hearers.listed, target.id, target.dp_rank);
                let listed = move || listed(id, dp_rank);
                let (decision, told) = (held.decision, &lease);
                debug_assert_eq!(told.side == Side::Decode, dispatch.side == Side::Decode);
                if I::BOOKS {
                    let stated = PairSend {
                        decision,
                        lease: told,
                        booked_by_lease: hearers.booked_by_lease,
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
            if counted && I::BOOKS && booked_decode_in_flight(held.decision) {
                engine.unbooked(held, DECODE_POOL);
            }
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
            let counts = hearers.sends.ends_sends();
            let stages = hearers.issuing.filter(|engine| engine.takes_completed());
            if !counts && stages.is_none() {
                return;
            }
            let decode = if outcome.side == Side::Decode {
                decode_lent(held)
            } else {
                None
            };
            if counts {
                if ends_a_send(&hearers.dispatched, held.decision, outcome.side) {
                    pair_send_ended(hearers.sends, held, said, dated(decode, hearers.decode_at));
                }
                // At the prefill's end the booked part of a decode that never went leaves with it,
                // ahead of the stages' event.
                if I::BOOKS && outcome.side == Side::Prefill {
                    if let Some(engine) = hearers.issuing {
                        engine.left(held);
                    }
                }
                if I::BOOKS
                    && outcome.side == Side::Decode
                    && !chosen
                    && booked_decode_in_flight(held.decision)
                {
                    if let Some(engine) = hearers.issuing {
                        engine.unbooked(held, DECODE_POOL);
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
    if hearers.sends.ends_sends() {
        pair_send_ended(hearers.sends, held, said, dated(decode, hearers.decode_at));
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

/// Ends what [`ends_behind`] found of a request's booking in `bookings`, its lease's own
/// document's table, as [`single`] and [`pair`] do. A dispatch ends its side's part with no send:
/// the engine in force counts that send.
#[cold]
#[inline(never)]
pub(crate) fn unbooked_behind(
    bookings: &Bookings,
    held: &HeldDecision<'_>,
    said: Said,
    (key, pools, leaves): (Key, u8, bool),
) {
    match said {
        Said::Dispatched(..) | Said::Completed(..) if pools != 0 => bookings.unbook(key, pools),
        Said::Dispatched(..) | Said::Completed(..) => {}
        Said::Released(..) => bookings.ended(held, pools),
    }
    if leaves {
        bookings.left(held);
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

fn dated(mut decode: Option<Lease>, at: Option<u64>) -> Option<Lease> {
    if let (Some(lease), Some(at)) = (&mut decode, at) {
        lease.issued_micros = at;
    }
    decode
}

#[inline(never)]
fn pair_send_ended(sends: &Engine, held: &HeldDecision<'_>, said: Said, decode: Option<Lease>) {
    if held.decode.chosen {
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
            // No count took a kept decode ahead of its dispatch.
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

struct Sent<'a> {
    lease: &'a Lease,
    went: (WorkerId, u16),
    side: Side,
    index: usize,
}

impl<'a> Sent<'a> {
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

/// The caller has checked [`Engine::ends_sends`], and at a completion [`ends_a_send`].
#[inline(always)]
fn send_ended(sends: &Engine, decision: &Decision, sent: Sent<'_>) {
    let Sent {
        lease,
        went,
        side,
        index,
    } = sent;
    if stages_hear(decision, side) {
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

/// Call only where [`Engine::ends_sends`] holds, for a side dispatched to a target of its pick,
/// ahead of the rule's own release event; not for a decode its stages heard of.
#[cfg(feature = "controller")]
#[cold]
#[inline(never)]
pub(crate) fn released_send_ended(sends: &Engine, held: &HeldDecision<'_>, side: Side) {
    if side == Side::Decode {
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
