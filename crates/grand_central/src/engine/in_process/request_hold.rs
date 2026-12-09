//! One request's hold in its host, between two asks of the engine.
//!
//! An admission that holds requests answers a request that finds no room
//! with a ticket ([`Unplaced::Held`]). Its host keeps the request, waits
//! for the ticket's turn and places the request again with the ticket.
//! [`RequestHold`] is that bookkeeping for one request: the ticket the
//! last ask left, the wait for its turn, and the ticket the next ask
//! states.

use std::{
    fmt,
    future::Future,
    mem::{self, ManuallyDrop},
    sync::OnceLock,
    time::{Duration, Instant},
};

use super::{
    request::Ticket,
    unplaced::{Turn, Unplaced},
    InProcess,
};
use crate::tracking::lease::ReleaseReason;

/// One request's hold as its host keeps it between two asks of the
/// engine: the one way a host holds a request on an admission's ticket. A
/// host that holds requests
/// ([`StageRegistry::holding_requests`](crate::stages::StageRegistry::holding_requests))
/// makes an empty one for a request that may wait. An ask at a time, it
/// then takes three steps.
///
/// 1. It states the hold's ticket in the request ([`Self::stated`]).
/// 2. It hands the hold the engine's answer for a request that was placed
///    nowhere ([`Self::keep`]).
/// 3. It reads whether the request waits ([`Self::turn`]). Where it does
///    not, the ask's answer is the request's own. Where it does, the host
///    drops that answer, awaits the wait and asks again with the hold the
///    wait answers.
///
/// A ticket handed back as it was issued would be given the admission's
/// whole wait again. The hold states the wait left instead, and the first
/// ticket's end stands for every later one: a request that is held again
/// waits no longer than its first ticket allowed.
///
/// Its two parts stand in one box, made where the first of them is
/// written, for a request the step held alone. A request that never waits
/// costs its host two words, and its hold is dropped by one test of them
/// in the host's own rows: only a hold that kept a ticket leaves them for
/// its drop.
#[derive(Default)]
pub struct RequestHold {
    /// The hold's parts, boxed at the first write of either: nothing for a
    /// request no admission held. The hold's own drop lets them go, so the
    /// field drops nothing by itself.
    parts: ManuallyDrop<OnceLock<Box<Parts>>>,
}

/// What a hold keeps for a request the admission step held.
#[derive(Default)]
struct Parts {
    /// The ticket whose turn came, with the instant at which the wait it
    /// was issued ends on this clock: what the next ask states
    /// ([`RequestHold::stated`]). It is kept as the ask's ticket is: a hold
    /// dropped behind its turn gives it up.
    turned: Option<(Kept, Instant)>,
    /// The ticket the admission step held the request on, at the ask this
    /// hold was lent to, and the engine that issued it. Written once an
    /// ask at the most.
    answer: OnceLock<Kept>,
}

/// A ticket as a hold keeps it, with the engine that issued it: between
/// its ask and its wait, and from its turn on. Dropped, it gives the
/// ticket up ([`InProcess::give_up`]): its hold was let go, as where an
/// ask unwound or a client left behind the turn. The ticket would else
/// head its band, or keep the room its turn booked, until the engine's
/// upkeep ended it. A ticket that the next ask handed back is on file no
/// more, and gives nothing up. One ticket the next ask does not hand
/// back: a controller's, where the ask had no answer or was answered that
/// ticket again. The answer then bears the ticket's own number, and the
/// hold lets the turned one go with no word ([`RequestHold::turn`]).
struct Kept(&'static InProcess, Ticket);

impl Drop for Kept {
    fn drop(&mut self) {
        self.0.give_up(self.1, ReleaseReason::Abandoned);
    }
}

impl Drop for RequestHold {
    /// One test for a hold that kept nothing, in its host's own rows. The
    /// parts of a hold that kept a ticket are let go out of line.
    #[inline(always)]
    fn drop(&mut self) {
        if self.parts.get().is_some() {
            let_go(&mut self.parts);
        }
    }
}

/// Drops the parts of a hold that kept a ticket, which gives the ticket up
/// ([`Kept`]). Few requests are held, so it stands outside every host's own
/// rows.
#[cold]
#[inline(never)]
fn let_go(parts: &mut ManuallyDrop<OnceLock<Box<Parts>>>) {
    drop(ManuallyDrop::into_inner(mem::take(parts)));
}

impl RequestHold {
    /// The ticket as the next ask states it ([`PlaceRequest::ticket`]):
    /// its number, and the wait left to it on this clock, which is the
    /// wait it was issued less the time since. The engine cuts a second
    /// ticket's wait to that number. `None` for a request whose turn has
    /// not come: its ask states no ticket.
    ///
    /// [`PlaceRequest::ticket`]: super::request::PlaceRequest::ticket
    #[inline]
    #[must_use]
    pub fn stated(&self) -> Option<Ticket> {
        let (kept, ends) = self.parts.get()?.turned.as_ref()?;
        let mut ticket = kept.1;
        let left = ends.saturating_duration_since(Instant::now()).as_micros();
        ticket.max_wait_micros = u32::try_from(left).unwrap_or(u32::MAX);
        Some(ticket)
    }

    /// Reads `unplaced`, the answer of `engine` for a request it placed
    /// nowhere, at an ask that `lent` was lent to. Where an admission
    /// holds the request ([`Unplaced::Held`]), `lent` keeps the ticket,
    /// with the engine that issued it. Any other answer is left as it is.
    ///
    /// A ticket that no hold takes is given up at once
    /// ([`InProcess::give_up`]), so a front that cannot wait leaves none
    /// on file: an ask that lent no hold, and a hold that still keeps an
    /// earlier ticket.
    #[cold]
    pub fn keep(lent: Option<&Self>, engine: &'static InProcess, unplaced: &Unplaced) {
        let Unplaced::Held(ticket) = *unplaced else {
            return;
        };
        match lent {
            // A hold that still keeps a ticket hands this one back: dropped
            // here, it is given up.
            Some(hold) => {
                let parts = hold.parts.get_or_init(Box::default);
                drop(parts.answer.set(Kept(engine, ticket)));
            }
            None => engine.give_up(ticket, ReleaseReason::Abandoned),
        }
    }

    /// Whether the admission step holds the request of the ask this hold
    /// was lent to. Its host then waits by [`Self::turn`] and reads
    /// nothing else of that ask: a helper that judges a request placed
    /// nowhere asks here first, and judges none for such a request.
    #[inline]
    #[must_use]
    pub fn waits(&self) -> bool {
        let parts = self.parts.get();
        parts.is_some_and(|parts| parts.answer.get().is_some())
    }

    /// What a host does behind an ask this hold was lent to. `None` where
    /// the admission step held nothing: the host goes on with the ask's
    /// own answer. Else the wait for the ticket's turn
    /// ([`InProcess::turn`]), on a runtime that has a timer. Either way
    /// the hold ends here, so a host keeps no hold across its wait: the
    /// wait answers the next ask's.
    ///
    /// At the turn the wait answers the hold of the next ask, which
    /// states the ticket. Past the ticket's longest wait and at the close
    /// of the step it answers the engine's word for that end
    /// ([`Turn::Waited`], [`Turn::Closed`]): the host refuses the request,
    /// with the word's retry hint. A wait dropped ahead of its end, as a
    /// host's is whose client left, gives the ticket up, polled or not:
    /// the engine's wait stands from this call. A hold dropped while it
    /// keeps a ticket gives the ticket up too: the ticket of its ask, and
    /// the ticket whose turn came where no ask handed it back.
    ///
    /// A hold gives up no ticket whose number it keeps. Under a controller
    /// an ask that states its ticket may be answered that ticket again,
    /// under its own number: where the ask had no answer, and where the
    /// controller queued it again. The turned ticket is then the ask's
    /// own, and the wait stands on it with nothing said.
    #[inline]
    #[must_use]
    pub fn turn(self) -> Option<impl Future<Output = Result<Self, Turn>> + Send> {
        // The hold ends here: its parts are taken out of it, and nothing
        // of it is left to drop.
        let mut ended = ManuallyDrop::new(self);
        let parts = ManuallyDrop::into_inner(mem::take(&mut ended.parts));
        let Parts { turned, answer } = *parts.into_inner()?;
        // The engine's wait gives the ticket up from its call on: the
        // hold's own word for the ticket ends here.
        let kept = ManuallyDrop::new(answer.into_inner()?);
        let (engine, ticket) = (kept.0, kept.1);
        let first = turned.map(|(turned, ends)| {
            // The ask's answer bears the turned ticket's own number: the
            // hold keeps that ticket, and says no word of it. Any other
            // turned ticket is given up where it drops, below.
            if turned.1.id == ticket.id {
                let _kept = ManuallyDrop::new(turned);
            }
            ends
        });
        let wait = engine.turn(ticket);
        Some(async move {
            let asked = Instant::now();
            match wait.await {
                Turn::Now => {
                    // The first ticket's end stands for every later one: a
                    // request held again states no longer wait.
                    let ends = asked + Duration::from_micros(ticket.max_wait_micros.into());
                    let ends = first.map_or(ends, |first| first.min(ends));
                    let turned = Some((Kept(engine, ticket), ends));
                    let answer = OnceLock::new();
                    let parts = OnceLock::from(Box::new(Parts { turned, answer }));
                    Ok(Self {
                        parts: ManuallyDrop::new(parts),
                    })
                }
                ended => Err(ended),
            }
        })
    }
}

impl fmt::Debug for RequestHold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let parts = self.parts.get();
        let turned = parts.and_then(|parts| parts.turned.as_ref());
        let turned = turned.map(|(kept, _)| kept.1);
        let held = parts.and_then(|parts| parts.answer.get());
        let held = held.map(|answer| answer.1);
        let mut shown = f.debug_struct("RequestHold");
        shown.field("turned", &turned).field("held", &held);
        shown.finish_non_exhaustive()
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/request_hold/tests.rs"]
mod tests;
