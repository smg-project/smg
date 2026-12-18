//! A host keeps a held request between placement attempts on an admission ticket.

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

/// A host using `StageRegistry::holding_requests` starts each request that may wait
/// with an empty hold. Pass [`Self::stated`] to each placement and give any unplaced
/// answer to [`Self::keep`]. Check [`Self::waits`] before interpreting that answer.
///
/// Dropping the hold gives up both the current ticket and any turned ticket
/// that the next attempt hasn't handed back.
#[derive(Default)]
pub struct RequestHold {
    /// Box both parts on the first write. The hold drops them itself.
    parts: ManuallyDrop<OnceLock<Box<Parts>>>,
}

#[derive(Default)]
struct Parts {
    /// The next attempt's ticket and deadline on this host's clock.
    turned: Option<(Kept, Instant)>,
    /// At most one held answer per attempt, with its issuing engine.
    answer: OnceLock<Kept>,
}

/// On unwind or disconnect, give up the ticket so it cannot block its band
/// or reserve room until upkeep. A ticket already handed back is off file.
/// See [`RequestHold::turn`] for the case where the same number returns.
struct Kept(&'static InProcess, Ticket);

impl Drop for Kept {
    fn drop(&mut self) {
        self.0.give_up(self.1, ReleaseReason::Abandoned);
    }
}

impl Drop for RequestHold {
    #[inline(always)]
    fn drop(&mut self) {
        if self.parts.get().is_some() {
            let_go(&mut self.parts);
        }
    }
}

#[cold]
#[inline(never)]
fn let_go(parts: &mut ManuallyDrop<OnceLock<Box<Parts>>>) {
    drop(ManuallyDrop::into_inner(mem::take(parts)));
}

impl RequestHold {
    /// Until the turn arrives, pass no ticket. Then pass the same number with only
    /// the remaining wait in microseconds. The engine limits a new ticket to that
    /// remainder, so another hold cannot restart the first ticket's wait.
    #[inline]
    #[must_use]
    pub fn stated(&self) -> Option<Ticket> {
        let (kept, ends) = self.parts.get()?.turned.as_ref()?;
        let mut ticket = kept.1;
        let left = ends.saturating_duration_since(Instant::now()).as_micros();
        ticket.max_wait_micros = u32::try_from(left).unwrap_or(u32::MAX);
        Some(ticket)
    }

    /// Pass the hold lent to this attempt and the engine that returned `unplaced`.
    /// Only [`Unplaced::Held`] supplies a ticket. This call immediately gives it up
    /// if there is no hold or the hold already has an answer.
    #[cold]
    pub fn keep(lent: Option<&Self>, engine: &'static InProcess, unplaced: &Unplaced) {
        let Unplaced::Held(ticket) = *unplaced else {
            return;
        };
        match lent {
            Some(hold) => {
                let parts = hold.parts.get_or_init(Box::default);
                drop(parts.answer.set(Kept(engine, ticket)));
            }
            None => engine.give_up(ticket, ReleaseReason::Abandoned),
        }
    }

    /// If true, discard the answer and await the future from [`Self::turn`].
    #[inline]
    #[must_use]
    pub fn waits(&self) -> bool {
        let parts = self.parts.get();
        parts.is_some_and(|parts| parts.answer.get().is_some())
    }

    /// Returns `None` without a held answer. Use the attempt's own result then.
    /// Otherwise await the turn on a runtime with a timer and retry with the returned
    /// hold. On timeout ([`Turn::Waited`]) or shutdown ([`Turn::Closed`]), refuse the
    /// request with the supplied retry hint.
    ///
    /// Dropping an unfinished wait gives up the ticket even before the first poll.
    /// A controller retry may return the turned ticket's number when the controller
    /// gave no answer or queued the request again. Keep that ticket for the new wait.
    #[inline]
    #[must_use]
    pub fn turn(self) -> Option<impl Future<Output = Result<Self, Turn>> + Send> {
        let mut ended = ManuallyDrop::new(self);
        let parts = ManuallyDrop::into_inner(mem::take(&mut ended.parts));
        let Parts { turned, answer } = *parts.into_inner()?;
        // The engine's wait takes over cleanup at creation, before the first poll.
        let kept = ManuallyDrop::new(answer.into_inner()?);
        let (engine, ticket) = (kept.0, kept.1);
        let first = turned.map(|(turned, ends)| {
            // Dropping the same ticket here would give it up before the new wait.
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
