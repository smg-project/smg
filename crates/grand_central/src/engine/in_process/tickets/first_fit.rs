//! `first-fit`: where the first ticket of a band does not fit, the
//! earliest of the band's first tickets that fits goes.

use std::cmp::Reverse;

use rustc_hash::FxHashMap;

use super::{
    order::{Asks, Chooses, Key, Look, Order, Waited, REACH},
    Measure, Room, Ticket,
};

/// One pass of `first-fit`: the band's first tickets in their order, 32
/// at the most ([`REACH`]), as they stood ahead of the pass's turns.
pub(super) struct FirstFit {
    /// The numbers of the tickets the pass took, in their order. A pass
    /// reads one band, so a ticket's key is that band and its number: the
    /// reach keeps the number alone.
    reach: [u64; REACH],
    /// How many tickets the pass took. Its walk ends at the last of them:
    /// a pass over one ticket walks one place.
    taken: usize,
    /// How many of them the pass walked.
    walked: usize,
    /// Which tickets are passed no more at the pass's instant
    /// ([`Waited`]): taken at the pass's first look, the first to hear
    /// its asks.
    waited: Option<Waited>,
    /// The room's measure for the band ([`Room::measure`]), which the pass
    /// sets each later ticket's part against. Read where the pass goes on
    /// to a second ticket, and again behind each ticket the pass gave.
    measure: Kept,
}

/// What a pass holds of the room's measure.
enum Kept {
    /// Not read: the pass took no look yet, or its first one alone.
    Unread,
    /// Not read since a turn of the pass moved the room.
    Moved,
    /// As the pass last read it.
    Read(Measure),
}

impl FirstFit {
    /// Reads the room's measure for `band` into the pass, and says whether
    /// a turn of the pass moved the room since its last read. Out of line:
    /// a pass over one ticket reads no measure.
    #[cold]
    #[inline(never)]
    fn measured<'m>(kept: &'m mut Kept, room: &dyn Room, band: i32) -> (&'m Measure, bool) {
        let moved = matches!(kept, Kept::Moved);
        *kept = Kept::Read(room.measure(band));
        match kept {
            Kept::Read(measure) => (measure, moved),
            // Not reached: the place was written one row up. A measure
            // of no load limit turns no part away.
            Kept::Unread | Kept::Moved => (&Measure::NONE, moved),
        }
    }
}

impl Chooses for FirstFit {
    /// The order's first tickets take their turns by arrival, each while
    /// it fits, ahead of the pass ([`super::File::fits_ahead`]). The pass
    /// asks each ticket its age itself.
    const EVERY_TURN: bool = false;

    #[inline(always)]
    fn start(order: &Order, band: i32) -> Self {
        let of_band = (Reverse(band), u64::MIN)..=(Reverse(band), u64::MAX);
        // The places behind the tickets taken are never read.
        let mut reach = [0; REACH];
        let mut taken = 0;
        for (kept, &(_, id)) in reach.iter_mut().zip(order.range(of_band)) {
            *kept = id;
            taken += 1;
        }
        Self {
            reach,
            taken,
            walked: 0,
            waited: None,
            measure: Kept::Unread,
        }
    }

    /// The next ticket of the reach whose part would fit: a look at its
    /// part ([`Room::candidate`]), which writes no sum. So the earliest
    /// ticket that fits goes first, and then the next one, while room
    /// lasts.
    ///
    /// Nobody passes a ticket that waited half of its queue's longest
    /// wait: the pass ends at the first such ticket. Past that age the
    /// band is `fifo` again. Each ticket is asked its age by one compare
    /// of its issue time with one time of the pass.
    ///
    /// Behind its first look the pass reads the room's measure, as a turn
    /// of `best-fit` does: the tightest load limit that sizes a request
    /// ([`Room::measure`]). A measure at its ceiling holds no part of the
    /// band, so the pass ends there. A part that asks more than the
    /// measure's room fits nowhere, so its ticket gets no look
    /// ([`Measure::left_by`]). The look stays the judge of every ticket
    /// that goes: the measure only tells the parts that cannot fit. The
    /// pass's first ticket takes the look itself.
    ///
    /// A look that meets a full load limit marks it crossed, and the
    /// measure marks nothing. A turn of the pass that fills the room
    /// leaves no look behind it, so the first full measure behind a turn
    /// still gets one look: the pass ends there where the look refuses.
    #[inline(always)]
    fn next<'t>(
        &mut self,
        _: &Order,
        tickets: &'t mut FxHashMap<u64, Ticket>,
        room: &dyn Room,
        asks: Asks,
    ) -> Look<'t> {
        let (band, ..) = asks;
        if self.walked == self.taken {
            return Look::End;
        }
        // Not reached: a pass takes no more tickets than its reach holds.
        let Some(&id) = self.reach.get(self.walked) else {
            return Look::End;
        };
        self.walked += 1;
        let Some(ticket) = tickets.get_mut(&id) else {
            return Look::Past;
        };
        // One band a pass: the key is the pass's band and the number.
        let at = (Reverse(band), id);
        // The pass's first ticket is the one that takes its asks.
        let first = self.waited.is_none();
        let waited = *self.waited.get_or_insert_with(|| Waited::of(asks));
        if ticket.passed_no_more(waited) {
            return Look::End;
        }
        if !first {
            let (measure, moved) = if let Kept::Read(measure) = &self.measure {
                (measure, false)
            } else {
                Self::measured(&mut self.measure, room, band)
            };
            if measure.full() {
                // Behind a turn of this pass, this look is the first to
                // meet the room that the turn filled.
                if moved && room.candidate(ticket.part, ticket.pools, band) {
                    return Look::Take(at, ticket);
                }
                return Look::End;
            }
            if measure.left_by(ticket.part, ticket.pools).is_none() {
                return Look::Past;
            }
        }
        // Each is judged under its band's own ceiling, as its turn would
        // judge it.
        if room.candidate(ticket.part, ticket.pools, band) {
            Look::Take(at, ticket)
        } else {
            Look::Past
        }
    }

    /// The room moved behind the ticket the pass gave: its part booked, or
    /// the room its look saw went to another request. The pass reads the
    /// measure again ahead of its next ticket, as one that a turn moved.
    #[inline(always)]
    fn went(&mut self, _: &mut Order, _: Key, _: bool) {
        self.measure = Kept::Moved;
    }
}
