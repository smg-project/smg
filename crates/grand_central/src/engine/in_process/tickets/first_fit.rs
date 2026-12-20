//! `first-fit`: where the first ticket of a band does not fit, the
//! earliest of the band's first tickets that fits goes.

use std::cmp::Reverse;

use rustc_hash::FxHashMap;

use super::{
    order::{Asks, Chooses, Key, Look, Order, Starved, REACH},
    Measure, Room, Ticket,
};

/// One pass of `first-fit`: the band's first tickets in order, at most [`REACH`] (32),
/// as they stood ahead of the pass's turns.
pub(super) struct FirstFit {
    /// The numbers of the tickets the pass took, in order; one band, so a number is a key.
    reach: [u64; REACH],
    /// How many tickets the pass took; the walk ends at the last.
    taken: usize,
    /// How many of them the pass walked.
    walked: usize,
    /// Which tickets are starved at the pass's instant ([`Starved`]), taken at its first look.
    starved: Option<Starved>,
    /// The room's measure for the band ([`Room::measure`]) that later tickets' parts are set
    /// against; read at the second ticket and again behind each ticket the pass gave.
    measure: Kept,
}

enum Kept {
    /// Not read: no look yet, or the first one alone.
    Unread,
    /// Not read since a turn of the pass moved the room.
    Moved,
    /// As last read.
    Read(Measure),
}

impl FirstFit {
    /// Reads the room's measure for `band` into `kept`; says whether a turn of the pass moved
    /// the room since the last read. Out of line: a pass over one ticket reads no measure.
    #[cold]
    #[inline(never)]
    fn measured<'m>(kept: &'m mut Kept, room: &dyn Room, band: i32) -> (&'m Measure, bool) {
        let moved = matches!(kept, Kept::Moved);
        *kept = Kept::Read(room.measure(band));
        match kept {
            Kept::Read(measure) => (measure, moved),
            // Not reached: `kept` was written above. `Measure::NONE` turns no part away.
            Kept::Unread | Kept::Moved => (&Measure::NONE, moved),
        }
    }
}

impl Chooses for FirstFit {
    /// The first tickets take turns by arrival while each fits, ahead of the pass
    /// ([`super::File::fits_ahead`]); the pass asks each ticket its age itself.
    const EVERY_TURN: bool = false;

    #[inline(always)]
    fn start(order: &Order, band: i32) -> Self {
        let of_band = (Reverse(band), u64::MIN)..=(Reverse(band), u64::MAX);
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
            starved: None,
            measure: Kept::Unread,
        }
    }

    /// The next ticket of the reach whose part would fit, by a look ([`Room::candidate`]) that
    /// writes no count: the earliest that fits goes first, then the next, while room lasts.
    ///
    /// Nobody passes a starved ticket: the pass ends at the first one that waited its entry's
    /// `starvation_threshold_ms`, and past that age the band is `fifo` again.
    ///
    /// The first ticket takes the look alone. Behind it the pass reads the room's measure
    /// ([`Room::measure`]) as a `best-fit` turn does. A full measure ends the pass, except
    /// that the first full one behind a turn that filled the room still gets one look; the
    /// pass ends there if the look refuses. A part that asks more than the measure's room
    /// gets no look ([`Measure::left_by`]).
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
        let at = (Reverse(band), id);
        let first = self.starved.is_none();
        let starved = *self.starved.get_or_insert_with(|| Starved::of(asks));
        if starved.at(ticket.issued) {
            return Look::End;
        }
        if !first {
            let (measure, moved) = if let Kept::Read(measure) = &self.measure {
                (measure, false)
            } else {
                Self::measured(&mut self.measure, room, band)
            };
            if measure.full() {
                // Behind a turn of this pass: the first look at the room the turn filled.
                if moved && room.candidate(ticket.part, ticket.pools, band) {
                    return Look::Take(at, ticket);
                }
                return Look::End;
            }
            if measure.left_by(ticket.part, ticket.pools).is_none() {
                return Look::Past;
            }
        }
        // Judged under its band's own ceiling, as its turn would.
        if room.candidate(ticket.part, ticket.pools, band) {
            Look::Take(at, ticket)
        } else {
            Look::Past
        }
    }

    /// The room moved behind the ticket given: its part booked, or the room its look saw
    /// went to another request. The measure is read again ahead of the next ticket.
    #[inline(always)]
    fn went(&mut self, _: &mut Order, _: Key, _: bool) {
        self.measure = Kept::Moved;
    }
}
