//! `first-fit`: where the first ticket of a band does not fit, the
//! earliest of the band's first tickets that fits goes.

use std::cmp::Reverse;

use rustc_hash::FxHashMap;

use super::{
    order::{Asks, Chooses, Key, Look, Order, Starved, REACH},
    Measure, Room, Ticket,
};

pub(super) struct FirstFit {
    reach: [u64; REACH],
    taken: usize,
    walked: usize,
    starved: Option<Starved>,
    measure: Kept,
}

enum Kept {
    Unread,
    Moved,
    Read(Measure),
}

impl FirstFit {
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

    /// The pass ends at the first ticket that waited half of its queue's `timeout_ms`; the
    /// first full measure behind a turn that filled the room still gets one look.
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
        if starved.at(ticket.ordered) {
            return Look::End;
        }
        if !first {
            let (measure, moved) = if let Kept::Read(measure) = &self.measure {
                (measure, false)
            } else {
                Self::measured(&mut self.measure, room, band)
            };
            if measure.full() {
                if moved && room.candidate(ticket.part, ticket.pools, band) {
                    return Look::Take(at, ticket);
                }
                return Look::End;
            }
            if measure.left_by(ticket.part, ticket.pools).is_none() {
                return Look::Past;
            }
        }
        let Some(fits) = room.try_band(ticket.part, ticket.pools, band, false) else {
            return Look::Deferred;
        };
        if fits {
            Look::Take(at, ticket)
        } else {
            Look::Past
        }
    }

    #[inline(always)]
    fn went(&mut self, _: &mut Order, _: Key, _: bool) {
        self.measure = Kept::Moved;
    }
}
