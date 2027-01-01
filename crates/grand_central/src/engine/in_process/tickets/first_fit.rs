//! `first-fit`: where the first ticket of a band does not fit, the
//! earliest of the band's first tickets that fits goes.

use std::cmp::Reverse;

use rustc_hash::FxHashMap;

use super::{
    order::{Asks, Chooses, Key, Look, Order, Starved, REACH},
    Measure, Room, Ticket,
};
use crate::engine::framework::admission::booked::{DECODES, FIRST, PREFILL_ONLY};

pub(super) struct FirstFit {
    reach: [u64; REACH],
    taken: usize,
    walked: usize,
    starved: Option<Starved>,
    measure: Kept,
    /// A pair of this pass did not take its turn: a count behind it is measured like a pair.
    blocked_pair: bool,
    taking_pair: bool,
}

enum Kept {
    Unread,
    Moved,
    Read(Measure, bool),
}

impl FirstFit {
    #[cold]
    #[inline(never)]
    fn measured<'m>(
        kept: &'m mut Kept,
        room: &dyn Room,
        band: i32,
        pf: bool,
    ) -> (&'m Measure, bool) {
        let moved = matches!(kept, Kept::Moved);
        let pools = [FIRST | DECODES, FIRST | PREFILL_ONLY][usize::from(pf)];
        *kept = Kept::Read(room.measure(band, pools), pf);
        match kept {
            Kept::Read(measure, _) => (measure, moved),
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
            blocked_pair: false,
            taking_pair: false,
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
        let is_pair = ticket.pools & PREFILL_ONLY == 0;
        let prefill_only = !self.blocked_pair && !is_pair;
        if !first {
            let (measure, moved) = match &self.measure {
                Kept::Read(measure, cached) if *cached == prefill_only => (measure, false),
                _ => Self::measured(&mut self.measure, room, band, prefill_only),
            };
            if measure.full() {
                if moved
                    && (is_pair || !self.blocked_pair)
                    && room.candidate(ticket.part, ticket.pools, band)
                {
                    self.taking_pair = is_pair;
                    return Look::Take(at, ticket);
                }
                return Look::End;
            }
            if measure.left_by(ticket.part, ticket.pools).is_none() {
                self.blocked_pair |= is_pair;
                return Look::Past;
            }
        }
        if room.candidate(ticket.part, ticket.pools, band) {
            self.taking_pair = is_pair;
            Look::Take(at, ticket)
        } else {
            self.blocked_pair |= is_pair;
            Look::Past
        }
    }

    #[inline(always)]
    fn went(&mut self, _: &mut Order, _: Key, booked: bool) {
        self.blocked_pair |= !booked && self.taking_pair;
        self.taking_pair = false;
        self.measure = Kept::Moved;
    }
}
