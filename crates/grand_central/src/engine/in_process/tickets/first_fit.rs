//! `first-fit`: where the first ticket of a band does not fit, the
//! earliest of the band's first tickets that fits goes.

use std::{array, cmp::Reverse, iter::Flatten};

use rustc_hash::FxHashMap;

use super::{
    order::{Asks, Chooses, Key, Look, Order, REACH},
    Room, Ticket,
};

/// One pass of `first-fit`: the band's first tickets in their order, 32
/// at the most ([`REACH`]), as they stood ahead of the pass's turns.
pub(super) struct FirstFit {
    reach: Flatten<array::IntoIter<Option<Key>, REACH>>,
}

impl Chooses for FirstFit {
    /// The order's first tickets take their turns by arrival, each while
    /// it fits, ahead of the pass ([`super::File::fits_ahead`]). The pass
    /// asks each ticket its age itself.
    const EVERY_TURN: bool = false;

    #[inline(always)]
    fn start(order: &Order, band: i32) -> Self {
        let of_band = (Reverse(band), u64::MIN)..=(Reverse(band), u64::MAX);
        let mut reach = [None; REACH];
        for (kept, at) in reach.iter_mut().zip(order.range(of_band)) {
            *kept = Some(*at);
        }
        Self {
            reach: reach.into_iter().flatten(),
        }
    }

    /// The next ticket of the reach whose part would fit: a look at each
    /// one's part ([`Room::candidate`]), which writes no sum. So the
    /// earliest ticket that fits goes first, and then the next one, while
    /// room lasts.
    ///
    /// Nobody passes a starved ticket: the pass ends at the first ticket
    /// that waited its entry's `starvation_threshold_ms`. Past that age
    /// the band is `fifo` again.
    #[inline(always)]
    fn next<'t>(
        &mut self,
        _: &Order,
        tickets: &'t mut FxHashMap<u64, Ticket>,
        room: &dyn Room,
        (band, now, threshold): Asks,
    ) -> Look<'t> {
        let Some(at) = self.reach.next() else {
            return Look::End;
        };
        let Some(ticket) = tickets.get_mut(&at.1) else {
            return Look::Past;
        };
        if now.saturating_duration_since(ticket.issued) >= threshold {
            return Look::End;
        }
        // Each is judged under its band's own ceiling, as its turn would
        // judge it.
        if room.candidate(ticket.part, ticket.pools, band) {
            Look::Take(at, ticket)
        } else {
            Look::Past
        }
    }
}
