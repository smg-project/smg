//! `first-fit`: where the first ticket of a band does not fit, the
//! earliest of the band's first tickets that fits goes.

use std::{array, cmp::Reverse, iter::Take};

use rustc_hash::FxHashMap;

use super::{
    order::{Asks, Chooses, Key, Look, Order, Starved, REACH},
    Room, Ticket,
};

/// One pass of `first-fit`: the band's first tickets in their order, 32
/// at the most ([`REACH`]), as they stood ahead of the pass's turns.
pub(super) struct FirstFit {
    /// The tickets the pass took, and no place behind the last of them:
    /// a pass over one ticket walks one place.
    reach: Take<array::IntoIter<Key, REACH>>,
    /// Which tickets are starved at the pass's instant ([`Starved`]):
    /// taken at the pass's first look, the first to hear its asks.
    starved: Option<Starved>,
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
        let mut reach = [(Reverse(0), 0); REACH];
        let mut taken = 0;
        for (kept, at) in reach.iter_mut().zip(order.range(of_band)) {
            *kept = *at;
            taken += 1;
        }
        Self {
            reach: reach.into_iter().take(taken),
            starved: None,
        }
    }

    /// The next ticket of the reach whose part would fit: a look at each
    /// one's part ([`Room::candidate`]), which writes no sum. So the
    /// earliest ticket that fits goes first, and then the next one, while
    /// room lasts.
    ///
    /// Nobody passes a starved ticket: the pass ends at the first ticket
    /// that waited its entry's `starvation_threshold_ms`. Past that age
    /// the band is `fifo` again. Each ticket is asked its age by one
    /// compare of its issue time with one time of the pass.
    #[inline(always)]
    fn next<'t>(
        &mut self,
        _: &Order,
        tickets: &'t mut FxHashMap<u64, Ticket>,
        room: &dyn Room,
        asks: Asks,
    ) -> Look<'t> {
        let (band, ..) = asks;
        let Some(at) = self.reach.next() else {
            return Look::End;
        };
        let Some(ticket) = tickets.get_mut(&at.1) else {
            return Look::Past;
        };
        let starved = *self.starved.get_or_insert_with(|| Starved::of(asks));
        if starved.at(ticket.issued) {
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
