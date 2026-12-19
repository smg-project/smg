//! `best-fit`: at every turn of a band, the ticket of the band's first tickets whose part leaves
//! the least of a worker's own room on its tightest load limit goes, and a tie goes to the
//! earlier one. Nobody passes a starved ticket: those first tickets end at one that waited its
//! entry's threshold.
//!
//! The order keeps nothing beside the arrivals. A ticket's part states the numbers that its
//! admission's load limits count it by, and the room says which worker's room it is set against
//! at a turn ([`Room::measure`]).
//!
//! A pass reads each ticket of its reach off the file once, and keeps the part it found for its
//! later turns. Only the pass's own turns add a ticket to the band, remove one or change its
//! part, so what the pass keeps is the band's first tickets as they stand at each turn.

use std::cmp::Reverse;

use rustc_hash::FxHashMap;

use super::{
    order::{Asks, Chooses, Key, Look, Order, Starved, REACH},
    Part, Room, Ticket,
};

/// One ticket of a pass's reach, as the pass read it off the file.
#[derive(Clone, Copy)]
struct Read {
    id: u64,
    /// Its part, which a waiting ticket keeps from its filing.
    part: Part,
    /// The pools it books on.
    pools: u8,
    /// Whether its booking lost its room: the pass looks at it no more.
    lost: bool,
}

impl Read {
    /// No ticket: a place of the reach that none stands in yet.
    const NONE: Self = Self {
        id: 0,
        part: Part {
            tokens: 0,
            uncached: 0,
        },
        pools: 0,
        lost: false,
    };
}

/// One pass of `best-fit`: the band's first tickets as it read them, and
/// what became of the tickets it gave.
pub(super) struct BestFit {
    /// The band's first tickets that wait, by arrival, 32 at the most: the first `held` places.
    reach: [Read; REACH],
    /// How many tickets stand in `reach`.
    held: usize,
    /// The number behind the last ticket read: the band's next ticket has that number or later.
    behind: u64,
    /// Whether the reach has ended: the band holds no ticket behind it, or the next is starved.
    whole: bool,
    /// The place in `reach` of the ticket the last turn gave.
    given: usize,
    /// How many bookings lost their room.
    gone: usize,
    /// Which tickets are starved at the pass's instant ([`Starved`]): taken at its first fill.
    starved: Option<Starved>,
}

impl BestFit {
    /// Reads the band's next tickets into the free places of the reach: all 32 at a pass's first
    /// turn, and one behind each turn that booked. Each ticket is read once a pass.
    ///
    /// Nobody passes a starved ticket: the reach ends at the first ticket that waited its entry's
    /// `starvation_threshold_ms`, as the walk of `first-fit` does. A ticket's age is one compare
    /// of its issue time with one time of the pass. The band's first ticket may be the younger
    /// one: a new leader files an older leader's ticket ahead of its own, its age counted from
    /// that filing.
    ///
    /// The pass's band is the order's first ([`super::File::chosen`]), so a first fill reads its
    /// tickets from the order's head with no search; a later fill searches once for its place
    /// behind the last ticket read. Either walk ends at the first ticket of another band.
    #[inline(always)]
    fn fill(&mut self, order: &Order, tickets: &FxHashMap<u64, Ticket>, asks: Asks) {
        if self.whole || self.held == REACH {
            return;
        }
        let (band, ..) = asks;
        let starved = *self.starved.get_or_insert_with(|| Starved::of(asks));
        let mut next = if self.behind == u64::MIN {
            debug_assert!(
                order.first().is_none_or(|at| at.0 == Reverse(band)),
                "a pass of another band than the order's first"
            );
            order.range(..)
        } else {
            order.range((Reverse(band), self.behind)..)
        };
        while let Some(free) = self.reach.get_mut(self.held) {
            let Some(&(Reverse(of), id)) = next.next() else {
                self.whole = true;
                return;
            };
            if of != band {
                self.whole = true;
                return;
            }
            self.behind = id.saturating_add(1);
            let Some(ticket) = tickets.get(&id) else {
                continue;
            };
            if starved.at(ticket.issued) {
                self.whole = true;
                return;
            }
            *free = Read {
                id,
                part: ticket.part,
                pools: ticket.pools,
                lost: false,
            };
            self.held += 1;
        }
    }
}

impl Chooses for BestFit {
    /// Every turn of the band goes to the pass: the ticket that leaves the least room goes ahead
    /// of the band's earliest, which takes no turn by arrival ahead of the pass.
    const EVERY_TURN: bool = true;

    /// Nothing is read here: the first turn reads the band's tickets.
    #[inline(always)]
    fn start(_: &Order, _: i32) -> Self {
        Self {
            reach: [Read::NONE; REACH],
            held: 0,
            behind: u64::MIN,
            whole: false,
            given: 0,
            gone: 0,
            starved: None,
        }
    }

    /// One turn's choice. Of the band's first tickets as they stand now, 32 at the most
    /// ([`REACH`]), it gives the one whose part would fit ([`Room::candidate`]) and leaves the
    /// least room on the measure load limit ([`Room::measure`]); a tie stays with the earliest.
    /// The measure is read once a turn, ahead of the walk, and no look writes a count.
    ///
    /// A measure at its ceiling ends the turn: no part fits, so no ticket is read or looked at.
    /// A part that asks more than the measure's room gets no look
    /// ([`super::Measure::left_by`]); nor does a ticket that would leave as much as the choice so
    /// far or more, since a tie stays with the earlier one. So a turn looks only at tickets that
    /// can fit and would better its choice: an ask is 32 looks at the most.
    ///
    /// Each ask chooses again: the turn before took a worker's room, so the measure may be
    /// another worker's. A ticket whose booking lost its room is passed for the rest of the pass
    /// ([`Self::went`]). The pass ends at the first ask that finds no ticket to give, and once 32
    /// bookings lost their room. No look reads a clock: each ticket was asked its age as the pass
    /// read it into the reach ([`Self::fill`]).
    #[inline(always)]
    fn next<'t>(
        &mut self,
        order: &Order,
        tickets: &'t mut FxHashMap<u64, Ticket>,
        room: &dyn Room,
        asks: Asks,
    ) -> Look<'t> {
        let (band, ..) = asks;
        // Nothing is left to give where the reach has ended and each ticket in it lost its
        // room: no measure is read.
        if self.gone == REACH || (self.whole && self.held == self.gone) {
            return Look::End;
        }
        let measure = room.measure(band);
        if measure.full() {
            return Look::End;
        }
        self.fill(order, tickets, asks);
        let (mut least, mut best) = (f64::INFINITY, None);
        for (at, read) in self.reach.iter().take(self.held).enumerate() {
            if read.lost {
                continue;
            }
            // No look for a part that cannot fit on the measure, nor for one that would leave
            // no less than the choice so far.
            let Some(left) = measure.left_by(read.part, read.pools) else {
                continue;
            };
            if left >= least {
                continue;
            }
            // Each is judged under its band's own ceiling, as its turn would judge it.
            if room.candidate(read.part, read.pools, band) {
                (least, best) = (left, Some((at, read.id)));
            }
        }
        let Some((at, id)) = best else {
            return Look::End;
        };
        self.given = at;
        match tickets.get_mut(&id) {
            Some(ticket) => Look::Take((Reverse(band), id), ticket),
            None => Look::End,
        }
    }

    /// What became of the ticket the last turn gave. One that booked left the order: it leaves
    /// the reach, later tickets move up a place, and the next turn reads the band's next ticket
    /// into the free one. One whose part did not book is passed for the rest of the pass: the
    /// room its look saw went to another request, and it waits on in its place.
    #[inline(always)]
    fn went(&mut self, _: &mut Order, _: Key, booked: bool) {
        if self.given >= self.held {
            return;
        }
        if booked {
            self.reach
                .copy_within(self.given + 1..self.held, self.given);
            self.held -= 1;
        } else if let Some(read) = self.reach.get_mut(self.given) {
            read.lost = true;
            self.gone += 1;
        }
    }
}
