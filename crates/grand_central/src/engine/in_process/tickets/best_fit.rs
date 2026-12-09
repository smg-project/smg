//! `best-fit`: at every turn of a band, the ticket of the band's first
//! tickets whose part leaves the least room on the tightest load limit
//! goes, and a tie goes to the earlier one. Nobody passes a ticket that
//! waited half of its queue's longest wait: those first tickets end at
//! such a one.
//!
//! The order keeps nothing beside the arrivals. A ticket's part states the
//! numbers that its admission's load limits book it by, and the room says
//! which load limit is the tightest at a turn ([`Room::measure`]). So the
//! order reads no new fact of a request, and a ticket's record keeps
//! nothing for it.
//!
//! A pass reads each ticket of its reach off the file once, and keeps the
//! part it found for its later turns. No ticket joins a band, leaves it or
//! changes its part under a pass, but by the pass's own turns: so what the
//! pass keeps is the band's first tickets as they stand at each turn.

use std::cmp::Reverse;

use rustc_hash::FxHashMap;

use super::{
    order::{AgeCut, Asks, Chooses, Key, Look, Order, REACH},
    Part, Room, Ticket,
};

/// One ticket of a pass's reach, as the pass read it off the file.
#[derive(Clone, Copy)]
struct Read {
    /// The ticket's number.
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
    /// The band's first tickets that wait, by arrival, 32 at the most:
    /// the first `held` places.
    reach: [Read; REACH],
    /// How many tickets stand in `reach`.
    held: usize,
    /// The number behind the last ticket read: the band's next ticket has
    /// that number, or a later one.
    behind: u64,
    /// Whether the reach has ended: the band holds no ticket behind it,
    /// or the next one is passed no more.
    whole: bool,
    /// The place in `reach` of the ticket the last turn gave.
    given: usize,
    /// How many bookings lost their room.
    gone: usize,
    /// Which tickets are passed no more at the pass's instant
    /// ([`AgeCut`]): taken at the pass's first fill, the first to hear
    /// its asks.
    waited: Option<AgeCut>,
}

impl BestFit {
    /// Reads the band's next tickets into the free places of the reach:
    /// all 32 at a pass's first turn, and one behind each turn that
    /// booked. Each ticket is read off the file once a pass.
    ///
    /// Nobody passes a ticket that waited half of its queue's longest
    /// wait: the reach ends at the first such ticket, as the walk of
    /// `first-fit` does. Each ticket is asked its age as it is read, one
    /// compare of its issue time with one time of the pass. The band's
    /// first ticket may be the younger one: a new leader files an older
    /// leader's ticket ahead of its own, with its age counted from that
    /// filing.
    ///
    /// The pass's band is the order's first ([`super::File::chosen`]), so
    /// its tickets stand at the order's head. A pass's first fill reads
    /// them from there, with no search of the order. A later one searches
    /// for its place once, behind the last ticket read. Either walk ends
    /// at the first ticket of another band: the key says its band.
    #[inline(always)]
    fn fill(&mut self, order: &Order, tickets: &FxHashMap<u64, Ticket>, asks: Asks) {
        if self.whole || self.held == REACH {
            return;
        }
        let (band, ..) = asks;
        let waited = *self.waited.get_or_insert_with(|| AgeCut::of(asks));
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
            if ticket.passed_no_more(waited) {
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
    /// The order gives every turn of its band: the ticket that leaves the
    /// least room goes ahead of the band's earliest one, which takes no
    /// turn by arrival ahead of the pass.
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
            waited: None,
        }
    }

    /// One turn's choice. Of the band's first tickets as they stand now,
    /// 32 at the most ([`REACH`]), it gives the one whose part would fit
    /// ([`Room::candidate`]) and leaves the least room on the measure load
    /// limit ([`Room::measure`]). A tie stays with the earliest. The
    /// measure is read once a turn, ahead of the walk, and no look writes
    /// a sum.
    ///
    /// A measure that stands at its ceiling ends the turn: no part fits
    /// there, so no ticket is read and none gets a look. That is the turn
    /// behind the one that filled the room.
    ///
    /// What a part would leave is set against the measure ahead of its
    /// look. A part that asks more than the measure's room cannot fit
    /// there: its ticket gets no look ([`super::Measure::left_by`]). A ticket
    /// that would leave as much as the choice so far, or more, is never
    /// the choice, since a tie stays with the earlier one: it gets no
    /// look either. So a turn looks at the tickets that can fit and would
    /// better its choice, and an ask is 32 looks at the most.
    ///
    /// Each ask chooses again: the turn ahead of it booked a part, so the
    /// load limits' sums moved and the tightest of them may be another.
    /// A ticket whose booking lost its room is passed for the rest of the
    /// pass ([`Self::went`]). The pass ends at the first ask that finds
    /// no ticket to give, and once 32 bookings lost their room. No look
    /// reads a clock: each ticket was asked its age as the pass read it
    /// into the reach ([`Self::fill`]).
    #[inline(always)]
    fn next<'t>(
        &mut self,
        order: &Order,
        tickets: &'t mut FxHashMap<u64, Ticket>,
        room: &dyn Room,
        asks: Asks,
    ) -> Look<'t> {
        let (band, ..) = asks;
        // Nothing is left to give where the reach has ended and each
        // ticket in it lost its room: no measure is read.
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
            // A part that cannot fit on the measure gets no look. Of the
            // others, only one that would leave less than the choice so
            // far can be the choice: no other gets a look either.
            let Some(left) = measure.left_by(read.part, read.pools) else {
                continue;
            };
            if left >= least {
                continue;
            }
            // Each is judged under its band's own ceiling, as its turn
            // would judge it.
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

    /// What became of the ticket the last turn gave. One that took its
    /// turn left the order: it leaves the reach, the later tickets move up
    /// a place, and the next turn reads the band's next ticket into the
    /// free one. One whose part did not book is passed for the rest of the
    /// pass: the room its look saw went to another request, and it waits
    /// on in its place.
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
