//! `best-fit`: of the band's first tickets the one leaving the least room on its tightest load
//! limit goes, a tie to the earlier; the reach ends at a ticket that waited half its `timeout_ms`.

use std::cmp::Reverse;

use rustc_hash::FxHashMap;

use super::{
    order::{Asks, Chooses, Key, Look, Order, Starved, REACH},
    Measure, Part, Room, Ticket,
};

#[derive(Clone, Copy)]
struct Read {
    id: u64,
    part: Part,
    pools: u8,
    lost: bool,
}

impl Read {
    const NONE: Self = Self {
        id: 0,
        part: Part {
            tokens: 0,
            uncached: 0,
            output: 0,
        },
        pools: 0,
        lost: false,
    };
}

pub(super) struct BestFit {
    reach: [Read; REACH],
    held: usize,
    behind: u64,
    whole: bool,
    given: usize,
    gone: usize,
    starved: Option<Starved>,
}

impl BestFit {
    /// The band's first ticket may be the younger: a new leader files an older leader's ticket
    /// ahead of its own, its age counted from that filing.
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
            if starved.at(ticket.ordered) {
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
    const EVERY_TURN: bool = true;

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

    /// Each ask chooses again: the measure may be another worker's.
    #[inline(always)]
    fn next<'t>(
        &mut self,
        order: &Order,
        tickets: &'t mut FxHashMap<u64, Ticket>,
        room: &dyn Room,
        asks: Asks,
    ) -> Look<'t> {
        let (band, ..) = asks;
        if self.gone == REACH || (self.whole && self.held == self.gone) {
            return Look::End;
        }
        let measure = room.measure(band);
        if measure == Measure::DEFERRED {
            return Look::Deferred;
        }
        if measure.full() {
            return Look::End;
        }
        self.fill(order, tickets, asks);
        let (mut least, mut best) = (f64::INFINITY, None);
        for (at, read) in self.reach.iter().take(self.held).enumerate() {
            if read.lost {
                continue;
            }
            let Some(left) = measure.left_by(read.part, read.pools) else {
                continue;
            };
            if left >= least {
                continue;
            }
            let Some(fits) = room.try_band(read.part, read.pools, band, false) else {
                return Look::Deferred;
            };
            if fits {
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

    /// One that did not book is passed for the rest of the pass: the room its look saw went to
    /// another request.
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
