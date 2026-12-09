//! `smallest-first`: where room opens, the smallest ticket of a band that
//! fits goes, and a tie goes to the earlier one.
//!
//! A ticket's size is the number that its admission's load limits book it
//! by ([`size`]): its tokens left to prefill where a load limit reads them,
//! and else its prompt's tokens. The ticket's part states that number from
//! its filing. So the order reads no new fact of a request, and a ticket's
//! record keeps nothing for it.
//!
//! The order of arrival stays the one truth of the bands, the caps and the
//! count, and a starved ticket is found there. A second order holds the
//! tickets that wait under the word, by size ([`BySize`]): a filing puts
//! its ticket into both, and a ticket that leaves the first one leaves the
//! second too. A pass reads a band's smallest tickets from it, 32 at a
//! read ([`SmallestFirst`]).
//!
//! One ticket waits in the order of arrival alone: one that stands ahead
//! of a ticket that waited longer, as an older leader's number does where
//! it comes back to a new leader's file. While it stands first in its band
//! no pass by size runs, so the band's earliest ticket answers for every
//! age behind it, and nobody passes a ticket that waited half of its
//! queue's longest wait.

use std::{cmp::Reverse, collections::BTreeSet, time::Instant};

use rustc_hash::FxHashMap;

use super::{
    order::{Asks, Chooses, Key, Look, Order, REACH},
    Room, Ticket,
};
use crate::engine::framework::admission::Part;

/// The size of a ticket whose part is `part`: its tokens left to prefill
/// where the part states them, and else its prompt's tokens.
///
/// Load limits that read the tokens left to prefill state them in every
/// part they size, over a floor above zero, and a part of any other load
/// limits states none. So this is the number that the part's own load
/// limits book it by ([`Left`](super::Left)), read off the part alone: a
/// ticket kept across a pushed document keeps the size of its filing.
#[inline]
pub(super) const fn size(part: Part) -> u32 {
    if part.uncached == 0 {
        part.tokens
    } else {
        part.uncached
    }
}

/// A model's waiting tickets under `smallest-first`: the band from the
/// highest, then the ticket's size, then its number. So a band's tickets
/// stand from the smallest up, and those of one size by arrival.
#[derive(Debug, Default)]
pub(super) struct BySize(BTreeSet<(Reverse<i32>, u32, u64)>);

impl BySize {
    /// Files the ticket `id` of `band`, whose part is `part`: one insert,
    /// beside the ticket's place in the order of arrival.
    pub(super) fn joins(&mut self, band: i32, part: Part, id: u64) {
        self.0.insert((Reverse(band), size(part), id));
    }

    /// Takes the ticket `id` of `band` out, where it leaves the order of
    /// arrival: by the size that its record's part states, the one it was
    /// filed under. Where the file holds no record of it, and so no size,
    /// the ticket goes by its number: a walk of its band's tickets, from
    /// the smallest up. A ticket that waits under another order is not
    /// here, and nothing is taken.
    ///
    /// Out of line, behind the order's one test of whether a ticket waits
    /// by size ([`Order::leave`], [`Order::leave_first`]): a ticket of any
    /// other order runs none of it.
    #[cold]
    #[inline(never)]
    pub(super) fn taken_out(&mut self, band: Reverse<i32>, id: u64, ticket: Option<&Ticket>) {
        let key = match ticket {
            Some(ticket) => Some((band, size(ticket.part), id)),
            None => {
                let smallest = (band, u32::MIN, u64::MIN);
                let of_band = self.0.range(smallest..).take_while(|key| key.0 == band);
                of_band.copied().find(|key| key.2 == id)
            }
        };
        if let Some(key) = key {
            self.0.remove(&key);
        }
    }

    /// Whether no ticket waits under the word.
    #[inline(always)]
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// How many tickets wait under the word.
    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the ticket `id` of `band`, whose part is `part`, waits
    /// here: one search.
    pub(super) fn holds(&self, band: Reverse<i32>, part: Part, id: u64) -> bool {
        self.0.contains(&(band, size(part), id))
    }

    /// Whether a ticket of `band` waits here: one search.
    pub(super) fn keeps(&self, band: i32) -> bool {
        let smallest = (Reverse(band), u32::MIN, u64::MIN);
        let first = self.0.range(smallest..).next();
        first.is_some_and(|&(of, ..)| of == Reverse(band))
    }

    /// Files the tickets of `waiting` again, where a later document is put
    /// in force: every ticket that waits still, by its band and its number,
    /// from the order's last ticket back. One whose band `by_size` names
    /// stands here from then on, under the part that `record` gives for
    /// its number, and no other does: a ticket that was filed under
    /// another order is read by its size too, and a band that left the
    /// word keeps none here.
    ///
    /// A ticket that stands ahead of one that waited longer is not filed
    /// here, by the issue that `record` gives beside each part: so no
    /// ticket behind one that waits here waited longer, and the band's
    /// earliest ticket answers for the band's ages
    /// ([`Order::first_by_size`]).
    pub(super) fn filed_again(
        &mut self,
        waiting: impl Iterator<Item = (i32, u64)>,
        by_size: impl Fn(i32) -> bool,
        record: impl Fn(u64) -> Option<(Part, Instant)>,
    ) {
        self.0.clear();
        // The earliest issue among the tickets read so far of one band:
        // every one of them stands behind the ticket read next.
        let mut behind: Option<(i32, Instant)> = None;
        for (band, id) in waiting {
            let Some((part, issued)) = record(id) else {
                continue;
            };
            let earliest = behind.and_then(|(of, at)| (of == band).then_some(at));
            behind = Some((band, earliest.map_or(issued, |at| at.min(issued))));
            if by_size(band) && earliest.is_none_or(|at| at >= issued) {
                self.joins(band, part, id);
            }
        }
    }

    /// Reads the numbers of the band's smallest tickets into `reach`, from
    /// the smallest up, and answers how many it read: the band's reach, 32
    /// at the most ([`REACH`]). Written where the pass keeps them: a read
    /// copies no list. One search finds the band's smallest ticket, and the
    /// read goes on from it while the band lasts: no search finds its end.
    fn read(&self, band: i32, reach: &mut [u64; REACH]) -> usize {
        let smallest = (Reverse(band), u32::MIN, u64::MIN);
        let mut held = 0;
        for (kept, &(of, _, id)) in reach.iter_mut().zip(self.0.range(smallest..)) {
            if of != Reverse(band) {
                break;
            }
            *kept = id;
            held += 1;
        }
        held
    }
}

/// One pass of `smallest-first`: the numbers of the band's smallest
/// tickets from the smallest up, as they stood ahead of the read's turns,
/// and how many the read holds, 32 at the most ([`REACH`]). Then how far
/// the pass stands in them, how many of them took their turns, and the
/// part and the pools of the ticket that the pass last found too large.
pub(super) struct SmallestFirst {
    reach: [u64; REACH],
    held: usize,
    at: usize,
    gave: usize,
    too_large: Option<(Part, u8)>,
}

impl Chooses for SmallestFirst {
    /// The order gives every turn of its band: the smallest ticket that
    /// fits goes ahead of the band's earliest one. Behind the pass the
    /// turn's own rows try the band's earliest ticket, as they try an
    /// order's first ticket under every order.
    const EVERY_TURN: bool = true;

    #[inline(always)]
    fn start(order: &Order, band: i32) -> Self {
        let mut reach = [0; REACH];
        let held = order
            .by_size()
            .map_or(0, |by_size| by_size.read(band, &mut reach));
        Self {
            reach,
            held,
            at: 0,
            gave: 0,
            too_large: None,
        }
    }

    /// The band's earliest ticket is not filed by size
    /// ([`Order::first_by_size`]): it stands ahead of one that waited
    /// longer, so its age answers for no ticket but itself. No pass by
    /// size runs while it stands first, and it goes by its arrival. A
    /// turn of the pass that took the band's earliest ticket may leave
    /// such a ticket first: the pass ends there, and is owed again behind
    /// that ticket's own turn. Behind any other turn the earliest ticket
    /// is the one that was asked, and nothing is searched.
    #[inline(always)]
    fn held_back(
        order: &Order,
        tickets: &FxHashMap<u64, Ticket>,
        band: i32,
        behind: Option<&Key>,
    ) -> bool {
        order.first_behind(band, behind).is_some() && !order.first_by_size(tickets)
    }

    /// The next ticket of the reach whose part would fit: a look at each
    /// one's part ([`Room::candidate`]), which writes no sum. So the
    /// smallest ticket that fits goes first, and then the next one, while
    /// room lasts.
    ///
    /// A ticket that states the part of the one the pass last found too
    /// large, on the same pools, gets no look. The same part gets the same
    /// answer, since the pass's turns only take room: a band of like
    /// tickets none of which fits costs one look. Only the same part is
    /// passed over. A part over a load limit's whole ceiling fits by a
    /// rule of its own, so a larger part may fit where a smaller one does
    /// not.
    ///
    /// A pass is read again while a ticket took its turn: where a reach of
    /// 32 is read out and one of its tickets went, the band's smallest that
    /// wait then are read. So a ticket behind the first 32 comes into
    /// reach as tickets ahead of it go. The tickets that stayed stand
    /// first in that read, in their order: a pass takes tickets out and
    /// files none. Each of them got its answer in this pass, so the read
    /// goes on behind them. A read that gave no turn ends the pass: it
    /// takes 32 looks at the most, and one more for each ticket that took
    /// its turn. A read of fewer than 32 ends it too, with no second read:
    /// it held every ticket of the band that waits, and each got its
    /// answer. No look reads a clock: the pass asked the band's earliest
    /// ticket its age ahead of the order.
    #[inline(always)]
    fn next<'t>(
        &mut self,
        order: &Order,
        tickets: &'t mut FxHashMap<u64, Ticket>,
        room: &dyn Room,
        (band, ..): Asks,
    ) -> Look<'t> {
        let id = loop {
            let read = self.reach.get(self.at).filter(|_| self.at < self.held);
            if let Some(&id) = read {
                break id;
            }
            if self.gave == 0 || self.held < REACH {
                return Look::End;
            }
            // The next read goes on behind the tickets that stayed, and
            // what the pass found too large stays so.
            let reach = &mut self.reach;
            self.held = order
                .by_size()
                .map_or(0, |by_size| by_size.read(band, reach));
            self.at = self.at.saturating_sub(self.gave);
            self.gave = 0;
        };
        self.at += 1;
        let Some(ticket) = tickets.get_mut(&id) else {
            return Look::Past;
        };
        let stated = Some((ticket.part, ticket.pools));
        if stated == self.too_large {
            return Look::Past;
        }
        // Each is judged under its band's own ceiling, as its turn would
        // judge it.
        if room.candidate(ticket.part, ticket.pools, band) {
            Look::Take((Reverse(band), id), ticket)
        } else {
            self.too_large = stated;
            Look::Past
        }
    }

    /// A ticket that took its turn has a reach of 32 read again behind it.
    #[inline(always)]
    fn went(&mut self, _: &mut Order, _: Key, booked: bool) {
        self.gave += usize::from(booked);
    }
}
