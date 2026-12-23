//! `smallest-first`: where room opens, the smallest ticket of a band that fits goes, and a tie goes
//! to the earlier one.

use std::{cmp::Reverse, collections::BTreeSet, time::Instant};

use rustc_hash::FxHashMap;

use super::{
    order::{Asks, Chooses, Key, Look, Order, REACH},
    Room, Ticket,
};
use crate::engine::framework::admission::{BandEntries, Part};

/// Smallest-first turns allowed between consecutive aged turns in one band.
pub(super) const INTERLEAVE_TURNS: u8 = 3;

/// Read off the part alone, so a ticket kept across a pushed document keeps the size of its filing.
#[inline]
pub(super) const fn size(part: Part) -> u32 {
    if part.uncached == 0 {
        part.tokens
    } else {
        part.uncached
    }
}

#[derive(Debug, Default)]
struct Interleave {
    /// Only the first `live` slots count; at most one slot per band.
    left: [(i32, u8); BandEntries::MOST],
    live: u8,
}

impl Interleave {
    #[inline(always)]
    fn clear(&mut self) {
        self.live = 0;
    }

    #[inline(always)]
    fn left(&self, band: i32) -> u8 {
        let slice = self.left.get(..usize::from(self.live)).unwrap_or_default();
        slice
            .iter()
            .find(|&&(b, _)| b == band)
            .map_or(0, |&(_, n)| n)
    }

    #[inline(always)]
    fn set(&mut self, band: i32, left: u8) {
        let len = usize::from(self.live);
        let slice = self.left.get(..len).unwrap_or_default();
        if let Some(at) = slice.iter().position(|&(b, _)| b == band) {
            if left > 0 {
                if let Some(slot) = self.left.get_mut(at) {
                    slot.1 = left;
                }
            } else {
                self.left.swap(at, len - 1);
                self.live -= 1;
            }
        } else if left > 0 {
            if let Some(slot) = self.left.get_mut(len) {
                *slot = (band, left);
                self.live += 1;
            }
        }
    }

    #[inline(always)]
    fn spend(&mut self, band: i32) {
        let len = usize::from(self.live);
        let slice = self.left.get(..len).unwrap_or_default();
        if let Some(at) = slice.iter().position(|&(b, _)| b == band) {
            if let Some(slot) = self.left.get_mut(at) {
                if slot.1 > 1 {
                    slot.1 -= 1;
                    return;
                }
            }
            self.left.swap(at, len - 1);
            self.live -= 1;
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct BySize {
    tickets: BTreeSet<(Reverse<i32>, u32, u64)>,
    interleave: Interleave,
}

impl BySize {
    pub(super) fn joins(&mut self, band: i32, part: Part, id: u64) {
        self.tickets.insert((Reverse(band), size(part), id));
    }

    fn has_band(&self, band: Reverse<i32>) -> bool {
        self.tickets
            .range((band, 0, 0)..)
            .next()
            .is_some_and(|&(of, ..)| of == band)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn taken_out(&mut self, band: Reverse<i32>, id: u64, ticket: Option<&Ticket>) {
        let key = match ticket {
            Some(ticket) => Some((band, size(ticket.part), id)),
            None => {
                let smallest = (band, u32::MIN, u64::MIN);
                let of_band = self
                    .tickets
                    .range(smallest..)
                    .take_while(|key| key.0 == band);
                of_band.copied().find(|key| key.2 == id)
            }
        };
        if let Some(key) = key {
            self.tickets.remove(&key);
        }
        if self.tickets.is_empty() {
            self.interleave.clear();
        } else if self.interleave.live != 0
            && self.interleave.left(band.0) > 0
            && !self.has_band(band)
        {
            self.interleave.set(band.0, 0);
        }
    }

    #[inline(always)]
    pub(super) fn is_empty(&self) -> bool {
        self.tickets.is_empty()
    }

    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        self.tickets.len()
    }

    pub(super) fn holds(&self, band: Reverse<i32>, part: Part, id: u64) -> bool {
        self.tickets.contains(&(band, size(part), id))
    }

    pub(super) fn credit_interleave(&mut self, band: i32) {
        let next = if self.has_band(Reverse(band)) {
            INTERLEAVE_TURNS
        } else {
            0
        };
        self.interleave.set(band, next);
    }

    #[inline(always)]
    pub(super) fn interleave_left(&self, band: i32) -> u8 {
        self.interleave.left(band)
    }

    #[inline(always)]
    pub(super) fn set_interleave(&mut self, band: i32, left: u8) {
        self.interleave.set(band, left);
    }

    #[inline(always)]
    pub(super) fn spend_interleave(&mut self, band: i32) {
        self.interleave.spend(band);
    }

    /// A ticket that stands ahead of one that waited longer is not filed here, so the band's
    /// earliest ticket answers for the band's ages ([`Order::first_by_size`]).
    pub(super) fn filed_again(
        &mut self,
        waiting: impl Iterator<Item = (i32, u64)>,
        by_size: impl Fn(i32) -> bool,
        record: impl Fn(u64) -> Option<(Part, Instant)>,
    ) {
        self.tickets.clear();
        self.interleave.clear();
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

    fn read(&self, band: i32, reach: &mut [u64; REACH]) -> usize {
        let smallest = (Reverse(band), u32::MIN, u64::MIN);
        let mut held = 0;
        for (kept, &(of, _, id)) in reach.iter_mut().zip(self.tickets.range(smallest..)) {
            if of != Reverse(band) {
                break;
            }
            *kept = id;
            held += 1;
        }
        held
    }

    pub(super) fn read_smaller(&self, band: i32, head: u32, reach: &mut [u64; REACH]) -> usize {
        let run = (Reverse(band), 0, 0)..(Reverse(band), head, 0);
        let mut held = 0;
        for (kept, &(_, _, id)) in reach.iter_mut().zip(self.tickets.range(run)) {
            (*kept, held) = (id, held + 1);
        }
        held
    }
}

pub(super) struct SmallestFirst {
    reach: [u64; REACH],
    held: usize,
    at: usize,
    gave: usize,
    too_large: Option<(Part, u8)>,
}

impl Chooses for SmallestFirst {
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

    #[inline(always)]
    fn held_back(o: &Order, t: &FxHashMap<u64, Ticket>, b: i32, k: Option<&Key>) -> bool {
        o.first_behind(b, k).is_some() && !o.first_by_size(t)
    }

    /// A ticket with the part of the one last found too large, on the same pools, gets no look: the
    /// pass's turns only take room, so the same part gets the same answer.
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
        if room.candidate(ticket.part, ticket.pools, band) {
            Look::Take((Reverse(band), id), ticket)
        } else {
            self.too_large = stated;
            Look::Past
        }
    }

    #[inline(always)]
    fn went(&mut self, _: &mut Order, _: Key, booked: bool) {
        self.gave += usize::from(booked);
    }
}
