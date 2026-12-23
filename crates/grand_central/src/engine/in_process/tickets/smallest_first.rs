//! `smallest-first`: where room opens, the smallest ticket of a band that fits goes, and a tie goes
//! to the earlier one.

use std::{cmp::Reverse, collections::BTreeSet, time::Instant};

use rustc_hash::FxHashMap;

use super::{
    order::{Asks, Chooses, Key, Look, Order, REACH},
    Room, Ticket,
};
use crate::engine::framework::admission::{BandEntries, Part, RequestScales, RequestTerms};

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

fn size_key(t: Option<RequestTerms>, p: Part) -> u64 {
    t.map_or_else(
        || u64::from(size(p)),
        |t| t.load_of(p.tokens, p.output).max(0.0).to_bits(),
    )
}

type SizeSet = BTreeSet<(Reverse<i32>, u64, u64)>;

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
    tickets: SizeSet,
    primary: Option<RequestTerms>,
    extra: Vec<(RequestTerms, SizeSet)>,
    interleave: Interleave,
}

impl BySize {
    fn reset(&mut self, scales: RequestScales) {
        let s = scales.as_slice();
        self.primary = s.first().copied();
        self.extra = s.iter().skip(1).map(|&t| (t, BTreeSet::new())).collect();
    }

    fn insert(&mut self, band: i32, part: Part, id: u64) {
        self.tickets
            .insert((Reverse(band), size_key(self.primary, part), id));
        for (t, set) in &mut self.extra {
            set.insert((Reverse(band), size_key(Some(*t), part), id));
        }
    }

    pub(super) fn joins(&mut self, band: i32, part: Part, id: u64, scales: RequestScales) {
        if self.tickets.is_empty() {
            self.reset(scales);
        }
        self.insert(band, part, id);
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
        let extra = self.extra.iter_mut().map(|(t, s)| (Some(*t), s));
        for (terms, set) in std::iter::once((self.primary, &mut self.tickets)).chain(extra) {
            let key = match ticket {
                Some(ticket) => Some((band, size_key(terms, ticket.part), id)),
                None => {
                    let smallest = (band, u64::MIN, u64::MIN);
                    let of_band = set.range(smallest..).take_while(|key| key.0 == band);
                    of_band.copied().find(|key| key.2 == id)
                }
            };
            if let Some(key) = key {
                set.remove(&key);
            }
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

    #[inline(always)]
    pub(super) fn has_terms(&self) -> bool {
        self.primary.is_some()
    }

    pub(super) fn holds(&self, band: Reverse<i32>, part: Part, id: u64) -> bool {
        self.tickets
            .contains(&(band, size_key(self.primary, part), id))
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
        scales: RequestScales,
    ) {
        self.tickets.clear();
        self.interleave.clear();
        self.reset(scales);
        let mut behind: Option<(i32, Instant)> = None;
        for (band, id) in waiting {
            let Some((part, issued)) = record(id) else {
                continue;
            };
            let earliest = behind.and_then(|(of, at)| (of == band).then_some(at));
            behind = Some((band, earliest.map_or(issued, |at| at.min(issued))));
            if by_size(band) && earliest.is_none_or(|at| at >= issued) {
                self.insert(band, part, id);
            }
        }
    }

    fn set_for(&self, terms: Option<RequestTerms>) -> (Option<RequestTerms>, &SizeSet) {
        self.extra
            .iter()
            .find(|(t, _)| Some(*t) == terms)
            .map_or((self.primary, &self.tickets), |(t, s)| (Some(*t), s))
    }

    fn read(&self, band: i32, terms: Option<RequestTerms>, reach: &mut [u64; REACH]) -> usize {
        let (_, set) = self.set_for(terms);
        let smallest = (Reverse(band), u64::MIN, u64::MIN);
        let mut held = 0;
        for (kept, &(of, _, id)) in reach.iter_mut().zip(set.range(smallest..)) {
            if of != Reverse(band) {
                break;
            }
            *kept = id;
            held += 1;
        }
        held
    }

    pub(super) fn read_smaller(
        &self,
        band: i32,
        head: Part,
        terms: Option<RequestTerms>,
        reach: &mut [u64; REACH],
    ) -> usize {
        let (terms, set) = self.set_for(terms);
        let head = size_key(terms, head);
        let run = (Reverse(band), 0, 0)..(Reverse(band), head, 0);
        let mut held = 0;
        for (kept, &(_, _, id)) in reach.iter_mut().zip(set.range(run)) {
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
    lost: usize,
    too_large: Option<(Part, u8)>,
    measured: bool,
    terms: Option<RequestTerms>,
}

impl Chooses for SmallestFirst {
    const EVERY_TURN: bool = true;

    #[inline(always)]
    fn start(order: &Order, band: i32) -> Self {
        let mut reach = [0; REACH];
        let (held, terms) = order
            .by_size()
            .map_or((0, None), |b| (b.read(band, None, &mut reach), b.primary));
        Self {
            reach,
            held,
            at: 0,
            gave: 0,
            lost: 0,
            too_large: None,
            measured: false,
            terms,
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
        if self.lost >= REACH {
            return Look::End;
        }
        if self.terms.is_some() && !self.measured {
            let m = room.measure(Some(band));
            if m.full() {
                return Look::End;
            }
            if m.request_terms.any() && self.terms != Some(m.request_terms) {
                let want = Some(m.request_terms);
                self.held = order
                    .by_size()
                    .map_or(0, |b| b.read(band, want, &mut self.reach));
                (self.at, self.gave, self.terms, self.too_large) = (0, 0, want, None);
            }
            self.measured = true;
        }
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
                .map_or(0, |b| b.read(band, self.terms, reach));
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
        self.lost += usize::from(!booked);
        (self.measured, self.too_large) = (false, None);
    }
}
