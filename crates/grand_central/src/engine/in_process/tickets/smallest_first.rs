//! `smallest-first`: where room opens, the smallest ticket of a band that fits goes, and a tie goes
//! to the earlier one.

use std::{cmp::Reverse, collections::BTreeSet, time::Instant};

use rustc_hash::FxHashMap;

use super::{
    order::{Asks, Chooses, Key, Look, Order, REACH},
    Room, Ticket,
};
use crate::engine::framework::admission::{Part, RequestScales, RequestTerms};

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
pub(super) struct BySize(SizeSet, Option<RequestTerms>, Vec<(RequestTerms, SizeSet)>);

impl BySize {
    fn reset(&mut self, scales: RequestScales) {
        let s = scales.as_slice();
        self.1 = s.first().copied();
        self.2 = s.iter().skip(1).map(|&t| (t, BTreeSet::new())).collect();
    }

    fn insert(&mut self, band: i32, part: Part, id: u64) {
        self.0.insert((Reverse(band), size_key(self.1, part), id));
        for (t, set) in &mut self.2 {
            set.insert((Reverse(band), size_key(Some(*t), part), id));
        }
    }

    pub(super) fn joins(&mut self, band: i32, part: Part, id: u64, scales: RequestScales) {
        if self.0.is_empty() {
            self.reset(scales);
        }
        self.insert(band, part, id);
    }

    #[cold]
    #[inline(never)]
    pub(super) fn taken_out(&mut self, band: Reverse<i32>, id: u64, ticket: Option<&Ticket>) {
        let extra = self.2.iter_mut().map(|(t, s)| (Some(*t), s));
        for (terms, set) in std::iter::once((self.1, &mut self.0)).chain(extra) {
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
    }

    #[inline(always)]
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    pub(super) fn holds(&self, band: Reverse<i32>, part: Part, id: u64) -> bool {
        self.0.contains(&(band, size_key(self.1, part), id))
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
        self.0.clear();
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

    fn read(&self, band: i32, terms: Option<RequestTerms>, reach: &mut [u64; REACH]) -> usize {
        let set = self
            .2
            .iter()
            .find(|(t, _)| Some(*t) == terms)
            .map_or(&self.0, |(_, s)| s);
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
            .map_or((0, None), |b| (b.read(band, None, &mut reach), b.1));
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
            let m = room.measure(band);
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
