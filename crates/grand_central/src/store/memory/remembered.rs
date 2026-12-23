//! Leases a file remembers past their dispatch deadline, so a late dispatch is counted.

use std::{collections::VecDeque, mem, sync::Arc, time::Instant};

use rustc_hash::FxHashMap;

use super::{note_w, FileWaiters, FirstSaid, Key};
#[cfg(feature = "controller")]
use crate::engine::framework::admission::booked::KeptOffer;
use crate::{
    store::{
        leases::{LeaseState, Sides},
        GatewayId,
    },
    tracking::lease::{Side, REMEMBERED, REMEMBERED_FOR},
};

pub(super) struct Kept {
    pub(super) sides: Sides,
    pub(super) keyed: bool,
    pub(super) canary: bool,
    pub(super) named: bool,
    pub(super) waiting: u8,
    /// `0` says none.
    pub(super) prefill_row: u64,
    pub(super) held_tokens: u32,
    ended: Instant,
}

impl Kept {
    pub(super) const fn said(&self) -> FirstSaid {
        (self.canary, self.prefill_row, self.held_tokens, self.named)
    }
}

#[derive(Default)]
pub(super) struct Remembered(Option<Box<Tables>>);

#[derive(Default)]
struct Tables {
    leases: FxHashMap<Key, Box<Kept>>,
    waiters: Option<Arc<FileWaiters>>,
    seqs: FxHashMap<Key, u64>,
    /// A place whose lease left since names none in `leases`, or one a later end kept under the
    /// same key: its instant tells the two apart.
    order: VecDeque<(Instant, Key)>,
    #[cfg(feature = "controller")]
    offers: FxHashMap<Key, KeptOffer>,
}

impl Tables {
    fn remove(&mut self, key: &Key) -> Option<Box<Kept>> {
        let kept = self.leases.remove(key)?;
        self.seqs.remove(key);
        let w = self.waiters.as_deref();
        note_w(w, &kept.sides.record, kept.waiting, false);
        #[cfg(feature = "controller")]
        if !self.offers.is_empty() {
            self.offers.remove(key);
        }
        Some(kept)
    }

    fn put(&mut self, key: Key, kept: Kept, w: Option<&Arc<FileWaiters>>, seq: u64) {
        if let Some(w) = w.filter(|_| kept.waiting != 0) {
            self.waiters.get_or_insert_with(|| Arc::clone(w));
            note_w(Some(w), &kept.sides.record, kept.waiting, true);
        }
        self.seqs.remove(&key);
        self.seqs.extend((seq > 0).then_some((key, seq)));
        if let Some(k) = self.leases.insert(key, Box::new(kept)) {
            note_w(self.waiters.as_deref(), &k.sides.record, k.waiting, false);
        }
    }
}

impl Drop for Tables {
    fn drop(&mut self) {
        for k in self.leases.values() {
            note_w(self.waiters.as_deref(), &k.sides.record, k.waiting, false);
        }
    }
}

/// The aged places one end lets go at most ([`Remembered::keep`]): two for the one it adds, so
/// the aged ones leave under any run of ends, and no end walks the order.
const AGED_AN_END: usize = 2;

impl Remembered {
    /// `true` where the first place is new: its file's pass is asked for it.
    pub(super) fn keep(
        &mut self,
        key: Key,
        sides: Sides,
        keyed: bool,
        said: FirstSaid,
        ended: Instant,
        (waiters, seq): (Option<&Arc<FileWaiters>>, u64),
    ) -> bool {
        self.let_aged_go(ended, AGED_AN_END);
        let places = self.0.as_deref().map_or(0, |tables| tables.order.len());
        if places >= REMEMBERED {
            self.let_first_go();
        }
        let dec = sides.decode.is_some_and(|s| s.state.is_issued());
        let waiting = u8::from(waiters.is_some() && sides.record.state.is_issued() && dec) * 2;
        let tables = self.0.get_or_insert_with(Box::default);
        let first = tables.order.is_empty();
        tables.order.push_back((ended, key));
        let (canary, prefill_row, held_tokens, named) = said;
        let kept = Kept {
            sides,
            keyed,
            canary,
            named,
            waiting,
            prefill_row,
            held_tokens,
            ended,
        };
        #[cfg(feature = "controller")]
        if !tables.offers.is_empty() {
            tables.offers.remove(&key);
        }
        tables.put(key, kept, waiters, if waiting == 2 { seq } else { 0 });
        first
    }

    pub(super) fn get(&mut self, key: &Key, now: Instant) -> Option<&Kept> {
        let tables = self.0.as_mut()?;
        let aged = aged(tables.leases.get(key)?.ended, now);
        if aged {
            tables.remove(key);
            return None;
        }
        tables.leases.get(key).map(|kept| &**kept)
    }

    #[cfg(feature = "controller")]
    pub(super) fn hold(
        &mut self,
        key: Key,
        sides: Sides,
        keyed: bool,
        said: FirstSaid,
        held: Instant,
        waiters: Option<&Arc<FileWaiters>>,
    ) {
        let (canary, prefill_row, held_tokens, named) = said;
        let kept = Kept {
            sides,
            keyed,
            canary,
            named,
            waiting: u8::from(waiters.is_some()),
            prefill_row,
            held_tokens,
            ended: held,
        };
        let tables = self.0.get_or_insert_with(Box::default);
        tables.put(key, kept, waiters, 0);
    }

    #[cfg(feature = "controller")]
    pub(super) fn contains(&self, key: &Key) -> bool {
        self.0
            .as_deref()
            .is_some_and(|tables| tables.leases.contains_key(key))
    }

    #[cfg(feature = "controller")]
    pub(super) fn keep_offer(&mut self, key: Key, offer: KeptOffer) {
        if let Some(tables) = &mut self.0 {
            if tables.leases.contains_key(&key) {
                tables.offers.insert(key, offer);
            }
        }
    }

    #[cfg(feature = "controller")]
    pub(super) fn take_offer(&mut self, key: &Key) -> Option<KeptOffer> {
        let tables = self.0.as_mut()?;
        if tables.offers.is_empty() {
            return None;
        }
        tables.offers.remove(key)
    }

    /// Checks no side's state: the caller never takes a kept lease whose side still reads
    /// dispatched while no lease stands on file, but forgets it and files nothing
    /// (`Leases::filed_again`).
    pub(super) fn take(&mut self, key: &Key) -> Option<(Kept, u64)> {
        let tables = self.0.as_mut()?;
        let kept = tables.leases.remove(key)?;
        let seq = tables.seqs.remove(key).unwrap_or(0);
        #[cfg(feature = "controller")]
        tables.offers.remove(key);
        if tables.order.is_empty() && tables.leases.is_empty() {
            self.clear();
        }
        Some((*kept, seq))
    }

    pub(super) fn forget(&mut self, key: &Key) {
        if let Some(tables) = &mut self.0 {
            tables.remove(key);
        }
    }

    pub(super) fn settle(&mut self, key: &Key, side: Side, ended: LeaseState) {
        let Some(tables) = &mut self.0 else {
            return;
        };
        let Some(kept) = tables.leases.get_mut(key) else {
            return;
        };
        match &mut kept.sides.decode {
            Some(decode) if side == Side::Decode => decode.state = ended,
            _ => kept.sides.record.state = ended,
        }
        if !ended.is_issued() && (side == Side::Decode || kept.waiting == 2) {
            let (w, was) = (tables.waiters.as_deref(), mem::take(&mut kept.waiting));
            note_w(w, &kept.sides.record, was, false);
        }
    }

    pub(super) fn forget_aged(&mut self, now: Instant) {
        self.let_aged_go(now, usize::MAX);
    }

    fn let_aged_go(&mut self, now: Instant, places: usize) {
        for _ in 0..places {
            let first = self.0.as_deref().and_then(|tables| tables.order.front());
            if !first.is_some_and(|&(ended, _)| aged(ended, now)) {
                return;
            }
            self.let_first_go();
        }
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = &Key> {
        self.0.iter().flat_map(|tables| tables.leases.keys())
    }

    pub(super) fn first_leaves(&self) -> Option<Instant> {
        let &(ended, _) = self.0.as_deref()?.order.front()?;
        ended.checked_add(REMEMBERED_FOR)
    }

    pub(super) fn forget_gateways(&mut self, gone: &[GatewayId]) {
        if let Some(tables) = &mut self.0 {
            let leases = &mut tables.leases;
            let keep = |gw: &GatewayId| gone.binary_search(gw).is_err();
            let w = tables.waiters.as_deref();
            leases.retain(|(gateway, _), kept| {
                let ok = keep(gateway);
                note_w(w, &kept.sides.record, u8::from(!ok) * kept.waiting, false);
                ok
            });
            tables.seqs.retain(|(g, _), _| keep(g));
            #[cfg(feature = "controller")]
            if !tables.offers.is_empty() {
                tables
                    .offers
                    .retain(|(gateway, _), _| gone.binary_search(gateway).is_err());
            }
        }
    }

    pub(super) fn clear(&mut self) {
        self.0 = None;
    }

    fn let_first_go(&mut self) {
        let Some(tables) = &mut self.0 else {
            return;
        };
        if let Some((ended, key)) = tables.order.pop_front() {
            if tables
                .leases
                .get(&key)
                .is_some_and(|kept| kept.ended == ended)
            {
                tables.remove(&key);
            }
        }
        if tables.order.is_empty() && tables.leases.is_empty() {
            self.clear();
        }
    }
}

fn aged(ended: Instant, now: Instant) -> bool {
    now.saturating_duration_since(ended) >= REMEMBERED_FOR
}

#[cfg(test)]
#[path = "../../../tests/unit/store/memory/remembered/tests.rs"]
mod tests;
