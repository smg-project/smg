//! Leases a file remembers past their dispatch deadline, so a late dispatch is counted.

use std::{collections::VecDeque, sync::Arc, time::Instant};

use rustc_hash::FxHashMap;

use super::{note_w, FileWaiters, FirstSaid, Key, WAIT_EXPIRED, WAIT_LIVE};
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
        let k = kept.waiting;
        note_w(self.waiters.as_deref(), &kept.sides.record, k, false);
        self.seqs.remove(key);
        #[cfg(feature = "controller")]
        if !self.offers.is_empty() {
            self.offers.remove(key);
        }
        Some(kept)
    }

    fn put(&mut self, key: Key, kept: Kept, w: Option<&Arc<FileWaiters>>, seq: Option<u64>) {
        let (nw, req) = (kept.waiting, kept.sides.record.request);
        self.waiters = self.waiters.take().or_else(|| w.cloned());
        note_w(self.waiters.as_deref(), &kept.sides.record, nw, true);
        let _ = seq.map(|_| self.seqs.remove(&key));
        let _ = seq.and_then(|s| (s > 0 && nw != 0).then(|| self.seqs.insert(key, s)));
        if let Some(o) = self.leases.insert(key, Box::new(kept)) {
            let r = &o.sides.record;
            let k = u8::from(o.waiting == WAIT_LIVE || (o.waiting, r.request) != (nw, req));
            note_w(self.waiters.as_deref(), r, k * o.waiting, false);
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

pub(super) fn pair_waits(sides: &Sides) -> bool {
    sides.record.state.is_issued() && sides.decode.is_some_and(|s| s.state.is_issued())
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
        let tables = self.0.get_or_insert_with(Box::default);
        let first = tables.order.is_empty();
        tables.order.push_back((ended, key));
        let (canary, prefill_row, held_tokens, named) = said;
        let kept = Kept {
            sides,
            keyed,
            canary,
            named,
            waiting: u8::from(pair_waits(&sides)) * WAIT_EXPIRED,
            prefill_row,
            held_tokens,
            ended,
        };
        #[cfg(feature = "controller")]
        if !tables.offers.is_empty() {
            tables.offers.remove(&key);
        }
        tables.put(key, kept, waiters, Some(seq));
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
        wait: Option<Option<&Arc<FileWaiters>>>,
    ) {
        let (canary, prefill_row, held_tokens, named) = said;
        let kept = Kept {
            sides,
            keyed,
            canary,
            named,
            waiting: u8::from(wait.is_some() && pair_waits(&sides)) * WAIT_LIVE,
            prefill_row,
            held_tokens,
            ended: held,
        };
        let tables = self.0.get_or_insert_with(Box::default);
        tables.put(key, kept, wait.flatten(), None);
    }

    #[cfg(feature = "controller")]
    pub(super) fn end_held(&mut self, (key, g, s): super::turn::Ask) -> usize {
        let e = LeaseState::Released(super::ReleaseReason::Expired);
        self.0.as_deref_mut().map_or(0, |t| {
            let l = t.leases.iter_mut();
            l.fold(0, |o, (k, v)| match v.sides.record {
                r if v.waiting != WAIT_LIVE || (r.gateway, r.request) != key => o,
                r if r.lease.generation > g || t.seqs.get(k) > Some(&s) => o | super::turn::NEWER,
                r => {
                    v.waiting = 0;
                    v.sides.decode.iter_mut().for_each(|d| d.state = e);
                    note_w(t.waiters.as_deref(), &r, WAIT_LIVE, false);
                    o | super::turn::ENDED
                }
            })
        })
    }

    pub(super) fn take_seq(&mut self, key: &Key) -> Option<(Key, u64)> {
        self.0.as_deref_mut()?.seqs.remove_entry(key)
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
    pub(super) fn take(&mut self, key: &Key) -> Option<Kept> {
        let tables = self.0.as_mut()?;
        let kept = tables.remove(key)?;
        if tables.order.is_empty() && tables.leases.is_empty() {
            self.clear();
        }
        Some(*kept)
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
        let k = (!ended.is_issued()).then(|| std::mem::take(&mut kept.waiting));
        let _ = k.inspect(|&k| note_w(tables.waiters.as_deref(), &kept.sides.record, k, false));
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
            leases.retain(|key, kept| {
                let ok = gone.binary_search(&key.0).is_err();
                let k = u8::from(!ok) * kept.waiting;
                note_w(tables.waiters.as_deref(), &kept.sides.record, k, false);
                let _ = (!ok).then(|| tables.seqs.remove(key));
                ok
            });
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
