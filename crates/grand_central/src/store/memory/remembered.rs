//! Leases a file remembers past their dispatch deadline, so a late dispatch is counted.

use std::{collections::VecDeque, time::Instant};

use rustc_hash::FxHashMap;

use super::{FirstSaid, Key};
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
    /// A place whose lease left since names none in `leases`, or one a later end kept under the
    /// same key: its instant tells the two apart.
    order: VecDeque<(Instant, Key)>,
    #[cfg(feature = "controller")]
    offers: FxHashMap<Key, KeptOffer>,
}

impl Tables {
    fn remove(&mut self, key: &Key) -> Option<Box<Kept>> {
        let kept = self.leases.remove(key)?;
        #[cfg(feature = "controller")]
        if !self.offers.is_empty() {
            self.offers.remove(key);
        }
        Some(kept)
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
            prefill_row,
            held_tokens,
            ended,
        };
        #[cfg(feature = "controller")]
        if !tables.offers.is_empty() {
            tables.offers.remove(&key);
        }
        tables.leases.insert(key, Box::new(kept));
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
    ) {
        let (canary, prefill_row, held_tokens, named) = said;
        let kept = Kept {
            sides,
            keyed,
            canary,
            named,
            prefill_row,
            held_tokens,
            ended: held,
        };
        let tables = self.0.get_or_insert_with(Box::default);
        tables.leases.insert(key, Box::new(kept));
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
            leases.retain(|(gateway, _), _| gone.binary_search(gateway).is_err());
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
