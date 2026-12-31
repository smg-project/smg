//! Leases a file remembers past a dispatch deadline or a repeat, so a late dispatch is counted.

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Order,
    Repeat,
    #[cfg(feature = "controller")]
    Held,
}

pub(super) struct Kept {
    pub(super) sides: Sides,
    pub(super) keyed: bool,
    pub(super) canary: bool,
    pub(super) named: bool,
    /// `0` says none.
    pub(super) prefill_row: u64,
    pub(super) held_tokens: u32,
    kind: Kind,
    ended: Instant,
}

impl Kept {
    pub(super) const fn said(&self) -> FirstSaid {
        (self.canary, self.prefill_row, self.held_tokens, self.named)
    }

    #[cfg(feature = "controller")]
    pub(super) const fn again(&self) -> bool {
        matches!(self.kind, Kind::Repeat)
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
    /// Live deadline-ended leases in `leases`.
    ordered: usize,
    /// The places repeats made. At the bound they leave ahead of those in `order`.
    repeats: VecDeque<(Instant, Key)>,
    /// Live repeat-ended leases in `leases` by gateway.
    repeated: FxHashMap<GatewayId, usize>,
    #[cfg(feature = "controller")]
    offers: FxHashMap<Key, KeptOffer>,
}

impl Tables {
    fn places(&self) -> usize {
        self.order.len() + self.repeats.len()
    }

    fn live(&self, (ended, key): (Instant, Key), kind: Kind) -> bool {
        self.leases
            .get(&key)
            .is_some_and(|kept| kept.ended == ended && kept.kind == kind)
    }

    fn let_go(&mut self, place: (Instant, Key), kind: Kind) {
        if self.live(place, kind) {
            self.remove(&place.1);
        }
    }

    fn uncount(&mut self, gateway: GatewayId, kind: Kind) {
        match kind {
            Kind::Order => self.ordered -= 1,
            Kind::Repeat => {
                if let Some(n) = self.repeated.get_mut(&gateway) {
                    *n -= 1;
                    if *n == 0 {
                        self.repeated.remove(&gateway);
                    }
                }
            }
            #[cfg(feature = "controller")]
            Kind::Held => {}
        }
    }

    fn remove(&mut self, key: &Key) -> Option<Box<Kept>> {
        let kept = self.leases.remove(key)?;
        self.uncount(key.0, kept.kind);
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
    #[cfg(any(test, feature = "controller"))]
    pub(super) fn keep(
        &mut self,
        key: Key,
        sides: Sides,
        keyed: bool,
        said: FirstSaid,
        ended: Instant,
    ) -> bool {
        self.keep_as(key, sides, (keyed, false), said, ended)
    }

    /// [`Self::keep`], also for a lease a repeat ended (`again`): that one is not kept where
    /// live deadlines hold every place.
    pub(super) fn keep_as(
        &mut self,
        key: Key,
        sides: Sides,
        (keyed, again): (bool, bool),
        said: FirstSaid,
        ended: Instant,
    ) -> bool {
        self.let_aged_go(ended, AGED_AN_END);
        let places = self.0.as_deref().map_or(0, Tables::places);
        if places >= REMEMBERED && !self.let_dead_order_go() && !self.let_most_repeated_go() {
            if again {
                return false;
            }
            self.let_first_go();
        }
        let tables = self.0.get_or_insert_with(Box::default);
        let first = tables.places() == 0;
        let kind = if again {
            tables.repeats.push_back((ended, key));
            *tables.repeated.entry(key.0).or_default() += 1;
            Kind::Repeat
        } else {
            tables.order.push_back((ended, key));
            tables.ordered += 1;
            Kind::Order
        };
        let (canary, prefill_row, held_tokens, named) = said;
        let kept = Kept {
            sides,
            keyed,
            canary,
            named,
            prefill_row,
            held_tokens,
            kind,
            ended,
        };
        #[cfg(feature = "controller")]
        if !tables.offers.is_empty() {
            tables.offers.remove(&key);
        }
        if let Some(old) = tables.leases.insert(key, Box::new(kept)) {
            tables.uncount(key.0, old.kind);
        }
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
            kind: Kind::Held,
            ended: held,
        };
        let tables = self.0.get_or_insert_with(Box::default);
        if let Some(old) = tables.leases.insert(key, Box::new(kept)) {
            tables.uncount(key.0, old.kind);
        }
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
        self.clear_spent();
        Some(*kept)
    }

    pub(super) fn forget(&mut self, key: &Key) {
        if let Some(tables) = &mut self.0 {
            tables.remove(key);
        }
        self.clear_spent();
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
        let pop = |q: &mut VecDeque<(Instant, Key)>| {
            let due = q.front().is_some_and(|&(at, _)| aged(at, now));
            due.then(|| q.pop_front()).flatten()
        };
        for _ in 0..places {
            let Some(t) = &mut self.0 else {
                break;
            };
            let (r, f) = (pop(&mut t.repeats), pop(&mut t.order));
            if let Some(p) = r {
                t.let_go(p, Kind::Repeat);
            }
            if let Some(p) = f {
                t.let_go(p, Kind::Order);
            }
            if r.is_none() && f.is_none() {
                break;
            }
        }
        self.clear_spent();
    }

    fn clear_spent(&mut self) {
        let spent = |tables: &Tables| tables.places() == 0 && tables.leases.is_empty();
        if self.0.as_deref().is_some_and(spent) {
            self.clear();
        }
    }

    fn let_dead_order_go(&mut self) -> bool {
        let Some(t) = self.0.as_mut().filter(|t| t.order.len() != t.ordered) else {
            return false;
        };
        let Some(at) = t.order.iter().position(|&p| !t.live(p, Kind::Order)) else {
            return false;
        };
        t.order.remove(at);
        true
    }

    /// Reclaims a dead repeat slot first; else the gateway with the most live repeats gives up its
    /// oldest.
    fn let_most_repeated_go(&mut self) -> bool {
        let Some(t) = self.0.as_mut().filter(|t| !t.repeats.is_empty()) else {
            return false;
        };
        let dead = t.repeats.len() != t.repeated.values().sum::<usize>();
        let at = dead
            .then(|| t.repeats.iter().position(|&p| !t.live(p, Kind::Repeat)))
            .flatten()
            .or_else(|| {
                let (&g, _) = t.repeated.iter().max_by_key(|&(_, n)| n)?;
                t.repeats.iter().position(|(_, k)| k.0 == g)
            });
        if let Some(place) = t.repeats.remove(at.unwrap_or(0)) {
            t.let_go(place, Kind::Repeat);
        }
        true
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = &Key> {
        self.0.iter().flat_map(|tables| tables.leases.keys())
    }

    pub(super) fn first_leaves(&self) -> Option<Instant> {
        let tables = self.0.as_deref()?;
        let firsts = [tables.order.front(), tables.repeats.front()];
        let &(ended, _) = firsts.into_iter().flatten().min_by_key(|&&(at, _)| at)?;
        ended.checked_add(REMEMBERED_FOR)
    }

    pub(super) fn forget_gateways(&mut self, gone: &[GatewayId]) {
        if let Some(tables) = &mut self.0 {
            let stays = |gateway: &GatewayId| gone.binary_search(gateway).is_err();
            tables.leases.retain(|(gateway, _), _| stays(gateway));
            tables.order.retain(|(_, key)| stays(&key.0));
            tables.repeats.retain(|(_, key)| stays(&key.0));
            tables.repeated.retain(|gateway, _| stays(gateway));
            tables.ordered = tables
                .leases
                .values()
                .filter(|k| k.kind == Kind::Order)
                .count();
            #[cfg(feature = "controller")]
            tables.offers.retain(|(gateway, _), _| stays(gateway));
        }
        self.clear_spent();
    }

    pub(super) fn clear(&mut self) {
        self.0 = None;
    }

    fn let_first_go(&mut self) {
        let Some(tables) = &mut self.0 else {
            return;
        };
        if let Some(place) = tables.order.pop_front() {
            tables.let_go(place, Kind::Order);
        }
    }
}

fn aged(ended: Instant, now: Instant) -> bool {
    now.saturating_duration_since(ended) >= REMEMBERED_FOR
}

#[cfg(test)]
#[path = "../../../tests/unit/store/memory/remembered/tests.rs"]
mod tests;
