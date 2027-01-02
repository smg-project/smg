//! Leases a file remembers past a dispatch deadline or a repeat, so a late dispatch is counted.

use std::{cmp::Ordering, collections::VecDeque, time::Instant};

use rustc_hash::{FxHashMap, FxHashSet};

use super::{FirstSaid, Key};
#[cfg(feature = "controller")]
use crate::engine::framework::admission::booked::KeptOffer;
use crate::{
    store::{
        leases::{LeaseState, Sides},
        GatewayId,
    },
    tracking::lease::{LeaseId, Side, REMEMBERED, REMEMBERED_FOR},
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

/// Per-gateway repeat queue paired with that gateway's live repeat count in `leases`: singletons
/// sit inline with zero heap allocation; 2+ entries spill to a sorted `VecDeque`.
enum RepeatQueue {
    One((Instant, LeaseId), u32),
    Many(VecDeque<(Instant, LeaseId)>, u32),
}

impl RepeatQueue {
    fn len(&self) -> usize {
        match self {
            Self::One(..) => 1,
            Self::Many(q, _) => q.len(),
        }
    }

    fn dec_live(&mut self) {
        let (Self::One(_, n) | Self::Many(_, n)) = self;
        *n -= 1;
    }

    fn front_at(&self) -> Option<Instant> {
        match self {
            Self::One((at, _), _) => Some(*at),
            Self::Many(q, _) => q.front().map(|&(at, _)| at),
        }
    }

    fn push(&mut self, p: (Instant, LeaseId)) {
        if let Self::Many(q, n) = self {
            insert_sorted(q, p);
            *n += 1;
        } else if let Self::One(f, n) = *self {
            let pair = if p.0 < f.0 { [p, f] } else { [f, p] };
            *self = Self::Many(VecDeque::from(pair), n + 1);
        }
    }

    fn pop_front(&mut self) -> Option<((Instant, LeaseId), bool)> {
        match self {
            Self::One(p, _) => Some((*p, false)),
            Self::Many(q, _) => Some((q.pop_front()?, self.trim())),
        }
    }

    fn trim(&mut self) -> bool {
        let Self::Many(q, n) = self else {
            return true;
        };
        match q.len() {
            0 => return false,
            1 => {
                if let Some(p) = q.pop_front() {
                    *self = Self::One(p, *n);
                }
            }
            len if q.capacity() > len * 3 => q.shrink_to(len * 2),
            _ => {}
        }
        true
    }
}

#[derive(Default)]
struct Tables {
    leases: FxHashMap<Key, Box<Kept>>,
    /// A place whose lease left since names none in `leases`, or one a later end kept under the
    /// same key: its instant tells the two apart.
    order: VecDeque<(Instant, Key)>,
    /// Live deadline-ended leases in `leases`.
    ordered: usize,
    /// Per-gateway repeat queues sorted by `ended` paired with live repeat counts in `leases`;
    /// evicted ahead of `order` at the bound.
    repeats: FxHashMap<GatewayId, RepeatQueue>,
    /// Sum of queue lengths across `repeats`.
    repeat_places: usize,
    /// Minimum front timestamp across `repeats`; lets insertions skip scanning when nothing is due.
    earliest_repeat: Option<Instant>,
    #[cfg(feature = "controller")]
    offers: FxHashMap<Key, KeptOffer>,
}

fn live_in(leases: &FxHashMap<Key, Box<Kept>>, (ended, key): (Instant, Key), kind: Kind) -> bool {
    leases
        .get(&key)
        .is_some_and(|kept| kept.ended == ended && kept.kind == kind)
}

fn insert_sorted<K>(queue: &mut VecDeque<(Instant, K)>, place: (Instant, K)) {
    if queue
        .back()
        .is_some_and(|&(last, _)| place.0.cmp(&last) == Ordering::Less)
    {
        let at = queue.partition_point(|&(at, _)| at <= place.0);
        queue.insert(at, place);
    } else {
        queue.push_back(place);
    }
}

fn reclaim_dead<K: Copy + Eq + std::hash::Hash>(
    queue: &mut VecDeque<(Instant, K)>,
    live: impl Fn((Instant, K)) -> bool,
) -> bool {
    if queue.back().is_some_and(|&p| !live(p)) {
        queue.pop_back();
        return true;
    }
    if queue.front().is_some_and(|&p| !live(p)) {
        queue.pop_front();
        return true;
    }
    let before = queue.len();
    let mut seen = FxHashSet::default();
    queue.retain(|&p| live(p) && seen.insert(p.1));
    queue.len() < before
}

impl Tables {
    fn min_repeat(&self) -> Option<Instant> {
        self.repeats
            .values()
            .filter_map(RepeatQueue::front_at)
            .min()
    }

    fn places(&self) -> usize {
        debug_assert_eq!(
            self.repeat_places,
            self.repeats.values().fold(0, |a, q| a + q.len())
        );
        debug_assert_eq!(self.earliest_repeat, self.min_repeat());
        self.order.len() + self.repeat_places
    }

    fn first_ended(&self) -> Option<Instant> {
        let order = self.order.front().map(|&(at, _)| at);
        order.into_iter().chain(self.earliest_repeat).min()
    }

    fn let_go(&mut self, place: (Instant, Key), kind: Kind) {
        if live_in(&self.leases, place, kind) {
            self.remove(&place.1);
        }
    }

    fn uncount(&mut self, gateway: GatewayId, kind: Kind) {
        match kind {
            Kind::Order => self.ordered -= 1,
            Kind::Repeat => {
                if let Some(rq) = self.repeats.get_mut(&gateway) {
                    rq.dec_live();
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
/// aged entries leave under any run of ends; dead places at the bound compact in one pass only
/// when neither end of a deque is dead.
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
        let kind = if again { Kind::Repeat } else { Kind::Order };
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
        if let Some(tables) = &mut self.0 {
            if tables
                .leases
                .get(&key)
                .is_some_and(|old| old.ended == ended && old.kind == kind)
            {
                #[cfg(feature = "controller")]
                if !tables.offers.is_empty() {
                    tables.offers.remove(&key);
                }
                tables.leases.insert(key, Box::new(kept));
                return false;
            }
        }
        let places = self.0.as_deref().map_or(0, Tables::places);
        let incoming = again.then_some(key.0);
        if places >= REMEMBERED && !self.let_dead_order_go() && !self.let_most_repeated_go(incoming)
        {
            if again {
                return false;
            }
            self.let_first_go();
        }
        let tables = self.0.get_or_insert_with(Box::default);
        let asks = tables.first_ended().is_none_or(|first| ended < first);
        if again {
            let p = (ended, key.1);
            let e = tables.repeats.entry(key.0);
            e.and_modify(|q| q.push(p))
                .or_insert(RepeatQueue::One(p, 1));
            tables.repeat_places += 1;
            tables.earliest_repeat = Some(tables.earliest_repeat.map_or(ended, |at| at.min(ended)));
        } else {
            insert_sorted(&mut tables.order, (ended, key));
            tables.ordered += 1;
        }
        #[cfg(feature = "controller")]
        if !tables.offers.is_empty() {
            tables.offers.remove(&key);
        }
        if let Some(old) = tables.leases.insert(key, Box::new(kept)) {
            tables.uncount(key.0, old.kind);
        }
        asks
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
            let Some(p) = pop(&mut t.order) else {
                break;
            };
            t.let_go(p, Kind::Order);
        }
        if let Some(t) = self.0.as_deref_mut() {
            if t.earliest_repeat.is_some_and(|at| aged(at, now)) {
                let mut left = places;
                t.repeats.retain(|&gw, rq| {
                    let mut keep = true;
                    while keep && left > 0 && rq.front_at().is_some_and(|at| aged(at, now)) {
                        if let Some(((at, id), stays)) = rq.pop_front() {
                            t.repeat_places -= 1;
                            left -= 1;
                            keep = stays;
                            if live_in(&t.leases, (at, (gw, id)), Kind::Repeat) {
                                t.leases.remove(&(gw, id));
                                rq.dec_live();
                                #[cfg(feature = "controller")]
                                t.offers.remove(&(gw, id));
                            }
                        }
                    }
                    keep
                });
                t.earliest_repeat = t.min_repeat();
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
        reclaim_dead(&mut t.order, |p| live_in(&t.leases, p, Kind::Order))
    }

    /// Reclaims dead or duplicate repeat slots first; else the gateway with the most live repeats
    /// gives up its oldest (tie-break: incoming gateway, then smallest gateway id).
    fn let_most_repeated_go(&mut self, incoming: Option<GatewayId>) -> bool {
        let Some(t) = self.0.as_mut().filter(|t| !t.repeats.is_empty()) else {
            return false;
        };
        let mut freed = 0;
        let leases = &t.leases;
        t.repeats.retain(|&gw, rq| match rq {
            RepeatQueue::One(_, 0) => {
                freed += 1;
                false
            }
            RepeatQueue::Many(q, n) if q.len() != *n as usize => {
                let before = q.len();
                reclaim_dead(q, |(at, id)| live_in(leases, (at, (gw, id)), Kind::Repeat));
                freed += before - q.len();
                rq.trim()
            }
            _ => true,
        });
        if freed != 0 {
            t.repeat_places -= freed;
            t.earliest_repeat = t.min_repeat();
            return true;
        }
        if let Some((&v, _)) = t.repeats.iter().max_by_key(|&(&g, rq)| {
            let (RepeatQueue::One(_, n) | RepeatQueue::Many(_, n)) = rq;
            (*n, Some(g) == incoming, std::cmp::Reverse(g.0))
        }) {
            if let Some(((at, id), keep)) = t.repeats.get_mut(&v).and_then(RepeatQueue::pop_front) {
                if !keep {
                    t.repeats.remove(&v);
                }
                t.repeat_places -= 1;
                t.let_go((at, (v, id)), Kind::Repeat);
                if t.earliest_repeat == Some(at) {
                    t.earliest_repeat = t.min_repeat();
                }
            }
        }
        true
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = &Key> {
        self.0.iter().flat_map(|tables| tables.leases.keys())
    }

    pub(super) fn first_leaves(&self) -> Option<Instant> {
        self.0
            .as_deref()?
            .first_ended()?
            .checked_add(REMEMBERED_FOR)
    }

    pub(super) fn forget_gateways(&mut self, gone: &[GatewayId]) {
        if let Some(tables) = &mut self.0 {
            let stays = |gateway: &GatewayId| gone.binary_search(gateway).is_err();
            tables.leases.retain(|(gateway, _), _| stays(gateway));
            tables.order.retain(|(_, key)| stays(&key.0));
            tables.repeats.retain(|gateway, _| stays(gateway));
            tables.repeat_places = tables.repeats.values().map(RepeatQueue::len).sum();
            tables.earliest_repeat = tables.min_repeat();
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
