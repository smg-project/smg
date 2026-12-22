//! A list's reach is as of its generation: the holder lays a new object at each move of a row, so
//! the registry publishes a generation and the reach is made again.

#[cfg(all(test, feature = "controller"))]
use std::cell::Cell;
#[cfg(all(test, feature = "controller"))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "controller")]
use std::sync::Arc;

use super::remainder::RowRemainder;
#[cfg(feature = "controller")]
use crate::engine::decision::{SUBSET_HINT, WIRES};
#[cfg(any(test, feature = "follower", feature = "controller"))]
use crate::store::GatewayId;
use crate::{engine::view::WireModes, store::Reachability};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Reach {
    pub(crate) wires: WireModes,
    pub(crate) from: Reachability,
}

#[cfg(any(test, feature = "follower", feature = "controller"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Take {
    Unreached,
    Unshared,
    Place,
}

impl Reach {
    pub(crate) const fn of(row: &RowRemainder) -> Self {
        Self {
            wires: row.wire_modes,
            from: row.reachable_from,
        }
    }

    #[cfg(any(test, feature = "follower", feature = "controller"))]
    fn taken_by(self, gateway: GatewayId, wires: Option<WireModes>) -> Take {
        let dials = match self.from {
            Reachability::Any => true,
            Reachability::Gateway(only) => only == gateway,
        };
        if dials {
            let shares = wires.is_none_or(|wires| self.wires.intersects(wires));
            if shares {
                Take::Place
            } else {
                Take::Unshared
            }
        } else {
            Take::Unreached
        }
    }

    /// A veto outlives the frame it was said behind, so the frame at hand is not what is asked.
    #[cfg(any(test, feature = "follower"))]
    pub(crate) fn stands_in_for(self, other: Self, gateway: GatewayId) -> bool {
        let place = |wires: Option<WireModes>| self.taken_by(gateway, wires) == Take::Place;
        let stated = |wire: &WireModes| other.wires.intersects(*wire);
        let alone = (0..WIRE_SETS.trailing_zeros()).map(|bit| WireModes::from_bits(1 << bit));
        place(None) && alone.filter(stated).all(|wire| place(Some(wire)))
    }
}

/// One bit of a byte for each set of wires a gateway can state.
pub(crate) const WIRE_SETS: u8 = WireModes::from_bits(u8::MAX).bits() + 1;
const _: () = assert!(WIRE_SETS <= 8, "one bit of a byte for each set of wires");

fn wire_miss(wires: WireModes) -> u8 {
    (0..WIRE_SETS).fold(0, |h, m| h | (u8::from(wires.bits() & m == 0) << m))
}

#[cfg(all(test, feature = "controller"))]
thread_local! {
    static WIRE_INDEX_BUILDS: Cell<usize> = const { Cell::new(0) };
}

/// Each eviction steps a golden-ratio stride through the keys, so the key that came last is not
/// the next to go and no round of asks keeps step with it.
#[cfg(feature = "controller")]
pub(crate) fn stride_pick(let_go: &mut u64, len: usize) -> usize {
    *let_go += 1;
    let stride = let_go.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
    ((stride * len as u64) >> 32) as usize
}

#[cfg(feature = "controller")]
pub(crate) use cache::Projected;

#[cfg(feature = "controller")]
mod cache {
    use parking_lot::RwLock;
    use rustc_hash::FxHashMap;

    use super::*;

    const LOCAL_ENTRIES: usize = 256;
    const MAX_LOCAL_ENTRIES: usize = 4_096;
    const LOCAL_PLACES: usize = 1 << 20;
    type LocalKey = (GatewayId, u8);
    type WireSlots = [Box<[u32]>; WIRE_SETS as usize];

    #[derive(Debug, Default)]
    pub(super) struct WireIndex {
        pub(super) or: WireModes,
        pub(super) slots: Option<Box<WireSlots>>,
    }

    impl WireIndex {
        pub(super) fn build(
            or: WireModes,
            miss: u8,
            places: impl Iterator<Item = (u32, WireModes)>,
        ) -> Self {
            #[cfg(test)]
            WIRE_INDEX_BUILDS.with(|n| n.set(n.get() + 1));
            let split = (1..WIRE_SETS).fold(0_u8, |h, m| {
                h | (u8::from(m & !or.bits() == 0 && miss & (1 << m) != 0) << m)
            });
            let slots = (split != 0).then(|| {
                let mut built: [Vec<u32>; WIRE_SETS as usize] = Default::default();
                for (place, wires) in places {
                    for m in 1..WIRE_SETS {
                        if split & (1 << m) != 0 && wires.bits() & m != 0 {
                            built[usize::from(m)].push(place);
                        }
                    }
                }
                Box::new(built.map(Vec::into_boxed_slice))
            });
            Self { or, slots }
        }

        /// Only for a mask some worker of the set lacks: `build` lays no slot for a mask every
        /// worker carries, which would read here as no place rather than every place.
        pub(super) fn get(&self, wires: WireModes) -> (&[u32], u8) {
            let eff = wires.bits() & self.or.bits();
            let slice: &[u32] = self.slots.as_deref().map_or(&[], |s| &s[usize::from(eff)]);
            debug_assert!(eff == 0 || !slice.is_empty());
            (slice, eff)
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Projected<'a> {
        Unreached,
        Emptied(&'static str, u64),
        Whole,
        Narrowed(&'a [u32], u64),
    }

    #[derive(Debug, Default)]
    pub(super) struct WireSet {
        pub(super) all: Vec<u32>,
        /// Bit `m` is set when at least one worker in `all` misses mask `m`.
        miss: u8,
        or: WireModes,
        pub(super) index: WireIndex,
    }

    impl WireSet {
        fn push(&mut self, place: u32, wires: WireModes) {
            self.all.push(place);
            self.or = self.or.union(wires);
            self.miss |= wire_miss(wires);
        }

        fn finish(&mut self, workers: &[Reach]) {
            if !self.all.is_empty() {
                let places = self.all.iter().map(|&p| (p, workers[p as usize].wires));
                self.index = WireIndex::build(self.or, self.miss, places);
            }
        }

        fn places(&self, wires: Option<WireModes>) -> (&[u32], u64, u8) {
            if self.all.is_empty() {
                return (&[], 0, 0);
            }
            let Some(w) = wires.filter(|w| self.miss & (1 << w.bits()) != 0) else {
                return (&self.all, 0, WIRE_SETS);
            };
            let (slice, eff) = self.index.get(w);
            (slice, (self.all.len() - slice.len()) as u64, eff)
        }
    }

    /// Bounded cache for owners matching both `Any` and host-local workers under one wire mask.
    /// All-local, foreign, and single-side asks borrow immutable O(n_M) generation slices lock-free.
    #[derive(Debug, Default)]
    pub(super) struct LocalTable {
        pub(super) entries: FxHashMap<LocalKey, Arc<[u32]>>,
        keys: Vec<LocalKey>,
        pub(super) places: usize,
        let_go: u64,
        pub(super) max_entries: usize,
        pub(super) max_places: usize,
    }

    impl LocalTable {
        fn insert(&mut self, key: LocalKey, places: Arc<[u32]>) -> Arc<[u32]> {
            if let Some(existing) = self.entries.get(&key) {
                return Arc::clone(existing);
            }
            let added = places.len();
            if self.max_entries == 0 || added > self.max_places {
                return places;
            }
            while (self.entries.len() >= self.max_entries || self.places + added > self.max_places)
                && !self.keys.is_empty()
            {
                let at = stride_pick(&mut self.let_go, self.keys.len());
                if let Some(gone) = self.entries.remove(&self.keys.swap_remove(at)) {
                    self.places -= gone.len();
                }
            }
            self.places += added;
            self.keys.push(key);
            self.entries.insert(key, Arc::clone(&places));
            places
        }
    }

    fn merge_sorted(a: &[u32], b: &[u32], #[cfg(test)] merges: &AtomicU64) -> Arc<[u32]> {
        let (mut out, mut i, mut j) = (Vec::with_capacity(a.len() + b.len()), 0, 0);
        while i < a.len() && j < b.len() {
            let take_a = a[i] < b[j];
            out.push(if take_a { a[i] } else { b[j] });
            (i, j) = (i + usize::from(take_a), j + usize::from(!take_a));
        }
        out.extend_from_slice(&a[i..]);
        out.extend_from_slice(&b[j..]);
        let merged = Arc::from(out);
        #[cfg(test)]
        merges.fetch_add(1, Ordering::Release);
        merged
    }

    #[derive(Debug)]
    pub(super) struct LocalReach {
        pub(super) any: WireSet,
        pub(super) owners: FxHashMap<GatewayId, WireSet>,
        pub(super) merged: RwLock<LocalTable>,
    }

    impl LocalReach {
        pub(super) fn of(workers: &[Reach]) -> Self {
            let mut any = WireSet::default();
            let mut owners = FxHashMap::<GatewayId, WireSet>::default();
            for (place, w) in (0_u32..).zip(workers.iter()) {
                match w.from {
                    Reachability::Any => any.push(place, w.wires),
                    Reachability::Gateway(gw) => owners.entry(gw).or_default().push(place, w.wires),
                }
            }
            for set in std::iter::once(&mut any).chain(owners.values_mut()) {
                set.finish(workers);
            }
            Self {
                any,
                merged: RwLock::new(LocalTable {
                    max_entries: owners.len().clamp(LOCAL_ENTRIES, MAX_LOCAL_ENTRIES),
                    max_places: LOCAL_PLACES,
                    ..LocalTable::default()
                }),
                owners,
            }
        }

        pub(super) fn project<'a>(
            &'a self,
            reach: &ListReach,
            gateway: GatewayId,
            wires: Option<WireModes>,
            hold: &'a mut Option<Arc<[u32]>>,
        ) -> Projected<'a> {
            let (any, any_u, any_s) = self.any.places(wires);
            let Some(owner) = self.owners.get(&gateway) else {
                return if self.any.all.is_empty() {
                    Projected::Unreached
                } else if any.is_empty() {
                    Projected::Emptied(WIRES, any_u)
                } else {
                    Projected::Narrowed(any, any_u)
                };
            };
            let (own, own_u, own_s) = owner.places(wires);
            if any.len() + own.len() == reach.workers.len() {
                return Projected::Whole;
            }
            let undialed = any_u + own_u;
            match (any.is_empty(), own.is_empty()) {
                (true, true) => Projected::Emptied(WIRES, undialed),
                (true, false) => Projected::Narrowed(own, undialed),
                (false, true) => Projected::Narrowed(any, undialed),
                (false, false) => {
                    let key = (gateway, (any_s << 4) | own_s);
                    let cached = self.merged.read().entries.get(&key).cloned();
                    let merged = cached.unwrap_or_else(|| {
                        #[cfg(test)]
                        let built = merge_sorted(any, own, &reach.stats[0]);
                        #[cfg(not(test))]
                        let built = merge_sorted(any, own);
                        self.merged.write().insert(key, built)
                    });
                    Projected::Narrowed(hold.insert(merged), undialed)
                }
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct ListReach {
    workers: Box<[Reach]>,
    locals: bool,
    dialed_whole: u8,
    #[cfg(feature = "controller")]
    by_wire: cache::WireIndex,
    #[cfg(feature = "controller")]
    local: Option<Box<cache::LocalReach>>,
    #[cfg(all(test, feature = "controller"))]
    stats: [AtomicU64; 2],
}

impl Clone for ListReach {
    fn clone(&self) -> Self {
        Self::new(self.workers.iter().copied())
    }
}

impl PartialEq for ListReach {
    fn eq(&self, other: &Self) -> bool {
        self.workers == other.workers
            && self.locals == other.locals
            && self.dialed_whole == other.dialed_whole
    }
}

impl Eq for ListReach {}

impl ListReach {
    pub(crate) fn new(workers: impl IntoIterator<Item = Reach>) -> Self {
        let workers: Box<[Reach]> = workers.into_iter().collect();
        let (mut locals, mut or, mut miss) = (false, WireModes::NONE, 0_u8);
        for worker in &workers {
            locals |= worker.from != Reachability::Any;
            or = or.union(worker.wires);
            miss |= wire_miss(worker.wires);
        }
        let all_bits = u8::try_from((1_u16 << WIRE_SETS) - 1).unwrap_or(u8::MAX);
        let dialed_whole = !miss & all_bits;
        #[cfg(feature = "controller")]
        let (local, by_wire) = if locals {
            (
                Some(Box::new(cache::LocalReach::of(&workers))),
                cache::WireIndex::default(),
            )
        } else if !workers.is_empty() {
            let places = (0_u32..).zip(workers.iter().map(|w| w.wires));
            (None, cache::WireIndex::build(or, miss, places))
        } else {
            (None, cache::WireIndex::default())
        };
        #[cfg(not(feature = "controller"))]
        let _ = or;
        Self {
            workers,
            locals,
            dialed_whole,
            #[cfg(feature = "controller")]
            by_wire,
            #[cfg(feature = "controller")]
            local,
            #[cfg(all(test, feature = "controller"))]
            stats: Default::default(),
        }
    }

    #[cfg_attr(
        all(not(test), not(feature = "controller")),
        expect(
            dead_code,
            reason = "a controller's deciding thread reads it, and no other build has one"
        )
    )]
    pub(crate) fn whole(&self, wires: Option<WireModes>) -> bool {
        !self.locals && wires.is_none_or(|wires| self.dialed_whole & (1 << wires.bits()) != 0)
    }

    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn worker_count(&self) -> usize {
        self.workers.len()
    }
}

#[cfg(feature = "controller")]
impl ListReach {
    pub(crate) fn same_workers(&self, workers: &[Reach]) -> bool {
        self.workers.as_ref() == workers
    }

    #[inline]
    pub(crate) fn takes(&self, place: u32, gateway: GatewayId, wires: Option<WireModes>) -> bool {
        #[cfg(test)]
        self.stats[1].fetch_add(1, Ordering::Relaxed);
        self.workers
            .get(place as usize)
            .is_some_and(|worker| worker.taken_by(gateway, wires) == Take::Place)
    }

    #[inline]
    pub(crate) fn project<'a>(
        &'a self,
        gateway: GatewayId,
        wires: Option<WireModes>,
        subset: Option<u32>,
        hold: &'a mut Option<Arc<[u32]>>,
    ) -> Projected<'a> {
        if subset == Some(0) {
            return match &self.local {
                None if self.workers.is_empty() => Projected::Unreached,
                Some(l) if l.any.all.is_empty() && !l.owners.contains_key(&gateway) => {
                    Projected::Unreached
                }
                _ => Projected::Emptied(SUBSET_HINT, 0),
            };
        }
        if let Some(local) = &self.local {
            return local.project(self, gateway, wires, hold);
        }
        let Some(wires) = wires.filter(|&w| !self.whole(Some(w))) else {
            return Projected::Whole;
        };
        let (places, _) = self.by_wire.get(wires);
        let undialed = (self.workers.len() - places.len()) as u64;
        if places.is_empty() {
            Projected::Emptied(WIRES, undialed)
        } else {
            Projected::Narrowed(places, undialed)
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/reach/tests.rs"]
mod tests;
