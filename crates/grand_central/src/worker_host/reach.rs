//! A list's reach is as of its generation: the holder lays a new object at each move of a row, so
//! the registry publishes a generation and the reach is made again.

#[cfg(all(test, feature = "controller"))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "controller")]
use std::sync::{Arc, OnceLock};

use super::remainder::RowRemainder;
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
const WIRE_SETS: u8 = WireModes::from_bits(u8::MAX).bits() + 1;
const _: () = assert!(WIRE_SETS <= 8, "one bit of a byte for each set of wires");

#[cfg(feature = "controller")]
pub(crate) use cache::Projection;

#[cfg(feature = "controller")]
mod cache {
    use parking_lot::RwLock;
    use rustc_hash::{FxHashMap, FxHashSet};

    use super::*;

    const WIRE_SLOTS: usize = WIRE_SETS as usize + 1;
    const LOCAL_ENTRIES: usize = 256;
    const LOCAL_PLACES: usize = 1 << 16;
    pub(super) const WHOLE: Projection = Projection::Whole;
    type LocalKey = (GatewayId, u8);

    #[derive(Clone, Debug)]
    pub(crate) enum Projection {
        Unreached,
        Emptied(u64),
        Whole,
        Narrowed(Arc<[u32]>, u64),
    }

    impl Projection {
        fn places_len(&self) -> usize {
            match self {
                Self::Narrowed(places, _) => places.len(),
                Self::Unreached | Self::Emptied(_) | Self::Whole => 0,
            }
        }
    }

    #[derive(Debug)]
    pub(super) struct LocalTable {
        pub(super) entries: FxHashMap<LocalKey, Projection>,
        keys: Vec<LocalKey>,
        pub(super) places: usize,
        let_go: u64,
        pub(super) max_entries: usize,
        pub(super) max_places: usize,
    }

    impl LocalTable {
        fn insert(&mut self, key: LocalKey, projection: Projection) -> Projection {
            if let Some(existing) = self.entries.get(&key) {
                return existing.clone();
            }
            let added = projection.places_len();
            if self.max_entries == 0 || added > self.max_places {
                return projection;
            }
            while (self.entries.len() >= self.max_entries || self.places + added > self.max_places)
                && !self.keys.is_empty()
            {
                self.let_go += 1;
                let stride = self.let_go.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
                let at = ((stride * self.keys.len() as u64) >> 32) as usize;
                let evicted = self.keys.swap_remove(at);
                if let Some(removed) = self.entries.remove(&evicted) {
                    self.places -= removed.places_len();
                }
            }
            self.places += added;
            self.keys.push(key);
            self.entries.insert(key, projection.clone());
            projection
        }
    }

    /// Gateways owning no host-local worker share one lock-free slot per wire mask.
    #[derive(Debug)]
    pub(super) struct LocalReach {
        pub(super) has_any: bool,
        pub(super) owners: FxHashSet<GatewayId>,
        foreign: [OnceLock<Projection>; WIRE_SLOTS],
        pub(super) owned: RwLock<LocalTable>,
    }

    impl LocalReach {
        pub(super) fn of(workers: &[Reach]) -> Self {
            let mut has_any = false;
            let mut owners = FxHashSet::default();
            for worker in workers {
                match worker.from {
                    Reachability::Any => has_any = true,
                    Reachability::Gateway(gateway) => {
                        owners.insert(gateway);
                    }
                }
            }
            Self {
                has_any,
                owners,
                foreign: std::array::from_fn(|_| OnceLock::new()),
                owned: RwLock::new(LocalTable {
                    entries: FxHashMap::default(),
                    keys: Vec::new(),
                    places: 0,
                    let_go: 0,
                    max_entries: LOCAL_ENTRIES,
                    max_places: LOCAL_PLACES,
                }),
            }
        }

        pub(super) fn project<'a>(
            &'a self,
            reach: &ListReach,
            gateway: GatewayId,
            wires: Option<WireModes>,
            hold: &'a mut Option<Projection>,
        ) -> &'a Projection {
            let slot = wires.map_or(WIRE_SETS, WireModes::bits);
            if !self.owners.contains(&gateway) {
                return self.foreign[usize::from(slot)]
                    .get_or_init(|| reach.compute_projection(gateway, wires));
            }
            let key = (gateway, slot);
            let cached = self.owned.read().entries.get(&key).cloned();
            let cached = cached.unwrap_or_else(|| {
                let built = reach.compute_projection(gateway, wires);
                self.owned.write().insert(key, built)
            });
            hold.insert(cached)
        }
    }
}

#[derive(Debug)]
pub(crate) struct ListReach {
    workers: Box<[Reach]>,
    locals: bool,
    dialed_whole: u8,
    #[cfg(feature = "controller")]
    by_wire: OnceLock<Box<[OnceLock<Projection>; WIRE_SETS as usize]>>,
    #[cfg(feature = "controller")]
    local: Option<Box<cache::LocalReach>>,
    #[cfg(all(test, feature = "controller"))]
    walks: AtomicU64,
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
        let locals = workers
            .iter()
            .any(|worker| worker.from != Reachability::Any);
        let dialed_whole = (0..WIRE_SETS)
            .filter(|&stated| {
                let wires = WireModes::from_bits(stated);
                workers.iter().all(|worker| worker.wires.intersects(wires))
            })
            .fold(0, |whole, stated| whole | (1 << stated));
        #[cfg(feature = "controller")]
        let local = locals.then(|| Box::new(cache::LocalReach::of(&workers)));
        Self {
            workers,
            locals,
            dialed_whole,
            #[cfg(feature = "controller")]
            by_wire: OnceLock::new(),
            #[cfg(feature = "controller")]
            local,
            #[cfg(all(test, feature = "controller"))]
            walks: AtomicU64::new(0),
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

    /// Returns the number of workers the gateway dials, including those sharing no wire.
    #[cfg(feature = "controller")]
    fn append_places(
        &self,
        gateway: GatewayId,
        wires: Option<WireModes>,
        places: &mut Vec<u32>,
    ) -> usize {
        let mut dialed = 0;
        for (place, worker) in (0_u32..).zip(self.workers.iter()) {
            match worker.taken_by(gateway, wires) {
                Take::Unreached => {}
                Take::Unshared => dialed += 1,
                Take::Place => {
                    dialed += 1;
                    places.push(place);
                }
            }
        }
        dialed
    }
}

#[cfg(feature = "controller")]
impl ListReach {
    #[inline]
    pub(crate) fn dials_any(&self, gateway: GatewayId) -> bool {
        match &self.local {
            None => !self.workers.is_empty(),
            Some(local) => local.has_any || local.owners.contains(&gateway),
        }
    }

    #[inline]
    pub(crate) fn takes(&self, place: u32, gateway: GatewayId, wires: Option<WireModes>) -> bool {
        self.workers
            .get(place as usize)
            .is_some_and(|worker| worker.taken_by(gateway, wires) == Take::Place)
    }

    #[inline]
    pub(crate) fn project<'a>(
        &'a self,
        gateway: GatewayId,
        wires: Option<WireModes>,
        hold: &'a mut Option<Projection>,
    ) -> &'a Projection {
        if let Some(local) = &self.local {
            return local.project(self, gateway, wires, hold);
        }
        let Some(wires) = wires else {
            return &cache::WHOLE;
        };
        let slots = self
            .by_wire
            .get_or_init(|| Box::new(std::array::from_fn(|_| OnceLock::new())));
        slots[usize::from(wires.bits())]
            .get_or_init(|| self.compute_projection(gateway, Some(wires)))
    }

    #[cold]
    #[inline(never)]
    fn compute_projection(&self, gateway: GatewayId, wires: Option<WireModes>) -> Projection {
        #[cfg(test)]
        self.walks.fetch_add(1, Ordering::Relaxed);
        let mut places = Vec::new();
        let dialed = self.append_places(gateway, wires, &mut places);
        if dialed == 0 {
            return Projection::Unreached;
        }
        let undialed = (dialed - places.len()) as u64;
        if places.is_empty() {
            return Projection::Emptied(undialed);
        }
        if places.len() == self.workers.len() {
            return Projection::Whole;
        }
        Projection::Narrowed(Arc::from(places), undialed)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/reach/tests.rs"]
mod tests;
