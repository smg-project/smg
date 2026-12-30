//! A list's reach is as of its generation: the holder lays a new object at each move of a row, so
//! the registry publishes a generation and the reach is made again.

#[cfg(all(test, feature = "controller"))]
use std::cell::Cell;
#[cfg(all(test, feature = "controller"))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "controller")]
use std::sync::{Arc, OnceLock};

use super::remainder::RowRemainder;
#[cfg(any(test, feature = "follower", feature = "controller"))]
use crate::store::GatewayId;
#[cfg(feature = "controller")]
use crate::{
    engine::decision::{SUBSET_HINT, WIRES},
    engine::view::{EngineIndex, MaskDigest, ProjectedEngines},
};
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
const ALL_WIRE_BITS: u8 = u8::MAX >> (8 - WIRE_SETS);

fn wire_miss(wires: WireModes) -> u8 {
    (0..WIRE_SETS).fold(0, |h, m| h | (u8::from(wires.bits() & m == 0) << m))
}

fn scan_workers(workers: impl IntoIterator<Item = Reach>) -> (Box<[Reach]>, bool, WireModes, u8) {
    let workers: Box<[Reach]> = workers.into_iter().collect();
    let (mut locals, mut or, mut miss) = (false, WireModes::NONE, 0_u8);
    for worker in &workers {
        locals |= worker.from != Reachability::Any;
        or = or.union(worker.wires);
        miss |= wire_miss(worker.wires);
    }
    (workers, locals, or, miss)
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

    type WireEngines = [Option<ProjectedEngines>; WIRE_SETS as usize];

    #[derive(Debug, Default)]
    pub(super) struct WireIndex {
        pub(super) or: WireModes,
        pub(super) slots: Option<Box<WireSlots>>,
        pub(super) digests: Option<Box<[MaskDigest; WIRE_SETS as usize]>>,
        pub(super) engines: Option<Box<WireEngines>>,
    }

    impl WireIndex {
        pub(super) fn build(
            or: WireModes,
            miss: u8,
            names: Option<&[u64]>,
            place_engines: Option<&[u32]>,
            places: impl Iterator<Item = (u32, WireModes)>,
        ) -> Self {
            #[cfg(test)]
            WIRE_INDEX_BUILDS.with(|n| n.set(n.get() + 1));
            let split = (1..WIRE_SETS).fold(0_u8, |h, m| {
                h | (u8::from(m & !or.bits() == 0 && miss & (1 << m) != 0) << m)
            });
            let (slots, digests, engines) = if split != 0 {
                let mut built: [Vec<u32>; WIRE_SETS as usize] = Default::default();
                let mut digests = names.map(|_| [MaskDigest::EMPTY; WIRE_SETS as usize]);
                for (place, wires) in places {
                    let name = names.and_then(|ns| ns.get(place as usize).copied());
                    for m in 1..WIRE_SETS {
                        if split & (1 << m) != 0 && wires.bits() & m != 0 {
                            built[usize::from(m)].push(place);
                            if let (Some(ds), Some(name)) = (digests.as_mut(), name) {
                                ds[usize::from(m)].add_name(name);
                            }
                        }
                    }
                }
                let engines = match (names, place_engines) {
                    (Some(ns), Some(pe)) => {
                        let built_ref = &built;
                        Some(Box::new(std::array::from_fn(|m| {
                            let slice = &built_ref[m];
                            (!slice.is_empty()).then(|| {
                                ProjectedEngines::build(slice, pe, |p| {
                                    ns.get(p as usize).copied().unwrap_or(0)
                                })
                            })
                        })))
                    }
                    _ => None,
                };
                (
                    Some(Box::new(built.map(Vec::into_boxed_slice))),
                    digests.map(Box::new),
                    engines,
                )
            } else {
                (None, None, None)
            };
            Self {
                or,
                slots,
                digests,
                engines,
            }
        }

        /// Only for a mask some worker of the set lacks: `build` lays no slot for a mask every
        /// worker carries, which would read here as no place rather than every place.
        pub(super) fn get(
            &self,
            wires: WireModes,
        ) -> (&[u32], u8, Option<MaskDigest>, Option<&ProjectedEngines>) {
            let eff = wires.bits() & self.or.bits();
            let slice: &[u32] = self.slots.as_deref().map_or(&[], |s| &s[usize::from(eff)]);
            let digest = self.digests.as_deref().map(|ds| ds[usize::from(eff)]);
            let eng = self
                .engines
                .as_deref()
                .and_then(|es| es[usize::from(eff)].as_ref());
            debug_assert!(eff == 0 || !slice.is_empty());
            (slice, eff, digest, eng)
        }
    }

    #[derive(Debug)]
    pub(super) enum WireSlices {
        Staged(WireIndex),
        Lazy(OnceLock<WireIndex>),
    }

    impl Default for WireSlices {
        fn default() -> Self {
            Self::Staged(WireIndex::default())
        }
    }

    impl WireSlices {
        pub(super) fn new(eager: bool, build: impl FnOnce() -> WireIndex) -> Self {
            if eager {
                Self::Staged(build())
            } else {
                Self::Lazy(OnceLock::new())
            }
        }

        #[inline]
        pub(super) fn is_staged(&self) -> bool {
            matches!(self, Self::Staged(_))
        }

        #[inline]
        pub(super) fn get(
            &self,
            wires: WireModes,
            build: impl FnOnce() -> WireIndex,
        ) -> (&[u32], u8, Option<MaskDigest>, Option<&ProjectedEngines>) {
            match self {
                Self::Staged(index) => index,
                Self::Lazy(cell) => cell.get_or_init(build),
            }
            .get(wires)
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Projected<'a> {
        Unreached,
        Emptied(&'static str, u64),
        Whole,
        Narrowed(&'a [u32], u64, Option<MaskDigest>, Option<EngineIndex<'a>>),
    }

    #[derive(Debug, Default)]
    pub(super) struct WireSet {
        pub(super) all: Vec<u32>,
        all_digest: Option<MaskDigest>,
        all_engines: Option<ProjectedEngines>,
        /// Bit `m` is set when at least one worker in `all` misses mask `m`.
        miss: u8,
        or: WireModes,
        pub(super) index: WireSlices,
    }

    impl WireSet {
        fn push(&mut self, place: u32, wires: WireModes, name: Option<u64>) {
            self.all.push(place);
            if let Some(name) = name {
                let acc = self.all_digest.get_or_insert(MaskDigest::EMPTY);
                acc.add_name(name);
            }
            self.or = self.or.union(wires);
            self.miss |= wire_miss(wires);
        }

        fn build_index(
            &self,
            workers: &[Reach],
            names: Option<&[u64]>,
            engines: Option<&[u32]>,
        ) -> WireIndex {
            let places = self.all.iter().map(|&p| (p, workers[p as usize].wires));
            WireIndex::build(self.or, self.miss, names, engines, places)
        }

        fn finish(
            &mut self,
            workers: &[Reach],
            names: Option<&[u64]>,
            engines: Option<&[u32]>,
            eager: bool,
        ) {
            if !self.all.is_empty() {
                self.all_engines = match (names, engines) {
                    (Some(ns), Some(pe)) => Some(ProjectedEngines::build(&self.all, pe, |p| {
                        ns.get(p as usize).copied().unwrap_or(0)
                    })),
                    _ => None,
                };
                self.index = WireSlices::new(eager, || self.build_index(workers, names, engines));
            }
        }

        fn places(
            &self,
            workers: &[Reach],
            names: Option<&[u64]>,
            engines: Option<&[u32]>,
            wires: Option<WireModes>,
        ) -> (
            &[u32],
            u64,
            u8,
            Option<MaskDigest>,
            Option<&ProjectedEngines>,
        ) {
            if self.all.is_empty() {
                return (&[], 0, 0, None, None);
            }
            let Some(w) = wires.filter(|w| self.miss & (1 << w.bits()) != 0) else {
                return (
                    &self.all,
                    0,
                    WIRE_SETS,
                    self.all_digest,
                    self.all_engines.as_ref(),
                );
            };
            let (slice, eff, digest, eng) = self
                .index
                .get(w, || self.build_index(workers, names, engines));
            (
                slice,
                (self.all.len() - slice.len()) as u64,
                eff,
                digest,
                eng,
            )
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
        pub(super) fn of(
            workers: &[Reach],
            names: Option<&[u64]>,
            engines: Option<&[u32]>,
            eager: bool,
        ) -> Self {
            let mut any = WireSet::default();
            let mut owners = FxHashMap::<GatewayId, WireSet>::default();
            for (place, w) in (0_u32..).zip(workers.iter()) {
                let name = names.and_then(|ns| ns.get(place as usize).copied());
                match w.from {
                    Reachability::Any => any.push(place, w.wires, name),
                    Reachability::Gateway(gw) => {
                        owners.entry(gw).or_default().push(place, w.wires, name);
                    }
                }
            }
            for set in std::iter::once(&mut any).chain(owners.values_mut()) {
                set.finish(workers, names, engines, eager);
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

        #[inline]
        pub(super) fn is_staged(&self) -> bool {
            let first = if self.any.all.is_empty() {
                self.owners.values().next()
            } else {
                Some(&self.any)
            };
            first.is_none_or(|set| set.index.is_staged())
        }

        pub(super) fn project<'a>(
            &'a self,
            reach: &ListReach,
            gateway: GatewayId,
            wires: Option<WireModes>,
            hold: &'a mut Option<Arc<[u32]>>,
        ) -> Projected<'a> {
            let names = reach.names.as_deref();
            let engines = reach.engines.as_deref();
            let (any, any_u, any_s, any_d, any_e) =
                self.any.places(&reach.workers, names, engines, wires);
            let Some(owner) = self.owners.get(&gateway) else {
                return if self.any.all.is_empty() {
                    Projected::Unreached
                } else if any.is_empty() {
                    Projected::Emptied(WIRES, any_u)
                } else {
                    Projected::Narrowed(any, any_u, any_d, any_e.map(EngineIndex::Single))
                };
            };
            let (own, own_u, own_s, own_d, own_e) =
                owner.places(&reach.workers, names, engines, wires);
            if any.len() + own.len() == reach.workers.len() {
                return Projected::Whole;
            }
            let undialed = any_u + own_u;
            match (any.is_empty(), own.is_empty()) {
                (true, true) => Projected::Emptied(WIRES, undialed),
                (true, false) => {
                    Projected::Narrowed(own, undialed, own_d, own_e.map(EngineIndex::Single))
                }
                (false, true) => {
                    Projected::Narrowed(any, undialed, any_d, any_e.map(EngineIndex::Single))
                }
                (false, false) => {
                    let key = (gateway, (any_s << 4) | own_s);
                    let cached = self.merged.read().entries.get(&key).map(Arc::clone);
                    let merged = match cached {
                        Some(p) => p,
                        None => {
                            #[cfg(test)]
                            let built = merge_sorted(any, own, &reach.stats[0]);
                            #[cfg(not(test))]
                            let built = merge_sorted(any, own);
                            self.merged.write().insert(key, built)
                        }
                    };
                    let merged_digest = match (any_d, own_d) {
                        (Some(a), Some(b)) => Some(a.combined(b)),
                        _ => None,
                    };
                    let merged_eng = match (any_e, own_e) {
                        (Some(a), Some(b)) => Some(EngineIndex::Union2(a, b)),
                        (Some(a), None) => Some(EngineIndex::Single(a)),
                        (None, Some(b)) => Some(EngineIndex::Single(b)),
                        (None, None) => None,
                    };
                    Projected::Narrowed(hold.insert(merged), undialed, merged_digest, merged_eng)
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
    or: WireModes,
    #[cfg(feature = "controller")]
    names: Option<Box<[u64]>>,
    #[cfg(feature = "controller")]
    engines: Option<Box<[u32]>>,
    #[cfg(feature = "controller")]
    by_wire: cache::WireSlices,
    #[cfg(feature = "controller")]
    local: Option<Box<cache::LocalReach>>,
    #[cfg(all(test, feature = "controller"))]
    stats: [AtomicU64; 2],
}

impl Clone for ListReach {
    fn clone(&self) -> Self {
        #[cfg(feature = "controller")]
        {
            Self::build(
                self.workers.iter().copied(),
                self.names.clone(),
                self.engines.clone(),
                true,
            )
        }
        #[cfg(not(feature = "controller"))]
        {
            Self::new(self.workers.iter().copied())
        }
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
    #[cfg(any(test, not(feature = "controller")))]
    pub(crate) fn new(workers: impl IntoIterator<Item = Reach>) -> Self {
        #[cfg(feature = "controller")]
        {
            Self::build(workers, None, None, true)
        }
        #[cfg(not(feature = "controller"))]
        {
            let (workers, locals, _, miss) = scan_workers(workers);
            Self {
                workers,
                locals,
                dialed_whole: !miss & ALL_WIRE_BITS,
            }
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
    /// Publishes reachability together with per-worker rotation names (`id ^ (dp_rank << 48)`)
    /// and optional multi-rank engine indices so projected keys and per-engine slot indexes are
    /// available without scanning candidates.
    pub(crate) fn with_meta(
        workers: impl IntoIterator<Item = Reach>,
        names: Box<[u64]>,
        engines: Option<Box<[u32]>>,
        eager: bool,
    ) -> Self {
        Self::build(workers, Some(names), engines, eager)
    }

    #[inline]
    pub(crate) fn names(&self) -> Option<&[u64]> {
        self.names.as_deref()
    }

    #[inline]
    pub(crate) fn engines(&self) -> Option<&[u32]> {
        self.engines.as_deref()
    }

    fn shared_index(&self) -> cache::WireIndex {
        let places = (0_u32..).zip(self.workers.iter().map(|w| w.wires));
        cache::WireIndex::build(
            self.or,
            !self.dialed_whole & ALL_WIRE_BITS,
            self.names.as_deref(),
            self.engines.as_deref(),
            places,
        )
    }

    fn build(
        workers: impl IntoIterator<Item = Reach>,
        names: Option<Box<[u64]>>,
        engines: Option<Box<[u32]>>,
        eager: bool,
    ) -> Self {
        let (workers, locals, or, miss) = scan_workers(workers);
        debug_assert!(
            names.as_ref().is_none_or(|ns| ns.len() == workers.len()),
            "rotation names must align with workers"
        );
        debug_assert!(
            engines.as_ref().is_none_or(|es| es.len() == workers.len()),
            "engine indices must align with workers"
        );
        let local = locals.then(|| {
            Box::new(cache::LocalReach::of(
                &workers,
                names.as_deref(),
                engines.as_deref(),
                eager,
            ))
        });
        let mut this = Self {
            workers,
            locals,
            dialed_whole: !miss & ALL_WIRE_BITS,
            or,
            names,
            engines,
            by_wire: Default::default(),
            local,
            #[cfg(test)]
            stats: Default::default(),
        };
        if !this.locals && !this.workers.is_empty() {
            this.by_wire = cache::WireSlices::new(eager, || this.shared_index());
        }
        this
    }

    #[inline]
    pub(crate) fn workers(&self) -> &[Reach] {
        &self.workers
    }

    #[inline]
    pub(crate) fn is_staged(&self) -> bool {
        self.local
            .as_ref()
            .map_or_else(|| self.by_wire.is_staged(), |l| l.is_staged())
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
        let (places, _, digest, eng) = self.by_wire.get(wires, || self.shared_index());
        let undialed = (self.workers.len() - places.len()) as u64;
        if places.is_empty() {
            Projected::Emptied(WIRES, undialed)
        } else {
            Projected::Narrowed(places, undialed, digest, eng.map(EngineIndex::Single))
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/reach/tests.rs"]
mod tests;
