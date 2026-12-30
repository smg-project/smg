//! What one gateway may take of one worker list; a veto names its worker by the store's id, so over
//! records that carry an address's fingerprint none finds its worker.

#[cfg(test)]
use std::cell::Cell;
use std::{
    cmp::{Ordering, Reverse},
    collections::hash_map::Entry,
    mem, ptr,
    sync::{Arc, Weak},
    time::Instant,
};

#[cfg(test)]
thread_local! {
    pub(crate) static INLINE_VETO_DIGEST_CALLS: Cell<u32> = const { Cell::new(0) };
}

use rustc_hash::FxHashMap;

use super::wire::Checked;
use crate::{
    engine::{
        framework::count_hard_candidate_read,
        view::{contains_sorted_u32, Candidate, EngineIndex, MaskDigest, WireModes, WorkerId},
    },
    service::protocol::frame_ranges::VETOES_MAX,
    store::{
        snapshot::{GatewayVetoes, Kept, PinnedRun, StandingVeto},
        GatewayId,
    },
    worker_host::{
        reach::{stride_pick, ListReach, Projected, WIRE_SETS},
        Members,
    },
};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Asking {
    pub(crate) gateway: GatewayId,
    /// `None` where the gateway states no wires.
    pub(crate) wires: Option<WireModes>,
    pub(crate) subset: Option<u32>,
}

impl Asking {
    pub(crate) fn of(gateway: GatewayId, frame: &Checked) -> Self {
        Self {
            gateway,
            wires: frame.wires(),
            subset: frame.subset(),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Taken<'a> {
    Held(Held<'a>),
    Emptied(&'static str),
    Unreached,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Held<'a> {
    /// `None` for every place.
    pub(crate) places: Option<&'a [u32]>,
    /// Precomputed worker-name digest for `places` published with the reach snapshot.
    pub(crate) places_digest: Option<MaskDigest>,
    /// Composable per-engine index for `places` on multi-rank pools.
    pub(crate) places_engines: Option<EngineIndex<'a>>,
    pub(crate) stalled: &'a [u32],
    pub(crate) held: &'a [u32],
}

/// Handle referencing a cached entry in [`Joins`] for the current run and member generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JoinRef {
    named: Named,
    run: usize,
    of: usize,
}

/// Optional stalled-mask digest output from gateway projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StalledDigest {
    /// Total standing stalled digest computed inline (with `by_engine` filled when requested).
    Inline(MaskDigest),
    /// Cached join entry whose per-engine digest index is built lazily inside [`Joins`].
    Cached(JoinRef),
}

/// Controls whether gateway veto projection accumulates a stalled-mask digest inline or delegates
/// multi-rank per-engine tracking to a cached join index.
pub(crate) enum StalledTrack<'a> {
    /// Accumulate only the total stalled digest (single-rank or exact-rank-only retries).
    TotalOnly { fixed: &'a [Candidate] },
    /// Multi-rank engine retry: prefer [`Joins`] caching on cached joins, else populate inline.
    ByEngine {
        fixed: &'a [Candidate],
        place_engines: &'a [u32],
        by_engine: &'a mut FxHashMap<u32, MaskDigest>,
        places_by_engine: Option<&'a mut FxHashMap<u32, Vec<u32>>>,
    },
}

/// Lookup over active stalled pool positions per engine for O(log K) named-ordinal overlap queries.
#[derive(Clone, Copy, Debug)]
pub(crate) enum StalledEngineLookup<'a> {
    Tree(&'a FxHashMap<u32, PlaceSet>),
    Sorted(&'a FxHashMap<u32, Vec<u32>>),
}

impl StalledEngineLookup<'_> {
    #[inline]
    pub(crate) fn count_le(self, engine: u32, max_place: u32) -> usize {
        match self {
            Self::Tree(map) => map.get(&engine).map_or(0, |set| set.count_le(max_place)),
            Self::Sorted(map) => map
                .get(&engine)
                .map_or(0, |places| places.partition_point(|&p| p <= max_place)),
        }
    }
}

#[derive(Debug)]
struct PlaceNode {
    key: u32,
    height: u8,
    size: u32,
    left: Option<Box<PlaceNode>>,
    right: Option<Box<PlaceNode>>,
}

impl PlaceNode {
    #[inline]
    fn height(node: Option<&Self>) -> u8 {
        node.map_or(0, |n| n.height)
    }

    #[inline]
    fn size(node: Option<&Self>) -> u32 {
        node.map_or(0, |n| n.size)
    }

    #[inline]
    fn update(&mut self) {
        self.height =
            1 + Self::height(self.left.as_deref()).max(Self::height(self.right.as_deref()));
        self.size = 1 + Self::size(self.left.as_deref()) + Self::size(self.right.as_deref());
    }

    #[inline]
    fn balance(&self) -> i16 {
        i16::from(Self::height(self.left.as_deref()))
            - i16::from(Self::height(self.right.as_deref()))
    }

    fn rotate_left(mut x: Box<Self>) -> Box<Self> {
        let Some(mut y) = x.right.take() else {
            return x;
        };
        x.right = y.left.take();
        x.update();
        y.left = Some(x);
        y.update();
        y
    }

    fn rotate_right(mut y: Box<Self>) -> Box<Self> {
        let Some(mut x) = y.left.take() else {
            return y;
        };
        y.left = x.right.take();
        y.update();
        x.right = Some(y);
        x.update();
        x
    }

    fn rebalance(mut n: Box<Self>) -> Box<Self> {
        n.update();
        let bf = n.balance();
        if bf > 1 {
            if n.left.as_deref().is_some_and(|l| l.balance() < 0) {
                n.left = n.left.take().map(Self::rotate_left);
            }
            return Self::rotate_right(n);
        }
        if bf < -1 {
            if n.right.as_deref().is_some_and(|r| r.balance() > 0) {
                n.right = n.right.take().map(Self::rotate_right);
            }
            return Self::rotate_left(n);
        }
        n
    }

    fn insert(node: Option<Box<Self>>, key: u32) -> Box<Self> {
        let Some(mut n) = node else {
            return Box::new(Self {
                key,
                height: 1,
                size: 1,
                left: None,
                right: None,
            });
        };
        match key.cmp(&n.key) {
            Ordering::Less => {
                n.left = Some(Self::insert(n.left.take(), key));
                Self::rebalance(n)
            }
            Ordering::Greater => {
                n.right = Some(Self::insert(n.right.take(), key));
                Self::rebalance(n)
            }
            Ordering::Equal => n,
        }
    }

    fn take_min(mut n: Box<Self>) -> (u32, Option<Box<Self>>) {
        match n.left.take() {
            Some(left) => {
                let (min_key, next_left) = Self::take_min(left);
                n.left = next_left;
                (min_key, Some(Self::rebalance(n)))
            }
            None => (n.key, n.right.take()),
        }
    }

    fn remove(node: Option<Box<Self>>, key: u32) -> Option<Box<Self>> {
        let mut n = node?;
        match key.cmp(&n.key) {
            Ordering::Less => {
                n.left = Self::remove(n.left.take(), key);
                Some(Self::rebalance(n))
            }
            Ordering::Greater => {
                n.right = Self::remove(n.right.take(), key);
                Some(Self::rebalance(n))
            }
            Ordering::Equal => match (n.left.take(), n.right.take()) {
                (None, right) => right,
                (left, None) => left,
                (left, Some(right)) => {
                    let (min_key, next_right) = Self::take_min(right);
                    n.key = min_key;
                    n.left = left;
                    n.right = next_right;
                    Some(Self::rebalance(n))
                }
            },
        }
    }
}

/// Order-statistic AVL set of pool positions with worst-case O(log K) insert, remove, and rank.
#[derive(Debug, Default)]
pub(crate) struct PlaceSet {
    root: Option<Box<PlaceNode>>,
}

impl PlaceSet {
    pub(crate) fn insert(&mut self, key: u32) {
        self.root = Some(PlaceNode::insert(self.root.take(), key));
    }

    pub(crate) fn remove(&mut self, key: u32) {
        self.root = PlaceNode::remove(self.root.take(), key);
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.root.is_none()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        PlaceNode::size(self.root.as_deref()) as usize
    }

    #[inline]
    pub(crate) fn count_le(&self, max_place: u32) -> usize {
        let mut cur = self.root.as_deref();
        let mut count = 0usize;
        while let Some(node) = cur {
            if max_place < node.key {
                cur = node.left.as_deref();
            } else {
                count += 1 + PlaceNode::size(node.left.as_deref()) as usize;
                if max_place == node.key {
                    break;
                }
                cur = node.right.as_deref();
            }
        }
        count
    }
}

#[derive(Debug, Default)]
pub(crate) struct GatewayPlaces {
    cached: Option<Arc<[u32]>>,
    stalled: Vec<u32>,
    held: Vec<u32>,
    undialed: u64,
}

type ProjectedSlice<'a> = (
    Option<&'a [u32]>,
    Option<MaskDigest>,
    Option<EngineIndex<'a>>,
);

fn project_places<'a>(
    cached: &'a mut Option<Arc<[u32]>>,
    undialed: &mut u64,
    reach: &'a ListReach,
    asking: Asking,
) -> Result<ProjectedSlice<'a>, Option<&'static str>> {
    (*cached, *undialed) = (None, 0);
    match reach.project(asking.gateway, asking.wires, asking.subset, cached) {
        Projected::Unreached => Err(None),
        Projected::Emptied(stage, n) => {
            *undialed = n;
            Err(Some(stage))
        }
        Projected::Whole => Ok((None, None, None)),
        Projected::Narrowed(places, n, digest, engines) => {
            *undialed = n;
            Ok((Some(places), digest, engines))
        }
    }
}

impl GatewayPlaces {
    #[cfg(test)]
    pub(crate) fn taken<'a>(
        &'a mut self,
        reach: &'a ListReach,
        asking: Asking,
        vetoes: impl Iterator<Item = StandingVeto>,
    ) -> Taken<'a> {
        self.taken_digest(reach, asking, vetoes, None).0
    }

    #[cfg(test)]
    pub(crate) fn taken_digest<'a>(
        &'a mut self,
        reach: &'a ListReach,
        asking: Asking,
        vetoes: impl Iterator<Item = StandingVeto>,
        track: Option<StalledTrack<'_>>,
    ) -> (Taken<'a>, Option<StalledDigest>) {
        self.taken_digest_with(reach, asking, vetoes, || track)
    }

    pub(crate) fn taken_digest_with<'a, 'b>(
        &'a mut self,
        reach: &'a ListReach,
        asking: Asking,
        vetoes: impl Iterator<Item = StandingVeto>,
        make_track: impl FnOnce() -> Option<StalledTrack<'b>>,
    ) -> (Taken<'a>, Option<StalledDigest>) {
        self.stalled.clear();
        self.held.clear();
        let (places, places_digest, places_engines) =
            match project_places(&mut self.cached, &mut self.undialed, reach, asking) {
                Ok(projected) => projected,
                Err(early) => {
                    return (early.map_or(Taken::Unreached, Taken::Emptied), None);
                }
            };
        let narrowed = places.is_some();
        let mut make_track = Some(make_track);
        let mut track: Option<StalledTrack<'b>> = None;
        let mut digest = MaskDigest::EMPTY;
        vetoes.for_each(|StandingVeto { place, held }| {
            debug_assert!((place as usize) < reach.worker_count(), "of the list");
            if narrowed && !reach.takes(place, asking.gateway, asking.wires) {
                return;
            }
            self.stalled.push(place);
            if let Some(build) = make_track.take() {
                track = build();
                if let Some(StalledTrack::ByEngine {
                    by_engine,
                    places_by_engine,
                    ..
                }) = &mut track
                {
                    if !by_engine.is_empty() {
                        by_engine.clear();
                    }
                    if let Some(map) = places_by_engine.as_deref_mut() {
                        if !map.is_empty() {
                            map.clear();
                        }
                    }
                }
            }
            match &mut track {
                None => {}
                Some(StalledTrack::TotalOnly { fixed }) => {
                    if let Some(row) = fixed.get(place as usize) {
                        digest.add_row(row);
                    }
                }
                Some(StalledTrack::ByEngine {
                    fixed,
                    place_engines,
                    by_engine,
                    places_by_engine,
                }) => {
                    if let Some(row) = fixed.get(place as usize) {
                        let key = MaskDigest::row_key(row);
                        digest.add_key(key);
                        if let Some(&engine) = place_engines.get(place as usize) {
                            by_engine.entry(engine).or_default().add_key(key);
                            if let Some(map) = places_by_engine.as_deref_mut() {
                                map.entry(engine).or_default().push(place);
                            }
                        }
                    }
                }
            }
            if held {
                self.held.push(place);
            }
        });
        if let Some(StalledTrack::ByEngine {
            places_by_engine: Some(map),
            ..
        }) = &mut track
        {
            for vec in map.values_mut() {
                vec.sort_unstable();
            }
        }
        // The vetoes come by worker id, the positions go by place.
        self.stalled.sort_unstable();
        self.held.sort_unstable();
        (
            Taken::Held(Held {
                places,
                places_digest,
                places_engines,
                stalled: &self.stalled,
                held: &self.held,
            }),
            track.is_some().then_some(StalledDigest::Inline(digest)),
        )
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn taken_under<'a>(
        &'a mut self,
        joins: &mut Joins,
        reach: &'a ListReach,
        asking: Asking,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
        now: Instant,
    ) -> Taken<'a> {
        self.taken_under_digest(joins, reach, asking, vetoes, list, now, None)
            .0
    }

    #[cfg(test)]
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "adds optional order-independent stalled digest tracking to the join lookup"
    )]
    pub(crate) fn taken_under_digest<'a>(
        &'a mut self,
        joins: &mut Joins,
        reach: &'a ListReach,
        asking: Asking,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
        now: Instant,
        track: Option<StalledTrack<'_>>,
    ) -> (Taken<'a>, Option<StalledDigest>) {
        self.taken_under_digest_with(joins, reach, asking, vetoes, list, now, None, || track)
    }

    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "adds lazy stalled digest tracking and projection-scoped rank alignment to the join lookup"
    )]
    pub(crate) fn taken_under_digest_with<'a, 'b>(
        &'a mut self,
        joins: &mut Joins,
        reach: &'a ListReach,
        asking: Asking,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
        now: Instant,
        rank_mismatch: Option<WorkerId>,
        make_track: impl FnOnce() -> Option<StalledTrack<'b>>,
    ) -> (Taken<'a>, Option<StalledDigest>) {
        if vetoes.is_none() {
            return self.taken_digest_with(reach, asking, std::iter::empty(), || None);
        }
        if list.ids.is_empty() {
            return self.taken_with_no_ids(reach, asking);
        }
        self.remembered(
            joins,
            reach,
            asking,
            vetoes,
            list,
            now,
            rank_mismatch,
            make_track,
        )
    }

    /// Empty ids all read one address, which names no join: two lists would share a name and each
    /// ask would make its join again.
    #[cold]
    #[inline(never)]
    fn taken_with_no_ids<'a>(
        &'a mut self,
        reach: &'a ListReach,
        asking: Asking,
    ) -> (Taken<'a>, Option<StalledDigest>) {
        self.taken_digest_with(reach, asking, std::iter::empty(), || None)
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors `taken_under_digest_with` while keeping the cached join path out of line"
    )]
    fn remembered<'a, 'b>(
        &'a mut self,
        joins: &mut Joins,
        reach: &'a ListReach,
        asking: Asking,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
        now: Instant,
        rank_mismatch: Option<WorkerId>,
        make_track: impl FnOnce() -> Option<StalledTrack<'b>>,
    ) -> (Taken<'a>, Option<StalledDigest>) {
        self.stalled.clear();
        self.held.clear();
        let (places, places_digest, places_engines) =
            match project_places(&mut self.cached, &mut self.undialed, reach, asking) {
                Ok(projected) => projected,
                Err(early) => {
                    return (early.map_or(Taken::Unreached, Taken::Emptied), None);
                }
            };
        let narrowed = places.is_some();
        let tag = usize::from(narrowed) * asking.wires.map_or(0, |w| usize::from(w.bits()));
        debug_assert_eq!(list.ids.as_ptr().addr() & (usize::from(WIRE_SETS) - 1), 0);
        debug_assert!(!narrowed || asking.wires != Some(WireModes::NONE));
        let made;
        let named = (asking.gateway, list.ids.as_ptr().addr() | tag);
        let mut last_join = None;
        let kept = match joins.held(asking.gateway, tag, places, vetoes, list) {
            Some(kept) => {
                last_join = Some(JoinRef {
                    named,
                    run: vetoes.address(),
                    of: Arc::as_ptr(list.of).addr(),
                });
                kept
            }
            None => match joins.keep(asking.gateway, tag, vetoes, list, |p| {
                !narrowed || reach.takes(p, asking.gateway, asking.wires)
            }) {
                Ok(kept) => {
                    last_join = Some(JoinRef {
                        named,
                        run: vetoes.address(),
                        of: Arc::as_ptr(list.of).addr(),
                    });
                    kept
                }
                Err(kept) => {
                    made = kept;
                    &made
                }
            },
        };
        let mut standing = kept.standing(now).peekable();
        let mut track = if standing.peek().is_some() {
            make_track()
        } else {
            None
        };
        let trust_totals = match rank_mismatch {
            None => true,
            Some(WorkerId(0)) => false,
            Some(resized) => match list.ids.binary_search_by_key(&resized, |&(id, _)| id) {
                Err(_) => true,
                Ok(idx) => {
                    let place = list.ids[idx].1;
                    places.is_some_and(|p| p.binary_search(&place).is_err())
                }
            },
        };
        let use_cached_index = trust_totals && last_join.is_some() && track.is_some();
        let use_kept_total = trust_totals
            && !use_cached_index
            && matches!(track, Some(StalledTrack::TotalOnly { .. }));
        if !use_cached_index && !use_kept_total {
            #[cfg(test)]
            if track.is_some() {
                INLINE_VETO_DIGEST_CALLS.with(|n| n.set(n.get().saturating_add(1)));
            }
            if let Some(StalledTrack::ByEngine {
                by_engine,
                places_by_engine,
                ..
            }) = &mut track
            {
                if !by_engine.is_empty() {
                    by_engine.clear();
                }
                if let Some(map) = places_by_engine.as_deref_mut() {
                    if !map.is_empty() {
                        map.clear();
                    }
                }
            }
        }
        let mut digest = if use_kept_total {
            kept.total_digest_at(now)
        } else {
            MaskDigest::EMPTY
        };
        for StandingVeto { place, held } in standing {
            self.stalled.push(place);
            if !use_cached_index && !use_kept_total {
                match &mut track {
                    None => {}
                    Some(StalledTrack::TotalOnly { fixed }) => {
                        if let Some(row) = fixed.get(place as usize) {
                            digest.add_row(row);
                        }
                    }
                    Some(StalledTrack::ByEngine {
                        fixed,
                        place_engines,
                        by_engine,
                        places_by_engine,
                    }) => {
                        if let Some(row) = fixed.get(place as usize) {
                            let key = MaskDigest::row_key(row);
                            digest.add_key(key);
                            if let Some(&engine) = place_engines.get(place as usize) {
                                by_engine.entry(engine).or_default().add_key(key);
                                if let Some(map) = places_by_engine.as_deref_mut() {
                                    map.entry(engine).or_default().push(place);
                                }
                            }
                        }
                    }
                }
            }
            if held {
                self.held.push(place);
            }
        }
        debug_assert!(self.stalled.is_sorted() && self.held.is_sorted());
        let out = if let (true, Some(join_ref)) = (use_cached_index, last_join) {
            Some(StalledDigest::Cached(join_ref))
        } else {
            track.is_some().then_some(StalledDigest::Inline(digest))
        };
        (
            Taken::Held(Held {
                places,
                places_digest,
                places_engines,
                stalled: &self.stalled,
                held: &self.held,
            }),
            out,
        )
    }

    pub(crate) fn undialed(&self) -> u64 {
        self.undialed
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Listed<'a> {
    pub(crate) of: &'a Arc<Members>,
    pub(crate) ids: &'a [(WorkerId, u32)],
}

const JOINS: usize = 4_096;

const VETOES: usize = 1 << 18;

const _: () = assert!(2 * VETOES_MAX <= VETOES);

const _: () = assert!(align_of::<(WorkerId, u32)>() >= WIRE_SETS as usize);

type Named = (GatewayId, usize);

/// A join is named by gateway and the address of the list's ids, which can recur; it is read only
/// under the same run and generation, whose addresses the table's hold of the run and the join's
/// weak hold keep from reuse.
type StalledIndexes = FxHashMap<Named, (usize, usize, StalledIndex)>;

#[derive(Debug, Default)]
pub(crate) struct Joins {
    joins: FxHashMap<Named, Join>,
    names: Vec<Named>,
    runs: FxHashMap<usize, Hold>,
    // Kept outside `Join` so `(Named, Join)` stays within its 48-byte memory bound.
    stalled_indexes: Option<Box<StalledIndexes>>,
    let_go: u64,
    vetoes: usize,
    most: Most,
    #[cfg(test)]
    made: u64,
    #[cfg(test)]
    index_builds: u64,
}

#[derive(Clone, Copy, Debug)]
struct Most(usize, usize);

impl Default for Most {
    fn default() -> Self {
        Self(JOINS, VETOES)
    }
}

#[derive(Debug)]
struct Hold {
    run: PinnedRun,
    joins: u32,
}

#[derive(Debug)]
struct StalledIndex {
    total: MaskDigest,
    // Built lazily when multi-rank engine exclusions need per-engine digest subtraction.
    by_engine: Option<FxHashMap<u32, MaskDigest>>,
    // Built lazily only for named-ordinal DP queries; digest-only retries leave it `None`.
    places_by_engine: Option<FxHashMap<u32, PlaceSet>>,
    // Sorted descending by `until` so expired entries pop from the tail in O(1) / O(log K).
    expiring: Vec<(Instant, u64, u32, u32)>,
    last_now: Instant,
}

impl StalledIndex {
    fn build(kept: &Kept, fixed: &[Candidate], place_engines: &[u32], now: Instant) -> Self {
        let mut total = MaskDigest::EMPTY;
        let mut expiring = Vec::new();
        for (place, until) in kept.standing_with_end(now) {
            let Some(row) = fixed.get(place as usize) else {
                continue;
            };
            let key = MaskDigest::row_key(row);
            let engine = place_engines.get(place as usize).copied().unwrap_or(place);
            total.add_key(key);
            expiring.push((until, key, place, engine));
        }
        expiring.sort_unstable_by_key(|a| Reverse(a.0));
        Self {
            total,
            by_engine: None,
            places_by_engine: None,
            expiring,
            last_now: now,
        }
    }

    fn expire(&mut self, now: Instant) {
        while let Some(&(until, key, place, engine)) = self.expiring.last() {
            if until > now {
                break;
            }
            self.expiring.pop();
            self.total.sub_key(key);
            if let Some(by_engine) = &mut self.by_engine {
                if let Entry::Occupied(mut entry) = by_engine.entry(engine) {
                    entry.get_mut().sub_key(key);
                    if entry.get().is_empty() {
                        entry.remove();
                    }
                }
            }
            if let Some(places_by_engine) = &mut self.places_by_engine {
                if let Entry::Occupied(mut entry) = places_by_engine.entry(engine) {
                    entry.get_mut().remove(place);
                    if entry.get().is_empty() {
                        entry.remove();
                    }
                }
            }
        }
    }

    fn ensure_by_engine(&mut self) -> &FxHashMap<u32, MaskDigest> {
        self.by_engine.get_or_insert_with(|| {
            let mut map: FxHashMap<u32, MaskDigest> = FxHashMap::default();
            for &(_, key, _, engine) in &self.expiring {
                map.entry(engine).or_default().add_key(key);
            }
            map
        })
    }

    fn ensure_places_by_engine(&mut self) -> &FxHashMap<u32, PlaceSet> {
        self.places_by_engine.get_or_insert_with(|| {
            let mut map: FxHashMap<u32, PlaceSet> = FxHashMap::default();
            for &(_, _, place, engine) in &self.expiring {
                map.entry(engine).or_default().insert(place);
            }
            map
        })
    }
}

#[derive(Debug)]
struct Join {
    run: usize,
    of: Weak<Members>,
    kept: Kept,
}

impl Joins {
    fn held(
        &self,
        gateway: GatewayId,
        tag: usize,
        places: Option<&[u32]>,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
    ) -> Option<&Kept> {
        let join = self.joins.get(&(gateway, list.ids.as_ptr().addr() | tag))?;
        let held = join.run == vetoes.address() && ptr::eq(join.of.as_ptr(), Arc::as_ptr(list.of));
        debug_assert!(
            !held
                || join.kept
                    == vetoes.kept_among(list.ids, |p| {
                        places.is_none_or(|places| places.binary_search(&p).is_ok())
                    }),
            "a held join equals one made now"
        );
        held.then_some(&join.kept)
    }

    /// `Err` with the join where the table has no room for it behind one eviction: it is answered
    /// and not kept.
    #[cold]
    #[inline(never)]
    fn keep(
        &mut self,
        gateway: GatewayId,
        tag: usize,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
        takes: impl Fn(u32) -> bool,
    ) -> Result<&Kept, Kept> {
        #[cfg(test)]
        {
            self.made += 1;
        }
        let named = (gateway, list.ids.as_ptr().addr() | tag);
        let made = vetoes.kept_among(list.ids, takes);
        if self.short_of(named, vetoes, &made) {
            self.evict();
            if self.short_of(named, vetoes, &made) {
                return Err(made);
            }
        }
        let run = vetoes.address();
        match self.runs.entry(run) {
            Entry::Occupied(mut hold) => hold.get_mut().joins += 1,
            Entry::Vacant(free) => {
                let Some(run) = vetoes.pinned() else {
                    return Err(made);
                };
                self.vetoes += run.len();
                free.insert(Hold { run, joins: 1 });
            }
        }
        let join = Join {
            run,
            of: Arc::downgrade(list.of),
            kept: made,
        };
        self.vetoes += join.kept.len();
        Ok(match self.joins.entry(named) {
            Entry::Occupied(mut was) => {
                let gone = mem::replace(was.get_mut(), join);
                Self::left(&mut self.runs, &mut self.vetoes, &gone);
                if let Some(indexes) = &mut self.stalled_indexes {
                    indexes.remove(&named);
                }
                &was.into_mut().kept
            }
            Entry::Vacant(free) => {
                self.names.push(named);
                &free.insert(join).kept
            }
        })
    }

    fn left(runs: &mut FxHashMap<usize, Hold>, vetoes: &mut usize, join: &Join) {
        *vetoes -= join.kept.len();
        if let Entry::Occupied(mut hold) = runs.entry(join.run) {
            hold.get_mut().joins -= 1;
            if hold.get().joins == 0 {
                *vetoes -= hold.remove().run.len();
            }
        }
    }

    fn short_of(&self, named: Named, vetoes: GatewayVetoes<'_>, made: &Kept) -> bool {
        let Most(joins, most) = self.most;
        if self.joins.len() < joins && self.vetoes + vetoes.len() + made.len() <= most {
            return false;
        }
        let run = vetoes.address();
        let comes = self.runs.get(&run).map_or(vetoes.len(), |_| 0);
        let was = self.joins.get(&named);
        let goes = was.map_or(0, |was| {
            let hold = self.runs.get(&was.run);
            let last = hold.filter(|hold| hold.joins == 1 && was.run != run);
            was.kept.len() + last.map_or(0, |hold| hold.run.len())
        });
        (was.is_none() && self.joins.len() >= joins)
            || self.vetoes + comes + made.len() > most + goes
    }

    fn ensure_stalled_index_mut(
        &mut self,
        key: JoinRef,
        fixed: &[Candidate],
        place_engines: &[u32],
        now: Instant,
    ) -> Option<&mut StalledIndex> {
        let join = self.joins.get(&key.named)?;
        if join.run != key.run || join.of.as_ptr().addr() != key.of {
            return None;
        }
        let indexes = self.stalled_indexes.get_or_insert_with(Box::default);
        let rebuild = indexes.get(&key.named).is_none_or(|(run, of, index)| {
            *run != key.run || *of != key.of || now < index.last_now
        });
        if rebuild {
            #[cfg(test)]
            {
                self.index_builds += 1;
            }
            let built = StalledIndex::build(&join.kept, fixed, place_engines, now);
            indexes.insert(key.named, (key.run, key.of, built));
            Some(&mut indexes.get_mut(&key.named)?.2)
        } else {
            let entry = &mut indexes.get_mut(&key.named)?.2;
            entry.expire(now);
            entry.last_now = now;
            Some(entry)
        }
    }

    /// Per-engine order-statistic active stalled pool positions, populated lazily only for named
    /// DP retries so digest-only round-robin retries never allocate or update position trees.
    #[cold]
    #[inline(never)]
    pub(crate) fn stalled_engine_places(
        &mut self,
        key: JoinRef,
        fixed: &[Candidate],
        place_engines: &[u32],
        now: Instant,
    ) -> Option<&FxHashMap<u32, PlaceSet>> {
        self.ensure_stalled_index_mut(key, fixed, place_engines, now)
            .map(StalledIndex::ensure_places_by_engine)
    }

    /// Digest of standing `stalled` rows admitted by `excluded_places`/`excluded_engines` in
    /// worker-name coordinates, reading the cached digest index without building position trees.
    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "takes join reference, fixed candidates, engine map, stalled/exclusion slices, and instant"
    )]
    pub(crate) fn stalled_digest_excluding(
        &mut self,
        key: JoinRef,
        fixed: &[Candidate],
        place_engines: &[u32],
        stalled: &[u32],
        excluded_places: &[u32],
        excluded_engines: &[u32],
        now: Instant,
    ) -> Option<MaskDigest> {
        let single_rank = place_engines.is_empty();
        // Exact-rank-only and single-rank retries read the expiry-ordered total digest published
        // with the gateway's veto run in O(log V) without building or sorting a `StalledIndex`.
        if excluded_engines.is_empty() || single_rank {
            let join = self.joins.get(&key.named)?;
            if join.run != key.run || join.of.as_ptr().addr() != key.of {
                return None;
            }
            let mut digest = join.kept.total_digest_at(now);
            if single_rank {
                for &engine in excluded_engines {
                    if stalled.binary_search(&engine).is_ok() {
                        if let Some(row) = fixed.get(engine as usize) {
                            count_hard_candidate_read();
                            digest.sub_row(row);
                        }
                    }
                }
            }
            if !digest.is_empty() {
                for &place in excluded_places {
                    let engine = place_engines.get(place as usize).copied().unwrap_or(place);
                    if !contains_sorted_u32(excluded_engines, engine)
                        && stalled.binary_search(&place).is_ok()
                    {
                        if let Some(row) = fixed.get(place as usize) {
                            count_hard_candidate_read();
                            digest.sub_row(row);
                        }
                    }
                }
            }
            return Some(digest);
        }
        let index = self.ensure_stalled_index_mut(key, fixed, place_engines, now)?;
        let mut digest = index.total;
        let by_engine = index.ensure_by_engine();
        for &engine in excluded_engines {
            if let Some(&part) = by_engine.get(&engine) {
                digest.sub_digest(part);
            }
        }
        if !digest.is_empty() {
            for &place in excluded_places {
                let engine = place_engines.get(place as usize).copied().unwrap_or(place);
                if !contains_sorted_u32(excluded_engines, engine)
                    && stalled.binary_search(&place).is_ok()
                {
                    if let Some(row) = fixed.get(place as usize) {
                        count_hard_candidate_read();
                        digest.sub_row(row);
                    }
                }
            }
        }
        Some(digest)
    }

    #[cfg(test)]
    pub(crate) fn has_by_engine_index(&self, key: JoinRef) -> bool {
        self.stalled_indexes
            .as_deref()
            .and_then(|map| map.get(&key.named))
            .is_some_and(|(_, _, idx)| idx.by_engine.is_some())
    }

    #[cfg(test)]
    pub(crate) fn has_places_index(&self, key: JoinRef) -> bool {
        self.stalled_indexes
            .as_deref()
            .and_then(|map| map.get(&key.named))
            .is_some_and(|(_, _, idx)| idx.places_by_engine.is_some())
    }

    #[cfg(test)]
    pub(crate) fn has_built_partial_totals(&self, key: JoinRef) -> bool {
        self.joins
            .get(&key.named)
            .is_some_and(|join| join.kept.has_built_partial_totals())
    }

    fn evict(&mut self) {
        if self.names.is_empty() {
            return;
        }
        let at = stride_pick(&mut self.let_go, self.names.len());
        let named = self.names.swap_remove(at);
        if let Some(join) = self.joins.remove(&named) {
            Self::left(&mut self.runs, &mut self.vetoes, &join);
            if let Some(indexes) = &mut self.stalled_indexes {
                indexes.remove(&named);
            }
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/gateway_places/tests.rs"]
mod tests;
