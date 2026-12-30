//! What one gateway may take of one worker list; a veto names its worker by the store's id, so over
//! records that carry an address's fingerprint none finds its worker.

use std::{
    cmp::Reverse,
    collections::hash_map::Entry,
    mem, ptr,
    sync::{Arc, Weak},
    time::Instant,
};

use rustc_hash::FxHashMap;

use super::wire::Checked;
use crate::{
    engine::view::{contains_sorted_u32, MaskDigest, ProjectedEngines, WireModes, WorkerId},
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
    /// Precomputed `RoundRobin::set_key` for `places` published with the reach snapshot.
    pub(crate) places_key: Option<u64>,
    /// Precomputed per-engine slot index for `places` on multi-rank pools.
    pub(crate) places_engines: Option<&'a ProjectedEngines>,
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
    TotalOnly,
    /// Multi-rank engine retry: prefer [`Joins`] caching on cached joins, else populate inline.
    ByEngine {
        place_engines: &'a [u32],
        by_engine: &'a mut FxHashMap<u32, MaskDigest>,
        slots_by_engine: Option<&'a mut FxHashMap<u32, Vec<u32>>>,
    },
}

#[derive(Debug, Default)]
pub(crate) struct GatewayPlaces {
    cached: Option<Arc<[u32]>>,
    cached_engines: Option<Arc<ProjectedEngines>>,
    stalled: Vec<u32>,
    held: Vec<u32>,
    undialed: u64,
}

type ProjectedSlice<'a> = (Option<&'a [u32]>, Option<u64>, Option<&'a ProjectedEngines>);

fn project_places<'a>(
    cached: &'a mut Option<Arc<[u32]>>,
    cached_engines: &'a mut Option<Arc<ProjectedEngines>>,
    undialed: &mut u64,
    reach: &'a ListReach,
    asking: Asking,
    need_meta: bool,
) -> Result<ProjectedSlice<'a>, Taken<'a>> {
    (*cached, *cached_engines, *undialed) = (None, None, 0);
    match reach.project_with_meta(
        asking.gateway,
        asking.wires,
        asking.subset,
        need_meta,
        cached,
        need_meta.then_some(cached_engines),
    ) {
        Projected::Unreached => Err(Taken::Unreached),
        Projected::Emptied(stage, n) => {
            *undialed = n;
            Err(Taken::Emptied(stage))
        }
        Projected::Whole => Ok((None, None, None)),
        Projected::Narrowed(places, n, key, engines) => {
            *undialed = n;
            Ok((Some(places), key, engines))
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
        self.taken_digest_with(reach, asking, vetoes, false, || track)
    }

    pub(crate) fn taken_digest_with<'a, 'b>(
        &'a mut self,
        reach: &'a ListReach,
        asking: Asking,
        vetoes: impl Iterator<Item = StandingVeto>,
        need_meta: bool,
        make_track: impl FnOnce() -> Option<StalledTrack<'b>>,
    ) -> (Taken<'a>, Option<StalledDigest>) {
        self.stalled.clear();
        self.held.clear();
        let (places, places_key, places_engines) = match project_places(
            &mut self.cached,
            &mut self.cached_engines,
            &mut self.undialed,
            reach,
            asking,
            need_meta,
        ) {
            Ok(projected) => projected,
            Err(early) => return (early, None),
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
                    slots_by_engine,
                    ..
                }) = &mut track
                {
                    if !by_engine.is_empty() {
                        by_engine.clear();
                    }
                    if let Some(slots) = slots_by_engine.as_deref_mut() {
                        if !slots.is_empty() {
                            slots.clear();
                        }
                    }
                }
            }
            if track.is_some() {
                let slot = match places {
                    Some(slice) => match slice.binary_search(&place) {
                        Ok(slot) => Some(slot as u32),
                        Err(_) => None,
                    },
                    None => Some(place),
                };
                if let Some(slot) = slot {
                    match &mut track {
                        None => {}
                        Some(StalledTrack::TotalOnly) => digest.add(slot),
                        Some(StalledTrack::ByEngine {
                            place_engines,
                            by_engine,
                            slots_by_engine,
                        }) => {
                            digest.add(slot);
                            if let Some(&engine) = place_engines.get(place as usize) {
                                by_engine.entry(engine).or_default().add(slot);
                                if let Some(slots) = slots_by_engine.as_deref_mut() {
                                    slots.entry(engine).or_default().push(slot);
                                }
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
            slots_by_engine: Some(slots),
            ..
        }) = &mut track
        {
            for vec in slots.values_mut() {
                vec.sort_unstable();
            }
        }
        // The vetoes come by worker id, the positions go by place.
        self.stalled.sort_unstable();
        self.held.sort_unstable();
        (
            Taken::Held(Held {
                places,
                places_key,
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
        self.taken_under_digest_with(joins, reach, asking, vetoes, list, now, false, || track)
    }

    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "adds lazy stalled digest tracking to the join lookup after reach projection"
    )]
    pub(crate) fn taken_under_digest_with<'a, 'b>(
        &'a mut self,
        joins: &mut Joins,
        reach: &'a ListReach,
        asking: Asking,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
        now: Instant,
        need_meta: bool,
        make_track: impl FnOnce() -> Option<StalledTrack<'b>>,
    ) -> (Taken<'a>, Option<StalledDigest>) {
        if vetoes.is_none() {
            return self.taken_digest_with(reach, asking, std::iter::empty(), need_meta, || None);
        }
        if list.ids.is_empty() {
            return self.taken_with_no_ids(reach, asking, need_meta);
        }
        self.remembered(
            joins, reach, asking, vetoes, list, now, need_meta, make_track,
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
        need_meta: bool,
    ) -> (Taken<'a>, Option<StalledDigest>) {
        self.taken_digest_with(reach, asking, std::iter::empty(), need_meta, || None)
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
        need_meta: bool,
        make_track: impl FnOnce() -> Option<StalledTrack<'b>>,
    ) -> (Taken<'a>, Option<StalledDigest>) {
        self.stalled.clear();
        self.held.clear();
        let (places, places_key, places_engines) = match project_places(
            &mut self.cached,
            &mut self.cached_engines,
            &mut self.undialed,
            reach,
            asking,
            need_meta,
        ) {
            Ok(projected) => projected,
            Err(early) => return (early, None),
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
        let use_cached_index =
            last_join.is_some() && matches!(track, Some(StalledTrack::ByEngine { .. }));
        if !use_cached_index {
            if let Some(StalledTrack::ByEngine {
                by_engine,
                slots_by_engine,
                ..
            }) = &mut track
            {
                if !by_engine.is_empty() {
                    by_engine.clear();
                }
                if let Some(slots) = slots_by_engine.as_deref_mut() {
                    if !slots.is_empty() {
                        slots.clear();
                    }
                }
            }
        }
        let mut digest = MaskDigest::EMPTY;
        for StandingVeto { place, held } in standing {
            self.stalled.push(place);
            if !use_cached_index && track.is_some() {
                let slot = match places {
                    Some(slice) => match slice.binary_search(&place) {
                        Ok(slot) => Some(slot as u32),
                        Err(_) => None,
                    },
                    None => Some(place),
                };
                if let Some(slot) = slot {
                    match &mut track {
                        None => {}
                        Some(StalledTrack::TotalOnly) => digest.add(slot),
                        Some(StalledTrack::ByEngine {
                            place_engines,
                            by_engine,
                            slots_by_engine,
                        }) => {
                            digest.add(slot);
                            if let Some(&engine) = place_engines.get(place as usize) {
                                by_engine.entry(engine).or_default().add(slot);
                                if let Some(slots) = slots_by_engine.as_deref_mut() {
                                    slots.entry(engine).or_default().push(slot);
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
                places_key,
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
    by_engine: FxHashMap<u32, MaskDigest>,
    // Sorted ascending slot indices per engine for O(log D) named-ordinal overlap queries.
    slots_by_engine: FxHashMap<u32, Vec<u32>>,
    // Sorted descending by `until` so expired entries pop from the tail.
    expiring: Vec<(Instant, u32, u32)>,
    last_now: Instant,
}

impl StalledIndex {
    fn build(kept: &Kept, place_engines: &[u32], places: Option<&[u32]>, now: Instant) -> Self {
        let mut total = MaskDigest::EMPTY;
        let mut by_engine: FxHashMap<u32, MaskDigest> = FxHashMap::default();
        let mut slots_by_engine: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut expiring = Vec::new();
        for (place, until) in kept.standing_with_end(now) {
            let slot = match places {
                Some(slice) => match slice.binary_search(&place) {
                    Ok(slot) => slot as u32,
                    Err(_) => continue,
                },
                None => place,
            };
            let engine = place_engines.get(place as usize).copied().unwrap_or(place);
            total.add(slot);
            by_engine.entry(engine).or_default().add(slot);
            slots_by_engine.entry(engine).or_default().push(slot);
            expiring.push((until, slot, engine));
        }
        expiring.sort_unstable_by_key(|a| Reverse(a.0));
        Self {
            total,
            by_engine,
            slots_by_engine,
            expiring,
            last_now: now,
        }
    }

    fn expire(&mut self, now: Instant) {
        while let Some(&(until, slot, engine)) = self.expiring.last() {
            if until > now {
                break;
            }
            self.expiring.pop();
            self.total.sub(slot);
            if let Entry::Occupied(mut entry) = self.by_engine.entry(engine) {
                entry.get_mut().sub(slot);
                if entry.get().is_empty() {
                    entry.remove();
                }
            }
            if let Entry::Occupied(mut entry) = self.slots_by_engine.entry(engine) {
                if let Ok(pos) = entry.get().binary_search(&slot) {
                    entry.get_mut().remove(pos);
                }
                if entry.get().is_empty() {
                    entry.remove();
                }
            }
        }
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

    fn ensure_stalled_index(
        &mut self,
        key: JoinRef,
        place_engines: &[u32],
        places: Option<&[u32]>,
        now: Instant,
    ) -> Option<&StalledIndex> {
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
            let built = StalledIndex::build(&join.kept, place_engines, places, now);
            indexes.insert(key.named, (key.run, key.of, built));
            Some(&indexes.get(&key.named)?.2)
        } else {
            let entry = &mut indexes.get_mut(&key.named)?.2;
            entry.expire(now);
            entry.last_now = now;
            Some(entry)
        }
    }

    /// Per-engine sorted active stalled slots in projection coordinates (or pool positions when
    /// `places` is `None`), built lazily once per cached join.
    #[cold]
    #[inline(never)]
    pub(crate) fn stalled_engine_slots(
        &mut self,
        key: JoinRef,
        place_engines: &[u32],
        places: Option<&[u32]>,
        now: Instant,
    ) -> Option<&FxHashMap<u32, Vec<u32>>> {
        self.ensure_stalled_index(key, place_engines, places, now)
            .map(|index| &index.slots_by_engine)
    }

    /// Digest of standing `stalled` rows admitted by `excluded_places`/`excluded_engines` in
    /// slot coordinates (`places` when narrowed, else pool positions), reading packed
    /// `place_engines` from the generation-scoped cached index once per join.
    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "takes join reference, engine map, optional projection slice, stalled/exclusion slices, and instant"
    )]
    pub(crate) fn stalled_digest_excluding(
        &mut self,
        key: JoinRef,
        place_engines: &[u32],
        places: Option<&[u32]>,
        stalled: &[u32],
        excluded_places: &[u32],
        excluded_engines: &[u32],
        now: Instant,
    ) -> Option<MaskDigest> {
        let index = self.ensure_stalled_index(key, place_engines, places, now)?;
        let mut digest = index.total;
        for &engine in excluded_engines {
            if let Some(&part) = index.by_engine.get(&engine) {
                digest.sub_digest(part);
            }
        }
        if !digest.is_empty() {
            for &place in excluded_places {
                let engine = place_engines.get(place as usize).copied().unwrap_or(place);
                if !contains_sorted_u32(excluded_engines, engine)
                    && stalled.binary_search(&place).is_ok()
                {
                    let slot = match places {
                        Some(slice) => match slice.binary_search(&place) {
                            Ok(slot) => slot as u32,
                            Err(_) => continue,
                        },
                        None => place,
                    };
                    digest.sub(slot);
                }
            }
        }
        Some(digest)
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
