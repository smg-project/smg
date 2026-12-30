//! The store's published world for one membership: never changed once published, so read through no
//! lock, and it names workers by id alone.

#[cfg(feature = "controller")]
use std::sync::OnceLock;
use std::{mem, sync::Arc, time::Instant};

use rustc_hash::FxHashMap;
#[cfg(feature = "controller")]
use rustc_hash::FxHashSet;
#[cfg(any(feature = "in-process", feature = "worker-host"))]
use smg_worker::UNKNOWN_MODEL_ID;
#[cfg(not(any(feature = "in-process", feature = "worker-host")))]
const UNKNOWN_MODEL_ID: &str = "unknown";

#[cfg(feature = "in-process")]
use crate::engine::in_process::Loaded;
#[cfg(feature = "controller")]
use crate::engine::view::MaskDigest;
use crate::{
    document::spec::AppliedSpec,
    engine::view::WorkerId,
    store::{applied::Applied, workers::WorkerFacts, GatewayId, StaleGeneration},
};

#[cfg(test)]
#[path = "../../tests/unit/store/snapshot/tests/mod.rs"]
mod tests;

pub(super) fn micros(origin: Instant, at: Instant) -> u64 {
    u64::try_from(at.saturating_duration_since(origin).as_micros()).unwrap_or(u64::MAX)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VetoEnds {
    until: Instant,
    hold: Option<Instant>,
}

impl VetoEnds {
    fn new(until: Instant, hold: Option<Instant>) -> Self {
        Self {
            until,
            hold: hold.map(|hold| hold.min(until)),
        }
    }

    fn held_at(self, now: Instant) -> bool {
        self.hold.is_some_and(|hold| hold > now)
    }

    #[inline]
    fn standing(self, place: u32, now: Instant) -> Option<StandingVeto> {
        (self.until > now).then(|| StandingVeto {
            place,
            held: self.held_at(now),
        })
    }
}

const _: () =
    assert!(size_of::<(WorkerId, VetoEnds)>() <= 40 && size_of::<(u32, VetoEnds)>() <= 40);

/// Expiry-ordered worker-name suffix digests published with a gateway's veto run outside the
/// decision path so exact-rank retries read standing totals in O(log V) without candidate scans.
#[cfg(feature = "controller")]
#[derive(Debug)]
pub(crate) struct ExpiryTotals {
    by_expiry: Box<[(Instant, u64)]>,
    suffix: Box<[MaskDigest]>,
}

#[cfg(feature = "controller")]
impl ExpiryTotals {
    fn build(vetoes: &[(WorkerId, VetoEnds)], keys: &[u64]) -> Arc<Self> {
        let len = vetoes.len();
        let mut by_expiry: Vec<(Instant, u64)> = vetoes
            .iter()
            .zip(keys.iter().copied())
            .map(|(&(_, ends), key)| (ends.until, key))
            .collect();
        by_expiry.sort_unstable_by_key(|&(until, _)| until);
        let mut suffix = vec![MaskDigest::EMPTY; len + 1];
        let mut acc = MaskDigest::EMPTY;
        for i in (0..len).rev() {
            acc.add_key(by_expiry[i].1);
            suffix[i] = acc;
        }
        Arc::new(Self {
            by_expiry: by_expiry.into_boxed_slice(),
            suffix: suffix.into_boxed_slice(),
        })
    }

    #[inline]
    fn digest_at(&self, now: Instant) -> MaskDigest {
        let idx = self.by_expiry.partition_point(|&(until, _)| until <= now);
        self.suffix.get(idx).copied().unwrap_or(MaskDigest::EMPTY)
    }
}

/// Never empty; shared by every world until that gateway's next write.
#[derive(Clone, Debug)]
struct GatewayRun {
    gateway: GatewayId,
    vetoes: Arc<[(WorkerId, VetoEnds)]>,
    #[cfg(feature = "controller")]
    keys: Arc<[u64]>,
    #[cfg(feature = "controller")]
    expiry: Arc<ExpiryTotals>,
}

#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "a controller's decision over worker lists reads its gateway's vetoes here"
    )
)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GatewayVetoes<'a> {
    run: Option<&'a GatewayRun>,
}

#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "a controller's decision over worker lists reads its gateway's vetoes here"
    )
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StandingVeto {
    pub(crate) place: u32,
    pub(crate) held: bool,
}

#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "a controller's decision over worker lists reads its gateway's vetoes here"
    )
)]
const SEARCHED: usize = 16;

#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "a controller's decision over worker lists reads its gateway's vetoes here"
    )
)]
impl<'a> GatewayVetoes<'a> {
    fn vetoes(self) -> &'a [(WorkerId, VetoEnds)] {
        self.run.map_or(&[], |run| &run.vetoes[..])
    }

    pub(crate) fn standing_among(
        self,
        listed: &'a [(WorkerId, u32)],
        now: Instant,
    ) -> StandingAmong<'a> {
        StandingAmong {
            vetoes: self.vetoes(),
            listed,
            now,
        }
    }
}

/// A published run is never written in place, so while held its allocation's address is not reused
/// and identifies the run ([`GatewayVetoes::address`]).
#[cfg(feature = "controller")]
#[derive(Debug)]
pub(crate) struct PinnedRun(Arc<[(WorkerId, VetoEnds)]>);

#[cfg(feature = "controller")]
impl PinnedRun {
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }
}

#[cfg(feature = "controller")]
#[derive(Debug)]
struct SubsetTotals {
    by_expiry: Box<[Instant]>,
    suffix: Box<[MaskDigest]>,
}

#[cfg(feature = "controller")]
impl SubsetTotals {
    fn build(entries: &[(u32, VetoEnds)], keys: &[u64]) -> Self {
        let len = entries.len();
        let mut ordered: Vec<(Instant, u64)> = entries
            .iter()
            .zip(keys.iter().copied())
            .map(|(&(_, ends), key)| (ends.until, key))
            .collect();
        ordered.sort_unstable_by_key(|&(until, _)| until);
        let mut suffix = vec![MaskDigest::EMPTY; len + 1];
        let mut acc = MaskDigest::EMPTY;
        for i in (0..len).rev() {
            acc.add_key(ordered[i].1);
            suffix[i] = acc;
        }
        let by_expiry: Box<[Instant]> = ordered.into_iter().map(|(until, _)| until).collect();
        Self {
            by_expiry,
            suffix: suffix.into_boxed_slice(),
        }
    }

    #[inline]
    fn digest_at(&self, now: Instant) -> MaskDigest {
        let idx = self.by_expiry.partition_point(|&until| until <= now);
        self.suffix.get(idx).copied().unwrap_or(MaskDigest::EMPTY)
    }
}

#[cfg(feature = "controller")]
#[derive(Debug)]
enum KeptTotals {
    Whole(Arc<ExpiryTotals>),
    // Built lazily on the first exact-rank retry so ordinary requests pay no expiry sort or scan.
    Partial {
        keys: Box<[u64]>,
        built: OnceLock<SubsetTotals>,
    },
}

#[cfg(feature = "controller")]
impl KeptTotals {
    fn empty() -> Self {
        Self::Partial {
            keys: Box::default(),
            built: OnceLock::new(),
        }
    }

    #[inline]
    fn digest_at(&self, entries: &[(u32, VetoEnds)], now: Instant) -> MaskDigest {
        if entries.is_empty() {
            return MaskDigest::EMPTY;
        }
        match self {
            Self::Whole(expiry) => expiry.digest_at(now),
            Self::Partial { keys, built } => built
                .get_or_init(|| SubsetTotals::build(entries, keys))
                .digest_at(now),
        }
    }
}

#[cfg(feature = "controller")]
#[derive(Debug)]
struct KeptInner {
    entries: Box<[(u32, VetoEnds)]>,
    totals: KeptTotals,
}

#[cfg(feature = "controller")]
#[derive(Debug)]
pub(crate) struct Kept(Box<KeptInner>);

#[cfg(feature = "controller")]
impl PartialEq for Kept {
    fn eq(&self, other: &Self) -> bool {
        self.0.entries == other.0.entries
    }
}

#[cfg(feature = "controller")]
impl Eq for Kept {}

#[cfg(feature = "controller")]
impl Kept {
    fn empty() -> Self {
        Self(Box::new(KeptInner {
            entries: Box::default(),
            totals: KeptTotals::empty(),
        }))
    }

    pub(crate) fn len(&self) -> usize {
        self.0.entries.len()
    }

    pub(crate) fn standing(&self, now: Instant) -> impl Iterator<Item = StandingVeto> + '_ {
        let kept = self.0.entries.iter();
        kept.filter_map(move |&(place, ends)| ends.standing(place, now))
    }

    pub(crate) fn standing_with_end(
        &self,
        now: Instant,
    ) -> impl Iterator<Item = (u32, Instant)> + '_ {
        self.0
            .entries
            .iter()
            .filter_map(move |&(place, ends)| (ends.until > now).then_some((place, ends.until)))
    }

    /// Standing worker-name digest at `now` in O(log V) without touching candidate records.
    #[inline]
    pub(crate) fn total_digest_at(&self, now: Instant) -> MaskDigest {
        self.0.totals.digest_at(&self.0.entries, now)
    }

    #[cfg(test)]
    pub(crate) fn has_built_partial_totals(&self) -> bool {
        matches!(
            &self.0.totals,
            KeptTotals::Partial { built, .. } if built.get().is_some()
        )
    }
}

#[cfg(feature = "controller")]
impl GatewayVetoes<'_> {
    pub(crate) fn is_none(self) -> bool {
        self.run.is_none()
    }

    pub(crate) fn len(self) -> usize {
        self.vetoes().len()
    }

    /// The address of this publication's run, 0 where the gateway holds no veto. It names the run
    /// while something holds it ([`PinnedRun`]); it reads one word and moves no count.
    pub(crate) fn address(self) -> usize {
        self.run.map_or(0, |run| Arc::as_ptr(&run.vetoes).addr())
    }

    pub(crate) fn pinned(self) -> Option<PinnedRun> {
        self.run.map(|run| PinnedRun(Arc::clone(&run.vetoes)))
    }

    /// Read at an instant it equals the subset of what `standing_among` hands that `takes` keeps,
    /// only while the run and the list's ids are the ones joined.
    pub(crate) fn kept_among(
        self,
        listed: &[(WorkerId, u32)],
        takes: impl Fn(u32) -> bool,
    ) -> Kept {
        let Some(run) = self.run else {
            return Kept::empty();
        };
        let mut kept: Vec<(u32, VetoEnds, u64)> = Vec::new();
        let handed = |idx: usize, ends: &VetoEnds, place: u32| {
            takes(place).then_some((place, *ends, run.keys[idx]))
        };
        let each = |(), veto| kept.push(veto);
        StandingAmong::joined_indexed(&run.vetoes, listed, handed, (), each);
        kept.sort_unstable_by_key(|&(place, _, _)| place);
        let totals = if kept.len() == run.vetoes.len() {
            KeptTotals::Whole(Arc::clone(&run.expiry))
        } else if kept.is_empty() {
            KeptTotals::empty()
        } else {
            let keys: Box<[u64]> = kept.iter().map(|&(_, _, key)| key).collect();
            KeptTotals::Partial {
                keys,
                built: OnceLock::new(),
            }
        };
        let entries: Box<[(u32, VetoEnds)]> = kept
            .into_iter()
            .map(|(place, ends, _)| (place, ends))
            .collect();
        Kept(Box::new(KeptInner { entries, totals }))
    }
}

#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "a controller's decision over worker lists reads its gateway's vetoes here"
    )
)]
#[derive(Debug)]
pub(crate) struct StandingAmong<'a> {
    vetoes: &'a [(WorkerId, VetoEnds)],
    listed: &'a [(WorkerId, u32)],
    now: Instant,
}

#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "a controller's decision over worker lists reads its gateway's vetoes here"
    )
)]
impl StandingAmong<'_> {
    fn place_of(listed: &[(WorkerId, u32)], veto: &(WorkerId, VetoEnds)) -> Option<u32> {
        let at = listed.binary_search_by_key(&veto.0, |&(id, _)| id).ok()?;
        Some(listed.get(at)?.1)
    }

    fn sought(&self, veto: &(WorkerId, VetoEnds)) -> Option<StandingVeto> {
        let place = Self::place_of(self.listed, veto)?;
        veto.1.standing(place, self.now)
    }

    /// Out of line, so a read of no veto pays one test and no call.
    #[inline(never)]
    fn joined_indexed<T, A>(
        vetoes: &[(WorkerId, VetoEnds)],
        listed: &[(WorkerId, u32)],
        handed: impl Fn(usize, &VetoEnds, u32) -> Option<T>,
        init: A,
        mut each: impl FnMut(A, T) -> A,
    ) -> A {
        if listed.len() >= SEARCHED.saturating_mul(vetoes.len()) {
            let sought = vetoes.iter().enumerate();
            let sought = sought
                .filter_map(|(idx, veto)| handed(idx, &veto.1, Self::place_of(listed, veto)?));
            return sought.fold(init, each);
        }
        let mut left = listed.iter();
        let Some(&(mut next, mut place)) = left.next() else {
            return init;
        };
        let mut read = init;
        for (idx, veto) in vetoes.iter().enumerate() {
            let id = veto.0;
            if id < next {
                continue;
            }
            if id > next {
                let Some(&found) = left.find(|&&(listed, _)| listed >= id) else {
                    break;
                };
                (next, place) = found;
                if id != next {
                    continue;
                }
            }
            if let Some(handed) = handed(idx, &veto.1, place) {
                read = each(read, handed);
            }
        }
        read
    }

    #[inline(always)]
    fn joined<T, A>(
        vetoes: &[(WorkerId, VetoEnds)],
        listed: &[(WorkerId, u32)],
        handed: impl Fn(&VetoEnds, u32) -> Option<T>,
        init: A,
        each: impl FnMut(A, T) -> A,
    ) -> A {
        Self::joined_indexed(
            vetoes,
            listed,
            |_, ends, place| handed(ends, place),
            init,
            each,
        )
    }
}

impl Iterator for StandingAmong<'_> {
    type Item = StandingVeto;

    fn next(&mut self) -> Option<StandingVeto> {
        let mut vetoes = self.vetoes.iter();
        let next = vetoes.find_map(|veto| self.sought(veto));
        self.vetoes = vetoes.as_slice();
        next
    }

    #[inline]
    fn fold<A, F: FnMut(A, StandingVeto) -> A>(self, init: A, each: F) -> A {
        if self.vetoes.is_empty() {
            return init;
        }
        let now = self.now;
        let standing = |ends: &VetoEnds, place| ends.standing(place, now);
        Self::joined(self.vetoes, self.listed, standing, init, each)
    }
}

const WALKED_RUNS: usize = 160;

const STRIDE: usize = 4;

fn run_of(runs: &[GatewayRun], gateway: GatewayId) -> Option<&GatewayRun> {
    if runs.len() > WALKED_RUNS {
        let at = runs
            .binary_search_by_key(&gateway, |run| run.gateway)
            .ok()?;
        return runs.get(at);
    }
    let (first, rest) = runs.split_first()?;
    if gateway <= first.gateway {
        return (gateway == first.gateway).then_some(first);
    }
    let (last, between) = rest.split_last()?;
    if gateway >= last.gateway {
        return (gateway == last.gateway).then_some(last);
    }
    let middle = between.get(between.len() / 2)?;
    let run = if gateway < middle.gateway {
        let mut from = 0;
        while between
            .get(from + STRIDE - 1)
            .is_some_and(|run| run.gateway < gateway)
        {
            from += STRIDE;
        }
        between
            .get(from..)?
            .iter()
            .find(|run| run.gateway >= gateway)
    } else {
        let mut to = between.len();
        while to >= STRIDE
            && between
                .get(to - STRIDE)
                .is_some_and(|run| run.gateway > gateway)
        {
            to -= STRIDE;
        }
        between
            .get(..to)?
            .iter()
            .rev()
            .find(|run| run.gateway <= gateway)
    };
    run.filter(|run| run.gateway == gateway)
}

#[derive(Clone, Debug)]
struct GatewayState {
    vetoes: Arc<[(WorkerId, VetoEnds)]>,
    #[cfg(feature = "controller")]
    keys: Arc<[u64]>,
    #[cfg(feature = "controller")]
    expiry: Arc<ExpiryTotals>,
}

impl GatewayState {
    fn from_parts(
        vetoes: Vec<(WorkerId, VetoEnds)>,
        #[cfg(feature = "controller")] keys: Vec<u64>,
    ) -> Self {
        #[cfg(feature = "controller")]
        let expiry = ExpiryTotals::build(&vetoes, &keys);
        Self {
            vetoes: vetoes.into(),
            #[cfg(feature = "controller")]
            keys: keys.into(),
            #[cfg(feature = "controller")]
            expiry,
        }
    }
}

#[derive(Debug, Default)]
struct Vetoes {
    by_gateway: FxHashMap<GatewayId, GatewayState>,
}

impl Vetoes {
    fn with(
        &self,
        gateway: GatewayId,
        id: WorkerId,
        dp_rank: u16,
        ends: Option<VetoEnds>,
    ) -> Option<Self> {
        #[cfg(not(feature = "controller"))]
        let _ = dp_rank;
        let existing = self.by_gateway.get(&gateway);
        let mut list: Vec<(WorkerId, VetoEnds)> = existing
            .map(|state| state.vetoes.to_vec())
            .unwrap_or_default();
        #[cfg(feature = "controller")]
        let mut keys: Vec<u64> = existing
            .map(|state| state.keys.to_vec())
            .unwrap_or_default();
        #[cfg(feature = "controller")]
        let key = MaskDigest::member_key(id, dp_rank);
        match (list.binary_search_by_key(&id, |&(worker, _)| worker), ends) {
            (Ok(at), Some(ends)) if list[at].1 == ends => {
                #[cfg(feature = "controller")]
                if keys[at] == key {
                    return None;
                } else {
                    keys[at] = key;
                }
                #[cfg(not(feature = "controller"))]
                return None;
            }
            (Ok(at), Some(ends)) => {
                list[at].1 = ends;
                #[cfg(feature = "controller")]
                {
                    keys[at] = key;
                }
            }
            (Ok(at), None) => {
                list.remove(at);
                #[cfg(feature = "controller")]
                {
                    keys.remove(at);
                }
            }
            (Err(at), Some(ends)) => {
                list.insert(at, (id, ends));
                #[cfg(feature = "controller")]
                {
                    keys.insert(at, key);
                }
            }
            (Err(_), None) => return None,
        }
        let mut by_gateway = self.by_gateway.clone();
        if list.is_empty() {
            by_gateway.remove(&gateway);
        } else {
            #[cfg(feature = "controller")]
            let state = GatewayState::from_parts(list, keys);
            #[cfg(not(feature = "controller"))]
            let state = GatewayState::from_parts(list);
            by_gateway.insert(gateway, state);
        }
        Some(Self { by_gateway })
    }

    fn without(&self, id: WorkerId, at: Instant) -> Option<Self> {
        let stays = |&(worker, ends): &(WorkerId, VetoEnds)| worker != id && ends.until > at;
        if self
            .by_gateway
            .values()
            .all(|state| state.vetoes.iter().all(stays))
        {
            return None;
        }
        let mut by_gateway = FxHashMap::default();
        for (gateway, state) in &self.by_gateway {
            if state.vetoes.iter().all(stays) {
                by_gateway.insert(*gateway, state.clone());
                continue;
            }
            #[cfg(feature = "controller")]
            let (kept, kept_keys) = {
                let mut kept = Vec::new();
                let mut kept_keys = Vec::new();
                for (idx, &entry) in state.vetoes.iter().enumerate() {
                    if stays(&entry) {
                        kept.push(entry);
                        kept_keys.push(state.keys[idx]);
                    }
                }
                (kept, kept_keys)
            };
            #[cfg(not(feature = "controller"))]
            let kept: Vec<(WorkerId, VetoEnds)> =
                state.vetoes.iter().copied().filter(stays).collect();
            if !kept.is_empty() {
                #[cfg(feature = "controller")]
                let next = GatewayState::from_parts(kept, kept_keys);
                #[cfg(not(feature = "controller"))]
                let next = GatewayState::from_parts(kept);
                by_gateway.insert(*gateway, next);
            }
        }
        Some(Self { by_gateway })
    }

    #[cfg(feature = "controller")]
    fn rekey(&self, id: WorkerId, dp_rank: u16) -> Option<Self> {
        let key = MaskDigest::member_key(id, dp_rank);
        let unchanged = |state: &GatewayState| {
            state
                .vetoes
                .binary_search_by_key(&id, |&(worker, _)| worker)
                .ok()
                .is_none_or(|at| state.keys[at] == key)
        };
        if self.by_gateway.values().all(unchanged) {
            return None;
        }
        let mut by_gateway = FxHashMap::default();
        for (gateway, state) in &self.by_gateway {
            let Ok(at) = state
                .vetoes
                .binary_search_by_key(&id, |&(worker, _)| worker)
            else {
                by_gateway.insert(*gateway, state.clone());
                continue;
            };
            if state.keys[at] == key {
                by_gateway.insert(*gateway, state.clone());
                continue;
            }
            let mut keys = state.keys.to_vec();
            keys[at] = key;
            let next = GatewayState::from_parts(state.vetoes.to_vec(), keys);
            by_gateway.insert(*gateway, next);
        }
        Some(Self { by_gateway })
    }

    fn of_members(&self, members: &[(WorkerId, u16)]) -> Option<Self> {
        fn kept_indices<'a>(
            list: &'a [(WorkerId, VetoEnds)],
            members: &'a [(WorkerId, u16)],
        ) -> impl Iterator<Item = (usize, u16)> + 'a {
            let mut at = 0;
            list.iter().enumerate().filter_map(move |(idx, &(id, _))| {
                at = seek(members, at, id, |&(member, _)| member);
                members
                    .get(at)
                    .filter(|&&(member, _)| member == id)
                    .map(|&(_, dp_rank)| (idx, dp_rank))
            })
        }
        let whole = |state: &GatewayState| {
            let mut count = 0;
            for (idx, dp_rank) in kept_indices(&state.vetoes, members) {
                #[cfg(feature = "controller")]
                if state.keys[idx] != MaskDigest::member_key(state.vetoes[idx].0, dp_rank) {
                    return false;
                }
                #[cfg(not(feature = "controller"))]
                let _ = (idx, dp_rank);
                count += 1;
            }
            count == state.vetoes.len()
        };
        if self.by_gateway.values().all(whole) {
            return None;
        }
        let mut by_gateway = FxHashMap::default();
        for (gateway, state) in &self.by_gateway {
            if whole(state) {
                by_gateway.insert(*gateway, state.clone());
                continue;
            }
            let mut kept = Vec::new();
            #[cfg(feature = "controller")]
            let mut kept_keys = Vec::new();
            for (idx, dp_rank) in kept_indices(&state.vetoes, members) {
                let entry = state.vetoes[idx];
                kept.push(entry);
                #[cfg(feature = "controller")]
                kept_keys.push(MaskDigest::member_key(entry.0, dp_rank));
                #[cfg(not(feature = "controller"))]
                let _ = (idx, dp_rank);
            }
            if !kept.is_empty() {
                #[cfg(feature = "controller")]
                let next = GatewayState::from_parts(kept, kept_keys);
                #[cfg(not(feature = "controller"))]
                let next = GatewayState::from_parts(kept);
                by_gateway.insert(*gateway, next);
            }
        }
        Some(Self { by_gateway })
    }
}

/// Everything the store publishes together, as one publication left it.
pub struct StoreSnapshot {
    origin: Instant,
    #[cfg(feature = "controller")]
    members: Arc<FxHashSet<WorkerId>>,
    vetoes: Arc<[GatewayRun]>,
    spec: Arc<Applied>,
    /// The served decider reads this with the world, before following the pointer to the
    /// generation.
    #[cfg(feature = "controller")]
    samples_decisions: bool,
    /// Advances on same-id `dp_rank` changes so deciders align `ExpiryTotals` with `Members`.
    #[cfg(feature = "controller")]
    rank_epoch: u64,
}

impl std::fmt::Debug for StoreSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoreSnapshot").finish_non_exhaustive()
    }
}

impl StoreSnapshot {
    /// A reader that saw a generation never sees a lower one; the engine is lent under a borrow of
    /// the world, never an owned world whose shared count a deciding thread would write.
    pub fn spec(&self) -> &AppliedSpec {
        &self.spec
    }

    pub(crate) fn applied(&self) -> &Applied {
        &self.spec
    }

    #[cfg(feature = "in-process")]
    #[cfg_attr(
        not(any(feature = "controller", test)),
        expect(dead_code, reason = "a controller's deciding thread asks it")
    )]
    pub(crate) fn front(&self) -> Loaded<'_, '_> {
        self.spec.front()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn samples_decisions(&self) -> bool {
        self.samples_decisions
    }

    #[cfg(feature = "controller")]
    pub(crate) fn rank_epoch(&self) -> u64 {
        self.rank_epoch
    }

    /// `at` in the store's clock: microseconds since the store's origin.
    pub fn micros(&self, at: Instant) -> u64 {
        micros(self.origin, at)
    }

    /// A worker this world does not list must be asked of the store
    /// ([`MemoryStore::lists`](crate::store::MemoryStore::lists)).
    #[cfg(feature = "controller")]
    pub(crate) fn lists(&self, id: WorkerId) -> bool {
        self.members.contains(&id)
    }

    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(
            dead_code,
            reason = "a controller's decision over worker lists reads its gateway's vetoes here"
        )
    )]
    pub(crate) fn gateway_vetoes(&self, gateway: GatewayId) -> GatewayVetoes<'_> {
        GatewayVetoes {
            run: run_of(&self.vetoes, gateway),
        }
    }
}

/// Moves the left model names out of `old`, which its writer must not read again.
pub(super) fn left_models(old: &mut WorkerFacts, new: &WorkerFacts) -> Vec<String> {
    let moved = old.role != new.role;
    let left = |model: &mut String| moved || !new.models.contains(model);
    if old.models.is_empty() {
        let old_m = old
            .labels
            .get("model_id")
            .map_or(UNKNOWN_MODEL_ID, String::as_str);
        let new_m = new
            .labels
            .get("model_id")
            .map_or(UNKNOWN_MODEL_ID, String::as_str);
        let same =
            new.models.iter().any(|m| m == old_m) || (new.models.is_empty() && new_m == old_m);
        return (!moved && same)
            .then(Vec::new)
            .unwrap_or_else(|| vec![old_m.to_owned()]);
    }
    old.models.extract_if(.., left).collect()
}

/// The store shows each world a write hands back under this same lock, so worlds reach the deciders
/// in the order they were made.
pub(super) struct Writer {
    origin: Instant,
    #[cfg(feature = "controller")]
    members: Arc<FxHashSet<WorkerId>>,
    /// Replaced worlds a reader still held ([`Self::replaced`]), so a decider's drop frees
    /// nothing; a publication frees each once no reader holds it.
    worlds: Vec<Arc<StoreSnapshot>>,
    publications: u64,
    vetoes: Arc<Vetoes>,
    runs: Arc<[GatewayRun]>,
    spec: Arc<Applied>,
    /// The generation before the standing one, kept one apply longer: the publication letting
    /// go of its last world frees no stage; the next apply does ([`Self::apply`]).
    retired: Option<Arc<Applied>>,
    #[cfg(feature = "controller")]
    rank_epoch: u64,
}

impl Writer {
    pub(super) fn new(origin: Instant) -> Self {
        Self {
            origin,
            #[cfg(feature = "controller")]
            members: Arc::default(),
            worlds: Vec::new(),
            publications: 0,
            vetoes: Arc::default(),
            runs: Arc::default(),
            spec: Arc::new(Applied::unbound(origin)),
            retired: None,
            #[cfg(feature = "controller")]
            rank_epoch: 0,
        }
    }

    pub(super) fn world(&self) -> Arc<StoreSnapshot> {
        Arc::new(StoreSnapshot {
            origin: self.origin,
            #[cfg(feature = "controller")]
            members: Arc::clone(&self.members),
            vetoes: Arc::clone(&self.runs),
            spec: Arc::clone(&self.spec),
            #[cfg(feature = "controller")]
            samples_decisions: self.spec.engine().explain_sample() != 0,
            #[cfg(feature = "controller")]
            rank_epoch: self.rank_epoch,
        })
    }

    /// The cell's swap pays each reader's borrow of the outgoing world into its count before it
    /// returns, so the count read here is every reader's.
    pub(super) fn replaced(&mut self, world: Arc<StoreSnapshot>) {
        self.publications += 1;
        if let Err(held) = Arc::try_unwrap(world) {
            self.worlds.push(held);
        }
    }

    /// The caller holds both store locks and has made its last check that may refuse; the returned
    /// old generation is to be dropped outside the store's lock, so no decider frees its stages.
    pub(super) fn apply(
        &mut self,
        spec: AppliedSpec,
    ) -> Result<(Arc<StoreSnapshot>, Option<Arc<Applied>>), StaleGeneration> {
        let next = Arc::new(self.spec.next(spec)?);
        let before = self.retired.replace(mem::replace(&mut self.spec, next));
        Ok((self.publish(), before))
    }

    #[cfg(feature = "controller")]
    #[inline(never)]
    fn put(&mut self, id: WorkerId) -> bool {
        if self.members.contains(&id) {
            return false;
        }
        Arc::make_mut(&mut self.members).insert(id);
        true
    }

    #[inline(never)]
    fn take(&mut self, id: WorkerId, at: Instant) -> bool {
        let mut moved = false;
        #[cfg(feature = "controller")]
        if self.members.contains(&id) {
            Arc::make_mut(&mut self.members).remove(&id);
            moved = true;
        }
        if let Some(vetoes) = self.vetoes.without(id, at) {
            self.vetoes = Arc::new(vetoes);
            self.derive_vetoes();
            moved = true;
        }
        moved
    }

    #[cfg(feature = "controller")]
    #[must_use]
    pub(super) fn join(&mut self, id: WorkerId) -> Option<Arc<StoreSnapshot>> {
        self.put(id).then(|| self.publish())
    }

    #[must_use]
    pub(super) fn leave(&mut self, id: WorkerId, at: Instant) -> Option<Arc<StoreSnapshot>> {
        self.take(id, at).then(|| self.publish())
    }

    #[cfg(feature = "controller")]
    #[must_use]
    pub(super) fn replace(
        &mut self,
        old: WorkerId,
        new: WorkerId,
        at: Instant,
    ) -> Option<Arc<StoreSnapshot>> {
        let moved = [self.take(old, at), self.put(new)];
        moved.contains(&true).then(|| self.publish())
    }

    #[cfg(feature = "controller")]
    #[must_use]
    pub(super) fn rekey_veto(
        &mut self,
        id: WorkerId,
        dp_rank: u16,
        rank_epoch: u64,
    ) -> Arc<StoreSnapshot> {
        self.rank_epoch = rank_epoch;
        if let Some(vetoes) = self.vetoes.rekey(id, dp_rank) {
            self.vetoes = Arc::new(vetoes);
            self.derive_vetoes();
        }
        self.publish()
    }

    pub(super) fn lay(
        &mut self,
        ids: impl Iterator<Item = (WorkerId, u16)>,
        #[cfg(feature = "controller")] rank_epoch: u64,
    ) -> Arc<StoreSnapshot> {
        #[cfg(feature = "controller")]
        {
            self.rank_epoch = rank_epoch;
        }
        let mut ids: Vec<(WorkerId, u16)> = ids.collect();
        ids.sort_unstable_by_key(|&(id, _)| id);
        if let Some(vetoes) = self.vetoes.of_members(&ids) {
            self.vetoes = Arc::new(vetoes);
            self.derive_vetoes();
        }
        #[cfg(feature = "controller")]
        {
            let mut members = FxHashSet::with_capacity_and_hasher(ids.len(), Default::default());
            members.extend(ids.into_iter().map(|(id, _)| id));
            self.members = Arc::new(members);
        }
        self.publish()
    }

    fn derive_vetoes(&mut self) {
        let mut runs: Vec<GatewayRun> = self
            .vetoes
            .by_gateway
            .iter()
            .map(|(&gateway, state)| GatewayRun {
                gateway,
                vetoes: Arc::clone(&state.vetoes),
                #[cfg(feature = "controller")]
                keys: Arc::clone(&state.keys),
                #[cfg(feature = "controller")]
                expiry: Arc::clone(&state.expiry),
            })
            .collect();
        runs.sort_unstable_by_key(|run| run.gateway);
        self.runs = runs.into();
    }

    #[must_use]
    pub(super) fn veto(
        &mut self,
        gateway: GatewayId,
        id: WorkerId,
        dp_rank: u16,
        until: Option<Instant>,
        hold: Option<Instant>,
    ) -> Option<Arc<StoreSnapshot>> {
        let ends = until.map(|until| VetoEnds::new(until, hold));
        let vetoes = self.vetoes.with(gateway, id, dp_rank, ends)?;
        self.vetoes = Arc::new(vetoes);
        self.derive_vetoes();
        Some(self.publish())
    }

    #[must_use]
    pub(super) fn drop_gateways(&mut self, gone: &[GatewayId]) -> Option<Arc<StoreSnapshot>> {
        let held = |gateway: &GatewayId| self.vetoes.by_gateway.contains_key(gateway);
        if !gone.iter().any(held) {
            return None;
        }
        let mut by_gateway = self.vetoes.by_gateway.clone();
        for gateway in gone {
            by_gateway.remove(gateway);
        }
        self.vetoes = Arc::new(Vetoes { by_gateway });
        self.derive_vetoes();
        Some(self.publish())
    }

    fn publish(&mut self) -> Arc<StoreSnapshot> {
        self.worlds
            .retain_mut(|world| Arc::get_mut(world).is_none());
        self.world()
    }

    /// How many worlds the writer published: the first world, made with the store, is not one.
    pub(super) fn publications(&self) -> u64 {
        self.publications
    }
}

fn seek<T>(sorted: &[T], from: usize, id: WorkerId, id_of: impl Fn(&T) -> WorkerId) -> usize {
    const ON_FOOT: usize = 8;
    let rest = sorted.get(from..).unwrap_or_default();
    let (near, far) = rest.split_at(rest.len().min(ON_FOOT));
    match near.iter().position(|entry| id_of(entry) >= id) {
        Some(step) => from + step,
        None => from + near.len() + far.partition_point(|entry| id_of(entry) < id),
    }
}
