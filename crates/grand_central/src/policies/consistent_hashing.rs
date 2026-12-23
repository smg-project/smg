//! The `consistent_hashing` policy: the ring owner of a decision's key scores first and the ring's
//! next members after it, so a commit that misses the owner falls to the member the key walks to.

#[cfg(test)]
use std::cell::Cell;
use std::{cell::RefCell, cmp::Ordering, iter, mem, time::Instant};

use parking_lot::{RwLock, RwLockReadGuard};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    document::spec::{BoundedLoadParams, KeySourceSpec, Needs, ProfileSpec, MANUAL_SESSION_HEADER},
    engine::{
        decision::MAX_TARGETS,
        framework::{Scorer, TieBand, DRAW_BOUND},
        view::{Candidate, PoolFacts, RequestFacts, WorkerId},
    },
    policies::{
        cache_aware::Gates,
        prefix_hash::{prefix_key, HeadRule, Prefix},
        standard_filters,
    },
    stages::{lifecycle::Lifecycle, retired_workers::RetiredWorkers},
    tracking::lease::Membership,
    Draw,
};

mod lent_ring;

pub use lent_ring::LentRing;

pub use crate::policies::prefix_hash::Head;

pub(crate) fn profile() -> ProfileSpec {
    use crate::document::spec::{ConsistentHashParams, ScoreStage};

    ProfileSpec {
        filter: standard_filters(),
        score: vec![ScoreStage::ConsistentHash(ConsistentHashParams {
            session_key_keeps_overloaded_owner: Some(true),
            ..ConsistentHashParams::default()
        })
        .into()],
        pick: "best".into(),
        sent_ttl_ms: None,
        sent_report_delay_ms: None,
    }
}

pub(crate) fn key_sources(header: impl Fn(&str, bool) -> KeySourceSpec) -> Vec<KeySourceSpec> {
    vec![
        header(MANUAL_SESSION_HEADER, false),
        header("x-forwarded-for", true),
        header("cookie", true),
        target_source(),
    ]
}

pub(crate) fn target_source() -> KeySourceSpec {
    KeySourceSpec {
        header: Some("x-smg-target-worker".to_string()),
        target: true,
        ..KeySourceSpec::default()
    }
}

/// Positions per member: an even share of the key space for the fleets a gateway holds.
pub const VIRTUAL_NODES: u32 = 150;

fn position(key: u32, vnode: u32) -> u64 {
    Draw::new(u64::from(key) ^ u64::from(vnode).wrapping_mul(0x9e37_79b9_7f4a_7c15)).next_u64()
}

fn key_position(key: u64) -> u64 {
    Draw::new(key).next_u64()
}

/// What a walk's visitor answers for the member it is shown.
#[non_exhaustive]
pub enum WalkStep<T> {
    Take(T),
    Skip,
    Stop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WalkMode {
    None,
    Ordered,
    ByPlaces,
}

#[derive(Debug)]
struct PoolRing {
    ring: Ring,
    /// Candidate row for each member of `ring` (in `ring.members` rising `WorkerId` order).
    rows: Box<[u32]>,
}

impl PoolRing {
    fn of(ring: &Ring, rows: impl Iterator<Item = (WorkerId, u32)>) -> Option<Box<Self>> {
        let mut pairs: Vec<(WorkerId, u32, u32)> = rows
            .enumerate()
            .filter_map(|(row, (id, _))| {
                let at = ring.member_index(id)?;
                Some((id, row as u32, ring.keys[at as usize]))
            })
            .collect();
        let mut sub = Ring::new();
        sub.add_many(pairs.iter().map(|&(id, _, key)| (id, key)));
        if sub.len() != pairs.len() {
            return None;
        }
        pairs.sort_unstable_by_key(|&(id, _, _)| id);
        let rows: Box<[u32]> = pairs.into_iter().map(|(_, row, _)| row).collect();
        sub.index = FxHashMap::default();
        sub.keys = Vec::new();
        Some(Box::new(Self { ring: sub, rows }))
    }
}

#[derive(Debug)]
struct ShownPool {
    number: u32,
    mode: WalkMode,
    len: usize,
    ring: Option<Box<PoolRing>>,
}

impl ShownPool {
    fn walkable(&self, candidates_len: usize, places: Option<&FxHashMap<WorkerId, u32>>) -> bool {
        self.len == candidates_len
            && match self.mode {
                WalkMode::None => false,
                WalkMode::Ordered => true,
                WalkMode::ByPlaces => places.is_some(),
            }
    }
}

/// Members stand at positions hashed from the stable key, so every replica places a key alike;
/// pruned ids are fenced against relearning.
#[derive(Debug, Default)]
pub struct Ring {
    members: Vec<WorkerId>,
    keys: Vec<u32>,
    index: FxHashMap<WorkerId, u32>,
    /// `(position, member index)`, sorted by position.
    entries: Vec<(u64, u32)>,
    /// `buckets[b]`: the first entry whose `position >> bucket_shift` is `b` or more. The last
    /// slot holds `entries.len()`; a lookup binary searches when it does not, so every change to
    /// `entries` calls `rebuild_buckets`.
    buckets: Vec<u32>,
    bucket_shift: u8,
    fence: RetiredWorkers,
    shown: Vec<ShownPool>,
    shown_epoch: u64,
    #[cfg(test)]
    shown_by: Vec<u32>,
    #[cfg(test)]
    shown_many: bool,
}

/// Cap bucket directory at 1 Mi slots (4 MiB) for very large fleets.
const MAX_BUCKETS: usize = 1 << 20;

/// The most entries a lookup scans in order; a larger bucket is binary searched.
const MAX_SCAN: usize = 8;

#[cfg(test)]
const NO_POOL: u32 = u32::MAX;

#[cfg(test)]
const MANY_POOLS: u32 = u32::MAX - 1;

impl Ring {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    pub fn contains(&self, id: WorkerId) -> bool {
        self.index.contains_key(&id)
    }

    fn members_are(&self, ids: impl ExactSizeIterator<Item = WorkerId>) -> bool {
        ids.len() == self.members.len() && ids.zip(&self.members).all(|(id, &member)| id == member)
    }

    pub fn member_index(&self, id: WorkerId) -> Option<u32> {
        self.index.get(&id).copied()
    }

    /// The id of the member a walk names by `index`.
    ///
    /// ```
    /// use smg_grand_central::{engine::WorkerId, policies::consistent_hashing::{Ring, WalkStep}};
    ///
    /// let mut ring = Ring::new();
    /// ring.add(WorkerId(7), 7);
    /// let owner = ring.walk(1, |member| WalkStep::Take(ring.member_id(member)));
    /// assert_eq!(owner, Some(Some(WorkerId(7))));
    /// ```
    pub fn member_id(&self, index: u32) -> Option<WorkerId> {
        self.members.get(index as usize).copied()
    }

    /// Add one member at its key's positions; `false` when it already is one.
    pub fn add(&mut self, id: WorkerId, key: u32) -> bool {
        self.add_many([(id, key)]) == 1
    }

    /// Add every member not yet in the ring at its key's positions and return how many joined.
    pub fn add_many(&mut self, members: impl IntoIterator<Item = (WorkerId, u32)>) -> usize {
        let mut joiners: Vec<(WorkerId, u32)> = members
            .into_iter()
            .filter(|(id, _)| !self.index.contains_key(id))
            .collect();
        if joiners.is_empty() {
            return 0;
        }
        joiners.sort_by_key(|&(id, _)| id);
        joiners.dedup_by_key(|&mut (id, _)| id);
        let stood = mem::take(&mut self.members);
        let stood_keys = mem::take(&mut self.keys);
        self.members.reserve(stood.len() + joiners.len());
        self.keys.reserve(stood_keys.len() + joiners.len());
        let mut to = Vec::with_capacity(stood.len());
        let mut fresh: Vec<(u64, u32)> = Vec::with_capacity(joiners.len() * VIRTUAL_NODES as usize);
        let mut waiting = joiners.iter().peekable();
        for (id, old_key) in stood.into_iter().zip(stood_keys) {
            while let Some(&(joiner, key)) = waiting.next_if(|&&(joiner, _)| joiner < id) {
                self.join(joiner, key, &mut fresh);
            }
            to.push(self.members.len() as u32);
            self.members.push(id);
            self.keys.push(old_key);
        }
        for &(joiner, key) in waiting {
            self.join(joiner, key, &mut fresh);
        }
        let ahead = to
            .iter()
            .zip(0..)
            .take_while(|&(&at, stood)| at == stood)
            .count();
        for (at, &id) in self.members.iter().enumerate().skip(ahead) {
            self.index.insert(id, at as u32);
        }
        #[cfg(test)]
        if !self.shown_by.is_empty() {
            let mut marks = vec![NO_POOL; self.members.len()];
            for (&mark, &at) in self.shown_by.iter().zip(&to) {
                marks[at as usize] = mark;
            }
            self.shown_by = marks;
        }
        fresh.sort_unstable();
        // A member's new index rises with its old one, so renaming keeps the entries' order.
        let renamed = |&(position, member): &(u64, u32)| (position, to[member as usize]);
        let mut merged = Vec::with_capacity(self.entries.len() + fresh.len());
        let (mut i, mut j) = (0, 0);
        while i < self.entries.len() && j < fresh.len() {
            let entry = renamed(&self.entries[i]);
            if entry <= fresh[j] {
                merged.push(entry);
                i += 1;
            } else {
                merged.push(fresh[j]);
                j += 1;
            }
        }
        merged.extend(self.entries[i..].iter().map(renamed));
        merged.extend_from_slice(&fresh[j..]);
        self.entries = merged;
        self.rebuild_buckets();
        joiners.len()
    }

    fn rebuild_buckets(&mut self) {
        let len = self.entries.len();
        if len == 0 || len > u32::MAX as usize {
            return self.buckets.clear();
        }
        let count = (len / 2).max(2).next_power_of_two().clamp(2, MAX_BUCKETS);
        let shift = 64 - count.trailing_zeros() as u8;
        self.bucket_shift = shift;
        self.buckets.resize(count + 1, len as u32);
        let mut b = 0;
        for (i, &(p, _)) in self.entries.iter().enumerate() {
            let end = (p >> shift) as usize + 1;
            if end > b {
                self.buckets[b..end].fill(i as u32);
                b = end;
            }
        }
        self.buckets[b..].fill(len as u32);
    }

    fn join(&mut self, id: WorkerId, key: u32, fresh: &mut Vec<(u64, u32)>) {
        let member = self.members.len() as u32;
        self.members.push(id);
        self.keys.push(key);
        fresh.extend((0..VIRTUAL_NODES).map(|vnode| (position(key, vnode), member)));
    }

    /// An id the lifecycle pruned within RETIRED_WORKER_TTL is left out, since the view may be
    /// older than the pruning.
    pub fn learn(
        &mut self,
        members: impl IntoIterator<Item = (WorkerId, u32)>,
        now: Instant,
    ) -> usize {
        self.fence.expire(now);
        let fence = &self.fence;
        let fresh: Vec<(WorkerId, u32)> = members
            .into_iter()
            .filter(|&(id, _)| !fence.holds(id))
            .collect();
        self.add_many(fresh)
    }

    /// [`Ring::learn`] the rows of pool `pool` and, unless `epoch` is older than the last shown,
    /// note whether a walk may find them: they came in id order (`ordered`) and each is a member.
    pub fn show(
        &mut self,
        epoch: u64,
        pool: u32,
        ordered: bool,
        members: impl Iterator<Item = (WorkerId, u32)> + Clone,
        now: Instant,
    ) {
        let mode = if ordered {
            WalkMode::Ordered
        } else {
            WalkMode::None
        };
        self.show_mode(epoch, pool, mode, members, now);
    }

    fn show_mode(
        &mut self,
        epoch: u64,
        pool: u32,
        mode: WalkMode,
        members: impl Iterator<Item = (WorkerId, u32)> + Clone,
        now: Instant,
    ) {
        self.learn(members.clone(), now);
        #[cfg(test)]
        let rows = members.clone();
        let for_sub = members.clone();
        let mut len = 0usize;
        let mut every = true;
        for (id, _) in members {
            len += 1;
            every &= self.contains(id);
        }
        let mode = if every { mode } else { WalkMode::None };
        if epoch < self.shown_epoch {
            return;
        }
        if epoch > self.shown_epoch {
            self.forget_shown();
            self.shown_epoch = epoch;
        }
        let existing = self.shown.binary_search_by_key(&pool, |entry| entry.number);
        if let Ok(at) = existing {
            let entry = &self.shown[at];
            if entry.mode == mode
                && entry.len == len
                && entry.ring.is_some()
                && mode != WalkMode::None
                && len < self.members.len()
            {
                return;
            }
        }
        let ring = (mode != WalkMode::None && len > 0 && len < self.members.len())
            .then(|| PoolRing::of(self, for_sub))
            .flatten()
            .filter(|sub| sub.ring.len() == len);
        let shown = ShownPool {
            number: pool,
            mode,
            len,
            ring,
        };
        match existing {
            Ok(at) => self.shown[at] = shown,
            Err(at) => self.shown.insert(at, shown),
        }
        #[cfg(test)]
        let skip_marks = mode == WalkMode::None;
        #[cfg(test)]
        if skip_marks {
            return;
        }
        #[cfg(test)]
        self.shown_by.resize(self.members.len(), NO_POOL);
        #[cfg(test)]
        let mark = pool.min(MANY_POOLS);
        #[cfg(test)]
        for (id, _) in rows {
            if let Some(member) = self.member_index(id) {
                let by = &mut self.shown_by[member as usize];
                *by = if *by == NO_POOL || *by == mark {
                    mark
                } else {
                    MANY_POOLS
                };
                self.shown_many |= *by == MANY_POOLS;
            }
        }
    }

    fn forget_shown(&mut self) {
        self.shown.clear();
        #[cfg(test)]
        self.shown_by.clear();
        #[cfg(test)]
        {
            self.shown_many = false;
        }
    }

    #[cfg(test)]
    fn marks(&self) -> (&[u32], bool) {
        (&self.shown_by, self.shown_many)
    }

    fn shown_slot(&self, epoch: u64, pool: u32) -> Option<usize> {
        if epoch != self.shown_epoch {
            return None;
        }
        self.shown
            .binary_search_by_key(&pool, |entry| entry.number)
            .ok()
    }

    /// Whether a walk may find the rows of pool `pool` under `epoch`, as [`Ring::show`] noted it;
    /// `None` when it noted nothing of that pool.
    pub fn shown(&self, epoch: u64, pool: u32) -> Option<bool> {
        match epoch.cmp(&self.shown_epoch) {
            Ordering::Less => Some(false),
            Ordering::Greater => None,
            Ordering::Equal => self
                .shown_slot(epoch, pool)
                .map(|at| self.shown[at].mode != WalkMode::None),
        }
    }

    /// Whether `id` was pruned within [`RETIRED_WORKER_TTL`](crate::stages::RETIRED_WORKER_TTL) of
    /// `now` and is fenced against relearning.
    pub fn is_retired(&self, id: WorkerId, now: Instant) -> bool {
        self.fence.is_retired(id, now)
    }

    /// Lift the fence on `id`: the feed named it as a member again.
    pub fn admit(&mut self, id: WorkerId) {
        self.fence.admit(id);
        self.forget_shown();
    }

    /// Fence `id` for [`RETIRED_WORKER_TTL`](crate::stages::RETIRED_WORKER_TTL) from `now` and
    /// remove it from the ring; `false` when it was not a member.
    pub fn remove(&mut self, id: WorkerId, now: Instant) -> bool {
        self.fence.retire(id, now);
        self.forget_shown();
        let Some(gone) = self.index.remove(&id) else {
            return false;
        };
        self.members.remove(gone as usize);
        self.keys.remove(gone as usize);
        let mut kept = 0;
        for at in 0..self.entries.len() {
            let (position, member) = self.entries[at];
            if member != gone {
                self.entries[kept] = (position, member - u32::from(member > gone));
                kept += 1;
            }
        }
        self.entries.truncate(kept);
        for at in self.index.values_mut() {
            *at -= u32::from(*at > gone);
        }
        self.rebuild_buckets();
        true
    }

    /// Keep only the named members: the others leave and are fenced, and a named id that was fenced
    /// is admitted again (one the ring does not hold joins from the next view).
    pub fn retain_only(&mut self, ids: &[WorkerId], now: Instant) {
        self.forget_shown();
        // A fence a named id holds stood before the pruning, which fences the unnamed ids.
        let fenced = !self.fence.is_empty();
        if !self.members.is_empty() {
            let keep: FxHashSet<WorkerId> = ids.iter().copied().collect();
            self.prune(&keep, now);
        }
        if fenced {
            for &id in ids {
                self.admit(id);
            }
        }
    }

    fn prune(&mut self, keep: &FxHashSet<WorkerId>, now: Instant) {
        const LEFT: u32 = u32::MAX;
        let gone: Vec<WorkerId> = self
            .members
            .iter()
            .copied()
            .filter(|member| !keep.contains(member))
            .collect();
        match gone.as_slice() {
            [] => {}
            &[one] => {
                self.remove(one, now);
            }
            _ => {
                let mut next = 0;
                let to: Vec<u32> = self
                    .members
                    .iter()
                    .map(|member| {
                        if keep.contains(member) {
                            next += 1;
                            next - 1
                        } else {
                            LEFT
                        }
                    })
                    .collect();
                let mut kept = 0;
                for at in 0..self.entries.len() {
                    let (position, member) = self.entries[at];
                    let member = to[member as usize];
                    self.entries[kept] = (position, member);
                    kept += usize::from(member != LEFT);
                }
                self.entries.truncate(kept);
                self.index.retain(|_, at| {
                    *at = to[*at as usize];
                    *at != LEFT
                });
                let mut at = 0;
                self.members.retain(|_| {
                    at += 1;
                    to[at - 1] != LEFT
                });
                let mut at = 0;
                self.keys.retain(|_| {
                    at += 1;
                    to[at - 1] != LEFT
                });
                for &id in &gone {
                    self.fence.retire(id, now);
                }
                self.rebuild_buckets();
            }
        }
    }

    #[inline(always)]
    fn start_of(&self, at: u64) -> usize {
        if self.buckets.last().copied() != Some(self.entries.len() as u32) {
            return self.entries.partition_point(|&(p, _)| p < at);
        }
        let b = (at >> self.bucket_shift) as usize;
        let (lo, hi) = (self.buckets[b] as usize, self.buckets[b + 1] as usize);
        if lo == hi {
            return lo;
        }
        let w = &self.entries[lo..hi];
        lo + if w.len() <= MAX_SCAN {
            w.iter().take_while(|&&(p, _)| p < at).count()
        } else {
            w.partition_point(|&(p, _)| p < at)
        }
    }

    fn around(&self, key: u64) -> impl Iterator<Item = u32> + '_ {
        let at = key_position(key);
        let start = self.start_of(at);
        let (before, from) = self.entries.split_at(start);
        from.iter().chain(before).map(|&(_, member)| member)
    }

    /// Walk clockwise from the key's position once around, showing `visit` each entry's member
    /// until it takes one or stops.
    pub fn walk<T>(&self, key: u64, visit: impl FnMut(u32) -> WalkStep<T>) -> Option<T> {
        walk(self.around(key), visit)
    }
}

#[inline(always)]
fn walk<T>(
    members: impl Iterator<Item = u32>,
    mut visit: impl FnMut(u32) -> WalkStep<T>,
) -> Option<T> {
    for member in members {
        match visit(member) {
            WalkStep::Take(value) => return Some(value),
            WalkStep::Skip => {}
            WalkStep::Stop => return None,
        }
    }
    None
}

thread_local! {
    static SLOTS: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

const FREE: u32 = u32::MAX;
const TAKEN: u32 = 1 << 30;

struct Keys<'a> {
    facts: &'a RequestFacts<'a>,
    /// The routing key until it is handed out, `0` for none.
    routing: u64,
    prefix: Option<&'a Prefix>,
    below: &'a [u32],
    reached: bool,
}

impl Iterator for Keys<'_> {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        if self.routing != 0 {
            return Some(mem::take(&mut self.routing));
        }
        let prefix = self.prefix?;
        while let Some((&boundary, below)) = self.below.split_last() {
            self.below = below;
            if let Some(key) = prefix.at(boundary, self.facts) {
                self.reached = true;
                if key != 0 {
                    return Some(key);
                }
            }
        }
        self.prefix = None;
        if self.reached {
            return None;
        }
        Some(prefix_key(prefix.tokens, prefix.gates, self.facts)).filter(|&key| key != 0)
    }
}

/// Never row-wise: the owner must be among the rows scored, so no rows are drawn first.
#[derive(Debug)]
pub struct ConsistentHash {
    bounded: Option<(f64, u32)>,
    prefix: Option<Prefix>,
    ring: RwLock<Ring>,
}

impl ConsistentHash {
    pub fn new(bounded: Option<&BoundedLoadParams>) -> Self {
        Self {
            bounded: bounded
                .map(|rule| (rule.factor.unwrap_or(1.25), rule.abs_margin.unwrap_or(10))),
            prefix: None,
            ring: RwLock::new(Ring::new()),
        }
    }

    #[cold]
    #[inline(never)]
    fn learn(
        &self,
        epoch: u64,
        pool: u32,
        candidates: &[Candidate],
        places: Option<&FxHashMap<WorkerId, u32>>,
    ) {
        let ordered = candidates.windows(2).all(|pair| pair[0].id < pair[1].id);
        let by_places = !ordered
            && places.is_some_and(|places| {
                places.len() == candidates.len()
                    && candidates
                        .iter()
                        .enumerate()
                        .all(|(row, c)| places.get(&c.id).copied() == Some(row as u32))
            });
        let mode = if ordered {
            WalkMode::Ordered
        } else if by_places {
            WalkMode::ByPlaces
        } else {
            WalkMode::None
        };
        let rows = candidates.iter().map(|row| (row.id, row.key));
        let now = Instant::now();
        self.ring.write().show_mode(epoch, pool, mode, rows, now);
    }

    #[cold]
    #[inline(never)]
    fn ensure_pool_ring(&self, epoch: u64, pool: u32, candidates: &[Candidate]) {
        let mut ring = self.ring.write();
        let Some(at) = ring.shown_slot(epoch, pool) else {
            return;
        };
        let entry = &ring.shown[at];
        if entry.mode == WalkMode::None
            || entry.len != candidates.len()
            || entry.ring.is_some()
            || candidates.len() >= ring.members.len()
        {
            return;
        }
        if !candidates.iter().all(|row| ring.contains(row.id)) {
            return;
        }
        if let Some(sub) = PoolRing::of(&ring, candidates.iter().map(|row| (row.id, row.key))) {
            if sub.ring.len() == candidates.len() {
                ring.shown[at].ring = Some(sub);
            }
        }
    }

    /// Key a request with no routing key by its block hashes through the deepest of `boundaries` it
    /// reaches, else within `tokens`; a request with no whole block gets no key.
    #[must_use]
    pub fn keyed_by_prefix(mut self, tokens: u32, gates: Gates, boundaries: &[u32]) -> Self {
        self.prefix = Some(Prefix {
            tokens,
            gates,
            boundaries: boundaries.into(),
        });
        self
    }

    fn passed_over(
        facts: &RequestFacts<'_>,
        ring: &Ring,
        key: u64,
        candidates: &[Candidate],
        kept: &[u32],
        slots: &[u32],
        bound: f64,
    ) -> bool {
        walk(ring.around(key), |member| match slots[member as usize] {
            FREE => WalkStep::Skip,
            slot => {
                let owner = &candidates[kept[slot as usize] as usize];
                WalkStep::Take(f64::from(facts.in_flight(owner)) > bound)
            }
        })
        .unwrap_or(false)
    }

    fn keys<'a>(&'a self, facts: &'a RequestFacts<'_>) -> Keys<'a> {
        let routing = Self::leading_key(facts);
        let prefix = self.prefix.as_ref().filter(|_| routing == 0);
        Keys {
            facts,
            routing,
            prefix,
            below: prefix.map(|prefix| &*prefix.boundaries).unwrap_or_default(),
            reached: false,
        }
    }

    pub fn ring(&self) -> RwLockReadGuard<'_, Ring> {
        self.ring.read()
    }

    fn fill(ring: &Ring, candidates: &[Candidate], kept: &[u32], slots: &mut Vec<u32>) -> bool {
        slots.clear();
        if ring.members_are(kept.iter().map(|&row| candidates[row as usize].id)) {
            slots.extend((0..kept.len()).map(|slot| slot as u32));
            return true;
        }
        slots.resize(ring.len(), FREE);
        let mut every = true;
        for (i, &k) in kept.iter().enumerate() {
            match ring.member_index(candidates[k as usize].id) {
                Some(member) => slots[member as usize] = i as u32,
                None => every = false,
            }
        }
        every
    }

    fn rank(ring: &Ring, key: u64, survivors: usize, slots: &mut [u32], out: &mut [f32]) {
        let mut found = 0usize;
        walk(ring.around(key), |member| {
            let slot = slots[member as usize];
            if slot == FREE || slot & TAKEN != 0 {
                return WalkStep::Skip;
            }
            slots[member as usize] = slot | TAKEN;
            out[slot as usize] = 1.0 - found as f32 / MAX_TARGETS as f32;
            found += 1;
            if found == MAX_TARGETS || found == survivors {
                WalkStep::Take(())
            } else {
                WalkStep::Skip
            }
        });
    }
}

impl ConsistentHash {
    #[expect(
        clippy::too_many_arguments,
        reason = "the scorer's inputs, with the ring, the slots and the keys still to try"
    )]
    #[inline(never)]
    fn rank_by(
        &self,
        facts: &RequestFacts<'_>,
        ring: &Ring,
        candidates: &[Candidate],
        kept: &[u32],
        slots: &mut [u32],
        first: u64,
        keys: &mut Option<Keys<'_>>,
        out: &mut [f32],
    ) {
        let bound = self.bound(facts, candidates, kept);
        let mut key = Some(first);
        if let Some(bound) = bound {
            while let Some(tried) = key {
                if !Self::passed_over(facts, ring, tried, candidates, kept, slots, bound) {
                    break;
                }
                key = keys.as_mut().and_then(Iterator::next);
            }
        }
        if let Some(key) = key {
            Self::rank(ring, key, kept.len(), slots, out);
        }
    }

    #[inline(never)]
    fn bound(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
    ) -> Option<f64> {
        self.bounded.map(|(factor, margin)| {
            // The mean counts the request being placed. The product is taken as written, in
            // 64-bit floats: an owner at the bound's edge stands or falls by its last bit.
            let total: u64 = kept
                .iter()
                .map(|&k| u64::from(facts.in_flight(&candidates[k as usize])))
                .sum();
            let mean = (total as f64 + 1.0) / kept.len() as f64;
            (mean * factor).max(mean + f64::from(margin))
        })
    }

    fn lent<'a>(facts: &RequestFacts<'a>) -> Option<Lent<'a>> {
        let (&first, behind) = facts.ring_positions.split_first()?;
        Some((facts.ring?, first, behind))
    }

    fn rank_lent(
        &self,
        facts: &RequestFacts<'_>,
        (ring, first, behind): Lent<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) {
        let (bound, behind) = match self.bounded {
            Some(_) => (self.bound(facts, candidates, kept), behind),
            None => (None, &[][..]),
        };
        let most = MAX_TARGETS.min(kept.len());
        for position in iter::once(first).chain(behind.iter().copied()) {
            let mut ranked = [usize::MAX; MAX_TARGETS];
            let mut found = 0usize;
            ring.walk_ids(position, &mut |id| {
                if found == most {
                    return true;
                }
                match survivor_at(id, candidates, kept) {
                    Some(slot) if !ranked[..found].contains(&slot) => {
                        ranked[found] = slot;
                        found += 1;
                        found == most
                    }
                    _ => false,
                }
            });
            if found == 0 && self.prefix.is_none() {
                if let Some(at) = position.checked_rem(kept.len() as u64) {
                    ranked[0] = at as usize;
                    found = 1;
                }
            }
            let Some(&owner) = ranked[..found].first() else {
                continue;
            };
            let past = bound.is_some_and(|bound| {
                f64::from(facts.in_flight(&candidates[kept[owner] as usize])) > bound
            });
            if past {
                continue;
            }
            for (rank, &slot) in ranked[..found].iter().enumerate() {
                out[slot] = 1.0 - rank as f32 / MAX_TARGETS as f32;
            }
            return;
        }
    }

    fn own_key(&self, facts: &RequestFacts<'_>) -> u64 {
        match &self.prefix {
            Some(_) => Self::leading_key(facts),
            None => facts.ring_key(),
        }
    }

    /// The session key, unless the request's own id handed it: that request is placed by its
    /// prompt, as `model_gateway/src/policies/prefix_hash.rs` hashes a header's key and never the
    /// id's.
    fn leading_key(facts: &RequestFacts<'_>) -> u64 {
        if facts.session_key_from_rid {
            0
        } else {
            facts.session_key.hash
        }
    }
}

type Lent<'a> = (&'a dyn LentRing, u64, &'a [u64]);

fn survivor_at(id: WorkerId, candidates: &[Candidate], kept: &[u32]) -> Option<usize> {
    kept.iter()
        .rposition(|&row| candidates[row as usize].id == id)
}

#[cfg(test)]
thread_local! {
    static WALK_PROBES: Cell<u32> = const { Cell::new(0) };
    static WALK_FOREIGN_PROBES: Cell<u32> = const { Cell::new(0) };
}

fn walk_pool(
    ring: &Ring,
    rows: Option<&[u32]>,
    key: u64,
    (candidates, mode, places): (&[Candidate], WalkMode, Option<&FxHashMap<WorkerId, u32>>),
    keep: &mut dyn FnMut(&Candidate) -> bool,
    kept: &mut Vec<u32>,
) -> bool {
    let mut met = [FREE; MAX_TARGETS + DRAW_BOUND as usize];
    let (mut asked, mut refused) = (0, 0);
    for member in ring.around(key) {
        #[cfg(test)]
        WALK_PROBES.with(|count| count.set(count.get() + 1));
        if met[..asked].contains(&member) {
            continue;
        }
        let id = ring.member_id(member);
        // A ring of one pool names a member by its row's position: members and rows both stand
        // in id order. The row there is read first, its id compared.
        let row = id.and_then(|id| {
            let hint = rows
                .and_then(|rows| rows.get(member as usize).copied())
                .unwrap_or(member) as usize;
            match candidates.get(hint) {
                Some(row) if row.id == id => Some(hint),
                _ => match places {
                    Some(places) => {
                        let row = *places.get(&id)? as usize;
                        candidates.get(row).filter(|c| c.id == id).map(|_| row)
                    }
                    None if mode == WalkMode::Ordered => {
                        candidates.binary_search_by_key(&id, |row| row.id).ok()
                    }
                    None => None,
                },
            }
        });
        let (Some(row), Some(slot)) = (row, met.get_mut(asked)) else {
            #[cfg(test)]
            if row.is_none() {
                WALK_FOREIGN_PROBES.with(|count| count.set(count.get() + 1));
            }
            return false;
        };
        *slot = member;
        asked += 1;
        if keep(&candidates[row]) {
            kept.push(row as u32);
            if kept.len() == MAX_TARGETS {
                return true;
            }
        } else {
            refused += 1;
            if refused == DRAW_BOUND {
                return false;
            }
        }
        if asked == candidates.len() {
            return !kept.is_empty();
        }
    }
    false
}

impl Lifecycle for ConsistentHash {
    fn on_membership(&self, change: &Membership<'_>) {
        let now = Instant::now();
        let mut ring = self.ring.write();
        match *change {
            Membership::Added(id) => ring.admit(id),
            Membership::Removed(id) => {
                ring.remove(id, now);
            }
            Membership::Replaced { old, new } => {
                ring.remove(old, now);
                ring.admit(new);
            }
            Membership::Snapshot(ids) => ring.retain_only(ids, now),
            Membership::Relabelled(_) | Membership::Resized(_) | Membership::Left { .. } => {}
        }
    }
}

impl Scorer for ConsistentHash {
    fn name(&self) -> &'static str {
        "consistent-hash"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn places_by_key_text(&self) -> bool {
        self.prefix.is_none()
    }

    fn places_by_heads(&self) -> Option<HeadRule<'_>> {
        let prefix = self.prefix.as_ref()?;
        Some(HeadRule {
            depth: prefix.tokens,
            boundaries: &prefix.boundaries,
        })
    }

    fn owns(&self) -> bool {
        self.bounded.is_none()
    }

    fn orders_by_its_rows(&self) -> bool {
        self.bounded.is_some()
    }

    fn own(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        keep: &mut dyn FnMut(&Candidate) -> bool,
        kept: &mut Vec<u32>,
    ) -> bool {
        let key = self.own_key(facts);
        if key == 0 || !self.owns() || candidates.is_empty() {
            return false;
        }
        if Self::lent(facts).is_some() {
            return false;
        }
        if pool.membership_epoch == 0 || pool.engines.is_empty() {
            return false;
        }
        let (epoch, number) = (pool.membership_epoch, pool.engines.pool());
        let places = pool.places.filter(|p| p.len() == candidates.len());
        let mut ring = self.ring.read();
        if epoch < ring.shown_epoch {
            return false;
        }
        let mut at = match ring.shown_slot(epoch, number) {
            Some(at) => at,
            None => {
                // No lock is held across the two.
                RwLockReadGuard::unlocked(&mut ring, || {
                    self.learn(epoch, number, candidates, places);
                });
                let Some(at) = ring.shown_slot(epoch, number) else {
                    return false;
                };
                at
            }
        };
        if !ring.shown[at].walkable(candidates.len(), places) {
            return false;
        }
        if candidates.len() != ring.len() && ring.shown[at].ring.is_none() {
            RwLockReadGuard::unlocked(&mut ring, || {
                self.ensure_pool_ring(epoch, number, candidates);
            });
            let Some(refreshed) = ring.shown_slot(epoch, number) else {
                return false;
            };
            at = refreshed;
            if !ring.shown[at].walkable(candidates.len(), places) {
                return false;
            }
        }
        let entry = &ring.shown[at];
        let (walk_ring, rows) = if candidates.len() == ring.len() {
            (&*ring, None)
        } else if let Some(sub) = entry.ring.as_deref() {
            (&sub.ring, Some(&*sub.rows))
        } else {
            return false;
        };
        walk_pool(
            walk_ring,
            rows,
            key,
            (candidates, entry.mode, places),
            keep,
            kept,
        )
    }

    fn own_by_place(
        &self,
        facts: &RequestFacts<'_>,
        rows: usize,
        place_of: &dyn Fn(WorkerId) -> Option<u32>,
        keep: &mut dyn FnMut(u32) -> bool,
    ) -> usize {
        self.own_by_place_most(facts, rows, MAX_TARGETS, place_of, keep)
    }

    fn own_by_place_most(
        &self,
        facts: &RequestFacts<'_>,
        rows: usize,
        most: usize,
        place_of: &dyn Fn(WorkerId) -> Option<u32>,
        keep: &mut dyn FnMut(u32) -> bool,
    ) -> usize {
        if self.bounded.is_some() || self.prefix.is_some() {
            return 0;
        }
        let most = most.clamp(1, MAX_TARGETS);
        let Some((ring, position, _)) = Self::lent(facts) else {
            return 0;
        };
        let mut met = [FREE; MAX_TARGETS + DRAW_BOUND as usize];
        let (mut asked, mut kept, mut refused) = (0usize, 0usize, 0u32);
        let (mut ended, mut decided) = (false, false);
        ring.walk_ids(position, &mut |id| {
            if ended {
                return true;
            }
            let place = place_of(id);
            let Some(place) = place.filter(|place| !met[..asked].contains(place)) else {
                return false;
            };
            if let Some(slot) = met.get_mut(asked) {
                *slot = place;
            }
            asked += 1;
            if keep(place) {
                kept += 1;
            } else {
                refused += 1;
            }
            decided = kept == most || asked == rows;
            ended = decided || refused == DRAW_BOUND;
            ended
        });
        if decided {
            kept
        } else {
            0
        }
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        out.fill(0.0);
        if let Some(lent) = Self::lent(facts) {
            self.rank_lent(facts, lent, candidates, kept, out);
            return TieBand::NORMALIZED;
        }
        let mut keys = self.prefix.is_some().then(|| self.keys(facts));
        let first = match &mut keys {
            Some(keys) => keys.next(),
            None => Some(facts.ring_key()).filter(|&key| key != 0),
        };
        let first = match first {
            Some(key) if !kept.is_empty() => key,
            _ => return TieBand::NORMALIZED,
        };
        SLOTS.with(|slots| {
            let mut slots = slots.borrow_mut();
            let mut ring = self.ring.read();
            if !Self::fill(&ring, candidates, kept, &mut slots) {
                drop(ring);
                {
                    let mut ring = self.ring.write();
                    ring.learn(
                        kept.iter().map(|&k| {
                            let c = &candidates[k as usize];
                            (c.id, c.key)
                        }),
                        Instant::now(),
                    );
                }
                ring = self.ring.read();
                Self::fill(&ring, candidates, kept, &mut slots);
            }
            self.rank_by(
                facts, &ring, candidates, kept, &mut slots, first, &mut keys, out,
            );
        });
        TieBand::NORMALIZED
    }

    fn needs(&self) -> Needs {
        let hashes = self.prefix.is_some();
        Needs {
            ring: true,
            token_hashes: hashes,
            text_hashes: hashes,
            ..Needs::default()
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/consistent_hashing/tests.rs"]
pub(crate) mod tests;
