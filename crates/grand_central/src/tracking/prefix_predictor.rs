//! The sent-prefix predictor: which workers each prefix of a model's requests was sent to, as a
//! prediction made at the decision whether or not the request then left.

use std::{
    collections::hash_map::Entry,
    hash::{Hash, Hasher},
    mem, slice,
};

use rustc_hash::FxHashMap;
#[cfg(any(test, feature = "in-process"))]
use rustc_hash::FxHashSet;

use crate::engine::view::{fold_block, WorkerId};

const NONE: u32 = u32::MAX;
const UNLISTED: u32 = u32::MAX - 1;
const FREE: u32 = u32::MAX;
const NOBODY: u16 = u16::MAX;
const CHUNK: usize = 1 << 12;
const FIRST: usize = 1 << 6;
const MAPS: usize = 1 << 8;
const POOLED: usize = 8;

const fn map_of(key: u64) -> usize {
    (key >> 56) as usize
}

/// A block's key as a map holds it: in halves, so that the key and the block's place fill an
/// entry of twelve bytes; a whole word is aligned to eight and would pad it to sixteen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Halves([u32; 2]);

impl Halves {
    const fn of(key: u64) -> Self {
        Self([key as u32, (key >> 32) as u32])
    }
}

impl Hash for Halves {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(u64::from(self.0[1]) << 32 | u64::from(self.0[0]));
    }
}

#[derive(Clone, Copy, Debug)]
struct Block {
    key: u64,
    /// The block before it on its request, `NONE` at a first block. In a
    /// free entry, the next free one.
    before: u32,
    /// How many blocks have it before them; `FREE` in a free entry.
    after: u32,
    /// In the list of those that wait, a place, not an age; `UNLISTED` off it and the list of ends.
    older: u32,
    newer: u32,
    group: u32,
    /// `NOBODY` under a group, and where no worker is left.
    lone: u16,
    touched: u16,
}

impl Block {
    const BLANK: Self = Self {
        key: 0,
        before: NONE,
        after: FREE,
        older: UNLISTED,
        newer: UNLISTED,
        group: NONE,
        lone: NOBODY,
        touched: 0,
    };

    const fn unheld(&self) -> bool {
        self.lone == NOBODY && self.group == NONE
    }

    const fn waits(&self) -> bool {
        self.after == 0 && self.unheld()
    }
}

#[derive(Clone, Copy)]
enum Ask<'a> {
    Any,
    Live,
    Among(&'a dyn Fn(WorkerId) -> bool),
    Holds(u16),
}

/// The prefixes sent to a model's workers: what a decision reads for the workers its host hears no
/// cache events from, and what its issue writes.
#[derive(Debug)]
pub struct PrefixPredictor {
    chunks: Vec<Box<[Block]>>,
    span: u32,
    free: u32,
    maps: Box<[FxHashMap<Halves, u32>]>,
    groups: Vec<Vec<u16>>,
    free_groups: Vec<u32>,
    oldest: u32,
    newest: u32,
    waiting: u32,
    workers: Vec<WorkerId>,
    places: FxHashMap<WorkerId, u16>,
    live: Vec<u64>,
    free_places: Vec<u16>,
    clearing: Vec<u16>,
    gone: Vec<u16>,
    cursor: u32,
    /// How many entries the pass has still to visit; `0` between passes.
    to_visit: u32,
    bound: usize,
    placements: usize,
    blocks: usize,
    dropped: u64,
    stamps: Vec<Box<[u32]>>,
    latest_stamp: u64,
}

/// The bit of a stamp's word that says a write stamped the block; with it clear, the block
/// reads as stamped within no time a caller asks.
const STAMP_LEFT: u32 = 1 << 31;

/// The low 31 bits of the caller's clock, in milliseconds.
const STAMP_CLOCK: u32 = STAMP_LEFT - 1;

#[inline(always)]
fn stamp_at(stamp: u64, ends: &[(usize, Option<u64>)], depth: usize) -> u64 {
    ends.iter().fold(stamp, |s, &(d, at)| match at {
        Some(at) if d >= depth => s.max(at),
        _ => s,
    })
}

#[cfg(any(test, feature = "in-process"))]
pub(crate) struct SweepSim {
    offset: usize,
    waiting_head: u32,
    oldest_head: u32,
    push_waiting: Vec<u32>,
    push_oldest: Vec<u32>,
    cleared: FxHashSet<u32>,
    partially_cleared: FxHashMap<u32, usize>,
    dropped: FxHashMap<u32, usize>,
    unlinked: FxHashSet<u32>,
    dec_after: FxHashMap<u32, u32>,
    queued_holders: FxHashMap<u32, u8>,
    queued_children: FxHashMap<u32, u32>,
}

#[cfg(any(test, feature = "in-process"))]
impl SweepSim {
    pub(crate) fn add_queued_holder(&mut self, at: u32, bit: u8) {
        *self.queued_holders.entry(at).or_default() |= bit;
    }

    pub(crate) fn add_queued_child(&mut self, at: u32) {
        *self.queued_children.entry(at).or_default() += 1;
    }

    fn has_queued_liveness(&self, at: u32) -> bool {
        self.queued_holders.contains_key(&at)
            || self.queued_children.get(&at).copied().unwrap_or(0) > 0
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn remove_queued_holder(&mut self, at: u32) {
        self.queued_holders.remove(&at);
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn record_drop(&mut self, at: u32, write_idx: usize) {
        self.dropped
            .entry(at)
            .and_modify(|prev| *prev = (*prev).max(write_idx))
            .or_insert(write_idx);
    }

    #[cfg(any(test, feature = "in-process"))]
    fn dropped_before(&self, at: u32, before: usize) -> bool {
        self.dropped.get(&at).is_some_and(|&st| st < before)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn dropped_at(&self, at: u32) -> Option<usize> {
        self.dropped.get(&at).copied()
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn has_dropped(&self) -> bool {
        !self.dropped.is_empty()
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn dropped_len(&self) -> usize {
        self.dropped.len()
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn maybe_has_waiting(&self) -> bool {
        !self.push_waiting.is_empty() || self.waiting_head != NONE
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn take_dropped(&mut self) -> FxHashMap<u32, usize> {
        mem::take(&mut self.dropped)
    }
}

/// What a read found: the deepest block of the request that a worker of the pool was sent, and the
/// workers sent it.
#[derive(Clone, Copy, Debug)]
pub struct DeepestPrefix<'a> {
    predictor: &'a PrefixPredictor,
    at: u32,
    blocks: u32,
}

impl<'a> DeepestPrefix<'a> {
    /// How many leading blocks of the request the workers were sent; `0` where none was sent its
    /// first block.
    pub fn blocks(&self) -> u32 {
        self.blocks
    }

    /// A tick is sixteen bits: a block last used 65,536 ticks ago reads fresh.
    pub fn fresh(&self, tick: u16) -> bool {
        self.at != NONE && self.predictor.block(self.at).touched == tick
    }

    /// A stamp wraps at 2^31 milliseconds (about 24.8 days): a block last stamped that long ago
    /// reads as stamped now.
    #[cfg_attr(
        not(any(test, feature = "in-process")),
        expect(dead_code, reason = "the engine over worker lists reads it")
    )]
    pub(crate) fn stamped_within(&self, now: u64, within: u32) -> bool {
        let at = self.at as usize;
        let stamps = self.predictor.stamps.get(at / CHUNK);
        let stamp = stamps.and_then(|stamps| stamps.get(at % CHUNK));
        self.at != NONE
            && stamp.is_some_and(|&stamp| {
                stamp & STAMP_LEFT != 0 && (now as u32).wrapping_sub(stamp) & STAMP_CLOCK <= within
            })
    }

    /// The workers of the pool that were sent the first [`Self::blocks`] blocks, in no order.
    pub fn holders(&self) -> impl Iterator<Item = WorkerId> + 'a {
        let predictor = self.predictor;
        let places: &'a [u16] = if self.at == NONE {
            &[]
        } else {
            predictor.holders(predictor.block(self.at))
        };
        places
            .iter()
            .copied()
            .filter(move |&place| place != NOBODY && predictor.is_live(place))
            .map(move |place| predictor.workers[place as usize])
    }
}

impl PrefixPredictor {
    /// A predictor that holds `bound` placements at most: a block sent to a worker is one, so a
    /// document's size bound divided by its block's size.
    pub fn new(bound: usize) -> Self {
        Self {
            chunks: Vec::new(),
            span: 0,
            free: NONE,
            maps: (0..MAPS).map(|_| FxHashMap::default()).collect(),
            groups: Vec::new(),
            free_groups: Vec::new(),
            oldest: NONE,
            newest: NONE,
            waiting: NONE,
            workers: Vec::new(),
            places: FxHashMap::default(),
            live: Vec::new(),
            free_places: Vec::new(),
            clearing: Vec::new(),
            gone: Vec::new(),
            cursor: 0,
            to_visit: 0,
            bound,
            placements: 0,
            blocks: 0,
            dropped: 0,
            stamps: Vec::new(),
            latest_stamp: 0,
        }
    }

    pub fn bound(&self) -> usize {
        self.bound
    }

    /// Changes the bound in place. A lower bound forgets nothing here: the
    /// next writes and sweeps take the oldest blocks out until it holds.
    pub fn set_bound(&mut self, bound: usize) {
        self.bound = bound;
    }

    /// The placements held: a block for each worker sent it, the workers that left and are not yet
    /// swept among them.
    pub fn len(&self) -> usize {
        self.placements
    }

    pub fn is_empty(&self) -> bool {
        self.placements == 0
    }

    /// The blocks held, each once however many workers were sent it.
    pub fn blocks(&self) -> usize {
        self.blocks
    }

    /// The placements the writes did not make: those past the bound that no old block made room
    /// for, and those of a worker past the 65,535 the predictor tells apart.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Each key folds the hashes up to its block under `seed`, the request's cache namespace; the
    /// same blocks under another seed are another prefix.
    pub fn fold_into(keys: &mut Vec<u64>, seed: u64, hashes: &[u64]) {
        keys.clear();
        let mut key = seed;
        keys.extend(hashes.iter().map(|&hash| {
            key = fold_block(key, hash);
            key
        }));
    }

    /// Reads a request by its keys ([`Self::fold_into`]): the deepest of its blocks that a worker
    /// of the pool was sent, and the workers sent it.
    pub fn deepest(&self, keys: &[u64]) -> DeepestPrefix<'_> {
        let (blocks, at) = self.depth(keys, keys.len(), Ask::Live);
        DeepestPrefix {
            predictor: self,
            at,
            blocks: blocks as u32,
        }
    }

    /// [`Self::deepest`] for a reader that may use only some of the pool's workers: the deepest of
    /// the request's blocks that a worker `usable` passes was sent.
    pub fn deepest_among(
        &self,
        keys: &[u64],
        usable: &dyn Fn(WorkerId) -> bool,
    ) -> DeepestPrefix<'_> {
        let (blocks, at) = self.depth(keys, keys.len(), Ask::Among(usable));
        DeepestPrefix {
            predictor: self,
            at,
            blocks: blocks as u32,
        }
    }

    /// Only for a worker of the pool: a write for a worker told gone gives it a place nothing takes
    /// back until it is told gone again.
    pub fn record(&mut self, keys: &[u64], worker: WorkerId, tick: u16) {
        self.record_behind(keys, 0, worker, tick);
    }

    #[inline(always)]
    pub(crate) fn record_behind(
        &mut self,
        keys: &[u64],
        known: usize,
        worker: WorkerId,
        tick: u16,
    ) -> usize {
        self.write::<false>(keys, keys.len(), known, worker, tick, (0, &[]))
    }

    /// Moves no later stamp back within a 31-bit clock range behind the newest write seen.
    #[cfg_attr(
        not(any(test, feature = "in-process")),
        expect(dead_code, reason = "the engine over worker lists writes by it")
    )]
    pub(crate) fn record_stamped(
        &mut self,
        keys: &[u64],
        end: usize,
        known: usize,
        worker: WorkerId,
        tick: u16,
        (stamp, ends): (u64, &[(usize, Option<u64>)]),
    ) -> usize {
        self.write::<true>(keys, end, known, worker, tick, (stamp, ends))
    }

    #[inline(always)]
    fn write<const STAMPED: bool>(
        &mut self,
        keys: &[u64],
        end: usize,
        known: usize,
        worker: WorkerId,
        tick: u16,
        (stamp, ends): (u64, &[(usize, Option<u64>)]),
    ) -> usize {
        let (keys, next) = (&keys[..end], keys.get(end).copied());
        let blocks = keys.len();
        if blocks == 0 {
            return 0;
        }
        let Some(place) = self.place_of(worker) else {
            self.dropped += blocks as u64;
            return 0;
        };
        let stood = match known.checked_sub(1) {
            Some(last) if known <= blocks => {
                self.probe(keys, last, Ask::Holds(place)).filter(|_| {
                    keys.get(known)
                        .is_none_or(|&next| self.find(next).is_none())
                })
            }
            _ => None,
        };
        let ((have, end), (held, mut before)) = match stood {
            Some(at) => ((known, at), (known, at)),
            None => {
                let (have, end) = self.depth(keys, blocks, Ask::Any);
                ((have, end), self.depth(keys, have, Ask::Holds(place)))
            }
        };
        let need = blocks - held;
        if STAMPED {
            let skip = need == 0
                && next.is_some_and(|key| self.probe(&[key], 0, Ask::Holds(place)).is_some());
            let carried = held + usize::from(skip);
            for &(depth, end_stamp) in ends {
                if let Some(s) = end_stamp.filter(|_| depth > 0 && depth < carried) {
                    if let Some(at) = self.probe(keys, depth - 1, Ask::Holds(place)) {
                        self.stamp(at, s);
                    }
                }
            }
            if !skip {
                self.stamp(before, stamp_at(stamp, ends, held));
            }
        }
        if need == 0 {
            self.end_at(before, tick);
            return held;
        }
        // The request's path is the newest before any block leaves for it, and its deepest block is
        // kept, as is the deepest the worker was sent.
        if end != NONE {
            if self.block(end).waits() {
                self.unlink_waiting(end);
                self.link_newest(end);
            } else {
                self.touch(end);
            }
        }
        self.make_room(need, end, before);
        let room = need.min(self.bound.saturating_sub(self.placements));
        self.dropped += (need - room) as u64;
        let mut placed = held;
        for (at, &key) in keys.iter().enumerate().take(held + room).skip(held) {
            let found = if at < have { self.find(key) } else { None };
            let (block, made) = match found {
                Some(block) => (block, false),
                None => {
                    let Some(taken) = self.take(key, before, place, tick) else {
                        self.dropped += (held + room - at) as u64;
                        break;
                    };
                    taken
                }
            };
            if !made {
                // A block that stood may be another prefix's under one key: where the block
                // before it on this write has no follower and is on no list, it becomes an end.
                if before != NONE {
                    let left = self.block(before);
                    if left.after == 0 && left.older == UNLISTED {
                        self.link_newest(before);
                    }
                }
                // Such a block may wait: the write gives it a worker, so it leaves the list of
                // those that wait first. The write's end left that list above.
                if block != end && self.block(block).waits() {
                    self.unlink_waiting(block);
                }
            }
            if !made && !self.passes(self.block(block), Ask::Live) {
                self.clear_stamp(block);
            }
            if made || self.add(block, place) {
                self.placements += 1;
            }
            if STAMPED {
                self.stamp(block, stamp_at(stamp, ends, at + 1));
            }
            before = block;
            placed = at + 1;
        }
        if before != NONE {
            self.end_at(before, tick);
        }
        if end != NONE && self.block(end).waits() {
            self.unlink(end);
            self.link_waiting(end);
        }
        placed
    }

    /// Whether the record holds a place for the worker: it was sent a block and was not forgotten
    /// since.
    pub fn holds(&self, worker: WorkerId) -> bool {
        self.places.contains_key(&worker)
    }

    #[cfg_attr(
        not(any(test, feature = "in-process")),
        expect(dead_code, reason = "the engine over worker lists reads it")
    )]
    pub(crate) fn holds_key(&self, key: u64, worker: WorkerId) -> bool {
        self.places
            .get(&worker)
            .zip(self.find(key))
            .is_some_and(|(&place, block)| self.passes(self.block(block), Ask::Holds(place)))
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) const REPLAY_WINDOW_CAP: usize = 256;

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn depths_on(
        &self,
        keys: &[u64],
        worker: WorkerId,
    ) -> (usize, usize, Option<u32>, Option<u32>) {
        let (have, keep) = self.depth(keys, keys.len(), Ask::Any);
        let (held, own) = self
            .places
            .get(&worker)
            .map_or((0, NONE), |&p| self.depth(keys, have, Ask::Holds(p)));
        (
            have,
            held,
            (keep != NONE).then_some(keep),
            (own != NONE).then_some(own),
        )
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn find_block(&self, key: u64) -> Option<u32> {
        self.find(key)
    }

    #[cfg(test)]
    pub(crate) fn protected_on(
        &self,
        keep: u32,
        stop: Option<u32>,
        base: usize,
        budget: &mut usize,
    ) -> Option<usize> {
        self.protected_on_blocks(keep, stop, base, None, budget, None)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn protected_on_sim(
        &self,
        keep: u32,
        stop: Option<u32>,
        base: usize,
        sim: &SweepSim,
        budget: &mut usize,
    ) -> Option<usize> {
        self.protected_on_blocks(keep, stop, base, Some(sim), budget, None)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn protected_on_into(
        &self,
        keep: u32,
        stop: Option<u32>,
        base: usize,
        sim: &SweepSim,
        budget: &mut usize,
        out: Option<&mut Vec<u32>>,
    ) -> Option<usize> {
        self.protected_on_blocks(keep, stop, base, Some(sim), budget, out)
    }

    #[cfg(any(test, feature = "in-process"))]
    fn protected_on_blocks(
        &self,
        keep: u32,
        stop: Option<u32>,
        base: usize,
        sim: Option<&SweepSim>,
        budget: &mut usize,
        mut out: Option<&mut Vec<u32>>,
    ) -> Option<usize> {
        let stop = stop.unwrap_or(NONE);
        let (mut cur, mut added) = (keep, 0usize);
        let limit = self.bound.saturating_sub(base);
        let start_len = out.as_ref().map_or(0, |v| v.len());
        while cur != NONE && cur != stop && added < limit {
            if *budget == 0 {
                return None;
            }
            *budget -= 1;
            #[cfg(test)]
            tests::note_walk_steps(1);
            if let Some(ref mut v) = out {
                v.push(cur);
            }
            let block = self.block(cur);
            added += self.block_holders(cur, sim);
            cur = block.before;
        }
        if let Some(v) = out {
            if cur == stop || cur == NONE {
                v[start_len..].reverse();
            } else {
                v.truncate(start_len);
            }
        }
        let total = if cur == stop {
            base.saturating_add(added)
        } else if cur == NONE {
            added
        } else {
            self.bound
        };
        Some(total.min(self.bound))
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn sweep_sim(&self) -> SweepSim {
        SweepSim {
            offset: 0,
            waiting_head: self.waiting,
            oldest_head: self.oldest,
            push_waiting: Vec::new(),
            push_oldest: Vec::new(),
            cleared: FxHashSet::default(),
            partially_cleared: FxHashMap::default(),
            dropped: FxHashMap::default(),
            unlinked: FxHashSet::default(),
            dec_after: FxHashMap::default(),
            queued_holders: FxHashMap::default(),
            queued_children: FxHashMap::default(),
        }
    }

    #[cfg(any(test, feature = "in-process"))]
    fn block_holders(&self, at: u32, sim: Option<&SweepSim>) -> usize {
        match sim {
            Some(sim) => self.remaining_holders(at, sim),
            None => {
                let b = self.block(at);
                usize::from(!b.unheld()) * self.holders(b).len()
            }
        }
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn remaining_holders(&self, at: u32, sim: &SweepSim) -> usize {
        let b = self.block(at);
        if b.unheld() || sim.cleared.contains(&at) {
            return 0;
        }
        let credited = sim.partially_cleared.get(&at).copied().unwrap_or(0);
        self.holders(b).len().saturating_sub(credited)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn remove_queued_child(&self, sim: &mut SweepSim, at: u32) {
        if let Entry::Occupied(mut e) = sim.queued_children.entry(at) {
            if *e.get() <= 1 {
                e.remove();
            } else {
                *e.get_mut() -= 1;
                return;
            }
        } else {
            return;
        }
        if sim.dropped.contains_key(&at) {
            return;
        }
        let pb = self.block(at);
        let dec = sim.dec_after.get(&at).copied().unwrap_or(0);
        if pb.after != dec {
            return;
        }
        let has_queued_holder = sim.queued_holders.contains_key(&at);
        if !has_queued_holder && (pb.unheld() || sim.cleared.contains(&at)) {
            sim.unlinked.insert(at);
            sim.push_waiting.push(at);
        } else {
            let still_listed = !sim.unlinked.contains(&at) && pb.older != UNLISTED;
            if !still_listed {
                sim.push_oldest.push(at);
            }
        }
    }

    #[cfg(any(test, feature = "in-process"))]
    fn pop_waiting(&self, sim: &mut SweepSim, keep: u32, touched: &[u32]) -> Option<u32> {
        while let Some(at) = sim.push_waiting.pop() {
            if at != keep && !sim.dropped.contains_key(&at) && !sim.has_queued_liveness(at) {
                return Some(at);
            }
        }
        while sim.waiting_head != NONE {
            let at = sim.waiting_head;
            sim.waiting_head = self.block(at).newer;
            if at != keep
                && !sim.dropped.contains_key(&at)
                && !touched.contains(&at)
                && !sim.has_queued_liveness(at)
            {
                return Some(at);
            }
        }
        None
    }

    #[cfg(any(test, feature = "in-process"))]
    fn has_live_waiting(&self, sim: &SweepSim) -> bool {
        if sim
            .push_waiting
            .iter()
            .any(|&at| !sim.dropped.contains_key(&at) && !sim.has_queued_liveness(at))
        {
            return true;
        }
        let mut head = sim.waiting_head;
        while head != NONE {
            if !sim.dropped.contains_key(&head) && !sim.has_queued_liveness(head) {
                return true;
            }
            head = self.block(head).newer;
        }
        false
    }

    #[cfg(any(test, feature = "in-process"))]
    fn sim_drop_parent(&self, sim: &mut SweepSim, at: u32, keep: u32, touched: &[u32]) {
        let parent = self.block(at).before;
        if parent == NONE {
            return;
        }
        let dec = sim.dec_after.entry(parent).or_default();
        *dec += 1;
        let pb = self.block(parent);
        let extra_after = sim.queued_children.get(&parent).copied().unwrap_or(0);
        if pb.after.saturating_add(extra_after) != *dec || parent == keep {
            return;
        }
        let has_queued_holder = sim.queued_holders.contains_key(&parent);
        if !has_queued_holder && (pb.unheld() || sim.cleared.contains(&parent)) {
            sim.unlinked.insert(parent);
            sim.push_waiting.push(parent);
        } else {
            let still_listed = !sim.dropped.contains_key(&parent)
                && !sim.unlinked.contains(&parent)
                && (pb.older != UNLISTED || touched.contains(&parent));
            if !still_listed {
                sim.push_oldest.push(parent);
            }
        }
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn record_eviction_victims(
        &self,
        sim: &mut SweepSim,
        write_idx: usize,
        (keep, own): (Option<u32>, Option<u32>),
        touched: &[u32],
        (excess, max_steps): (usize, usize),
        budget: &mut usize,
    ) -> Option<(usize, usize, usize)> {
        let (keep, own) = (keep.unwrap_or(NONE), own.unwrap_or(NONE));
        let max_steps = max_steps.min(Self::REPLAY_WINDOW_CAP);
        let (mut committed_freed, mut total_freed, mut steps) = (0, 0, 0);
        while total_freed < excess && steps < max_steps {
            if *budget == 0 {
                return None;
            }
            let mut from_waiting = true;
            let at = match self.pop_waiting(sim, keep, touched) {
                Some(at) => at,
                None => {
                    from_waiting = false;
                    let mut found = None;
                    while let Some(at) = sim.push_oldest.pop() {
                        if at != keep && !sim.dropped.contains_key(&at) && !touched.contains(&at) {
                            found = Some(at);
                            break;
                        }
                    }
                    if found.is_none() {
                        while sim.oldest_head != NONE {
                            let at = sim.oldest_head;
                            sim.oldest_head = self.block(at).newer;
                            if at != keep
                                && !sim.dropped.contains_key(&at)
                                && !sim.unlinked.contains(&at)
                                && !touched.contains(&at)
                            {
                                found = Some(at);
                                break;
                            }
                        }
                    }
                    let Some(at) = found else {
                        break;
                    };
                    at
                }
            };
            *budget -= 1;
            #[cfg(test)]
            tests::note_walk_steps(1);
            steps += 1;
            let b = self.block(at);
            let extra_after = sim.queued_children.get(&at).copied().unwrap_or(0);
            let eff_after = b
                .after
                .saturating_add(extra_after)
                .saturating_sub(sim.dec_after.get(&at).copied().unwrap_or(0));
            if !from_waiting && eff_after != 0 {
                sim.unlinked.insert(at);
                continue;
            }
            if !from_waiting && at == own {
                break;
            }
            sim.dropped
                .entry(at)
                .and_modify(|prev| *prev = (*prev).max(write_idx))
                .or_insert(write_idx);
            if !b.unheld() && !sim.cleared.contains(&at) {
                let credited = sim.partially_cleared.get(&at).copied().unwrap_or(0);
                let pred_freed = self.holders(b).len().saturating_sub(credited);
                committed_freed += pred_freed;
                total_freed += pred_freed;
            }
            if let Some(q_mask) = sim.queued_holders.remove(&at) {
                total_freed += q_mask.count_ones() as usize;
            }
            self.sim_drop_parent(sim, at, keep, touched);
        }
        Some((committed_freed, total_freed, steps))
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn sweep_step(
        &self,
        sim: &mut SweepSim,
        write_idx: usize,
        limit: usize,
        budget: &mut usize,
    ) -> (usize, usize, bool) {
        let pass1 = self.to_visit as usize;
        let pass2 = if self.to_visit == 0 || self.gone.is_empty() {
            0
        } else {
            self.span as usize
        };
        let total = pass1 + pass2;
        let (p1_start, p1_end) = (self.cursor, self.cursor + self.to_visit);
        let (mut freed, mut visited, mut steps) = (0usize, 0usize, 0usize);
        while steps < limit {
            if let Some(at) = self.pop_waiting(sim, NONE, &[]) {
                if *budget == 0 {
                    return (freed, visited, false);
                }
                *budget -= 1;
                #[cfg(test)]
                tests::note_walk_steps(1);
                steps += 1;
                sim.record_drop(at, write_idx);
                self.sim_drop_parent(sim, at, NONE, &[]);
                continue;
            }
            if self.to_visit == 0 || sim.offset >= total {
                return (freed, visited, true);
            }
            let pos = sim.offset;
            let (at, skip_pass2) = if pos < pass1 {
                (p1_start + pos as u32, false)
            } else {
                let id = (pos - pass1) as u32;
                (id, (p1_start..p1_end).contains(&id))
            };
            if skip_pass2 || sim.dropped.contains_key(&at) {
                if *budget == 0 {
                    return (freed, visited, false);
                }
                *budget -= 1;
                #[cfg(test)]
                tests::note_walk_steps(1);
                sim.offset += 1;
                visited += 1;
                steps += 1;
                continue;
            }
            let b = self.block(at);
            let cost = if b.after == FREE || b.unheld() || b.group == NONE {
                1
            } else {
                self.groups[b.group as usize].len().max(1)
            };
            if *budget < cost {
                *budget = 0;
                return (freed, visited, false);
            }
            *budget -= cost;
            #[cfg(test)]
            tests::note_walk_steps(cost);
            sim.offset += 1;
            visited += 1;
            steps += 1;
            if b.after == FREE || b.unheld() {
                continue;
            }
            let (dead, live) = if b.group == NONE {
                let d = usize::from(!self.is_live(b.lone));
                (d, 1 - d)
            } else {
                let mut d = 0usize;
                let group = &self.groups[b.group as usize];
                for &p in group {
                    d += usize::from(!self.is_live(p));
                }
                (d, group.len() - d)
            };
            let live = live
                + sim
                    .queued_holders
                    .get(&at)
                    .map_or(0, |m| m.count_ones() as usize);
            freed += dead;
            if live == 0 {
                sim.cleared.insert(at);
                let extra_after = sim.queued_children.get(&at).copied().unwrap_or(0);
                let eff_after = b
                    .after
                    .saturating_add(extra_after)
                    .saturating_sub(sim.dec_after.get(&at).copied().unwrap_or(0));
                if eff_after == 0 {
                    sim.record_drop(at, write_idx);
                    self.sim_drop_parent(sim, at, NONE, &[]);
                }
            } else if dead > 0 {
                sim.partially_cleared.insert(at, dead);
            }
        }
        let done = (self.to_visit == 0 || sim.offset >= total) && !self.has_live_waiting(sim);
        (freed, visited, done)
    }

    #[cfg(test)]
    pub(crate) fn sweep_dead_placements(
        &self,
        offset: usize,
        limit: usize,
        budget: &mut usize,
    ) -> (usize, usize, bool) {
        let mut sim = self.sweep_sim();
        sim.offset = offset;
        self.sweep_step(&mut sim, 0, limit, budget)
    }

    #[cfg(any(test, feature = "in-process"))]
    fn evict_margin(
        &self,
        target: u32,
        (keep, own): (u32, u32),
        touched: &[u32],
        (excess, max_steps): (usize, usize),
        (sim, before_stamp, budget): (Option<&SweepSim>, usize, &mut usize),
    ) -> Option<usize> {
        if target == NONE || excess == 0 || max_steps == 0 || target == keep || target == own {
            return None;
        }
        let max_steps = max_steps.min(Self::REPLAY_WINDOW_CAP);
        let (mut waiting_head, mut oldest_head, mut touched_idx) = match sim {
            Some(s) => (s.waiting_head, s.oldest_head, 0),
            None => (self.waiting, self.oldest, 0),
        };
        let mut push_waiting: Vec<u32> = match sim {
            Some(s) => s
                .push_waiting
                .iter()
                .copied()
                .filter(|&at| !s.dropped_before(at, before_stamp) && !s.has_queued_liveness(at))
                .collect(),
            None => Vec::new(),
        };
        let mut push_oldest: Vec<u32> = match sim {
            Some(s) => s
                .push_oldest
                .iter()
                .copied()
                .filter(|&at| !s.dropped_before(at, before_stamp))
                .collect(),
            None => Vec::new(),
        };
        let mut dec_after = sim.map(|s| s.dec_after.clone()).unwrap_or_default();
        let mut unlinked = sim.map(|s| s.unlinked.clone()).unwrap_or_default();
        let mut dropped: FxHashSet<u32> = match sim {
            Some(s) => s
                .dropped
                .iter()
                .filter(|&(_, &st)| st < before_stamp)
                .map(|(&at, _)| at)
                .collect(),
            None => FxHashSet::default(),
        };
        let (mut freed, mut steps) = (0usize, 0usize);
        while freed < excess && steps < max_steps && *budget > 0 {
            let mut from_waiting = true;
            let mut next = None;
            while let Some(at) = push_waiting.pop() {
                if at != keep
                    && !dropped.contains(&at)
                    && !touched.contains(&at)
                    && !sim.is_some_and(|s| s.has_queued_liveness(at))
                {
                    next = Some(at);
                    break;
                }
            }
            if next.is_none() {
                while waiting_head != NONE {
                    let at = waiting_head;
                    waiting_head = self.block(at).newer;
                    if at != keep
                        && !dropped.contains(&at)
                        && !unlinked.contains(&at)
                        && !touched.contains(&at)
                        && !sim.is_some_and(|s| s.has_queued_liveness(at))
                    {
                        next = Some(at);
                        break;
                    }
                }
            }
            let at = match next {
                Some(at) => at,
                None => {
                    from_waiting = false;
                    let mut found = None;
                    while let Some(at) = push_oldest.pop() {
                        if at != keep && !dropped.contains(&at) && !touched.contains(&at) {
                            found = Some(at);
                            break;
                        }
                    }
                    if found.is_none() {
                        while oldest_head != NONE {
                            let at = oldest_head;
                            oldest_head = self.block(at).newer;
                            if at != keep
                                && !dropped.contains(&at)
                                && !unlinked.contains(&at)
                                && !touched.contains(&at)
                            {
                                found = Some(at);
                                break;
                            }
                        }
                    }
                    if found.is_none() && sim.is_none() {
                        while touched_idx < touched.len() {
                            let at = touched[touched_idx];
                            touched_idx += 1;
                            if at != keep && !dropped.contains(&at) {
                                found = Some(at);
                                break;
                            }
                        }
                    }
                    found?
                }
            };
            *budget -= 1;
            #[cfg(test)]
            tests::note_walk_steps(1);
            let b = self.block(at);
            let extra_after = sim
                .and_then(|s| s.queued_children.get(&at).copied())
                .unwrap_or(0);
            let eff_after = b
                .after
                .saturating_add(extra_after)
                .saturating_sub(dec_after.get(&at).copied().unwrap_or(0));
            if !from_waiting && eff_after != 0 {
                steps += 1;
                unlinked.insert(at);
                continue;
            }
            steps += 1;
            if !from_waiting && at == own {
                return None;
            }
            if at == target {
                return Some(excess - freed);
            }
            dropped.insert(at);
            freed += self.block_holders(at, sim);
            let parent = b.before;
            if parent == NONE {
                continue;
            }
            let dec = dec_after.entry(parent).or_default();
            *dec += 1;
            let pb = self.block(parent);
            let parent_extra = sim
                .and_then(|s| s.queued_children.get(&parent).copied())
                .unwrap_or(0);
            if pb.after.saturating_add(parent_extra) != *dec || parent == keep {
                continue;
            }
            let has_queued_holder = sim.is_some_and(|s| s.queued_holders.contains_key(&parent));
            if !has_queued_holder
                && (pb.unheld() || sim.is_some_and(|s| s.cleared.contains(&parent)))
            {
                unlinked.insert(parent);
                push_waiting.push(parent);
            } else {
                let still_listed = !dropped.contains(&parent)
                    && !unlinked.contains(&parent)
                    && (pb.older != UNLISTED || touched[touched_idx..].contains(&parent));
                if !still_listed {
                    push_oldest.push(parent);
                }
            }
        }
        None
    }

    #[cfg(test)]
    pub(crate) fn evicts_key(
        &self,
        key: u64,
        (keep, own): (Option<u32>, Option<u32>),
        touched: &[u32],
        (excess, max_steps): (usize, usize),
        budget: &mut usize,
    ) -> bool {
        self.find(key).is_some_and(|target| {
            self.evict_margin(
                target,
                (keep.unwrap_or(NONE), own.unwrap_or(NONE)),
                touched,
                (excess, max_steps),
                (None, usize::MAX, budget),
            )
            .is_some()
        })
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn evicts_key_sim(
        &self,
        key: u64,
        (keep, own): (Option<u32>, Option<u32>),
        touched: &[u32],
        (excess, max_steps): (usize, usize),
        (sim, before_stamp, budget): (&SweepSim, usize, &mut usize),
    ) -> bool {
        self.find(key).is_some_and(|target| {
            self.evict_margin(
                target,
                (keep.unwrap_or(NONE), own.unwrap_or(NONE)),
                touched,
                (excess, max_steps),
                (Some(sim), before_stamp, budget),
            )
            .is_some()
        })
    }

    #[cfg(test)]
    pub(crate) fn room_after_evict(
        &self,
        keep: u32,
        worker: WorkerId,
        touched: &[u32],
        (excess, max_steps): (usize, usize),
        budget: &mut usize,
    ) -> Option<usize> {
        self.room_after_evict_with(
            keep,
            Err(worker),
            touched,
            (excess, max_steps),
            (None, budget),
        )
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn room_after_evict_sim(
        &self,
        keep: u32,
        own: Option<u32>,
        touched: &[u32],
        (excess, max_steps): (usize, usize),
        (sim, budget): (&SweepSim, &mut usize),
    ) -> Option<usize> {
        self.room_after_evict_with(
            keep,
            Ok(own),
            touched,
            (excess, max_steps),
            (Some(sim), budget),
        )
    }

    #[cfg(any(test, feature = "in-process"))]
    fn room_after_evict_with(
        &self,
        keep: u32,
        owner: Result<Option<u32>, WorkerId>,
        touched: &[u32],
        (excess, max_steps): (usize, usize),
        (sim, budget): (Option<&SweepSim>, &mut usize),
    ) -> Option<usize> {
        let mut rem = self.evict_margin(
            keep,
            (NONE, NONE),
            touched,
            (excess, max_steps),
            (sim, usize::MAX, budget),
        )?;
        let (mut cur, mut steps, mut in_own) = (keep, 0usize, false);
        while cur != NONE && rem > 0 && steps < Self::REPLAY_WINDOW_CAP {
            if *budget == 0 {
                return None;
            }
            *budget -= 1;
            #[cfg(test)]
            tests::note_walk_steps(1);
            if owner == Ok(Some(cur)) {
                in_own = true;
            }
            let b = self.block(cur);
            rem = rem.saturating_sub(self.block_holders(cur, sim));
            steps += 1;
            let parent = b.before;
            if parent == NONE || self.block(parent).after != 1 {
                cur = parent;
                break;
            }
            cur = parent;
        }
        let place = owner.err().and_then(|w| self.places.get(&w).copied());
        let mut other = 0usize;
        while cur != NONE && other < self.bound {
            let b = self.block(cur);
            let cost = match owner {
                Ok(own) => {
                    if own == Some(cur) {
                        in_own = true;
                    }
                    1
                }
                Err(_) if !in_own && place.is_some() && b.group != NONE => {
                    self.groups[b.group as usize].len().max(1)
                }
                Err(_) => 1,
            };
            if *budget < cost {
                *budget = 0;
                return None;
            }
            *budget -= cost;
            #[cfg(test)]
            tests::note_walk_steps(cost);
            if owner.is_err() && !in_own && place.is_some_and(|p| self.passes(b, Ask::Holds(p))) {
                in_own = true;
            }
            let holders = self.block_holders(cur, sim);
            other += holders.saturating_sub(usize::from(in_own));
            cur = b.before;
        }
        Some(self.bound.saturating_sub(other))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn can_reach_depth(
        &self,
        keys: &[u64],
        d: usize,
        safe: usize,
        worker: WorkerId,
    ) -> bool {
        if d >= self.bound {
            return false;
        }
        let limit = safe.min(d).min(keys.len());
        if limit == 0 {
            return true;
        }
        let (have, _) = self.depth(keys, limit, Ask::Any);
        if have == 0 {
            return true;
        }
        let clean = self.clearing.is_empty() && self.gone.is_empty();
        let mut scan_budget = 64usize;
        let live_count = |idx: usize, budget: &mut usize| -> Option<usize> {
            let at = self.find(keys[idx])?;
            let b = self.block(at);
            if b.unheld() {
                return Some(0);
            }
            if b.group == NONE {
                return Some(usize::from(clean || self.is_live(b.lone)));
            }
            let g = &self.groups[b.group as usize];
            if clean {
                return Some(g.len());
            }
            if g.len() > *budget {
                return None;
            }
            *budget -= g.len();
            Some(g.iter().filter(|&&p| self.is_live(p)).count())
        };
        let Some(h0) = live_count(0, &mut scan_budget) else {
            return true;
        };
        if h0 == 0 {
            return true;
        }
        let held = match self.places.get(&worker).copied() {
            None => 0,
            Some(place) => {
                let probe_holds = |idx: usize, budget: &mut usize| -> Option<bool> {
                    let at = self.find(keys[idx])?;
                    let b = self.block(at);
                    if b.group == NONE {
                        return Some(b.lone == place);
                    }
                    let g = &self.groups[b.group as usize];
                    if g.len() > *budget {
                        return None;
                    }
                    *budget -= g.len();
                    Some(g.contains(&place))
                };
                match probe_holds(have - 1, &mut scan_budget) {
                    Some(true) | None => have,
                    Some(false) => {
                        let (mut l, mut r) = (0usize, have - 1);
                        while l < r {
                            let mid = l + (r - l) / 2;
                            match probe_holds(mid, &mut scan_budget) {
                                Some(true) => l = mid + 1,
                                Some(false) => r = mid,
                                None => {
                                    l = have;
                                    break;
                                }
                            }
                        }
                        l
                    }
                }
            }
        };
        let required_base = d + 1;
        if held == have && h0 <= 1 {
            return true;
        }
        let Some(h_end) = live_count(have - 1, &mut scan_budget) else {
            return true;
        };
        let extra_on_range = |from: usize, to: usize, h: usize| -> usize {
            let owned = to.min(held).saturating_sub(from.min(held));
            let unowned = to.saturating_sub(from).saturating_sub(owned);
            owned
                .saturating_mul(h.saturating_sub(1))
                .saturating_add(unowned.saturating_mul(h))
        };
        let mut probes = 64usize;
        let mut lo = 0usize;
        let mut extra = 0usize;
        while lo < have && probes > 0 {
            probes -= 1;
            let Some(h_lo) = (if lo == 0 {
                Some(h0)
            } else {
                live_count(lo, &mut scan_budget)
            }) else {
                break;
            };
            if h_lo <= h_end {
                extra = extra.saturating_add(extra_on_range(lo, have, h_lo));
                break;
            }
            let (mut l, mut r) = (lo + 1, have);
            while l < r && probes > 0 {
                probes -= 1;
                let mid = l + (r - l) / 2;
                let Some(h_mid) = live_count(mid, &mut scan_budget) else {
                    probes = 0;
                    break;
                };
                if h_mid >= h_lo {
                    l = mid + 1;
                } else {
                    r = mid;
                }
            }
            extra = extra.saturating_add(extra_on_range(lo, l, h_lo));
            if required_base.saturating_add(extra) > self.bound {
                return false;
            }
            if probes == 0 {
                extra = extra.saturating_add(extra_on_range(l, have, h_end));
                break;
            }
            lo = l;
        }
        required_base.saturating_add(extra) <= self.bound
    }

    #[cfg(any(test, feature = "in-process"))]
    fn has_dead(&self, b: &Block) -> (bool, bool) {
        if b.after == FREE {
            return (false, false);
        }
        if b.unheld() {
            return (b.waits(), true);
        }
        if b.group == NONE {
            let dead = !self.is_live(b.lone);
            (dead, dead)
        } else {
            let (mut any_dead, mut any_live) = (false, false);
            for &p in &self.groups[b.group as usize] {
                if self.is_live(p) {
                    any_live = true;
                } else {
                    any_dead = true;
                }
            }
            (any_dead, any_dead && !any_live)
        }
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn replay_window<'a>(
        &self,
        keys: impl Iterator<Item = &'a [u64]>,
        probes: &[u64],
        budget: usize,
        cap: usize,
    ) -> Option<Self> {
        let mut work = 0usize;
        let built = self.build_replay_window(keys, probes, budget, cap, &mut work);
        #[cfg(test)]
        tests::note_replay_window(built.is_some(), work);
        built
    }

    #[cfg(any(test, feature = "in-process"))]
    fn build_replay_window<'a>(
        &self,
        keys: impl Iterator<Item = &'a [u64]>,
        probes: &[u64],
        budget: usize,
        cap: usize,
        work: &mut usize,
    ) -> Option<Self> {
        if budget > cap {
            return None;
        }
        let (limit, depth) = (
            budget.saturating_add(budget / 2 + 1),
            budget.saturating_add(1),
        );
        let (mut seen, mut order) = (FxHashMap::<u32, u32>::default(), Vec::<u32>::new());
        let mut charged = FxHashSet::<u32>::default();
        let add = |seen: &mut FxHashMap<u32, u32>,
                   order: &mut Vec<u32>,
                   charged: &mut FxHashSet<u32>,
                   work: &mut usize,
                   mut at: u32,
                   mut left: usize| {
            while at != NONE && left != 0 && !seen.contains_key(&at) {
                let b = self.block(at);
                if !charged.remove(&at) {
                    let cost = match b.group {
                        NONE => 1,
                        group => self.groups[group as usize].len().max(1),
                    };
                    if work.saturating_add(cost) > cap {
                        return false;
                    }
                    *work += cost;
                }
                seen.insert(at, order.len() as u32);
                order.push(at);
                at = b.before;
                left -= 1;
            }
            true
        };
        let (mut waiting, mut lru) = (Vec::new(), Vec::new());
        for (mut cur, out) in [(self.waiting, &mut waiting), (self.oldest, &mut lru)] {
            while cur != NONE && out.len() < limit {
                if !add(&mut seen, &mut order, &mut charged, work, cur, depth) {
                    return None;
                }
                out.push(cur);
                cur = self.block(cur).newer;
            }
        }
        for ks in keys {
            for &k in ks {
                let Some(at) = self.find(k) else {
                    continue;
                };
                if !add(&mut seen, &mut order, &mut charged, work, at, depth) {
                    return None;
                }
            }
        }
        let (mut sweep_slots, mut sweep_all_dead, mut sweep_partial_dead) = (
            Vec::<Option<u32>>::new(),
            Vec::<u32>::new(),
            Vec::<u32>::new(),
        );
        if self.to_visit > 0 && budget > 0 {
            let pass1 = (self.to_visit as usize).min(budget);
            let (p1_start, p1_end) = (self.cursor, self.cursor + self.to_visit);
            let pass2 = if pass1 < budget && !self.gone.is_empty() {
                (self.span as usize).min(budget - pass1)
            } else {
                0
            };
            let total_rem = self.to_visit as usize
                + if self.gone.is_empty() {
                    0
                } else {
                    self.span as usize
                };
            let full_sweep = pass1 + pass2 >= total_rem;
            sweep_slots.reserve(pass1 + pass2 + usize::from(!full_sweep));
            let mut push_sweep = |at: Option<u32>| -> bool {
                let Some(at) = at else {
                    sweep_slots.push(None);
                    return true;
                };
                let b = self.block(at);
                if b.after != FREE
                    && !b.unheld()
                    && b.group != NONE
                    && !seen.contains_key(&at)
                    && !charged.contains(&at)
                {
                    let cost = self.groups[b.group as usize].len().max(1);
                    if work.saturating_add(cost) > cap {
                        return false;
                    }
                    *work += cost;
                    charged.insert(at);
                }
                let (dead, all_dead) = self.has_dead(b);
                if dead {
                    if all_dead {
                        sweep_all_dead.push(at);
                    } else {
                        sweep_partial_dead.push(at);
                    }
                    sweep_slots.push(Some(at));
                } else {
                    sweep_slots.push(None);
                }
                true
            };
            for k in 0..pass1 {
                if !push_sweep(Some(p1_start + k as u32)) {
                    return None;
                }
            }
            for k in 0..pass2 {
                let at = k as u32;
                if !push_sweep((!(p1_start..p1_end).contains(&at)).then_some(at)) {
                    return None;
                }
            }
            if !full_sweep && !push_sweep(None) {
                return None;
            }
        }
        for at in sweep_all_dead {
            if !add(&mut seen, &mut order, &mut charged, work, at, depth) {
                return None;
            }
        }
        for at in sweep_partial_dead {
            if !add(&mut seen, &mut order, &mut charged, work, at, 1) {
                return None;
            }
        }
        for &k in probes {
            let Some(at) = self.find(k) else {
                continue;
            };
            if !add(&mut seen, &mut order, &mut charged, work, at, 1) {
                return None;
            }
        }
        let mut listed = vec![false; order.len()];
        for &at in waiting.iter().chain(&lru) {
            listed[seen[&at] as usize] = true;
        }
        for (id, &at) in order.iter().enumerate() {
            let b = self.block(at);
            if b.older != UNLISTED && !listed[id] {
                if b.waits() { &mut waiting } else { &mut lru }.push(at);
            }
        }
        let mut old_to_new = FxHashMap::<u32, u32>::default();
        for (slot, entry) in sweep_slots.iter().enumerate() {
            if let Some(old_id) = *entry {
                old_to_new.insert(old_id, slot as u32);
            }
        }
        let mut next_slot = sweep_slots.len() as u32;
        for &old_id in &order {
            old_to_new.entry(old_id).or_insert_with(|| {
                let id = next_slot;
                next_slot += 1;
                id
            });
        }
        let total_slots = next_slot as usize;
        let mut sim = Self::new(self.bound);
        sim.placements = self.placements;
        sim.blocks = order.len();
        sim.span = total_slots as u32;
        sim.to_visit = sweep_slots.len() as u32;
        if total_slots == 0 {
            return Some(sim);
        }
        let mut place_map = FxHashMap::<u16, u16>::default();
        let mut map_place = |sim: &mut Self, p: u16| -> u16 {
            *place_map.entry(p).or_insert_with(|| {
                let (id, w) = (sim.workers.len() as u16, self.workers[p as usize]);
                sim.workers.push(w);
                if id as usize / 64 == sim.live.len() {
                    sim.live.push(0);
                }
                if self.is_live(p) {
                    sim.live[id as usize / 64] |= 1 << (id % 64);
                    sim.places.insert(w, id);
                } else {
                    sim.clearing.push(id);
                }
                id
            })
        };
        let alloc = if total_slots < CHUNK {
            total_slots.next_power_of_two().max(FIRST)
        } else {
            total_slots.div_ceil(CHUNK) * CHUNK
        };
        let mut blocks = vec![Block::BLANK; alloc];
        for &old_id in &order {
            let new_id = old_to_new[&old_id];
            let b = *self.block(old_id);
            let (lone, group) = if b.unheld() {
                (NOBODY, NONE)
            } else if b.group == NONE {
                (map_place(&mut sim, b.lone), NONE)
            } else {
                let g = self.groups[b.group as usize]
                    .iter()
                    .map(|&p| map_place(&mut sim, p))
                    .collect();
                sim.groups.push(g);
                (NOBODY, (sim.groups.len() - 1) as u32)
            };
            sim.maps[map_of(b.key)].insert(Halves::of(b.key), new_id);
            let before = old_to_new.get(&b.before).copied().unwrap_or(NONE);
            blocks[new_id as usize] = Block {
                before,
                older: UNLISTED,
                newer: UNLISTED,
                group,
                lone,
                ..b
            };
        }
        sim.chunks
            .extend(blocks.chunks(CHUNK).map(|c| c.to_vec().into_boxed_slice()));
        for &old_id in &lru {
            sim.link_newest(old_to_new[&old_id]);
        }
        for &old_id in waiting.iter().rev() {
            sim.link_waiting(old_to_new[&old_id]);
        }
        Some(sim)
    }

    /// The workers the record holds a place for.
    pub fn held(&self) -> impl Iterator<Item = WorkerId> + '_ {
        self.places.keys().copied()
    }

    /// A worker told gone that comes back under the same id starts with nothing.
    pub fn forget(&mut self, worker: WorkerId) {
        let Some(place) = self.places.remove(&worker) else {
            return;
        };
        self.live[place as usize / 64] &= !(1 << (place % 64));
        self.gone.push(place);
        if self.to_visit == 0 {
            self.begin_pass();
        }
    }

    /// Returns the steps taken: fewer than `budget` where nothing waits.
    pub fn sweep(&mut self, budget: usize) -> usize {
        let mut steps = 0;
        while steps < budget {
            if (self.waiting != NONE || self.placements > self.bound) && self.forget_one(NONE, NONE)
            {
                steps += 1;
                continue;
            }
            if self.to_visit == 0 {
                break;
            }
            self.clear_next();
            steps += 1;
        }
        steps
    }

    fn block(&self, at: u32) -> &Block {
        &self.chunks[at as usize / CHUNK][at as usize % CHUNK]
    }

    fn block_mut(&mut self, at: u32) -> &mut Block {
        &mut self.chunks[at as usize / CHUNK][at as usize % CHUNK]
    }

    fn find(&self, key: u64) -> Option<u32> {
        self.maps[map_of(key)].get(&Halves::of(key)).copied()
    }

    fn is_live(&self, place: u16) -> bool {
        self.live[place as usize / 64] >> (place % 64) & 1 == 1
    }

    fn holders<'a>(&'a self, block: &'a Block) -> &'a [u16] {
        match block.group {
            NONE => slice::from_ref(&block.lone),
            group => &self.groups[group as usize],
        }
    }

    fn passes(&self, block: &Block, ask: Ask<'_>) -> bool {
        let holders = self.holders(block);
        match ask {
            Ask::Any => true,
            Ask::Holds(place) => holders.contains(&place),
            Ask::Among(usable) => holders.iter().any(|&place| {
                place != NOBODY && self.is_live(place) && usable(self.workers[place as usize])
            }),
            // Between two sweeps of leavers every holder is of the pool.
            Ask::Live if self.clearing.is_empty() && self.gone.is_empty() => {
                holders.first().is_some_and(|&place| place != NOBODY)
            }
            Ask::Live => holders
                .iter()
                .any(|&place| place != NOBODY && self.is_live(place)),
        }
    }

    fn probe(&self, keys: &[u64], at: usize, ask: Ask<'_>) -> Option<u32> {
        let block = self.find(keys[at])?;
        self.passes(self.block(block), ask).then_some(block)
    }

    fn depth(&self, keys: &[u64], within: usize, ask: Ask<'_>) -> (usize, u32) {
        let Some(last) = within.checked_sub(1) else {
            return (0, NONE);
        };
        if let Some(block) = self.probe(keys, last, ask) {
            return (within, block);
        }
        let (mut low, mut high, mut found) = (0, last, NONE);
        while low < high {
            let middle = low + (high - low) / 2;
            match self.probe(keys, middle, ask) {
                Some(block) => {
                    low = middle + 1;
                    found = block;
                }
                None => high = middle,
            }
        }
        (low, found)
    }

    #[inline(always)]
    fn place_of(&mut self, worker: WorkerId) -> Option<u16> {
        if let Some(&place) = self.places.get(&worker) {
            return Some(place);
        }
        let place = match self.free_places.pop() {
            Some(place) => {
                self.workers[place as usize] = worker;
                place
            }
            None => {
                let place = u16::try_from(self.workers.len()).ok()?;
                if place == NOBODY {
                    return None;
                }
                self.workers.push(worker);
                if place as usize / 64 == self.live.len() {
                    self.live.push(0);
                }
                place
            }
        };
        self.live[place as usize / 64] |= 1 << (place % 64);
        self.places.insert(worker, place);
        Some(place)
    }

    fn add(&mut self, at: u32, place: u16) -> bool {
        let block = *self.block(at);
        if block.group != NONE {
            let group = &mut self.groups[block.group as usize];
            if group.contains(&place) {
                return false;
            }
            group.push(place);
            return true;
        }
        if block.lone == place {
            return false;
        }
        if block.lone == NOBODY {
            self.block_mut(at).lone = place;
            return true;
        }
        let group = match self.free_groups.pop() {
            Some(group) => group,
            None => {
                self.groups.push(Vec::new());
                (self.groups.len() - 1) as u32
            }
        };
        self.groups[group as usize].extend([block.lone, place]);
        let block = self.block_mut(at);
        block.group = group;
        block.lone = NOBODY;
        true
    }

    /// `None` past the entries a link can name, never for a key that stands.
    #[inline(always)]
    fn take(&mut self, key: u64, before: u32, place: u16, tick: u16) -> Option<(u32, bool)> {
        let vacant = match self.maps[map_of(key)].entry(Halves::of(key)) {
            Entry::Occupied(held) => return Some((*held.get(), false)),
            Entry::Vacant(vacant) => vacant,
        };
        let at = if self.free == NONE {
            if self.span == UNLISTED {
                return None;
            }
            let span = self.span as usize;
            if span.is_multiple_of(CHUNK) {
                let room = if span == 0 { FIRST } else { CHUNK };
                self.chunks
                    .push(vec![Block::BLANK; room].into_boxed_slice());
            } else if span < CHUNK {
                let first = self.chunks.first_mut();
                if let Some(first) = first.filter(|first| first.len() == span) {
                    let mut grown = mem::take(first).into_vec();
                    grown.resize(span * 2, Block::BLANK);
                    *first = grown.into_boxed_slice();
                }
            }
            self.span += 1;
            self.span - 1
        } else {
            let at = self.free;
            self.free = self.chunks[at as usize / CHUNK][at as usize % CHUNK].before;
            at
        };
        vacant.insert(at);
        *self.block_mut(at) = Block {
            key,
            before,
            after: 0,
            lone: place,
            touched: tick,
            ..Block::BLANK
        };
        self.blocks += 1;
        if before != NONE {
            let block = self.block_mut(before);
            block.after += 1;
            if block.after == 1 && block.older != UNLISTED {
                self.unlink(before);
            }
        }
        Some((at, true))
    }

    fn link_newest(&mut self, at: u32) {
        let newest = mem::replace(&mut self.newest, at);
        let block = self.block_mut(at);
        block.older = newest;
        block.newer = NONE;
        if newest == NONE {
            self.oldest = at;
        } else {
            self.block_mut(newest).newer = at;
        }
    }

    fn link_oldest(&mut self, at: u32) {
        let oldest = mem::replace(&mut self.oldest, at);
        let block = self.block_mut(at);
        block.newer = oldest;
        block.older = NONE;
        if oldest == NONE {
            self.newest = at;
        } else {
            self.block_mut(oldest).older = at;
        }
    }

    fn unlink(&mut self, at: u32) {
        let block = self.block_mut(at);
        let older = mem::replace(&mut block.older, UNLISTED);
        let newer = mem::replace(&mut block.newer, UNLISTED);
        if older == NONE {
            self.oldest = newer;
        } else {
            self.block_mut(older).newer = newer;
        }
        if newer == NONE {
            self.newest = older;
        } else {
            self.block_mut(newer).older = older;
        }
    }

    fn link_waiting(&mut self, at: u32) {
        let first = mem::replace(&mut self.waiting, at);
        let block = self.block_mut(at);
        block.older = NONE;
        block.newer = first;
        if first != NONE {
            self.block_mut(first).older = at;
        }
    }

    fn unlink_waiting(&mut self, at: u32) {
        let block = self.block_mut(at);
        let older = mem::replace(&mut block.older, UNLISTED);
        let newer = mem::replace(&mut block.newer, UNLISTED);
        if older == NONE {
            self.waiting = newer;
        } else {
            self.block_mut(older).newer = newer;
        }
        if newer != NONE {
            self.block_mut(newer).older = older;
        }
    }

    fn touch(&mut self, at: u32) {
        if self.newest == at {
            return;
        }
        if self.block(at).older != UNLISTED {
            self.unlink(at);
        }
        self.link_newest(at);
    }

    fn end_at(&mut self, at: u32, tick: u16) {
        self.touch(at);
        self.block_mut(at).touched = tick;
    }

    fn stamp(&mut self, at: u32, stamp: u64) {
        if at == NONE {
            return;
        }
        let stands = self.stamps.len() == self.chunks.len()
            && self.stamps.first().map(|first| first.len())
                == self.chunks.first().map(|first| first.len());
        if !stands {
            self.fit_stamps();
        }
        let place = &mut self.stamps[at as usize / CHUNK][at as usize % CHUNK];
        if stamp >= self.latest_stamp {
            self.latest_stamp = stamp;
        } else {
            let behind = self.latest_stamp - stamp;
            if behind >= u64::from(STAMP_LEFT) {
                return;
            }
            if *place & STAMP_LEFT != 0 {
                let existing_age = (self.latest_stamp as u32).wrapping_sub(*place) & STAMP_CLOCK;
                if behind >= u64::from(existing_age) {
                    return;
                }
            }
        }
        *place = STAMP_LEFT | (stamp as u32 & STAMP_CLOCK);
    }

    fn clear_stamp(&mut self, at: u32) {
        let stamps = self.stamps.get_mut(at as usize / CHUNK);
        if let Some(stamp) = stamps.and_then(|stamps| stamps.get_mut(at as usize % CHUNK)) {
            *stamp = 0;
        }
    }

    #[cold]
    #[inline(never)]
    fn fit_stamps(&mut self) {
        for (at, chunk) in self.chunks.iter().enumerate() {
            match self.stamps.get_mut(at) {
                Some(stamps) if stamps.len() == chunk.len() => {}
                Some(stamps) => {
                    let mut grown = mem::take(stamps).into_vec();
                    grown.resize(chunk.len(), 0);
                    *stamps = grown.into_boxed_slice();
                }
                None => self.stamps.push(vec![0; chunk.len()].into_boxed_slice()),
            }
        }
    }

    /// A block that none follows stops the step where it is `own` (the block a write's worker was
    /// sent), as at `keep`.
    fn forget_one(&mut self, keep: u32, own: u32) -> bool {
        let at = if self.waiting == NONE {
            self.oldest
        } else {
            debug_assert_ne!(self.waiting, keep, "a write's block is an end as it runs");
            self.take_waiting()
        };
        if at == NONE || at == keep {
            return false;
        }
        if self.block(at).after == 0 {
            if at == own {
                return false;
            }
            self.drop_block(at, keep);
        } else {
            self.unlink(at);
        }
        true
    }

    #[cold]
    #[inline(never)]
    fn take_waiting(&mut self) -> u32 {
        let at = self.waiting;
        self.unlink_waiting(at);
        at
    }

    fn make_room(&mut self, need: usize, keep: u32, own: u32) {
        let mut steps = 2 * need + 8;
        while steps != 0 && self.placements + need > self.bound && self.forget_one(keep, own) {
            steps -= 1;
        }
    }

    fn drop_block(&mut self, at: u32, keep: u32) {
        let block = *self.block(at);
        debug_assert_eq!(block.after, 0, "a block that others follow stays");
        if block.older != UNLISTED {
            self.unlink(at);
        }
        self.maps[map_of(block.key)].remove(&Halves::of(block.key));
        if block.group == NONE {
            self.placements -= usize::from(block.lone != NOBODY);
        } else {
            let group = &mut self.groups[block.group as usize];
            self.placements -= group.len();
            if group.capacity() > POOLED {
                *group = Vec::new();
            } else {
                group.clear();
            }
            self.free_groups.push(block.group);
        }
        *self.block_mut(at) = Block {
            before: self.free,
            ..Block::BLANK
        };
        self.free = at;
        self.blocks -= 1;
        // The place keeps no stamp: the block made there next was not written at that instant.
        self.clear_stamp(at);
        if block.before == NONE {
            return;
        }
        let before = self.block_mut(block.before);
        before.after -= 1;
        if before.after != 0 || block.before == keep {
            return;
        }
        let (unheld, listed) = (before.unheld(), before.older != UNLISTED);
        if unheld {
            if listed {
                self.unlink(block.before);
            }
            self.link_waiting(block.before);
        } else if !listed {
            self.link_oldest(block.before);
        }
    }

    fn begin_pass(&mut self) {
        mem::swap(&mut self.clearing, &mut self.gone);
        self.cursor = 0;
        self.to_visit = self.span;
        if self.to_visit == 0 {
            self.end_pass();
        }
    }

    fn end_pass(&mut self) {
        self.free_places.append(&mut self.clearing);
        if !self.gone.is_empty() {
            self.begin_pass();
        }
    }

    fn clear_next(&mut self) {
        debug_assert_eq!(self.waiting, NONE, "the sweep takes what waits first");
        let at = self.cursor;
        self.cursor += 1;
        self.to_visit -= 1;
        let block = *self.block(at);
        if block.after != FREE {
            if block.group == NONE {
                if block.lone != NOBODY && !self.is_live(block.lone) {
                    self.block_mut(at).lone = NOBODY;
                    self.placements -= 1;
                }
            } else {
                let mut group = mem::take(&mut self.groups[block.group as usize]);
                let held = group.len();
                group.retain(|&place| self.is_live(place));
                self.placements -= held - group.len();
                if group.len() < 2 {
                    self.free_groups.push(block.group);
                    let lone = group.first().copied().unwrap_or(NOBODY);
                    let block = self.block_mut(at);
                    (block.lone, block.group) = (lone, NONE);
                } else {
                    if group.capacity() > 2 * group.len() {
                        group.shrink_to_fit();
                    }
                    self.groups[block.group as usize] = group;
                }
            }
            // No block waits while the pass visits, so one the visit leaves with no worker and no
            // follower is an end of the list, and goes at once.
            if self.block(at).waits() {
                self.drop_block(at, NONE);
            }
        }
        if self.to_visit == 0 {
            self.end_pass();
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/tracking/prefix_predictor/tests.rs"]
pub(crate) mod tests;
