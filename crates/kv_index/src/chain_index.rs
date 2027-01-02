//! A run-compressed KV index: the event-driven prefix index as a tree of runs with per-run
//! worker coverage bitsets, lock-free and allocation-free for readers, bounded in memory.
//!
//! For a request given as its per-block content hashes it answers how many leading blocks each
//! worker holds: the worker stored, at every position up to there, the block on the request's
//! chain. Engine events (stored / removed / cleared, keyed by the engine's block hashes) feed
//! it; the per-worker block map is owned by the gateway's event monitor. Results are checked
//! against [`ReferenceIndexer`](crate::ReferenceIndexer) by `tests/exactness_chain.rs` (including
//! evictions that leave holes) and, under concurrent lanes, by `tests/concurrency_chain.rs`.
//!
//! - A **run** is a maximal stretch of consecutive positions on one chain whose set of holding
//!   workers is the same at every position: one content hash per position, one coverage bit per
//!   worker. A run's children continue it with different next blocks. A store appends to a run
//!   or adds a child; a divergence or a coverage change splits a run into a prefix and a suffix;
//!   positions never move except by a split, which forwards them. Coverage is uniform within a
//!   run, so a worker that evicts a block mid-chain stops covering that piece and a lookup stops
//!   there for that worker only: holes are exact.
//! - A **lookup** walks from the root comparing the request's hashes against each run (one
//!   compare loop per run) and ANDing the alive set with the run's coverage; a worker that drops
//!   out scores the position where it dropped. Readers take no locks, allocate nothing but the
//!   result map and write no memory: runs, hash arrays and child tables live in an arena
//!   addressed by integer ids, and a run's window `(hash array, base, length, children)` is read
//!   under a seqlock version checked again after the hashes, coverage and child entry are read,
//!   so a split, growth, unlink or reuse of the run is atomic to a reader.
//! - **Writers** (the event lanes, one per engine worker) lock one run at a time, plus its
//!   parent while unlinking an empty run. A decode extension of the worker's own leaf appends in
//!   place. A split shares the hash array between prefix and suffix and leaves a forwarding
//!   record, so map entries written before it still resolve and other lanes' maps stay untouched.
//! - **Memory is recycled**: headers, hash arrays (reference-counted across the runs a split
//!   leaves sharing one) and child tables return to free lists; a run id carries a generation so
//!   a stale child entry or forwarding record to a reused id is recognised. Children are an
//!   open-addressing table (linear probing, tombstones, rebuilt at 3/4 load).
//!
//! Engine hashes: the index trusts the engine's parent pointers and block identities. Maps are
//! per worker, so one engine reusing a hash cannot corrupt another worker's view. The index carries
//! one engine hash per distinct block (the first holder's) in an array parallel to the content
//! hashes. The engine hash is a chain hash (of the parent's hash and the block's content), so a
//! store could match a run by one hash; a wrong content under a right one would then move other
//! workers' scores, so `match_run` compares every content. A store that meets such a content in
//! a run (`landing_mismatches`) is placed by content from there on. A worker whose engine names the
//! same content by other hashes (`engine_conflicts` in the stats) is matched by content too; its
//! own hashes key its lane map.
//!
//! The index assumes one engine hash per worker per (parent, content) position. A second name
//! for a position the worker holds (a twin) is filed onto that position and counted, not stored
//! twice: the position goes when its first name is removed, while the twin stays in the lane map
//! with the generation of its run. A store under it then cuts the run at the parent and goes on
//! after it (`store_in_run`), or finds no parent once the run is gone. The reference indexer keeps
//! a position until its last name goes, so under twins the index holds at most what the reference
//! holds and never scores a worker above it (the exactness suite's twins test). The normalizer
//! guarantees one name per position for vLLM, whose hash is the chain hash, so the count stays
//! zero in the gateway. A lane-map slot carries its key, so a probe is settled in the map with
//! no read into the index per block.
//!
//! Memory: a chain's content and engine hashes sit in two arrays of 8-byte words shared by every
//! worker holding the chain, sized by `capacity_for` (~12.5% slack) and `array_class`, behind
//! one header word if the pair fits a chunk, else two: 16 bytes/block full, about
//! 22 at runs a dozen blocks long; plus a 48-byte run header, the coverage words and a child
//! table per branching run, against a 12-byte compact (16-byte wide) lane-map slot per held block.
//! The arena takes whole 8 MiB chunks from the process allocator and keeps every chunk once
//! taken: `arena_chunk_bytes` moves in chunk steps, `arena_bytes` with the blocks.
//!
//! Limits: an allocation never crosses an arena chunk, so a run's child table and each hash
//! array fit one chunk. The largest table is 2^18 slots (the next doubling asks two words more
//! than a chunk); it cannot grow, so it takes live children up to the three-quarters load and is
//! rebuilt at its size once an eighth of it is tombstones: a run holds at most 196,608 children,
//! and a probe for an absent one still ends at an empty slot. A run holds at most 815,559 blocks
//! (a 917,504-word array). A store that would pass either cap, or meets the end of the arena or
//! of the run slab, is declined from the block that would pass it: `ApplyError::ArenaCapReached`
//! carries the leading blocks placed before it (held as any store's), and `cap_refusals` counts
//! it. The engine keeps the rest; the index does not route by them.

use std::{
    collections::BTreeSet,
    hash::{BuildHasher, RandomState},
    sync::{
        atomic::{fence, AtomicIsize, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering},
        Arc, OnceLock,
    },
};

use crossbeam_queue::SegQueue;
use crossbeam_utils::CachePadded;
use dashmap::{mapref::entry::Entry, DashMap};
use parking_lot::{Mutex, MutexGuard};
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};

use crate::{
    block::{
        chain_prefix_hash, ApplyError, ContentHash, OverlapScores, SequenceHash, StoredBlock,
        WorkerIdExhausted,
    },
    lane_map::{Reborn, Twin},
    prefetch::prefetch_read,
};

mod arena;
mod pair;
mod slab;
#[cfg(test)]
#[path = "../tests/unit/chain_index/tests.rs"]
pub(crate) mod tests;
mod walk;

use arena::*;
use pair::*;
use slab::*;

const ROOT_SHARDS: u32 = 512;
const ROOT_STRIPE_BITS: usize = 32;
const ROOT_NONEMPTY_WORDS: usize = (ROOT_SHARDS as usize) / ROOT_STRIPE_BITS;
const ROOT_NONEMPTY_SEQ: u64 = 1 << ROOT_STRIPE_BITS;
const ROOT_TAG: u32 = 1 << 31;
const ROOT_MASK: u32 = ROOT_SHARDS - 1;
const ROOT: u32 = ROOT_TAG;
const _: () = assert!(
    ROOT_SHARDS.is_power_of_two()
        && ROOT_SHARDS >= ROOT_STRIPE_BITS as u32
        && RUN_DIR * RUN_CHUNK < ROOT_TAG as usize
);

#[inline]
const fn is_root(run_id: u32) -> bool {
    run_id >= ROOT_TAG
}

#[inline]
const fn root_id(idx: u32) -> u32 {
    ROOT_TAG + idx
}

#[inline]
const fn root_index(run_id: u32) -> usize {
    (run_id & ROOT_MASK) as usize
}
/// "No table" / "no array": word 0 of the arena is never handed out.
const NONE: u32 = 0;
/// Forwarding target of blocks whose last holder evicted them: nowhere.
const GONE: u32 = u32::MAX;
/// A table slot whose child was unlinked.
const TOMB: u64 = u64::MAX;
const RUN_CHUNK_BITS: u32 = 10;
const RUN_CHUNK: usize = 1 << RUN_CHUNK_BITS;
const RUN_DIR: usize = 1 << 16;
const WORD_CHUNK_BITS: u32 = 20;
const WORD_CHUNK: usize = 1 << WORD_CHUNK_BITS;
const WORD_DIR: usize = 1 << 12;
const FINE_ARRAY_CLASSES: usize = 7;
const SMALL_ARRAY_CLASSES: usize = FINE_ARRAY_CLASSES + 12;
const ARRAY_CLASSES: usize = SMALL_ARRAY_CLASSES + 4 * 13;
const ARRAY_FIT_SPAN: usize = 4;
const MIN_TABLE_SLOTS: usize = 2;
const TABLE_CLASSES: usize = 27;
const MAX_WORDS: usize = 16;
pub(crate) const DEFAULT_MAX_WORKERS: usize = 256;
const MAX_PARTIAL: usize = MAX_WORDS * 64;
const PARTIAL_CAP: usize = 16;
/// One-way latch set on `RunSlab::live_words` once any real `child_key` collision occurs.
const COLLISION_BIT: usize = 1 << (usize::BITS - 1);

enum Hop {
    Next(BlockRef, u32),
    Here(u32),
    Gone,
}

pub use crate::lane_map::{BlockRef, ChainBlockMap};

/// Memory and shape counters, as the replay harness reports them and the gateway exports them.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChainIndexStats {
    pub runs_allocated: usize,
    pub runs_free: usize,
    pub runs_live: usize,
    pub blocks_live: usize,
    pub arena_bytes: usize,
    pub arena_free_bytes: usize,
    pub arena_chunk_bytes: usize,
    pub header_bytes: usize,
    pub slab_bytes: usize,
    pub engine_conflicts: usize,
    pub cap_refusals: usize,
    pub landing_mismatches: usize,
    pub moved_hashes: usize,
    pub splits_by_branch: usize,
    pub splits_by_hole: usize,
    pub splits_by_mid_run_store: usize,
    pub splits_by_prefix_holders: usize,
    pub runs_died: usize,
    pub partial_entries: usize,
    pub max_partials: usize,
    pub child_entries: usize,
    pub child_tombstones: usize,
}

#[derive(Clone, Copy)]
enum SplitCause {
    Hole,
    MidRunStore,
}

#[derive(Default)]
struct WorkerRegistry {
    names: Vec<Option<Arc<str>>>,
    free: Vec<u32>,
}

pub(crate) type SharedNonempty = CachePadded<AtomicUsize>;

/// `blocks` is this worker's own count; `distinct` and `runs_died` track acting-lane deltas and
/// carry across id reuse, so only sums across workers are meaningful.
#[derive(Default)]
struct WorkerCounters {
    blocks: AtomicUsize,
    distinct: AtomicIsize,
    runs_died: AtomicUsize,
}

/// Index of the KV cache blocks each worker holds, which scores a request by the leading blocks
/// each worker has.
#[repr(C)]
pub struct ChainIndex {
    arena: WordArena,
    slab: RunSlab,
    roots: Box<[CachePadded<RootSlot>; ROOT_SHARDS as usize]>,
    /// Drawn per index so that content hashes, which requests control, pick no slot or root shard.
    child_key_xor: u64,
    child_key_mul: u64,
    words: usize,
    worker_counters: Box<[CachePadded<WorkerCounters>]>,
    max_workers: usize,
    worker_to_id: DashMap<Arc<str>, u32, FxBuildHasher>,
    ids_reused: AtomicU64,
    /// Stripes of 32 root shards: low 32 bits are occupancy, high 32 bits count 0->1 transitions.
    root_nonempty: Box<[CachePadded<AtomicU64>; ROOT_NONEMPTY_WORDS]>,
    /// Shared across a `ShardedChainIndex` (`None` standalone): counts non-empty root shards.
    shared_nonempty: Option<Arc<SharedNonempty>>,
    registry: CachePadded<Mutex<WorkerRegistry>>,
    engine_conflicts: AtomicUsize,
    #[cfg(test)]
    walks_resumed: AtomicUsize,
    cap_refusals: AtomicUsize,
    landing_mismatches: AtomicUsize,
    moved_hashes: AtomicUsize,
    splits_branch: AtomicUsize,
    splits_hole: AtomicUsize,
    splits_mid_run: AtomicUsize,
    splits_prefix_holders: AtomicUsize,
}

impl Default for ChainIndex {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy)]
enum Holding {
    Full,
    Inline(usize),
    Partial { slot: usize, cutoff: usize },
    None,
}

impl Holding {
    #[inline]
    fn held(self, len: usize) -> usize {
        match self {
            Self::Full => len,
            Self::Inline(cutoff) | Self::Partial { cutoff, .. } => cutoff,
            Self::None => 0,
        }
    }
}

#[derive(Clone, Copy)]
struct RunState<'a> {
    run: &'a Run,
    coverage: Coverage<'a>,
    len: usize,
    partials: u32,
}

impl<'a> RunState<'a> {
    #[inline]
    fn read(run: &'a Run, coverage: Coverage<'a>) -> Self {
        Self {
            run,
            coverage,
            len: run.len(),
            partials: run.partials.load(Ordering::Relaxed),
        }
    }
}

enum Walk {
    /// Every block placed; carries the mismatches whose destinations placed blocks.
    Done(usize),
    Restart(Mismatches),
    NoParent,
    /// From `store_walk_locked`, the mismatches whose destinations placed blocks before the cap;
    /// `store_walk` turns it into the leading blocks placed (0 if writing cleared the worker).
    AtCap(usize),
}

struct AtCap;

enum Plan {
    Skip(usize, usize),
    Descend(u32, u32),
    InsertAt(usize),
    Collided,
    Lock,
}

enum Claim {
    Inserted,
    Exists(u32, u32),
    Full,
    Changed,
}

enum InRun<'b> {
    Done,
    /// The run was not compared as it is now: look again, without its lock.
    Again,
    Continue(&'b [StoredBlock]),
    ContinueAt(&'b [StoredBlock], usize, bool),
    MoveTo(u32, u32),
    AtCap,
}

#[derive(Clone, Copy)]
struct Placed {
    run: u32,
    offset: u32,
    start: usize,
    count: usize,
    /// How many of these blocks, from the first on, the worker held before the store.
    held: usize,
    conflicts: usize,
}

enum InlineTwo<T: Copy> {
    Empty,
    One(T),
    Two([T; 2]),
    Many(Vec<T>),
}

type PendingRuns = InlineTwo<Placed>;
type FreedRuns = InlineTwo<u32>;
/// A parent's name and place, and the generation of its run where the name is a twin.
type Origin = (SequenceHash, BlockRef, Option<u32>);
type Span<'a> = (BlockRef, &'a [StoredBlock]);

const fn step(b: BlockRef, i: usize) -> BlockRef {
    BlockRef {
        run: b.run,
        offset: b.offset + i as u32,
    }
}

#[cold]
#[inline(never)]
fn spill_two<T>(first: T, second: T, third: T) -> Vec<T> {
    let mut many = Vec::with_capacity(4);
    many.push(first);
    many.push(second);
    many.push(third);
    many
}

impl<T: Copy> InlineTwo<T> {
    #[inline]
    fn push(&mut self, item: T) {
        match self {
            Self::Empty => *self = Self::One(item),
            Self::One(first) => *self = Self::Two([*first, item]),
            Self::Two([first, second]) => *self = Self::Many(spill_two(*first, *second, item)),
            Self::Many(many) => many.push(item),
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<T> {
        match self {
            Self::Many(many) => many.pop(),
            _ => {
                let (next, out) = match *self {
                    Self::One(first) => (Self::Empty, Some(first)),
                    Self::Two([first, second]) => (Self::One(first), Some(second)),
                    _ => return None,
                };
                *self = next;
                out
            }
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Empty => &[],
            Self::One(one) => std::slice::from_ref(one),
            Self::Two(two) => two,
            Self::Many(many) => many,
        }
    }

    #[inline]
    fn drain_into(&mut self, mut sink: impl FnMut(T)) {
        match self {
            Self::Empty => {}
            Self::One(first) => {
                let first = *first;
                *self = Self::Empty;
                sink(first);
            }
            Self::Two([first, second]) => {
                let (first, second) = (*first, *second);
                *self = Self::Empty;
                sink(first);
                sink(second);
            }
            Self::Many(many) => {
                for item in many.drain(..) {
                    sink(item);
                }
            }
        }
    }
}

/// What a store's compare with a run found, from the store's place in it to `end`, in array `block`.
#[derive(Clone, Copy)]
struct Compared {
    block: u32,
    end: u32,
    matched: usize,
    /// How many of the matched blocks have other engine hashes in the run.
    conflicts: usize,
    /// The next block has its engine hash in the run, with another content.
    mismatch: bool,
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum WalkPoint {
    AfterDescend,
    BeforeInsertChild,
    BeforeConfirm,
}

#[cfg(test)]
type WalkHook = Box<dyn FnMut(WalkPoint)>;

#[cfg(test)]
std::thread_local! {
    static WALK_HOOK: std::cell::RefCell<Option<WalkHook>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn hit_walk_hook(point: WalkPoint) {
    WALK_HOOK.with(|slot| {
        if let Some(hook) = slot.borrow_mut().as_mut() {
            hook(point);
        }
    });
}

/// Mismatches met during one walk: bit 0 is pending on the child just entered; upper bits are those
/// whose destination run placed blocks.
#[derive(Clone, Copy, Default)]
struct Mismatches(usize);

impl Mismatches {
    #[inline]
    fn defer(&mut self, mismatch: bool) {
        self.0 |= usize::from(mismatch);
    }

    #[inline]
    fn accept(&mut self) {
        self.0 += self.0 & 1;
    }

    #[inline]
    fn landed(self) -> usize {
        self.0 >> 1
    }
}

#[inline]
fn leading_same_contents(stored: &[StoredBlock], slots: &[AtomicU64]) -> usize {
    let len = stored.len().min(slots.len());
    let same = |(block, slot): (&StoredBlock, &AtomicU64)| {
        block.content_hash.0 == slot.load(Ordering::Relaxed)
    };
    let (blocks, rest_blocks) = stored[..len].as_chunks::<8>();
    let (words, rest_words) = slots[..len].as_chunks::<8>();
    let mut matched = 0;
    for (blocks, words) in blocks.iter().zip(words) {
        if let Some(pos) = blocks.iter().zip(words).position(|pair| !same(pair)) {
            return matched + pos;
        }
        matched += 8;
    }
    matched
        + rest_blocks
            .iter()
            .zip(rest_words)
            .take_while(|&pair| same(pair))
            .count()
}

fn engine_conflicts(stored: &[StoredBlock], engines: &[AtomicU64]) -> usize {
    stored
        .iter()
        .zip(engines)
        .filter(|(block, slot)| block.seq_hash.0 != slot.load(Ordering::Relaxed))
        .count()
}

/// Blocks to remove from one run, in order. An offset less `base` is the block's place in the run.
#[derive(Clone, Copy)]
struct Removal<'a> {
    run: u32,
    generation: u32,
    base: u32,
    blocks: &'a [u64],
}

/// A place as one word: words sort by run, then by offset, and cheaper than pairs do.
#[inline]
fn packed(at: BlockRef) -> u64 {
    (u64::from(at.run) << 32) + u64::from(at.offset)
}

#[inline]
fn unpacked(word: u64) -> BlockRef {
    BlockRef {
        run: (word >> 32) as u32,
        offset: word as u32,
    }
}

impl ChainIndex {
    /// An index for up to 256 workers.
    pub fn new() -> Self {
        Self::with_max_workers(DEFAULT_MAX_WORKERS)
    }

    #[cfg(test)]
    pub(crate) fn lower_arena_cap(&mut self, words: usize) {
        self.arena.cap_words = words;
    }

    #[cfg(test)]
    pub(crate) fn nonempty_root_count(&self) -> usize {
        self.root_nonempty
            .iter()
            .map(|word| (word.load(Ordering::SeqCst) as u32).count_ones() as usize)
            .sum()
    }

    /// An index for up to `max_workers` interned workers (at most 1024).
    pub fn with_max_workers(max_workers: usize) -> Self {
        Self::with_nonempty(max_workers, None)
    }

    pub(crate) fn with_nonempty(max_workers: usize, nonempty: Option<Arc<SharedNonempty>>) -> Self {
        let max_workers = max_workers.clamp(1, MAX_WORDS * 64);
        let words = max_workers.div_ceil(64);
        let slab = RunSlab::new(words);
        // Reserve slab slot 0 so non-root child ids are non-zero (`table_find` empty sentinel).
        slab.next.store(1, Ordering::Relaxed);
        let _ = slab.chunk(0);
        let roots = Box::new(std::array::from_fn(|id| {
            CachePadded::new(RootSlot::new(root_id(id as u32)))
        }));
        let child_keys = RandomState::new();
        Self {
            arena: WordArena::new(),
            slab,
            roots,
            child_key_xor: child_keys.hash_one(0u64),
            child_key_mul: child_keys.hash_one(1u64) | 1,
            words,
            worker_counters: (0..max_workers)
                .map(|_| CachePadded::new(WorkerCounters::default()))
                .collect(),
            max_workers,
            worker_to_id: DashMap::with_hasher(FxBuildHasher),
            ids_reused: AtomicU64::new(0),
            root_nonempty: Box::new(std::array::from_fn(|_| CachePadded::new(AtomicU64::new(0)))),
            shared_nonempty: nonempty,
            registry: CachePadded::new(Mutex::new(WorkerRegistry::default())),
            engine_conflicts: AtomicUsize::new(0),
            #[cfg(test)]
            walks_resumed: AtomicUsize::new(0),
            cap_refusals: AtomicUsize::new(0),
            landing_mismatches: AtomicUsize::new(0),
            moved_hashes: AtomicUsize::new(0),
            splits_branch: AtomicUsize::new(0),
            splits_hole: AtomicUsize::new(0),
            splits_mid_run: AtomicUsize::new(0),
            splits_prefix_holders: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn count_split(&self, cause: SplitCause) {
        let counter = match cause {
            SplitCause::Hole => &self.splits_hole,
            SplitCause::MidRunStore => &self.splits_mid_run,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    /// A caller replacing a worker under the same name finishes the removal before interning again,
    /// or keeps the id and empties it with [`apply_cleared`](Self::apply_cleared).
    pub fn intern_worker(&self, worker: &str) -> Result<u32, WorkerIdExhausted> {
        if let Some(entry) = self.worker_to_id.get(worker) {
            return Ok(*entry.value());
        }
        let name: Arc<str> = Arc::from(worker);
        match self.worker_to_id.entry(name.clone()) {
            Entry::Occupied(entry) => Ok(*entry.get()),
            Entry::Vacant(entry) => {
                let mut registry = self.registry.lock();
                let id = match registry.free.pop() {
                    Some(id) => {
                        // Counted before the id can hold anything of its new name, as
                        // `live_words` below is published.
                        self.ids_reused.fetch_add(1, Ordering::Release);
                        id
                    }
                    None if registry.names.len() < self.max_workers => {
                        registry.names.push(None);
                        let id = (registry.names.len() - 1) as u32;
                        // Published before the id can hold anything: the worker's first store
                        // comes after this returns.
                        let n = (id as usize / 64 + 1).min(self.words);
                        let _ = self.slab.live_words.try_update(
                            Ordering::Release,
                            Ordering::Relaxed,
                            |c| (c & !COLLISION_BIT < n).then_some((c & COLLISION_BIT) | n),
                        );
                        id
                    }
                    None => return Err(WorkerIdExhausted),
                };
                registry.names[id as usize] = Some(name);
                entry.insert(id);
                Ok(id)
            }
        }
    }

    fn release_worker(&self, worker: u32) {
        // Lock order is name map shard, then registry (as in `intern_worker`): never hold the
        // registry while touching the name map, or an intern and a release deadlock each other.
        let name = {
            let mut registry = self.registry.lock();
            registry
                .names
                .get_mut(worker as usize)
                .and_then(Option::take)
        };
        let Some(name) = name else {
            return;
        };
        self.worker_to_id.remove(&*name);
        self.registry.lock().free.push(worker);
    }

    pub fn worker_id(&self, worker: &str) -> Option<u32> {
        self.worker_to_id.get(worker).map(|entry| *entry.value())
    }

    /// A caller that keeps ids across calls reads this before it reads them and again behind a
    /// lookup; once it moved, any kept id may name another worker.
    pub fn ids_reused(&self) -> u64 {
        self.ids_reused.load(Ordering::Acquire)
    }

    /// Whether no worker holds any block: no root shard has a child, inline or in a table.
    pub fn is_empty(&self) -> bool {
        let mut snapshot = [0u64; ROOT_NONEMPTY_WORDS];
        for (slot, word) in snapshot.iter_mut().zip(&*self.root_nonempty) {
            let val = word.load(Ordering::SeqCst);
            if val as u32 != 0 {
                return false;
            }
            *slot = val;
        }
        // Comparing the full 64-bit word checks the high-half 0->1 counter too, catching a stripe
        // that filled and emptied between reads so no cross-stripe tear can report false empty.
        snapshot
            .iter()
            .zip(&*self.root_nonempty)
            .all(|(&prev, word)| word.load(Ordering::SeqCst) == prev)
    }

    #[inline]
    fn root_for_key(&self, first: u64) -> (u32, u64) {
        let key = self.child_key(0, first);
        ((key >> (64 - ROOT_SHARDS.trailing_zeros())) as u32, key)
    }

    #[inline]
    fn root_for(&self, first: u64) -> u32 {
        self.root_for_key(first).0
    }

    #[inline]
    fn run_and_writer(&self, run_id: u32) -> (&Run, &RunWriter) {
        if is_root(run_id) {
            let root = &self.roots[root_index(run_id)];
            (&root.run.run, &root.writer.0)
        } else {
            self.slab.run_and_writer(run_id)
        }
    }

    #[inline]
    fn run_writer_and_coverage(&self, run_id: u32) -> (&Run, &RunWriter, Option<Coverage<'_>>) {
        if is_root(run_id) {
            let root = &self.roots[root_index(run_id)];
            (&root.run.run, &root.writer.0, None)
        } else {
            let (run, writer, coverage) = self.slab.run_writer_and_coverage(run_id);
            (run, writer, Some(coverage))
        }
    }

    #[inline]
    fn root_stripe(&self, run_id: u32) -> (&AtomicU64, u64) {
        let idx = root_index(run_id);
        (
            &self.root_nonempty[idx / ROOT_STRIPE_BITS],
            1u64 << (idx % ROOT_STRIPE_BITS),
        )
    }

    /// Blocks held across all workers (a block two workers hold counts twice).
    pub fn current_size(&self) -> usize {
        self.worker_counters
            .iter()
            .map(|counters| counters.blocks.load(Ordering::Relaxed))
            .sum()
    }

    /// Distinct blocks held by at least one worker.
    pub fn entry_count(&self) -> usize {
        let total: isize = self
            .worker_counters
            .iter()
            .map(|counters| counters.distinct.load(Ordering::Relaxed))
            .sum();
        total.max(0) as usize
    }

    /// Acquire, paired with `credit`'s release: a reader that sees what an id's next worker stored
    /// also sees [`Self::ids_reused`] moved.
    pub fn worker_block_count(&self, worker: u32) -> usize {
        self.worker_counters
            .get(worker as usize)
            .map_or(0, |counters| counters.blocks.load(Ordering::Acquire))
    }

    fn credit(&self, worker: u32, blocks: usize) {
        if blocks == 0 {
            return;
        }
        self.worker_counters[worker as usize]
            .blocks
            .fetch_add(blocks, Ordering::Release);
    }

    /// `Relaxed` is enough: every write of the count is an add or a take, so a load that reads
    /// a take made behind a credit is ordered behind that credit as well.
    fn debit(&self, worker: u32, blocks: usize) {
        if blocks == 0 {
            return;
        }
        self.worker_counters[worker as usize]
            .blocks
            .fetch_sub(blocks, Ordering::Relaxed);
    }

    fn distinct_add(&self, worker: u32, blocks: usize) {
        if blocks != 0 {
            self.worker_counters[worker as usize]
                .distinct
                .fetch_add(blocks as isize, Ordering::Relaxed);
        }
    }

    fn distinct_sub(&self, worker: u32, blocks: usize) {
        if blocks != 0 {
            self.worker_counters[worker as usize]
                .distinct
                .fetch_sub(blocks as isize, Ordering::Relaxed);
        }
    }

    #[inline]
    fn hash_at(&self, run: &Run, offset: usize) -> u64 {
        let data = run.block.load(Ordering::Relaxed) + run.base.load(Ordering::Relaxed);
        self.arena
            .word(data + offset as u32)
            .load(Ordering::Relaxed)
    }

    /// The value that mixes to 0 reads as 1: a key is never zero, which a slot reads as empty.
    #[inline]
    fn child_key(&self, offset: usize, head: u64) -> u64 {
        let unkeyed = head
            ^ (offset as u64 + 1)
                .wrapping_mul(self.child_key_mul)
                .rotate_left(23);
        let mut mixed = unkeyed ^ self.child_key_xor;
        mixed ^= mixed >> 33;
        mixed = mixed.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        mixed ^= mixed >> 33;
        mixed = mixed.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        mixed ^= mixed >> 33;
        if mixed == 0 {
            1
        } else {
            mixed
        }
    }

    fn child_head(&self, run_id: u32) -> u64 {
        let run = self.slab.run(run_id);
        loop {
            let (window, version) = run.snapshot();
            let head = self
                .arena
                .word(window.block + window.base)
                .load(Ordering::Relaxed);
            if run.confirm(version) {
                return head;
            }
        }
    }

    /// Returns `None` if `child` is stale, `Some(true)` if its `(start, head)` matches, `Some(false)` on collision.
    fn child_match(&self, id: u32, g: u32, start: usize, head: u64) -> Option<bool> {
        let run = self.slab.run(id);
        loop {
            let (w, v) = run.snapshot_at_gen(g)?;
            if w.len == 0 {
                return None;
            }
            let ok = run.start() == start
                && self.arena.word(w.block + w.base).load(Ordering::Relaxed) == head;
            if run.confirm(v) {
                return Some(ok);
            }
        }
    }

    fn note_collision(&self) {
        self.slab
            .live_words
            .fetch_or(COLLISION_BIT, Ordering::Release);
    }

    fn claim_child(&self, table: u32, run: &Run, at: usize, head: u64, id: u32, g: u32) -> Claim {
        let (key, start) = (self.child_key(at, head), run.start() + at);
        self.arena.table_claim_if(table, key, id, g, |cand, cg| {
            let m = self.child_match(cand, cg, start, head);
            if m == Some(false) {
                self.note_collision();
            }
            m == Some(true)
        })
    }

    /// A split publishes its shorter length and its forwarding record in two steps, so a reader at
    /// or past the length without a record waits for the lock once and reads again.
    fn hop(&self, at: BlockRef, expected: Option<u32>) -> Hop {
        let mut waited = false;
        loop {
            if at.run == GONE {
                return Hop::Gone;
            }
            let (run, writer) = self.slab.run_and_writer(at.run);
            let (window, version) = run.snapshot_full(writer);
            let generation = (version >> 32) as u32;
            if expected.is_some_and(|wanted| wanted != generation)
                || (!is_root(at.run) && window.len == 0)
            {
                return Hop::Gone;
            }
            // A record starts at the run's length or past it: only a block out there has moved.
            if at.offset < window.len {
                return Hop::Here(generation);
            }
            let hop = self.arena.forwards_find(window.forwards, at.offset);
            if !run.confirm(version) {
                continue;
            }
            match hop {
                Some((next, next_generation)) => return Hop::Next(next, next_generation),
                None => {
                    if waited {
                        return Hop::Gone;
                    }
                    drop(writer.meta.lock());
                    waited = true;
                }
            }
        }
    }

    #[cfg(test)]
    fn resolve(&self, at: BlockRef) -> Option<(BlockRef, u32)> {
        self.resolve_from(at, None)
    }

    fn resolve_from(&self, mut at: BlockRef, mut expected: Option<u32>) -> Option<(BlockRef, u32)> {
        loop {
            match self.hop(at, expected) {
                Hop::Next(next, generation) => {
                    at = next;
                    expected = Some(generation);
                }
                Hop::Here(generation) => return Some((at, generation)),
                Hop::Gone => return None,
            }
        }
    }

    fn forwards_to(&self, from: BlockRef, to: BlockRef) -> bool {
        self.forwards_until(from, |at| at == to)
    }

    fn forwards_until(&self, mut at: BlockRef, mut hit: impl FnMut(BlockRef) -> bool) -> bool {
        let mut expected: Option<u32> = None;
        loop {
            if hit(at) {
                return true;
            }
            match self.hop(at, expected) {
                Hop::Next(next, generation) => {
                    at = next;
                    expected = Some(generation);
                }
                Hop::Here(_) | Hop::Gone => return false,
            }
        }
    }

    /// Whether `map` holds the block with engine hash `key`.
    pub fn is_held(&self, map: &ChainBlockMap, key: SequenceHash) -> bool {
        let _ = self;
        map.contains_key(key)
    }

    /// `Ok(Some)` when another writer linked a child with this head meanwhile: the caller descends
    /// into that one instead.
    fn link_child(
        &self,
        run_id: u32,
        run: &Run,
        writer: &RunWriter,
        offset: usize,
        head: u64,
        child: u32,
    ) -> Result<Option<(u32, u32)>, AtCap> {
        let generation = self.slab.run(child).generation();
        let key = self.child_key(offset, head);
        loop {
            let table = run.children.load(Ordering::Acquire);
            match self.claim_child(table, run, offset, head, child, generation) {
                Claim::Inserted => return Ok(None),
                Claim::Exists(other, other_generation) => {
                    return Ok(Some((other, other_generation)));
                }
                Claim::Full | Claim::Changed => {}
            }
            if table != NONE
                && !self.arena.table_can_grow(table)
                && self.arena.table_dead(table) * 8 < self.arena.table_slots(table)
            {
                return Err(AtCap);
            }
            let root_bit = is_root(run_id).then(|| self.root_stripe(run_id));
            run.begin_update();
            writer.wait_inflight();
            let table = run.children.load(Ordering::Relaxed);
            if table == NONE {
                if let Some((stripe, mask)) = root_bit {
                    let root = &self.roots[root_index(run_id)].run;
                    let prev_key = root.single_key.load(Ordering::Relaxed);
                    if prev_key == 0 {
                        root.single_key.store(key, Ordering::Relaxed);
                        root.single_val.store(
                            (u64::from(generation) << 32) + u64::from(child),
                            Ordering::Relaxed,
                        );
                        let prev = stripe.fetch_add(ROOT_NONEMPTY_SEQ + mask, Ordering::SeqCst);
                        debug_assert_eq!(prev & mask, 0, "root stripe bit already set");
                        if let Some(shared) = &self.shared_nonempty {
                            // Before `end_update`: Release orders `begin_update` for weak memory.
                            shared.fetch_add(1, Ordering::Release);
                        }
                        run.end_update();
                        return Ok(None);
                    }
                    let Some(fresh) = self.arena.alloc_table(slots_for(2)) else {
                        run.end_update();
                        return Err(AtCap);
                    };
                    let prev_val = root.single_val.load(Ordering::Relaxed);
                    self.arena
                        .table_put(fresh, prev_key, prev_val as u32, (prev_val >> 32) as u32);
                    if self.arena.table_put(fresh, key, child, generation) {
                        self.note_collision();
                    }
                    root.single_key.store(0, Ordering::Relaxed);
                    root.single_val.store(0, Ordering::Relaxed);
                    run.children.store(fresh, Ordering::Relaxed);
                    run.end_update();
                    return Ok(None);
                }
                let Some(fresh) = self.arena.alloc_table(MIN_TABLE_SLOTS) else {
                    run.end_update();
                    return Err(AtCap);
                };
                self.arena.table_put(fresh, key, child, generation);
                run.children.store(fresh, Ordering::Relaxed);
                run.end_update();
                return Ok(None);
            }
            let Some(grown) = self.arena.table_grown(table) else {
                let compacted = (self.arena.table_dead(table) * 8 >= self.arena.table_slots(table))
                    .then(|| self.arena.table_compacted(table))
                    .flatten();
                if let Some(compacted) = compacted {
                    let claim = self.claim_child(compacted, run, offset, head, child, generation);
                    let result = match claim {
                        Claim::Inserted => Ok(None),
                        Claim::Exists(other, other_generation) => {
                            Ok(Some((other, other_generation)))
                        }
                        Claim::Full | Claim::Changed => Err(AtCap),
                    };
                    run.children.store(compacted, Ordering::Relaxed);
                    run.end_update();
                    self.arena.free_table(table);
                    return result;
                }
                run.end_update();
                return Err(AtCap);
            };
            run.children.store(grown, Ordering::Relaxed);
            run.end_update();
            self.arena.free_table(table);
        }
    }

    fn clear_stripe_bit(stripe: &AtomicU64, mask: u64) -> bool {
        (stripe.fetch_and(!mask, Ordering::SeqCst) & mask) != 0
    }

    fn unlink_child(&self, run_id: u32, run: &Run, writer: &RunWriter, child: u32) {
        let table = run.children.load(Ordering::Relaxed);
        if table == NONE {
            if is_root(run_id) {
                let root = &self.roots[root_index(run_id)].run;
                if root.single_val.load(Ordering::Relaxed) as u32 == child {
                    let (stripe, mask) = self.root_stripe(run_id);
                    run.begin_update();
                    root.single_key.store(0, Ordering::Relaxed);
                    root.single_val.store(0, Ordering::Relaxed);
                    let was_set = Self::clear_stripe_bit(stripe, mask);
                    debug_assert!(was_set, "root stripe bit already clear");
                    run.end_update();
                    if was_set {
                        if let Some(shared) = &self.shared_nonempty {
                            // After `end_update`: Release pairs with `is_empty` Acquire on weak memory.
                            shared.fetch_sub(1, Ordering::Release);
                        }
                    }
                }
            }
            return;
        }
        let child_run = self.slab.run(child);
        let key = self.child_key(
            child_run.start().saturating_sub(run.start()),
            self.hash_at(child_run, 0),
        );
        let live = self.arena.table_take(table, key, child);
        if live == 0 {
            let root_bit = is_root(run_id).then(|| self.root_stripe(run_id));
            run.begin_update();
            writer.wait_inflight();
            if self.arena.word(table + 1).load(Ordering::Relaxed) == 0 {
                run.children.store(NONE, Ordering::Relaxed);
                let was_set = root_bit.is_some_and(|(stripe, mask)| {
                    let set = Self::clear_stripe_bit(stripe, mask);
                    debug_assert!(set, "root stripe bit already clear");
                    set
                });
                run.end_update();
                if was_set {
                    if let Some(shared) = &self.shared_nonempty {
                        shared.fetch_sub(1, Ordering::Release);
                    }
                }
                self.arena.free_table(table);
            } else {
                run.end_update();
            }
        } else if self.arena.table_dead(table) > self.arena.table_slots(table) / 2 {
            run.begin_update();
            writer.wait_inflight();
            if let Some((fresh, _)) = self.arena.table_from(&self.arena.table_entries(table)) {
                run.children.store(fresh, Ordering::Relaxed);
                run.end_update();
                self.arena.free_table(table);
            } else {
                run.end_update();
            }
        }
    }

    fn insert_child(
        &self,
        run_id: u32,
        child: u32,
        offset: usize,
        head: u64,
        planned: u64,
    ) -> Claim {
        let (run, writer) = self.run_and_writer(run_id);
        loop {
            writer.inflight.fetch_add(1, Ordering::SeqCst);
            let version = run.version.load(Ordering::SeqCst);
            if version & 1 == 1 {
                writer.inflight.fetch_sub(1, Ordering::SeqCst);
                std::hint::spin_loop();
                continue;
            }
            if version != planned {
                writer.inflight.fetch_sub(1, Ordering::SeqCst);
                return Claim::Changed;
            }
            let table = run.children.load(Ordering::Acquire);
            let len = run.len();
            if run.version.load(Ordering::SeqCst) != version {
                writer.inflight.fetch_sub(1, Ordering::SeqCst);
                continue;
            }
            if offset > len {
                writer.inflight.fetch_sub(1, Ordering::SeqCst);
                return Claim::Changed;
            }
            let (new_run, new_writer) = self.slab.run_and_writer(child);
            new_run
                .start
                .store((run.start() + offset) as u32, Ordering::Relaxed);
            new_writer.parent.store(run_id, Ordering::Release);
            let claim = self.claim_child(table, run, offset, head, child, new_run.generation());
            writer.inflight.fetch_sub(1, Ordering::SeqCst);
            return claim;
        }
    }

    fn discard_run(&self, run_id: u32, worker: u32) {
        let (_, writer, coverage) = self.slab.run_writer_and_coverage(run_id);
        let mut meta = writer.meta.lock();
        clear(coverage, worker);
        self.kill(worker, run_id, &mut meta);
        drop(meta);
        self.give_back(run_id);
    }

    fn kill(&self, worker: u32, run_id: u32, meta: &mut RunMeta) {
        let (run, writer) = self.slab.run_and_writer(run_id);
        let block = run.block.load(Ordering::Relaxed);
        let engine = writer.engine.load(Ordering::Relaxed);
        debug_assert_eq!(run.partials.load(Ordering::Relaxed), NONE);
        let forwards = writer.forwards.load(Ordering::Relaxed);
        run.begin_update();
        run.block.store(NONE, Ordering::Relaxed);
        run.base.store(0, Ordering::Relaxed);
        writer.engine.store(NONE, Ordering::Relaxed);
        run.len.store(0, Ordering::Relaxed);
        run.children.store(NONE, Ordering::Relaxed);
        run.partials.store(NONE, Ordering::Relaxed);
        writer.forwards.store(NONE, Ordering::Relaxed);
        run.end_update();
        self.arena.pair_release(block, engine);
        if forwards != NONE {
            self.arena.free_table(forwards);
        }
        meta.dead = true;
        self.worker_counters[worker as usize]
            .runs_died
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Dead ids go back to the slab only after their locks are released, so a thread holding a live
    /// run's lock and reviving a dead id never waits on the dead id's lock.
    fn recycle(&self, freed: &mut FreedRuns) {
        freed.drain_into(|id| self.give_back(id));
    }

    /// An id in its last generation is not used again: the counter would wrap, and a twin that names
    /// an early life of the id could lead into the new one.
    fn give_back(&self, id: u32) {
        if self.slab.run(id).generation() != u32::MAX {
            self.slab.free.push(id);
        }
    }

    #[inline]
    fn holding_of(&self, state: RunState<'_>, worker: u32) -> Holding {
        if has(state.coverage, worker) {
            return Holding::Full;
        }
        if state.partials == NONE {
            return Holding::None;
        }
        if is_inline_partial(state.partials) {
            let (held, cutoff) = decode_inline_partial(state.partials);
            return if held == worker {
                Holding::Inline(cutoff as usize)
            } else {
                Holding::None
            };
        }
        match self.arena.partial_find(state.partials, worker) {
            Some((slot, cutoff)) => Holding::Partial {
                slot,
                cutoff: cutoff as usize,
            },
            None => Holding::None,
        }
    }

    #[inline]
    fn coverage_words(&self) -> usize {
        self.slab.live_words.load(Ordering::Acquire) & !COLLISION_BIT
    }

    #[inline]
    fn held_len_of(&self, len: usize, coverage: Coverage<'_>, partials: u32) -> usize {
        if !coverage_is_empty(coverage, self.coverage_words()) {
            len
        } else if partials == NONE {
            0
        } else {
            self.arena.partial_max(partials)
        }
    }

    fn has_holders(&self, run: &Run, coverage: Coverage<'_>) -> bool {
        !coverage_is_empty(coverage, self.coverage_words())
            || run.partials.load(Ordering::Relaxed) != NONE
    }

    /// Readers treat the coverage bit as the truth when both forms are visible, so a worker gains
    /// its bit before its partial entry goes and gains an entry before its bit goes. `false` where
    /// no partial entry fits: the bit goes anyway, so the worker then holds nothing of the run.
    /// Callers read `state` and `current` under the run's lock after any split or partials change.
    fn set_holding_known(
        &self,
        state: RunState<'_>,
        current: Holding,
        worker: u32,
        cutoff: usize,
    ) -> bool {
        debug_assert!(cutoff <= state.len);
        if cutoff == state.len {
            match current {
                Holding::Full => {}
                Holding::Inline(_) => {
                    set(state.coverage, worker);
                    self.drop_partial(state.run, state.partials, None);
                }
                Holding::Partial { slot, .. } => {
                    set(state.coverage, worker);
                    self.drop_partial(state.run, state.partials, Some(slot));
                }
                Holding::None => set(state.coverage, worker),
            }
            true
        } else if cutoff == 0 {
            match current {
                Holding::Full => clear(state.coverage, worker),
                Holding::Inline(_) => self.drop_partial(state.run, state.partials, None),
                Holding::Partial { slot, .. } => {
                    self.drop_partial(state.run, state.partials, Some(slot));
                }
                Holding::None => {}
            }
            true
        } else {
            match current {
                Holding::Inline(_) => {
                    state.run.begin_update();
                    state.run.partials.store(
                        encode_inline_partial(worker, cutoff as u32),
                        Ordering::Relaxed,
                    );
                    state.run.end_update();
                    true
                }
                Holding::Partial { slot, .. } => {
                    self.arena
                        .partial_set(state.partials, slot, worker, cutoff as u32);
                    true
                }
                Holding::Full => {
                    // A reader that saw neither the entry nor the bit would score nothing for a
                    // worker that holds a prefix: keep the two writes inside one version step.
                    state.run.begin_update();
                    let placed = self.add_partial(state.run, state.partials, worker, cutoff as u32);
                    clear(state.coverage, worker);
                    state.run.end_update();
                    placed
                }
                Holding::None => self.add_partial(state.run, state.partials, worker, cutoff as u32),
            }
        }
    }

    fn store_partials(run: &Run, next: u32) {
        let nested = run.version.load(Ordering::Relaxed) & 1 == 1;
        if !nested {
            run.begin_update();
        }
        run.partials.store(next, Ordering::Relaxed);
        if !nested {
            run.end_update();
        }
    }

    fn add_partial(&self, run: &Run, partials: u32, worker: u32, cutoff: u32) -> bool {
        if partials == NONE {
            Self::store_partials(run, encode_inline_partial(worker, cutoff));
            return true;
        }
        if is_inline_partial(partials) {
            let (first_worker, first_cutoff) = decode_inline_partial(partials);
            let Some(table) = self.arena.alloc_partials(MIN_TABLE_SLOTS) else {
                return false;
            };
            let first = self.arena.partial_put(table, first_worker, first_cutoff);
            let second = self.arena.partial_put(table, worker, cutoff);
            debug_assert!(first && second);
            Self::store_partials(run, table);
            return true;
        }
        if self.arena.partial_put(partials, worker, cutoff) {
            return true;
        }
        let Some(grown) = self.arena.partials_grown(partials, 1) else {
            return false;
        };
        let placed = self.arena.partial_put(grown, worker, cutoff);
        debug_assert!(placed);
        Self::store_partials(run, grown);
        self.arena.free_partials(partials);
        true
    }

    fn drop_partial(&self, run: &Run, partials: u32, slot: Option<usize>) {
        match slot {
            None => {
                debug_assert!(
                    is_inline_partial(partials),
                    "`None` drops an inline word only"
                );
                run.begin_update();
                run.partials.store(NONE, Ordering::Relaxed);
                run.end_update();
            }
            Some(slot) => {
                if self.arena.partial_remove(partials, slot) == 0 {
                    run.begin_update();
                    run.partials.store(NONE, Ordering::Relaxed);
                    run.end_update();
                    self.arena.free_partials(partials);
                }
            }
        }
    }

    #[inline]
    fn cap_prefix_holders(&self, run_id: u32, run: &Run, meta: &mut RunMeta, table: u32) {
        if self.arena.partial_live(table) > PARTIAL_CAP {
            self.split_prefix_holders(run_id, run, meta, table);
        }
    }

    #[cold]
    #[inline(never)]
    fn split_prefix_holders(&self, run_id: u32, run: &Run, meta: &mut RunMeta, table: u32) {
        let mut cutoffs: Vec<u32> = self
            .arena
            .partial_entries(table)
            .iter()
            .map(|&(_, cutoff)| cutoff)
            .collect();
        debug_assert!(cutoffs.len() > PARTIAL_CAP);
        cutoffs.sort_unstable();
        let at = cutoffs[cutoffs.len() / 2] as usize;
        if at == 0 || at >= run.len() {
            return;
        }
        if self.split_locked(run_id, meta, at).is_ok() {
            self.splits_prefix_holders.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn split_locked(&self, run_id: u32, _meta: &mut RunMeta, at: usize) -> Result<u32, AtCap> {
        let (run, writer, coverage) = self.slab.run_writer_and_coverage(run_id);
        let len = run.len();
        debug_assert!(at > 0 && at < len, "split inside the run: 0 < {at} < {len}");
        let block = run.block.load(Ordering::Relaxed);
        let engine = writer.engine.load(Ordering::Relaxed);
        let base = run.base.load(Ordering::Relaxed);
        let children = run.children.load(Ordering::Relaxed);
        let partials = self
            .arena
            .partial_entries(run.partials.load(Ordering::Relaxed));
        let beyond: Vec<(u32, u32)> = partials
            .iter()
            .filter(|(_, cutoff)| *cutoff as usize > at)
            .map(|&(worker, cutoff)| (worker, cutoff - at as u32))
            .collect();
        let words = self.coverage_words();
        let suffix_held = !coverage_is_empty(coverage, words) || !beyond.is_empty();
        // The forwarding record is how a removal past `at` reaches the suffix: its room is taken
        // before anything changes, so a split that could not be recorded is not made.
        let grown_forwards = self.forwards_room(writer).ok_or(AtCap)?;
        run.begin_update();
        writer.wait_inflight();
        let start = run.start();
        let mut kept: Vec<(u64, u32, u32)> = Vec::new();
        let mut moved: Vec<(u64, u32, u32)> = Vec::new();
        for (key, child, generation) in self.arena.table_entries(children) {
            let child_offset = self.slab.run(child).start().saturating_sub(start);
            // A child at `at` itself stays an end child of the prefix (a walk never descends
            // from offset zero of a run, so the suffix must not carry one there).
            if child_offset <= at {
                kept.push((key, child, generation));
            } else {
                moved.push((
                    self.child_key(child_offset - at, self.child_head(child)),
                    child,
                    generation,
                ));
            }
        }
        let suffix_id = if !suffix_held && moved.is_empty() {
            run.len.store(at as u32, Ordering::Relaxed);
            run.end_update();
            GONE
        } else {
            let suffix_partials = self.arena.partials_from(&beyond);
            let suffix_children = suffix_partials.and_then(|_| self.arena.table_from(&moved));
            let table = suffix_children.and_then(|_| self.arena.table_for(kept.len() + 1));
            let suffix_id = match (suffix_partials, suffix_children, table) {
                (Some(partials), Some((children, _)), Some(_)) => self.slab.alloc_with(
                    start + at,
                    run_id,
                    Window {
                        block,
                        base: base + at as u32,
                        engine,
                        len: (len - at) as u32,
                        children,
                        partials,
                        forwards: NONE,
                    },
                    |suffix_coverage| {
                        self.arena.array_retain(block);
                        coverage.copy_into(suffix_coverage, words);
                    },
                ),
                _ => None,
            };
            let (Some(suffix_id), Some(table)) = (suffix_id, table) else {
                self.arena.free_partials(suffix_partials.unwrap_or(NONE));
                self.arena
                    .free_table(suffix_children.map_or(NONE, |(t, _)| t));
                self.arena.free_table(table.unwrap_or(NONE));
                self.arena.free_table(grown_forwards);
                run.end_update();
                return Err(AtCap);
            };
            if suffix_children.is_some_and(|(_, collided)| collided) {
                self.note_collision();
            }
            let suffix = self.slab.run(suffix_id);
            for &(_, child, _) in &moved {
                self.slab
                    .writer(child)
                    .parent
                    .store(suffix_id, Ordering::Release);
            }
            kept.push((
                self.child_key(at, self.hash_at(run, at)),
                suffix_id,
                suffix.generation(),
            ));
            for &(key, child, generation) in &kept {
                if self.arena.table_put(table, key, child, generation) {
                    self.note_collision();
                }
            }
            run.len.store(at as u32, Ordering::Relaxed);
            run.children.store(table, Ordering::Relaxed);
            run.end_update();
            self.arena.free_table(children);
            suffix_id
        };
        // Done after the truncation so no reader sees a bit for the whole old run.
        for (worker, cutoff) in partials {
            if cutoff as usize >= at {
                let state = RunState::read(run, coverage);
                let current = self.holding_of(state, worker);
                self.set_holding_known(state, current, worker, at);
            }
        }
        let generation = if suffix_id == GONE {
            0
        } else {
            self.slab.run(suffix_id).generation()
        };
        self.add_forward(
            run,
            writer,
            grown_forwards,
            at as u32,
            suffix_id,
            generation,
        );
        Ok(suffix_id)
    }

    /// `NONE` where its table has a free slot, else a grown copy for `add_forward` to publish;
    /// `None` where the arena is at its end.
    fn forwards_room(&self, writer: &RunWriter) -> Option<u32> {
        let table = writer.forwards.load(Ordering::Relaxed);
        if table == NONE {
            return self.arena.alloc_forwards(MIN_TABLE_SLOTS);
        }
        let (slots, count) = self.arena.forwards_shape(table);
        if count < slots {
            return Some(NONE);
        }
        self.arena.forwards_grown(table)
    }

    fn add_forward(
        &self,
        run: &Run,
        writer: &RunWriter,
        grown: u32,
        at: u32,
        suffix: u32,
        generation: u32,
    ) {
        let table = writer.forwards.load(Ordering::Relaxed);
        if grown == NONE {
            let placed = self.arena.forwards_push(table, at, suffix, generation);
            debug_assert!(placed);
            return;
        }
        let placed = self.arena.forwards_push(grown, at, suffix, generation);
        debug_assert!(placed);
        run.begin_update();
        writer.forwards.store(grown, Ordering::Relaxed);
        run.end_update();
        self.arena.free_table(table);
    }

    /// The caller hands over the run's lock, and the run must be an uncovered leaf.
    fn unlink_locked<'a>(
        &'a self,
        worker: u32,
        mut run_id: u32,
        mut meta: MutexGuard<'a, RunMeta>,
        freed: &mut FreedRuns,
    ) {
        if is_root(run_id) || meta.dead {
            return;
        }
        loop {
            let writer = self.slab.writer(run_id);
            let parent_id = writer.parent.load(Ordering::Acquire);
            let (parent, parent_writer, parent_coverage) = self.run_writer_and_coverage(parent_id);
            // Child-then-parent is the only order in which two run locks are ever held. A split
            // of the parent may have re-parented this run while we waited; check and retry.
            let parent_meta = parent_writer.meta.lock();
            if writer.parent.load(Ordering::Acquire) != parent_id {
                continue;
            }
            self.unlink_child(parent_id, parent, parent_writer, run_id);
            self.kill(worker, run_id, &mut meta);
            freed.push(run_id);
            drop(meta);
            if parent_coverage.is_some_and(|cov| {
                parent.children.load(Ordering::Relaxed) == NONE && !self.has_holders(parent, cov)
            }) {
                debug_assert!(!parent_meta.dead, "a parent with a live child is alive");
                run_id = parent_id;
                meta = parent_meta;
                continue;
            }
            return;
        }
    }

    /// Store `blocks` for `worker` after `parent` (position 0 when `None`).
    pub fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        map: &mut ChainBlockMap,
    ) -> Result<(), ApplyError> {
        if blocks.is_empty() {
            return Ok(());
        }
        let mut origin = match parent {
            None => None,
            Some(hash) => {
                if map.is_empty() {
                    return Err(ApplyError::WorkerNotTracked);
                }
                match map.find(hash) {
                    Some((at, twin)) => Some((hash, at, twin)),
                    None => return Err(ApplyError::ParentBlockNotFound),
                }
            }
        };
        let (mut pending, mut miss) = (PendingRuns::Empty, Mismatches::default());
        let rebuild = self.worker_block_count(worker) != map.first_name_count();
        loop {
            match self.store_walk(worker, blocks, origin, map, &mut pending, (miss, rebuild)) {
                Walk::Done(_) => return Ok(()),
                Walk::Restart(carried) => {
                    miss = carried;
                    origin = self.after_placed(blocks, &pending).or(origin);
                }
                Walk::NoParent => return Err(ApplyError::ParentBlockNotFound),
                Walk::AtCap(placed) => {
                    self.cap_refusals.fetch_add(1, Ordering::Relaxed);
                    return Err(ApplyError::ArenaCapReached { placed });
                }
            }
        }
    }

    #[inline(always)]
    fn store_walk(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        origin: Option<Origin>,
        map: &mut ChainBlockMap,
        pending: &mut PendingRuns,
        (mismatches, rebuild): (Mismatches, bool),
    ) -> Walk {
        let outcome = self.store_walk_locked(worker, blocks, origin, map, pending, mismatches);
        if matches!(outcome, Walk::Restart(_)) {
            return outcome;
        }
        if self.write_placements(worker, blocks, pending.as_slice(), map, rebuild) {
            return Walk::AtCap(0);
        }
        if let Walk::Done(mismatches) | Walk::AtCap(mismatches) = outcome {
            if mismatches != 0 {
                self.landing_mismatches
                    .fetch_add(mismatches, Ordering::Relaxed);
            }
        }
        match outcome {
            Walk::AtCap(_) => Walk::AtCap(
                pending
                    .as_slice()
                    .iter()
                    .map(|placed| placed.start + placed.count)
                    .max()
                    .unwrap_or(0),
            ),
            other => other,
        }
    }

    /// The origin of a walk that goes on after the last block placed. The worker holds that block, so
    /// its run is still in the life it was placed in.
    #[cold]
    fn after_placed(&self, blocks: &[StoredBlock], pending: &PendingRuns) -> Option<Origin> {
        let p = pending.as_slice().iter().rfind(|p| p.count != 0)?;
        #[cfg(test)]
        self.walks_resumed.fetch_add(1, Ordering::Relaxed);
        let at = BlockRef {
            run: p.run,
            offset: p.offset + (p.count - 1) as u32,
        };
        let g = self.slab.run(p.run).generation();
        Some((blocks[p.start + p.count - 1].seq_hash, at, Some(g)))
    }

    /// An unmoved block's new place is on the forwarding chain from its old one; comparing the two
    /// resolved ends races with a split and releases the real holding.
    fn write_placements(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        pending: &[Placed],
        map: &mut ChainBlockMap,
        reconstructing: bool,
    ) -> bool {
        let (mut moved, mut moved_twins) = (Vec::new(), 0usize);
        if map.reborn().is_some() {
            self.note_pending(pending, map);
        }
        for placed in pending {
            let mut first = BlockRef {
                run: placed.run,
                offset: placed.offset,
            };
            let mut range = &blocks[placed.start..placed.start + placed.count];
            if placed.conflicts > 0 {
                self.engine_conflicts
                    .fetch_add(placed.conflicts, Ordering::Relaxed);
            }
            if placed.held != 0 {
                let (held, rest) = range.split_at(placed.held);
                if map.reborn().is_some() {
                    moved_twins += self.moved_twins(worker, (first, held), map);
                }
                if reconstructing {
                    self.restore_names((first, held), map, &mut moved);
                }
                let g = self.slab.run(first.run).generation();
                moved_twins +=
                    map.name_again(held.iter().map(|s| s.seq_hash), (first, g), |o, n| {
                        let leaves = !self.forwards_to(o, n);
                        if leaves {
                            moved.push(packed(o));
                        }
                        leaves
                    });
                if rest.is_empty() {
                    continue;
                }
                (range, first.offset) = (rest, first.offset + placed.held as u32);
            }
            if map.reborn().is_some() {
                moved_twins += self.moved_twins(worker, (first, range), map);
            }
            map.insert_run(
                range.iter().map(|stored| stored.seq_hash),
                first,
                |old, new| {
                    if !self.forwards_to(old, new) {
                        moved.push(packed(old));
                    }
                },
            );
        }
        if moved_twins != 0 {
            self.moved_hashes.fetch_add(moved_twins, Ordering::Relaxed);
        }
        let mut evicted = 0;
        if !moved.is_empty() {
            self.moved_hashes.fetch_add(moved.len(), Ordering::Relaxed);
            self.skip_moves_into_batch(&mut moved, blocks, pending, map);
            evicted = moved.len();
            if self.apply_removals(worker, moved) {
                self.apply_cleared(worker, map);
                return true;
            }
        }
        map.trim_twins(evicted, |t, r| self.twin_is_live(worker, t, Some(r)));
        false
    }

    #[cold]
    fn note_pending(&self, pending: &[Placed], map: &mut ChainBlockMap) {
        for p in pending.iter().filter(|p| p.held != p.count) {
            let (run, offset, g) = (p.run, p.offset, self.slab.run(p.run).generation());
            map.note_reborn((p.held..p.count).map(|i| (step(BlockRef { run, offset }, i), g)));
        }
    }

    #[cold]
    fn moved_twins(&self, w: u32, (b, r): Span<'_>, m: &mut ChainBlockMap) -> usize {
        let mut n = 0;
        for (i, s) in r.iter().enumerate() {
            if let Some(t) = m.take_twin(s.seq_hash) {
                let mv = !self.forwards_to(t.0, step(b, i));
                n += usize::from(mv && self.twin_is_live(w, t, m.reborn()));
            }
        }
        n
    }

    #[cold]
    fn twin_is_live(&self, w: u32, (mut at, mut g, born): Twin, reborn: Option<&Reborn>) -> bool {
        while !reborn.is_some_and(|r| r.get(&(at, g)).is_some_and(|&e| born < e)) {
            match self.hop(at, Some(g)) {
                Hop::Next(n, ng) => (at, g) = (n, ng),
                Hop::Gone => return false,
                Hop::Here(ng) => {
                    let (run, writer, cov) = self.slab.run_writer_and_coverage(at.run);
                    let meta = writer.meta.lock();
                    if run.generation() != ng {
                        return false;
                    }
                    let state = RunState::read(run, cov);
                    if (at.offset as usize) >= state.len {
                        drop(meta);
                        g = ng;
                        continue;
                    }
                    return (at.offset as usize) < self.holding_of(state, w).held(state.len);
                }
            }
        }
        false
    }

    /// Rebuilds first-name ownership per held position after a worker's map was replaced.
    #[cold]
    fn restore_names(&self, (b, h): Span<'_>, m: &mut ChainBlockMap, mv: &mut Vec<u64>) {
        let resolved = m.places().filter_map(|p| self.resolve_from(p, None));
        let owned: FxHashSet<_> = resolved.map(|(n, _)| n).collect();
        for (i, s) in h.iter().enumerate() {
            let at = step(b, i);
            if !self.forwards_until(at, |c| owned.contains(&c)) {
                mv.extend(m.set_first_name(s.seq_hash, at).map(packed));
            }
        }
    }

    /// Skip old places that are or forward into a slot kept by this batch so they are not evicted:
    /// the batch's name for the slot is the first now. No name left a slot that was not held before.
    #[cold]
    #[inline(never)]
    fn skip_moves_into_batch(
        &self,
        moved: &mut Vec<u64>,
        blocks: &[StoredBlock],
        pending: &[Placed],
        map: &mut ChainBlockMap,
    ) {
        let mut kept: FxHashMap<BlockRef, SequenceHash> = FxHashMap::default();
        for placed in pending {
            for (i, stored) in blocks[placed.start..placed.start + placed.held]
                .iter()
                .enumerate()
            {
                let at = BlockRef {
                    run: placed.run,
                    offset: placed.offset + i as u32,
                };
                if map.get(stored.seq_hash) == Some(at) {
                    kept.insert(at, stored.seq_hash);
                }
            }
        }
        moved.retain(|&old| {
            !self.forwards_until(unpacked(old), |at| {
                kept.get(&at).is_some_and(|&n| {
                    if let Some((t, ..)) = map.take_twin(n) {
                        map.set_first_name(n, t);
                    }
                    true
                })
            })
        });
    }

    fn store_walk_locked(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        origin: Option<Origin>,
        map: &mut ChainBlockMap,
        pending: &mut PendingRuns,
        mut mismatches: Mismatches,
    ) -> Walk {
        // Kept until the walk moves: others can change a run faster than it is compared.
        let mut found: Option<Compared> = None;
        let origin_name = origin.map(|origin| origin.0);
        let (mut run_id, mut offset, mut expected) = match origin {
            None => {
                let root = self.root_for(blocks[0].content_hash.0);
                (
                    root_id(root),
                    0usize,
                    self.roots[root as usize].run.run.generation(),
                )
            }
            Some((hash, from, twin)) => {
                let Some((at, generation)) = self.resolve_from(from, twin) else {
                    map.remove(hash);
                    return Walk::NoParent;
                };
                if twin.is_none() && at != from {
                    map.set_first_name(hash, at);
                }
                (at.run, at.offset as usize + 1, generation)
            }
        };
        let mut remaining = match pending {
            InlineTwo::Empty => blocks,
            _ => &blocks[pending.as_slice().last().map_or(0, |p| p.start + p.count)..],
        };
        let mut force_lock = false;
        loop {
            let (run, writer, coverage) = self.run_writer_and_coverage(run_id);
            let (window, version) = run.snapshot_full(writer);
            if (version >> 32) as u32 != expected || (!is_root(run_id) && window.len == 0) {
                #[cfg(test)]
                self.arena.walk_restarts.fetch_add(1, Ordering::Relaxed);
                return Walk::Restart(mismatches);
            }
            let len = window.len as usize;
            if offset > len {
                return Walk::Restart(mismatches);
            }
            let block_start = blocks.len() - remaining.len();
            let head = remaining[0].content_hash.0;
            let held = coverage
                .filter(|_| offset != len)
                .map(|coverage| self.held_in(coverage, &window, worker));
            found = held.filter(|&held| held >= offset).map(|_| {
                found
                    .and_then(|found| {
                        self.still_compared(found, window.block, len, || window, offset, remaining)
                    })
                    .unwrap_or_else(|| self.match_run(remaining, &window, offset))
            });
            let plan = match (held, found) {
                _ if std::mem::take(&mut force_lock) => Plan::Lock,
                (None, _) => self.plan_root_or_child(run_id, &window, len, head),
                (_, Some(found)) if found.matched == 0 && offset > 0 => {
                    self.plan_child(&window, offset, head)
                }
                (_, Some(found)) if found.matched == 0 => Plan::Collided,
                (Some(held), Some(found)) if (1..=held - offset).contains(&found.matched) => {
                    Plan::Skip(found.matched, found.conflicts)
                }
                _ => Plan::Lock,
            };
            #[cfg(test)]
            if found.is_some() {
                hit_walk_hook(WalkPoint::BeforeConfirm);
            }
            if !run.confirm(version) {
                continue;
            }
            match plan {
                Plan::InsertAt(at) => {
                    if !self.arena.array_fits(capacity_for(remaining.len())) {
                        return Walk::AtCap(mismatches.landed());
                    }
                    // Nothing is published until pair and run are taken: at the end of the arena
                    // or the slab the store is declined as at a cap, with what it took given back.
                    let Some((block, engine)) = self.arena.alloc_pair(
                        remaining.iter().map(|stored| stored.content_hash.0),
                        remaining.iter().map(|stored| stored.seq_hash.0),
                        capacity_for(remaining.len()),
                    ) else {
                        return Walk::AtCap(mismatches.landed());
                    };
                    let Some(new_id) = self.slab.alloc(
                        0,
                        run_id,
                        Window {
                            block,
                            base: 0,
                            engine,
                            len: remaining.len() as u32,
                            children: NONE,
                            partials: NONE,
                            forwards: NONE,
                        },
                    ) else {
                        self.arena.pair_release(block, engine);
                        return Walk::AtCap(mismatches.landed());
                    };
                    set(self.slab.coverage(new_id), worker);
                    #[cfg(test)]
                    hit_walk_hook(WalkPoint::BeforeInsertChild);
                    match self.insert_child(run_id, new_id, at, head, version) {
                        Claim::Inserted => {
                            pending.push(Placed {
                                run: new_id,
                                offset: 0,
                                start: block_start,
                                count: remaining.len(),
                                held: 0,
                                conflicts: 0,
                            });
                            self.credit(worker, remaining.len());
                            self.distinct_add(worker, remaining.len());
                            mismatches.defer(found.is_some_and(|found| found.mismatch));
                            mismatches.accept();
                            return Walk::Done(mismatches.landed());
                        }
                        Claim::Exists(child, generation) => {
                            #[cfg(test)]
                            self.arena.claim_exists.fetch_add(1, Ordering::Relaxed);
                            mismatches.defer(found.take().is_some_and(|found| found.mismatch));
                            self.discard_run(new_id, worker);
                            run_id = child;
                            expected = generation;
                            offset = 0;
                        }
                        Claim::Full => {
                            self.discard_run(new_id, worker);
                            force_lock = true;
                        }
                        Claim::Changed => {
                            self.discard_run(new_id, worker);
                            return Walk::Restart(mismatches);
                        }
                    }
                }
                Plan::Skip(matched, conflicts) => {
                    mismatches.accept();
                    pending.push(Placed {
                        run: run_id,
                        offset: offset as u32,
                        start: block_start,
                        count: matched,
                        held: matched,
                        conflicts,
                    });
                    if matched == remaining.len() {
                        return Walk::Done(mismatches.landed());
                    }
                    remaining = &remaining[matched..];
                    offset += matched;
                    found = None;
                }
                Plan::Descend(child, generation) => {
                    let mismatch = found.take().is_some_and(|found| found.mismatch);
                    mismatches.defer(mismatch);
                    run_id = child;
                    expected = generation;
                    offset = 0;
                    #[cfg(test)]
                    if mismatch {
                        hit_walk_hook(WalkPoint::AfterDescend);
                    }
                }
                Plan::Collided => {
                    (run_id, offset, expected) = match self.after_placed(blocks, pending).or(origin)
                    {
                        Some((_, from, twin)) => match self.resolve_from(from, twin) {
                            Some((at, g)) => (at.run, at.offset as usize + 1, g),
                            None => return Walk::Restart(mismatches),
                        },
                        None => {
                            let r = self.root_for(head);
                            (root_id(r), 0, self.roots[r as usize].run.run.generation())
                        }
                    };
                    (found, force_lock) = (None, true);
                }
                Plan::Lock => {
                    let mut meta = writer.meta.lock();
                    if meta.dead || run.generation() != expected || offset > run.len() {
                        #[cfg(test)]
                        self.arena.walk_restarts.fetch_add(1, Ordering::Relaxed);
                        return Walk::Restart(mismatches);
                    }
                    let in_run = match coverage {
                        Some(coverage) => self.store_in_run(
                            worker,
                            run_id,
                            run,
                            coverage,
                            &mut meta,
                            offset,
                            remaining,
                            found,
                            block_start,
                            pending,
                        ),
                        None => InRun::Continue(remaining),
                    };
                    let next = match in_run {
                        InRun::Done => {
                            mismatches.accept();
                            return Walk::Done(mismatches.landed());
                        }
                        InRun::Again => continue,
                        InRun::Continue(rest) => {
                            if rest.len() < remaining.len() {
                                mismatches.accept();
                            }
                            remaining = rest;
                            let end = run.len();
                            let placed = blocks.len() - remaining.len();
                            let prev_name = placed
                                .checked_sub(1)
                                .map_or(origin_name, |at| Some(blocks[at].seq_hash));
                            self.store_at(
                                worker, run_id, &meta, end, remaining, placed, prev_name, pending,
                            )
                        }
                        InRun::ContinueAt(rest, at, mismatch) => {
                            let grew = rest.len() < remaining.len();
                            if grew {
                                mismatches.accept();
                            }
                            mismatches.defer(mismatch);
                            remaining = rest;
                            let next = self.store_at(
                                worker,
                                run_id,
                                &meta,
                                at,
                                remaining,
                                blocks.len() - remaining.len(),
                                None,
                                pending,
                            );
                            if grew {
                                self.cap_prefix_holders(
                                    run_id,
                                    run,
                                    &mut meta,
                                    run.partials.load(Ordering::Relaxed),
                                );
                            }
                            next
                        }
                        InRun::MoveTo(child, generation) => Ok(Some((child, generation))),
                        InRun::AtCap => Err(AtCap),
                    };
                    drop(meta);
                    match next {
                        Ok(Some((child, generation))) => {
                            found = None;
                            run_id = child;
                            expected = generation;
                            offset = 0;
                        }
                        Ok(None) => {
                            mismatches.accept();
                            return Walk::Done(mismatches.landed());
                        }
                        Err(AtCap) => return Walk::AtCap(mismatches.landed()),
                    }
                }
            }
        }
    }

    /// Leading blocks of `stored` the run holds from `offset` (below its end). `store_at` keeps each
    /// run to one engine naming, so for chain hashes an equal last hash implies all earlier ones match.
    fn match_run(&self, stored: &[StoredBlock], window: &Window, offset: usize) -> Compared {
        let left = window.len as usize - offset;
        let from = window.base + offset as u32;
        let blocks = self.arena.words(window.block + from, left);
        let matched = leading_same_contents(stored, blocks);
        #[cfg(test)]
        self.arena.compared.fetch_add(matched, Ordering::Relaxed);
        let engines = window.engine + from;
        let same_name = |at: usize| {
            stored[at].seq_hash.0 == self.arena.word(engines + at as u32).load(Ordering::Relaxed)
        };
        Compared {
            block: window.block,
            end: window.len,
            matched,
            conflicts: if matched == 0 || same_name(matched - 1) {
                0
            } else {
                engine_conflicts(&stored[..matched], self.arena.words(engines, matched))
            },
            mismatch: matched < stored.len().min(blocks.len()) && same_name(matched),
        }
    }

    /// `found` for the same life of the run, now in array `block` and ending at `end`; `None` where it
    /// was cut or has another array. A run that can append (`forwards == NONE`) is never cut, so its
    /// contents in `0..before` never change even across reallocations, and `block` is checked below.
    #[inline]
    fn still_compared(
        &self,
        found: Compared,
        block: u32,
        end: usize,
        window: impl FnOnce() -> Window,
        offset: usize,
        remaining: &[StoredBlock],
    ) -> Option<Compared> {
        let (before, matched) = (found.end as usize, found.matched);
        if end < before || block != found.block {
            return None;
        }
        if end == before {
            return Some(found);
        }
        let more = self.match_run(&remaining[matched..], &window(), offset + matched);
        Some(Compared {
            matched: matched + more.matched,
            conflicts: found.conflicts + more.conflicts,
            ..more
        })
    }

    #[inline]
    fn held_in(&self, coverage: Coverage<'_>, window: &Window, worker: u32) -> usize {
        if has(coverage, worker) {
            window.len as usize
        } else {
            self.arena
                .partial_cutoff(window.partials, worker)
                .unwrap_or(0) as usize
        }
    }

    fn plan_child(&self, window: &Window, offset: usize, head: u64) -> Plan {
        if window.children == NONE {
            return Plan::Lock;
        }
        match self
            .arena
            .table_find(window.children, self.child_key(offset, head))
        {
            Some((child, generation)) => Plan::Descend(child, generation),
            None => Plan::InsertAt(offset),
        }
    }

    fn plan_root_or_child(&self, run_id: u32, window: &Window, offset: usize, head: u64) -> Plan {
        if window.children == NONE && is_root(run_id) {
            let key = self.child_key(0, head);
            match self.roots[root_index(run_id)].run.find_single(key) {
                Some((child, generation)) => {
                    prefetch_read(std::ptr::from_ref(self.slab.run(child)));
                    Plan::Descend(child, generation)
                }
                None => Plan::Lock,
            }
        } else {
            self.plan_child(window, offset, head)
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn store_in_run<'b>(
        &self,
        worker: u32,
        run_id: u32,
        run: &Run,
        coverage: Coverage<'_>,
        meta: &mut RunMeta,
        offset: usize,
        remaining: &'b [StoredBlock],
        found: Option<Compared>,
        block_start: usize,
        pending: &mut PendingRuns,
    ) -> InRun<'b> {
        let len = run.len();
        if offset >= len {
            return InRun::Continue(remaining);
        }
        let state = RunState {
            run,
            coverage,
            len,
            partials: run.partials.load(Ordering::Relaxed),
        };
        let current = self.holding_of(state, worker);
        let held = current.held(len);
        if held < offset {
            let same_content = remaining[0].content_hash.0 == self.hash_at(run, offset);
            let eng = self.slab.writer(run_id).engine.load(Ordering::Relaxed)
                + run.base.load(Ordering::Relaxed)
                + offset as u32;
            let same_engine =
                remaining[0].seq_hash.0 == self.arena.word(eng).load(Ordering::Relaxed);
            let Ok(suffix) = self.split_locked(run_id, meta, offset) else {
                return InRun::AtCap;
            };
            self.count_split(SplitCause::MidRunStore);
            if !same_content {
                return InRun::ContinueAt(remaining, offset, same_engine);
            }
            if suffix == GONE {
                return InRun::Continue(remaining);
            }
            return InRun::MoveTo(suffix, self.slab.run(suffix).generation());
        }
        let block = run.block.load(Ordering::Relaxed);
        let window = || run.snapshot_full(self.slab.writer(run_id)).0;
        // Under the lock no more is compared than the run grew by.
        let Some(found) = found
            .and_then(|found| self.still_compared(found, block, len, window, offset, remaining))
        else {
            return InRun::Again;
        };
        let (matched, conflicts) = (found.matched, found.conflicts);
        debug_assert_eq!(
            matched,
            leading_same_contents(
                remaining,
                self.arena.words(
                    block + run.base.load(Ordering::Relaxed) + offset as u32,
                    len - offset
                ),
            ),
            "a compare without the lock holds under it"
        );
        let reach = offset + matched;
        if reach > held {
            debug_assert!(!matches!(current, Holding::Full));
            let before = self.held_len_of(len, coverage, state.partials);
            if !self.set_holding_known(state, current, worker, reach) {
                return InRun::AtCap;
            }
            self.credit(worker, reach - held);
            let after = before.max(reach);
            self.distinct_add(worker, after - before);
        }
        pending.push(Placed {
            run: run_id,
            offset: offset as u32,
            start: block_start,
            count: matched,
            held: matched.min(held - offset),
            conflicts,
        });
        if matched == remaining.len() {
            self.cap_prefix_holders(run_id, run, meta, run.partials.load(Ordering::Relaxed));
            return InRun::Done;
        }
        if reach != len {
            return InRun::ContinueAt(&remaining[matched..], reach, found.mismatch);
        }
        InRun::Continue(&remaining[matched..])
    }

    #[expect(clippy::too_many_arguments)]
    fn store_at(
        &self,
        worker: u32,
        run_id: u32,
        _meta: &RunMeta,
        offset: usize,
        remaining: &[StoredBlock],
        block_start: usize,
        prev_name: Option<SequenceHash>,
        pending: &mut PendingRuns,
    ) -> Result<Option<(u32, u32)>, AtCap> {
        let (run, writer, coverage) = self.run_writer_and_coverage(run_id);
        let head = remaining[0].content_hash.0;
        let children = run.children.load(Ordering::Relaxed);
        let key = self.child_key(offset, head);
        let ok = |id, g| self.child_match(id, g, run.start() + offset, head) == Some(true);
        let found = if children != NONE {
            self.arena.table_find_if(children, key, ok)
        } else if is_root(run_id) {
            self.roots[root_index(run_id)]
                .run
                .find_single(key)
                .filter(|&(id, g)| ok(id, g))
        } else {
            None
        };
        if let Some(found) = found {
            return Ok(Some(found));
        }
        let len = run.len();
        debug_assert!(
            offset <= len,
            "a child hangs off the run: {offset} <= {len}"
        );
        let own_leaf = offset == len
            && children == NONE
            && writer.forwards.load(Ordering::Relaxed) == NONE
            && coverage.is_some_and(|cov| covered_only_by(cov, worker, self.coverage_words()))
            && prev_name.is_some_and(|name| {
                let last = writer.engine.load(Ordering::Relaxed)
                    + run.base.load(Ordering::Relaxed)
                    + (len - 1) as u32;
                name.0 == self.arena.word(last).load(Ordering::Relaxed)
            });
        let (target, first) = if own_leaf {
            self.append(run, writer, remaining)?;
            (run_id, len)
        } else {
            if !self.arena.array_fits(capacity_for(remaining.len())) {
                return Err(AtCap);
            }
            let (block, engine) = self
                .arena
                .alloc_pair(
                    remaining.iter().map(|stored| stored.content_hash.0),
                    remaining.iter().map(|stored| stored.seq_hash.0),
                    capacity_for(remaining.len()),
                )
                .ok_or(AtCap)?;
            let Some(new_id) = self.slab.alloc(
                run.start() + offset,
                run_id,
                Window {
                    block,
                    base: 0,
                    engine,
                    len: remaining.len() as u32,
                    children: NONE,
                    partials: NONE,
                    forwards: NONE,
                },
            ) else {
                self.arena.pair_release(block, engine);
                return Err(AtCap);
            };
            set(self.slab.coverage(new_id), worker);
            match self.link_child(run_id, run, writer, offset, head, new_id) {
                Ok(None) => {}
                Ok(Some(existing)) => {
                    self.discard_run(new_id, worker);
                    return Ok(Some(existing));
                }
                Err(AtCap) => {
                    self.discard_run(new_id, worker);
                    return Err(AtCap);
                }
            }
            (new_id, 0)
        };
        pending.push(Placed {
            run: target,
            offset: first as u32,
            start: block_start,
            count: remaining.len(),
            held: 0,
            conflicts: 0,
        });
        self.credit(worker, remaining.len());
        self.distinct_add(worker, remaining.len());
        Ok(None)
    }

    fn append(&self, run: &Run, writer: &RunWriter, blocks: &[StoredBlock]) -> Result<(), AtCap> {
        let block = run.block.load(Ordering::Relaxed);
        let engine = writer.engine.load(Ordering::Relaxed);
        let base = run.base.load(Ordering::Relaxed) as usize;
        let len = run.len();
        let header = self.arena.array_header(block);
        let (used, class) = unpack_array(header.load(Ordering::Acquire));
        let end = base + len;
        if used as usize == end && end + blocks.len() <= class_capacity(class) {
            // Only this locked trailing run ends at `used`; adding `blocks.len()` stays within
            // `ARRAY_USED_MASK` and commutes with concurrent `refs` updates in bits 28..64.
            header.fetch_add(blocks.len() as u64, Ordering::AcqRel);
            // Release stores: a reader may still hold this array from its life before, and must
            // see, in its version check, the step that ended that life.
            let slots = self.arena.words(block + end as u32, blocks.len());
            for (slot, stored) in slots.iter().zip(blocks) {
                slot.store(stored.content_hash.0, Ordering::Release);
            }
            let slots = self.arena.words(engine + end as u32, blocks.len());
            for (slot, stored) in slots.iter().zip(blocks) {
                slot.store(stored.seq_hash.0, Ordering::Release);
            }
            run.len
                .store((len + blocks.len()) as u32, Ordering::Release);
            return Ok(());
        }
        if !self.arena.array_fits(capacity_for(len + blocks.len())) {
            return Err(AtCap);
        }
        let grown = len + blocks.len();
        let standing = self.arena.words(block + base as u32, len);
        let standing_engines = self.arena.words(engine + base as u32, len);
        let (new_block, new_engine) = self
            .arena
            .alloc_pair(
                (0..grown).map(|at| match standing.get(at) {
                    Some(slot) => slot.load(Ordering::Relaxed),
                    None => blocks[at - len].content_hash.0,
                }),
                (0..grown).map(|at| match standing_engines.get(at) {
                    Some(slot) => slot.load(Ordering::Relaxed),
                    None => blocks[at - len].seq_hash.0,
                }),
                capacity_for(grown),
            )
            .ok_or(AtCap)?;
        run.begin_update();
        run.block.store(new_block, Ordering::Relaxed);
        run.base.store(0, Ordering::Relaxed);
        writer.engine.store(new_engine, Ordering::Relaxed);
        run.len.store(grown as u32, Ordering::Release);
        run.end_update();
        self.arena.pair_release(block, engine);
        Ok(())
    }

    /// Forget the named blocks of `worker`; unknown hashes are ignored.
    pub fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], map: &mut ChainBlockMap) {
        if map.reborn().is_some() {
            hashes.iter().for_each(|&h| _ = map.take_twin(h));
        }
        let mut refs: Vec<u64> = Vec::with_capacity(hashes.len().min(map.len()));
        map.remove_all(hashes, |at| refs.push(packed(at)));
        let evicted = refs.len();
        if self.apply_removals(worker, refs) {
            self.apply_cleared(worker, map);
        } else {
            map.trim_twins(evicted, |t, r| self.twin_is_live(worker, t, Some(r)));
        }
    }

    /// `true` where the index forgot blocks the worker still holds; the caller then forgets every
    /// block of the worker.
    fn apply_removals(&self, worker: u32, mut refs: Vec<u64>) -> bool {
        if refs.is_empty() {
            return false;
        }
        refs.sort_unstable();
        let mut todo: InlineTwo<Removal<'_>> = InlineTwo::Empty;
        let mut rest = refs.as_slice();
        while let Some((first, tail)) = rest.split_first() {
            let run = unpacked(*first).run;
            let same = if tail.last().is_none_or(|&at| unpacked(at).run == run) {
                tail.len()
            } else {
                tail.iter()
                    .take_while(|&&at| unpacked(at).run == run)
                    .count()
            };
            let blocks = &rest[..=same];
            rest = &tail[same..];
            if run != GONE {
                todo.push(Removal {
                    run,
                    // Read before any removal: this batch can free the run and reuse its id.
                    generation: self.slab.run(run).generation(),
                    base: 0,
                    blocks,
                });
            }
        }
        let mut freed = FreedRuns::Empty;
        let mut forgot = false;
        while let Some(removal) = todo.pop() {
            forgot |= self.remove_from_run(worker, removal, &mut todo, &mut freed);
            self.recycle(&mut freed);
        }
        forgot
    }

    fn remove_from_run<'a>(
        &self,
        worker: u32,
        mut removal: Removal<'a>,
        todo: &mut InlineTwo<Removal<'a>>,
        freed: &mut FreedRuns,
    ) -> bool {
        let (run_id, base) = (removal.run, removal.base);
        let (run, writer, coverage) = self.slab.run_writer_and_coverage(run_id);
        let mut meta = writer.meta.lock();
        if meta.dead || removal.generation != run.generation() {
            return false;
        }
        let state = RunState::read(run, coverage);
        let end = base + state.len as u32;
        let forwards = writer.forwards.load(Ordering::Relaxed);
        let mut moved_on: InlineTwo<Removal<'a>> = InlineTwo::Empty;
        while let Some((&last, before)) = removal.blocks.split_last() {
            let last = unpacked(last).offset;
            if last < end {
                break;
            }
            let Some((next, generation)) = self.arena.forwards_find(forwards, last - base) else {
                break;
            };
            let base = last - next.offset;
            let split = before.partition_point(|&at| unpacked(at).offset < base);
            let (here, moved) = removal.blocks.split_at(split);
            if next.run != GONE {
                moved_on.push(Removal {
                    run: next.run,
                    generation,
                    base,
                    blocks: moved,
                });
            }
            removal.blocks = here;
        }
        match moved_on {
            InlineTwo::Empty => {}
            InlineTwo::One(next) => todo.push(next),
            InlineTwo::Two(pair) => push_forwarded(&pair, todo),
            InlineTwo::Many(many) => push_forwarded(&many, todo),
        }
        if removal.blocks.is_empty() {
            return false;
        }
        let current = self.holding_of(state, worker);
        if current.held(state.len) == 0 {
            return false;
        }
        let (forgot, has_holders) = self.remove_ranges(worker, removal, state, current, &mut meta);
        if !has_holders && run.children.load(Ordering::Relaxed) == NONE {
            self.unlink_locked(worker, run_id, meta, freed);
        }
        forgot
    }

    /// Contiguous ranges, highest first, so earlier ranges keep their offsets after the splits a
    /// later range causes.
    fn remove_ranges(
        &self,
        worker: u32,
        removal: Removal<'_>,
        state: RunState<'_>,
        current: Holding,
        meta: &mut RunMeta,
    ) -> (bool, bool) {
        let (run_id, base) = (removal.run, removal.base);
        let mut held = current.held(state.len);
        let mut left = removal.blocks;
        if left.last().is_some_and(|&at| place(at, base) >= held) {
            left = &left[..left.partition_point(|&at| place(at, base) < held)];
            if left.is_empty() {
                return (false, true);
            }
        }
        let mut forgot = false;
        let mut has_holders = true;
        let mut live_partials = state.partials;
        let mut known = Some((state, current));
        while let Some((low, high, rest)) = last_range(left, base) {
            let mut end = high + 1;
            if end < held {
                if self.split_locked(run_id, meta, end).is_ok() {
                    self.count_split(SplitCause::Hole);
                    known = None;
                } else {
                    end = held;
                    forgot = true;
                }
            }
            let (cur_state, cur_holding) = match known.take() {
                Some(cached) => cached,
                None => {
                    let cur_state = RunState::read(state.run, state.coverage);
                    (cur_state, self.holding_of(cur_state, worker))
                }
            };
            let before = self.held_len_of(cur_state.len, cur_state.coverage, cur_state.partials);
            let kept = if self.set_holding_known(cur_state, cur_holding, worker, low) {
                low
            } else {
                forgot = true;
                0
            };
            self.debit(worker, end - kept);
            live_partials = cur_state.run.partials.load(Ordering::Relaxed);
            let after = self.held_len_of(cur_state.len, cur_state.coverage, live_partials);
            self.distinct_sub(worker, before - after);
            has_holders = after != 0;
            held = kept;
            if held == 0 {
                break;
            }
            left = rest;
        }
        self.cap_prefix_holders(run_id, state.run, meta, live_partials);
        (forgot, has_holders)
    }

    /// Forget every block of `worker` (the engine cleared its cache); the map is emptied.
    pub fn apply_cleared(&self, worker: u32, map: &mut ChainBlockMap) {
        let drained = std::mem::take(map);
        self.drop_worker(worker, drained);
    }

    /// Nothing may write under `worker` from here on: the slot goes to the next name interned.
    pub fn remove_worker(&self, worker: u32, map: ChainBlockMap) {
        self.drop_worker(worker, map);
        self.release_worker(worker);
    }

    fn drop_worker(&self, worker: u32, map: ChainBlockMap) {
        // Keyed by (run, generation): a forwarding record to a dead generation of an id must not
        // shadow the live run that reused the id, and a direct visit must not outlive its run.
        let mut seen: FxHashSet<(u32, u32)> = FxHashSet::default();
        let mut work: Vec<(u32, u32)> = Vec::new();
        for at in map.places() {
            if at.run != GONE {
                let generation = self.slab.run(at.run).generation();
                if seen.insert((at.run, generation)) {
                    work.push((at.run, generation));
                }
            }
        }
        drop(map);
        let mut freed = FreedRuns::Empty;
        while let Some((run_id, generation)) = work.pop() {
            let (run, writer, coverage) = self.slab.run_writer_and_coverage(run_id);
            let meta = writer.meta.lock();
            if meta.dead || generation != run.generation() {
                continue;
            }
            let forwards = writer.forwards.load(Ordering::Relaxed);
            let records = if forwards == NONE {
                Vec::new()
            } else {
                self.arena.forward_records(forwards)
            };
            for (_, suffix, suffix_generation) in records {
                if suffix != GONE && seen.insert((suffix, suffix_generation)) {
                    work.push((suffix, suffix_generation));
                }
            }
            let state = RunState::read(run, coverage);
            let current = self.holding_of(state, worker);
            let held = current.held(state.len);
            if held != 0 {
                let before = self.held_len_of(state.len, state.coverage, state.partials);
                self.set_holding_known(state, current, worker, 0);
                self.debit(worker, held);
                let after = self.held_len_of(
                    state.len,
                    state.coverage,
                    run.partials.load(Ordering::Relaxed),
                );
                self.distinct_sub(worker, before - after);
                if after == 0 && run.children.load(Ordering::Relaxed) == NONE {
                    self.unlink_locked(worker, run_id, meta, &mut freed);
                } else {
                    drop(meta);
                }
            } else {
                drop(meta);
            }
            self.recycle(&mut freed);
        }
    }

    fn root_children(&self, root: &RootRun) -> Vec<u32> {
        loop {
            let (window, version) = root.run.snapshot();
            let children = if window.children != NONE {
                self.arena
                    .table_entries(window.children)
                    .into_iter()
                    .map(|(_, child, _)| child)
                    .collect()
            } else if root.single_key.load(Ordering::Relaxed) != 0 {
                vec![root.single_val.load(Ordering::Relaxed) as u32]
            } else {
                Vec::new()
            };
            if root.run.confirm(version) {
                return children;
            }
        }
    }

    /// Every block every worker holds, as `(worker, position, content hash, prefix hash)`; for
    /// tests and for comparing against the reference indexer.
    #[doc(hidden)]
    pub fn debug_blocks(&self) -> BTreeSet<(u32, usize, ContentHash, SequenceHash)> {
        let mut out = BTreeSet::new();
        let mut stack: Vec<(u32, Option<SequenceHash>)> = Vec::new();
        for root in &*self.roots {
            for child in self.root_children(&root.run) {
                stack.push((child, None));
            }
        }
        while let Some((run_id, mut prefix)) = stack.pop() {
            let run = self.slab.run(run_id);
            let (window, _) = run.snapshot();
            let start = run.start();
            let holders = workers(self.slab.coverage(run_id));
            let partials = self.arena.partial_entries(window.partials);
            let hashes = self
                .arena
                .words(window.block + window.base, window.len as usize);
            let mut prefixes: Vec<Option<SequenceHash>> = Vec::with_capacity(hashes.len() + 1);
            prefixes.push(prefix);
            for (offset, slot) in hashes.iter().enumerate() {
                let content = ContentHash(slot.load(Ordering::Relaxed));
                let next = match prefix {
                    Some(previous) => chain_prefix_hash(previous, content),
                    None => SequenceHash(content.0),
                };
                for &worker in &holders {
                    out.insert((worker, start + offset, content, next));
                }
                for &(worker, cutoff) in &partials {
                    if offset < cutoff as usize {
                        out.insert((worker, start + offset, content, next));
                    }
                }
                prefix = Some(next);
                prefixes.push(prefix);
            }
            for (_, child, _) in self.arena.table_entries(window.children) {
                let child_offset = self.slab.run(child).start().saturating_sub(start);
                stack.push((child, prefixes[child_offset.min(prefixes.len() - 1)]));
            }
        }
        out
    }

    /// Counts runs whose only child has the same holders and no prefix holders, and the blocks of
    /// only children whose holders all hold the parent too.
    #[doc(hidden)]
    pub fn debug_mergeable(&self) -> (usize, usize) {
        let (strict, _, blocks) = self.debug_mergeable_by_rule();
        (strict, blocks)
    }

    #[doc(hidden)]
    fn debug_mergeable_by_rule(&self) -> (usize, usize, usize) {
        let (mut strict, mut general, mut blocks) = (0usize, 0usize, 0usize);
        let mut stack: Vec<u32> = Vec::new();
        for root in &*self.roots {
            stack.extend(self.root_children(&root.run));
        }
        while let Some(run_id) = stack.pop() {
            let (window, _) = self.slab.run(run_id).snapshot();
            let children: Vec<u32> = self
                .arena
                .table_entries(window.children)
                .into_iter()
                .map(|(_, child, _)| child)
                .collect();
            if let [only] = children[..] {
                let (child_window, _) = self.slab.run(only).snapshot();
                let parent_words = self.slab.coverage(run_id).to_words();
                let child_words = self.slab.coverage(only).to_words();
                let same_coverage = parent_words == child_words;
                let subset = parent_words
                    .iter()
                    .zip(&child_words)
                    .all(|(p, c)| c & !p == 0);
                let child_partials = self.arena.partial_entries(child_window.partials);
                let partials_held = child_partials
                    .iter()
                    .all(|&(worker, _)| has(self.slab.coverage(run_id), worker));
                if same_coverage && child_partials.is_empty() {
                    strict += 1;
                }
                if subset && partials_held {
                    general += 1;
                    blocks += child_window.len as usize;
                }
            }
            stack.extend(children);
        }
        (strict, general, blocks)
    }

    pub fn stats(&self) -> ChainIndexStats {
        let allocated = self.slab.allocated();
        let mut stats = ChainIndexStats {
            runs_allocated: allocated,
            runs_free: self.slab.free.len(),
            arena_bytes: self.arena.used() as usize * size_of::<AtomicU64>(),
            arena_free_bytes: self.arena.free_words() * size_of::<AtomicU64>(),
            arena_chunk_bytes: self.arena.chunk_bytes(),
            header_bytes: allocated
                * (size_of::<Run>() + size_of::<RunWriter>() + size_of::<AtomicU64>())
                + size_of_val(&*self.roots)
                + size_of_val(&*self.root_nonempty),
            slab_bytes: self.slab.chunk_bytes(),
            engine_conflicts: self.engine_conflicts.load(Ordering::Relaxed),
            cap_refusals: self.cap_refusals.load(Ordering::Relaxed),
            landing_mismatches: self.landing_mismatches.load(Ordering::Relaxed),
            moved_hashes: self.moved_hashes.load(Ordering::Relaxed),
            splits_by_branch: self.splits_branch.load(Ordering::Relaxed),
            splits_by_hole: self.splits_hole.load(Ordering::Relaxed),
            splits_by_mid_run_store: self.splits_mid_run.load(Ordering::Relaxed),
            splits_by_prefix_holders: self.splits_prefix_holders.load(Ordering::Relaxed),
            runs_died: self
                .worker_counters
                .iter()
                .map(|counters| counters.runs_died.load(Ordering::Relaxed))
                .sum(),
            ..ChainIndexStats::default()
        };
        for id in 1..allocated as u32 {
            let (run, writer) = self.slab.run_and_writer(id);
            if writer.meta.lock().dead {
                continue;
            }
            stats.runs_live += 1;
            stats.blocks_live += run.len();
            let (window, _) = run.snapshot();
            let partials = self.arena.partial_live(window.partials);
            stats.partial_entries += partials;
            stats.max_partials = stats.max_partials.max(partials);
            if window.children != NONE {
                let live = self.arena.table_live(window.children);
                stats.child_entries += live;
                stats.child_tombstones += self.arena.table_dead(window.children);
            }
        }
        stats
    }
}

/// The place in a run of a block of a [`Removal`] with this `base`.
#[inline]
fn place(at: u64, base: u32) -> usize {
    (unpacked(at).offset - base) as usize
}

/// The highest contiguous range of places, repeats and all, and the blocks before it.
#[inline]
fn last_range(blocks: &[u64], base: u32) -> Option<(usize, usize, &[u64])> {
    let (&last, mut rest) = blocks.split_last()?;
    let high = place(last, base);
    let mut low = high;
    while let Some((&at, before)) = rest.split_last() {
        let next = place(at, base);
        if next + 1 < low {
            break;
        }
        (low, rest) = (next, before);
    }
    Some((low, high, rest))
}

/// Spreads multi-target forwarded removals across `FxHashMap` buckets so neither parent-first nor
/// leaf-first dominates near capacity.
#[cold]
#[inline(never)]
fn push_forwarded<'a>(moved_on: &[Removal<'a>], todo: &mut InlineTwo<Removal<'a>>) {
    let mut ordered: FxHashMap<(u32, u32), Removal<'a>> = FxHashMap::default();
    for &next in moved_on.iter().rev() {
        let prev = ordered.insert((next.run, next.generation), next);
        debug_assert!(prev.is_none());
    }
    for next in ordered.into_values() {
        todo.push(next);
    }
}
