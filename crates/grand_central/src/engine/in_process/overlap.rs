//! What a decision reads of the prompts its workers hold, from the gateway's own data.
//! [`decide`] names the affinity stages' rows ([`AffinityRows`]): the workers of a request's
//! pool that hold a leading part of the prompt, and those warming by the profile's
//! [`WarmUpRule`]. It reads the host's index of cache events ([`CacheIndex`]) and the worker
//! objects, and beside the index:
//!
//! - Under a hash index the engine's record of sent prefixes ([`PrefixPredictor`]) can also
//!   name rows, and is written where the decision picked, unless a placement map the host
//!   lends decides the request ([`CacheIndexes::placement_map`]): such a request reads no
//!   index, no tree and no record.
//! - Under a tree index a tree the host lends (the engine keeps none) replaces the record for a
//!   decision named its rows ([`CacheIndexes::token_tree`], [`CacheIndexes::string_tree`]),
//!   except for a single reader under an accounting time (`Table::named_by_record`).
//! - A pair decision, and a single decision whose profile is named no row, reads one column per
//!   side instead of rows ([`AffinityFacts`], `decide_by_columns`); it can read and write the
//!   record, or under a tree index a lent tree's match in its place (`Table::column_tree`).
//!
//! Kept: per list of workers, a table ([`PoolAffinity`]) read from the index and the worker
//! objects, never a copy of health or load; per model, the record ([`Affinity`]) behind one
//! reader-writer lock; per thread, the naming's buffers and at most eight writes that met a
//! held lock (`Waiting`). Once its buffers have grown, a decision allocates only in a table's
//! read, a lent tree's match and write, the record's write and sweep, a placement map's write
//! of a holder its head did not hold, the host's naming of the request's entry, the list of a
//! hashed prompt, and a decision nested inside another on its thread.
//!
//! # Invariants
//! - No decision holds a lock across its stages: the naming ends before the decision runs, and the
//!   record is written after it answered; a lent tree's read and write hold none across it.
//! - A placement map's head guard is held while its holders are named, and let go before
//!   the pass tests them and the decision runs.
//! - The naming may take the tickets file's lock (a held band's admission sized by its
//!   estimate, `deepest`, `hold`); no lock here is held then, and that file takes none of these.
//! - The records' map is locked only by a table's read, a membership change, the registry's
//!   follow, the sweep, [`Affinity::left_out`] and `Debug`.
//!
//! [`WarmUpRule`]: crate::engine::WarmUpRule

mod list_rows;

use std::{
    cell::{Cell, OnceCell, RefCell},
    fmt, mem,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwapOption;
use kv_index::{
    chain_prefix_hash, hash_token_head, live_holders_in, record_in, ChainIndex, ContentHash,
    GroupViews, PlacementMap, SequenceHash, TenantId, TokenTree, Tree as StringTree,
};
use parking_lot::{Mutex, RwLock, RwLockWriteGuard};
use rustc_hash::{FxHashMap, FxHashSet};
use smg_worker::identity::basic::Worker;
#[cfg(feature = "follower")]
use smg_worker::UNKNOWN_MODEL_ID;

use self::list_rows::{ListRows, RowsByAddress, RowsById};
use super::membership::Members;
use crate::{
    document::spec::{AppliedSpec, IndexKind},
    engine::{
        affinity_feed::Feed,
        decision::{Decision, Overlap, Target},
        decision_engine::{DecideOutcome, TextKey, TokenKey},
        framework::{undecided, NamedBy},
        lease_events,
        prompt_hashes::PromptHashes,
        view::{
            blocks_within, units_within, AffinityFacts, AffinityHolder, AffinityRows, Cap,
            HashKind, Phase, RequestFacts, Session, TreeMatch, WorkerId,
        },
        warm_up::WarmUpState,
    },
    tracking::{lease::Side, prefix_predictor::PrefixPredictor},
    Draw,
};

/// No row, and no number in the index.
const NONE: u32 = u32::MAX;

/// How long a list's table is current, in microseconds, unless the index
/// ends it sooner ([`Table::stands_by_index`]).
const TABLE_STANDS_MICROS: u64 = 1_000_000;

/// The index numbers a table maps. An index hands numbers out from zero and
/// takes them back, so a number at or past this one is read as not indexed.
const NUMBERS: usize = 1 << 16;

/// The stream of a decision's seed the cut of the holders is drawn from.
const HOLDERS_STREAM: u64 = 0x3c6e_f372_fe94_f82b;

/// The stream the cut of the warming rows is drawn from.
const WARMING_STREAM: u64 = 0xa54f_f53a_5f1d_36f1;

/// The stream of a naming's second read ([`Table::name_kept`]): it draws other
/// rows of the depth its cap cuts, and asks one depth in an order of its own.
const SECOND_READ_STREAM: u64 = 0x510e_527f_ade6_82d1;

/// More caps of holders a naming reads where the pass refuses a full cap:
/// with the first, at most five; past them the first naming is kept.
const MORE_CAPS: usize = 4;

/// The place of `key`, a holder's number or row, in a second read's order of
/// one depth's holders.
fn drawn(seed: u64, key: u32) -> u64 {
    Draw::new(seed ^ u64::from(key)).next_u64()
}

/// A value under `under` from the draw's stream.
fn below(draw: &mut Draw, under: u32) -> u32 {
    ((u128::from(draw.next_u64()) * u128::from(under)) >> 64) as u32
}

/// One model's index of cache events, as a naming reads it. A gateway
/// implements it for the index its workers' event streams write.
pub trait CacheIndex: Send + Sync {
    /// The index's number of the worker at `address`; `None` while it holds
    /// no place for it. A host makes the place where it opens the worker's
    /// event stream or the worker's record first asks for events, ahead of
    /// its first block, so a number says nothing of what was heard.
    fn worker_number(&self, address: &str) -> Option<u32>;

    /// How many times the index gave a handed-back number to another worker.
    /// A table reads it before the numbers and is read again once it
    /// changes; a lookup it changed under names nobody, so a number never
    /// names its former worker. Default: an index that never reuses one.
    fn numbers_reused(&self) -> u64 {
        0
    }

    /// Whether the index holds a block for any worker. A table reads it before the numbers,
    /// reads an index that holds none as no index, and is read again once the answer changes.
    /// Asked each time a decision takes a table that has an index, so it must cost no more
    /// than reading a count. Default `true`, for a host that hands no index while it is empty
    /// ([`CacheIndexes::index`]).
    fn holds_a_block(&self) -> bool {
        true
    }

    /// How many blocks the index holds for the worker of `number`.
    fn worker_blocks(&self, number: u32) -> usize;

    /// The deepest holders of a request whose token blocks, from its first, are `block_hashes`,
    /// each `block_size` tokens. Of the workers `within` names (a bit per number) that hold a
    /// leading part, at most `cap` go to `kept`, emptied first, each with its count of leading
    /// blocks, in no order: every depth that fits whole from the deepest down, then as many of
    /// the cut depth as fit, drawn by `below` (asked for a value under its argument).
    fn deepest_into(
        &self,
        block_hashes: &[u64],
        block_size: u32,
        within: &[u64],
        cap: usize,
        below: &mut dyn FnMut(u32) -> u32,
        kept: &mut Vec<(u32, u32)>,
    );
}

/// A host that keeps more beside its index (a hybrid engine's cache groups)
/// implements the trait for its own type.
impl CacheIndex for ChainIndex {
    fn worker_number(&self, address: &str) -> Option<u32> {
        self.worker_id(address)
    }

    fn numbers_reused(&self) -> u64 {
        self.ids_reused()
    }

    /// The root's own test, in constant time.
    fn holds_a_block(&self) -> bool {
        !self.is_empty()
    }

    fn worker_blocks(&self, number: u32) -> usize {
        self.worker_block_count(number)
    }

    fn deepest_into(
        &self,
        block_hashes: &[u64],
        _: u32,
        within: &[u64],
        cap: usize,
        below: &mut dyn FnMut(u32) -> u32,
        kept: &mut Vec<(u32, u32)>,
    ) {
        Self::deepest_into(self, block_hashes, |hash| *hash, within, cap, below, kept);
    }
}

/// [`CacheIndex::deepest_into`] for a host that keeps its workers' cache
/// groups beside its chain index. With no groups the chain index answers and
/// nothing is allocated. Otherwise each holder's depth is first lowered to
/// what its groups can serve ([`kv_index::WorkerGroups::cap`]), a holder
/// lowered to nothing leaves, and the deepest are kept.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "the lookup's own arguments, beside the index and its groups"
)]
pub fn deepest_within_groups(
    index: &ChainIndex,
    groups: &GroupViews,
    block_hashes: &[u64],
    block_size: u32,
    within: &[u64],
    cap: usize,
    below: &mut dyn FnMut(u32) -> u32,
    kept: &mut Vec<(u32, u32)>,
) {
    if groups.is_empty() {
        index.deepest_into(block_hashes, |hash| *hash, within, cap, below, kept);
        return;
    }
    kept.clear();
    index.score_into(
        block_hashes,
        |hash| *hash,
        false,
        |worker, depth| {
            if is_set(within, worker as usize) {
                kept.push((worker, depth));
            }
        },
    );
    keep_within_groups(Some(groups), block_hashes, block_size, cap, below, kept);
}

/// [`deepest_within_groups`] over `holders` a host scored by an index of its
/// own, each a worker's number and its count of leading blocks. Those
/// `within` names go to `kept`, which is emptied first. For tests only
/// (`test-util`), the package's and a host's over a reference index.
#[cfg(feature = "test-util")]
#[doc(hidden)]
#[expect(
    clippy::too_many_arguments,
    reason = "the lookup's own arguments, beside the holders and their groups"
)]
pub fn deepest_of_within_groups(
    holders: impl IntoIterator<Item = (u32, u32)>,
    groups: &GroupViews,
    block_hashes: &[u64],
    block_size: u32,
    within: &[u64],
    cap: usize,
    below: &mut dyn FnMut(u32) -> u32,
    kept: &mut Vec<(u32, u32)>,
) {
    kept.clear();
    let holders = holders.into_iter();
    kept.extend(holders.filter(|&(worker, _)| is_set(within, worker as usize)));
    let groups = (!groups.is_empty()).then_some(groups);
    keep_within_groups(groups, block_hashes, block_size, cap, below, kept);
}

thread_local! {
    /// The thread's chain of prefix hashes, taken for one lookup and put back: it allocates
    /// nothing once grown to the depth of the thread's deepest holder.
    static PREFIXES: Cell<Vec<SequenceHash>> = const { Cell::new(Vec::new()) };
}

/// Lowers each holder of `kept` to what its cache groups can serve, where the
/// host's workers keep `groups`, and keeps the deepest, at most `cap`. The
/// prefix chain is built in [`PREFIXES`] only as deep as the deepest holder
/// with a group view, since no view reads past its holder's depth.
fn keep_within_groups(
    groups: Option<&GroupViews>,
    block_hashes: &[u64],
    block_size: u32,
    cap: usize,
    below: &mut dyn FnMut(u32) -> u32,
    kept: &mut Vec<(u32, u32)>,
) {
    if let Some(groups) = groups {
        let table = groups.read();
        // A lookup made while its thread ends finds the thread's list
        // gone and takes a list of its own.
        let mut prefixes = PREFIXES.try_with(Cell::take).unwrap_or_default();
        prefixes.clear();
        kept.retain_mut(|(worker, depth)| {
            let Some(view) = table.view(*worker) else {
                return true;
            };
            let until = (*depth as usize).min(block_hashes.len());
            for &hash in block_hashes.get(prefixes.len()..until).unwrap_or_default() {
                // The chain's first hash is the first block's own.
                let prefix = prefixes.last().map_or(SequenceHash(hash), |&last| {
                    chain_prefix_hash(last, ContentHash(hash))
                });
                prefixes.push(prefix);
            }
            *depth = (*depth).min(view.cap(&prefixes, *depth, block_size as usize).depth);
            *depth > 0
        });
        let _ = PREFIXES.try_with(|list| list.set(prefixes));
    }
    keep_deepest(kept, cap, below);
}

/// Keeps the deepest of `kept`, at most `cap`, as the chain index's capped
/// lookup does ([`CacheIndex::deepest_into`]), each of the cut depth as likely
/// as another.
fn keep_deepest(kept: &mut Vec<(u32, u32)>, cap: usize, below: &mut dyn FnMut(u32) -> u32) {
    if kept.len() <= cap {
        return;
    }
    kept.sort_unstable_by_key(|&(_, depth)| std::cmp::Reverse(depth));
    let Some(&(_, cut)) = kept.get(cap) else {
        return;
    };
    // The holders of the depth the cap cuts, and those of them that fit.
    let from = kept.partition_point(|&(_, depth)| depth > cut);
    let until = kept.partition_point(|&(_, depth)| depth >= cut);
    let room = cap.saturating_sub(from);
    for taken in 0..room {
        let left = until - from - taken;
        if left < 2 {
            break;
        }
        let left = u32::try_from(left).unwrap_or(u32::MAX);
        let drawn = below(left).min(left - 1) as usize;
        kept.swap(from + taken, from + taken + drawn);
    }
    kept.truncate(cap);
}

/// Where a host keeps its models' indexes of cache events, and its trees
/// of the prompts it sent.
pub trait CacheIndexes: Send + Sync {
    /// The index of `model`, the model id its workers registered under; `None` where no worker
    /// of the model streams cache events. An index that holds no block is read as none, and a
    /// request then goes to the host's token tree where it lends one ([`Self::token_tree`]). Under
    /// [`CacheIndex::holds_a_block`]'s default with no index handed while empty, a first block or
    /// the last one's leaving is seen with the next table, up to a second later.
    fn index(&self, model: &str) -> Option<Arc<dyn CacheIndex>>;

    /// The size of one cache block of `model` in tokens, as its workers'
    /// events taught it. `None` where the host knows none.
    fn block_size(&self, model: &str) -> Option<u32>;

    /// The host's own token tree of the prompts sent to `model`'s workers at `phase`, each a tenant
    /// by its address; `None` where it keeps none. Asked under a tree index at a table's read,
    /// where the model's index holds no block, and beside one for a tree-alone profile or for text
    /// that no string tree takes (named by the host's own ids, [`TokenKey::page_tokens`]).
    ///
    /// # Invariants
    /// - The engine only calls the match: a request whose host names its entry ([`TokenKey`]) is
    ///   decided in it and written for the worker picked, with no record read or written.
    /// - A pair's entry is asked once, at the first side's tree page (prefills first): a side whose
    ///   page differs reads the record, so a host gives both trees one page size.
    /// - A host lends a side's tree from its start: where both lists' earlier tables had none (or
    ///   read no affinity), the decision whose table first has one still reads the record.
    /// - A profile handed its column whole uses the tree only for token ids with no hash list;
    ///   tree and record miss each other's sends, so a host hands a place's lists always or never.
    /// - The host bounds the tree and removes a worker that left ([`LentTrees`] does both).
    ///
    /// [`LentTrees`]: crate::engine::LentTrees
    fn token_tree(&self, model: &str, phase: Phase) -> Option<Arc<TokenTree>> {
        let _ = (model, phase);
        None
    }

    /// The host's own string tree of the prompts sent as text to `model`'s workers at `phase`,
    /// each a tenant by its address, kept as [`Self::token_tree`]'s; `None` (the default) where it
    /// keeps none. Asked under a tree index for a place named rows, whatever [`Self::index`]
    /// answers (cache events say nothing of text): a request of text whose host names its entry
    /// ([`TextKey`]) is decided in its match. A pair's request of text reads the record.
    fn string_tree(&self, model: &str, phase: Phase) -> Option<Arc<StringTree>> {
        let _ = (model, phase);
        None
    }

    /// The host's own placement map of `model`'s workers at `phase` under a hash index: for each
    /// head of a prompt at a boundary, the workers it was sent to within the time to live, by
    /// address, or `None`. Asked once a table, at [`Phase::Single`] only, for a profile that reads
    /// a record and is named rows under a cap; that table asks no index and keeps no record.
    ///
    /// # Invariants
    /// - The entry is asked at a page of one token, behind a marker of two ids or none
    ///   ([`hash_token_head`]): a request with no such entry is named nobody and writes nothing.
    /// - A head's holders are named under its key's guard, asking each worker its address: a
    ///   worker's address method must not read the map, or it waits on that guard forever.
    /// - The map and the record never read each other: a prompt sent at the single phase and again
    ///   alone at another phase can go to another worker.
    /// - A decision reads and writes at its own instant: of two that end out of order, the last to
    ///   write leaves its earlier instant as a holder's last touch, as the classic policy does.
    /// - The host makes and sweeps the map and removes a worker that left ([`LentTrees`] does).
    ///
    /// [`LentTrees`]: crate::engine::LentTrees
    fn placement_map(&self, model: &str, phase: Phase) -> Option<Arc<PlacementMap>> {
        let _ = (model, phase);
        None
    }
}

/// Per-model token block sizes told by a controller's `Welcome.hashing`.
#[cfg(feature = "follower")]
pub(crate) type ModelBlockSizes = FxHashMap<Box<str>, u32>;

/// Lock-free cache of `Welcome.hashing`, shared by a `Link` and `Affinity`.
#[cfg(feature = "follower")]
#[derive(Debug, Default)]
pub(crate) struct ToldBlockSizes {
    sizes: ArcSwapOption<ModelBlockSizes>,
    present: AtomicBool,
}

#[cfg(feature = "follower")]
impl ToldBlockSizes {
    pub(crate) fn set(&self, sizes: Option<Arc<ModelBlockSizes>>) -> Option<Arc<ModelBlockSizes>> {
        let present = sizes.is_some();
        let previous = self.sizes.swap(sizes);
        self.present.store(present, Ordering::Release);
        previous
    }

    #[inline]
    pub(crate) fn get(&self, model: &str) -> Option<u32> {
        if !self.present.load(Ordering::Acquire) {
            return None;
        }
        let key = if model.is_empty() {
            UNKNOWN_MODEL_ID
        } else {
            model
        };
        self.sizes.load().as_deref()?.get(key).copied()
    }
}

/// What the engine keeps for the affinity stages across decisions: the host's
/// indexes of cache events, and its own record of sent prefixes per model.
#[derive(Default)]
pub struct Affinity {
    indexes: OnceLock<Arc<dyn CacheIndexes>>,
    /// Worker registry handed at start, read for worker-declared `kv_block_size`.
    members: OnceLock<Arc<dyn Members>>,
    /// Controller `Welcome.hashing` cell shared with the active link.
    #[cfg(feature = "follower")]
    told: ArcSwapOption<ToldBlockSizes>,
    /// Whether [`Self::told`] holds an attached link cell.
    #[cfg(feature = "follower")]
    has_told: AtomicBool,
    /// Whether this engine asks a remote controller.
    #[cfg(feature = "follower")]
    asks_controller: AtomicBool,
    /// Each model's record, by the id a list's first worker lists the model under. A naming or a
    /// write never locks this map: it reaches the record through its table, or a kept write.
    records: Mutex<FxHashMap<Box<str>, Arc<PrefixRecord>>>,
    /// How many times a table took a record ([`Self::record_of`]). Written
    /// under the map's mutex.
    taken: AtomicU64,
    /// What the records that left the map had left out
    /// ([`Self::left_out`]). Written under the map's mutex.
    left_out: AtomicU64,
    /// The next record's first count of leaves, past every record that left, so a write never
    /// finds its naming's count in a record made since. Written under the map's mutex.
    left_past: AtomicU64,
    /// How many leaves were notified ([`Self::leaves`]), each counted
    /// before its records' own counts.
    leaves: AtomicU64,
}

impl fmt::Debug for Affinity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Affinity")
            .field("indexes", &self.indexes.get().is_some())
            .field("records", &self.records.lock().len())
            .finish()
    }
}

impl Affinity {
    /// Hands the engine its host's indexes of cache events, once, at the
    /// host's start; a later call is ignored. Without them every worker reads
    /// as publishing no cache events.
    pub fn set_indexes(&self, indexes: Arc<dyn CacheIndexes>) {
        drop(self.indexes.set(indexes));
    }

    /// Hands the host's worker registry once for O(1) worker-declared `kv_block_size` lookups.
    pub(super) fn set_members(&self, members: Arc<dyn Members>) {
        drop(self.members.set(members));
    }

    /// Shares a controller link's `Welcome.hashing` cell with this engine.
    #[cfg(feature = "follower")]
    pub(crate) fn set_told_block_sizes(&self, told: Arc<ToldBlockSizes>) {
        self.told.store(Some(told));
        self.has_told.store(true, Ordering::Release);
    }

    /// Marks this engine as asking a remote controller so an explicit `view.block_size` wins.
    #[cfg(feature = "follower")]
    pub(super) fn set_asks_controller(&self) {
        self.asks_controller.store(true, Ordering::Release);
    }

    /// Host-local block size of `model`: cache-event index first, else current workers' metadata.
    #[inline]
    pub(super) fn local_block_size(&self, model: &str) -> Option<u32> {
        self.indexes
            .get()
            .and_then(|indexes| indexes.block_size(model))
            .or_else(|| self.members.get()?.kv_block_size(model))
    }

    /// The size of one cache block of `model` in tokens, as `Welcome.hashing`, the host's
    /// indexes, or current workers' metadata know it. `None` where none knows one.
    pub fn block_size(&self, model: &str) -> Option<u32> {
        #[cfg(feature = "follower")]
        if self.has_told.load(Ordering::Acquire) {
            if let Some(size) = self.told.load().as_deref().and_then(|t| t.get(model)) {
                return Some(size);
            }
        }
        self.local_block_size(model)
    }

    /// Block size of `model` under `spec`; on a remote gateway an explicit `view.block_size` wins.
    #[inline]
    pub(super) fn block_size_under(&self, spec: &AppliedSpec, model: &str) -> Option<u32> {
        #[cfg(not(feature = "follower"))]
        let _ = spec;
        #[cfg(feature = "follower")]
        if self.asks_controller.load(Ordering::Acquire) || self.has_told.load(Ordering::Acquire) {
            if let Some(explicit) = spec.view_block_size() {
                return Some(explicit);
            }
        }
        self.block_size(model)
    }

    /// How many leaves were notified ([`Self::forget`], [`Self::keep`]):
    /// read before an answer [`decide_behind`] is handed.
    pub(super) fn leaves(&self) -> u64 {
        self.leaves.load(Ordering::Relaxed)
    }

    /// A worker left the pool, was replaced, or joins with no leave notified
    /// before: every record forgets it. Takes the map's mutex and, for a
    /// record that holds the worker, its write lock.
    pub fn forget(&self, worker: WorkerId) {
        self.leaves.fetch_add(1, Ordering::Relaxed);
        for record in self.records.lock().values() {
            record.forget(worker);
        }
    }

    /// The current workers, whole, after a read of the host's registry (or a
    /// store's whole membership): every record forgets each worker not among
    /// them, so a leave never notified keeps no place. Takes what
    /// [`Self::forget`] takes.
    pub(super) fn keep(&self, standing: &[WorkerId]) {
        self.leaves.fetch_add(1, Ordering::Relaxed);
        let standing: FxHashSet<WorkerId> = standing.iter().copied().collect();
        for record in self.records.lock().values() {
            record.keep(&standing);
        }
    }

    /// The records no list can read again, with the number of each one's last
    /// taking: held only by the map, holding a worker's place, under a model
    /// `stated` says no current worker lists. A list's record is under a
    /// model its first worker lists, so no list reads such a record. The
    /// registry's follow checks each before [`Self::let_go`].
    pub(super) fn unstated(&self, stated: impl Fn(&str) -> bool) -> Vec<(Box<str>, u64)> {
        let mut records = self.records.lock();
        let unstated = records.iter_mut().filter_map(|(model, record)| {
            let record = Arc::get_mut(record)?;
            record.predictor.get_mut().held().next()?;
            (!stated(model)).then(|| (model.clone(), *record.taken.get_mut()))
        });
        unstated.collect()
    }

    /// The records named by [`Self::unstated`] that only the map still holds
    /// and no table took since leave the map with their places. The model's
    /// next table makes a fresh record, as after [`Self::sweep`], and what
    /// they left out stays in [`Self::left_out`].
    pub(super) fn let_go(&self, unstated: &[(Box<str>, u64)]) {
        let mut records = self.records.lock();
        let left: Vec<_> = unstated
            .iter()
            .filter_map(|(model, taken)| {
                let record = Arc::get_mut(records.get_mut(model)?)?;
                (*record.taken.get_mut() == *taken).then(|| records.remove(model))?
            })
            .collect();
        self.count_gone(left.iter());
        // Freed after the mutex, as at a sweep.
        drop(records);
    }

    /// Counts records that left the map, under its mutex, into
    /// [`Self::left_out`] and [`Self::left_past`].
    fn count_gone<'a>(&self, gone: impl Iterator<Item = &'a Arc<PrefixRecord>>) {
        let (mut left_out, mut past) = (0, None);
        for record in gone {
            left_out += record.left_out.load(Ordering::Relaxed);
            past = past.max(Some(record.left.load(Ordering::Relaxed)));
        }
        self.left_out.fetch_add(left_out, Ordering::Relaxed);
        if let Some(past) = past {
            self.left_past
                .fetch_max(past.saturating_add(1), Ordering::Relaxed);
        }
    }

    /// For the engine's timer: a bounded step of each record's waiting work (placements of workers
    /// that left, blocks past a lowered bound); a record whose lock is held then is passed over.
    ///
    /// A record leaves the map once only the map holds it and it holds no worker's place, so a
    /// model's record goes after its last worker, and one with no placement yet can go between two
    /// tables. The next table makes a fresh record whose count of leaves begins past this one's, so
    /// a pick named from the old one writes nothing, as after a leave; the next request of the
    /// prefix writes it again. A thread's kept write holds its record until written on or the
    /// thread ends; the record stays in the map that long and is still swept.
    pub fn sweep(&self) {
        let mut records = self.records.lock();
        // Records are taken only by a clone under this mutex, so one the map
        // alone holds is read, written and kept by nobody.
        let left: Vec<_> = records
            .extract_if(|_, record| {
                let lone = Arc::get_mut(record)
                    .is_some_and(|record| record.predictor.get_mut().held().next().is_none());
                if !lone && record.sweeping.load(Ordering::Relaxed) {
                    if let Some(mut predictor) = record.predictor.try_write() {
                        record.sweep(&mut predictor);
                    }
                }
                lone
            })
            .collect();
        self.count_gone(left.iter().map(|(_, record)| record));
        // Freed after the mutex, so a table's read waits for no free.
        drop(records);
    }

    /// How many picks' prefixes the records left out in whole or in part,
    /// all models and records that left included: a write that met a held
    /// lock is kept by its thread, and left out once no longer kept. For a
    /// host's count beside its count of decisions, never for a decision.
    pub fn left_out(&self) -> u64 {
        let records = self.records.lock();
        let left_out = |record: &Arc<PrefixRecord>| record.left_out.load(Ordering::Relaxed);
        self.left_out.load(Ordering::Relaxed) + records.values().map(left_out).sum::<u64>()
    }

    /// The record of `model`, made at its first asking with its keys at `boundaries`
    /// ([`PrefixRecord::boundaries`]) and bounded by the placements `max_size` tokens make at
    /// `size` tokens a block (the list's first worker's), or read from `behind` at the smallest
    /// size asked ([`PrefixRecord::hold`]). A record of the model keyed the other way leaves as at
    /// [`Self::let_go`], since neither kind of key reads the other's.
    fn record_of(
        &self,
        model: &str,
        max_size: u64,
        size: u32,
        behind: bool,
        boundaries: Option<&[u32]>,
    ) -> Arc<PrefixRecord> {
        let bound = |size: u32| {
            let bound = (max_size / u64::from(size.max(1))).max(1);
            usize::try_from(bound).unwrap_or(usize::MAX)
        };
        let (record, gone) = {
            let mut records = self.records.lock();
            let kept = records
                .get(model)
                .filter(|record| record.boundaries.as_deref() == boundaries)
                .map(Arc::clone);
            let (record, gone) = if let Some(record) = kept {
                (record, None)
            } else {
                let gone = records.remove(model);
                self.count_gone(gone.iter());
                let left = self.left_past.load(Ordering::Relaxed);
                let record = Arc::new(PrefixRecord::new(bound(size), left, boundaries));
                records.insert(model.into(), Arc::clone(&record));
                (record, gone)
            };
            // Unique across the map, so a record made anew never reads as
            // the one that left.
            let taken = self.taken.fetch_add(1, Ordering::Relaxed) + 1;
            record.taken.store(taken, Ordering::Relaxed);
            (record, gone)
        };
        // Outside the map's mutex: the old record's drop, and the write lock
        // a changed bound takes.
        drop(gone);
        record.hold(size, behind, bound);
        record
    }
}

/// One model's record of sent prefixes, shared by every deciding thread.
/// Whom it speaks for: [`Table::recorded`].
struct PrefixRecord {
    predictor: RwLock<PrefixPredictor>,
    /// Where the keys lie: a hash index's boundaries ([`Table::fold_keys`]), or `None` for one key
    /// a block. A table keyed the other way takes a record of its own ([`Affinity::record_of`]).
    boundaries: Option<Box<[u32]>>,
    /// The bound the last table set: a table's read takes the record's write
    /// lock only where it changed.
    bound: AtomicUsize,
    /// The block sizes lists asked with: lists of other sizes share a record read behind a list's
    /// first model, and the bound must not follow which worker heads a list ([`Self::hold`]).
    sizes: Mutex<Sizes>,
    /// Work waits for a sweep: a worker left, or the bound came down.
    sweeping: AtomicBool,
    /// Leaves notified, counted on from [`Affinity::left_past`], under the record's guard (a
    /// reader's where no place goes): a write in parts stops where it changed since its naming.
    left: AtomicU64,
    /// Writes that ended short: a turn met a held lock and their thread kept them no longer
    /// ([`Waiting`]). Written only then, so a pick that records whole writes nothing shared here.
    left_out: AtomicU64,
    /// The last taking by a table, unique across the map: [`Affinity::let_go`] keeps a record
    /// taken since it was named, and never takes one made anew for the one named.
    taken: AtomicU64,
}

/// Who reads the sent-prefix record, in one `u32` so [`Table::speaks`] needs
/// one compare:
/// - `ALONE` (`u32::MAX`): reads sent prefixes only, no prefix stage reading
///   cache events;
/// - `EVENTS` (0): also reads cache events, with no accounting time;
/// - any other value: also reads cache events, under that accounting time in
///   ms (`accounting_ttl_ms` above zero, a tree index, and a model whose
///   cache-event index holds a block).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reader(u32);

impl Reader {
    const EVENTS: Self = Self(0);
    const ALONE: Self = Self(u32::MAX);
    /// The longest accounting time in ms: half a stamp clock's range (about 12.4 days), so a stamp
    /// within it is told from a later one across the wrap ([`PrefixPredictor::record_stamped`]).
    const LONGEST: u32 = (1 << 30) - 1;

    /// `ALONE` where `alone`, else `within` ms where the time is read
    /// (`timed`), else `EVENTS`.
    fn of(alone: bool, within: u32, timed: bool) -> Self {
        match (alone, timed) {
            (true, _) => Self::ALONE,
            (false, true) => Self(within.min(Self::LONGEST)),
            (false, false) => Self::EVENTS,
        }
    }

    const fn alone(self) -> bool {
        self.0 == u32::MAX
    }

    /// Whether the record speaks to it for every worker on a request hashed
    /// by token blocks: `ALONE`, and a reader under an accounting time.
    const fn hears_every_worker(self) -> bool {
        self.0 != 0
    }

    const fn timed(self) -> bool {
        self.0 != 0 && self.0 != u32::MAX
    }
}

/// What the record's rule answers a reader ([`Table::speaks`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Speaks {
    /// The record does not speak.
    No,
    /// It speaks, under no accounting time.
    Plain,
    /// It speaks under the reader's accounting time: a read asks the
    /// stamp of the block it finds, and a write states one.
    Timed,
}

/// The stamp a write states: its pick's instant in ms after a read under an
/// accounting time, else none (`()`, so that write's code holds no stamp).
trait Stamp: Copy {
    fn stated(self) -> Option<u32>;

    /// Whether the write's thread kept it past its pick ([`Kept`]).
    #[inline(always)]
    fn kept(self) -> bool {
        false
    }
}

impl Stamp for () {
    #[inline(always)]
    fn stated(self) -> Option<u32> {
        None
    }
}

impl Stamp for u32 {
    #[inline(always)]
    fn stated(self) -> Option<u32> {
        Some(self)
    }
}

/// The stamp of a write its thread kept after meeting a held lock
/// ([`Waiting`]): its own, older pick's instant. A block stamped later since
/// keeps the later stamp.
#[derive(Clone, Copy)]
struct Kept(u32);

impl Stamp for Kept {
    #[inline(always)]
    fn stated(self) -> Option<u32> {
        Some(self.0)
    }

    #[inline(always)]
    fn kept(self) -> bool {
        true
    }
}

/// What a naming read of the record its pick may write.
#[derive(Clone, Copy, Debug)]
struct RecordRead {
    tick: u16,
    /// The request's leading keys the record holds for a worker of the list, its deepest holders'
    /// depth. A key is a block, or under a hash index a boundary reached ([`Table::fold_keys`]).
    blocks: u32,
    /// Those keys in blocks, as a stage counts a sent prefix: under a hash
    /// index the deepest boundary's depth ([`Table::depth_of`]).
    depth: u32,
    /// The record holds every key of the request for a worker of the list.
    whole: bool,
    /// The request's last block was used at this tick.
    fresh: bool,
    /// [`PrefixRecord::left`] at the read.
    left: u64,
    /// The depth is a write's the reading thread keeps ([`Waiting`]), past
    /// what the record holds.
    waits: bool,
    /// The reader of the read ([`Table::speaks`]): the pick's write asks the
    /// rule by it too, so a write follows its read.
    reader: Reader,
}

/// The decision clock in ms, as writes stamp and reads ask by it; a block keeps
/// its low 31 bits, so both wrap alike ([`PrefixPredictor::record_stamped`]).
const fn stamp_of(now_micros: u64) -> u32 {
    (now_micros / 1_000) as u32
}

/// What a column's fill ([`column()`]) read of the record, for the write
/// after the pick ([`record_by_column`]).
#[derive(Clone, Copy, Debug)]
struct PrefixRead {
    read: RecordRead,
}

impl PrefixRead {
    /// Whether the fill found `entry`'s worker among those sent the request's
    /// deepest block: it wrote that depth into each of their entries.
    fn found(self, entry: &AffinityFacts) -> bool {
        self.read.depth != 0 && entry.predicted_blocks == self.read.depth
    }
}

/// The record's tick at an instant of the decision clock: about a second.
const fn tick_of(now_micros: u64) -> u16 {
    (now_micros >> 20) as u16
}

/// The block sizes a record's lists asked it with ([`PrefixRecord::hold`]).
struct Sizes {
    /// The smallest size a list asked with since the record was made.
    smallest: u32,
    /// A list read the record from behind its first model.
    shared: bool,
}

impl PrefixRecord {
    /// A write gives the lock back after this many blocks.
    const SLICE: usize = 16;
    /// A sweep's step.
    const SWEEP: usize = 64;

    fn new(bound: usize, left: u64, boundaries: Option<&[u32]>) -> Self {
        Self {
            predictor: RwLock::new(PrefixPredictor::new(bound)),
            boundaries: boundaries.map(Into::into),
            bound: AtomicUsize::new(bound),
            sizes: Mutex::new(Sizes {
                smallest: u32::MAX,
                shared: false,
            }),
            sweeping: AtomicBool::new(false),
            left: AtomicU64::new(left),
            left_out: AtomicU64::new(0),
            taken: AtomicU64::new(0),
        }
    }

    /// Bounds the record to `bound` placements. A lower bound forgets
    /// nothing here: the next writes and sweeps remove the oldest blocks.
    fn bound_to(&self, bound: usize) {
        if self.bound.swap(bound, Ordering::Relaxed) != bound {
            self.predictor.write().set_bound(bound);
            self.sweeping.store(true, Ordering::Relaxed);
        }
    }

    /// Bounds the record by `bound` of a block size: `size` while every list
    /// reads it under its first model; once one read it from `behind`, the
    /// smallest size asked since it was made (earlier lists' too), which
    /// never rises. Picked and set under one lock, so a list that picked
    /// before a smaller size cannot set its bound after it.
    fn hold(&self, size: u32, behind: bool, bound: impl Fn(u32) -> usize) {
        let mut sizes = self.sizes.lock();
        sizes.smallest = sizes.smallest.min(size);
        sizes.shared |= behind;
        let size = if sizes.shared { sizes.smallest } else { size };
        self.bound_to(bound(size));
    }

    /// Counts the leave even where the record holds no place for `worker`: a
    /// pick named before it would give the worker its first place, and its
    /// write stops where the count changed. The count changes under the guard
    /// that reads or clears the place, so no read pairs the new count with
    /// the old place.
    fn forget(&self, worker: WorkerId) {
        let held = self.predictor.read();
        if !held.holds(worker) {
            self.left.fetch_add(1, Ordering::Release);
            return;
        }
        drop(held);
        let mut predictor = self.predictor.write();
        self.left.fetch_add(1, Ordering::Release);
        predictor.forget(worker);
        self.sweeping.store(true, Ordering::Relaxed);
    }

    /// Forgets every worker not in `standing`, after counting one leave: a
    /// worker `standing` no longer names may be under its first pick.
    fn keep(&self, standing: &FxHashSet<WorkerId>) {
        let held = self.predictor.read();
        self.left.fetch_add(1, Ordering::Release);
        let gone: Vec<WorkerId> = held
            .held()
            .filter(|worker| !standing.contains(worker))
            .collect();
        drop(held);
        for worker in gone {
            self.forget(worker);
        }
    }

    /// One step of the work that waits, under the writer's guard.
    fn sweep(&self, predictor: &mut PrefixPredictor) {
        if self.sweeping.load(Ordering::Relaxed) && predictor.sweep(Self::SWEEP) < Self::SWEEP {
            self.sweeping.store(false, Ordering::Relaxed);
        }
    }

    /// Whether a pick after `read` is a repeat, which records nothing: by `read` the record holds
    /// the whole request for the picked worker, its end used at this tick, and `held` says the
    /// naming found that worker among those sent the deepest block. A write would add no block and
    /// no tick, only make that end the newest again, which can change what the bound evicts next.
    fn repeats(&self, read: &RecordRead, held: bool) -> bool {
        if !(read.whole && read.fresh && held) {
            return false;
        }
        // A fresh repeat need not wait for a writer to sweep.
        if self.sweeping.load(Ordering::Relaxed) {
            if let Some(mut predictor) = self.predictor.try_write() {
                self.sweep(&mut predictor);
            }
        }
        true
    }

    /// Records `keys` as sent to `target` from its first `done` blocks on, after a naming at `tick`
    /// with `left` leaves notified; not for a repeat ([`Self::repeats`]). A turn of [`Self::SLICE`]
    /// blocks takes the lock by try-lock; one that meets it held ends the write and returns the
    /// blocks written; the thread keeps the rest ([`Waiting`]). `None` where nothing is left: the
    /// request is whole, or a leave came since the naming, held lock or not.
    fn write<S: Stamp>(
        &self,
        keys: &[u64],
        done: usize,
        target: WorkerId,
        tick: u16,
        left: u64,
        stamp: S,
    ) -> Option<usize> {
        if keys.is_empty() {
            return None;
        }
        let mut done = done.min(keys.len());
        loop {
            // `done` is what the target holds as the turn begins.
            let end = (done + Self::SLICE).min(keys.len());
            let Some(mut predictor) = self.predictor.try_write() else {
                // A stale write returned here would be kept, taking the
                // place of a write that can still succeed.
                return (self.left.load(Ordering::Relaxed) == left).then_some(done);
            };
            // Under the lock the count is current.
            if self.left.load(Ordering::Relaxed) != left {
                return None;
            }
            // A timed write stamps each block it covers or makes with its
            // pick's instant, except one stamped later than a kept write's.
            match stamp.stated() {
                Some(at) => {
                    let kept = stamp.kept();
                    predictor.record_stamped(&keys[..end], done, target, tick, at, kept);
                }
                None => predictor.record_behind(&keys[..end], done, target, tick),
            }
            if end == keys.len() {
                self.sweep(&mut predictor);
                return None;
            }
            done = end;
            RwLockWriteGuard::unlock_fair(predictor);
        }
    }
}

/// What is kept of one list of workers for the affinity stages, beside the
/// list.
#[derive(Default)]
pub struct PoolAffinity {
    table: ArcSwapOption<Table>,
    /// A decision is reading the table again; the others use the current one.
    reading: AtomicBool,
    /// The list's rows by address and by id, shared by every table of the list and every set;
    /// made at the first table read, so a list no affinity stage reads allocates nothing for it.
    rows: OnceLock<Arc<ListRows>>,
    /// Whether a pair's side over the list may walk a lent token tree ([`Self::sides_may_walk`]): 0
    /// until a table is read, then [`NO_TREE`] until one finds a tree, then [`A_TREE`] for good.
    trees: AtomicU8,
    /// Per later set of rows the spec's profiles read ([`Self::of_rows`]):
    /// made empty at the first request of one, never under a spec with none.
    later: OnceLock<Box<[PoolAffinity]>>,
    /// Whose settings the table is read by: zero for the list's own table,
    /// read by its model's, and a later set's number for that set's.
    by: u16,
}

/// [`PoolAffinity::trees`]: the list's tables found its side no token tree.
const NO_TREE: u8 = 1;
/// [`PoolAffinity::trees`]: a table found its side a token tree
/// ([`Table::side_tree`]).
const A_TREE: u8 = 2;

impl fmt::Debug for PoolAffinity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PoolAffinity")
            .field("read", &self.table.load().is_some())
            .finish()
    }
}

/// Gives the flag of a table's read back, whatever becomes of the read.
struct Reading<'a>(&'a AtomicBool);

impl Drop for Reading<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// The placement map a host lends a list under a hash index
/// ([`CacheIndexes::placement_map`]), with what the spec says of it.
struct Placed {
    map: Arc<PlacementMap>,
    /// The spec's boundaries, in tokens, ascending.
    boundaries: Box<[usize]>,
    /// How long a holder lives in the map: the model's `ttl_s`.
    ttl: Duration,
}

/// One list of workers as one model and phase's decisions name rows from it,
/// read in one pass: who the index speaks for, and who is warming. Current
/// for a second, or until the index ends it ([`Self::stands_by_index`]).
struct Table {
    model: Box<str>,
    phase: Phase,
    /// The decision clock at the read.
    read_at: u64,
    /// The most rows of each list a decision is named, the profile's sample;
    /// `0` where it is named no row.
    cap: usize,
    /// Whether a full tree naming leaves the pass's test to the draw of a decision that may be
    /// asked again: by picker and list length (`Engine::affinity_rows_join`), never in a later set.
    draw_asks: bool,
    /// [`Self::draw_asks`] for the index's naming; `false` also where the table looks no index up
    /// ([`Self::lookup`]), since that naming has no second read ([`Self::name_kept`]).
    draw_asks_looked: bool,
    /// The place's stages read affinity; with no row named, a single
    /// decision is then handed the column whole.
    reads: bool,
    /// A pick states its worker's entry: the place's own profile reads affinity and the table took
    /// no placement map, under which the classic policy observes no match ratio.
    states: bool,
    /// In a lent map, a pick of a worker the head names states the head (`OverlapSource::Map`): the
    /// own profile reads affinity, and a count of sends credits a send's remainder.
    states_head: bool,
    /// Per worker in list order: its age at the read, the index's blocks and their growth since
    /// admission. Decisions read a thread's copy ([`Column`]); empty where the read returned early.
    column: Box<[AffinityFacts]>,
    /// This table's number in the process, never zero or reused: a thread's
    /// column copy names its table by it ([`Column::stand`]).
    serial: u64,
    /// The model's index, where handed one; kept while it holds no block too,
    /// since each decision asks again ([`Self::stands_by_index`]).
    index: Option<Arc<dyn CacheIndex>>,
    /// [`CacheIndex::holds_a_block`] at the read, before the numbers. An index that holds none
    /// reads as no index: no number, no worker heard, and the host's token tree where it lends one.
    holds: bool,
    /// [`Self::index_alone`], set once at the read.
    decides: bool,
    /// [`CacheIndex::numbers_reused`] at the read, before the numbers, which
    /// hold while it is unchanged ([`Self::numbered`]).
    reused: u64,
    /// Index number -> row of the list.
    row_of: Box<[u32]>,
    /// One bit per index number: a row of the list the index speaks for.
    /// The index's lookup is kept within these.
    within: Box<[u64]>,
    /// Row -> its index number, `NONE` where none: the bits a request held
    /// to places is kept within ([`Self::mask`]).
    numbers: Box<[u32]>,
    /// One bit per row: the index speaks for the row on a request hashed by token blocks (it has a
    /// number and a block or more).
    heard: Box<[u64]>,
    /// Whether the index speaks for any row, and whether it leaves any row
    /// to the record: [`Self::recorded`]'s last arm, asked of no one row.
    heard_any: bool,
    unheard_any: bool,
    /// The model's record of sent prefixes, where the profile reads one.
    record: Option<Arc<PrefixRecord>>,
    /// The reader of a single decision over the place ([`Reader`], `Engine::pool_record_for`); a
    /// pair's side reads by [`Self::side_reader`]. Whom the record speaks for: [`Self::recorded`].
    reader: Reader,
    /// The reader of the profile deciding the place's side of the model's pair, which fills a
    /// side's column ([`column()`]); it can differ from [`Self::reader`].
    side_reader: Reader,
    /// Under a tree index, the side's profile reads sent prefixes (`Engine::side_reads_sent`): the
    /// side may be decided inside the token tree lent for its phase ([`Self::side_walks`]).
    side_lent: bool,
    /// Under a tree index, the place's own profile is named no row and reads sent prefixes, and the
    /// table holds a lent token tree: its column may be decided in it ([`Self::column_tree`]).
    column_lent: bool,
    /// Under a tree index, the reader of a single decision named rows reads holders in a tree
    /// alone (`Engine::reads_tree_alone_for`): its naming asks no index; it gets no warming row.
    tree_alone: bool,
    /// [`Self::looks_up`] and [`Self::names_by_hashes`], made once at the read's end; both `false`
    /// where the read returned early (no worker, or no affinity read and no estimate asked).
    lookup: bool,
    hashes: bool,
    /// The view's boundaries in tokens, ascending, that the record keys a request at under a hash
    /// index ([`Self::fold_keys`]); `None` under a tree index (a key a block) or a lent map.
    boundaries: Option<Box<[u32]>>,
    /// [`Self::named_by_record`], set once at the read.
    names: bool,
    /// The host's token tree for the place by hash kind ([`sent_slot`]), where it lends one and the
    /// profile reads a record; when it is asked for: [`CacheIndexes::token_tree`].
    sent: [Option<Arc<TokenTree>>; 2],
    /// The host's string tree for the place, where lent and the profile reads a record: a request
    /// of text whose host names its entry is decided in its match, beside an index too.
    sent_text: Option<Arc<StringTree>>,
    /// The host's placement map for the place under a hash index, where lent: the table then reads
    /// no index, tree or record ([`Self::decide_in_map`]).
    placed: Option<Placed>,
    /// The spec's block size, in tokens: what a tree's match is counted by
    /// for a request its host counted with none ([`Self::blocks_of`]).
    block: u32,
    /// Rows by address, for a worker a tree or a placement map names;
    /// empty where the host lends neither.
    by_address: RowsByAddress,
    /// Rows by worker id, for a worker of the record ([`rows_by_id`]); empty
    /// where the list keeps no record.
    by_id: RowsById,
    /// The list's warming rows, ascending, each with the instant its naming
    /// ends on the decision clock.
    warming: Box<[(u32, u64)]>,
    /// Whether the rows are the thin, and from when they are named.
    ruled: WarmUpState,
    /// The earliest end among the rows.
    first_end: u64,
}

/// The slot of [`Table::sent`] for a request's hash kind.
const fn sent_slot(kind: HashKind) -> usize {
    match kind {
        HashKind::Token => 0,
        HashKind::Text => 1,
    }
}

/// A duration in microseconds, saturating.
fn micros(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

/// Microseconds as a column's whole milliseconds, saturating.
fn millis(micros: u64) -> u32 {
    u32::try_from(micros / 1_000).unwrap_or(u32::MAX)
}

/// How many tables this process has read ([`Table::serial`]).
static TABLES_READ: AtomicU64 = AtomicU64::new(0);

/// A count as a row's 32 bits, saturating.
fn count(blocks: usize) -> u32 {
    u32::try_from(blocks).unwrap_or(u32::MAX)
}

/// What a lent token tree's match counts after its key's marker, in tokens: the match's size, then
/// the entry's. With no unit an id is a token. Under a unit ([`TokenKey::page_tokens`]) each whole
/// page past the marker's counts as that many tokens, for both counts: a page the marker ends
/// inside is the marker's, and a last page the ids do not fill counts as none, as the tree holds
/// none of it.
#[inline]
fn tokens_behind(
    sent: &TokenTree,
    key: &TokenKey<'_>,
    found: &kv_index::TokenMatchResult,
) -> (usize, usize) {
    let matched = found.matched_token_count.saturating_sub(key.marker);
    let of = found.input_token_count.saturating_sub(key.marker);
    match key.page_tokens as usize {
        0 => (matched, of),
        unit => {
            let page = sent.page_size().max(1);
            let marker = key.marker.div_ceil(page);
            let behind = |ids: usize| (ids / page).saturating_sub(marker).saturating_mul(unit);
            (
                behind(found.matched_token_count),
                behind(found.input_token_count),
            )
        }
    }
}

/// A lent token tree's match as a decision's rows state it ([`TreeMatch`]), from
/// [`tokens_behind`]'s counts. A key of token ids states them as they are. Under a unit, a request
/// hashed by its text was named a page per window, counted at the crate's bytes per token, so its
/// counts go back to bytes in whole windows ([`units_within`]).
#[inline]
fn stated_by(key: &TokenKey<'_>, kind: HashKind, matched: usize, of: usize) -> TreeMatch {
    match key.page_tokens {
        0 => TreeMatch::new(count(matched), count(of)),
        _ => TreeMatch::new(
            units_within(count(matched), kind),
            units_within(count(of), kind),
        ),
    }
}

/// A list's rows by worker id ([`Table::row_by_id`]): a fill asks it of
/// every worker the record lists, so one map read answers. Of two rows with
/// one id, the map keeps the one a binary search of the sorted ids finds.
fn rows_by_id(ids: &[WorkerId]) -> FxHashMap<WorkerId, u32> {
    let mut ascending: Vec<(WorkerId, u32)> = ids.iter().copied().zip(0u32..).collect();
    ascending.sort_unstable_by_key(|&(id, _)| id);
    let found = |&(id, _): &(WorkerId, u32)| {
        let at = ascending.binary_search_by_key(&id, |&(id, _)| id).ok()?;
        Some((id, ascending.get(at)?.1))
    };
    ascending.iter().filter_map(found).collect()
}

/// Sets the bit of `at`.
fn set(mask: &mut [u64], at: usize) {
    if let Some(word) = mask.get_mut(at / 64) {
        *word |= 1 << (at % 64);
    }
}

impl Table {
    /// The list's table for its place, read at the decision's instant in one pass: per worker its
    /// index number (one lookup by address), blocks, their growth since admission and its admission
    /// instant, then the warming rows. The list's own table is read by its model's settings; a
    /// later set's (`LATER`) by `by`, that set's profiles' settings. Rows by address and by id
    /// come from `kept`, built once with the list.
    fn read<const LATER: bool>(asked: &Asked<'_>, by: Option<&NamedBy>, kept: &ListRows) -> Self {
        let Asked {
            affinity,
            spec,
            workers,
            ids,
            model,
            phase,
            now,
        } = *asked;
        let engine = spec.engine();
        let by = if LATER { by } else { None };
        let cap = by.map_or_else(|| engine.affinity_rows_cap(model, phase), |by| by.cap);
        let cap = match cap {
            u32::MAX => usize::MAX,
            cap => cap as usize,
        };
        let reads = cap != 0 || engine.needs_for(model, phase).affinity;
        let draw_asks = !LATER && engine.affinity_rows_join(model, phase, workers.len());
        let mut table = Self {
            model: model.into(),
            phase,
            read_at: now,
            cap,
            draw_asks,
            draw_asks_looked: false,
            reads,
            states: engine.profile_reads_affinity(model, phase),
            states_head: false,
            column: Box::default(),
            serial: TABLES_READ.fetch_add(1, Ordering::Relaxed) + 1,
            index: None,
            holds: false,
            decides: false,
            reused: 0,
            row_of: Box::default(),
            within: Box::default(),
            numbers: Box::default(),
            heard: Box::default(),
            heard_any: false,
            unheard_any: false,
            record: None,
            names: false,
            reader: Reader::EVENTS,
            side_reader: Reader::EVENTS,
            side_lent: false,
            column_lent: false,
            tree_alone: false,
            lookup: false,
            hashes: false,
            boundaries: None,
            sent: [None, None],
            sent_text: None,
            placed: None,
            block: spec.block_size(),
            by_address: RowsByAddress::default(),
            by_id: RowsById::default(),
            warming: Box::default(),
            ruled: WarmUpState::default(),
            first_end: u64::MAX,
        };
        // An empty list names no holder and writes no prefix: nothing is read. Under a binding that
        // matches by estimated uncached tokens, a single's own table and a pair's prefill table are
        // read whatever the stages read, for the estimate (`Self::deepest_held`).
        let estimated = matches!(phase, Phase::Single | Phase::Prefill);
        let estimates = !LATER && estimated && engine.matches_by_estimate();
        let Some(first) = workers.first().filter(|_| reads || estimates) else {
            return table;
        };
        // The index is its workers' model's, by the id they registered
        // under: a request may name the model by another.
        let registered = first.model_id();
        // The record, settings, trees and map are those of the model the request names, by the id
        // of the first worker's card that answers to it (an id before an alias): a list holds
        // workers of different first models. A name no card answers to reads the first model's.
        let mut named = None;
        first.any_model(&mut |card| {
            let id = card.id == model;
            if id || (named.is_none() && card.matches(model)) {
                named = Some(card.id.clone());
            }
            id
        });
        let named = named.as_deref().unwrap_or(registered);
        let settings = spec.index_for(named);
        let hash = settings.kind == IndexKind::Hash;
        let record = by.map_or_else(
            || engine.pool_record_for(model, phase),
            |by| by.sent.then_some(by.sent_alone),
        );
        let lent = affinity.indexes.get();
        // The map is asked for under a hash index at the single phase only, for a profile that
        // reads a record and is named rows under a cap: a side's table fills a column, which
        // decides inside no map. A lent map replaces the index; with none the record is used.
        let single = phase == Phase::Single;
        let placed = lent
            .filter(|_| hash && single && record.is_some() && cap != 0)
            .and_then(|indexes| indexes.placement_map(named, phase));
        // With a lent map no pick's share is stated, only the head a pick's
        // worker holds, for a count that credits a remainder and no series.
        table.states_head = table.states && placed.is_some() && engine.credits_a_remainder();
        table.states &= placed.is_none();
        let index = lent
            .filter(|_| placed.is_none())
            .and_then(|indexes| indexes.index(registered));
        // The flag before the count and the numbers: a first block or the
        // last one's leaving during this pass leaves a stale flag, read again
        // next decision.
        table.holds = index.as_ref().is_some_and(|index| index.holds_a_block());
        table.decides = table.holds && phase == Phase::Single;
        // The count before the numbers, for the same reason.
        table.reused = index.as_ref().map_or(0, |index| index.numbers_reused());
        // An index that holds no block is read as none ([`Self::holds`]).
        let heard_by = index.as_ref().filter(|_| table.holds);
        let rows = workers.len();
        let mut numbers = vec![NONE; rows];
        let mut sizes = vec![0u32; rows];
        let mut growth = vec![0u32; rows];
        let mut admitted = vec![0u64; rows];
        let mut column = vec![AffinityFacts::default(); rows];
        let mut numbered = 0usize;
        for (row, worker) in workers.iter().enumerate() {
            let age = micros(worker.admitted_age());
            admitted[row] = now.saturating_sub(age);
            column[row].admitted_age_ms = millis(age);
            let Some(index) = heard_by else {
                continue;
            };
            let number = index.worker_number(worker.url());
            let Some(number) = number.filter(|&number| (number as usize) < NUMBERS) else {
                continue;
            };
            let blocks = index.worker_blocks(number);
            numbers[row] = number;
            sizes[row] = count(blocks);
            // The worker keeps its own baseline: what its index held when
            // this admission was first read.
            growth[row] = count(worker.warmup_growth(blocks));
            column[row].indexed_blocks = sizes[row];
            column[row].indexed_growth = growth[row];
            numbered = numbered.max(number as usize + 1);
        }
        table.column = column.into();
        let mut row_of = vec![NONE; numbered];
        let mut within = vec![0u64; numbered.div_ceil(64)];
        let mut heard = vec![0u64; rows.div_ceil(64)];
        for (row, (&number, &size)) in numbers.iter().zip(&sizes).enumerate() {
            if number == NONE {
                continue;
            }
            row_of[number as usize] = row as u32;
            if size > 0 {
                set(&mut within, number as usize);
                set(&mut heard, row);
                table.heard_any = true;
            }
        }
        table.unheard_any = (0..rows).any(|row| !is_set(&heard, row));
        table.index = index;
        table.row_of = row_of.into();
        table.within = within.into();
        table.numbers = numbers.into();
        table.heard = heard.into();
        if let Some(map) = placed {
            // The map and its lifetime are the named model's, and the
            // boundaries are the spec's.
            let tokens = |&boundary: &u32| usize::try_from(boundary).unwrap_or(usize::MAX);
            table.placed = Some(Placed {
                map,
                boundaries: spec.boundaries().iter().map(tokens).collect(),
                ttl: Duration::from_secs(u64::from(settings.ttl_s)),
            });
            table.by_address = kept.by_address(workers);
        }
        // A table that took a lent map keeps no record. Under a hash index the record is keyed at
        // the view's boundaries and no tree is asked for.
        if let Some(alone) = record.filter(|_| table.placed.is_none()) {
            let size = affinity.block_size_under(spec, registered);
            let size = size.unwrap_or_else(|| spec.block_size()).max(1);
            let behind = named != registered;
            let boundaries: Option<Box<[u32]>> = hash.then(|| spec.boundaries().into());
            let record = affinity.record_of(
                named,
                settings.max_size,
                size,
                behind,
                boundaries.as_deref(),
            );
            table.record = Some(record);
            // An accounting time is read only under a tree index whose model
            // index holds a block: the classic policy books a dispatch only
            // there.
            let timed = !hash && table.holds;
            let within = by.map_or_else(|| engine.accounting_for(model, phase), |by| by.accounting);
            table.reader = Reader::of(alone, within, timed);
            if let Some((alone, within)) = engine.side_named_by(model, phase) {
                table.side_reader = Reader::of(alone, within, timed);
                table.side_lent = !hash;
            }
            // The record names a decision under a hash index, and under a
            // tree index for a single reader under an accounting time.
            table.names = boundaries.is_some() || table.reader.timed();
            table.boundaries = boundaries;
            let whole = !LATER && cap == 0 && !hash;
            table.column_lent = whole && engine.reads_sent_for(model, phase);
            let single = cap != 0 && !hash;
            if single {
                table.tree_alone = by.map_or_else(
                    || engine.reads_tree_alone_for(model, phase),
                    |by| by.tree_alone,
                );
            }
            let lends = single || table.side_lent || table.column_lent;
            if lends && (!table.holds || table.tree_alone) {
                // A request of either kind is decided inside the one tree.
                let tree = lent.and_then(|indexes| indexes.token_tree(named, phase));
                table.sent = [tree.clone(), tree];
            }
            // With no tree for its column, every such request takes the
            // record's path.
            let held = table.sent[sent_slot(HashKind::Token)].is_some();
            table.column_lent = table.column_lent && held;
            if single {
                // Text reads no index: its tree is asked for beside one too.
                table.sent_text = lent.and_then(|indexes| indexes.string_tree(named, phase));
                // Without a string tree, text can be named in the token tree,
                // asked for beside an index that holds a block for text alone.
                if table.sent_text.is_none() && table.holds && !table.tree_alone {
                    table.sent[sent_slot(HashKind::Text)] =
                        lent.and_then(|indexes| indexes.token_tree(named, phase));
                }
            }
            let lent_tokens = table.sent.iter().any(Option::is_some);
            if lent_tokens || table.sent_text.is_some() {
                table.by_address = kept.by_address(workers);
            }
            table.by_id = kept.by_id(ids);
        }
        // No warming row where the index holds no block (the classic policy slices warm-up only on
        // its cache-event path), nor for a reader of a tree alone: its holders carry no index
        // block, so a warm-up stage would read its every request as a miss.
        let warms = table.holds && !table.tree_alone;
        let rule = by.map_or_else(|| engine.pool_rule_for(model, phase), |by| by.rule);
        if let Some(rule) = rule.filter(|_| warms) {
            let (mut level, mut warming) = (Vec::new(), Vec::new());
            table.ruled = rule.list_warming_rows_grown(
                &sizes,
                &growth,
                &admitted,
                now,
                &mut level,
                &mut warming,
            );
            let ends = warming.iter().map(|&(_, until)| until);
            table.first_end = ends.min().unwrap_or(u64::MAX);
            table.warming = warming.into();
        }
        // The naming's two tests, made here once, the lookup's first (the
        // hashes' test reads it); everything they read is set by now.
        table.lookup = table.looks_up();
        table.hashes = table.names_by_hashes();
        // Left to the draw only where a second read has an index to ask.
        table.draw_asks_looked = table.draw_asks && table.lookup && table.index.is_some();
        table
    }

    fn is_of(&self, model: &str, phase: Phase) -> bool {
        self.phase == phase && *self.model == *model
    }

    /// Whether the table's numbers are still the index's
    /// ([`CacheIndex::numbers_reused`]). The count does not say which number
    /// moved, so once it changed any number may name a former worker.
    fn numbered(&self) -> bool {
        let index = self.index.as_ref();
        index.is_none_or(|index| index.numbers_reused() == self.reused)
    }

    /// Whether the table is still current for its index, asked each time a decision takes it: the
    /// answer to holding a block is unchanged ([`CacheIndex::holds_a_block`]) and, where it held
    /// one, the numbers are still the index's ([`Self::numbered`]). So a first block and the last
    /// block's leaving read the table again at the first decision that sees it.
    fn stands_by_index(&self) -> bool {
        let Some(index) = self.index.as_ref() else {
            return true;
        };
        index.holds_a_block() == self.holds
            && (!self.holds || index.numbers_reused() == self.reused)
    }

    /// The deepest prefix of the request a worker of the list holds by the
    /// index, in the request's blocks ([`deepest_held`]), among the rows the
    /// index speaks for. `0` for a request hashed by its text or stating no
    /// block, where the index speaks for no row, and where a number changed
    /// hands during the lookup ([`Self::numbered`]).
    fn deepest_held(&self, facts: &RequestFacts<'_>, kept: &mut Vec<(u32, u32)>) -> u16 {
        let tokens = !facts.block_hashes.is_empty() && facts.hash_kind == HashKind::Token;
        let index = self.index.as_deref();
        let Some(index) = index.filter(|_| tokens && self.heard_any) else {
            return 0;
        };
        // Only the deepest; no draw, as every holder of it holds the same.
        index.deepest_into(
            facts.block_hashes,
            facts.block_size,
            &self.within,
            1,
            &mut |_| 0,
            kept,
        );
        if !self.numbered() {
            return 0;
        }
        // A request states 8,190 block hashes at the most
        // (`MAX_BLOCK_HASHES`), so the count fits the facts' two bytes.
        let blocks = kept.first().map_or(0, |&(_, blocks)| blocks);
        u16::try_from(blocks).unwrap_or(u16::MAX)
    }

    /// Whom the record of sent prefixes speaks for on a request hashed by `kind`, to `reader`,
    /// asked by every read and write of it; `row` asks of one worker, `None` of any. In order:
    /// every worker for text (no index speaks of text), a reader of sent prefixes alone, or a timed
    /// reader (a placement not yet reported is only in the record); none where the index decides
    /// alone ([`Self::index_alone`]); else each worker the index holds no block for.
    fn recorded(&self, kind: HashKind, reader: Reader, row: Option<u32>) -> bool {
        match (kind, row) {
            (HashKind::Text, _) => true,
            (HashKind::Token, _) if reader.hears_every_worker() => true,
            (HashKind::Token, _) if self.index_alone() => false,
            (HashKind::Token, Some(row)) => !is_set(&self.heard, row as usize),
            (HashKind::Token, None) => self.unheard_any,
        }
    }

    /// [`Self::recorded`]'s arms that ask no worker, for a read that asks
    /// many workers to test once first ([`Self::read_record`]).
    #[inline(always)]
    fn every_worker(kind: HashKind, reader: Reader) -> bool {
        match kind {
            HashKind::Text => true,
            HashKind::Token => reader.hears_every_worker(),
        }
    }

    /// [`Self::recorded`]'s arms after [`Self::every_worker`], for the worker
    /// at `row`. A read that asks in these two parts must keep them equal to
    /// the rule.
    #[inline(always)]
    fn past_index(&self, row: u32) -> bool {
        !self.index_alone() && !is_set(&self.heard, row as usize)
    }

    /// [`Self::recorded`], plus whether the reader's accounting time applies
    /// ([`Self::timed`]). A pick's write states a stamp only after
    /// [`Speaks::Timed`].
    #[inline(always)]
    fn speaks(&self, kind: HashKind, reader: Reader, row: Option<u32>) -> Speaks {
        if !self.recorded(kind, reader, row) {
            Speaks::No
        } else if Self::timed(kind, reader) {
            Speaks::Timed
        } else {
            Speaks::Plain
        }
    }

    /// Whether the record goes by the reader's accounting time: the reader
    /// has one and `kind` is token blocks, as an engine's events are; text
    /// reads as under no time.
    #[inline(always)]
    fn timed(kind: HashKind, reader: Reader) -> bool {
        reader.timed() && kind == HashKind::Token
    }

    /// Whether the model's index decides a request hashed by token blocks by itself, as the classic
    /// policy's event path does: a single request, under an index that holds a block. For a reader
    /// of cache events with no accounting time the record is then neither read nor written, and a
    /// worker the index holds nothing for is named nothing. Set at the read, so as old as the table
    /// ([`Self::stands_by_index`]).
    fn index_alone(&self) -> bool {
        self.decides
    }

    fn row_by_id(&self, id: WorkerId) -> Option<u32> {
        self.by_id.row(id)
    }

    /// The row of worker `id` where [`Self::recorded`] speaks for it.
    fn spoken_row(&self, id: WorkerId, kind: HashKind, reader: Reader) -> Option<u32> {
        let row = self.row_by_id(id)?;
        self.recorded(kind, reader, Some(row)).then_some(row)
    }

    /// Names a request's rows into `buffers` from a tree's match: the list's workers among `sent`,
    /// each holding its first `blocks` blocks (none under one block: the decision reads the depth
    /// from the match, [`AffinityRows::tree`]), and the warming rows; each list at most the cap, a
    /// draw past it, ascending by row, among `places` only. Returns how many rows the match held
    /// among the places.
    fn name_sent<'a>(
        &self,
        sent: impl IntoIterator<Item = &'a str>,
        blocks: u32,
        workers: &[Arc<dyn Worker>],
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
    ) -> usize {
        let Buffers {
            holders,
            warming,
            picked,
            live,
            ..
        } = buffers;
        warming.clear();
        let mut draw = Draw::new(facts.seed ^ HOLDERS_STREAM);
        let all = |_| false;
        let cap = self.cap;
        let seen = self.draw_sent(sent, blocks, workers, places, all, cap, &mut draw, holders);
        self.name_warming(facts, places, warming, picked, live);
        seen
    }

    /// Draws a tree's match into `holders`, emptied first: the list's rows
    /// among `sent` and `places` that `refused` does not name, each holding
    /// its first `blocks` blocks, ascending by row. Up to `cap` all are
    /// kept; past it each row is equally likely to be kept, by `draw`.
    /// Returns how many rows there were.
    // Inlined so the naming's always-false `refused` folds away.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the match's tenants and their depth, the list, the request's places, the rows refused, the cap, the draw, and the holders"
    )]
    fn draw_sent<'a>(
        &self,
        sent: impl IntoIterator<Item = &'a str>,
        blocks: u32,
        workers: &[Arc<dyn Worker>],
        places: Option<&[u32]>,
        refused: impl Fn(u32) -> bool,
        cap: usize,
        draw: &mut Draw,
        holders: &mut Vec<AffinityHolder>,
    ) -> usize {
        holders.clear();
        let mut seen = 0usize;
        for address in sent {
            self.by_address.rows_at(workers, address, |row| {
                if !among(places, row) || refused(row) {
                    return;
                }
                let holder = AffinityHolder {
                    row,
                    overlap_blocks: 0,
                    predicted_blocks: blocks,
                };
                seen += 1;
                if seen <= cap {
                    holders.push(holder);
                } else if let Some(slot) = holders.get_mut(below(draw, count(seen)) as usize) {
                    *slot = holder;
                }
            });
        }
        holders.sort_unstable_by_key(|holder| holder.row);
        seen
    }

    /// [`Self::name_kept`] for a tree's match past the cap: where `kept` keeps no drawn holder, one
    /// more draw of [`MORE_CAPS`] caps at most is made among the match's other rows (from `sent`,
    /// no second walk), asked in the draw's order, and those that pass stay ([`stand_kept`]); if
    /// none passes, the first naming stays. `tested`: a draw's filters refused each drawn holder
    /// already.
    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "what the naming takes, the pass's test, and whether a draw asked it"
    )]
    fn sent_kept<'a>(
        &self,
        sent: impl IntoIterator<Item = &'a str>,
        blocks: u32,
        workers: &[Arc<dyn Worker>],
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
        kept: &impl Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
        tested: bool,
    ) {
        let Buffers {
            holders,
            first,
            refused,
            ..
        } = buffers;
        if kept(facts, untested(holders, tested), false) != Some(None) {
            return;
        }
        first.clear();
        first.extend_from_slice(holders);
        // None of the first draw passes: mark them in a reusable bitset for O(1) checks.
        let words = workers.len().div_ceil(64);
        if refused.len() < words {
            refused.resize(words, 0);
        }
        for holder in holders.iter() {
            set(refused, holder.row as usize);
        }
        struct ClearRefused<'a> {
            refused: &'a mut [u64],
            first: &'a [AffinityHolder],
        }
        impl Drop for ClearRefused<'_> {
            fn drop(&mut self) {
                for holder in self.first {
                    unset(self.refused, holder.row as usize);
                }
            }
        }
        let guard = ClearRefused { refused, first };
        let seed = facts.seed ^ SECOND_READ_STREAM;
        let mut draw = Draw::new(seed);
        let gone = |row: u32| is_set(guard.refused, row as usize);
        let more = self.cap.saturating_mul(MORE_CAPS);
        self.draw_sent(
            sent, blocks, workers, places, gone, more, &mut draw, holders,
        );
        drop(guard);
        holders.sort_unstable_by_key(|holder| drawn(seed, holder.row));
        stand_kept(holders, first, self.cap, facts, kept);
    }

    /// The mask the index's lookup is kept within: the table's, or for a
    /// request held to `places` the table's bits of those rows, written into
    /// `own`.
    // One caller, inlined in the naming. [`Self::name_kept`] repeats the rule
    // rather than call it: a second caller slowed the naming.
    fn mask<'m>(&'m self, places: Option<&[u32]>, own: &'m mut Vec<u64>) -> &'m [u64] {
        let Some(places) = places else {
            return &self.within;
        };
        own.clear();
        own.resize(self.within.len(), 0);
        for &row in places {
            let number = self.numbers.get(row as usize).copied().unwrap_or(NONE);
            if number != NONE && is_set(&self.within, number as usize) {
                set(own, number as usize);
            }
        }
        own
    }

    /// Whether a decision named its rows reads the record of sent prefixes and writes it behind its
    /// pick: under a hash index where the table keeps a record; under a tree index only for a
    /// single reader under an accounting time whose model's index holds a block, on token blocks
    /// ([`Self::name`]), where the classic policy books a dispatch. Elsewhere a lent tree or the
    /// index takes the record's place. A column's decision can read the record under either kind.
    fn named_by_record(&self) -> bool {
        self.names
    }

    /// Whether a decision named its rows may ask the model's index for its holders: the index holds
    /// a block for a worker of the list and the reader does not read a tree alone
    /// ([`Self::tree_alone`]); the estimate's lookup ([`Self::deepest_held`]) does not ask this.
    /// Run once at the read; kept in [`Self::lookup`].
    fn looks_up(&self) -> bool {
        self.heard_any && !self.tree_alone
    }

    /// Whether a naming asks for the prompt's block hashes: for the record
    /// ([`Self::named_by_record`]) or the index's lookup ([`Self::lookup`]), whether or not they
    /// then read this request. With neither, a request whose making left its hashes out is never
    /// hashed for its decision. Run once at the read, after the lookup's test; kept in
    /// [`Self::hashes`].
    fn names_by_hashes(&self) -> bool {
        self.named_by_record() || self.lookup
    }

    /// Names a request's rows into `buffers`: its deepest holders and the warming rows, each list
    /// at most the cap (a draw past it), by row, among `places` only. The index names holders on
    /// token blocks ([`Self::lookup`]), the record ([`Self::named_by_record`]) in the room left, or
    /// first for a reader of sent prefixes alone; a row both name is kept once with both counts, so
    /// the naming can come up short of its cap. Returns the record's read.
    fn name(
        &self,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
    ) -> Option<RecordRead> {
        let Buffers {
            holders,
            warming,
            kept,
            keys,
            deepest,
            picked,
            live,
            within,
            waiting,
            ..
        } = buffers;
        holders.clear();
        warming.clear();
        let cap = self.cap;
        let mut draw = Draw::new(facts.seed ^ HOLDERS_STREAM);
        let hashed = !facts.block_hashes.is_empty();
        // Read where it speaks for a row of the list: under a hash index, or under a tree index for
        // a timed reader on token blocks (text is named nobody and writes nothing).
        let record = self.record.as_deref().filter(|_| {
            self.named_by_record()
                && hashed
                && (self.boundaries.is_some() || facts.hash_kind == HashKind::Token)
                && self.recorded(facts.hash_kind, self.reader, None)
        });
        let mut read = None;
        // The record that names after the index; none for a reader of sent
        // prefixes alone, which it names first.
        let mut behind = record;
        if self.reader.alone() {
            behind = None;
            read = record.map(|record| {
                self.name_recorded(
                    record, facts, places, keys, deepest, waiting, holders, &mut draw,
                )
            });
        }
        // The record's holders named ahead of the index's.
        let first = holders.len();
        let room = cap.saturating_sub(first);
        // An engine's events are token blocks: a request hashed by windows
        // of its text asks the record alone.
        let tokens = hashed && facts.hash_kind == HashKind::Token;
        let index = self.index.as_deref();
        if let Some(index) = index.filter(|_| tokens && room > 0 && self.lookup) {
            index.deepest_into(
                facts.block_hashes,
                facts.block_size,
                self.mask(places, within),
                room,
                &mut |under| below(&mut draw, under),
                kept,
            );
            // A number handed on since the table read it holds its new
            // worker's blocks: such a lookup names nobody.
            if !self.numbered() {
                kept.clear();
            }
            for &(number, blocks) in kept.iter() {
                let row = self.row_of.get(number as usize).copied().unwrap_or(NONE);
                if row != NONE {
                    holders.push(AffinityHolder {
                        row,
                        overlap_blocks: blocks,
                        predicted_blocks: 0,
                    });
                }
            }
        }
        if let Some(record) = behind {
            let indexed = holders.len();
            read = Some(self.name_recorded(
                record, facts, places, keys, deepest, waiting, holders, &mut draw,
            ));
            // A timed record can name a worker the index named too: merge
            // them into one holder with both counts.
            if indexed != 0 && indexed != holders.len() && self.reader.timed() {
                holders.sort_unstable_by_key(|holder| holder.row);
                one_holder_a_row(holders);
            }
        }
        holders.sort_unstable_by_key(|holder| holder.row);
        // A reader of sent prefixes alone: the index may name a worker the
        // record named. Merge them, as a column's entry does, since a read
        // of the rows takes a row's first entry.
        if first != 0 && first != holders.len() {
            one_holder_a_row(holders);
        }
        self.name_warming(facts, places, warming, picked, live);
        read
    }

    /// Holds a full naming to the pass's own test (`kept`, `Engine::keeps_for`): where `kept` keeps
    /// none of its holders, the index alone is read again by a draw of its own, within the mask
    /// less those holders, for [`MORE_CAPS`] caps at most, deepest first, and those that pass stay
    /// ([`stand_kept`]). If none passes, or the naming asked no index, the first naming stays.
    /// `tested`: a draw's filters refused each holder already, so the first test is asked of none.
    #[cold]
    #[inline(never)]
    fn name_kept(
        &self,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
        kept: &impl Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
        tested: bool,
    ) {
        let tokens = !facts.block_hashes.is_empty() && facts.hash_kind == HashKind::Token;
        let Some(index) = self.index.as_deref().filter(|_| tokens && self.lookup) else {
            return;
        };
        let Buffers {
            holders,
            kept: read,
            first,
            passing,
            ..
        } = buffers;
        if kept(facts, untested(holders, tested), false) != Some(None) {
            return;
        }
        first.clear();
        first.extend_from_slice(holders);
        // The request's mask, by [`Self::mask`]'s rule, written here.
        passing.clear();
        match places {
            None => passing.extend_from_slice(&self.within),
            Some(places) => {
                passing.resize(self.within.len(), 0);
                for &row in places {
                    let number = self.numbers.get(row as usize).copied().unwrap_or(NONE);
                    if number != NONE && is_set(&self.within, number as usize) {
                        set(passing, number as usize);
                    }
                }
            }
        }
        // None of the first naming passes: take each out of the mask.
        for holder in holders.iter() {
            let number = self.numbers.get(holder.row as usize);
            let number = number.copied().unwrap_or(NONE);
            if number != NONE {
                unset(passing, number as usize);
            }
        }
        let seed = facts.seed ^ SECOND_READ_STREAM;
        let mut draw = Draw::new(seed);
        index.deepest_into(
            facts.block_hashes,
            facts.block_size,
            passing,
            self.cap.saturating_mul(MORE_CAPS),
            &mut |under| below(&mut draw, under),
            read,
        );
        // As in the naming: a number handed on names nobody.
        if !self.numbered() {
            read.clear();
        }
        // Deepest first; one depth's holders in the draw's order.
        read.sort_unstable_by_key(|&(number, depth)| {
            (std::cmp::Reverse(depth), drawn(seed, number))
        });
        holders.clear();
        for &(number, blocks) in read.iter() {
            let row = self.row_of.get(number as usize).copied().unwrap_or(NONE);
            if row != NONE {
                holders.push(AffinityHolder {
                    row,
                    overlap_blocks: blocks,
                    predicted_blocks: 0,
                });
            }
        }
        stand_kept(holders, first, self.cap, facts, kept);
    }

    /// The depths, in blocks, that a hash index keys the request at: the
    /// whole blocks under each view boundary ([`Self::blocks_of`]),
    /// ascending. Boundaries ending in one block are one depth; one under a
    /// block is none.
    fn depths<'a>(
        &'a self,
        boundaries: &'a [u32],
        facts: &'a RequestFacts<'_>,
    ) -> impl Iterator<Item = usize> + 'a {
        let mut last = 0;
        boundaries.iter().filter_map(move |&boundary| {
            let depth = self.blocks_of(boundary as usize, facts) as usize;
            (depth != last).then(|| {
                last = depth;
                depth
            })
        })
    }

    /// Whether a request of token ids holds no whole block: it carries one
    /// hash, of a part block, and its host counted fewer ids than a block,
    /// by the size that hashed the prompt ([`RequestFacts::block_size_or`]),
    /// not the host index's. A request whose host states no count, or that
    /// carries a second hash, is read as holding a block.
    fn under_one_block(&self, facts: &RequestFacts<'_>) -> bool {
        // The hash count first: a request with two hashes pays one test.
        facts.block_hashes.len() < 2
            && facts.hash_kind == HashKind::Token
            && facts.prompt_tokens != 0
            && facts.prompt_tokens < facts.block_size_or(self.block)
    }

    /// The request's keys of the record into `keys`, one a block ([`PrefixPredictor::fold_into`]):
    /// none for a request of token ids under one whole block ([`Self::under_one_block`]), as the
    /// classic policy stores nothing of such a prompt. Under a hash index, one key a boundary under
    /// which the request carries a hash for every block ([`Self::depths`]), and none for text. A
    /// request with no key is named nobody and takes no placement.
    fn fold_keys(&self, keys: &mut Vec<u64>, facts: &RequestFacts<'_>) {
        if self.under_one_block(facts) {
            return keys.clear();
        }
        let hashes = facts.block_hashes;
        let Some(boundaries) = self.boundaries.as_deref() else {
            return PrefixPredictor::fold_into(keys, facts.namespace_seed, hashes);
        };
        // No key lies past the deepest boundary.
        let deepest = match facts.hash_kind {
            HashKind::Token => self.depths(boundaries, facts).last().unwrap_or(0),
            HashKind::Text => 0,
        };
        let within = hashes.len().min(deepest);
        PrefixPredictor::fold_into(keys, facts.namespace_seed, &hashes[..within]);
        let mut kept = 0;
        for depth in self.depths(boundaries, facts) {
            if depth > keys.len() {
                break;
            }
            keys[kept] = keys[depth - 1];
            kept += 1;
        }
        keys.truncate(kept);
    }

    /// The request's first `held` keys ([`Self::fold_keys`]) in blocks of
    /// it: their count, and under a hash index the depth the last of them
    /// was folded at ([`Self::depths`]).
    fn depth_of(&self, held: u32, facts: &RequestFacts<'_>) -> u32 {
        let Some(boundaries) = self.boundaries.as_deref() else {
            return held;
        };
        let last = (held as usize).checked_sub(1);
        let depth = last.and_then(|last| self.depths(boundaries, facts).nth(last));
        depth.map_or(0, count)
    }

    /// Reads the record: the deepest key a worker it speaks for to `reader` was sent, as a count of
    /// keys, with the workers sent it into `deepest` and the request's keys into `keys`; the read
    /// lock is held for this read only, and not at all with no key. Timed ([`Self::timed`]), a
    /// deepest block stamped past the time speaks only for the workers [`Self::recorded`] names to
    /// a reader of cache events; with none the record names nobody and no depth, nor a shallower.
    fn read_record(
        &self,
        record: &PrefixRecord,
        facts: &RequestFacts<'_>,
        reader: Reader,
        keys: &mut Vec<u64>,
        deepest: &mut Vec<WorkerId>,
    ) -> (u32, RecordRead) {
        self.fold_keys(keys, facts);
        let tick = tick_of(facts.now_micros);
        deepest.clear();
        if keys.is_empty() {
            let read = RecordRead {
                tick,
                blocks: 0,
                depth: 0,
                whole: true,
                fresh: false,
                left: record.left.load(Ordering::Acquire),
                waits: false,
                reader,
            };
            return (0, read);
        }
        // Asked once, not per holder.
        let every = Self::every_worker(facts.hash_kind, reader);
        let usable = |id: WorkerId| {
            self.row_by_id(id).is_some_and(|row| {
                // Not `debug_assert_eq!`: the closure would still capture its
                // operands in a release build.
                #[cfg(debug_assertions)]
                assert_eq!(
                    every || self.past_index(row),
                    self.recorded(facts.hash_kind, reader, Some(row)),
                    "the read's two parts are the rule"
                );
                every || self.past_index(row)
            })
        };
        let predictor = record.predictor.read();
        let found = predictor.deepest_among(keys, &usable);
        deepest.extend(found.holders());
        let (mut blocks, mut fresh) = (found.blocks(), found.fresh(tick));
        if Self::timed(facts.hash_kind, reader) {
            let at = stamp_of(facts.now_micros);
            if !found.stamped_within(at, reader.0) {
                let events = Reader::EVENTS;
                deepest.retain(|&id| self.spoken_row(id, facts.hash_kind, events).is_some());
                if deepest.is_empty() {
                    blocks = 0;
                }
            }
            // A repeat writes nothing and moves no stamp, so under a time
            // the end is fresh only if also stamped at this instant.
            fresh = fresh && found.stamped_within(at, 0);
        }
        let read = RecordRead {
            tick,
            blocks,
            depth: self.depth_of(blocks, facts),
            whole: blocks as usize == keys.len(),
            fresh,
            // Acquire against the leaves' Release: a raise read here was
            // made behind the holder's own, which a hand-on's compare reads.
            left: record.left.load(Ordering::Acquire),
            waits: false,
            reader,
        };
        (blocks, read)
    }

    /// Reads the record by `reader` ([`Self::read_record`]) and the calling
    /// thread's kept writes (`waiting`), each as the record will hold it: a
    /// thread reads what it wrote.
    fn read_written(
        &self,
        record: &PrefixRecord,
        facts: &RequestFacts<'_>,
        reader: Reader,
        (keys, deepest): (&mut Vec<u64>, &mut Vec<WorkerId>),
        waiting: &Waiting,
    ) -> (u32, RecordRead) {
        let (_, mut read) = self.read_record(record, facts, reader, keys, deepest);
        // Asked once, not per write.
        let timed = Self::timed(facts.hash_kind, reader);
        for write in waiting.standing(record, read.left) {
            // A kept write speaks as the record will hold it: under an
            // accounting time by its own stamp, the instant of its pick.
            let behind = timed && !write.stamped_within(stamp_of(facts.now_micros), reader.0);
            let word = if behind { Reader::EVENTS } else { reader };
            let spoken = self.spoken_row(write.target, facts.hash_kind, word);
            if spoken.is_none() {
                continue;
            }
            let blocks = shared(&write.keys, keys) as u32;
            // A waiting write counts where deeper than the record, or as deep
            // as an earlier waiting write: at the record's own depth only its
            // holders count, so a pick's write starts from what it holds.
            if blocks < read.blocks || (blocks == read.blocks && !read.waits) {
                continue;
            }
            if blocks > read.blocks {
                deepest.clear();
                read = RecordRead {
                    blocks,
                    depth: self.depth_of(blocks, facts),
                    whole: blocks as usize == keys.len(),
                    fresh: false,
                    waits: true,
                    ..read
                };
            }
            if !deepest.contains(&write.target) {
                deepest.push(write.target);
            }
        }
        (read.depth, read)
    }

    /// The record's holders of the request in the room the cap leaves after those already named:
    /// the workers sent the deepest block a worker it speaks for was sent, a draw where they
    /// overfill the room. That block is the whole list's, as a tree's walk finds it: a request held
    /// to `places` is named its workers among them, and no worker sent a shorter one.
    #[expect(
        clippy::too_many_arguments,
        reason = "the record, the request and its places, the read's two buffers and the thread's kept writes, and the naming's list and draw"
    )]
    fn name_recorded(
        &self,
        record: &PrefixRecord,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        keys: &mut Vec<u64>,
        deepest: &mut Vec<WorkerId>,
        waiting: &Waiting,
        holders: &mut Vec<AffinityHolder>,
        draw: &mut Draw,
    ) -> RecordRead {
        // A single decision reads by its table's reader.
        let reader = self.reader;
        let (blocks, read) = self.read_written(record, facts, reader, (keys, deepest), waiting);
        let base = holders.len();
        let room = self.cap.saturating_sub(base);
        if room == 0 {
            return read;
        }
        let mut seen = 0usize;
        for &id in deepest.iter() {
            // The read kept only workers the record speaks for: each has a
            // row by this reader.
            let spoken = self.spoken_row(id, facts.hash_kind, reader);
            let Some(row) = spoken.filter(|&row| among(places, row)) else {
                continue;
            };
            let holder = AffinityHolder {
                row,
                overlap_blocks: 0,
                predicted_blocks: blocks,
            };
            seen += 1;
            if seen <= room {
                holders.push(holder);
            } else {
                // Past the room each worker is equally likely to be kept.
                let drawn = below(draw, count(seen)) as usize;
                if drawn < room {
                    holders[base + drawn] = holder;
                }
            }
        }
        read
    }

    /// The list's warming rows at the request's instant, into `warming`,
    /// for a request hashed by its text too: the warm-up stage skips it, but
    /// a picker that joins named rows to its draw still compares them by the
    /// profile's other stages. Inlined: a list with none costs a test.
    #[inline(always)]
    fn name_warming(
        &self,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        warming: &mut Vec<u32>,
        picked: &mut Vec<u32>,
        live: &mut Vec<(u32, u64)>,
    ) {
        let now = facts.now_micros;
        // None before the ruling; each row until its end.
        if self.warming.is_empty() || now < self.ruled.from {
            return;
        }
        let mut rows: &[(u32, u64)] = &self.warming;
        if now >= self.first_end || places.is_some() {
            // A request held to places is named the rows among them, before
            // the cap cuts.
            live.clear();
            let live_among = |&&(row, until): &&(u32, u64)| now < until && among(places, row);
            live.extend(rows.iter().filter(live_among).copied());
            rows = live;
        }
        if rows.len() <= self.cap {
            warming.extend(rows.iter().map(|&(row, _)| row));
            return;
        }
        // Past the cap, draw a cap of positions: each equally likely, none
        // twice.
        let mut draw = Draw::new(facts.seed ^ WARMING_STREAM);
        let (all, cap) = (count(rows.len()), count(self.cap));
        picked.clear();
        for last in all - cap..all {
            let at = below(&mut draw, last + 1);
            let taken = picked.contains(&at);
            picked.push(if taken { last } else { at });
        }
        let drawn = picked.iter().filter_map(|&at| rows.get(at as usize));
        warming.extend(drawn.map(|&(row, _)| row));
        warming.sort_unstable();
    }

    /// Fills `column` from a lent token tree's match (a pair's side's, [`walk_side`], or a
    /// whole-column decision's, [`Self::decide_by_column_in_tree`]): each entry is the table's, and
    /// the list's workers among `sent` also hold its first `blocks` blocks. Nothing is capped or
    /// drawn; the index and the record are not asked.
    fn fill_sent(
        &self,
        sent: &[TenantId],
        blocks: u32,
        workers: &[Arc<dyn Worker>],
        facts: &RequestFacts<'_>,
        column: &mut Column,
    ) {
        let later = millis(facts.now_micros.saturating_sub(self.read_at));
        column.stand(self.serial, &self.column, workers.len(), later);
        // A match under one block, or of nothing past the marker, names
        // nobody.
        if blocks == 0 {
            return;
        }
        for address in sent {
            self.by_address.rows_at(workers, address, |row| {
                if let Some(entry) = column.write(row) {
                    entry.predicted_blocks = blocks;
                }
            });
        }
    }

    /// The token tree a pair's side over the place can be decided inside:
    /// the side's profile reads sent prefixes under a tree index
    /// ([`Self::side_lent`]), the model's index holds no block, and the host
    /// lends a token tree. Otherwise the side reads the index and record.
    fn side_tree(&self) -> Option<&TokenTree> {
        if !self.side_lent || self.holds {
            return None;
        }
        self.sent[sent_slot(HashKind::Token)].as_deref()
    }

    /// The table and its tree, where a pair's side is decided inside that
    /// tree: the place has one ([`Self::side_tree`]) and the request names
    /// its entry at that tree's page (`entry`). Asked only for a request
    /// hashed by token blocks ([`PoolAffinity::sides_may_walk`]).
    fn side_walks<'p>(
        &self,
        entry: &mut Entry<'p, impl FnOnce(usize) -> Option<TokenKey<'p>>>,
    ) -> Option<(&Self, &TokenTree)> {
        let sent = self.side_tree()?;
        entry.names(sent.page_size()).then_some((self, sent))
    }

    /// The token tree a decision handed its column whole can be decided
    /// inside ([`Self::decide_by_column_in_tree`]): as [`Self::side_tree`],
    /// with [`Self::column_lent`] for [`Self::side_lent`].
    fn column_tree(&self) -> Option<&TokenTree> {
        if !self.column_lent || self.holds {
            return None;
        }
        self.sent[sent_slot(HashKind::Token)].as_deref()
    }

    /// The column's token tree ([`Self::column_tree`]) and the request's
    /// entry at its page; none where the host names no entry there. Out of
    /// line, as is [`Self::decide_by_column_in_tree`]: a request that
    /// carries its list of hashes runs neither.
    #[inline(never)]
    fn column_key<'p>(
        &self,
        token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    ) -> Option<(&TokenTree, TokenKey<'p>)> {
        let sent = self.column_tree()?;
        Some((sent, token_key(sent.page_size())?))
    }

    /// Fills `column` with one entry for each of `rows` workers in list order: the table's entry
    /// aged to the request's instant ([`Column::stand`]), and over it what the request's holders
    /// hold, uncapped and undrawn: the index's holders on token blocks, and the record's for the
    /// rows it speaks for to `reader` ([`Self::recorded`]), an entry then holding both counts.
    /// Returns the record's read, if made.
    fn fill(
        &self,
        facts: &RequestFacts<'_>,
        reader: Reader,
        buffers: &mut Buffers,
        column: &mut Column,
        rows: usize,
    ) -> Option<PrefixRead> {
        let Buffers {
            kept,
            keys,
            deepest,
            waiting,
            ..
        } = buffers;
        let later = millis(facts.now_micros.saturating_sub(self.read_at));
        // The thread's copy is kept from its last decision on this table, so the list is copied
        // once a thread while the table is current, not once a decision.
        column.stand(self.serial, &self.column, rows, later);
        if facts.block_hashes.is_empty() {
            return None;
        }
        let tokens = facts.hash_kind == HashKind::Token;
        let index = self.index.as_deref();
        if let Some(index) = index.filter(|_| tokens && self.heard_any) {
            // Every holder fits: the lookup cuts nothing and draws nothing.
            index.deepest_into(
                facts.block_hashes,
                facts.block_size,
                &self.within,
                self.column.len(),
                &mut |_| 0,
                kept,
            );
            // As in the naming: a number handed on names nobody.
            if !self.numbered() {
                kept.clear();
            }
            for &(number, blocks) in kept.iter() {
                let row = self.row_of.get(number as usize).copied().unwrap_or(NONE);
                if let Some(entry) = column.write(row) {
                    entry.overlap_blocks = blocks;
                }
            }
        }
        // The record is read where it speaks for a row of the list.
        let speaks = self.recorded(facts.hash_kind, reader, None);
        let record = self.record.as_deref().filter(|_| speaks)?;
        let (blocks, read) = self.read_written(record, facts, reader, (keys, deepest), waiting);
        for &id in deepest.iter() {
            let Some(row) = self.spoken_row(id, facts.hash_kind, reader) else {
                continue;
            };
            if let Some(entry) = column.write(row) {
                entry.predicted_blocks = blocks;
            }
        }
        Some(PrefixRead { read })
    }
}

/// Whether the bit of `at` is set. A place past the mask's end is not.
fn is_set(mask: &[u64], at: usize) -> bool {
    mask.get(at / 64)
        .is_some_and(|word| word & (1 << (at % 64)) != 0)
}

/// Clears the bit of `at`. A place past the mask's end has none.
fn unset(mask: &mut [u64], at: usize) {
    if let Some(word) = mask.get_mut(at / 64) {
        *word &= !(1 << (at % 64));
    }
}

/// Whether `row` is among the places a request is held to, which ascend:
/// every row is, for a request that states none.
fn among(places: Option<&[u32]>, row: u32) -> bool {
    places.is_none_or(|places| places.binary_search(&row).is_ok())
}

/// The holders a naming's first test is asked of ([`Table::name_kept`],
/// [`Table::sent_kept`]): none where a draw's own filters already refused
/// each (`tested`), and the test then only says whether it answers.
fn untested(holders: &[AffinityHolder], tested: bool) -> &[AffinityHolder] {
    if tested {
        &[]
    } else {
        holders
    }
}

/// What a naming's second read keeps ([`Table::name_kept`],
/// [`Table::sent_kept`]): the holders the pass keeps, in `holders`' order,
/// `cap` at most, then sorted by row. Where it keeps none, `first` stays.
/// `kept` is asked from just past each holder it kept, so none is asked
/// twice, and not past the cap's last.
fn stand_kept(
    holders: &mut Vec<AffinityHolder>,
    first: &[AffinityHolder],
    cap: usize,
    facts: &RequestFacts<'_>,
    kept: &impl Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
) {
    let (mut stand, mut from) = (0, 0);
    while stand < cap {
        let rest = holders.get(from..).filter(|rest| !rest.is_empty());
        let Some(at) = rest.and_then(|rest| kept(facts, rest, false).flatten()) else {
            break;
        };
        holders.swap(stand, from + at);
        stand += 1;
        from += at + 1;
    }
    holders.truncate(stand);
    if holders.is_empty() {
        holders.extend_from_slice(first);
    } else {
        holders.sort_unstable_by_key(|holder| holder.row);
    }
}

/// A thread's copy of a table's column, which a decision reads
/// ([`Table::fill`]), kept from one decision to the next. A decision that
/// takes the same table puts back the rows the last request's holders were
/// written into and moves every age on by the time since; one that takes
/// another table, a list of another length or an earlier instant copies
/// the column whole. Either way it reads what a copy made at its own instant
/// holds: a row put back is the table's entry at the copy's age, and an age
/// moved twice has moved by the sum, saturating as one add does.
#[derive(Debug, Default)]
pub(super) struct Column {
    /// One entry a row of the list the last fill was asked for.
    entries: Vec<AffinityFacts>,
    /// The table the entries stand for ([`Table::serial`]): zero for none.
    of: u64,
    /// How many leading `entries` are the table's; the rows after them hold
    /// nothing (a list longer than the table's column).
    read: usize,
    /// The milliseconds past the table's read the entries' ages are at.
    later: u32,
    /// The rows the last fill wrote what its request's holders hold into.
    wrote: Vec<u32>,
    /// Whether the thread's last decision read the column: a side whose
    /// phase reads no affinity shows no row ([`Self::rest`]).
    shown: bool,
}

impl Column {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            of: 0,
            read: 0,
            later: 0,
            wrote: Vec::new(),
            shown: false,
        }
    }

    /// The rows the thread's last decision read here: none where its side
    /// read no affinity.
    pub(super) fn rows(&self) -> &[AffinityFacts] {
        if self.shown {
            &self.entries
        } else {
            &[]
        }
    }

    /// Shows no row to a decision whose side reads no affinity; the copy is
    /// kept.
    pub(super) fn rest(&mut self) {
        self.shown = false;
    }

    /// Brings the entries to `table`, the column of the table numbered
    /// `serial`, for a list of `rows` workers, each age `later` ms past the
    /// table's read, with nothing of a request written. A row past the
    /// table's column holds nothing, just admitted; an entry past the list
    /// is dropped.
    // Inlined at both callers: a call slowed a pair whose sides read the
    // record.
    #[inline(always)]
    fn stand(&mut self, serial: u64, table: &[AffinityFacts], rows: usize, later: u32) {
        self.shown = true;
        let stands = self.of == serial && self.entries.len() == rows && self.later <= later;
        if stands {
            // Put back the rows the last request's holders were written
            // into: the table's entry at the copy's age.
            let aged = self.later;
            for &row in &self.wrote {
                let at = row as usize;
                if let (Some(entry), Some(read)) = (self.entries.get_mut(at), table.get(at)) {
                    *entry = AffinityFacts {
                        admitted_age_ms: read.admitted_age_ms.saturating_add(aged),
                        ..*read
                    };
                }
            }
            Self::age(&mut self.entries[..self.read], later - aged);
        } else {
            self.entries.clear();
            self.entries.extend_from_slice(table);
            Self::age(&mut self.entries, later);
            self.entries.resize(rows, AffinityFacts::default());
            self.of = serial;
            self.read = table.len().min(rows);
        }
        self.later = later;
        self.wrote.clear();
    }

    /// Moves every age of `entries` on by `by` milliseconds, saturating.
    fn age(entries: &mut [AffinityFacts], by: u32) {
        if by > 0 {
            for entry in entries {
                entry.admitted_age_ms = entry.admitted_age_ms.saturating_add(by);
            }
        }
    }

    /// The entry of `row` for a write of what a request's holder holds,
    /// noted so that the thread's next decision puts the row back; none
    /// for a row the table's column does not hold or the list has lost.
    fn write(&mut self, row: u32) -> Option<&mut AffinityFacts> {
        let entry = self.entries[..self.read].get_mut(row as usize)?;
        self.wrote.push(row);
        Some(entry)
    }
}

/// A naming's buffers, the calling thread's own across decisions.
#[derive(Default)]
struct Buffers {
    /// The rows that hold a leading part of the request, ascending by row.
    holders: Vec<AffinityHolder>,
    /// The warming rows the decision reads, ascending.
    warming: Vec<u32>,
    /// The index's answer: a number and its depth.
    kept: Vec<(u32, u32)>,
    /// One key a block of the request, for the record.
    keys: Vec<u64>,
    /// The workers sent the record's deepest block of the request.
    deepest: Vec<WorkerId>,
    picked: Vec<u32>,
    live: Vec<(u32, u64)>,
    /// The mask of a request held to places, for the index's lookup.
    within: Vec<u64>,
    /// The holders a naming first named, kept while it reads once more.
    first: Vec<AffinityHolder>,
    /// The mask a naming's second read is kept within: the request's own,
    /// less the holders its pass refused.
    passing: Vec<u64>,
    /// Bitset of rows from a tree's first draw that its pass refused, which
    /// the second draw skips in O(1).
    refused: Vec<u64>,
    /// The column a single decision is handed where its profile is named
    /// no row.
    column: Column,
    waiting: Waiting,
}

impl Buffers {
    const fn new() -> Self {
        Self {
            holders: Vec::new(),
            warming: Vec::new(),
            kept: Vec::new(),
            keys: Vec::new(),
            deepest: Vec::new(),
            picked: Vec::new(),
            live: Vec::new(),
            within: Vec::new(),
            first: Vec::new(),
            passing: Vec::new(),
            refused: Vec::new(),
            column: Column::new(),
            waiting: Waiting::new(),
        }
    }
}

/// A write of a record that met a held lock, kept by its thread.
struct WaitingWrite {
    record: Arc<PrefixRecord>,
    /// The request's keys, and how many of its leading blocks stand in the
    /// record.
    keys: Vec<u64>,
    done: usize,
    target: WorkerId,
    left: u64,
    /// Its pick's stamp after a timed read, used whenever the write is made so a placement that
    /// waited never reads newer than its pick (a block stamped later keeps that stamp, [`Kept`]).
    stamp: Option<u32>,
}

impl WaitingWrite {
    /// Whether the write's pick lies within `within` milliseconds before
    /// `now`, by its stamp; a write with none lies within no time.
    fn stamped_within(&self, now: u32, within: u32) -> bool {
        self.stamp
            .is_some_and(|stamp| now.wrapping_sub(stamp) <= within)
    }

    /// The write ends unwritten and is counted as left out, unless a leave
    /// since its naming stopped it: it would have written nothing
    /// ([`PrefixRecord::write`]).
    fn leave_out(&self) {
        if self.record.left.load(Ordering::Relaxed) == self.left {
            self.record.left_out.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The calling thread's writes of a record that met a held lock ([`PrefixRecord::write`]), so no
/// decision waits for that lock. A kept write goes on only at its thread's next record write,
/// unless that one is kept too ([`write_behind`]), or its next repeat ([`PrefixRecord::repeats`]).
/// Until written, only the thread's own reads see it, beside the record ([`Table::read_written`]),
/// so a conversation's next turn on the thread can hold the previous turn's worker. The newest
/// [`Self::MOST`] are kept; one pushed out, or still kept when the thread's buffers go, is counted
/// left out ([`Affinity::left_out`]), unless a leave had stopped it.
#[derive(Default)]
struct Waiting {
    writes: Vec<WaitingWrite>,
    /// The key buffers of the writes that ended, for the next that wait: a
    /// kept write allocates nothing once they have grown.
    spare: Vec<Vec<u64>>,
}

impl Waiting {
    /// The most writes a thread keeps.
    const MOST: usize = 8;

    const fn new() -> Self {
        Self {
            writes: Vec::new(),
            spare: Vec::new(),
        }
    }

    /// The kept writes for `record` at its leave number `left`, oldest
    /// first. A write a later leave stopped names nobody and is skipped, as
    /// is one for another record.
    #[inline]
    fn standing<'w>(
        &'w self,
        record: &'w PrefixRecord,
        left: u64,
    ) -> impl Iterator<Item = &'w WaitingWrite> {
        self.writes
            .iter()
            .filter(move |write| std::ptr::eq(&*write.record, record) && write.left == left)
    }

    /// Takes out the write waiting for `target` with a leading part of `keys`, which the request's
    /// own write continues, and returns its blocks written; one named before a later leave (`left`)
    /// hands on none, as the worker may be new. Where the counts differ and the kept write's is
    /// still its record's, the request's naming is the older and its write stops at the record, so
    /// the kept write stays for its own turn ([`Self::write_on`]).
    #[inline(always)]
    fn take_leading(
        &mut self,
        record: &PrefixRecord,
        keys: &[u64],
        target: WorkerId,
        left: u64,
    ) -> Option<usize> {
        let found = self.writes.iter().enumerate().find(|(_, write)| {
            // A key folds every block up to its own: the last one says all.
            let last = write.keys.last();
            let leads = last.is_some_and(|key| keys.get(write.keys.len() - 1) == Some(key));
            leads && write.target == target && std::ptr::eq(&*write.record, record)
        });
        let (at, kept) = found?;
        if kept.left != left && kept.left == record.left.load(Ordering::Relaxed) {
            return None;
        }
        let write = self.writes.remove(at);
        self.spare.push(write.keys);
        (write.left == left).then_some(write.done)
    }

    /// Keeps the write of `keys` for `target`, `done` leading blocks written.
    /// The buffer goes with the write and `keys` takes a spare one. Where the
    /// thread keeps the most, the oldest is dropped and left out
    /// ([`WaitingWrite::leave_out`]).
    fn keep(
        &mut self,
        record: &Arc<PrefixRecord>,
        keys: &mut Vec<u64>,
        done: usize,
        target: WorkerId,
        read: RecordRead,
        stamp: Option<u32>,
    ) {
        if self.writes.len() >= Self::MOST {
            let oldest = self.writes.remove(0);
            oldest.leave_out();
            self.spare.push(oldest.keys);
        }
        let mut kept = self.spare.pop().unwrap_or_default();
        mem::swap(keys, &mut kept);
        self.writes.push(WaitingWrite {
            record: Arc::clone(record),
            keys: kept,
            done,
            target,
            left: read.left,
            stamp,
        });
    }

    /// Writes on, oldest first, until a write that is not stale meets a held lock; a stale one ends
    /// at its turn. A waited write is a use at `tick`, the writing pick's, so it sets no block's
    /// last use back; a pick named ahead of the write may hold the older tick (a pair's, where a
    /// stage asked for the write's decision inside the pair's own).
    fn write_on(&mut self, tick: u16) {
        while let Some(write) = self.writes.first_mut() {
            let (record, keys) = (&write.record, &write.keys);
            let (from, target, left) = (write.done, write.target, write.left);
            // The write states the stamp of its own pick, where it has
            // one: it moves no stamp back that another write left since.
            let done = match write.stamp {
                Some(stamp) => record.write(keys, from, target, tick, left, Kept(stamp)),
                None => record.write(keys, from, target, tick, left, ()),
            };
            if let Some(done) = done {
                write.done = done;
                return;
            }
            let write = self.writes.remove(0);
            self.spare.push(write.keys);
        }
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        for write in &self.writes {
            write.leave_out();
        }
    }
}

/// Makes one holder of the entries a row holds, with the larger of each
/// count. `holders` stands ascending by row.
#[inline(always)]
fn one_holder_a_row(holders: &mut Vec<AffinityHolder>) {
    holders.dedup_by(|next, named| {
        let same = next.row == named.row;
        if same {
            named.overlap_blocks = named.overlap_blocks.max(next.overlap_blocks);
            named.predicted_blocks = named.predicted_blocks.max(next.predicted_blocks);
        }
        same
    });
}

/// How many leading blocks two requests share, by their keys. A key folds
/// every block up to its own, so the keys part once.
fn shared(one: &[u64], other: &[u64]) -> usize {
    let (mut low, mut high) = (0, one.len().min(other.len()));
    while low < high {
        let middle = low + (high - low) / 2;
        if one.get(middle) == other.get(middle) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low
}

/// The record's write after a pick of `target` that `read` named: the request of the thread's keys,
/// on from the blocks the target holds, then the thread's kept writes ([`Waiting`]). `held`: the
/// naming found the target among the workers sent the deepest block. A request that meets the lock
/// held is kept, with what waits behind it; a stale one ends there and what waits is written on.
// `read` by reference here, in both callers and in `PrefixRecord::repeats`:
// by value, callers rebuilt its 32 bytes on the stack at every call.
fn write_behind<S: Stamp>(
    record: &Arc<PrefixRecord>,
    buffers: &mut Buffers,
    read: &RecordRead,
    held: bool,
    target: WorkerId,
    stamp: S,
) {
    let Buffers { keys, waiting, .. } = buffers;
    // The target holds the naming's depth if the naming found it in the
    // record, and what a waiting write of the request's leading part wrote.
    let waited = waiting.take_leading(record, keys, target, read.left);
    let named = if held && !read.waits {
        read.blocks as usize
    } else {
        0
    };
    let known = named.max(waited.unwrap_or(0));
    let done = record.write(keys, known, target, read.tick, read.left, stamp);
    // A request the target holds whole has its last use to move and no
    // block to add: left undone, it leaves nothing out.
    if let Some(done) = done.filter(|&done| done < keys.len()) {
        waiting.keep(record, keys, done, target, *read, stamp.stated());
    } else {
        waiting.write_on(read.tick);
    }
}

/// The record's part after a pick of `target` that `read` named and the
/// record speaks for: a repeat writes on the thread's kept writes, any other
/// pick is written ([`write_behind`]). Inlined: one caller states a stamp.
#[inline(always)]
fn write_picked<S: Stamp>(
    record: &Arc<PrefixRecord>,
    buffers: &mut Buffers,
    read: &RecordRead,
    held: bool,
    target: WorkerId,
    stamp: S,
) {
    if record.repeats(read, held) {
        buffers.waiting.write_on(read.tick);
    } else {
        write_behind(record, buffers, read, held, target, stamp);
    }
}

/// Runs `with` over the calling thread's buffers.
fn with_buffers<T>(with: impl FnOnce(&mut Buffers) -> T) -> T {
    // Only the pointer leaves the key's call: a decision's answer through
    // that call would be copied on its way out.
    let buffers = BUFFERS.with(Rc::clone);
    let Ok(mut buffers) = buffers.try_borrow_mut() else {
        // A decision asked for from inside this one, on this thread, takes
        // buffers of its own.
        return with(&mut Buffers::new());
    };
    with(&mut buffers)
}

thread_local! {
    /// The calling thread's buffers: a naming allocates nothing once they
    /// have grown to a request's blocks and the profile's cap.
    static BUFFERS: Rc<RefCell<Buffers>> = Rc::new(RefCell::new(Buffers::new()));
}

/// The list one decision is made over and the place it is decided for.
#[derive(Clone, Copy)]
struct Asked<'a> {
    affinity: &'a Affinity,
    spec: &'a AppliedSpec,
    workers: &'a [Arc<dyn Worker>],
    ids: &'a [WorkerId],
    /// The model as the request names it, and the phase the list is decided
    /// at: a pair's request carries one phase for its two lists.
    model: &'a str,
    phase: Phase,
    /// The decision's instant.
    now: u64,
}

/// One single decision of a profile whose stages read affinity: names the request's rows from the
/// host's data, hands them to `decide` in [`RequestFacts::named`], calls it once and returns its
/// answer; `decide` keeps nothing of the rows. `workers` is the list, `pool` what is kept beside it
/// and `ids` the workers' ids by place. `token_key` and `text_key` name the request's entry in a
/// lent token or string tree, `token_key` also in a lent placement map at a page of one token; each
/// is called at most once. `sends_to` says whether the caller sends to a target of the pick, asked
/// best first only where a tree, a map or the record keeps where the request went.
///
/// A profile that reads affinity but is named no row is handed its list's column in
/// [`RequestFacts::affinity`]. Passed straight to `decide`: a request whose host filled a column or
/// named rows, and every request of a phase no binding of which reads affinity.
///
/// # Invariants
/// - A pick states what its first target holds (`state`), where its own profile reads affinity.
/// - No holder is tested here: a lent map's head whose holders `decide` drops is not passed over.
/// - Under a binding that matches by a request fact, a request whose deciding profile reads no
///   holder is decided with no holder named, and nothing is kept of where its prompt went.
/// - So is every request under a binding whose canary alone reads holders: this caller asks no
///   canary. The engine's own single decision makes both choices ahead and enters past this test.
#[expect(
    clippy::too_many_arguments,
    reason = "the list, what is kept beside it, the request's facts, its entry in each tree and the target its caller takes, and the decision"
)]
pub fn decide<'p>(
    affinity: &Affinity,
    pool: &PoolAffinity,
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    ids: &[WorkerId],
    facts: &mut RequestFacts<'_>,
    places: Option<&[u32]>,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    text_key: impl FnOnce() -> Option<TextKey<'p>>,
    sends_to: impl Fn(&Target) -> bool,
    mut decide: impl FnMut(&mut RequestFacts<'_>) -> Decision,
) -> Decision {
    // A binding matches by a request fact: holders are named, from the
    // deciding profile's table, only where that profile reads them.
    let engine = spec.engine();
    let mut pool = pool;
    if engine.matches_requests() {
        let rows = engine.names_holders(facts);
        if rows == 0 {
            return decide(facts);
        }
        pool = pool.of_rows(rows, spec);
    } else if engine.canary_holds_alone_for(facts.model, facts.phase) {
        // Only the canary reads holders, and this decision asks no canary:
        // the binding's own profile, which reads none, decides.
        return decide(facts);
    }
    let hashed = || None;
    // No test of the pass's is handed here: a naming stands as made.
    let kept = |_: &RequestFacts<'_>, _: &[AffinityHolder], _: bool| None;
    // No instant is handed: a request reaching a lent placement map's
    // boundary reads the process clock once. Asked once, so no naming
    // handed it says its cap.
    decide_hashed::<Never>(
        affinity,
        pool,
        spec,
        workers,
        ids,
        facts,
        places,
        token_key,
        text_key,
        sends_to,
        hashed,
        &kept,
        Instant::now,
        |facts, _| decide(facts),
    )
}

/// The place the keeper of a single request's answer holds for it: empty
/// until a whole decision is written, then the answer beside whether the
/// request stated the later decode.
pub(super) type Room = Option<(DecideOutcome, bool)>;

/// Writes `decision` into `room` as an answer with no lease and no later
/// decode, and returns it in place for its maker to state. For a lent
/// tree's walk, whose decision the pass keeps in the room its request's
/// keeper lends ([`Keeps::keep`]): by value it was copied twice.
fn written_into(room: &mut Room, decision: Decision) -> &mut Decision {
    let answer = DecideOutcome {
        decision,
        lease: None,
        decode_session: Session::NONE,
    };
    &mut room.insert((answer, false)).0.decision
}

/// What the lookup that names a request's holders is handed of the decision's own pass
/// ([`decide_hashed_lent`], `kept`): the test the pass asks of a row, and the room the keeper of
/// the request's answer lends. A bare test lends no room, so its lookup holds no room code; the
/// pass that places a made single request hands its test with a room ([`Lending`]), riding in a
/// value the lookup already takes by reference. `'r` is how long the room is lent.
pub(super) trait Keeps<'r> {
    /// The test's type, handed on unchanged.
    type Test: Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>;

    /// The test the pass asks of a row.
    fn test(&self) -> &Self::Test;

    /// Keeps the decision a lent tree's walk makes (`make`) and returns it
    /// in place: in the lent room, which only this write takes (so a taken
    /// room holds a decision), or in `own` where no room is lent.
    fn keep<'d>(
        &self,
        own: &'d mut Option<Decision>,
        make: impl FnOnce() -> Decision,
    ) -> &'d mut Decision
    where
        'r: 'd;

    /// Whether a walk took the room: its decision is then there, and the
    /// value the lookup returns states none.
    fn took(&self) -> bool;
}

impl<'r, T> Keeps<'r> for T
where
    T: Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
{
    type Test = Self;

    #[inline(always)]
    fn test(&self) -> &Self {
        self
    }

    // No room is lent: the walk's own place takes the decision.
    #[inline(always)]
    fn keep<'d>(
        &self,
        own: &'d mut Option<Decision>,
        make: impl FnOnce() -> Decision,
    ) -> &'d mut Decision
    where
        'r: 'd,
    {
        own.insert(make())
    }

    #[inline(always)]
    fn took(&self) -> bool {
        false
    }
}

/// A pass's test of a row beside the room the keeper of its request's
/// answer lends ([`Keeps`]). Only a lent tree's walk takes the room, once,
/// writing its decision there, and [`Keeps::took`] says so after the
/// lookup; a decision made any other way leaves the room and is returned
/// by value. The flag lives here, in the caller's frame, read once after
/// the lookup, so the lookup needs no pointer back into the caller.
pub(super) struct Lending<'a, T> {
    /// The test the pass asks of a row.
    test: T,
    /// The room lent, until a walk takes it.
    room: Cell<Option<&'a mut Room>>,
    /// Whether a walk took the room.
    took: Cell<bool>,
}

impl<'a, T> Lending<'a, T>
where
    T: Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
{
    /// `test` beside `room`, `None` for a caller that lends none.
    #[inline(always)]
    pub(super) fn new(test: T, room: Option<&'a mut Room>) -> Self {
        Self {
            test,
            room: Cell::new(room),
            took: Cell::new(false),
        }
    }
}

impl<'a, T> Keeps<'a> for Lending<'a, T>
where
    T: Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
{
    type Test = T;

    #[inline(always)]
    fn test(&self) -> &T {
        &self.test
    }

    // Make first, then take the room: a panicking maker leaves the room as
    // it was. `took` is set after the write, so it always means a room
    // that holds a decision.
    #[inline(always)]
    fn keep<'d>(
        &self,
        own: &'d mut Option<Decision>,
        make: impl FnOnce() -> Decision,
    ) -> &'d mut Decision
    where
        'a: 'd,
    {
        let made = make();
        let Some(room) = self.room.take() else {
            return own.insert(made);
        };
        let kept = written_into(room, made);
        self.took.set(true);
        kept
    }

    #[inline(always)]
    fn took(&self) -> bool {
        self.took.get()
    }
}

/// Whether the decision a caller hands [`decide_hashed`] may be asked again. One that may is handed
/// a full naming with its cap said filled ([`Cap::Filled`]), and its draw tests the holders; where
/// it keeps none, or a path asks no filter about one, it makes no decision
/// ([`Decision::asks_again`]), and the lookup reads past the refused holders and asks once more
/// ([`Table::asked_again`], [`Cap::ReadPast`]). A naming under its cap is decided as for one that
/// may not, whose full naming is tested ahead ([`Table::name_kept`], [`Table::sent_kept`]). A type,
/// so a caller's lookup holds one path and no test of the other.
pub(super) trait Again {
    /// Whether the decision may be asked again.
    const ASKS: bool;
}

/// The word of a decision that is asked once ([`Again`]): one that runs a
/// step, a canary or a second profile, an answer made ahead of the lookup,
/// and one whose caller hands no test of the pass.
pub(super) enum Never {}

impl Again for Never {
    const ASKS: bool = false;
}

/// [`decide`] for a request whose making may have left its prompt's block hashes out of `facts`.
/// `hashed` answers that list (`None` where the facts hold it), asked once and only by a path that
/// reads it (`Table::names_by_hashes`), never inside a lent tree's match. `kept` is the pass's own
/// test of a naming's holders, in list order: the place of the first it keeps, `Some(None)` where
/// it keeps none, or `None` where only the pass can say (`Engine::keeps_for`), and the naming then
/// stays. With `true` it also answers `None` where only soft filters refuse the holders and no
/// other worker passes every filter, as a soft filter then steps aside; with `false` it does not. A
/// lent map asks it of each head with `true`, a full tree or index naming with `false`. `A` says
/// whether `decide` may be asked again ([`Again`]): its draw then makes the first test. `decide` is
/// also told whether its naming says its cap. `now` answers the decision's instant, asked once,
/// only where a request reaches a lent map's boundary. Every decision is returned by value;
/// [`decide_hashed_lent`] lends a room.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "what `decide` takes, the prompt's hashes where the request's making left them out, the pass's test of a holder, and the decision's instant"
)]
pub(super) fn decide_hashed<'p, 'h, A: Again>(
    affinity: &Affinity,
    pool: &PoolAffinity,
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    ids: &[WorkerId],
    facts: &mut RequestFacts<'_>,
    places: Option<&[u32]>,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    text_key: impl FnOnce() -> Option<TextKey<'p>>,
    sends_to: impl Fn(&Target) -> bool,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    kept: &impl Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
    now: impl FnOnce() -> Instant,
    decide: impl FnMut(&mut RequestFacts<'_>, bool) -> Decision,
) -> Decision {
    decide_hashed_lent::<A>(
        affinity, pool, spec, workers, ids, facts, places, token_key, text_key, sends_to, hashed,
        kept, now, decide,
    )
}

/// [`decide_hashed`] with the room the keeper of the request's answer lends
/// beside the test (`kept`, [`Keeps`], [`Lending`]). A lent tree's walk
/// writes its decision into that room and [`Keeps::took`] says so after
/// this call: the returned value then states no decision
/// ([`Table::decide_in_tree`]) and the caller reads the room. Every other
/// decision, and each under a test that lends nothing, is returned by value.
#[expect(clippy::too_many_arguments, reason = "what `decide_hashed` takes")]
pub(super) fn decide_hashed_lent<'p, 'h, 'r, A: Again>(
    affinity: &Affinity,
    pool: &PoolAffinity,
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    ids: &[WorkerId],
    facts: &mut RequestFacts<'_>,
    places: Option<&[u32]>,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    text_key: impl FnOnce() -> Option<TextKey<'p>>,
    sends_to: impl Fn(&Target) -> bool,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    kept: &impl Keeps<'r>,
    now: impl FnOnce() -> Instant,
    mut decide: impl FnMut(&mut RequestFacts<'_>, bool) -> Decision,
) -> Decision {
    // No binding of the phase reads affinity: one test, and no table.
    let unread = !spec.engine().needs_for_phase(facts.phase).affinity;
    debug_assert!(
        !unread || !spec.engine().needs_for(facts.model, facts.phase).affinity,
        "a phase's needs hold the needs of each of its decisions"
    );
    if unread {
        return decide(facts, false);
    }
    if !facts.affinity.is_empty() || facts.named.is_some() {
        // Its host fed the decision itself. The pick states what that feed
        // says, where the request's own profile reads it.
        let mut decision = decide(facts, false);
        if spec
            .engine()
            .profile_reads_affinity(facts.model, facts.phase)
        {
            state(&mut decision, facts.feed(), facts, spec.block_size());
        }
        return decision;
    }
    debug_assert_eq!(workers.len(), ids.len(), "one id a worker of the list");
    let asked = Asked {
        affinity,
        spec,
        workers,
        ids,
        model: facts.model,
        phase: facts.phase,
        now: facts.now_micros,
    };
    with_buffers(|buffers| {
        pool.with_table(&asked, |table| {
            let keys = (token_key, text_key);
            table.decide::<A>(
                workers, facts, places, buffers, keys, sends_to, hashed, kept, now, decide,
            )
        })
    })
}

/// [`decide`] behind an answer made ahead of the lookup, a pin the keyed
/// entry followed. `leaves` is [`Affinity::leaves`] as read ahead of that
/// answer: where a leave came since, the answer's worker may be the one
/// that left, and its prompt is stored for no target.
#[expect(
    clippy::too_many_arguments,
    reason = "what `decide_hashed` takes but a request's places, the count of leaves read ahead of the answer, and the answer"
)]
pub(super) fn decide_behind<'p, 'h>(
    affinity: &Affinity,
    pool: &PoolAffinity,
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    ids: &[WorkerId],
    facts: &mut RequestFacts<'_>,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    text_key: impl FnOnce() -> Option<TextKey<'p>>,
    sends_to: impl Fn(&Target) -> bool,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    now: impl FnOnce() -> Instant,
    leaves: u64,
    made: Decision,
) -> Decision {
    decide_hashed::<Never>(
        affinity,
        pool,
        spec,
        workers,
        ids,
        facts,
        // A request held to places never comes here: the keyed entry
        // answers nothing for it (`Engine::decide_keyed_among`).
        None,
        token_key,
        text_key,
        |target| affinity.leaves() == leaves && sends_to(target),
        hashed,
        // The answer is made: no holder is tested for it.
        &|_, _, _| None,
        now,
        |_, _| made,
    )
}

/// The deepest prefix of the request, in its blocks, that a worker of its
/// list (a single request's, or a pair's prefill list) holds by the model's
/// index of cache events: what the estimate of uncached tokens takes off the
/// prompt ([`RequestFacts::held_blocks`], [`RequestFacts::uncached_tokens`]).
/// `0` where the index names no worker of the list, or the list's table
/// holds no index (the host hands none for the model, or the table took a
/// placement map). The list's own table is asked whichever profile names
/// the rows: the index is the model's, one for every profile. Parameters as
/// in [`decide`]. Nothing is allocated once the thread's buffers have
/// grown, but where a table is read.
pub(super) fn deepest_held(
    affinity: &Affinity,
    pool: &PoolAffinity,
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    ids: &[WorkerId],
    facts: &RequestFacts<'_>,
) -> u16 {
    debug_assert_eq!(workers.len(), ids.len(), "one id a worker of the list");
    let asked = Asked {
        affinity,
        spec,
        workers,
        ids,
        model: facts.model,
        phase: facts.phase,
        now: facts.now_micros,
    };
    with_buffers(|buffers| {
        pool.with_table(&asked, |table| table.deepest_held(facts, &mut buffers.kept))
    })
}

/// One side's column for the engine's pair decision ([`decide_by_columns`]), by the side's own list
/// and `phase`; parameters otherwise as in [`decide`]. Filled by [`Table::fill`] with the side
/// profile's reader ([`Table::side_reader`]), for the caller to hand only to that side. Returns the
/// record's read, which keeps its reader for the write after the pick ([`record_by_column`]).
/// Nothing is allocated once `column` and the thread's buffers have grown, but in a table's read.
#[expect(
    clippy::too_many_arguments,
    reason = "the list as `decide` takes it, the phase a pair's request does not carry, and the column"
)]
fn column(
    affinity: &Affinity,
    pool: &PoolAffinity,
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    ids: &[WorkerId],
    phase: Phase,
    facts: &RequestFacts<'_>,
    column: &mut Column,
) -> Option<PrefixRead> {
    debug_assert_eq!(workers.len(), ids.len(), "one id a worker of the list");
    let asked = Asked {
        affinity,
        spec,
        workers,
        ids,
        model: facts.model,
        phase,
        now: facts.now_micros,
    };
    // A place whose stages read no affinity has an empty column: every worker holds nothing, just
    // admitted. A prefill table read for an estimate holds the index's entries, which no stage
    // reads.
    with_buffers(|buffers| {
        pool.with_table(&asked, |table| {
            table.fill(facts, table.side_reader, buffers, column, workers.len())
        })
    })
}

/// One list of a pair, as its side's column is read from it: what is kept
/// beside the list, its workers and their ids, in one order.
#[derive(Clone, Copy)]
pub(super) struct SideList<'a> {
    pub(super) pool: &'a PoolAffinity,
    pub(super) workers: &'a [Arc<dyn Worker>],
    pub(super) ids: &'a [WorkerId],
}

/// A request's entry in the token trees its host lends a pair's sides
/// ([`RequestMaker::token_key`]). The maker is asked at most once a
/// decision, by the first side whose table holds such a tree, at that
/// tree's page, and both sides walk by that key. A key is made for one
/// page, so a side whose tree has another page walks no tree and reads the
/// record of sent prefixes, as a side with no tree lent.
///
/// [`RequestMaker::token_key`]: crate::engine::RequestMaker::token_key
struct Entry<'p, T> {
    /// The maker, until it is asked.
    ask: Option<T>,
    /// The page asked by, and the entry named there.
    named: Option<(usize, TokenKey<'p>)>,
}

impl<'p, T: FnOnce(usize) -> Option<TokenKey<'p>>> Entry<'p, T> {
    /// Whether the request names its entry in a token tree of `page`.
    fn names(&mut self, page: usize) -> bool {
        if let Some(ask) = self.ask.take() {
            self.named = ask(page).map(|key| (page, key));
        }
        self.named.as_ref().is_some_and(|(of, _)| *of == page)
    }
}

/// One side of a pair inside its lent token tree's match, around `next`, the rest of the pair's
/// decision, which leaves it in `decided`: the side's `column` is filled from the match
/// ([`Table::fill_sent`]), `next` runs over it, and the descent writes the request for the worker
/// `address` reads off the decision, nobody where it answers none. The tree holds no lock across
/// `next`, so the other side's walk runs inside this one's. With no `walks`, `next` runs as is.
fn walk_side<'w>(
    walks: Option<((&Table, &TokenTree), &TokenKey<'_>)>,
    workers: &'w [Arc<dyn Worker>],
    facts: &RequestFacts<'_>,
    column: &mut Column,
    decided: &mut Option<Decision>,
    address: impl Fn(&Decision) -> Option<&'w str>,
    next: impl FnOnce(&[AffinityFacts], &mut Option<Decision>),
) {
    let Some(((table, sent), key)) = walks else {
        return next(column.rows(), decided);
    };
    sent.match_and_insert_with(&key.tokens, |found| {
        // The marker is no part of the prompt.
        let (matched, _) = tokens_behind(sent, key, found);
        let blocks = table.blocks_of(matched, facts);
        table.fill_sent(&found.matched_tenants, blocks, workers, facts, column);
        next(column.rows(), decided);
        decided.as_ref().and_then(&address)
    });
}

/// Runs `with` over the table of `list` for the decisions of `phase`, held
/// for the length of `with`: a side's walk of its tree runs under it, as a
/// single decision's does. No table for a side that hands no list.
fn in_table<T>(
    (affinity, spec, facts): (&Affinity, &AppliedSpec, &RequestFacts<'_>),
    list: Option<SideList<'_>>,
    phase: Phase,
    with: impl FnOnce(Option<&Table>) -> T,
) -> T {
    let Some(SideList { pool, workers, ids }) = list else {
        return with(None);
    };
    debug_assert_eq!(workers.len(), ids.len(), "one id a worker of the list");
    let asked = Asked {
        affinity,
        spec,
        workers,
        ids,
        model: facts.model,
        phase,
        now: facts.now_micros,
    };
    pool.with_table(&asked, |table| with(Some(table)))
}

/// A pair's decision over its two lists where a side may be decided inside the token tree lent for
/// its phase ([`PoolAffinity::sides_may_walk`]): [`decide_by_columns`] with each side's tree asked
/// for. A side walks its tree where [`Table::side_walks`] says so: the match fills its column and
/// writes the request for its worker, and its record is neither read nor written; the other side
/// may read its record. The entry is asked once ([`Entry`]), so a decode side whose tree's page
/// differs from the prefills' reads the record. Each list's table is held for the decision
/// ([`in_table`]); the prefills' walk runs around the decodes', around `decide` and `turn`.
/// `sends_to` is asked once after the pick, by the first side that keeps where the prompt went
/// (its profile is notified of the side). `hashed` answers the list of a request whose making
/// hashed no block ([`PoolAffinity::holds_a_tree`], `Made::hashed_whole`), asked once where a side
/// walks no tree after all, then filled and written by a copy of the facts that holds it;
/// [`no_list`] for a request hashed at its making.
#[expect(
    clippy::too_many_arguments,
    reason = "what `decide_by_columns` takes, the request's entry in a tree, and its hashes where its making left them out"
)]
pub(super) fn decide_in_trees<'a, 'p, 'h, S>(
    affinity: &Affinity,
    spec: &AppliedSpec,
    facts: &RequestFacts<'_>,
    prefill: Option<impl Fn() -> SideList<'a>>,
    decode: impl Fn() -> SideList<'a>,
    columns: &mut [Column; 2],
    scratch: &mut S,
    token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    hashed: impl FnOnce() -> Option<&'h PromptHashes>,
    sends_to: impl Fn(&Target) -> bool,
    mut decide: impl FnMut(&mut S, &[AffinityFacts], &[AffinityFacts], &mut Decision),
    mut turn: impl FnMut(&mut S, &mut Decision, &[AffinityFacts], &[AffinityFacts]),
) -> Decision {
    let reads = |phase| spec.engine().needs_for_phase(phase).affinity;
    let [prefill_column, decode_column] = columns;
    // A side that reads no affinity shows no row; its copy is kept.
    prefill_column.rest();
    decode_column.rest();
    let prefill_list = prefill.filter(|_| reads(Phase::Prefill));
    let prefill_list = prefill_list.map(|list| list());
    let decode_list = reads(Phase::Decode).then(decode);
    let mut entry = Entry {
        ask: Some(token_key),
        named: None,
    };
    // Taken at most once; held outside the closure, as the entry is, so the
    // closure runs by reference.
    let mut hashed = Some(hashed);
    let mut in_tables = |prefill_table: Option<&Table>, decode_table: Option<&Table>| {
        // The entry is asked for once, by the page of the first side that
        // holds a tree: the prefills' ahead of the decodes'.
        let prefill_walks = prefill_table.and_then(|table| table.side_walks(&mut entry));
        let decode_walks = decode_table.and_then(|table| table.side_walks(&mut entry));
        let key = entry.named.as_ref().map(|(_, key)| key);
        // A side that walks no tree is filled by the list of hashes, as on
        // the other path. A list the making left out is asked for here, once,
        // and such a side reads a copy of the facts that holds it.
        let prefill_unwalked = prefill_table.filter(|_| prefill_walks.is_none());
        let decode_unwalked = decode_table.filter(|_| decode_walks.is_none());
        let unlisted = facts.block_hashes.is_empty()
            && (prefill_unwalked.is_some() || decode_unwalked.is_some());
        let mut whole = None;
        let listed = if unlisted {
            late_list(&mut whole, &mut hashed, facts)
        } else {
            facts
        };
        let fill = |table: Option<&Table>, list: Option<SideList<'_>>, column: &mut Column| {
            let rows = list?.workers.len();
            let table = table?;
            with_buffers(|buffers| table.fill(listed, table.side_reader, buffers, column, rows))
        };
        let prefill_read = fill(prefill_unwalked, prefill_list, prefill_column);
        let decode_read = fill(decode_unwalked, decode_list, decode_column);
        // The target a side's prompt is kept for: none where the side's
        // profile is not notified of the side. The caller is asked once.
        let sent = OnceCell::new();
        let sent_for = |decision: &Decision, side| {
            let told = lease_events::stages_hear(decision, side);
            let to = || *sent.get_or_init(|| sent_to(decision, &sends_to).copied());
            told.then(to).flatten()
        };
        let prefill_workers = prefill_list.map_or(&[][..], |list| list.workers);
        let decode_workers = decode_list.map_or(&[][..], |list| list.workers);
        let prefill_address = |decision: &Decision| {
            let at = sent_for(decision, Side::Prefill)?.position as usize;
            Some(prefill_workers.get(at)?.url())
        };
        let decode_address = |decision: &Decision| {
            let at = sent_for(decision, Side::Decode)?.pair?.decode_position as usize;
            Some(decode_workers.get(at)?.url())
        };
        // The scratch goes to `decide`, then `turn`, as on the other path;
        // the decision is made here, where the other path uses the caller's.
        let mut decide_over = |prefills: &[AffinityFacts], decodes: &[AffinityFacts]| {
            let mut decision = undecided();
            decide(scratch, prefills, decodes, &mut decision);
            turn(scratch, &mut decision, prefills, decodes);
            decision
        };
        let mut decided = None;
        walk_side(
            prefill_walks.zip(key),
            prefill_workers,
            facts,
            prefill_column,
            &mut decided,
            prefill_address,
            |prefills, decided| {
                walk_side(
                    decode_walks.zip(key),
                    decode_workers,
                    facts,
                    decode_column,
                    decided,
                    decode_address,
                    |decodes, decided| *decided = Some(decide_over(prefills, decodes)),
                );
            },
        );
        // A tree that asked for the worker made the decision. If none asked,
        // decide here over the columns as they are; no tree stores anything.
        let (prefills, decodes) = (prefill_column.rows(), decode_column.rows());
        let decision = decided.unwrap_or_else(|| decide_over(prefills, decodes));
        if let (Some(read), Some(list)) = (prefill_read, prefill_list) {
            if let Some(sent) = sent_for(&decision, Side::Prefill) {
                record_by_column(list.pool, Phase::Prefill, listed, read, prefills, sent.id);
            }
        }
        if let (Some(read), Some(list)) = (decode_read, decode_list) {
            if let Some(pair) = sent_for(&decision, Side::Decode).and_then(|sent| sent.pair) {
                let id = pair.decode_id;
                record_by_column(list.pool, Phase::Decode, listed, read, decodes, id);
            }
        }
        decision
    };
    let kept = (affinity, spec, facts);
    in_table(kept, prefill_list, Phase::Prefill, |prefill_table| {
        in_table(kept, decode_list, Phase::Decode, |decode_table| {
            in_tables(prefill_table, decode_table)
        })
    })
}

/// The facts a side that walks no tree reads, where the making left the
/// list of hashes out: a copy of `facts` with the list `hashed` answers,
/// kept in `whole`, or `facts` where it answers none or was taken already.
/// Cold: the copy is a request's whole facts. `hashed` is taken by
/// reference: by value, each closure that runs it would move it whole.
#[cold]
#[inline(never)]
fn late_list<'f, 'h: 'f>(
    whole: &'f mut Option<RequestFacts<'f>>,
    hashed: &mut Option<impl FnOnce() -> Option<&'h PromptHashes>>,
    facts: &'f RequestFacts<'f>,
) -> &'f RequestFacts<'f> {
    match hashed.take().and_then(|hashed| hashed()) {
        Some(hashes) => whole.insert(hashes.over(facts)),
        None => facts,
    }
}

/// What [`decide_in_trees`] is answered for the list of a request hashed at
/// its making (by a host's own maker, or the engine's own call for an
/// encode request): nothing, as its facts hold the list.
pub(super) fn no_list<'h>() -> Option<&'h PromptHashes> {
    None
}

/// Each closure must return the same list on every call. Here and in `decide_in_trees`,
/// omitting `prefill` skips the prefill lookup and leaves no record of the prefill send.
/// `decide` and then `turn` share `room` and `scratch`. After the pick, each side whose fill read
/// its record and whose profile is notified of the side writes there the first target the caller
/// sends to ([`record_by_column`], [`sent_to`]): a sessions rule may have placed one side alone,
/// and that side writes nothing. Where neither side writes, `sends_to` is not called.
// Inlined at both callers: a call slowed a pair whose sides read no
// affinity.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "what is kept, the request's facts, the two lists and their columns, the decision's scratch, the target its caller takes, the decision, what its caller turns in it and its room"
)]
pub(super) fn decide_by_columns<'a, S>(
    affinity: &Affinity,
    spec: &AppliedSpec,
    facts: &RequestFacts<'_>,
    prefill: Option<impl Fn() -> SideList<'a>>,
    decode: impl Fn() -> SideList<'a>,
    columns: &mut [Column; 2],
    scratch: &mut S,
    sends_to: impl Fn(&Target) -> bool,
    decide: impl FnOnce(&mut S, &[AffinityFacts], &[AffinityFacts], &mut Decision),
    turn: impl FnOnce(&mut S, &mut Decision, &[AffinityFacts], &[AffinityFacts]),
    room: &mut Decision,
) {
    let reads = |phase| spec.engine().needs_for_phase(phase).affinity;
    let fill = |list: SideList<'_>, phase, column_of: &mut Column| {
        let SideList { pool, workers, ids } = list;
        column(affinity, pool, spec, workers, ids, phase, facts, column_of)
    };
    let [prefill_column, decode_column] = columns;
    // A side that reads no affinity shows no row; its copy is kept.
    prefill_column.rest();
    decode_column.rest();
    let prefill_read = match &prefill {
        Some(list) if reads(Phase::Prefill) => fill(list(), Phase::Prefill, prefill_column),
        _ => None,
    };
    let decode_read = if reads(Phase::Decode) {
        fill(decode(), Phase::Decode, decode_column)
    } else {
        None
    };
    let (prefill_column, decode_column) = (prefill_column.rows(), decode_column.rows());
    decide(scratch, prefill_column, decode_column, room);
    turn(scratch, room, prefill_column, decode_column);
    let decision = &*room;
    let told = |side| lease_events::stages_hear(decision, side);
    let prefill_read = prefill_read.filter(|_| told(Side::Prefill));
    let decode_read = decode_read.filter(|_| told(Side::Decode));
    if prefill_read.is_none() && decode_read.is_none() {
        return;
    }
    let Some(sent) = sent_to(decision, sends_to) else {
        return;
    };
    if let (Some(read), Some(list)) = (prefill_read, &prefill) {
        let (pool, id) = (list().pool, sent.id);
        record_by_column(pool, Phase::Prefill, facts, read, prefill_column, id);
    }
    if let (Some(read), Some(pair)) = (decode_read, sent.pair) {
        let (pool, id) = (decode().pool, pair.decode_id);
        record_by_column(pool, Phase::Decode, facts, read, decode_column, id);
    }
}

/// States in a decision's pick what its first target holds of the request ([`Overlap`]): that
/// worker's entry of `feed`, the rows the decision was given, whoever named them; no stage is
/// asked, and a worker the rows do not name states a miss. A worker named among a tree match's rows
/// ([`AffinityRows::tree`]) is stated the match's own two numbers ([`Overlap::in_tree`]), which the
/// classic policy's series divides; that policy observes them whoever it chose, so the two differ
/// where the pick is no holder or a draw past the cap left it out. A pair's first target is its
/// prefill: handed the prefills' column, the pick states what its prefill holds and nothing of the
/// decode. Nothing is stated where nobody was picked or the profile is not notified of the pick
/// ([`told_target`]), as a gateway's sticky map hands a request it places to no policy. `feed` is
/// handed, not the decision's facts, so a decision that reads none (a pin's answer) copies none.
/// `facts` give the request's size; `block` is the spec's block size, for a host that counted with
/// none. The one place a pick's overlap is stated; callers ask it where the own profile reads it.
pub(super) fn state(decision: &mut Decision, feed: Feed<'_>, facts: &RequestFacts<'_>, block: u32) {
    let Some(row) = told_target(decision).map(|target| target.position) else {
        return;
    };
    // The tree is asked first: rows no tree named cost no search here.
    let tree = match feed {
        Feed::Named(named) => named.tree.filter(|_| named.names(row)),
        Feed::Column(_) => None,
    };
    let stated = match tree {
        Some(tree) => Overlap::in_tree(tree.matched, tree.of, false),
        None => Overlap::held(feed.entry_or_default(row), facts.blocks(block)),
    };
    if let Decision::Pick(pick) = decision {
        pick.targets.state(stated);
    }
}

/// What the deepest holder among the workers the request can go to holds of
/// it, ahead of its pick: the most a pick could state of its first target
/// ([`state`], [`state_head`]), read off the same `feed` by the same rule.
/// `places` are the request's own, `request_blocks` its size in blocks.
/// Rows a tree's match or a map's head named all hold that match; any other
/// row holds its entry's larger count; nothing where nobody among the places
/// is named. An admission load limit that reads the tokens left to prefill
/// sizes a held request by it ([`super::hold`]): the pick may be another
/// worker, whose send then counts more than the request booked.
pub(super) fn deepest(feed: Feed<'_>, places: Option<&[u32]>, request_blocks: u32) -> Overlap {
    let depth = |entry: &AffinityFacts| entry.overlap_blocks.max(entry.predicted_blocks);
    let entry = match feed {
        Feed::Named(named) => {
            let mut held = named
                .holders
                .iter()
                .filter(|holder| among(places, holder.row));
            if let Some(tree) = named.tree {
                return match held.next() {
                    Some(_) => Overlap::in_tree(tree.matched, tree.of, false),
                    None => Overlap::NONE,
                };
            }
            held.map(|holder| holder.facts()).max_by_key(depth)
        }
        Feed::Column(column) => match places {
            Some(places) => {
                let at = |&place: &u32| column.get(place as usize).copied();
                places.iter().filter_map(at).max_by_key(depth)
            }
            None => column.iter().copied().max_by_key(depth),
        },
    };
    entry.map_or(Overlap::NONE, |entry| Overlap::held(entry, request_blocks))
}

/// States in a pick inside a lent placement map the head its first target holds
/// ([`Overlap::in_map`]), for a worker among `named` (the deepest head's holders the pass kept);
/// any other pick states nothing, as the classic policy books a holder it picks at the tokens past
/// its boundary and any other pick at the whole prompt. Asked only under a count that credits a
/// send's remainder ([`Table::states_head`]), by [`told_target`]'s rule.
fn state_head(decision: &mut Decision, named: AffinityRows<'_>) {
    let Some(row) = told_target(decision).map(|target| target.position) else {
        return;
    };
    let Some(head) = named.tree.filter(|_| named.names(row)) else {
        return;
    };
    if let Decision::Pick(pick) = decision {
        pick.targets.state(Overlap::in_map(head.matched, head.of));
    }
}

/// The pick's first target, where the profile is notified of the pick
/// ([`lease_events::stages_hear`]): `None` where nobody was picked, or the binding's sessions rule
/// placed the pick alone and keeps it from the profile. Under the rule's default a request it
/// places is the profile's own and its prompt is kept as any pick's; under the other the record
/// never sees the prompt, as a gateway's sticky map hands a request it places to no policy. The one
/// test ahead of every write that keeps where a prompt went; a single's writes name the worker the
/// request goes to ([`sent_target`]), which may be a later target. A pair's first pick states what
/// its prefill holds by the pick's own flag, the prefill side's, whatever placed its decode.
pub(super) fn told_target(decision: &Decision) -> Option<&Target> {
    if !lease_events::stages_hear(decision, Side::Single) {
        return None;
    }
    decision.pick()?.targets.first()
}

/// After a pick made over a column ([`column()`]): records the request's prefix as sent to `id`,
/// the worker the caller says it goes to, where the record speaks for it by the fill's reader
/// ([`Table::recorded`]); `pool`, `phase`, `facts`, `read` and `column` are the fill's. Nothing is
/// written for a worker not of the list, or where the list's table was since read for another
/// place. `id`'s entry says if the fill found it sent the deepest block: a pick may be a repeat.
fn record_by_column(
    pool: &PoolAffinity,
    phase: Phase,
    facts: &RequestFacts<'_>,
    read: PrefixRead,
    column: &[AffinityFacts],
    id: WorkerId,
) {
    let standing = pool.table.load();
    let table = standing.as_deref();
    let Some(table) = table.filter(|table| table.is_of(facts.model, phase)) else {
        return;
    };
    table.record_column(facts, read, column, id);
}

/// The record's part after a pick of the worker `id` that a column's fill
/// read (`read`) and the record speaks for: a repeat writes on the thread's
/// kept writes, any other pick is written under the request's own keys.
/// Inlined: one caller states a stamp.
#[inline(always)]
fn write_by_column<S: Stamp>(
    table: &Table,
    record: &Arc<PrefixRecord>,
    facts: &RequestFacts<'_>,
    read: &RecordRead,
    held: bool,
    id: WorkerId,
    stamp: S,
) {
    if record.repeats(read, held) {
        return with_buffers(|buffers| buffers.waiting.write_on(read.tick));
    }
    with_buffers(|buffers| {
        // The keys are the request's own, whichever list was filled last.
        table.fold_keys(&mut buffers.keys, facts);
        write_behind(record, buffers, read, held, id, stamp);
    });
}

impl PoolAffinity {
    /// Whether a table of the list found its side a token tree to be
    /// decided inside ([`A_TREE`]). The engine's own call reads it of a
    /// pair's two lists before the request's making, and hashes no block of
    /// a request whose sides may both walk. It never goes back to no, so
    /// the decision after that making reads the same yes
    /// ([`Self::sides_may_walk`]).
    #[inline]
    pub(super) fn holds_a_tree(&self) -> bool {
        self.trees.load(Ordering::Relaxed) == A_TREE
    }

    /// What is kept for the rows a request is named its holders from, by the
    /// request's set of them ([`Engine::names_holders`]): the list's own
    /// table under 2, above it that later set's. Under a spec with a binding
    /// that matches by a request fact, two profiles may read rows of their
    /// own for one model's requests, and each set has a table beside the list.
    ///
    /// [`Engine::names_holders`]: crate::engine::Engine::names_holders
    #[inline(always)]
    pub(super) fn of_rows(&self, rows: u16, spec: &AppliedSpec) -> &Self {
        if rows > 1 {
            self.later(rows, spec)
        } else {
            self
        }
    }

    /// [`Self::of_rows`] for a later set. The list keeps one value for each set the spec's
    /// profiles read, all made empty at the first request of one but for the list's rows, which
    /// they share; each is read as its own requests ask, and a set the spec does not have answers
    /// the list's own. Cold: a request named from the list's own table never comes here.
    #[cold]
    #[inline(never)]
    fn later(&self, rows: u16, spec: &AppliedSpec) -> &Self {
        let later = self.later.get_or_init(|| {
            let sets = 2..=spec.engine().most_rows();
            let rows = self.rows.get_or_init(Arc::default);
            sets.map(|by| Self {
                by,
                rows: OnceLock::from(Arc::clone(rows)),
                ..Self::default()
            })
            .collect()
        });
        later.get(usize::from(rows) - 2).unwrap_or(self)
    }

    /// Runs `with` over the list's table for the place asked: the current
    /// one, or the one this decision reads.
    fn with_table<T>(&self, asked: &Asked<'_>, with: impl FnOnce(&Table) -> T) -> T {
        // Loaded with no shared write; the table lives while this decision
        // reads it.
        let standing = self.table.load();
        let table = standing.as_deref();
        if let Some(table) = table.filter(|table| table.is_of(asked.model, asked.phase)) {
            // Current for a second, while the index hands none of its
            // numbers on and its holds-a-block flag is unchanged.
            let stands = asked.now.saturating_sub(table.read_at) < TABLE_STANDS_MICROS
                && table.stands_by_index();
            // One decision reads a new table; meanwhile the others use the
            // current one, whose lookup names nobody once a number of it was
            // handed on, and whose index flag is the old one.
            if stands || self.reading.swap(true, Ordering::AcqRel) {
                return with(table);
            }
            let table = {
                let _reading = Reading(&self.reading);
                self.read(asked)
            };
            return with(&table);
        }
        // A list with no table of this place: each decision that meets it
        // reads one, and the last one swapped in wins.
        with(&self.read(asked))
    }

    /// Reads the list's table at the decision's instant and swaps it in.
    /// The list's flag of its side's trees takes what the table found; once
    /// set, it stays.
    fn read(&self, asked: &Asked<'_>) -> Arc<Table> {
        // The list's own table is read by its model's words, and a later
        // set's by the words of that set's profiles.
        let kept = self.rows.get_or_init(Arc::default);
        let table = Arc::new(match self.by {
            0 => Table::read::<false>(asked, None, kept),
            by => Table::read::<true>(asked, asked.spec.engine().rows_named_by(by), kept),
        });
        let found = if table.side_tree().is_some() {
            A_TREE
        } else {
            NO_TREE
        };
        self.trees.fetch_max(found, Ordering::Relaxed);
        self.table.store(Some(Arc::clone(&table)));
        table
    }

    /// Whether a side of a pair over the two lists may be decided inside a
    /// lent token tree, by the lists' own flags ([`Self::trees`]) and the
    /// kind of the request's hashes. The engine's pair decision asks it
    /// before the request's making and takes the tree path
    /// ([`decide_in_trees`]) where one may; a pair no side of which can walk
    /// pays these two reads and nothing else. A request hashed by its text
    /// walks no token tree, whatever the flags say. A list with no table
    /// read yet answers yes, and the tree path reads its table.
    ///
    /// A flag is as old as its list's last table: the decision that reads a
    /// new table where the flags said no is decided by the record, even if
    /// that table finds its side a tree. The flag says yes from then on.
    #[inline]
    pub(super) fn sides_may_walk(
        spec: &AppliedSpec,
        kind: HashKind,
        prefill: &Self,
        decode: &Self,
    ) -> bool {
        let words = [prefill, decode].map(|pool| pool.trees.load(Ordering::Relaxed));
        if words == [NO_TREE; 2] {
            return false;
        }
        kind == HashKind::Token && (words.contains(&A_TREE) || Self::settle(spec, prefill, decode))
    }

    /// [`Self::sides_may_walk`] where neither list's flag says yes and one
    /// is unknown. A list whose side reads no affinity is read no table, so
    /// its flag is set to no here; a list still unread then answers yes.
    /// Cold: runs only until the lists' first tables are read.
    #[cold]
    #[inline(never)]
    fn settle(spec: &AppliedSpec, prefill: &Self, decode: &Self) -> bool {
        let mut may = false;
        for (pool, phase) in [(prefill, Phase::Prefill), (decode, Phase::Decode)] {
            if !spec.engine().needs_for_phase(phase).affinity {
                pool.trees.fetch_max(NO_TREE, Ordering::Relaxed);
            }
            may |= pool.trees.load(Ordering::Relaxed) != NO_TREE;
        }
        may
    }
}

/// The target a single decision's request goes to: the first target, best
/// first, of a pick the profile is notified of ([`told_target`]) that the
/// caller sends to (`sends_to`); the worker a tree's match, a placement
/// map's write and the record's two writes keep the prefix for. `None`, and
/// nothing stored, where the decision picked nobody, the sessions rule keeps
/// the request from the profile, or the caller sends to none of the targets.
pub(super) fn sent_target(
    decision: &Decision,
    sends_to: impl Fn(&Target) -> bool,
) -> Option<&Target> {
    told_target(decision)?;
    sent_to(decision, sends_to)
}

/// The first target of a decision's pick, best first, that the caller sends
/// to (`sends_to`), whatever the sessions rule says of the pick: a pair's two
/// writes ask the rule of each side first ([`decide_by_columns`]). `None`
/// where the decision picked nobody or the caller sends to none.
fn sent_to(decision: &Decision, sends_to: impl Fn(&Target) -> bool) -> Option<&Target> {
    let mut targets = decision.pick()?.targets.iter();
    targets.find(|target| sends_to(target))
}

/// The address of the worker a decision's request goes to
/// ([`sent_target`]), in the list it was made over.
fn sent_address<'w>(
    workers: &'w [Arc<dyn Worker>],
    decision: &Decision,
    sends_to: impl Fn(&Target) -> bool,
) -> Option<&'w str> {
    let target = sent_target(decision, sends_to)?;
    Some(workers.get(target.position as usize)?.url())
}

/// What a tree's walk hands its match to ([`Table::decide_in_tree`]): the
/// workers the match found, the match's own two numbers and the request's
/// whole blocks it holds, answered with the address the walk writes the
/// request for, where it writes it.
type Over<'a, 'w> = dyn FnMut(&[TenantId], TreeMatch, u32) -> Option<&'w str> + 'a;

/// The bytes of the leading `matched` chars of `text` that lie behind its first `marker` chars:
/// what a string tree's match holds of a prompt whose key begins with a partition's marker. A
/// string tree counts chars, and a request of text is sized in UTF-8 bytes
/// ([`TEXT_BYTES_PER_TOKEN`](crate::engine::TEXT_BYTES_PER_TOKEN)). One pass over the matched
/// chars, made only for a partial match on a key of several bytes a char.
fn bytes_behind(text: &str, marker: usize, matched: usize) -> usize {
    let matched = text.chars().take(matched);
    matched.skip(marker).map(char::len_utf8).sum()
}

impl Table {
    /// The table's part of [`record_by_column`]: the write of its record
    /// after a pick of the worker `id`, where it keeps a record and has a row
    /// for that worker, by the reader the fill read the record by. After a
    /// read under an accounting time it states its instant.
    #[inline]
    fn record_column(
        &self,
        facts: &RequestFacts<'_>,
        read: PrefixRead,
        column: &[AffinityFacts],
        id: WorkerId,
    ) {
        let (Some(record), Some(row)) = (self.record.as_ref(), self.row_by_id(id)) else {
            return;
        };
        let held = || {
            column
                .get(row as usize)
                .is_some_and(|sent| read.found(sent))
        };
        match self.speaks(facts.hash_kind, read.read.reader, Some(row)) {
            Speaks::No => {}
            Speaks::Plain => write_by_column(self, record, facts, &read.read, held(), id, ()),
            Speaks::Timed => {
                let stamp = stamp_of(facts.now_micros);
                write_by_column(self, record, facts, &read.read, held(), id, stamp);
            }
        }
    }

    /// One decision by this table, tried in order: as is where its stages read no affinity; by the
    /// column where the profile is named no row ([`Self::decide_by_column`], in the lent token tree
    /// for token ids with no hash list naming their entry there); in a lent map
    /// ([`Self::decide_in_map`]); in a lent tree the request names its entry in
    /// ([`Self::decide_in_tree`]); else by its naming.
    #[expect(
        clippy::too_many_arguments,
        reason = "the list, the request's facts and its places, the buffers, its entry in each tree and the target its caller takes, its hashes where its making left them out, the pass's test of a holder, the decision's instant, and the decision"
    )]
    fn decide<'p, 'h, 'r, A: Again>(
        &self,
        workers: &[Arc<dyn Worker>],
        facts: &mut RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
        (token_key, text_key): (
            impl FnOnce(usize) -> Option<TokenKey<'p>>,
            impl FnOnce() -> Option<TextKey<'p>>,
        ),
        sends_to: impl Fn(&Target) -> bool,
        hashed: impl FnOnce() -> Option<&'h PromptHashes>,
        kept: &impl Keeps<'r>,
        now: impl FnOnce() -> Instant,
        mut decide: impl FnMut(&mut RequestFacts<'_>, bool) -> Decision,
    ) -> Decision {
        if !self.reads {
            return decide(facts, false);
        }
        if self.cap == 0 {
            // Inside the lent token tree where the request carries no list
            // and names its entry there: nothing is hashed. One that carries
            // its list pays these tests only; the tree path is out of line.
            let unlisted = facts.block_hashes.is_empty() && facts.hash_kind == HashKind::Token;
            if self.column_lent && unlisted {
                if let Some((sent, key)) = self.column_key(token_key) {
                    let decide = |facts: &mut RequestFacts<'_>| decide(facts, false);
                    let tree = (sent, &key);
                    return self
                        .decide_by_column_in_tree(tree, workers, facts, buffers, sends_to, decide);
                }
            }
            // The fill reads the prompt's hashes: ask for the list.
            let whole = hashed().map(|hashes| hashes.over(facts));
            let facts = whole.as_ref().unwrap_or(facts);
            // A column says no cap.
            let decide = |facts: &mut RequestFacts<'_>| decide(facts, false);
            return self.decide_by_column(facts, buffers, sends_to, decide);
        }
        if let Some(placed) = self.placed.as_ref() {
            // A lent map: the entry is asked for once, at a page of one
            // token (the map keys the ids themselves), and no list of hashes.
            // A head's holders are tested ahead of the decision; no cap.
            let lent = token_key(1).map(|key| (placed, key));
            let facts = &*facts;
            let decide = |facts: &mut RequestFacts<'_>| decide(facts, false);
            return self.decide_in_map(
                lent,
                kept.test(),
                now,
                sends_to,
                workers,
                facts,
                places,
                buffers,
                decide,
            );
        }
        // A lent tree: the entry is asked for once, at the tree's page; text has one beside an
        // index that holds a block where no string tree is lent. Kept by kind, so one load reads
        // it.
        let sent = self.sent[sent_slot(facts.hash_kind)].as_deref();
        let keyed = sent.and_then(|sent| Some((sent, token_key(sent.page_size())?)));
        if let Some((sent, key)) = keyed {
            let facts = &*facts;
            let walk = |over: &mut Over<'_, '_>| {
                sent.match_and_insert_with(&key.tokens, |found| {
                    // The marker is no part of the prompt, nor of its size.
                    let (matched, of) = tokens_behind(sent, &key, found);
                    let tree = stated_by(&key, facts.hash_kind, matched, of);
                    over(&found.matched_tenants, tree, self.blocks_of(matched, facts))
                });
            };
            let tree = (walk, sends_to, kept);
            return self.decide_in_tree::<A>(tree, workers, facts, places, buffers, decide);
        }
        // A lent string tree: a request hashed by its text is asked for its
        // entry once.
        let text = facts.hash_kind == HashKind::Text;
        let sent = self.sent_text.as_deref().filter(|_| text);
        if let Some((sent, key)) = sent.and_then(|sent| Some((sent, text_key()?))) {
            let facts = &*facts;
            let walk = |over: &mut Over<'_, '_>| {
                sent.match_and_insert_with(&key.text, |found| {
                    // The match and the key count the marker's chars too. Both counts are sized in
                    // UTF-8 bytes so multi-byte scripts match `TEXT_BYTES_PER_TOKEN` and the
                    // classic gateway's `select_worker_with_text`.
                    let ascii = found.input_char_count == key.text.len();
                    let marker_bytes = if key.marker == 0 {
                        0
                    } else if ascii {
                        key.marker
                    } else {
                        key.text.chars().take(key.marker).map(char::len_utf8).sum()
                    };
                    let of_bytes = key.text.len().saturating_sub(marker_bytes);
                    let chars = found.matched_char_count.saturating_sub(key.marker);
                    let bytes = if chars == 0 {
                        0
                    } else if found.matched_char_count == found.input_char_count {
                        of_bytes
                    } else if ascii {
                        chars
                    } else {
                        bytes_behind(&key.text, key.marker, found.matched_char_count)
                    };
                    let tree = TreeMatch::new(count(bytes), count(of_bytes));
                    over(
                        &found.matched_tenants,
                        tree,
                        self.blocks_of_text(bytes, facts),
                    )
                });
            };
            let tree = (walk, sends_to, kept);
            return self.decide_in_tree::<A>(tree, workers, facts, places, buffers, decide);
        }
        // Ask for the list of hashes where the table's read said the record
        // or the index's lookup reads it (`Self::hashes`).
        let whole = self.hashes.then(hashed).flatten();
        let whole = whole.map(|hashes| hashes.over(facts));
        let facts = whole.as_ref().unwrap_or(facts);
        let read = self.name(facts, places, buffers);
        // A full naming may hide a holder the pass takes: a decision that may be asked again is
        // told its cap is filled where the table leaves the test to its draw and no places are
        // held, so its draw tests the holders; any other is asked after the test.
        let full = buffers.holders.len() >= self.cap;
        let mut decision;
        if A::ASKS && full && self.draw_asks_looked && places.is_none() {
            let named = AffinityRows {
                cap: Cap::Filled,
                ..self.named_rows(buffers)
            };
            decision = decide(
                &mut RequestFacts {
                    named: Some(named),
                    ..*facts
                },
                true,
            );
            // No decision: the draw refused each holder of the naming, or a
            // path asked no filter about one.
            if let Some(tested) = decision.asks_again() {
                let mut capped = |facts: &mut RequestFacts<'_>| decide(facts, true);
                let test = kept.test();
                decision = self.asked_again(tested, facts, places, buffers, test, &mut capped);
            } else {
                self.state_named(&mut decision, named, facts);
            }
        } else {
            // A naming under its cap says nothing of it (`false`): its caller
            // hands the plain decision, and neither it nor this path tests it.
            if full {
                self.name_kept(facts, places, buffers, kept.test(), false);
            }
            let named = self.named_rows(buffers);
            decision = decide(
                &mut RequestFacts {
                    named: Some(named),
                    ..*facts
                },
                false,
            );
            self.state_named(&mut decision, named, facts);
        }
        let (Some(read), Some(record)) = (read, self.record.as_ref()) else {
            return decision;
        };
        // The record takes an entry for a worker it speaks for by the reader it was read by
        // (`Self::recorded`); after a timed read the write states its pick's instant.
        let (kind, reader) = (facts.hash_kind, read.reader);
        let Some(target) = sent_target(&decision, sends_to) else {
            return decision;
        };
        match self.speaks(kind, reader, Some(target.position)) {
            Speaks::No => {}
            Speaks::Plain => {
                let held = buffers.deepest.contains(&target.id);
                write_picked(record, buffers, &read, held, target.id, ());
            }
            Speaks::Timed => {
                let held = buffers.deepest.contains(&target.id);
                let stamp = stamp_of(facts.now_micros);
                write_picked(record, buffers, &read, held, target.id, stamp);
            }
        }
        decision
    }

    /// The decision of a request whose first ask, handed a full index naming said filled
    /// ([`Cap::Filled`]), made none ([`Decision::asks_again`]): the naming is read past the refused
    /// holders ([`Self::name_kept`], `tested`) and the decision asked once more over the rows kept
    /// ([`Cap::ReadPast`]), its pick stated here. The first ask left no pick, claim or step, and
    /// the second takes up its draw, so no value of the request's seed is drawn twice.
    #[cold]
    #[inline(never)]
    fn asked_again(
        &self,
        tested: bool,
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
        kept: &impl Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
        decide: &mut impl FnMut(&mut RequestFacts<'_>) -> Decision,
    ) -> Decision {
        debug_assert!(
            buffers.holders.len() >= self.cap,
            "a naming under its cap asks nothing"
        );
        self.name_kept(facts, places, buffers, kept, tested);
        let named = AffinityRows {
            cap: Cap::ReadPast,
            ..self.named_rows(buffers)
        };
        let mut decision = decide(&mut RequestFacts {
            named: Some(named),
            ..*facts
        });
        debug_assert!(
            decision.asks_again().is_none(),
            "a decision that is asked again is made"
        );
        self.state_named(&mut decision, named, facts);
        decision
    }

    /// The decision of a request inside a lent tree's match past the cap, where the draw of a
    /// decision that may be asked again makes the pass's test ([`Self::draw_asks`]): asked over the
    /// draw, its cap said filled; where it makes none, the match is drawn past the refused holders
    /// ([`Self::sent_kept`]) and it is asked once more over the rows kept ([`Cap::ReadPast`]),
    /// taking up the first ask's draw. The caller states the pick.
    #[cold]
    #[inline(never)]
    fn sent_drawn<'a>(
        &self,
        (sent, blocks, tree): (impl IntoIterator<Item = &'a str>, u32, Option<TreeMatch>),
        (workers, places): (&[Arc<dyn Worker>], Option<&[u32]>),
        facts: &RequestFacts<'_>,
        buffers: &mut Buffers,
        kept: &impl Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
        decide: &mut impl FnMut(&mut RequestFacts<'_>) -> Decision,
    ) -> Decision {
        let decision = decide(&mut RequestFacts {
            named: Some(AffinityRows {
                cap: Cap::Filled,
                ..self.named_with(buffers, tree)
            }),
            ..*facts
        });
        let Some(tested) = decision.asks_again() else {
            return decision;
        };
        self.sent_kept(sent, blocks, workers, facts, places, buffers, kept, tested);
        let decision = decide(&mut RequestFacts {
            named: Some(AffinityRows {
                cap: Cap::ReadPast,
                ..self.named_with(buffers, tree)
            }),
            ..*facts
        });
        debug_assert!(
            decision.asks_again().is_none(),
            "a decision that is asked again is made"
        );
        decision
    }

    /// The rows named into `buffers`, as a decision is handed them in the
    /// affinity column's place, nothing said of their cap ([`Cap::Unsaid`]).
    fn named_rows<'b>(&self, buffers: &'b Buffers) -> AffinityRows<'b> {
        AffinityRows {
            holders: &buffers.holders,
            warming: &buffers.warming,
            thin: self.ruled.thin,
            mean_in_flight: None,
            drawn_idle_peer: false,
            tree: None,
            cap: Cap::Unsaid,
        }
    }

    /// [`Self::named_rows`] with a match's two numbers
    /// ([`AffinityRows::tree`]): the rows of a decision made inside a lent
    /// tree's match ([`Self::decide_in_tree`]) or a lent map
    /// ([`Self::decide_in_map`]), as handed to it and as its pick is stated.
    fn named_with<'b>(&self, buffers: &'b Buffers, tree: Option<TreeMatch>) -> AffinityRows<'b> {
        AffinityRows {
            tree,
            ..self.named_rows(buffers)
        }
    }

    /// States the pick of a decision made over `named` rows ([`state`]),
    /// where the request's own profile reads affinity: one rule for the
    /// table's own naming ([`Self::name`]) and a tree's match
    /// ([`Self::name_sent`]).
    // Each path decides and states in its own place: returned from a function
    // that also decided, a decision over the table's own rows cost a copy.
    fn state_named(
        &self,
        decision: &mut Decision,
        named: AffinityRows<'_>,
        facts: &RequestFacts<'_>,
    ) {
        if self.states {
            state(decision, Feed::Named(named), facts, self.block);
        }
    }

    /// How many of the request's blocks a token tree's match of `tokens`
    /// tokens holds, counted as the stages count ([`blocks_within`]): by the
    /// host's block size, or the spec's where it counted with none. The
    /// tree's page plays no part.
    fn blocks_of(&self, tokens: usize, facts: &RequestFacts<'_>) -> u32 {
        let block = facts.block_size_or(self.block);
        blocks_within(count(tokens), facts.hash_kind, block)
    }

    /// How many of the request's blocks a string tree's match of `bytes`
    /// bytes holds: a request hashed by its text is sized in bytes, in windows
    /// of the size its host counted it with, as the stages count it
    /// ([`RequestFacts::blocks`]).
    fn blocks_of_text(&self, bytes: usize, facts: &RequestFacts<'_>) -> u32 {
        count(bytes) / facts.block_size_or(self.block).max(1)
    }

    /// One decision in a lent tree's match: `walk` hands [`Over`] the workers sent the deepest
    /// prefix, the match's numbers and blocks; the descent writes the request for the first target
    /// the caller sends to, if any (the path is marked used anyway). A draw past the cap is tested
    /// ([`Self::sent_kept`], `sent_drawn`); no record is touched. Where the tree asked for a
    /// worker, a room lent with `kept` ([`Keeps`]) takes the decision and it returns [`undecided`].
    fn decide_in_tree<'w, 'r, A: Again>(
        &self,
        (walk, sends_to, kept): (
            impl FnOnce(&mut Over<'_, 'w>),
            impl Fn(&Target) -> bool,
            &impl Keeps<'r>,
        ),
        workers: &'w [Arc<dyn Worker>],
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
        mut decide: impl FnMut(&mut RequestFacts<'_>, bool) -> Decision,
    ) -> Decision {
        // The pass's keeper of the room it lends, and its test of a row.
        let (hand, kept) = (kept, kept.test());
        // Returned as made and stated where the caller keeps it: stated here
        // first, it was copied once more on its way to the room.
        let mut decide_over =
            |buffers: &mut Buffers, holders: &[TenantId], tree: Option<TreeMatch>, blocks: u32| {
                // A match of anything behind the marker names its workers,
                // as the classic policy makes every tenant of a match a
                // candidate. A match of nothing names nobody.
                let found = tree.is_some_and(|tree| tree.matched > 0);
                let holders = if found { holders } else { &[] };
                let sent = holders.iter().map(|tenant| &**tenant);
                let seen = self.name_sent(sent.clone(), blocks, workers, facts, places, buffers);
                if seen > self.cap {
                    // Past the cap the draw is held to the pass's test: by the draw of a decision
                    // that may be asked again (where the table leaves it the test and no places are
                    // held), else here.
                    if A::ASKS && self.draw_asks && places.is_none() {
                        let (rows, list) = ((sent, blocks, tree), (workers, places));
                        let mut capped = |facts: &mut RequestFacts<'_>| decide(facts, true);
                        return self.sent_drawn(rows, list, facts, buffers, kept, &mut capped);
                    }
                    self.sent_kept(sent, blocks, workers, facts, places, buffers, kept, false);
                }
                decide(
                    &mut RequestFacts {
                        named: Some(self.named_with(buffers, tree)),
                        ..*facts
                    },
                    false,
                )
            };
        let mut decided = None;
        walk(&mut |holders, tree, blocks| {
            let tree = Some(tree);
            // Kept in the keeper's room where one is lent, else in `decided`.
            let decision = hand.keep(&mut decided, || decide_over(buffers, holders, tree, blocks));
            self.state_named(decision, self.named_with(buffers, tree), facts);
            sent_address(workers, decision, &sends_to)
        });
        if hand.took() {
            // The decision is in the keeper's room; the value here states none.
            return undecided();
        }
        // If the tree never asked for the worker, decide here with no holder
        // named and nothing written: the pick states a miss.
        decided.unwrap_or_else(|| {
            let mut decision = decide_over(buffers, &[], None, 0);
            self.state_named(&mut decision, self.named_with(buffers, None), facts);
            decision
        })
    }

    /// One decision inside the lent placement map, `lent` holding the request's entry: named the
    /// live holders of its deepest head the pass keeps (`kept`; a head with none kept is passed, as
    /// the classic policy passes a head of unavailable holders), priced at the whole head
    /// ([`TreeMatch::counted`]); the worker it goes to is written at every boundary it reaches.
    ///
    /// # Invariants
    /// - No entry, another marker, no boundary reached, or a unit for its pages
    ///   ([`TokenKey::page_tokens`]): named nobody, nothing written, `now` not asked.
    /// - `None` keeps the head for the pass, whose soft filter may step aside: a retry that tried
    ///   all is named a holder the hard filters keep, as in the classic policy without KV shedding.
    /// - The test is not the pass: with two soft filters and no worker passing both, the pass's
    ///   first can empty the head before the second steps aside, and no next head is tried.
    /// - Heads are read down to the one kept ahead of the decision, whatever it then does (KV
    ///   pressure, a pin's answer), where the classic policy under KV pressure reads none.
    /// - No pick states a share ([`Self::states`]), as the classic policy observes none under a
    ///   hash index; under [`Self::states_head`] a pick of the head's holder states the head.
    #[expect(
        clippy::too_many_arguments,
        reason = "the map with the request's entry in it, the pass's test of a holder, the decision's instant, the target the caller takes, the list, the request's facts and its places, the buffers, and the decision"
    )]
    fn decide_in_map(
        &self,
        lent: Option<(&Placed, TokenKey<'_>)>,
        kept: &impl Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>,
        now: impl FnOnce() -> Instant,
        sends_to: impl Fn(&Target) -> bool,
        workers: &[Arc<dyn Worker>],
        facts: &RequestFacts<'_>,
        places: Option<&[u32]>,
        buffers: &mut Buffers,
        mut decide: impl FnMut(&mut RequestFacts<'_>) -> Decision,
    ) -> Decision {
        // What the request reaches of the map: its ids behind the marker,
        // and the boundaries at most their number.
        let reached = lent.as_ref().and_then(|(placed, key)| {
            // The map keys token ids: an entry whose pages count other
            // units reaches nothing.
            if key.page_tokens != 0 {
                return None;
            }
            let ids = key.tokens.get(key.marker..)?;
            let marker = match *key.tokens.get(..key.marker)? {
                [] => None,
                [first, second] => Some([first, second]),
                // No marker the map is keyed by.
                _ => return None,
            };
            let reached = placed.boundaries.partition_point(|&end| end <= ids.len());
            let reached = placed.boundaries.get(..reached)?;
            (!reached.is_empty()).then_some((*placed, marker, ids, reached))
        });
        let reached = reached.map(|reached| (reached, now()));
        // Deepest head first; pass over a head with no live holder in the
        // list, or none the decision's own pass keeps. Past the cap only the
        // draw is named and tested (`name_sent`).
        let mut head = None;
        if let Some(((placed, marker, ids, reached), now)) = reached {
            for &end in reached.iter().rev() {
                let key = (end, hash_token_head(marker, &ids[..end]));
                let blocks = self.blocks_of(end, facts);
                let named = live_holders_in(&placed.map, key, now, placed.ttl, |holders| {
                    let sent = holders.iter().map(|holder| holder.worker_url.as_str());
                    self.name_sent(sent, blocks, workers, facts, places, buffers);
                    !buffers.holders.is_empty()
                });
                // The test is asked once the key's guard is let go: it
                // reads the workers' records, and nothing of the map.
                if named == Some(true) && kept(facts, &buffers.holders, true) != Some(None) {
                    head = Some(end);
                    break;
                }
            }
        }
        if head.is_none() {
            self.name_sent(std::iter::empty(), 0, workers, facts, places, buffers);
        }
        let tree = reached
            .map(|((_, _, ids, _), _)| TreeMatch::head(count(head.unwrap_or(0)), count(ids.len())));
        let named = self.named_with(buffers, tree);
        let mut decision = decide(&mut RequestFacts {
            named: Some(named),
            ..*facts
        });
        // A table that took a map states no share (`Self::states` is false),
        // so only `Self::states_head` is tested: under a count that credits a
        // send's remainder, a pick of a worker the head named states the head.
        debug_assert!(!self.states, "the table of a lent map states no share");
        if self.states_head {
            state_head(&mut decision, named);
        }
        if let Some(((placed, marker, ids, reached), now)) = reached {
            if let Some(address) = sent_address(workers, &decision, &sends_to) {
                record_in(&placed.map, marker, ids, reached, address, now, placed.ttl);
            }
        }
        decision
    }

    /// One decision of a profile that reads the column whole, on the road
    /// that reads the list of hashes: the fill, the decision over the
    /// column, and the record's write behind a pick.
    fn decide_by_column(
        &self,
        facts: &RequestFacts<'_>,
        buffers: &mut Buffers,
        sends_to: impl Fn(&Target) -> bool,
        decide: impl FnOnce(&mut RequestFacts<'_>) -> Decision,
    ) -> Decision {
        // The column leaves the buffers while the fill writes the others.
        // A single decision reads by its table's reader.
        let mut column = mem::take(&mut buffers.column);
        let read = self.fill(facts, self.reader, buffers, &mut column, self.column.len());
        let mut decision = decide(&mut RequestFacts {
            affinity: column.rows(),
            ..*facts
        });
        if self.states {
            state(
                &mut decision,
                Feed::Column(column.rows()),
                facts,
                self.block,
            );
        }
        buffers.column = column;
        let (Some(read), Some(record)) = (read, self.record.as_ref()) else {
            return decision;
        };
        let (kind, reader) = (facts.hash_kind, read.read.reader);
        let Some(target) = sent_target(&decision, sends_to) else {
            return decision;
        };
        let held = |buffers: &Buffers| {
            let sent = buffers.column.rows().get(target.position as usize);
            sent.is_some_and(|sent| read.found(sent))
        };
        match self.speaks(kind, reader, Some(target.position)) {
            Speaks::No => {}
            Speaks::Plain => {
                let held = held(buffers);
                write_picked(record, buffers, &read.read, held, target.id, ());
            }
            Speaks::Timed => {
                let (held, stamp) = (held(buffers), stamp_of(facts.now_micros));
                write_picked(record, buffers, &read.read, held, target.id, stamp);
            }
        }
        decision
    }

    /// One decision of a profile that reads the column whole, inside the match of the token tree
    /// lent the place ([`Self::column_tree`]), as a pair's side is decided inside its own
    /// ([`walk_side`]); the pick states its worker's entry where the table states one. No list of
    /// hashes is carried or made, and the record is neither read nor written. Out of line, off the
    /// record's path.
    #[inline(never)]
    fn decide_by_column_in_tree(
        &self,
        (sent, key): (&TokenTree, &TokenKey<'_>),
        workers: &[Arc<dyn Worker>],
        facts: &RequestFacts<'_>,
        buffers: &mut Buffers,
        sends_to: impl Fn(&Target) -> bool,
        mut decide: impl FnMut(&mut RequestFacts<'_>) -> Decision,
    ) -> Decision {
        // The column leaves the buffers for the length of the walk.
        let mut column = mem::take(&mut buffers.column);
        let mut over = |column: &Column| {
            let mut decision = decide(&mut RequestFacts {
                affinity: column.rows(),
                ..*facts
            });
            if self.states {
                state(
                    &mut decision,
                    Feed::Column(column.rows()),
                    facts,
                    self.block,
                );
            }
            decision
        };
        let mut decided = None;
        sent.match_and_insert_with(&key.tokens, |found| {
            // The marker is no part of the prompt.
            let (matched, _) = tokens_behind(sent, key, found);
            let blocks = self.blocks_of(matched, facts);
            self.fill_sent(&found.matched_tenants, blocks, workers, facts, &mut column);
            let decision = decided.insert(over(&column));
            sent_address(workers, decision, &sends_to)
        });
        // If the tree never asked for the worker, decide here over the
        // table's column, and write nothing.
        let decision = decided.unwrap_or_else(|| {
            self.fill_sent(&[], 0, workers, facts, &mut column);
            over(&column)
        });
        buffers.column = column;
        decision
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/overlap/tests.rs"]
mod tests;
