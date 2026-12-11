//! What a decision reads of the prompts its workers hold, from the
//! gateway's own data.
//!
//! The affinity stages of a profile ask two things of a request's pool:
//! which workers hold a leading part of the prompt, and which workers are
//! warming ([`AffinityRows`]). In a gateway's own process the answers live
//! in the gateway's index of its workers' cache events ([`CacheIndex`]) and
//! on the worker objects. [`decide`] names a request's rows from them and
//! hands them to the decision. Under a hash index it can name them from
//! the engine's record of the prefixes it sent too, and write that record
//! where the decision picked, unless a placement map its host lends
//! decides the request (below). Under a tree index a tree the host lends
//! stands in the record's place: a decision that is named its rows reads
//! no record there and writes none (`Table::named_by_record`). A pair
//! decision reads a column a side in the rows' place ([`AffinityFacts`]):
//! the engine's own pair decision fills one from the same data and can
//! write the record behind the pair's pick, under either kind of index
//! (`decide_by_columns`). So can a single decision whose profile
//! is named no row and is handed its column whole. Under a tree index
//! such a single decision that reads sent prefixes is decided inside the
//! token tree its host lends the place, where the model's index holds no
//! block and the request carries no list of hashes
//! (`Table::column_tree`): the tree's match fills its column, and the
//! record is neither read nor written.
//!
//! Behind a single decision the pick states what its first target holds of
//! the request ([`Overlap`]): the worker's entry of the rows the decision was
//! given, whoever named them. No stage is asked for it. It is stated where
//! the request's own profile reads affinity: rows named for a binding's
//! shadow alone state nothing of the live pick. A pair's first decision
//! states the same of its prefill, the first target's worker, from the
//! prefills' column, and nothing of its decode (`state`).
//!
//! A request whose host names its entry in a token tree ([`TokenKey`]) is
//! decided another way where the host lends the tree of the request's place
//! ([`CacheIndexes::token_tree`]) and the model has no index of cache
//! events that holds a block: inside the tree's match ([`TokenTree`]). The
//! match names the workers sent the deepest prefix of the request, and the
//! same descent writes the request for the worker picked. The pick states
//! its first target's entry of the rows the match named, as every other
//! pick states its rows'. The tree is the host's own, the one its policy
//! reads and writes: the engine keeps none. A request its host holds as
//! text is decided the same way inside the host's string tree
//! ([`CacheIndexes::string_tree`], [`TextKey`]), whether or not the model
//! has an index: an index speaks of token blocks.
//! A request whose profile reads its holders in a tree alone
//! (`Table::tree_alone`) can be decided inside a lent token tree's match
//! beside an index that holds a block too. So can a request hashed by its
//! text whose host lends no string tree and names its entry in the token
//! tree (`Table::sent`): no index speaks of text.
//!
//! Under a hash index a single request is decided inside the placement map
//! its host lends ([`CacheIndexes::placement_map`]), by the index crate's
//! own read and write of a head ([`live_holders_in`], [`record_in`]). As a
//! rule it is named the live holders of its deepest head that has one the
//! decision's pass keeps, and the worker it goes to is written at every
//! boundary the request reaches. Such a request reads no index of cache
//! events, no tree and no record.
//!
//! What is kept, and what guards it:
//!
//! - **Once a list of workers** ([`PoolAffinity`]): each worker's number in
//!   the model's index, what the index held for it and when it was
//!   admitted, and the list's warming rows by the profile's own ruling
//!   ([`WarmUpRule`]), none while the model's index holds no block and
//!   none under a tree index for a reader of its holders in a tree
//!   alone. It is
//!   a ruling read from the index and the worker
//!   objects, never a copy of a worker's health or load. One decision reads
//!   it again once its second is up, once the index handed one of its
//!   numbers on to another worker, or once the index's word of holding a
//!   block moved, behind one atomic flag, and swaps it in by pointer. A
//!   decision loads the pointer and writes no shared word.
//! - **Once a model** ([`Affinity`]): the record of the prefixes sent to the
//!   workers the index does not speak for, and to every worker by a request
//!   hashed by its text or decided by a profile that reads sent prefixes
//!   alone ([`PrefixPredictor`]), behind one reader-writer
//!   lock. A naming takes it as a reader, and only where the record speaks
//!   for a worker of the list on its request. Under a tree index a naming
//!   reads none of it and writes none (`Table::named_by_record`): a
//!   column's fill can read it there, and the pick behind that fill can
//!   write it. A pick's write is made behind the
//!   blocks its naming found its worker to hold, sixteen blocks a turn, each
//!   turn by a try: a turn that meets a held lock ends the write there, so a
//!   pick waits for nobody. Its thread keeps the rest. It can read it
//!   beside the record at a later read of its own, and it writes it on only
//!   where it comes to a record's write again, whether or not the pick
//!   there adds a block (`Waiting`). The map of the records
//!   is behind a mutex that only the read of a list's table, a change of
//!   membership and the timer's sweep take.
//! - **Once a thread**: the buffers a naming writes into, and the writes
//!   of a record that met a held lock, eight at most. A decision allocates
//!   nothing once they have grown, but what a tree's own match and write
//!   allocate, what the record's own write and sweep allocate, what a
//!   placement map's write keeps for a holder its head did not hold, what
//!   the host allocates to name the request's entry, the list of a prompt
//!   that is hashed, and the buffers of a decision asked for from inside
//!   another on its thread.
//!
//! No decision holds a lock across its stages: the naming ends before the
//! decision runs, and the record is written after it answered. A decision
//! inside a tree's match runs between the tree's read and its write, which
//! hold no lock across it. So does one inside a placement map: a head's
//! guard is held while its holders are named, and let go ahead of the
//! pass's test of them and of the decision.
//!
//! One decision takes a lock of another module inside the naming: a held
//! request that its admission's load limits size by its estimate takes its
//! admission step there (`deepest`, the module `hold`), and that step may
//! take the lock of the file of tickets. It is taken under no lock of
//! this module, by the paragraph above, and the file takes none of these.
//!
//! [`WarmUpRule`]: crate::engine::WarmUpRule

use std::{
    cell::{Cell, OnceCell, RefCell},
    fmt,
    hash::BuildHasher,
    mem,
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
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};
use smg_worker::identity::basic::Worker;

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

/// How long a list's table stands before one decision reads it again, in
/// microseconds. One whose numbers the index handed on, or whose index's
/// word of holding a block moved, is read again before that
/// ([`Table::stands_by_index`]).
const TABLE_STANDS_MICROS: u64 = 1_000_000;

/// The index numbers a table maps. An index hands its numbers out from zero
/// and takes them back when a worker leaves, so a number at or past this
/// one is a worker the table reads as not in the index.
const NUMBERS: usize = 1 << 16;

/// The stream of a decision's seed the cut of the holders is drawn from.
const HOLDERS_STREAM: u64 = 0x3c6e_f372_fe94_f82b;

/// The stream the cut of the warming rows is drawn from.
const WARMING_STREAM: u64 = 0xa54f_f53a_5f1d_36f1;

/// The stream a naming's second read is drawn from ([`Table::name_kept`]),
/// apart from the holders' own: the second read draws other rows of the
/// depth its cap cuts, and asks one depth's holders in an order of its own.
const SECOND_READ_STREAM: u64 = 0x510e_527f_ade6_82d1;

/// How many caps of holders a naming reads once more, where the pass
/// refuses every holder of a full cap. With the first naming five caps of
/// holders are asked at most, and past them the first naming stands.
const MORE_CAPS: usize = 4;

/// The place of `key`, a holder's number or its row, in the order a second
/// read asks the holders of one depth: a value of `seed`'s stream for it.
fn drawn(seed: u64, key: u32) -> u64 {
    Draw::new(seed ^ u64::from(key)).next_u64()
}

/// A value under `under` from the draw's stream.
fn below(draw: &mut Draw, under: u32) -> u32 {
    ((u128::from(draw.next_u64()) * u128::from(under)) >> 64) as u32
}

/// One model's index of cache events as its host keeps it: what a naming
/// reads of it. A gateway implements it for the index its workers' event
/// streams write.
pub trait CacheIndex: Send + Sync {
    /// The index's own number of the worker at `address`. `None` while the
    /// index holds no place for the worker. A host makes the place where
    /// the worker's stream of cache events is opened, or where the worker's
    /// record first asks for those events: in either case ahead of the
    /// worker's first block, so a number says nothing of what was heard.
    fn worker_number(&self, address: &str) -> Option<u32>;

    /// How many times the index gave a number one worker handed back to the
    /// next worker that asked for one. A list's table reads it ahead of the
    /// numbers and is read again once it moved, and a lookup it moved under
    /// names nobody: a number that changed hands never names its former
    /// worker. The default is an index that hands no number out twice.
    fn numbers_reused(&self) -> u64 {
        0
    }

    /// Whether the index holds a block for any worker. A list's table reads
    /// it ahead of the numbers, reads an index that holds none as no index,
    /// and is read again once the word moved: a decision asks it where it
    /// takes the list's table, so the answer must cost as little as a
    /// count's read. The default is an index that holds one, which is the
    /// word of a host that hands no index while its index is empty
    /// ([`CacheIndexes::index`]).
    fn holds_a_block(&self) -> bool {
        true
    }

    /// How many blocks the index holds for the worker of `number`.
    fn worker_blocks(&self, number: u32) -> usize;

    /// The deepest holders of a request. `block_hashes` are the request's
    /// token blocks from its first, each `block_size` tokens. Of the workers
    /// `within` names, a bit a number, that hold a leading part of the
    /// request, at most `cap` go to `kept`, which is emptied first: each
    /// with the count of leading blocks it holds, in no order. Every worker
    /// of a depth that fits whole is kept, from the deepest down, and of the
    /// depth the cap cuts as many as fit, drawn by `below`, which is asked
    /// for a value under its argument.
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

/// The chain index itself. A host that keeps more beside its index (the
/// cache groups of a hybrid engine) implements the trait for its own type.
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
/// groups beside its chain index.
///
/// On a fleet with no worker that keeps groups the chain index keeps the
/// deepest holders itself, and nothing is allocated. Where a worker keeps
/// cache groups, every holder's depth is first lowered to what its groups
/// can serve ([`kv_index::WorkerGroups::cap`]), a holder lowered to nothing
/// leaves, and the deepest are kept after.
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

/// [`deepest_within_groups`] over holders a host scored by an index of its
/// own: each of `holders` is a worker's number and the count of leading
/// blocks it holds. Those `within` names go to `kept`, which is emptied
/// first. Each is lowered to what its groups can serve, and the deepest are
/// kept.
///
/// Built under `test-util` alone: the package's own cases turn the feature
/// on, and so does a host for its cases over a reference index of its own.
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
    /// The calling thread's own list for a request's chain of prefix
    /// hashes, taken for one lookup and put back behind it: the chain
    /// allocates nothing once the list has grown to the depth of the
    /// thread's deepest holder.
    static PREFIXES: Cell<Vec<SequenceHash>> = const { Cell::new(Vec::new()) };
}

/// Lowers each holder of `kept` to what its cache groups can serve, where
/// the host's workers keep `groups`, and keeps the deepest, at most `cap`.
///
/// The request's chain of prefix hashes is made from its block hashes in
/// the calling thread's own list ([`PREFIXES`]), no further than the depth
/// of the deepest holder with a group view: no view reads the chain past
/// its holder's depth.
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
            // A holder's groups read the chain no further than its depth.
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
/// lookup does: every holder of a depth that fits whole, from the deepest
/// down, and of the depth the cap cuts as many as fit, each as likely as
/// another by `below`, which is asked for a value under its argument.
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
    /// The index of `model`, the model id its workers registered under.
    /// `None` where no worker of the model streams cache events. An index
    /// that holds no block is read as none: a request is then decided by
    /// the host's token tree, where it lends one ([`Self::token_tree`]).
    /// A host says so in one of two ways. It hands the index whenever the
    /// model has one, and the index answers whether it holds a block
    /// ([`CacheIndex::holds_a_block`]): a list's table is read again by
    /// the first decision that finds the word moved, so a model's first
    /// block and its last block's leaving decide from that table on. Or
    /// it hands none while the index holds no block and keeps the word's
    /// default: the engine then learns of either with the list's next
    /// table, up to a second later. An index that holds a block decides a
    /// single request of token ids alone where a prefix stage of its
    /// profile reads cache events: no record of sent prefixes is read or
    /// written for it. Under a hash index a table that takes the host's
    /// placement map ([`Self::placement_map`]) asks for no index. Under a
    /// tree index it names no holder to a decision that is named its rows
    /// under a profile that reads its holders in a tree alone: a scorer of
    /// the profile reads sent prefixes, and no stage of it reads a
    /// request's holders from the cache events. This question is asked all
    /// the same where a table is read for such a decision over a list that
    /// holds a worker, and an index that holds a block answers its
    /// workers' numbers and their sizes there. The lookup of a request's
    /// holders alone is not made for such a decision
    /// ([`CacheIndex::deepest_into`]). That profile's token tree is asked
    /// for beside the index ([`Self::token_tree`]).
    fn index(&self, model: &str) -> Option<Arc<dyn CacheIndex>>;

    /// The size of one cache block of `model` in tokens, as its workers'
    /// events taught it. `None` where the host knows none.
    fn block_size(&self, model: &str) -> Option<u32>;

    /// The host's own token tree of the prompts sent to the workers that
    /// serve `model` at `phase`: the tree its policy reads and writes for
    /// such a request, with a worker a tenant by its address. A request
    /// whose host names its entry ([`TokenKey`]) is decided inside this
    /// tree's match, which writes the request for the worker picked. The
    /// engine calls the match alone: the host bounds the tree and takes a
    /// worker that left out of it. A host with no policy that keeps such a
    /// tree can take the crate's owner for both
    /// ([`LentTrees`](crate::engine::LentTrees)). A host never makes a tree
    /// for the engine alone where it has one. It is asked for under a tree
    /// index alone: where the model has no index that holds a block, and
    /// beside one for a profile that reads its holders in a tree alone
    /// ([`Self::index`]). Beside an index that holds a block a host that
    /// lends no string tree ([`Self::string_tree`]) is asked for it too,
    /// for a single request: one hashed by its text whose host names its
    /// entry is decided inside it there, and one of token ids is the
    /// index's. A list's table asks at its read, at a side's phase too.
    ///
    /// A PAIR'S SIDES, A TREE A SIDE. The tree lent for the prefill phase
    /// is of the prompts sent to the model's prefills, and the one for the
    /// decode phase of those sent to its decodes: each side of a pair
    /// whose own profile reads sent prefixes is decided inside its own
    /// tree, for a request hashed by token blocks whose host names its
    /// entry, where the model's index holds no block. That side's match
    /// fills the side's column and stores the request for the side's
    /// worker of the first target its caller sends to. The record of sent
    /// prefixes is neither read nor written for it. The sides answer
    /// apart: a side lent no tree reads the record, as both do under a
    /// host that lends none. The entry is asked for once a decision, by
    /// the page of the first side that holds a tree, the prefills' ahead
    /// of the decodes' ([`RequestMaker::token_key`]). So a host makes its
    /// two trees of one page: of two pages the side asked second reads
    /// the record. A host lends a side's tree from its start: where a
    /// list's earlier table was lent none, the one decision that reads
    /// the first table lent one is decided by the record still.
    ///
    /// A DECISION HANDED ITS COLUMN WHOLE. A request asked alone whose
    /// profile is named no row and reads sent prefixes is decided inside
    /// the tree lent for its place the same way: a request of token ids
    /// that carries no list of block hashes and whose host names its
    /// entry, where the model's index holds no block. The match fills its
    /// column and stores the request for the worker of the first target
    /// its caller sends to. The record of sent prefixes is neither read
    /// nor written for it. A request that carries its list of hashes is
    /// read by that list, in the record, and so is every other request of
    /// such a profile. The two roads do not see each other's sends: a host
    /// hands its list for every request of a place, or for none. At a
    /// side's phase the tree is the side's own: the request and the pair's
    /// side each read there what the other sent.
    ///
    /// `None`, the default, where the host keeps none: no request is then
    /// decided inside a token tree. This question lends the one tree a
    /// tokenized request reads, and [`Self::string_tree`] the one a request
    /// of text reads where its host holds the text. A host that holds none
    /// can name such a request in this tree, by ids of its own making
    /// ([`TokenKey::page_tokens`]).
    ///
    /// [`RequestMaker::token_key`]: crate::engine::RequestMaker::token_key
    fn token_tree(&self, model: &str, phase: Phase) -> Option<Arc<TokenTree>> {
        let _ = (model, phase);
        None
    }

    /// The host's own string tree of the prompts sent as text to the
    /// workers that serve `model` at `phase`: the tree its policy reads and
    /// writes for a request that holds no token ids, with a worker a tenant
    /// by its address. A request hashed by its text whose host names its
    /// entry ([`TextKey`]) is decided inside this tree's match, as a
    /// tokenized one is inside the token tree's, and the host keeps the
    /// tree the same way. Under a tree index it is asked for whatever
    /// [`Self::index`] answers: an index of cache events speaks of token
    /// blocks, and says nothing of a request of text. A pair's side walks
    /// no string tree: a pair's request of text reads the record of sent
    /// prefixes on both sides, whatever the host lends. `None`, the
    /// default, where the host keeps none: no request is then decided
    /// inside a string tree, and beside an index that holds a block the
    /// host is asked for its token tree in this one's place
    /// ([`Self::token_tree`]).
    fn string_tree(&self, model: &str, phase: Phase) -> Option<Arc<StringTree>> {
        let _ = (model, phase);
        None
    }

    /// The host's own placement map of the workers that serve `model` at
    /// `phase`: for each head of a prompt at a boundary, the workers it was
    /// sent to within the time to live, named by their addresses. It is the
    /// map the host's policy reads and writes under a hash index. Where the
    /// document's index of the model is of that kind ([`IndexKind::Hash`]),
    /// a request whose host names its entry ([`TokenKey`]) is decided
    /// inside this map: as a rule it is named the live holders of its
    /// deepest head that has one the decision's pass keeps, and the worker
    /// it goes to is written at every boundary the request reaches. Two
    /// things bend the rule. A head with more rows of the list than the
    /// profile's cap is named a draw of them. And where the pass alone can
    /// say which rows stay, a head stands as named. The entry is asked for
    /// at a page of one token: the map is keyed by the ids themselves,
    /// behind the two ids of a partition's marker where the request has
    /// one ([`hash_token_head`]). A request whose host names no entry, and
    /// an entry whose marker is neither two ids nor none, is named nobody
    /// and writes nothing: a host that lends the map names the entry. The
    /// engine reads and writes the map alone: the host makes it, sweeps it
    /// and takes a worker that left out of it. The crate's owner of lent
    /// trees does the three for a host that takes it
    /// ([`LentTrees`](crate::engine::LentTrees)).
    ///
    /// The engine asks for the map once a table of the place, where the
    /// place's profile reads who a prompt was sent to and is named rows
    /// under a cap. It asks at the single phase alone ([`Phase::Single`]):
    /// a side of a pair, and a request asked alone at the prefill, the
    /// decode or the encode phase, are asked for no map and are decided as
    /// under a host that lends none. Where the host lends it, the engine
    /// asks for no index of cache events of the model ([`Self::index`]) and
    /// keeps no record of its own for the place. `None`, the default,
    /// where the host keeps none: the engine then keeps its own record of
    /// sent prefixes, keyed at the document's boundaries.
    ///
    /// So under a host that lends it, the map serves the single phase and
    /// the engine's record every other phase, and neither reads what the
    /// other holds. A prompt sent at the single phase and again alone at
    /// another, over the same workers, can then go to another worker.
    /// Under a host that lends no map, the phases that read a record of
    /// the model read one.
    ///
    /// A head's holders are named under the guard of the head's key: each
    /// named row's worker is asked for its address there, as inside a lent
    /// tree's match. A worker whose address reads the map there waits on
    /// that guard without end: a host's worker must not. The pass's test
    /// of a holder and the write run with the guard let go.
    ///
    /// A decision reads and writes the map at its own instant. Of two that
    /// end out of order, the one that writes last leaves its instant as a
    /// holder's last touch, though it is the earlier one: the classic
    /// policy's write does the same.
    fn placement_map(&self, model: &str, phase: Phase) -> Option<Arc<PlacementMap>> {
        let _ = (model, phase);
        None
    }
}

/// What the engine keeps for the affinity stages across decisions: the
/// host's indexes of cache events, and its own record of the prefixes it
/// sent, one a model.
#[derive(Default)]
pub struct Affinity {
    indexes: OnceLock<Arc<dyn CacheIndexes>>,
    /// The record of sent prefixes of each model, by the id a list's first
    /// worker lists the model under. Locked where a list's table is read, at a
    /// change of membership and at the timer's sweep: never by a decision's naming
    /// or its write, which hold their record by the list's table. A write
    /// a thread keeps holds its record itself ([`Waiting`]).
    records: Mutex<FxHashMap<Box<str>, Arc<PrefixRecord>>>,
    /// How many times a table took a record of the map
    /// ([`Self::record_of`]). Written under the map's mutex.
    taken: AtomicU64,
    /// What the records that left the map had left out
    /// ([`Self::left_out`]). Written under the map's mutex.
    left_out: AtomicU64,
    /// Where the next record made begins its count of leaves: past the
    /// count of every record that left the map, so a write reads the count
    /// its naming read in no record made since. Written under the map's
    /// mutex.
    left_past: AtomicU64,
    /// How many leaves were told ([`Self::leaves`]), each counted ahead of
    /// its records' own counts.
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
    /// host's start. A later call is ignored. An engine handed none reads
    /// every worker as publishing no cache events.
    pub fn set_indexes(&self, indexes: Arc<dyn CacheIndexes>) {
        // The first hand-over stands.
        drop(self.indexes.set(indexes));
    }

    /// The size of one cache block of `model` in tokens, as the host's
    /// indexes know it: what a prompt of the model is hashed by. `None`
    /// where they know none, and the document's size serves.
    pub fn block_size(&self, model: &str) -> Option<u32> {
        self.indexes.get()?.block_size(model)
    }

    /// How many leaves the records were told ([`Self::forget`],
    /// [`Self::keep`]): read ahead of an answer that [`decide_behind`] is
    /// handed.
    pub(super) fn leaves(&self) -> u64 {
        self.leaves.load(Ordering::Relaxed)
    }

    /// A worker left the pool, was replaced, or joins with no leave told
    /// ahead: every record of sent prefixes forgets it. Takes the records'
    /// map and, for a record that holds the worker, that record's lock as
    /// a writer.
    pub fn forget(&self, worker: WorkerId) {
        self.leaves.fetch_add(1, Ordering::Relaxed);
        for record in self.records.lock().values() {
            record.forget(worker);
        }
    }

    /// The workers that stand, said whole behind a read of the host's
    /// registry: every record forgets each worker it holds a place for
    /// that is not among them, so a worker whose leave was never told
    /// keeps no place. Takes what [`Self::forget`] takes. A store that
    /// took its membership whole says them too.
    pub(super) fn keep(&self, standing: &[WorkerId]) {
        self.leaves.fetch_add(1, Ordering::Relaxed);
        let standing: FxHashSet<WorkerId> = standing.iter().copied().collect();
        for record in self.records.lock().values() {
            record.keep(&standing);
        }
    }

    /// The records no list may read again, for the follow of a host's
    /// registry: each one the map alone holds that holds a worker's place,
    /// under a model `stated` says none of the follow's workers states as
    /// its own, with the number of its last taking. A list keeps its
    /// record under a model its first worker lists (the id of the card
    /// that answers to the request's name, else its first model), so no
    /// list reads a record whose model no worker that stands lists. The
    /// follow asks its registry of each ahead of [`Self::let_go`].
    pub(super) fn unstated(&self, stated: impl Fn(&str) -> bool) -> Vec<(Box<str>, u64)> {
        let mut records = self.records.lock();
        let unstated = records.iter_mut().filter_map(|(model, record)| {
            let record = Arc::get_mut(record)?;
            record.predictor.get_mut().held().next()?;
            (!stated(model)).then(|| (model.clone(), *record.taken.get_mut()))
        });
        unstated.collect()
    }

    /// The records named by [`Self::unstated`] leave the map with their
    /// places: each one the map alone still holds that no table took since
    /// it was named. The model's next table read makes a fresh record, as
    /// behind a sweep ([`Self::sweep`]), and what a record left out stays
    /// in the total ([`Self::left_out`]).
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
        // Freed once the mutex is given back, as at a sweep.
        drop(records);
    }

    /// Counts the records that left the map, under its mutex: what they
    /// had left out stays in the total ([`Self::left_out`]), and the next
    /// record made begins its count of leaves past theirs
    /// ([`Self::left_past`]).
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

    /// The work the records left waiting, a bounded step of each: the
    /// placements of workers that left, and the blocks past a bound that
    /// came down. For the engine's timer. A record a decision holds is
    /// passed over.
    ///
    /// A record leaves the map here once the map alone holds it and it
    /// holds no worker's place: no list's table reads it, no thread keeps
    /// a write for it, and every worker it was written for was forgotten.
    /// So a model's record goes behind its last worker, and a record with
    /// no placement yet can go between two tables of its list. The model's
    /// next table read makes a fresh record, whose count of leaves begins
    /// past this one's: a pick named from a record that left writes
    /// nothing, as behind a leave. An entry is a prediction, and the next
    /// request of the prefix writes it.
    ///
    /// A write a thread keeps holds its record until the thread writes it
    /// on behind a pick, or until the thread ends. The record stays in the
    /// map that long and is stepped here like any other, so its placements
    /// of workers that left still go.
    pub fn sweep(&self) {
        let mut records = self.records.lock();
        // Nobody takes a record from the map but by a clone under this
        // mutex, so one the map alone holds is read by no table, written
        // by no pick and kept by no thread.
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
        // What left is freed once the mutex is given back, so the read of a
        // list's table waits for no free.
        drop(records);
    }

    /// How many picks' prefixes the records left out in whole or in part,
    /// every model's together, those of the records that left the map among
    /// them: a write that meets a held record waits for nobody and is kept
    /// by its thread, and one the thread no longer keeps is left out. For a
    /// host's own count beside its count of decisions, never for a decision.
    pub fn left_out(&self) -> u64 {
        let records = self.records.lock();
        let left_out = |record: &Arc<PrefixRecord>| record.left_out.load(Ordering::Relaxed);
        self.left_out.load(Ordering::Relaxed) + records.values().map(left_out).sum::<u64>()
    }

    /// The record of `model`, made at its first asking with its keys at
    /// `boundaries` ([`PrefixRecord::boundaries`]) and held to the
    /// placements `max_size` tokens make at `size` tokens a block, the size
    /// the list's first worker is hashed by. A record a list reads from
    /// `behind` its first worker's first model is read by lists of other
    /// first models and other sizes: it is held by the smallest size asked
    /// ([`PrefixRecord::hold`]). A record of the model that is keyed
    /// another way leaves the map as one let go ([`Self::let_go`]): keys
    /// at boundaries are no run of blocks, so neither kind reads what the
    /// other wrote. The tables and the writes that hold it keep it.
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
            // The number of this taking, which no other taking of the map
            // has: a record made anew under its model never reads as the
            // one that left.
            let taken = self.taken.fetch_add(1, Ordering::Relaxed) + 1;
            record.taken.store(taken, Ordering::Relaxed);
            (record, gone)
        };
        // Outside the map's mutex: a record that left is freed, as at a
        // sweep, and a bound that moved takes the record.
        drop(gone);
        record.hold(size, behind, bound);
        record
    }
}

/// One model's record of the prefixes sent to its workers the index does
/// not speak for, and to every worker by a request hashed by its text or
/// decided by a profile that reads sent prefixes alone
/// ([`Table::recorded`]), shared by every deciding thread.
struct PrefixRecord {
    predictor: RwLock<PrefixPredictor>,
    /// The boundaries the record's keys lie at, a hash index's
    /// ([`Table::fold_keys`]); none where they are one a block. A table
    /// keyed another way takes a record of its own
    /// ([`Affinity::record_of`]).
    boundaries: Option<Box<[u32]>>,
    /// The record's bound as the last table set it: a table's read takes
    /// the record, which the deciders hold, only where the bound moved.
    bound: AtomicUsize,
    /// The block sizes the record's lists asked it with, which hold its
    /// bound once a list read it from behind its first model. Such a
    /// record is read by lists hashed at different sizes: held by the
    /// size of each, its bound would follow which worker heads a list.
    /// One table's read at a time takes them, to size the record
    /// ([`Self::hold`]).
    sizes: Mutex<Sizes>,
    /// Work waits for a sweep: a worker left, or the bound came down.
    sweeping: AtomicBool,
    /// How many leaves were told, counted on from where the map's records
    /// before this one stopped ([`Affinity::left_past`]). Written under the
    /// record's guard, a reader's where the leave takes no place out: a
    /// write in parts stops where it moved since its naming.
    left: AtomicU64,
    /// How many writes ended before the request's last block: a turn of
    /// theirs met a held lock, and their thread kept them no longer
    /// ([`Waiting`]). Written for such a write alone, so a pick that
    /// records whole writes no shared word for it.
    left_out: AtomicU64,
    /// The number of the last taking of the record by a table, among
    /// every taking of the map ([`Affinity::record_of`]): written under
    /// the map's mutex and by a table's read alone. A record named as one
    /// no list reads again stays where a table took it since, and a
    /// record made anew under its model is not the one named
    /// ([`Affinity::let_go`]).
    taken: AtomicU64,
}

/// The word of a reader of the record of sent prefixes: what the record's
/// rule answers it by ([`Table::speaks`]). A reader no prefix stage of
/// which reads cache events reads sent prefixes alone. A reader that reads
/// cache events too reads under no accounting time, or under one: its
/// profile's prefix stage writes `accounting_ttl_ms` above zero, under a
/// tree index, for a model whose index of cache events holds a block. One
/// word of 32 bits says which, so the rule asks it at the one test it
/// asked the word of a reader of sent prefixes alone at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reader(u32);

impl Reader {
    /// A reader that reads cache events too, under no accounting time.
    const EVENTS: Self = Self(0);
    /// A reader that reads sent prefixes alone.
    const ALONE: Self = Self(u32::MAX);
    /// The longest accounting time, in milliseconds: half the range of a
    /// stamp's clock, about 12.4 days. A stamp inside a time is then told
    /// from a later one by the clock's wrap
    /// ([`PrefixPredictor::record_stamped`]).
    const LONGEST: u32 = (1 << 30) - 1;

    /// The word of a profile over a list: `alone` where it reads sent
    /// prefixes alone, else its accounting time of `within` milliseconds
    /// where that is above zero and the time is read (`timed`), else the
    /// word of a reader of cache events.
    fn of(alone: bool, within: u32, timed: bool) -> Self {
        match (alone, timed) {
            (true, _) => Self::ALONE,
            (false, true) => Self(within.min(Self::LONGEST)),
            (false, false) => Self::EVENTS,
        }
    }

    /// Whether the reader reads sent prefixes alone.
    const fn alone(self) -> bool {
        self.0 == u32::MAX
    }

    /// Whether the record speaks to the reader for every worker of its
    /// list on a request hashed by token blocks: a reader of sent prefixes
    /// alone, and one under an accounting time.
    const fn hears_every_worker(self) -> bool {
        self.0 != 0
    }

    /// Whether the reader reads under an accounting time.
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

/// The stamp a write of the record states: the instant of its pick in
/// milliseconds, behind a read under an accounting time, and nothing
/// behind any other read. A write that states none is the unit's: its code
/// holds no line of a stamp, and its call hands none on.
trait Stamp: Copy {
    /// The stamp, where the write states one.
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

/// The stamp of a write its thread kept behind a held lock ([`Waiting`]):
/// the instant of its own pick, older than the write. A block another
/// write stamped since keeps the later stamp.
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
    /// The leading keys of the request the record holds for a worker of
    /// the list: the depth its deepest holders were sent. A key is a block
    /// of the request, and under a hash index a boundary of the view the
    /// request reaches ([`Table::fold_keys`]).
    blocks: u32,
    /// Those keys in blocks of the request, as a stage counts a sent
    /// prefix: their count, and under a hash index the depth of the
    /// deepest boundary among them ([`Table::depth_of`]).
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
    /// The reader's word the record was read by ([`Table::speaks`]). The
    /// pick's write asks the rule by the same word, so a write follows its
    /// read.
    reader: Reader,
}

/// The decision clock in milliseconds, as a write states it and a read
/// asks by it. A block's stamp keeps its low 31 bits, so the two wrap
/// alike ([`PrefixPredictor::record_stamped`]).
const fn stamp_of(now_micros: u64) -> u32 {
    (now_micros / 1_000) as u32
}

/// What the fill of a column read of the record of sent prefixes
/// ([`column()`]). The write behind the pick made over that column stands on
/// it ([`record_by_column`]).
#[derive(Clone, Copy, Debug)]
struct PrefixRead {
    read: RecordRead,
}

impl PrefixRead {
    /// Whether the fill found the worker of `entry`, an entry of the column
    /// it wrote, among those sent the request's deepest block: it wrote
    /// that depth into the entry of each of them, however many they are.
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

    /// Holds the record to `bound` placements. A lower bound forgets
    /// nothing here: the next writes and sweeps take the oldest blocks out.
    fn bound_to(&self, bound: usize) {
        if self.bound.swap(bound, Ordering::Relaxed) != bound {
            self.predictor.write().set_bound(bound);
            self.sweeping.store(true, Ordering::Relaxed);
        }
    }

    /// Holds the record to the placements `bound` makes of the block size
    /// a list asks with: `size` while every list reads the record under
    /// its first model, as its bound always was; the smallest size asked
    /// since the record was made, by the lists ahead too, once a list read
    /// it from `behind` its first model. That size does not rise while the
    /// record lives. The size is picked and the bound set under one lock:
    /// a list that picked ahead of a smaller size sets no bound behind it.
    fn hold(&self, size: u32, behind: bool, bound: impl Fn(u32) -> usize) {
        let mut sizes = self.sizes.lock();
        sizes.smallest = sizes.smallest.min(size);
        sizes.shared |= behind;
        let size = if sizes.shared { sizes.smallest } else { size };
        self.bound_to(bound(size));
    }

    /// Counts the leave also where the record holds no place for `worker`:
    /// a pick named ahead of the leave would give the worker its first
    /// place, and its write stops where the count moved. The count moves
    /// under the guard that reads or clears the place, so no read pairs
    /// the count behind a leave with the place ahead of it.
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

    /// Forgets every worker the record holds a place for that is not in
    /// `standing` ([`Self::forget`]), and counts one leave ahead of them: a
    /// worker `standing` names no more may be under its first pick.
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

    /// Whether a pick behind `read` is a repeat, which records nothing of
    /// its request: by `read` the record holds the whole request for the
    /// picked worker, its end used at this tick. While that still stands
    /// a write would add no block and move no tick: it would make that
    /// end the newest of the record's list again, which can change the
    /// block that leaves next at the record's bound. A repeat gives that
    /// up. `held` says the naming found the picked worker among those
    /// sent the request's deepest block.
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

    /// Records the request of `keys` as sent to `target`, on from its first
    /// `done` blocks, behind a naming that read the record at `tick` with
    /// `left` leaves told. Not for a repeat ([`Self::repeats`]).
    ///
    /// It takes the lock sixteen blocks a turn, each turn by a try, and
    /// waits for no thread. A turn that meets a held lock ends the write
    /// there and returns how many leading blocks stand: the thread keeps
    /// the rest, and writes on only where it comes to a record's write
    /// again ([`Waiting`]). `None`
    /// where nothing is left to write: the request stands whole, or a
    /// worker left since the naming, and the record gives no place to a
    /// worker told gone. A turn that meets the lock held asks for such a
    /// leave too: a thread keeps no write that can write nothing.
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
            // What the target holds as the turn begins is `done`: the
            // naming's depth or where a kept write stood, then the turns
            // before this one.
            let end = (done + Self::SLICE).min(keys.len());
            let Some(mut predictor) = self.predictor.try_write() else {
                // Asked where the lock is met held, and at no other turn: a
                // stale write handed back from here would be kept by its
                // thread, in a place of a write that can stand.
                return (self.left.load(Ordering::Relaxed) == left).then_some(done);
            };
            // Under the lock the count is the one the record stands by.
            if self.left.load(Ordering::Relaxed) != left {
                return None;
            }
            // A write behind a read under an accounting time states its
            // pick's instant: each block it stands on or makes takes it,
            // but a block stamped later than a kept write's pick.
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
/// list: its table, the flag of the one decision that reads the table
/// again, and the list's word of a side's trees.
#[derive(Default)]
pub struct PoolAffinity {
    table: ArcSwapOption<Table>,
    /// A decision is reading the table again. The others decide by the
    /// table that stands.
    reading: AtomicBool,
    /// Whether a pair's side over the list may be decided inside a token
    /// tree its host lends ([`Self::sides_may_walk`]): zero, not known,
    /// until a table of the list is read, then no ([`NO_TREE`]) until a
    /// table finds the side such a tree, and yes from there on
    /// ([`A_TREE`]).
    trees: AtomicU8,
    /// What is kept of the list for each later set of rows the document's
    /// profiles read ([`Self::of_rows`]): made empty at the first request
    /// of such a set, and never made under a document that names none.
    later: OnceLock<Box<[PoolAffinity]>>,
    /// Whose words the table is read by: zero for the list's own table,
    /// read by its model's, and a later set's word for that set's.
    by: u16,
}

/// A list's word of its side's trees ([`PoolAffinity::trees`]): the list's
/// tables found its side no token tree to be decided inside. Under it
/// stands zero, the word of a list no table of which was read yet.
const NO_TREE: u8 = 1;
/// A table of the list found its side a token tree to be decided inside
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
/// ([`CacheIndexes::placement_map`]), with what the document says of it.
struct Placed {
    map: Arc<PlacementMap>,
    /// The document's boundaries, in tokens, ascending.
    boundaries: Box<[usize]>,
    /// How long a holder lives in the map: the model's `ttl_s`.
    ttl: Duration,
}

/// One list of workers as the affinity stages' rows are named from it, for
/// the decisions of one model and phase: read in one pass over the list and
/// standing for a second, or until the index hands one of its numbers on
/// or its word of holding a block moves ([`Self::stands_by_index`]). It
/// holds what the index and the worker objects said at its read, as a
/// ruling: who the index speaks for, and who warms.
struct Table {
    /// The place the table answers for.
    model: Box<str>,
    phase: Phase,
    /// The decision clock at the read.
    read_at: u64,
    /// The most rows of each list a decision is named: the profile's
    /// sample. `0` where the profile is named no row.
    cap: usize,
    /// Whether a tree's draw that fills the cap is left to the draw of a
    /// decision that may be asked again ([`Cap::Filled`]): the draw of the
    /// place's profile asks its filters about the holders named
    /// ([`Engine::affinity_rows_join`]). A full naming is then held to the
    /// pass's test by that draw, and read past where it refuses the naming
    /// ([`Self::sent_drawn`]). Not so under any other picker, over a list
    /// too short for that profile to draw from, and for the table of a
    /// later set of rows: there a full naming is held to the test ahead of
    /// its decision, as under a caller that cannot be asked again
    /// ([`Again`]).
    ///
    /// [`Engine::affinity_rows_join`]: crate::engine::Engine::affinity_rows_join
    draw_asks: bool,
    /// [`Self::draw_asks`] for the index's naming: not so either where the
    /// table looks no index up ([`Self::lookup`]). Such a naming holds
    /// the record's holders alone and is read past by no second read
    /// ([`Self::name_kept`]), so no decision is asked again for it.
    draw_asks_looked: bool,
    /// The place's stages read affinity. Where they do and the profile is
    /// named no row, a single decision is handed the column whole.
    reads: bool,
    /// The place's own profile reads affinity
    /// ([`Engine::profile_reads_affinity`]): a pick states its worker's
    /// entry. Where the binding's shadow alone reads it, the rows are the
    /// shadow's and the live pick states nothing. Where the host lends the
    /// place a placement map ([`Self::placed`]) the word is no: a single
    /// request the table decides inside the map states no share, a
    /// holder's pick and a miss alike, as the classic policy observes no
    /// match ratio under a hash index. What such a table states of a
    /// holder's head is another word ([`Self::states_head`]).
    ///
    /// [`Engine::profile_reads_affinity`]: crate::engine::Engine::profile_reads_affinity
    states: bool,
    /// The table took a placement map ([`Self::placed`]) for a profile
    /// whose own stages read affinity, and a count of sends of the engine
    /// credits a send's remainder ([`Engine::credits_a_remainder`]),
    /// whichever profile reads it. A pick of a worker the request's head
    /// names states the head ([`OverlapSource::Map`]), and every count
    /// that credits reads it at the dispatch. No other pick inside the
    /// map states anything, and under a document of no such count none
    /// does.
    ///
    /// [`Engine::credits_a_remainder`]: crate::engine::Engine::credits_a_remainder
    /// [`OverlapSource::Map`]: crate::engine::OverlapSource::Map
    states_head: bool,
    /// One entry a worker of the list, in the list's order: its age at the
    /// read, the blocks the index held for it and what they gained since
    /// its admission, and nothing held. A decision that takes a column
    /// reads a copy its thread keeps ([`Column`]): the ages brought to its
    /// own instant and its request's holders written over it. A decision
    /// reads these here, and not from the index and the worker objects,
    /// because that costs a lookup a worker where this costs a thread one
    /// copy of the list while the table stands. Empty where the stages
    /// read no affinity.
    column: Box<[AffinityFacts]>,
    /// The table's own number among every table this process read, never
    /// zero and never given twice: a thread's copy of the column says by it
    /// which table it stands for ([`Column::stand`]).
    serial: u64,
    /// The model's index of cache events, where its host handed one. It is
    /// kept while it holds no block too: its word is asked again where a
    /// decision takes the table ([`Self::stands_by_index`]).
    index: Option<Arc<dyn CacheIndex>>,
    /// The index's word of holding a block ([`CacheIndex::holds_a_block`])
    /// as the table was built under it, read ahead of the count and the
    /// numbers below. An index that holds none is read as no index: no
    /// number, no worker heard, and the host's token tree where it lends
    /// one.
    holds: bool,
    /// Whether the index decides a single request of token ids by itself
    /// ([`Self::index_alone`]): said once, at the table's read.
    decides: bool,
    /// The index's count of numbers handed out a second time
    /// ([`CacheIndex::numbers_reused`]), read ahead of the numbers below:
    /// they are the index's while it reads the same ([`Self::numbered`]).
    reused: u64,
    /// Index number -> row of the list.
    row_of: Box<[u32]>,
    /// A bit an index number: a row of the list the index speaks for. The
    /// index's lookup is kept within these.
    within: Box<[u64]>,
    /// Row of the list -> its number in the index, `NONE` where it has
    /// none: the bits a request held to places is kept within
    /// ([`Self::mask`]).
    numbers: Box<[u32]>,
    /// A bit a row: the index speaks for the row on a request hashed by
    /// token blocks. The row holds a number in the index and a block or more
    /// there. By the record's rule ([`Self::recorded`]) the record of sent
    /// prefixes speaks for every other row, and for every row on a request
    /// hashed by its text or read by a profile that reads sent prefixes
    /// alone. That is the rule's answer for a pair's side, and for a single
    /// request where the table holds no index that holds a block: where
    /// the index decides a single request alone, the record speaks for no
    /// row ([`Self::index_alone`]). The rule is asked for a decision that
    /// reads a column, and for one that is named its rows where the record
    /// names it, which is under a hash index alone
    /// ([`Self::named_by_record`]). Under a tree index no record is read or
    /// written for a decision that is named its rows.
    heard: Box<[u64]>,
    /// Whether the index speaks for any row, and whether the record does on
    /// a request hashed by token blocks that a profile reading cache events
    /// decides. The second is the rule's answer ([`Self::recorded`]) for a
    /// pair's side, and for a single request where the table holds no index
    /// that holds a block ([`Self::index_alone`]). A column's fill asks it,
    /// and a naming where the record names it, under a hash index alone
    /// ([`Self::named_by_record`]): a naming under a tree index asks the
    /// rule nothing.
    heard_any: bool,
    unheard_any: bool,
    /// The model's record of sent prefixes, where the profile reads one.
    record: Option<Arc<PrefixRecord>>,
    /// The word of the reader of a single decision over the place
    /// ([`Reader`]). Where it reads sent prefixes alone, no prefix stage of
    /// it reading cache events ([`Engine::pool_record_for`]), the record
    /// speaks to it for every row ([`Self::recorded`]), and where a naming
    /// reads the record its holders are named ahead of the index's
    /// ([`Self::named_by_record`]).
    /// A single decision reads by this word. A pair's side reads
    /// by its own profile's ([`Self::side_reader`]), whatever this word is.
    /// For a single decision's reader that reads cache events too, the index
    /// decides a request of token ids alone ([`Self::index_alone`]),
    /// unless the reader reads under an accounting time: its word says
    /// that too, and the record then speaks to it for every row while a
    /// placement is inside the time.
    ///
    /// [`Engine::pool_record_for`]: crate::engine::Engine::pool_record_for
    reader: Reader,
    /// The word of the profile that decides the place's side of the
    /// model's pair: whether it reads sent prefixes alone
    /// ([`Engine::side_reads_sent_alone`]), and its accounting time. A
    /// side's column is filled by it ([`column()`]). It can differ from
    /// [`Self::reader`], which is the word of the profile a request of the
    /// phase asked alone resolves to. Read here once a table, as that word
    /// is: both are the document's the list's value was made under.
    ///
    /// [`Engine::side_reads_sent_alone`]: crate::engine::Engine::side_reads_sent_alone
    side_reader: Reader,
    /// Under a tree index, the profile that decides the place's side of
    /// the model's pair reads sent prefixes ([`Engine::side_reads_sent`]).
    /// Such a side can be decided inside the token tree its host lends for
    /// the side's phase ([`Self::side_walks`]), and that tree is asked for
    /// it ([`Self::sent`]).
    ///
    /// [`Engine::side_reads_sent`]: crate::engine::Engine::side_reads_sent
    side_lent: bool,
    /// Under a tree index, the place's own profile is named no row and
    /// reads sent prefixes ([`Engine::reads_sent_for`]): its decision is
    /// handed its column whole. Such a decision can be decided inside the
    /// token tree its host lends the place ([`Self::column_tree`]), and
    /// that tree is asked for it ([`Self::sent`]). The word stands where
    /// the table holds that tree: a decision tests it alone. `false` for
    /// the table of a later set of rows, whose profile is named them, and
    /// for a profile that reads no sent prefix: it reads nothing of a
    /// record its pool keeps for another reader, and nothing of a tree.
    ///
    /// [`Engine::reads_sent_for`]: crate::engine::Engine::reads_sent_for
    column_lent: bool,
    /// Under a tree index, the reader of a single decision over the place
    /// reads its request's holders in a tree alone: a scorer of it reads
    /// sent prefixes, and no stage of it reads a request's holders from
    /// the cache events ([`Engine::reads_tree_alone_for`]). Where it is
    /// named its rows the index names it nothing ([`Self::looks_up`]), and
    /// its token tree is asked for beside an index too ([`Self::sent`]).
    /// Its table rules no warming row ([`Self::warming`]): a tree's
    /// holders carry no block of the index's, which a warm-up stage tells
    /// a miss by. `false` under a hash index, whose host is asked for no
    /// tree, and for a profile that is handed its column whole.
    ///
    /// [`Engine::reads_tree_alone_for`]: crate::engine::Engine::reads_tree_alone_for
    tree_alone: bool,
    /// The answers of the naming's two tests of the table: whether a
    /// decision that is named its rows may ask the model's index for a
    /// request's holders ([`Self::looks_up`]), and whether its naming asks
    /// for the prompt's block hashes ([`Self::names_by_hashes`]). Neither
    /// test knows a request, and no word it reads moves once the table is
    /// read. So a read of the table that goes on past its first return
    /// makes each test once, at its end, the lookup's first: the test of
    /// the hashes reads that answer where the naming reads no record
    /// ([`Self::named_by_record`]), which is under a tree index, and for a
    /// pool that keeps none. A read that returns there makes neither
    /// test, and both answers stand `false`: its list holds no worker, or
    /// the place's stages read no affinity ([`Self::reads`]). A naming
    /// over such a table looks no index up and asks for no hashes.
    lookup: bool,
    hashes: bool,
    /// The view's boundaries, in tokens and ascending, where the model's
    /// index is of the kind hash: the record of sent prefixes then holds a
    /// request of token ids by one key a boundary it reaches and a request
    /// hashed by its text by none ([`Self::fold_keys`]), as the classic
    /// policy keys its placement map. `None` under a tree index, whose
    /// record holds a request by every block, and where the host lends
    /// the place its placement map ([`Self::placed`]): no record is kept.
    boundaries: Option<Box<[u32]>>,
    /// The record of sent prefixes names a decision that is named its rows
    /// ([`Self::named_by_record`]): said once, where the table is read.
    names: bool,
    /// The host's token tree for the place, where it lends one and the
    /// profile reads a record, by what a request's hashes were computed
    /// over ([`sent_slot`]). It is asked for where the model has no
    /// index of cache events that holds a block ([`Self::holds`]), and
    /// beside one for a reader of its holders in a tree alone
    /// ([`Self::tree_alone`]): each kind then holds the one tree. A
    /// request hashed by its text reads no index, so beside an index that
    /// holds a block a host that lends the place no string tree is asked
    /// for its token tree too, for a single request of a reader that is no
    /// reader of a tree alone: the text's kind alone holds it, and the
    /// index decides a request of token ids. A request whose host names
    /// its entry is decided inside its kind's tree, which one load reads.
    /// A decision that is handed its column whole is decided inside the
    /// tree of token ids alone ([`Self::column_tree`]). The handle is the
    /// host's own tree, kept while the table stands.
    sent: [Option<Arc<TokenTree>>; 2],
    /// The host's string tree for the place, where it lends one and the
    /// profile reads a record: a request hashed by its text whose host
    /// names its entry is decided inside the tree's match, under a model
    /// with an index of cache events too. The host's own tree, as
    /// [`Self::sent`] is.
    sent_text: Option<Arc<StringTree>>,
    /// The host's placement map for the place under a hash index
    /// ([`IndexKind::Hash`]), where it lends one: the one answer to whether
    /// it does, asked at the table's read. The table then reads no index
    /// of cache events, no tree and no record: a request whose host names
    /// its entry is decided inside the map's read
    /// ([`Self::decide_in_map`]). Where the host lends none, the record of
    /// sent prefixes stands, keyed at [`Self::boundaries`]. The host's own
    /// map, kept while the table stands.
    placed: Option<Placed>,
    /// The document's block size, in tokens: what a tree's match is
    /// counted by for a request its host counted with none
    /// ([`Self::blocks_of`]).
    block: u32,
    /// The list's workers by the word of their address
    /// ([`address_word`]), each with its row: where a worker a tree or a
    /// placement map names stands. Empty where the host lends the list
    /// neither.
    by_address: Box<[(u64, u32)]>,
    /// The list's workers by id, each with its row: where a worker of the
    /// record stands ([`rows_by_id`]). Empty where the list keeps no record.
    by_id: FxHashMap<WorkerId, u32>,
    /// The list's warming rows, ascending, each with the instant its naming
    /// ends on the decision clock.
    warming: Box<[(u32, u64)]>,
    /// Whether the rows are the thin, and from when they are named.
    ruled: WarmUpState,
    /// The earliest end among the rows.
    first_end: u64,
}

/// Which tree of [`Table::sent`] a request is decided inside, by what its
/// hashes were computed over: the kind's own index.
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

/// How many tables this process has read: the next table's number is one
/// more ([`Table::serial`]).
static TABLES_READ: AtomicU64 = AtomicU64::new(0);

/// A count as a row's 32 bits, saturating.
fn count(blocks: usize) -> u32 {
    u32::try_from(blocks).unwrap_or(u32::MAX)
}

/// What the match of a lent token tree counts behind its key's marker, in
/// tokens: the match's size, then the entry's. A key that states no unit
/// is of token ids, and an id is a token. Under a unit
/// ([`TokenKey::page_tokens`]) each whole page behind the marker's pages
/// stands for that many tokens, by one rule for both counts: the pages
/// the ids fill, less the marker's. A page the marker ends inside is the
/// marker's, and a last page the ids do not fill is none, as the tree
/// holds none of it. Every walk of a lent tree counts by this.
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

/// The match of a lent token tree as a decision's rows state it
/// ([`TreeMatch`]), of the two counts [`tokens_behind`] answers. A key of
/// token ids states them as they are. Under a unit, a request hashed by
/// its text was named by its windows, a page each, and a page stood for
/// the window's bytes at the crate's bytes a token: its counts are stated
/// in bytes again ([`units_within`]), in whole windows. The kind is read
/// under a unit alone, which no key of token ids states.
///
/// The unit is asked first, as [`tokens_behind`] asks it, and each arm
/// narrows its own counts: a key that states none is answered on that one
/// test.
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

/// The word a table finds an address by ([`Table::rows_at`]): the hash the
/// crate's maps key a string by, which reads the address sixteen bytes at
/// a step. A key's fingerprint
/// ([`fingerprint`](crate::engine::view::fingerprint)) reads a byte at a
/// step: its loop ran 97 instructions a decision made inside a lent tree in
/// the crate's bench, where an address is 23 bytes, counted with Callgrind.
///
/// The word stays in the table that keeps it. One process builds the table
/// and reads it, a row the word finds is held to the address itself, and
/// the rows at one address are handed in their own order under any word.
/// No answer, trace row, kept record or wire word holds it.
fn address_word(address: &str) -> u64 {
    FxBuildHasher.hash_one(address)
}

/// A list's workers by the word of their address ([`address_word`]), each
/// with its row, ascending: where a worker stands that a tree or a placement
/// map names by its address ([`Table::rows_at`]).
fn rows_by_address(workers: &[Arc<dyn Worker>]) -> Box<[(u64, u32)]> {
    let word = |worker: &Arc<dyn Worker>| address_word(worker.url());
    let mut by_address: Vec<(u64, u32)> = workers.iter().map(word).zip(0u32..).collect();
    by_address.sort_unstable();
    by_address.into()
}

/// A list's workers by id, each with its row: where a worker of the record
/// stands ([`Table::row_by_id`]). A fill asks it of every worker the record
/// lists, of its own list and of any other, so the map answers in one read.
/// Two rows of one id keep the row a search of the ids in ascending order
/// finds, which is the row the map is made from.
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
    /// The table of the list asked, for the decisions of its place, read at
    /// the decision's instant: one pass over the list. For each worker, its
    /// number in the model's index (one lookup by address), the blocks the
    /// index holds for it, what its index gained since its admission and
    /// its admission instant. Then the profile's ruling of who warms, over
    /// those columns, asked while the index holds a block: under an index
    /// that holds none the table names no warming row. Nor does the table
    /// of a reader of its holders in a tree alone ([`Self::tree_alone`]),
    /// whatever the index holds.
    ///
    /// The list's own table is read by its model's words. The table of a
    /// later set of rows (`LATER`) is read by `by`, the words of that
    /// set's profiles, where a profile's words name a table. The two are
    /// two instances: the first holds no test of the second's.
    fn read<const LATER: bool>(asked: &Asked<'_>, by: Option<&NamedBy>) -> Self {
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
        // The draw is left a full naming's test where its join asks the
        // profile's filters about the holders named: the list's own table,
        // under a picker that the rows named join, over a list of a size
        // that the profile draws from.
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
            by_address: Box::default(),
            by_id: FxHashMap::default(),
            warming: Box::default(),
            ruled: WarmUpState::default(),
            first_end: u64::MAX,
        };
        // A list of no worker names no holder and writes no prefix, and its
        // model would be the request's own word: nothing is read for it.
        // Under a document a binding of which matches by a request's
        // estimated uncached tokens the list's own table of a single
        // request's place is read all the same, and so is the table of a
        // pair's prefill list: the estimate asks it for the deepest prefix
        // a worker of the list holds ([`Self::deepest_held`]), whatever
        // the place's stages read. A single's decision still passes such a
        // table by ([`Self::decide`]). A pair's prefill side fills its
        // column from that table where a stage of the phase reads one, and
        // a decode list's table is read for no estimate.
        let estimated = matches!(phase, Phase::Single | Phase::Prefill);
        let estimates = !LATER && estimated && engine.matches_by_estimate();
        let Some(first) = workers.first().filter(|_| reads || estimates) else {
            return table;
        };
        // The index is its workers' model's, by the id they registered
        // under: a request may name the model by another.
        let registered = first.model_id();
        // The record is the model's the request names, and so are its
        // settings and the trees and the placement map lent for it, by the
        // id of the first worker's card that answers to the name, an id
        // ahead of an alias as the registry reads a name: a list of a model
        // holds workers of different first models. A name no card answers
        // to is the caller's own word, and reads the first model's record.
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
        // Under a hash index the host is asked for its placement map of
        // the place, here and nowhere else, where the profile reads who a
        // prompt was sent to and its rows are named under a cap. It is
        // asked at the single phase alone. A list's table at a side's
        // phase is the one a pair's side fills its column from, whichever
        // binding a request asked alone there resolves to, and a column
        // decides inside no map: a map taken there would leave the side no
        // record. At the single phase the record's reader is the request's
        // own profile. Where the host lends one the table takes the map
        // and nothing else: no index of cache events is asked for. Where
        // it lends none the record of sent prefixes stands, as under a
        // host that keeps no map.
        let single = phase == Phase::Single;
        let placed = lent
            .filter(|_| hash && single && record.is_some() && cap != 0)
            .and_then(|indexes| indexes.placement_map(named, phase));
        // And the table of a lent map states no pick's share: the classic
        // policy observes no match ratio under a hash index. Under a count
        // of sends that credits a send's remainder it states the head a
        // pick's worker holds, for that count and for no series.
        table.states_head = table.states && placed.is_some() && engine.credits_a_remainder();
        table.states &= placed.is_none();
        let index = lent
            .filter(|_| placed.is_none())
            .and_then(|indexes| indexes.index(registered));
        // The word first, ahead of the count and the numbers: a first block
        // or a last one's leaving under this pass leaves the table a word
        // the index has moved past, and the next decision reads it again.
        table.holds = index.as_ref().is_some_and(|index| index.holds_a_block());
        table.decides = table.holds && phase == Phase::Single;
        // Ahead of the numbers: one that changes hands under this pass
        // leaves the table a count the index has moved past.
        table.reused = index.as_ref().map_or(0, |index| index.numbers_reused());
        // An index that holds no block is read as none: no worker is asked
        // for its number, as under a host that hands no such index.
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
            // boundaries are the document's.
            let tokens = |&boundary: &u32| usize::try_from(boundary).unwrap_or(usize::MAX);
            table.placed = Some(Placed {
                map,
                boundaries: spec.boundaries().iter().map(tokens).collect(),
                ttl: Duration::from_secs(u64::from(settings.ttl_s)),
            });
            table.by_address = rows_by_address(workers);
        }
        // A hash index keeps what it placed and reads no tree: the record
        // is keyed by the request's head at the view's boundaries alone,
        // and its host is asked for no tree. Whom the record speaks for is
        // the reader's own word, as under a tree: where the model's index
        // of cache events holds a block it decides a single request of a
        // reader that reads cache events alone (`Table::index_alone`).
        // A table that took a lent map keeps no record.
        if let Some(alone) = record.filter(|_| table.placed.is_none()) {
            let size = affinity.block_size(registered);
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
            // Each reader's word. An accounting time is read under a tree
            // index, for a model whose index of cache events holds a
            // block: the classic policy books a dispatch on that road
            // alone, beside that index, and its hash index books none.
            let timed = !hash && table.holds;
            let within = by.map_or_else(|| engine.accounting_for(model, phase), |by| by.accounting);
            table.reader = Reader::of(alone, within, timed);
            let side_alone = engine.side_reads_sent_alone(model, phase);
            let within = engine.side_accounting(model, phase);
            table.side_reader = Reader::of(side_alone, within, timed);
            // The record names a decision under a hash index, and under a
            // tree index for a single reader under an accounting time.
            table.names = boundaries.is_some() || table.reader.timed();
            table.boundaries = boundaries;
            // A pair's side whose own profile reads sent prefixes can be
            // decided inside the token tree its host lends for the side's
            // phase: the tree is asked for it too.
            table.side_lent = !hash && engine.side_reads_sent(model, phase);
            // A decision that is handed its column whole and reads sent
            // prefixes can be decided inside the token tree its host lends
            // the place: the tree is asked for it too. The list's own
            // table says it: a later set of rows is named them.
            let whole = !LATER && cap == 0 && !hash;
            table.column_lent = whole && engine.reads_sent_for(model, phase);
            let single = cap != 0 && !hash;
            if single {
                // A reader of its holders in a tree alone is named nothing
                // by the index: its tree is asked for beside an index too.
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
            // The column's word stands where its tree does, so a decision
            // tests the one word: a table that holds no tree for its
            // column sends every request down the record's road.
            let held = table.sent[sent_slot(HashKind::Token)].is_some();
            table.column_lent = table.column_lent && held;
            if single {
                // A request of text reads no index: its tree is asked for
                // beside one too.
                table.sent_text = lent.and_then(|indexes| indexes.string_tree(named, phase));
                // A host that lends no string tree can name such a request
                // in its token tree: beside an index that holds a block
                // that tree is asked for too, for a request of text alone.
                if table.sent_text.is_none() && table.holds && !table.tree_alone {
                    table.sent[sent_slot(HashKind::Text)] =
                        lent.and_then(|indexes| indexes.token_tree(named, phase));
                }
            }
            let lent_tokens = table.sent.iter().any(Option::is_some);
            if lent_tokens || table.sent_text.is_some() {
                table.by_address = rows_by_address(workers);
            }
            table.by_id = rows_by_id(ids);
        }
        // A warming row catches up to what the index holds: under an index
        // that holds no block a single request is named none, as the classic
        // policy calls its warm-up slice on its road of cache events alone.
        // A reader of its holders in a tree alone is named no warming row
        // either: the index names it nothing, and a tree's holders carry no
        // block of the index's, so a warm-up stage would read its every
        // request as a miss. No miss of it is then sliced, no hit diverted,
        // and no warming row joins its picker's draw. A pair's side reads
        // the list's column, which its stage rules by age and size.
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
        // The naming's two tests, each made here once, the lookup's first:
        // the test of the hashes reads its answer where the naming reads no
        // record, under a tree index and for a pool that keeps none.
        // Every other word they read is set by now. No naming makes
        // either test: one that asks reads the answer kept here.
        table.lookup = table.looks_up();
        table.hashes = table.names_by_hashes();
        // The index's naming is left to the draw where its second read has
        // an index to ask.
        table.draw_asks_looked = table.draw_asks && table.lookup && table.index.is_some();
        table
    }

    /// Whether the table answers for the decisions of `model` at `phase`.
    fn is_of(&self, model: &str, phase: Phase) -> bool {
        self.phase == phase && *self.model == *model
    }

    /// Whether the numbers the table read are still the index's: it handed
    /// none out a second time since ([`CacheIndex::numbers_reused`]). The
    /// count does not say which number it handed on: once it moved, any
    /// number of the table may name a former worker at its new worker's
    /// blocks.
    fn numbered(&self) -> bool {
        let index = self.index.as_ref();
        index.is_none_or(|index| index.numbers_reused() == self.reused)
    }

    /// Whether the table still stands by its index, asked where a decision
    /// takes the table: the index's word of holding a block is the one the
    /// table was built under ([`CacheIndex::holds_a_block`]), and under an
    /// index that held one its numbers are still the index's
    /// ([`Self::numbered`]). A table built under an index that held none
    /// read no number, and is asked the word alone. So a model's first
    /// block, and its last block's leaving, read the table again at the
    /// first decision that finds the word moved. A table that was handed no
    /// index answers at one test.
    fn stands_by_index(&self) -> bool {
        let Some(index) = self.index.as_ref() else {
            return true;
        };
        index.holds_a_block() == self.holds
            && (!self.holds || index.numbers_reused() == self.reused)
    }

    /// The deepest prefix of the request a worker of the list holds by the
    /// index, in blocks ([`deepest_held`]): the leading blocks of the
    /// index's one deepest holder among the rows it speaks for, each of
    /// the size the request's blocks were counted with. `0` for a request
    /// hashed by its text and for one that states no block, under a table
    /// whose index speaks for no row, and behind a lookup under which a
    /// number of the index changed hands ([`Self::numbered`]).
    fn deepest_held(&self, facts: &RequestFacts<'_>, kept: &mut Vec<(u32, u32)>) -> u16 {
        let tokens = !facts.block_hashes.is_empty() && facts.hash_kind == HashKind::Token;
        let index = self.index.as_deref();
        let Some(index) = index.filter(|_| tokens && self.heard_any) else {
            return 0;
        };
        // One holder is asked for, the deepest. No draw is made among the
        // holders of that depth: each of them holds the same blocks.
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

    /// Whom the record of sent prefixes speaks for on a request hashed by
    /// `kind`, to a reader of the word `reader`, one that reads sent
    /// prefixes alone or one that reads cache events too: the one rule
    /// every read and every write of the record asks. `row` asks it of one
    /// worker of the list,
    /// and `None` asks whether the record speaks for any. Its askers are a
    /// column's fill, a pair's side's or a single decision's that is
    /// handed its column whole, and a naming where the record names it
    /// ([`Self::named_by_record`]).
    ///
    /// An index of cache events speaks of token blocks. On a request hashed
    /// by token blocks it speaks for each worker it holds a block for, and
    /// the record for the others. A request hashed by windows of its text
    /// asks no index, so the record speaks for every worker of the list: a
    /// worker the index holds a block for is read and written as any other.
    /// So it is, on a request of either kind, for a reader that reads sent
    /// prefixes alone: no prefix stage of it reads what the index holds.
    ///
    /// To a reader that reads cache events too, the record speaks for no
    /// worker of the list where the model's index decides a request hashed
    /// by token blocks alone ([`Self::index_alone`]).
    ///
    /// Under an accounting time the record speaks to that reader for every
    /// worker of the list on a request hashed by token blocks, as it does
    /// to a reader of sent prefixes alone: a placement the engines have not
    /// reported stands in the record alone. The time itself is the read's
    /// to ask ([`Self::read_record`]).
    fn recorded(&self, kind: HashKind, reader: Reader, row: Option<u32>) -> bool {
        match (kind, row) {
            (HashKind::Text, _) => true,
            (HashKind::Token, _) if reader.hears_every_worker() => true,
            (HashKind::Token, _) if self.index_alone() => false,
            (HashKind::Token, Some(row)) => !is_set(&self.heard, row as usize),
            (HashKind::Token, None) => self.unheard_any,
        }
    }

    /// The rule's arms that ask no worker ([`Self::recorded`]): whether
    /// the record speaks for every worker of the list, on a request hashed
    /// by windows of its text, and to a reader that hears every worker. A
    /// read that asks the rule of many workers asks these once, ahead of
    /// them ([`Self::read_record`]).
    #[inline(always)]
    fn every_worker(kind: HashKind, reader: Reader) -> bool {
        match kind {
            HashKind::Text => true,
            HashKind::Token => reader.hears_every_worker(),
        }
    }

    /// The rule's arms behind those ([`Self::every_worker`]) for the
    /// worker at `row`: the record speaks for it where the index does not
    /// decide the request alone and holds no block for it. The rule itself
    /// keeps its one statement ([`Self::recorded`]): the read that asks
    /// in two parts holds the two equal.
    #[inline(always)]
    fn past_index(&self, row: u32) -> bool {
        !self.index_alone() && !is_set(&self.heard, row as usize)
    }

    /// [`Self::recorded`], with the word of an accounting time: the record
    /// speaks under the reader's time on a request hashed by token blocks,
    /// where the reader reads under one ([`Self::timed`]). A pick's write
    /// asks it here, and states a stamp behind that word alone.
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

    /// Whether a read or a write of the record for a request hashed by
    /// `kind` goes by the reader's accounting time: the reader reads under
    /// one, and the request is hashed by token blocks. An engine's events
    /// are token blocks, and a request hashed by windows of its text is
    /// read and written as under no time.
    #[inline(always)]
    fn timed(kind: HashKind, reader: Reader) -> bool {
        reader.timed() && kind == HashKind::Token
    }

    /// Whether the model's index of cache events decides a request hashed
    /// by token blocks by itself, as the classic policy's event path does:
    /// a single request, under a model whose index holds a block, for a
    /// reader one of whose prefix stages reads cache events. The rule asks
    /// it behind its answer to a reader that reads sent prefixes alone
    /// ([`Self::recorded`]). The record of sent prefixes is then neither
    /// read nor written, for a row the index speaks for or for any other:
    /// a worker the index holds nothing for is named nothing. Each side of
    /// a pair is decided at its own phase and keeps both.
    ///
    /// The answer is the table's own, said once at its read from the
    /// index's word of holding a block ([`CacheIndex::holds_a_block`]): the
    /// rule asks this at every question and reads one field. The word is
    /// as old as the table. A decision that finds it moved reads the table
    /// again ([`Self::stands_by_index`]), and while it does, the others
    /// decide by the table that stands: the old word decides for the
    /// length of one read. Under a host that hands no index while its
    /// index is empty the word keeps its default, and a model's first
    /// block is seen with the list's next table, up to a second later.
    fn index_alone(&self) -> bool {
        self.decides
    }

    /// The row of the worker `id`, where it is of the list.
    fn row_by_id(&self, id: WorkerId) -> Option<u32> {
        self.by_id.get(&id).copied()
    }

    /// The row of the worker `id` where the record of sent prefixes speaks
    /// for it on a request hashed by `kind`, to a reader of the word
    /// `reader` ([`Self::recorded`]).
    fn spoken_row(&self, id: WorkerId, kind: HashKind, reader: Reader) -> Option<u32> {
        let row = self.row_by_id(id)?;
        self.recorded(kind, reader, Some(row)).then_some(row)
    }

    /// Calls `each` with the row of every worker of the list at `address`,
    /// the address a tree names a worker by, in ascending rows: found by
    /// the address's word ([`address_word`]) and held to the address
    /// itself.
    fn rows_at(&self, workers: &[Arc<dyn Worker>], address: &str, mut each: impl FnMut(u32)) {
        let word = address_word(address);
        let from = self.by_address.partition_point(|&(other, _)| other < word);
        for &(other, row) in self.by_address.iter().skip(from) {
            if other != word {
                break;
            }
            let worker = workers.get(row as usize);
            if worker.is_some_and(|worker| worker.url() == address) {
                each(row);
            }
        }
    }

    /// Names a request's rows into `buffers` from a tree's match: the
    /// workers of the list among `sent`, the tenants of the deepest node the
    /// request's prefix reaches, each holding its first `blocks` blocks, and
    /// the list's warming rows. Each list is at most the cap, ascending by
    /// row: past the cap the holders are a draw. A match under one block
    /// names its workers with no block held: its caller hands the workers
    /// of any match that holds something, and the decision reads how much
    /// from the match's own two numbers ([`AffinityRows::tree`]). A request
    /// held to `places` is named the rows among them, and the cap counts no
    /// other. A placement map's read names its rows the same way: `sent`
    /// is then the addresses of a head's live holders, each holding the
    /// blocks of that head ([`Self::decide_in_map`]). Returns how many rows
    /// the match held among the places: past the cap a tree's caller holds
    /// the draw to the pass's own test ([`Self::sent_kept`]).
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

    /// The draw of a tree's match into `holders`, emptied first: the rows
    /// of the list among `sent` and `places` that `refused` does not name,
    /// each holding its first `blocks` blocks, ascending by row. All of
    /// them stand up to `cap`. Past it each is as likely to stand as
    /// another, by `draw`. Returns how many rows there were.
    // In place in the naming: its test of a refused row is no test there.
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
            self.rows_at(workers, address, |row| {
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
                    // Past the cap each worker is as likely to stand as
                    // another.
                    *slot = holder;
                }
            });
        }
        holders.sort_unstable_by_key(|holder| holder.row);
        seen
    }

    /// Holds a tree's match that named more rows than the cap to the test
    /// the pass itself asks of a row (`kept`), as [`Self::name_kept`] holds
    /// the index's lookup: past the cap the holders are a draw, and a draw
    /// full of holders the pass refuses would hide one it takes.
    ///
    /// The drawn holders are asked up to the first the pass keeps, and
    /// where one passes the naming stands as made. Where none does, one
    /// more draw is made among the match's other rows, [`MORE_CAPS`] caps
    /// of them at most, with no second walk of the tree: `sent` is the
    /// addresses of the match's tenants, in hand. A match holds one depth,
    /// so its rows are asked in an order of the draw's own, and those that
    /// pass stand, a cap of them at most ([`stand_kept`]). Where none does,
    /// the first naming stands as it was made. Where the test answers none
    /// the naming stands as made too.
    ///
    /// `tested` says a draw's own filters refused each drawn holder
    /// ([`Self::name_kept`]): they are not asked again.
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
        // No holder of the first draw passes: none is drawn again. They
        // stand by row, as the search below reads them.
        refused.clear();
        refused.extend(holders.iter().map(|holder| holder.row));
        let seed = facts.seed ^ SECOND_READ_STREAM;
        let mut draw = Draw::new(seed);
        let gone = |row: u32| refused.binary_search(&row).is_ok();
        let more = self.cap.saturating_mul(MORE_CAPS);
        self.draw_sent(
            sent, blocks, workers, places, gone, more, &mut draw, holders,
        );
        holders.sort_unstable_by_key(|holder| drawn(seed, holder.row));
        stand_kept(holders, first, self.cap, facts, kept);
    }

    /// The mask the index's lookup is kept within for a request: the
    /// table's, and for a request held to `places` the table's bits of the
    /// rows among them, written into `own`. A request that states no places
    /// is handed the table's by one test and no write.
    // The naming is its one caller, and holds it in line. A naming's second
    // read writes its mask by this rule in its own place
    // ([`Self::name_kept`]): as a second caller it moved the naming's own
    // code, 29 instructions a full naming, counted with Callgrind.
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

    /// Whether a decision that is named its rows reads the record of sent
    /// prefixes, and writes it behind its pick: under a hash index alone,
    /// and there where the table took no placement map of its host
    /// ([`Self::placed`]) and its pool keeps a record. A hash index asks
    /// its host for no tree ([`Self::boundaries`]): the record is then
    /// that kind's own table, read and written as [`Self::recorded`]
    /// rules. Under a tree index a
    /// tree the host lends stands in the record's place, or the model's
    /// index. The record then speaks for no worker of such a decision, and
    /// no prefix is written behind its pick but by a tree's own store: a
    /// request that no tree decides and no index names is named no holder.
    /// A decision that reads a column can read the record under either
    /// kind: a pair's side, and a single decision handed its column whole.
    ///
    /// Under a tree index the record names one decision more: a single
    /// reader's under an accounting time, for a model whose index of cache
    /// events holds a block ([`Reader`]), on a request hashed by token
    /// blocks ([`Self::name`]). Its keys are then one a block. The classic
    /// policy books a dispatch beside that index on this road alone, so a
    /// hash index reads no time, and a request hashed by its text reads
    /// none.
    ///
    /// Whether the record names a decision is asked here and nowhere
    /// else. [`Self::read`] asks the kind itself, for what it asks of its
    /// host: no tree under a hash index, and under a tree index the word
    /// of a reader of a tree alone ([`Self::tree_alone`]). By that word
    /// the kind reaches the index's lookup too ([`Self::looks_up`]).
    fn named_by_record(&self) -> bool {
        self.names
    }

    /// Whether a decision that is named its rows may ask the model's index
    /// for a request's holders: the index holds a block for a worker of
    /// the list, and the decision's reader does not read its holders in a
    /// tree alone ([`Self::tree_alone`]). The table's one test of the
    /// lookup, for the naming that makes it and for the hashes it reads
    /// ([`Self::names_by_hashes`]). It knows no request: the naming makes
    /// the lookup for a request hashed by token blocks alone. So it is
    /// made where the table is read, once in a read that goes on past its
    /// first return, and at no naming. Its answer ([`Self::lookup`]) is
    /// read there by the test of the hashes, where the naming reads no
    /// record (under a tree index, and for a pool that keeps none), and
    /// at a decision by a naming whose table has an index, whose request
    /// is hashed by token blocks and whose rows have room.
    fn looks_up(&self) -> bool {
        self.heard_any && !self.tree_alone
    }

    /// Whether a naming asks for the prompt's block hashes: for the record
    /// its table keeps under a hash index ([`Self::named_by_record`]), or
    /// for the index's lookup ([`Self::looks_up`]). Each is a test of the
    /// table, and neither knows the request. So the list is asked for
    /// under such a record where it then speaks for no row of the
    /// request, and beside an index for a request hashed by its text,
    /// which the lookup does not read. Where neither test holds the list
    /// is not asked for: a request whose making left its hashes to the
    /// naming is then never hashed for its decision. A request hashed at
    /// its making stays so. This test is made where the table is read too,
    /// once in such a read and behind the lookup's: it reads that test's
    /// answer ([`Self::lookup`]) where the naming reads no record. A
    /// decision that is named its rows and that no lent tree or placement
    /// map decides reads its answer ([`Self::hashes`]).
    fn names_by_hashes(&self) -> bool {
        self.named_by_record() || self.lookup
    }

    /// Names a request's rows into `buffers`: its deepest holders and the
    /// list's warming rows, each list at most the cap, ascending by row.
    ///
    /// The index names the holders among the rows it speaks for, in one
    /// lookup under the cap. Under a hash index the record of sent prefixes
    /// names them among the others, after the index's and in the room they
    /// leave ([`Self::named_by_record`]). Where no prefix stage of the
    /// profile reads cache events, the record names its holders first,
    /// among every row, and the index is asked in the room they leave. A
    /// row both name there stands once, with both counts. It took two of
    /// the cap's places before the two were made one, so under a cap that
    /// binds the naming can stand short, by entries of the index's own. So
    /// no row is named twice. The index is asked for a request hashed by
    /// token blocks alone. The record names nobody for a request hashed by
    /// its text: a hash index keys token ids alone ([`Self::fold_keys`]).
    /// A single request the model's index decides alone is named the
    /// index's holders and no other ([`Self::index_alone`]).
    ///
    /// Under a tree index the record names nobody here. What such a
    /// decision was sent is read in the tree its host lends
    /// ([`Self::decide_in_tree`]), and a request that no tree decides and
    /// no index names is named no holder. Nor is the index asked there for
    /// a reader of its holders in a tree alone ([`Self::looks_up`]). Such
    /// a reader's table rules no warming row ([`Self::read`]), so a
    /// warm-up stage of its profile says nothing of the request.
    ///
    /// The warming rows are the table's whose naming has not ended at the
    /// request's instant: whole within the cap, a draw of the cap past it.
    ///
    /// A request held to `places` is named the rows among them: the index
    /// is asked within them ([`Self::mask`]), and the record's holders and
    /// the warming rows outside them are passed over before a cap counts.
    /// So a row outside the places takes no room from one among them.
    ///
    /// Returns what was read of the record, where it was read: the pick's
    /// write stands on it.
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
        // The record is read where it speaks for a row of the list. A
        // decision that is named its rows reads it under a hash index, and
        // under a tree index for a reader under an accounting time. That
        // test stands first, so under a tree index nothing more is asked
        // of the record with no time. Under a tree index the record names
        // a request hashed by token blocks alone: one hashed by its text
        // reads no time, is named nobody and writes nothing, as with none.
        let record = self.record.as_deref().filter(|_| {
            self.named_by_record()
                && hashed
                && (self.boundaries.is_some() || facts.hash_kind == HashKind::Token)
                && self.recorded(facts.hash_kind, self.reader, None)
        });
        let mut read = None;
        // The record that names behind the index: none for a reader of
        // sent prefixes alone, which it names first.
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
            // Under an accounting time the record names a worker the index
            // holds a block for too. The two stand as one holder with both
            // counts, as under a reader of sent prefixes alone below.
            if indexed != 0 && indexed != holders.len() && self.reader.timed() {
                holders.sort_unstable_by_key(|holder| holder.row);
                one_holder_a_row(holders);
            }
        }
        holders.sort_unstable_by_key(|holder| holder.row);
        // A reader that reads sent prefixes alone is named a worker by the
        // record whatever the index holds for it, and the index may name
        // that worker behind it. The two stand as one holder with both
        // counts, as one entry of a column does: a read of the rows takes
        // a row's first entry.
        if first != 0 && first != holders.len() {
            one_holder_a_row(holders);
        }
        self.name_warming(facts, places, warming, picked, live);
        read
    }

    /// Holds a naming that filled its cap to the test the pass itself asks
    /// of a row (`kept`, [`Engine::keeps_for`]), ahead of the decision: a
    /// cap full of holders the pass refuses would hide a holder it takes.
    ///
    /// The holders are asked in the list's order up to the first the pass
    /// keeps, and where one passes the naming stands as made. Where none
    /// does, the index is read once more: [`MORE_CAPS`] caps of holders at
    /// most, within the request's mask less the holders refused, by a draw
    /// of its own. They are asked in the lookup's own order, the deepest
    /// first and one depth's in an order of the draw's, and those that pass
    /// stand, a cap of them at most ([`stand_kept`]). Where none does, the
    /// first naming stands as it was made: the pass drops its rows itself,
    /// or reads them where a soft filter of it steps aside. Where the test
    /// answers none the naming stands as made too.
    ///
    /// The second read is the index's alone. Where the naming asks the
    /// index nothing, it stands as made and the test is not asked: a
    /// request hashed by its text, and a table that looks no index up
    /// ([`Self::looks_up`]). Such a naming holds the record's holders alone
    /// ([`Self::named_by_record`]), and the record is not read again.
    ///
    /// The holders named first are still a draw of the cap, tested behind
    /// the draw. And a holder the pass takes is not named where five caps
    /// of refused holders stand ahead of it.
    ///
    /// A naming short of its cap is not read past, also where the cap cut
    /// its lookup: the record of sent prefixes and the index can name one
    /// worker twice, and it counts once ([`Self::name`]). The test is asked
    /// by the count of the holders that stand, here and where a draw asks
    /// it.
    ///
    /// `tested` says who asked the first test. A decision that is asked
    /// once has it asked here, ahead of it. One that may be asked again
    /// ([`Again`]) leaves it to its draw, whose join asks the pass's own
    /// filters about each holder named: where they kept none, the draw
    /// made no decision and said so ([`Decision::asks_again`]), and no
    /// holder is asked a second time here. The test is then asked of no
    /// holder, for whether it answers at all.
    ///
    /// [`Engine::keeps_for`]: crate::engine::Engine::keeps_for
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
        // The second read is the index's: where the naming asks it nothing,
        // the naming stands as made, and the test is not asked.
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
        // The mask the second read is kept within: the request's own, by
        // the naming's rule ([`Self::mask`]), written here.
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
        // No holder of the first naming passes: each leaves that mask.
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
        // The lookup's own order: the deepest first, and one depth's
        // holders in an order of the draw's own.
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

    /// The depths, in blocks of the request, that a hash index keys it at:
    /// the whole blocks under each of `boundaries`, the view's
    /// ([`Self::blocks_of`]), ascending. Two boundaries that end in one
    /// block are one depth, and a boundary under one block is none.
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
    /// hash, and its host counted fewer ids than one block holds. The size
    /// is the one that hashed the prompt: the request's own where it states
    /// one, else the view's ([`RequestFacts::block_size_or`]). The size a
    /// host's index knows by then is not asked. Such a request's one hash
    /// is of what it has, which is no block's hash. A request whose host
    /// states no count of its ids is read as holding a block, and so is
    /// one that carries a second hash, whatever count its host states.
    fn under_one_block(&self, facts: &RequestFacts<'_>) -> bool {
        // The count of hashes stands first: a request that carries a
        // second hash pays one test here.
        facts.block_hashes.len() < 2
            && facts.hash_kind == HashKind::Token
            && facts.prompt_tokens != 0
            && facts.prompt_tokens < facts.block_size_or(self.block)
    }

    /// The request's keys of the record of sent prefixes into `keys`: one
    /// a block ([`PrefixPredictor::fold_into`]). Under either kind of
    /// index a request of token ids that holds no whole block has no key
    /// ([`Self::under_one_block`]): the classic policy's tree stores a
    /// prompt's whole pages and none of a prompt under one page, its
    /// accounting keys a prompt's whole blocks, and its placement map keys
    /// no prompt shorter than its first boundary. Under a hash index the
    /// keys are one a boundary of the view the request reaches, the fold
    /// through the boundary's last whole block ([`Self::depths`]), as a
    /// consistent-hash stage keys a prefix: the heads the classic policy
    /// keys its placement map by. A boundary counts in whole blocks, where
    /// the classic policy asks for its every token. A request of token ids
    /// reaches a boundary that holds a whole block where it carries a hash
    /// for each block under it. A request that carries fewer hashes than
    /// the first depth counts has no key, and neither has one hashed by
    /// windows of its text, since such an index keys token ids. The record
    /// names a request with no key nobody and takes no placement for it.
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

    /// Reads the record of sent prefixes for the request: the deepest key
    /// of it that a worker the record speaks for was sent, as a count of
    /// keys, and the workers sent it, into `deepest`. `reader` is the
    /// reader's word the record speaks by ([`Self::recorded`]), which the
    /// read keeps for its pick's write. The request's keys
    /// are folded into `keys` ([`Self::fold_keys`]). The record's lock is
    /// held as a reader for the one read and given back before a row is
    /// chosen. A request with no key reads no block: no lock is taken.
    ///
    /// A read under the reader's accounting time ([`Self::timed`]) asks
    /// the deepest block's stamp, behind one test of the reader's word that
    /// every read makes. The block then speaks for every worker
    /// sent it while its stamp is inside the reader's time. Behind the
    /// time it speaks as under no time: for the workers the rule names to
    /// a reader of cache events, and for no other. With none of those the
    /// record names nobody on the request and says no depth of it. The
    /// block is not looked for again at a shallower depth.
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
        // The rule's word of every worker is the call's: asked once, ahead
        // of the holders the walk asks of.
        let every = Self::every_worker(facts.hash_kind, reader);
        let usable = |id: WorkerId| {
            self.row_by_id(id).is_some_and(|row| {
                // The check is a conditional statement. A debug assertion
                // turns off its test alone, and the closure would hold
                // what the test names in a release build too.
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
            // A repeat writes nothing and so moves no stamp: under a time
            // the request's end is fresh where it was stamped at this very
            // instant too.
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

    /// Reads the record for the request by the reader's word `reader`
    /// ([`Self::read_record`]) and, beside
    /// it, the writes the calling thread keeps for the record (`waiting`),
    /// each as the record will hold it: a thread reads what it wrote.
    fn read_written(
        &self,
        record: &PrefixRecord,
        facts: &RequestFacts<'_>,
        reader: Reader,
        (keys, deepest): (&mut Vec<u64>, &mut Vec<WorkerId>),
        waiting: &Waiting,
    ) -> (u32, RecordRead) {
        let (_, mut read) = self.read_record(record, facts, reader, keys, deepest);
        // The time's word is the call's: asked once, ahead of the writes.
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
            // A waiting write speaks where it is deeper than the record. At
            // the record's own depth the record's holders stand alone, so a
            // pick's write starts from what the record holds for its worker.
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

    /// The record's holders of the request, behind the holders already
    /// named and in the room the cap leaves: the workers sent the deepest
    /// block of it that a worker the record speaks for was sent, a draw of
    /// them where they would fill more than the room. The deepest block is
    /// the list's, as a tree's walk finds it: a request held to `places` is
    /// named the workers sent it among them, and none sent a shorter one.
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
        // A single decision reads by the word its table read.
        let reader = self.reader;
        let (blocks, read) = self.read_written(record, facts, reader, (keys, deepest), waiting);
        let base = holders.len();
        let room = self.cap.saturating_sub(base);
        if room == 0 {
            return read;
        }
        let mut seen = 0usize;
        for &id in deepest.iter() {
            // The read kept the workers the record speaks for: each has a
            // row by the reader's word.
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
                // Past the room each worker is as likely to stand as another.
                let drawn = below(draw, count(seen)) as usize;
                if drawn < room {
                    holders[base + drawn] = holder;
                }
            }
        }
        read
    }

    /// The list's warming rows at the request's instant, into `warming`.
    /// In place in both namings: a list with none costs a test, not a call.
    /// A request of text is named them as any other: the warm-up stage
    /// takes no turn at it, and a picker that joins named rows to its draw
    /// still compares them by the profile's other stages.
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
        // Nobody before the ruling names them, and each row until its end.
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
        // Past the cap, a draw of the cap by position: each row as likely
        // as another, none twice.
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

    /// Fills `column` from the match of a token tree its host lends: a
    /// pair's side's, from the tree lent for the side ([`walk_side`]), and
    /// a single decision's that is handed its column whole, from the tree
    /// lent the place ([`Self::decide_by_column_in_tree`]). It holds what
    /// the table read of each worker, as [`Self::fill`] stands it, and for
    /// the workers of the list among `sent`, the tenants of the deepest
    /// node the request's prefix reaches, its first `blocks` blocks as sent
    /// to them. A column has an entry a row, so nothing is capped and
    /// nothing drawn. The index and the record of sent prefixes are not
    /// asked.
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
        // A match under one block, or of nothing behind the marker, names
        // nobody: no row is looked up.
        if blocks == 0 {
            return;
        }
        for address in sent {
            self.rows_at(workers, address, |row| {
                if let Some(entry) = column.write(row) {
                    entry.predicted_blocks = blocks;
                }
            });
        }
    }

    /// The token tree a pair's side over the place can be decided inside:
    /// its profile reads sent prefixes under a tree index
    /// ([`Self::side_lent`]), the model's index holds no block, and the
    /// host lends the place a token tree. Under an index that holds a
    /// block the side reads the index and the record.
    fn side_tree(&self) -> Option<&TokenTree> {
        if !self.side_lent || self.holds {
            return None;
        }
        self.sent[sent_slot(HashKind::Token)].as_deref()
    }

    /// The table and its tree, where a pair's side over the place is
    /// decided inside that tree: the place has a tree for its side
    /// ([`Self::side_tree`]), and the request names its entry in a tree
    /// of that page (`entry`). It is asked for a request hashed by token
    /// blocks alone: one hashed by its text keeps to the other road
    /// ([`PoolAffinity::sides_may_walk`]).
    fn side_walks<'p>(
        &self,
        entry: &mut Entry<'p, impl FnOnce(usize) -> Option<TokenKey<'p>>>,
    ) -> Option<(&Self, &TokenTree)> {
        let sent = self.side_tree()?;
        entry.names(sent.page_size()).then_some((self, sent))
    }

    /// The token tree a decision that is handed its column whole can be
    /// decided inside ([`Self::decide_by_column_in_tree`]): its profile
    /// reads sent prefixes under a tree index ([`Self::column_lent`]), the
    /// model's index holds no block, and the host lends the place a token
    /// tree. Under an index that holds a block such a decision reads the
    /// index and the record, as a pair's side does ([`Self::side_tree`]).
    fn column_tree(&self) -> Option<&TokenTree> {
        if !self.column_lent || self.holds {
            return None;
        }
        self.sent[sent_slot(HashKind::Token)].as_deref()
    }

    /// The token tree this table holds for a decision that is handed its
    /// column whole ([`Self::column_tree`]) and the request's entry at
    /// that tree's page: none where the host names no entry there. It
    /// stands out of line, as the road it opens does
    /// ([`Self::decide_by_column_in_tree`]): a request that carries its
    /// list of hashes runs neither.
    #[inline(never)]
    fn column_key<'p>(
        &self,
        token_key: impl FnOnce(usize) -> Option<TokenKey<'p>>,
    ) -> Option<(&TokenTree, TokenKey<'p>)> {
        let sent = self.column_tree()?;
        Some((sent, token_key(sent.page_size())?))
    }

    /// Fills `column`, one entry a worker of the list of `rows` workers in
    /// the list's order: what the table read of each worker, its age
    /// brought to the request's instant, and over it what the request's
    /// holders hold. The thread's copy of the table's column stands from
    /// its last decision where that decision took this table
    /// ([`Column::stand`]): the list is copied once a thread while the
    /// table stands, and not once a decision.
    ///
    /// The index says what the rows it speaks for hold, every holder with
    /// its own depth, in one lookup. The record of sent prefixes says it
    /// for the others: the workers sent the deepest block of the request
    /// that such a worker was sent. A column has an entry a row, so nothing
    /// is capped and nothing drawn. As for the rows a decision is named,
    /// the index is asked for a request hashed by token blocks alone and
    /// the record for a request of either kind: for the rows the index does
    /// not speak for, and for every row where the request is hashed by its
    /// text or the column's reader reads sent prefixes alone (`reader`,
    /// [`Self::recorded`]). An entry then holds both counts. The record is
    /// asked for no row of a single request the model's index decides
    /// alone ([`Self::index_alone`]).
    ///
    /// Returns what was read of the record, where it was read: the pick's
    /// write stands on it.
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
            // As where a decision is named its rows: no holder of a number
            // handed on since the table read it.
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

/// The holders that a naming's first test is asked of
/// ([`Table::name_kept`], [`Table::sent_kept`]): `holders`, and none of
/// them where a draw's own filters refused each one (`tested`). Asked of
/// none, the test still says whether it answers at all.
fn untested(holders: &[AffinityHolder], tested: bool) -> &[AffinityHolder] {
    if tested {
        &[]
    } else {
        holders
    }
}

/// What stands of a naming's second read ([`Table::name_kept`],
/// [`Table::sent_kept`]): the holders of that read the pass keeps, taken
/// in the order `holders` hands them, `cap` of them at most, and put in
/// the list's order. Where the pass keeps none, the holders `first` named
/// stand, as the naming made them. `kept` is asked from behind each holder
/// it kept, so no holder is asked twice, and not past the cap's last.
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

/// One list's column as a thread keeps it from one decision to the next:
/// the copy of a table's column a decision reads ([`Table::fill`]). The
/// copy stands while the thread's next decision takes the same table: that
/// decision puts back the rows the last request's holders were written
/// into and moves every age by the time since, where it once copied the
/// list again. A decision that takes another table, a list of another
/// length or an earlier instant copies the table's column whole.
///
/// The entries a decision reads are the ones a copy made at its own
/// instant holds: a row put back is the table's own entry at the age the
/// copy stood at, and an age moved twice has moved by the sum, the adds
/// saturating as one add does.
#[derive(Debug, Default)]
pub(super) struct Column {
    /// One entry a row of the list the last fill was asked for.
    entries: Vec<AffinityFacts>,
    /// The table the entries stand for ([`Table::serial`]): zero for none.
    of: u64,
    /// How many of the table's entries stand at the head of `entries`: the
    /// rows behind them hold nothing, as a list longer than its table's
    /// column reads.
    read: usize,
    /// The milliseconds past the table's read the entries' ages stand at.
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

    /// Shows no row to a decision whose side reads no affinity. The copy
    /// stands on: nothing is cleared.
    pub(super) fn rest(&mut self) {
        self.shown = false;
    }

    /// Brings the entries to the column of the table numbered `serial`,
    /// `table`, for a list of `rows` workers, each age `later`
    /// milliseconds past the table's read, and nothing of a request
    /// written. A row past the table's column holds nothing, just
    /// admitted, and an entry past the list is dropped.
    // In line at its two callers, a side's fill from the record and from
    // a tree's match: as a call it cost a pair's decision whose sides
    // read the record 40 instructions, counted with Callgrind.
    #[inline(always)]
    fn stand(&mut self, serial: u64, table: &[AffinityFacts], rows: usize, later: u32) {
        self.shown = true;
        let stands = self.of == serial && self.entries.len() == rows && self.later <= later;
        if stands {
            // The rows the last request's holders were written into, put
            // back as the copy held them: the table's entry, at the age
            // the copy stands at.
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
    /// The rows of a tree's first draw, which its pass refused: the second
    /// draw passes them over.
    refused: Vec<u32>,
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
    /// The stamp of the write's own pick, where its reader read under an
    /// accounting time: the write is made with it whenever it is made, so
    /// a placement that waited is never read as newer than its pick. A
    /// block another write stamped since keeps that later stamp ([`Kept`]).
    stamp: Option<u32>,
}

impl WaitingWrite {
    /// Whether the write's pick lies within `within` milliseconds before
    /// `now`: by the stamp it states. A write that states none lies within
    /// no time.
    fn stamped_within(&self, now: u32, within: u32) -> bool {
        self.stamp
            .is_some_and(|stamp| now.wrapping_sub(stamp) <= within)
    }

    /// The write ends unwritten and is counted as left out. One that a
    /// leave told since its naming had stopped is not: it would have
    /// written nothing ([`PrefixRecord::write`]).
    fn leave_out(&self) {
        if self.record.left.load(Ordering::Relaxed) == self.left {
            self.record.left_out.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The writes of the calling thread that met a held lock
/// ([`PrefixRecord::write`]). No decision waits for a record's lock: a write
/// that met it held is kept here. What is kept here is written on only
/// where its thread comes to a record's write again: behind that write,
/// unless it is kept too ([`write_behind`]), and behind a repeat, which
/// makes none ([`PrefixRecord::repeats`]). Under a tree index a decision
/// that is named its rows comes to none ([`Table::named_by_record`]).
/// Until a kept write stands the thread's own reads of the record can
/// read it beside the record ([`Table::read_written`]), so the next turn
/// of a conversation that reads the record on the thread can hold the
/// worker of the turn before. Another thread reads it once it stands.
///
/// A thread keeps the newest eight, each as long as its request's blocks. A
/// write that eight newer ones push out, or that is kept as its thread's
/// buffers go, is left out and counted ([`Affinity::left_out`]), unless a
/// leave had stopped it.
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

    /// The kept writes that stand for `record` at its leave number `left`,
    /// the oldest first. A leave told since stops a write, so it names
    /// nobody: such a write is passed over, as one kept for another record
    /// is.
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

    /// Takes out the write that waits for `target` with a leading part of
    /// the request of `keys`, which that request's own write continues, and
    /// returns how many of its blocks stand. A write named before a leave
    /// told since (`left`) hands on no progress: the worker may be a new one.
    ///
    /// Where the two counts differ and the kept write's is its record's
    /// still, the request's own naming is the older one. Its write stops
    /// at the record ([`PrefixRecord::write`]), so the kept write is not
    /// taken out: it stays for its own turn ([`Self::write_on`]). In line
    /// in each of the two writes behind a pick.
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

    /// Keeps the write of `keys` for `target`, `done` of its leading blocks
    /// standing. The buffer goes with the write and `keys` takes a spare
    /// one. Where the thread keeps the most, the oldest leaves for it.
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

    /// Writes on, the oldest first, until a write that can stand meets a
    /// held lock. A stale one ends at its turn, at a held lock too, and the
    /// next is written on. A write that waited is a use at `tick`, the tick
    /// of the pick that writes it on, and not at its own older one: it sets
    /// no block's last use back. A pick named ahead of the write may hold
    /// the older tick: a pair's, where a stage asked for the write's
    /// decision inside the pair's own.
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

/// The record's write behind a pick of `target` that `read` named: the
/// request of the thread's keys, on from the blocks the target holds, then
/// the writes the thread keeps ([`Waiting`]). `held` says the naming found
/// the target among the workers sent the request's deepest block. A request
/// that meets the lock held is kept, with whatever waits behind it. A stale
/// one is not: it ends there, and what waits behind it is written on.
///
/// `read` goes by reference: here, through the two writers that call this
/// one, and to the record's test of a repeat ([`PrefixRecord::repeats`]).
/// By value a caller built its 32 bytes again on the stack at every call.
fn write_behind<S: Stamp>(
    record: &Arc<PrefixRecord>,
    buffers: &mut Buffers,
    read: &RecordRead,
    held: bool,
    target: WorkerId,
    stamp: S,
) {
    let Buffers { keys, waiting, .. } = buffers;
    // The target holds the naming's depth where the naming found it there
    // in the record, and what a waiting write of the request's leading part
    // had written of it.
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

/// The record's part behind a pick of `target` that `read` named and the
/// record speaks for: a repeat writes on what the thread keeps, and any
/// other pick is written ([`write_behind`]). In line at each of its
/// callers: one states a stamp and one states none.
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
    // The key's own call hands out the pointer alone: what a decision
    // answers through that call is copied on its way out of it.
    let buffers = BUFFERS.with(Rc::clone);
    let Ok(mut buffers) = buffers.try_borrow_mut() else {
        // A stage asked for a decision from inside this one, on this
        // thread: that decision takes buffers of its own.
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

/// One single decision of a profile whose stages read affinity.
///
/// It names the request's rows from the host's own data, hands them to
/// `decide` in the request's facts ([`RequestFacts::named`]) and returns
/// what `decide` answers. Of those rows the holders are a lent tree's
/// match, the holders a lent placement map names, or the holders the
/// model's index of cache events names for a request hashed by token
/// blocks. Under a hash index, where no lent placement map decides the
/// request, the engine's record of sent prefixes can name holders too
/// (`Table::named_by_record`), and a pick can be written there: for the
/// target the request goes to, the first one its caller sends to
/// (`sends_to`), where the record speaks for it. The record says where a
/// prefix was sent, and whom it speaks for is its rule's answer
/// (`Table::recorded`). Under a tree index the record speaks for no
/// worker of a decision that is named its rows, and no prefix is written
/// behind its pick but by a tree's own store: a request that no tree
/// decides and no index names is named no holder.
///
/// `workers` is the list the decision is made over and `pool` what the
/// engine keeps beside that list. `ids` holds the workers' ids by their
/// place in the list, and a pick's first target names its worker by that
/// place and that id. `facts` carries the request's block hashes and the
/// decision's instant ([`RequestFacts::now_micros`]) on the one clock of the
/// engine's decisions.
///
/// A request whose host filled a column or named rows itself passes straight
/// to `decide`. So does every request of a phase none of whose bindings
/// reads affinity ([`Engine::needs_for_phase`]): that is one test, and the
/// list keeps no table for it. Under a document where another binding of
/// the phase reads affinity, a profile that reads none passes on behind its
/// list's table, which says so. A profile that reads affinity and is named
/// no row (it shows its rows to a plugin, whose stage reads the column
/// whole) is handed its list's column, in [`RequestFacts::affinity`]:
/// one entry a worker of the list, as a side of the engine's pair decision
/// is handed, with the record of sent prefixes read by that profile's own
/// word. Where it reads sent prefixes alone, the column holds what the
/// record holds for every worker.
///
/// `token_key` names the request's entry in the host's token tree of sent
/// prefixes ([`TokenKey`]), given the tree's page in ids. It is called
/// at most once. Under a tree index it is called only where the host lends
/// the place such a tree ([`CacheIndexes::token_tree`]): its profile reads
/// a record of sent prefixes and is named rows, and the model has no index
/// of cache events that holds a block or the profile reads its holders in
/// a tree alone. A request it names an entry for is decided inside the
/// tree's match.
/// `text_key` names the entry of a request hashed by its text in the host's
/// string tree ([`TextKey`]). It is called at most once, of such a request
/// that was named no token entry, and only where the host lends the place
/// a string tree ([`CacheIndexes::string_tree`]), whatever the model's
/// index holds. A request it names an entry for is decided inside that
/// tree's match. `decide` is called once either way.
///
/// Where the host lends the place a placement map under a hash index
/// ([`CacheIndexes::placement_map`]), `token_key` is called once, at a page
/// of one token, and no tree is asked for: a request it names an entry for
/// is decided inside that map.
///
/// `sends_to` says whether the request's caller sends it to a target of the
/// pick ([`RequestMaker::sends_to`]). A decision made inside the tree's
/// match or a lent placement map, and one the record is written behind,
/// asks it of the pick's targets, best first: the tree stores the request's
/// pages, the map its heads and the record its prefix, for the first one it
/// takes. No other decision asks it.
///
/// A pick states what its first target holds of the request ([`Overlap`]),
/// from the rows its decision was given: the rows named here, from the
/// host's data or from a tree's match, the column filled here, a column its
/// host filled or the rows its host named. A decision whose own profile
/// reads no affinity states nothing, whether it is given no rows or the
/// rows of its binding's shadow.
///
/// A request decided inside a tree's match states the match's own two
/// numbers for a worker named among its holders: the match's size and the
/// request's, in the tree's unit, tokens or UTF-8 bytes
/// ([`OverlapSource::Tree`](crate::engine::OverlapSource::Tree)). Any
/// other worker is a miss of the request's blocks. A gateway's classic
/// cache-aware policy observes the same two numbers of such a request,
/// whoever it chose, so the two differ in two places. A pick that is none
/// of the match's holders states a miss, where the classic policy observes
/// the match's share. Past the cap the holders named are a draw, so a
/// holder the draw left out states a miss too.
///
/// A request decided inside a placement map its host lends states no
/// share, whoever it goes to: the classic policy observes no match ratio
/// under a hash index. Under a count of sends that credits a send's
/// remainder its pick of a worker the head names states the head, for
/// that count alone
/// ([`OverlapSource::Map`](crate::engine::OverlapSource::Map)). This
/// entry hands that road no test of a holder: a
/// head whose holders `decide` then drops is not passed for a shallower
/// one.
///
/// The rows live in the calling thread's buffers until this returns:
/// `decide` reads them and keeps nothing of them. Nothing is allocated once
/// the buffers have grown, but where a table is read (once a list, then by
/// one decision a second and by one behind a number the index handed on),
/// by a tree's own match and write, by the record's own write and sweep,
/// by a placement map's write of a holder its head did not hold (the
/// holder's address, and the head's list where the head is new), by what
/// the host's own `token_key` and `text_key` allocate for the entry they
/// name, and by a decision asked for from inside another on its thread,
/// which takes buffers of its own.
///
/// Under a document a binding of which matches by a fact of the request,
/// a model's requests are decided by more profiles than one, and a list
/// keeps one table of holders. A request is named its holders where the
/// profile that decides it reads them: any other is decided here with no
/// holder named, and nothing is kept of where its prompt went. The
/// engine's own single decision asks that ahead of the lookup, and enters
/// past this test.
///
/// Under a binding whose canary profile alone reads who holds a prompt,
/// the list's table is read by that profile's words, and a request is
/// named its holders where the canary decides it. A caller of this entry
/// brings its whole decision, which asks no canary
/// ([`Engine::decide`](crate::engine::Engine::decide)): the binding's own
/// profile decides every request, and it reads no holder. So each request
/// of such a place is decided here with no holder named, and nothing is
/// kept of where its prompt went. The engine's own single decision asks
/// its canary ahead of the lookup, and enters past this test too.
///
/// [`Engine::needs_for_phase`]: crate::engine::Engine::needs_for_phase
/// [`RequestMaker::sends_to`]: crate::engine::RequestMaker::sends_to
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
    // Under a document a binding of which matches by a fact of the request
    // a request is named its holders where the profile that decides it
    // reads them, from the table of that profile's rows, and any other
    // takes the whole pass here.
    let engine = spec.engine();
    let mut pool = pool;
    if engine.matches_requests() {
        let rows = engine.names_holders(facts);
        if rows == 0 {
            return decide(facts);
        }
        pool = pool.of_rows(rows, spec);
    } else if engine.canary_holds_alone_for(facts.model, facts.phase) {
        // The place's holders are its canary's alone, and the decision
        // brought here asks no canary: the binding's own profile decides,
        // which reads none, and takes the whole pass here.
        return decide(facts);
    }
    let hashed = || None;
    // No test of the pass's is handed here: a naming stands as made.
    let kept = |_: &RequestFacts<'_>, _: &[AffinityHolder], _: bool| None;
    // This call is handed no instant: a request that reaches a boundary of
    // a lent placement map reads the process clock, once. Its decision is
    // asked once, so no naming handed it says its cap.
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
/// decode, and answers the decision where it stands: its maker states it
/// there. For a lent tree's walk, whose decision the pass's hand keeps in
/// the room its request's keeper lends ([`Keeps::keep`]). Held as a value,
/// that decision was copied out of the walk's own place and again into the
/// room, 30 instructions each, counted with Callgrind.
fn written_into(room: &mut Room, decision: Decision) -> &mut Decision {
    let answer = DecideOutcome {
        decision,
        lease: None,
        decode_session: Session::NONE,
    };
    &mut room.insert((answer, false)).0.decision
}

/// What the lookup that names a request's holders is handed of the
/// decision's own pass ([`decide_hashed_lent`], `kept`): the test the pass
/// asks of a row, and the room the keeper of the request's answer lends.
///
/// A test handed alone is one, and lends nothing: the lookup of such a
/// caller holds no code of a room. The pass that places a made single
/// request hands its test beside the room it lends ([`Lending`]). So the
/// room rides in a value the lookup is handed by reference already, and no
/// call on the way to a lent tree's walk takes an argument for it. `'r` is
/// the time the room is lent for.
pub(super) trait Keeps<'r> {
    /// The test's own type: the lookup hands it on as it was handed it.
    type Test: Fn(&RequestFacts<'_>, &[AffinityHolder], bool) -> Option<Option<usize>>;

    /// The test the pass asks of a row.
    fn test(&self) -> &Self::Test;

    /// Keeps the decision a lent tree's walk makes (`make`), and answers
    /// it where it stands: in the room the keeper of the request's answer
    /// lends, which this write takes, or in the walk's own place (`own`)
    /// where no room is lent. The room is taken by this write and by
    /// nothing else, so a room taken holds a decision.
    fn keep<'d>(
        &self,
        own: &'d mut Option<Decision>,
        make: impl FnOnce() -> Decision,
    ) -> &'d mut Decision
    where
        'r: 'd;

    /// Whether a walk took the room: its decision then stands there, and
    /// the value the lookup answers states none.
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

    // The walk's own place takes the decision as its maker returns it,
    // as where no caller lent a room.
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
/// answer lends ([`Keeps`]). The room is taken once, by the lent tree's
/// walk that writes its decision there, and this says so behind the lookup
/// ([`Keeps::took`]). A decision made on any other road leaves the room
/// here, and is answered as its value.
///
/// The word of a room taken stands here, in the caller's own frame, and
/// the caller reads it once behind the lookup: the lookup is handed no
/// place of the caller's to write it through.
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
    /// `test` beside `room`, which is nothing for a caller that lends
    /// nothing.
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

    // The decision is made first, and the room is asked for behind it: a
    // maker that panics leaves the room where it was. The word of a room
    // taken is written behind the decision, so it says a room that holds
    // one.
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

/// What a caller of the lookup that names a request's holders says of the
/// decision it hands ([`decide_hashed`]): whether that decision may be
/// asked again.
///
/// One that may is handed a full naming with its cap said filled
/// ([`Cap::Filled`]). Its draw holds the holders named to the pass's own
/// filters where they join it. Where the filters keep none it makes no
/// decision and answers so ([`Decision::asks_again`]), as does every road
/// of it that asks no filter about a holder. The lookup then reads past
/// the holders refused and asks the decision once more
/// ([`Table::asked_again`], [`Cap::ReadPast`]). So a naming whose holder
/// passes costs no test of its own. A naming under its cap says nothing of
/// it, and its decision is the one a caller that may not be asked again
/// hands: the lookup tells the decision, beside its facts, whether their
/// naming says the cap ([`decide_hashed`]).
///
/// One that may not is asked once: a full naming is held to the pass's
/// test ahead of it ([`Table::name_kept`], [`Table::sent_kept`]).
///
/// The word is a type's: a caller's lookup holds one of the two roads and
/// no test of the other.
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

/// [`decide`] for a request whose making may have left its prompt's block
/// hashes out of `facts`. `hashed` answers the whole list where it did
/// ([`Made::hashed_whole`]) and `None` where the facts hold it. It is asked
/// on the roads that read the list, by an index of cache events and by the
/// record of sent prefixes, once, and those roads decide by a copy of the
/// facts that holds it. A request decided inside a lent tree's match reads
/// none of the list, and asks nothing. Nor does a request that is named
/// its rows under a tree index where its table looks no index up
/// (`Table::names_by_hashes`).
///
/// `kept` is the test the decision's own pass asks of a row, for the holders
/// a naming names: asked of them in the list's order, it answers the place
/// among them of the first the pass keeps, and `None` in that place where
/// it keeps none. It answers `None` whole where the pass alone can say
/// which rows stay, and the naming then stands as made: for a profile
/// whose filters are asked of no row ahead of the pass
/// ([`Engine::keeps_for`]). Two roads ask it. A lent placement map asks it
/// of each head's holders ([`Table::decide_in_map`]), with the word `true`:
/// it then answers `None` whole too for holders that soft filters alone
/// refuse where no other worker the request may take passes every filter,
/// since a soft filter then steps aside in the pass. A naming of a tree's
/// or of the index's that fills its cap asks it with the word `false`
/// ([`Table::sent_kept`], [`Table::name_kept`]): a full cap passes its
/// holders over only for holders this test keeps, and no soft filter
/// steps aside where a worker passes every filter. A naming under its cap
/// never asks it.
///
/// `A` says whether `decide` may be asked again ([`Again`]). Such a
/// decision's own draw asks the first of those two tests of a full naming,
/// and `kept` is asked behind a draw that refused the naming.
///
/// `decide` is handed the facts to decide by, and one word beside them:
/// whether their naming says its cap ([`Cap::Filled`], [`Cap::ReadPast`]).
/// The word is `true` only under an `A` that may be asked again, for a
/// naming of the table's that fills its cap. At every other ask it is a
/// constant. So a caller that hands two decisions by the word pays no test
/// of it where the plain one is asked, and each ask made ahead of the
/// table holds that decision's one call: two of them stand in this body,
/// which a host's guarded pass holds in line.
///
/// `now` answers the decision's own instant. It is asked once, by a request
/// that reaches a boundary of a placement map its host lends
/// ([`Table::decide_in_map`]), and by no other: the map's holders live and
/// are written by that instant.
///
/// The test handed here lends nothing, and every decision is answered as
/// its value. The pass that lends the room of its request's answer asks
/// the same lookup with that room beside its test
/// ([`decide_hashed_lent`]): this entry is that one behind no call.
///
/// [`Made::hashed_whole`]: super::made::Made::hashed_whole
/// [`Engine::keeps_for`]: crate::engine::Engine::keeps_for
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

/// [`decide_hashed`] for a caller that hands, beside its test, the room the
/// keeper of the request's answer lends (`kept`, [`Keeps`], [`Lending`]).
/// A lent tree's walk writes its decision into that room and `kept` says
/// so behind this call ([`Keeps::took`]): the value answered here then
/// states no decision ([`Table::decide_in_tree`]), and its caller reads
/// the room. Every other decision is answered as its value, and a caller
/// whose test lends nothing is answered every one so.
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
/// answer: where a leave was told since, the answer's worker may be the
/// one that left, and its prompt is stored for no target.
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
        // No places: a request held to places never comes here. The keyed
        // entry answers nothing for it (`Engine::decide_keyed_among`), so
        // its decision hands the naming its places itself.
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

/// The deepest prefix of a request that a worker of its list holds by the
/// model's index of cache events, in blocks of the request: a single
/// request's list, or a pair's prefill list. It is what the estimate of a
/// request's uncached tokens takes off its prompt's size
/// ([`RequestFacts::held_blocks`], [`RequestFacts::uncached_tokens`]). `0`
/// where the index names no worker of the list for the request, and where
/// the list's table holds no index: its host hands none for the model, or
/// the table took a placement map.
///
/// The list's own table is asked, whichever profile's rows a decision of
/// the request is named from: the index is the model's, one for every
/// profile of it. The parameters are [`decide`]'s, and `facts` hold the
/// request's block hashes and its instant. Nothing is allocated once the
/// calling thread's buffers have grown, but where a table is read.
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

/// One list's column for a decision that reads a column in the rows' place:
/// each side of the engine's pair decision, by the side's own list and
/// `phase` ([`decide_by_columns`]).
///
/// `column` is emptied and filled with one entry a worker of `workers`, in
/// the list's order: the worker's age, what the model's index holds for it
/// and what that gained since its admission, and what the worker holds of
/// the request, by the index where the index speaks for the worker and by
/// the record of sent prefixes where it does not: for every worker where
/// the request is hashed by its text. The record is read by the word of the
/// side's own profile, which the list's table read with its other words of
/// the document ([`Table::side_reader`]): under a profile that reads sent
/// prefixes alone the record speaks for every worker of the list, whatever
/// the index holds for it ([`Table::recorded`]). The caller hands the
/// column to the side it was filled for and to no other.
///
/// The parameters are [`decide`]'s, and `phase` is the phase the list is
/// decided at, which a pair's request does not carry for both its lists.
/// Returns what was read of the record of sent prefixes, where the record
/// speaks for a worker of the list: the read keeps its word, and the write
/// behind the pick asks the rule by it ([`record_by_column`]). Nothing is
/// allocated once `column` and the calling thread's buffers have grown, but
/// where a table is read.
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
    // The table of a place whose stages read no affinity holds an empty
    // column: the fill is asked for an entry a worker of the list, and
    // every worker reads as holding nothing, just admitted. A prefill
    // list's table that was read for a request's estimate holds the
    // index's entries all the same, and no stage of such a place reads
    // them.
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

/// A request's entry in the token trees its host lends a pair's sides, as
/// its maker names it ([`RequestMaker::token_key`]). The maker is asked at
/// most once a decision: by the first side whose table holds such a tree
/// for the request, at that tree's page. Both sides walk by that one key.
/// A key is made for a tree's page, so a side whose tree has another page
/// than the one first asked by walks no tree: it reads the record of sent
/// prefixes, as a side with no tree lent.
///
/// [`RequestMaker::token_key`]: crate::engine::RequestMaker::token_key
struct Entry<'p, T> {
    /// The maker's answer, until it is asked.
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

/// One side of a pair inside the match of the token tree its host lends for
/// the side's phase, around `next`, the rest of the pair's decision, which
/// leaves the decision in `decided`. The tree's walk hands its match here:
/// the side's `column` is filled from it ([`Table::fill_sent`]), by the
/// request's whole blocks the match holds behind the marker's ids, and
/// `next` runs over the column. The same descent then writes the request
/// for the side's worker it goes to, whose address `address` reads off the
/// decision: nobody, where it answers none. The tree holds no lock across
/// `next`, so the other side's walk runs inside this one's.
///
/// A side that walks no tree (`walks` is none) runs `next` over its column
/// as its fill left it.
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

/// A pair's decision over its two lists where a side may be decided inside
/// the token tree its host lends for the side's phase: what
/// [`decide_by_columns`] decides, with each side's tree asked for. The
/// engine's own pair decision takes this road where a list's tables say
/// that a side may walk one ([`PoolAffinity::sides_may_walk`]), and a pair
/// on the other road pays that question alone.
///
/// A SIDE INSIDE ITS TREE. Under a tree index a side whose own profile
/// reads sent prefixes, whose host lends a token tree for the side's phase
/// and whose request, hashed by token blocks, names its entry there
/// (`token_key`) is decided inside that tree's match, where the model's
/// index holds no block ([`Table::side_walks`]). The match fills the side's
/// column, and the same descent writes the request for the side's worker.
/// The record of sent prefixes is neither read nor written for that side.
/// The two sides answer apart: one can walk its tree while the other reads
/// the record, filled and written as on the other road. The entry is asked
/// for once, so two trees are walked where their pages are equal
/// ([`Entry`]): of two pages the prefills' tree is walked, the side asked
/// first, and the decode side reads the record.
///
/// Each list's table is held for the decision ([`in_table`]). The
/// prefills' walk runs around the decodes', which runs around `decide` and
/// `turn`: no tree holds a lock across what it is handed. The first target
/// the request's caller sends to is asked once behind the pick
/// (`sends_to`), by the first side that keeps where the prompt went: a
/// walking side's tree stores the request for its worker of that target,
/// and a side that read its record writes it there ([`record_by_column`]),
/// each where its profile is told of the side.
///
/// THE REQUEST'S LIST OF HASHES. A side that walks its tree reads none of
/// it. The engine's own call makes a pair's request with no block hashed
/// where both lists' words say that their sides may walk
/// ([`PoolAffinity::holds_a_tree`]), and `hashed` answers the whole list of
/// such a request ([`Made::hashed_whole`]). It is asked once, where the
/// facts hold no list and a side walks no tree after all: that side is
/// filled, and its record written, by a copy of the facts that holds the
/// list. A request hashed at its making asks nothing ([`no_list`]).
///
/// [`Made::hashed_whole`]: super::made::Made::hashed_whole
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
    // A side that reads no affinity shows no row: its copy stands on.
    prefill_column.rest();
    decode_column.rest();
    let prefill_list = prefill.filter(|_| reads(Phase::Prefill));
    let prefill_list = prefill_list.map(|list| list());
    let decode_list = reads(Phase::Decode).then(decode);
    let mut entry = Entry {
        ask: Some(token_key),
        named: None,
    };
    // Taken once, where it is asked at all: it stands beside the closure
    // as the entry's question does, so the closure is run by reference.
    let mut hashed = Some(hashed);
    let mut in_tables = |prefill_table: Option<&Table>, decode_table: Option<&Table>| {
        // The entry is asked for once, by the page of the first side that
        // holds a tree: the prefills' ahead of the decodes'.
        let prefill_walks = prefill_table.and_then(|table| table.side_walks(&mut entry));
        let decode_walks = decode_table.and_then(|table| table.side_walks(&mut entry));
        let key = entry.named.as_ref().map(|(_, key)| key);
        // A side that walks no tree is filled as on the other road, by the
        // request's list of hashes. Where the request's making left the
        // list out it is asked for here, once, and such a side reads a
        // copy of the facts that holds it.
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
        // profile is not told of the side, and the caller is asked once.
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
        // The decision's scratch goes to the decision and then to what its
        // caller turns behind it, as on the other road. The decision is
        // made in a room of this walk, as on the columns' road it is made
        // in the caller's ([`decide_by_columns`]).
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
        // A tree asks for the worker once, so the decision was made there.
        // Were it not asked, the pair is decided here over the columns as
        // they stand, and that tree stores nothing.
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

/// The facts a side that walks no tree is read by, where the request's
/// making left its list of hashes out: a copy of `facts` that holds the
/// list `hashed` answers, kept in `whole`, and `facts` themselves where it
/// answers none, or was taken already. Cold and out of line: the copy is
/// a request's facts whole. `hashed` is taken through a reference: a
/// closure that took it by value would be run by value itself, and moved
/// whole into each closure that runs it.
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

/// What [`decide_in_trees`] is answered for the list of a request whose
/// making hashed its prompt: nothing, since the request's facts hold the
/// list. A host's own maker hashes its request itself, and the engine's own
/// call hashes an encode request at its making.
pub(super) fn no_list<'h>() -> Option<&'h PromptHashes> {
    None
}

/// A pair's decision over its two lists' columns of who holds the prompt,
/// the prefills' first, and what each side's record of sent prefixes keeps
/// of where the prompt went. A pair's decision over its columns and an
/// encode request's are made here, so the two read and write one way: a
/// pair that its two draws decide reads no column and is made ahead of
/// this. `prefill` is `None` for the decode asked again, which reads no
/// column of the prefills. Each list is handed as a closure that answers
/// the same list at each call: it is asked behind the test of its side's
/// phase and again at its record's write. So a side whose phase reads no
/// affinity names no list, and no list is kept across the decision. As
/// values the two lists cost such a decision more instructions, counted
/// with Callgrind.
///
/// Each side whose phase reads affinity is handed its own list's column,
/// read at the side's phase and by the side's own profile's word of the
/// record ([`column()`]), which the list's table read. A side whose phase
/// reads none pays one test and is shown an empty column ([`Column::rest`]).
/// `decide` is the decision over the two columns. It writes the decision
/// into `room`, which the caller lends: the decision is read here, and by
/// its caller, where it was written. Answered as a value, it was copied
/// out of `decide`, out of this function and out of each one that handed
/// it on.
///
/// `turn` is what the caller turns in the decision where it stands, by
/// the two columns and ahead of each side's word and write: a pair
/// states what its prefill holds and names a held decode again. It is
/// handed beside the decision so that the decision is built where it is
/// read here: turned inside the closure that made it, a pair's decision
/// was copied once more on its way out.
///
/// `scratch` is the decision's own, handed to `decide` and then to
/// `turn`: what a caller does right behind its decision, on the scratch
/// as that decision left it, it does in `turn`. A pair asks its sides'
/// shadows there, where the decision stands and is read by reference.
///
/// Behind its pick each side's record keeps where the prompt went
/// ([`record_by_column`]), where that side's profile is told of the side
/// ([`lease_events::stages_hear`]): the first target the request's caller
/// sends to (`sends_to`, [`sent_to`]), and nobody where it sends to none.
/// Each side asks its own word: a sessions rule that keeps what it places
/// from the profile may have placed one side alone and left the other to
/// its stages, and the side it placed writes nothing. The prefill's worker
/// is written at the prefill phase and the decode's at the decode phase,
/// each where its side's fill read the record. A pair neither side of
/// which read its record asks its caller nothing of the pick's targets:
/// `sends_to` is not called.
///
/// No tree is asked for here. A side that may be decided inside a token
/// tree its host lends is decided on a road of its own
/// ([`decide_in_trees`]), which the engine's pair decision takes where its
/// lists' tables say that one may ([`PoolAffinity::sides_may_walk`]).
// In line at its two callers: as a call the two fills cost a pair's
// decision whose sides read no affinity 25 instructions, counted with
// Callgrind.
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
    // A side that reads no affinity shows no row: its copy stands on.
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

/// States in a decision's pick what its first target holds of the request
/// ([`Overlap`]): that worker's entry of `feed`, the rows the decision was
/// given. They are the rows named or the column filled here, a column the
/// request's host filled, the rows that host named
/// ([`RequestFacts::feed`]), or the prefills' column of a pair's first
/// decision: whoever named them, the entry is read the same way, and no
/// stage is asked. A worker the rows do not name holds nothing,
/// as it did to the stages: the pick then states a miss of the request's
/// blocks. `facts` are the request's own, which say its size, and `block`
/// is the document's block size, by which the request is counted where its
/// host counted with none.
///
/// Rows a tree's match named carry the match ([`AffinityRows::tree`]), and
/// a worker named among them is stated the match's own two numbers
/// ([`Overlap::in_tree`]): what the classic policy's series divides.
///
/// The feed is handed by itself, and not the facts the decision was made
/// over: a decision that reads no fact, as a pin's answer handed through
/// here, then makes no copy of them for this statement.
///
/// A pair's first target is its prefill, with its decode beside it: handed
/// the prefills' column, a pair's pick states what its prefill holds. A
/// pick has room for one statement, so nothing is stated of the decode.
///
/// Nothing is stated where the decision picked nobody, and for a pick the
/// binding's sessions rule placed alone and keeps from the profile
/// ([`told_target`]): such a request is none of the profile's, as a
/// gateway's sticky map hands a request it places to no policy. The one
/// place a pick's overlap is stated. Its callers ask it where the
/// request's own profile reads affinity, and not for a shadow's rows.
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

/// What the deepest holder of a request holds of it, among the workers the
/// request can go to, ahead of its pick: the most that a pick of this
/// decision could state of its first target ([`state`], [`state_head`]),
/// read off the same `feed` by the same rule. `places` are the request's
/// own, and `request_blocks` its size in blocks. Rows that a tree's match
/// or a map's head named hold that match, each alike. Any other row holds
/// its entry's larger reading. Nothing where nobody is named among the
/// places.
///
/// An admission's load limit that reads the tokens left to prefill sizes a held
/// request by it ([`super::hold`]): the pick may be another worker, and
/// its send then counts more than the request booked.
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

/// States in a pick made inside a lent placement map the head its first
/// target holds ([`Overlap::in_map`]): for a worker named among `named`,
/// the holders of the deepest head of the request that the map keeps and
/// the decision's pass kept, that head's tokens of the request's token
/// ids. A pick of any other worker states nothing, and so does a request
/// the map named nobody for: the classic policy books a holder it picks
/// at the tokens past the boundary the holder holds, and any other pick at
/// the whole prompt. Asked only under a count of sends that credits a
/// send's remainder ([`Table::states_head`]), by the rule every statement
/// follows ([`told_target`]).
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

/// Whether the profile is told of a decision's pick: the pick's first
/// target where it is, and none for a decision that picked nobody and for
/// a pick the binding's sessions rule placed alone and keeps from the
/// profile ([`lease_events::stages_hear`]). The one test in front of every
/// write that keeps where a prompt went. A single's writes name the worker
/// the request goes to ([`sent_target`]), which may be a later target.
///
/// The rule's word is read through that one function by the words of a
/// lease, the record's two writes here, the store of a prompt in a lent
/// tree or placement map ([`sent_address`]), the hand-over of a pin the
/// keyed entry followed to this lookup, a pair's two writes behind its
/// pick, and the statement of what a pick's first target holds
/// ([`state`]). A pair's two writes ask
/// it a side at a time, each of its own side ([`decide_by_columns`]), and
/// then name the target the request goes to ([`sent_to`]). A pair's first
/// pick states what its prefill holds by the pick's own word, which is the
/// prefill side's, whatever placed its decode: its first target is its
/// prefill. Under the rule's default word a request it
/// places is the profile's own, and its prompt is kept as any pick's. Under
/// the other the rule keeps the request from the profile, as a gateway's
/// sticky map hands a request it places to no policy: the policy's record
/// never sees that request's prompt.
pub(super) fn told_target(decision: &Decision) -> Option<&Target> {
    if !lease_events::stages_hear(decision, Side::Single) {
        return None;
    }
    decision.pick()?.targets.first()
}

/// Behind a pick made over a column ([`column()`]): records the request's
/// prefix as sent to the picked worker `id`, where the record of sent
/// prefixes speaks for that worker. The record says where a prefix was
/// sent, and this write has no `sends_to` to ask: `id` is the worker its
/// caller says the request goes to.
///
/// `pool`, `phase` and `facts` are the ones the column was filled with,
/// `read` is what that fill returned and `column` the column it filled. A
/// worker the index speaks for, a worker that is not of the list, and a
/// list whose table was since read for another place write nothing. The
/// index speaks for no worker on a request hashed by its text, and for none
/// where the fill read the record by the word of a profile that reads sent
/// prefixes alone: such a request is written for any worker of the list.
///
/// The picked worker's entry of the column says whether the fill found
/// that worker among those sent the request's deepest block
/// ([`PrefixRead::found`]): a pick of one of them may be a repeat that
/// writes nothing. A worker the column holds no entry for is written as no
/// repeat. The fill gives every worker of its list an entry, so no decision
/// of the engine hands such a column.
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

/// The record's part behind a pick of the worker `id` that a column's fill
/// read (`read`) and the record speaks for: a repeat writes on what the
/// thread keeps, and any other pick is written under the request's own
/// keys. In line at each of its callers: one states a stamp and one states
/// none.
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
    /// decided inside ([`A_TREE`]): the list's word as it stands. The
    /// engine's own call reads it of a pair's two lists ahead of the
    /// request's making, and hashes no block of a request each side of
    /// which may walk its tree. A word never goes down, so the decision
    /// behind that making reads the same yes ([`Self::sides_may_walk`]).
    #[inline]
    pub(super) fn holds_a_tree(&self) -> bool {
        self.trees.load(Ordering::Relaxed) == A_TREE
    }

    /// What is kept of the list for the rows a request is named its
    /// holders from, by the request's word of them
    /// ([`Engine::names_holders`]): the list's own table under 2, and
    /// above it the table of that later set of rows. Under a document a
    /// binding of which matches by a fact of the request, two profiles
    /// may read rows of their own for one model's requests, and each
    /// such set has a table of its own beside the list.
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

    /// [`Self::of_rows`] for a later set. The list keeps one value for
    /// each set the document's profiles read, all made empty at the first
    /// request of one, and each read as its own requests ask. A word no
    /// set of the document has answers the list's own. Out of line: a
    /// request named from the list's own table never comes here.
    #[cold]
    #[inline(never)]
    fn later(&self, rows: u16, spec: &AppliedSpec) -> &Self {
        let later = self.later.get_or_init(|| {
            let sets = 2..=spec.engine().most_rows();
            sets.map(|by| Self {
                by,
                ..Self::default()
            })
            .collect()
        });
        later.get(usize::from(rows) - 2).unwrap_or(self)
    }

    /// Runs `with` over the list's table for the place asked: the one that
    /// stands, or the one this decision reads.
    fn with_table<T>(&self, asked: &Asked<'_>, with: impl FnOnce(&Table) -> T) -> T {
        // The pointer is loaded with no shared write, and the table it
        // names stands while this decision reads it.
        let standing = self.table.load();
        let table = standing.as_deref();
        if let Some(table) = table.filter(|table| table.is_of(asked.model, asked.phase)) {
            // It stands for its second, while the index hands none of its
            // numbers on and keeps its word of holding a block.
            let stands = asked.now.saturating_sub(table.read_at) < TABLE_STANDS_MICROS
                && table.stands_by_index();
            // One decision reads a table again; the others decide by the
            // one that stands, whose lookup names nobody once a number of
            // it was handed on, and whose word of the index is the old one
            // for the length of that read.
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
        // reads one, and the last one swapped in stands.
        with(&self.read(asked))
    }

    /// Reads the list's table at the decision's instant and swaps it in.
    /// The list's word of its side's trees takes what the table found: a
    /// tree found once stands in the word.
    fn read(&self, asked: &Asked<'_>) -> Arc<Table> {
        // The list's own table is read by its model's words, and a later
        // set's by the words of that set's profiles.
        let table = Arc::new(match self.by {
            0 => Table::read::<false>(asked, None),
            by => Table::read::<true>(asked, asked.spec.engine().rows_named_by(by)),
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
    /// token tree its host lends, by the lists' own words ([`Self::trees`])
    /// and the kind of the request's hashes. The engine's pair decision
    /// asks it ahead of its making and takes the road that asks for the
    /// trees where one may ([`decide_in_trees`]): a pair no side of which
    /// can walk a tree pays these two reads for that road and nothing
    /// else. A request hashed by its text walks no token tree, so it keeps
    /// to the other road whatever the words say. A list no table of which
    /// was read yet answers yes, and the road that asks reads its table.
    ///
    /// A word is as old as its list's last table. The decision that reads
    /// a table anew where the words said no is decided as they said: by
    /// the record of sent prefixes, should that table find its side a
    /// tree. The word says yes from there on.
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

    /// [`Self::sides_may_walk`] where neither list's word says yes and one
    /// is not known yet. A list whose side reads no affinity is read no
    /// table, so its word is written here: no. A list still unread then
    /// answers yes. Cold and out of line: it runs until the lists' first
    /// tables are read.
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

/// The target a single decision's request goes to: the first target of a
/// pick the profile is told of ([`told_target`]) that the request's caller
/// sends to (`sends_to`), asked best first. It is the worker a tree's
/// match, a placement map's write and the record's two writes keep the
/// request's prefix for. `None` where the decision picked nobody, the
/// binding's sessions rule keeps the request from the profile, or the
/// caller sends to none of the pick's targets: nothing is stored.
pub(super) fn sent_target(
    decision: &Decision,
    sends_to: impl Fn(&Target) -> bool,
) -> Option<&Target> {
    told_target(decision)?;
    sent_to(decision, sends_to)
}

/// The first target of a decision's pick that the request's caller sends
/// to (`sends_to`), asked best first, whatever the sessions rule says of
/// the pick: a pair's two writes ask the rule's word of each side first
/// ([`decide_by_columns`]). `None` where the decision picked nobody or the
/// caller sends to none of the pick's targets.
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

/// The bytes of the leading `matched` chars of `text` that lie behind its
/// first `marker` chars: what a string tree's match holds of a prompt whose
/// key begins with a partition's marker. A string tree counts chars, and a
/// request of text is sized in UTF-8 bytes
/// ([`TEXT_BYTES_PER_TOKEN`](crate::engine::TEXT_BYTES_PER_TOKEN)). One
/// pass over the matched chars, which its caller makes only for a partial
/// match on a key of several bytes a char.
fn bytes_behind(text: &str, marker: usize, matched: usize) -> usize {
    let matched = text.chars().take(matched);
    matched.skip(marker).map(char::len_utf8).sum()
}

impl Table {
    /// The table's part of [`record_by_column`]: the write of its record
    /// behind a pick of the worker `id`, where it keeps a record and holds
    /// a row of that worker. The write follows its read: by the word the
    /// fill read the record by. Behind a read under an accounting time it
    /// states its instant.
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

    /// One decision by this table: the naming, the decision, and the
    /// record's write behind a pick where the naming read the record
    /// ([`Self::named_by_record`]). A request whose host names its entry
    /// in a tree it lends is decided inside that tree's match
    /// ([`Self::decide_in_tree`]): by its token ids in the token tree, and
    /// a request hashed by its text in the string tree. A host that lends
    /// no string tree can name a request of text in its token tree, and
    /// that request is decided there beside an index that holds a block
    /// too ([`Self::sent`]). Where its host lends the place a
    /// placement map under a hash index, it is decided inside that map
    /// ([`Self::decide_in_map`]), at the instant `now`
    /// answers: the decision's own, asked on that road alone, once, where
    /// the request reaches a boundary.
    /// That road holds the holders of each head to the pass's own test,
    /// `kept`. A tree's draw and the index's naming that fill their cap are
    /// held to the same test ahead of the decision ([`Self::sent_kept`],
    /// [`Self::name_kept`]). A decision that may be asked again (`A`,
    /// [`Again`]) is told that the cap is filled in their place, where the
    /// table leaves the test to its draw ([`Self::draw_asks`]) and the
    /// request is held to no places: its own draw asks the test, and it is
    /// asked once more where the draw refused the naming
    /// ([`Self::asked_again`], [`Self::sent_drawn`]).
    ///
    /// A profile that is named no row is handed its column whole
    /// ([`Self::decide_by_column`]). Where its table holds a token tree for
    /// it ([`Self::column_tree`]), a request of token ids that carries no
    /// list of hashes and whose host names its entry at that tree's page
    /// is decided inside the tree's match
    /// ([`Self::decide_by_column_in_tree`]): no block of it is hashed, and
    /// the record is neither read nor written. The road follows what the
    /// request carries: one that carries its list is read by it, in the
    /// record, since its host paid for the hashes. So are a request of
    /// text, one that names no entry there and every request of a table
    /// that holds no such tree. A made list holds a hash wherever the
    /// prompt holds a token: a prompt under one block is hashed as one
    /// block of what it has. So such a prompt keeps the record's road
    /// where it carries its list, and handed with none it takes the
    /// tree's, where a match under one block names nobody, as the record
    /// keys nothing of such a prompt. Each ask of a call carries what its
    /// first carried, so it is decided by the table that stands at it.
    ///
    /// What `kept` hands beside the test, the room the request's keeper
    /// lends ([`Keeps`]), goes on to the walk of a lent tree that names
    /// rows ([`Self::decide_in_tree`]) and to no other road: each other
    /// road takes the test alone, and a column's roads take nothing of
    /// `kept`.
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
            // Inside the token tree its host lends the place, where the
            // request carries no list of hashes and names its entry
            // there: no block of it is hashed. A request that carries its
            // list is read by it, on the other road: it pays these tests
            // and nothing of the tree's road, which stands out of line.
            let unlisted = facts.block_hashes.is_empty() && facts.hash_kind == HashKind::Token;
            if self.column_lent && unlisted {
                if let Some((sent, key)) = self.column_key(token_key) {
                    let decide = |facts: &mut RequestFacts<'_>| decide(facts, false);
                    let tree = (sent, &key);
                    return self
                        .decide_by_column_in_tree(tree, workers, facts, buffers, sends_to, decide);
                }
            }
            // On the other road the fill reads the prompt's hashes: the
            // list is asked for.
            let whole = hashed().map(|hashes| hashes.over(facts));
            let facts = whole.as_ref().unwrap_or(facts);
            // A column says no cap.
            let decide = |facts: &mut RequestFacts<'_>| decide(facts, false);
            return self.decide_by_column(facts, buffers, sends_to, decide);
        }
        if let Some(placed) = self.placed.as_ref() {
            // The host lends the place a map: the entry is asked for once,
            // at a page of one token, since the map is keyed by the ids
            // themselves. No list of hashes is asked for. A head's holders
            // are tested ahead of the decision, and say no cap.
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
        // The entry is asked for where the host lends the place a tree,
        // once, by the tree's own page. Beside an index that holds a block
        // a request hashed by its text has one too, where its host lends
        // the place no string tree. The table holds the tree by the
        // request's kind, so one load reads it: no test of the kind and no
        // second field stand on a request's road.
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
        // A request hashed by its text is asked for its entry where the
        // host lends the place a string tree, once.
        let text = facts.hash_kind == HashKind::Text;
        let sent = self.sent_text.as_deref().filter(|_| text);
        if let Some((sent, key)) = sent.and_then(|sent| Some((sent, text_key()?))) {
            let facts = &*facts;
            let walk = |over: &mut Over<'_, '_>| {
                sent.match_and_insert_with(&key.text, |found| {
                    // The match and the key count the marker's chars too.
                    // Size both counts in UTF-8 bytes so multi-byte scripts
                    // (e.g. CJK) match `TEXT_BYTES_PER_TOKEN` and the classic
                    // gateway's `select_worker_with_text`.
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
        // The naming reads the prompt's hashes for the record and for the
        // index's lookup: the list is asked for by the table's answer for
        // the two, which its read left.
        let whole = self.hashes.then(hashed).flatten();
        let whole = whole.map(|hashes| hashes.over(facts));
        let facts = whole.as_ref().unwrap_or(facts);
        let read = self.name(facts, places, buffers);
        // A naming that fills its cap may hide a holder the pass takes. A
        // decision that may be asked again is told so, where the table
        // leaves that test to its draw and the request is held to no
        // places: the draw holds the holders named to the pass's filters.
        // Any other is asked behind the test.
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
            // A pick of no target is no decision: the draw refused each
            // holder of the naming, or a road asked no filter about one.
            if let Some(tested) = decision.asks_again() {
                let mut capped = |facts: &mut RequestFacts<'_>| decide(facts, true);
                let test = kept.test();
                decision = self.asked_again(tested, facts, places, buffers, test, &mut capped);
            } else {
                self.state_named(&mut decision, named, facts);
            }
        } else {
            // Every other naming runs the code it ran. One under its cap
            // says nothing of it, and the decision is told so beside the
            // facts: its caller hands the plain one, and neither that
            // decision nor this road holds a test of the word.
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
        // The record takes an entry for the worker it speaks for on this
        // request, by the word it was read by ([`Self::recorded`]). On one
        // hashed by token blocks that is no worker where the index decides
        // alone, and else no worker the index holds a block for, unless
        // the profile reads sent prefixes alone.
        // Behind a read under an accounting time the write states its
        // pick's instant.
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

    /// The decision of a request whose first ask made none
    /// ([`Decision::asks_again`]): handed a naming of the index's that
    /// fills its cap, with that said ([`Cap::Filled`]), its draw kept no
    /// holder named, or its road asked no filter about one. The naming is
    /// read past where the pass's test refuses it ([`Self::name_kept`],
    /// which asks no holder twice behind a draw's refusal, `tested`), and
    /// the decision is asked once more over the rows that stand
    /// ([`Cap::ReadPast`]). Its pick is stated here, as [`Self::decide`]
    /// states the pick of a decision asked once.
    ///
    /// The first ask left nothing of a decision: no pick, no claim and no
    /// step. The draw it made is kept, and the second ask takes it up: no
    /// value of the request's seed is drawn twice.
    ///
    /// Cold and out of line: a decision whose naming holds a holder that
    /// the pass keeps never comes here.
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

    /// The decision of a request inside a lent tree's match that names
    /// more rows than the cap ([`Self::decide_in_tree`]), where the draw
    /// of a decision that may be asked again is left the pass's test
    /// ([`Self::draw_asks`]). The decision is asked over the draw as it
    /// was named, with its cap said filled ([`Cap::Filled`]). Where it
    /// makes none ([`Decision::asks_again`]), the match is drawn past the
    /// holders refused ([`Self::sent_kept`], which asks no holder twice
    /// behind a draw's refusal), and the decision is asked once more over
    /// the rows that stand ([`Cap::ReadPast`]): that ask takes up the draw
    /// which the first one left. `rows` are the match's tenants, their
    /// depth and the match, and `list` the workers and the request's
    /// places. The caller states the pick.
    ///
    /// Cold and out of line: a match within the cap never comes here, and
    /// keeps the code it had.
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
    /// affinity column's place: with nothing said of their cap
    /// ([`Cap::Unsaid`]), as a naming that stands as made.
    fn named_rows<'b>(&self, buffers: &'b Buffers) -> AffinityRows<'b> {
        AffinityRows {
            holders: &buffers.holders,
            warming: &buffers.warming,
            thin: self.ruled.thin,
            mean_in_flight: None,
            tree: None,
            cap: Cap::Unsaid,
            drawn_reported_mean: 0.0,
            drawn_min_backlog: 0,
            drawn_flags: 0,
        }
    }

    /// [`Self::named_rows`] with a match's two numbers beside them
    /// ([`AffinityRows::tree`]): the rows of a decision made inside a lent
    /// tree's match ([`Self::decide_in_tree`]) or a lent map
    /// ([`Self::decide_in_map`]), as the decision is handed them and as
    /// its pick is stated by them.
    fn named_with<'b>(&self, buffers: &'b Buffers, tree: Option<TreeMatch>) -> AffinityRows<'b> {
        AffinityRows {
            tree,
            ..self.named_rows(buffers)
        }
    }

    /// States the pick of a decision made over `named` rows: its first
    /// target's entry of them ([`state`]), where the request's own profile
    /// reads affinity. One function for the two paths that name rows, the
    /// table's own naming ([`Self::name`]) and a tree's match
    /// ([`Self::name_sent`]), so both state by one rule.
    // Each path makes its decision in its own place and states it there:
    // handed back by one function that also decides, a decision over the
    // table's own rows costs a copy more, 30 instructions, counted with
    // Callgrind.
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
    /// tokens holds, counted as the stages count the request
    /// ([`blocks_within`]): by the size its host counted it with, and by the
    /// document's where the host counted with none. The tree's page is no
    /// unit of the request: a match is a count of tokens, whatever the page
    /// the tree walked them by.
    fn blocks_of(&self, tokens: usize, facts: &RequestFacts<'_>) -> u32 {
        let block = facts.block_size_or(self.block);
        blocks_within(count(tokens), facts.hash_kind, block)
    }

    /// How many of the request's blocks a string tree's match of `bytes`
    /// bytes of its text holds. A request hashed by its text is sized in
    /// bytes, and its blocks are windows of the size its host counted it
    /// with: the divisor the stages count such a request's blocks by
    /// ([`RequestFacts::blocks`]).
    fn blocks_of_text(&self, bytes: usize, facts: &RequestFacts<'_>) -> u32 {
        count(bytes) / facts.block_size_or(self.block).max(1)
    }

    /// One decision of a request inside the match of a tree its host lends
    /// for its place: the token tree, or the string tree for a request of
    /// text. `walk` runs the tree's match by the request's entry in it and
    /// hands [`Over`] what the match found: the workers sent the deepest
    /// prefix of the request, the match's size and the request's in the
    /// tree's own unit, and how many of the request's whole blocks that
    /// prefix holds. The decision is made over them, and the same descent
    /// writes the request for the worker it goes to, whose address `Over`
    /// answers: the first target of the pick its caller sends to
    /// (`sends_to`). A token tree stores the request's whole pages. A
    /// decision that picks nobody, or none of whose targets its caller
    /// sends to, stores nothing: the match has marked the path it walked as
    /// used, as every match of a tree does. The record of hashed prefixes
    /// is neither read nor written.
    ///
    /// The rows carry the match's two numbers ([`AffinityRows::tree`]): the
    /// profile's prefix stage divides them as the classic policy divides a
    /// tree's match, with no count rounded to a block. The pick states them
    /// for a holder named ([`state`]), where the request's own profile
    /// reads affinity, and a miss for any other worker.
    ///
    /// A match that names more rows than the cap is a draw of them, and the
    /// draw is held to the pass's own test, `kept` ([`Self::sent_kept`]):
    /// ahead of a decision that is asked once, and behind the refusal of
    /// one that may be asked again (`A`, [`Again`]), whose own draw asks
    /// the test first where the table leaves it that
    /// ([`Self::sent_drawn`]).
    ///
    /// Where the request's keeper lends its room, which `kept` hands
    /// beside the test ([`Keeps`], [`Lending`]), the decision made inside
    /// the walk is written into that room and stated there, and `kept`
    /// says the room was taken: the value answered here then states no
    /// decision ([`undecided`]), and nobody reads it. A caller that lends
    /// nothing is answered the decision as a value, and so is every caller
    /// for a request whose tree asked for no worker.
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
        // The pass's hand, for the room it lends, and its test of a row.
        let (hand, kept) = (kept, kept.test());
        // The decision is handed back as its maker returns it, and stated
        // where its caller keeps it. Stated here, in a place of this
        // closure's own, it was copied once more on its way to that room:
        // 30 instructions, counted with Callgrind.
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
                    // A draw of more rows than the cap is held to the
                    // pass's test: by the draw of a decision that may be
                    // asked again, where the table leaves it that test and
                    // the request is held to no places, and here ahead of
                    // any other.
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
            // The pass's hand keeps the decision: in the keeper's room
            // where one is lent, which the write takes, and in a place of
            // this function's own where none is.
            let decision = hand.keep(&mut decided, || decide_over(buffers, holders, tree, blocks));
            self.state_named(decision, self.named_with(buffers, tree), facts);
            sent_address(workers, decision, &sends_to)
        });
        if hand.took() {
            // The decision stands in the keeper's room, and the pass's
            // hand says so: the value answered here states none.
            return undecided();
        }
        // The tree asks for the worker once, so the decision was made
        // there. Were it not asked, the request is decided here, with no
        // holder named and nothing written: its pick states a miss.
        decided.unwrap_or_else(|| {
            let mut decision = decide_over(buffers, &[], None, 0);
            self.state_named(&mut decision, self.named_with(buffers, None), facts);
            decision
        })
    }

    /// One decision of a request inside the placement map its host lends
    /// for its place under a hash index, as the classic policy decides
    /// under that index. `lent` is the map with the request's entry in it:
    /// its token ids, behind a partition's marker of two ids where it has
    /// one. The request reaches the boundaries that are at most its ids in
    /// number, the marker not counted. It is named the live holders of its
    /// deepest head that names a row of the list, each holding that head's
    /// blocks, and the decision is made over them. The rows carry the
    /// head's size and the request's, in tokens ([`AffinityRows::tree`]),
    /// as a tree's match does: no count is rounded to a block. The head is
    /// priced by its whole count ([`TreeMatch::counted`]), as the classic
    /// policy prices a holder by its boundary's tokens.
    ///
    /// A head's holders are held to the test the decision's own pass asks
    /// of a row (`kept`, [`Engine::keeps_for`]), ahead of the decision: a
    /// head none of whose holders the pass keeps is passed for the next,
    /// as the classic policy passes a head whose holders are not among its
    /// available workers. Where the test answers none the head stands as
    /// named, and the pass drops its rows itself. It answers none where
    /// the pass alone can say which rows stay. One such head is that
    /// whose holders soft filters alone refuse while no other worker the
    /// request may take passes every filter: the pass lets a soft filter
    /// step aside there. So a retry that tried every worker is named a
    /// holder the hard filters keep. The classic policy, where KV pressure
    /// does not shed its read, reads its map among every worker its route
    /// admits once a retry tried them all.
    ///
    /// The test does not run the pass, and one head it leaves standing
    /// the pass can empty. With two soft filters in play and no worker
    /// that passes both, the first can drop the named holder before the
    /// second steps aside. The request is then decided with nobody
    /// named, where a reading that ran the pass would try the next head.
    ///
    /// The worker the request goes to, the first target of the pick its
    /// caller sends to (`sends_to`), is then written at every boundary the
    /// request reaches: behind a pick of a holder, behind a pick of any
    /// other worker, and where nobody was named. The read and the write
    /// are at `now`, the decision's instant, asked once and only for a
    /// request that reaches a boundary. The read runs ahead of the
    /// decision, whatever the decision then does with the holders: one
    /// that sets them aside for KV pressure, and an answer a pin made
    /// ahead of the lookup, still read each head down to the one that
    /// stands, where the classic policy under KV pressure reads none.
    ///
    /// A request whose host names no entry, one whose marker is neither
    /// two ids nor none, and one that reaches no boundary is named nobody
    /// and writes nothing. No index of cache events, no tree and no record
    /// of hashed prefixes is read or written.
    /// An entry that states a unit for its pages
    /// ([`TokenKey::page_tokens`]) is named nobody and writes nothing too:
    /// the map's boundaries count token ids.
    ///
    /// No pick made here states what its worker holds
    /// ([`Overlap::NONE`](crate::engine::Overlap::NONE)), behind a holder,
    /// behind any other worker and where nobody was named: the table of a
    /// lent map states nothing ([`Self::states`]), as the classic policy
    /// observes no match ratio under a hash index. One statement stands
    /// beside that word, under a count of sends that credits a send's
    /// remainder ([`Self::states_head`]): a pick of a worker the head
    /// named states the head ([`state_head`]). A host observes no series
    /// from it.
    ///
    /// [`Engine::keeps_for`]: crate::engine::Engine::keeps_for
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
            // The map is keyed by token ids: pages that stand for more
            // than themselves are none.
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
        // The deepest head first. A head none of whose live holders is a
        // row of the list is passed for the next, and so is one none of
        // whose holders the decision's own pass keeps.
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
        // By the table's own word ([`Self::states`]) a single request it
        // decides inside a lent map states no share: the word is no where
        // the table took a map, so one test stands here, of the other
        // word. Under a count that credits a send's remainder a pick of a
        // worker the head named states the head ([`Self::states_head`]).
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
        // A single decision reads by the word its table read.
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

    /// One decision of a profile that reads the column whole, inside the
    /// match of the token tree its host lends the place
    /// ([`Self::column_tree`]), as a pair's side is decided inside its own
    /// ([`walk_side`]). The tree's walk hands its match here: the column is
    /// filled from it ([`Self::fill_sent`]), by the request's whole blocks
    /// the match holds behind the marker's ids, and the decision is made
    /// over the column. The pick states its worker's entry of that column,
    /// where the table states one. The same descent then writes the
    /// request for the worker it goes to, the first target of the pick its
    /// caller sends to (`sends_to`): for nobody, where the decision answers
    /// none. The tree holds no lock across the decision. The request
    /// carries no list of hashes and none is made: no block of it is
    /// hashed, and the record of sent prefixes is neither read nor
    /// written. The road stands out of line: a decision on the record's
    /// road runs no instruction of it, and keeps the code it had.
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
        // The tree asks for the worker once, so the decision was made
        // there. Were it not asked, the request is decided here over the
        // column as the table stands it, and nothing is written.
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
