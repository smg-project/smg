//! In `indexed`, a block unrelated to any prompt makes the cache-event index authoritative
//! for token IDs. The host lends no tree and no worker stream feeds the index. Turns neither
//! read nor update the sent-prefix record. Only other profile stages can send a conversation
//! back to its worker.
//!
//! Read `return_rate` over a short run or with `--publish-ms 5`. Reports are published once
//! by default. Without a holder, load stages can send every turn of a long run to the same
//! worker and make the return rate look like conversation affinity.
//!
//! `held` preloads the index (see `conversations::held`). With full conversations, a turn
//! finds its worker to the depth of the prompt and, up to the cap, other holders of the head.
//! Finish all stores before the first request so table sizes and matches stay independent
//! of timing and picks.
//!
//! `beside` and `served` use the one-block index for token IDs. Text uses the host's tree.

use std::sync::{Arc, OnceLock};

use kv_index::{
    compute_request_content_hashes, ChainBlockMap, ChainIndex, ContentHash, SequenceHash,
    StoredBlock, StringTree, TokenTree,
};
use parking_lot::Mutex;
use smg_grand_central::engine::{CacheIndex, CacheIndexes, InProcess, Phase};

use super::{mix, worded, RING};

struct Keeps(Arc<ChainIndex>);

impl CacheIndexes for Keeps {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }
}

/// Seed the first worker's block as a cache event.
fn one_block() -> Arc<ChainIndex> {
    let index = ChainIndex::new();
    let first = index.intern_worker(&super::address(0)).expect("a number");
    let block = StoredBlock {
        seq_hash: SequenceHash(1),
        content_hash: ContentHash(1),
    };
    index
        .apply_stored(first, &[block], None, &mut ChainBlockMap::new())
        .expect("the block is stored");
    Arc::new(index)
}

pub(super) fn keeps(engine: &InProcess) {
    engine.affinity().set_indexes(Arc::new(Keeps(one_block())));
}

struct Beside {
    index: Arc<ChainIndex>,
    tokens: Arc<TokenTree>,
    text: Option<Arc<StringTree>>,
}

impl CacheIndexes for Beside {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        Some(Arc::clone(&self.index) as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }

    fn token_tree(&self, _: &str, _: Phase) -> Option<Arc<TokenTree>> {
        Some(Arc::clone(&self.tokens))
    }

    fn string_tree(&self, _: &str, _: Phase) -> Option<Arc<StringTree>> {
        self.text.clone()
    }
}

/// `beside` lends both trees like the gateway, with one spec block per token-tree page.
pub(super) fn lends_both(engine: &InProcess) {
    let page = engine.spec().block_size().max(1) as usize;
    lends(engine, page, Some(Arc::new(StringTree::new())));
}

/// `served` keeps no text. Like the controller it maps text to windows in the token tree.
pub(super) fn lends_tokens(engine: &InProcess) {
    worded::names_windows();
    lends(engine, worded::PAGE, None);
}

fn lends(engine: &InProcess, page: usize, text: Option<Arc<StringTree>>) {
    let host = Beside {
        index: one_block(),
        tokens: Arc::new(TokenTree::with_config(page, Default::default())),
        text,
    };
    engine.affinity().set_indexes(Arc::new(host));
}

/// Each worker's block map is paired with its index number. `block` is measured in tokens.
struct Held {
    index: Arc<ChainIndex>,
    workers: Vec<(u32, Mutex<ChainBlockMap>)>,
    block: usize,
}

static HELD: OnceLock<Held> = OnceLock::new();

pub(super) fn holds(engine: &InProcess) {
    let list = RING.get().expect("the run's list");
    let index = Arc::new(ChainIndex::with_max_workers(list.0.len()));
    let numbered = |address: &String| {
        let number = index.intern_worker(address);
        let number = number.expect("a number for every worker: an index numbers 1,024");
        (number, Mutex::new(ChainBlockMap::new()))
    };
    let held = Held {
        workers: list.0.iter().map(numbered).collect(),
        block: engine.spec().block_size().max(1) as usize,
        index: Arc::clone(&index),
    };
    assert!(HELD.set(held).is_ok(), "one index a run");
    engine.affinity().set_indexes(Arc::new(Keeps(index)));
}

/// Model a worker stream by extending its known prefix, including the shared head when
/// present. The sequence hash identifies the prefix through a block, the content hash just
/// that block. Fail on index exhaustion before starting callers, since one caller stopping
/// alone would strand the others at the barrier.
pub(super) fn hold(place: usize, full: &[u32]) {
    let held = HELD.get().expect("the cell's index");
    let (number, map) = &held.workers[place % held.workers.len()];
    let mut sequence = 0;
    let named = |content_hash: ContentHash| {
        sequence = mix(sequence ^ content_hash.0);
        StoredBlock {
            seq_hash: SequenceHash(sequence),
            content_hash,
        }
    };
    let hashes = compute_request_content_hashes(full, held.block);
    let blocks: Vec<StoredBlock> = hashes.into_iter().map(named).collect();
    let mut map = map.lock();
    let known = blocks.partition_point(|block| map.contains_key(block.seq_hash));
    if known == blocks.len() {
        return;
    }
    let parent = known.checked_sub(1).map(|last| blocks[last].seq_hash);
    let stored = held
        .index
        .apply_stored(*number, &blocks[known..], parent, &mut map);
    stored.expect("the index takes the prompt: fewer callers or decisions");
}
