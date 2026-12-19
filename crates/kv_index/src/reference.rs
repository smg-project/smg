//! A single-threaded reference model of what [`ChainIndex`](crate::ChainIndex) promises, for
//! the exactness guardrail. Nothing here is meant to be fast: every structure is the most literal
//! one that states the contract.
//!
//! - a worker holds a set of blocks; each block is identified by the engine's sequence hash and
//!   sits at a position with a content hash and a prefix hash (the router's chain hash over the
//!   content hashes up to and including that position);
//! - a store places its blocks after the parent block of the same worker (position 0 when there
//!   is no parent) and fails exactly like the production indexer when the parent is unknown;
//! - a removal forgets the named blocks of that worker; a clear or a worker removal forgets all
//!   of them;
//! - a lookup scores a worker with the length of the longest prefix of the request for which the
//!   worker holds, at every position `i`, a block whose content hash and prefix hash equal the
//!   request's at `i`; the first position without such a block ends the prefix; workers with an
//!   empty prefix are not reported.
//!
//! The chain hash is the crate's own [`chain_prefix_hash`], not a copy, so the index and the
//! reference agree on what a prefix hash is.

use std::collections::{BTreeMap, BTreeSet};

use rustc_hash::FxHashMap;

use crate::block::{chain_prefix_hash, ApplyError, ContentHash, SequenceHash, StoredBlock};

/// One worker's blocks, indexed two ways: by the engine hash (how removals name them) and by
/// `(position, content hash)` (how lookups find them), each position holding every prefix hash
/// that reaches it with the number of engine hashes that name it there.
#[derive(Default, Clone)]
struct WorkerBlocks {
    by_engine_hash: FxHashMap<SequenceHash, (usize, ContentHash, SequenceHash)>,
    by_position: FxHashMap<(usize, ContentHash), FxHashMap<SequenceHash, usize>>,
}

impl WorkerBlocks {
    fn insert(
        &mut self,
        engine_hash: SequenceHash,
        position: usize,
        content: ContentHash,
        prefix: SequenceHash,
    ) {
        match self
            .by_engine_hash
            .insert(engine_hash, (position, content, prefix))
        {
            // The same block stored again under the same hash: nothing changes.
            Some(old) if old == (position, content, prefix) => return,
            // A hash stored again at another place (a store without its parent, then the whole
            // chain) is held at the new place only, as the production indexers hold it.
            Some((old_position, old_content, old_prefix)) => {
                self.release(old_position, old_content, old_prefix);
            }
            None => {}
        }
        *self
            .by_position
            .entry((position, content))
            .or_default()
            .entry(prefix)
            .or_default() += 1;
    }

    fn remove(&mut self, engine_hash: SequenceHash) {
        let Some((position, content, prefix)) = self.by_engine_hash.remove(&engine_hash) else {
            return;
        };
        self.release(position, content, prefix);
    }

    /// One engine hash lets go of a place. An engine may name one place by two hashes (the same
    /// content under the same parent: a twin), so the place stays until its last hash goes.
    fn release(&mut self, position: usize, content: ContentHash, prefix: SequenceHash) {
        if let Some(prefixes) = self.by_position.get_mut(&(position, content)) {
            if let Some(names) = prefixes.get_mut(&prefix) {
                *names -= 1;
                if *names == 0 {
                    prefixes.remove(&prefix);
                }
            }
            if prefixes.is_empty() {
                self.by_position.remove(&(position, content));
            }
        }
    }

    fn holds(&self, position: usize, content: ContentHash, prefix: SequenceHash) -> bool {
        self.by_position
            .get(&(position, content))
            .is_some_and(|prefixes| prefixes.contains_key(&prefix))
    }
}

/// The reference indexer. Workers are the `u32` ids the production indexer interns.
#[derive(Default, Clone)]
pub struct ReferenceIndexer {
    workers: BTreeMap<u32, WorkerBlocks>,
}

/// The chain of prefix hashes of a request: position 0 is the bare content hash, every later
/// position chains the previous prefix with its content hash.
pub fn request_prefix_hashes(content_hashes: &[ContentHash]) -> Vec<SequenceHash> {
    let mut chain = Vec::with_capacity(content_hashes.len());
    for (position, &content) in content_hashes.iter().enumerate() {
        let prefix = if position == 0 {
            SequenceHash(content.0)
        } else {
            chain_prefix_hash(chain[position - 1], content)
        };
        chain.push(prefix);
    }
    chain
}

impl ReferenceIndexer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Store `blocks` for `worker` after `parent`, with the production indexer's placement and
    /// error rules.
    pub fn apply_stored(
        &mut self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
    ) -> Result<(), ApplyError> {
        if blocks.is_empty() {
            return Ok(());
        }
        let held = self.workers.entry(worker).or_default();
        let (start, mut previous_prefix) = match parent {
            Some(parent_hash) => {
                if held.by_engine_hash.is_empty() {
                    return Err(ApplyError::WorkerNotTracked);
                }
                let Some(&(parent_position, _, parent_prefix)) =
                    held.by_engine_hash.get(&parent_hash)
                else {
                    return Err(ApplyError::ParentBlockNotFound);
                };
                (parent_position + 1, Some(parent_prefix))
            }
            None => (0, None),
        };
        for (offset, block) in blocks.iter().enumerate() {
            let position = start + offset;
            let prefix = match previous_prefix {
                Some(previous) => chain_prefix_hash(previous, block.content_hash),
                None => SequenceHash(block.content_hash.0),
            };
            held.insert(block.seq_hash, position, block.content_hash, prefix);
            previous_prefix = Some(prefix);
        }
        Ok(())
    }

    /// Forget the named blocks of `worker`; unknown hashes are ignored, as in production.
    pub fn apply_removed(&mut self, worker: u32, engine_hashes: &[SequenceHash]) {
        if let Some(held) = self.workers.get_mut(&worker) {
            for &engine_hash in engine_hashes {
                held.remove(engine_hash);
            }
        }
    }

    /// Forget every block of `worker` (the engine cleared its cache).
    pub fn apply_cleared(&mut self, worker: u32) {
        self.workers.remove(&worker);
    }

    /// Forget every block of `worker` (the worker left).
    pub fn remove_worker(&mut self, worker: u32) {
        self.workers.remove(&worker);
    }

    /// Score every worker by the length of the longest matching prefix of the request, omitting
    /// workers that match nothing.
    pub fn find_matches(&self, content_hashes: &[ContentHash]) -> BTreeMap<u32, u32> {
        let prefixes = request_prefix_hashes(content_hashes);
        let mut scores = BTreeMap::new();
        for (&worker, held) in &self.workers {
            let matched = content_hashes
                .iter()
                .zip(&prefixes)
                .enumerate()
                .take_while(|(position, (&content, &prefix))| {
                    held.holds(*position, content, prefix)
                })
                .count();
            if matched > 0 {
                scores.insert(worker, matched as u32);
            }
        }
        scores
    }

    /// Every block every worker holds, as `(worker, position, content hash, prefix hash)`.
    pub fn blocks(&self) -> BTreeSet<(u32, usize, ContentHash, SequenceHash)> {
        self.workers
            .iter()
            .flat_map(|(&worker, held)| {
                held.by_engine_hash
                    .values()
                    .map(move |&(position, content, prefix)| (worker, position, content, prefix))
            })
            .collect()
    }

    pub fn worker_block_count(&self, worker: u32) -> usize {
        self.workers
            .get(&worker)
            .map_or(0, |held| held.by_engine_hash.len())
    }
}

#[cfg(test)]
#[path = "../tests/unit/reference/tests.rs"]
mod tests;
