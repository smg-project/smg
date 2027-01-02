use std::sync::{Arc, Weak};

use kv_index::TokenTree;
use smg_worker::registry::Generation;

use super::{kv_tables::LentIndex, KvTables, Objects, SentTrees};
use crate::engine::{overlap, CacheIndex, CacheIndexes, PeerGroups, Phase};

pub(crate) struct EventIndexes<G> {
    tables: Arc<KvTables>,
    trees: Arc<SentTrees>,
    /// Held weakly: an engine keeps these for its life, and the holder
    /// holds the registry whose lists hold that engine's tables.
    objects: Weak<Objects<G>>,
}

impl<G: Generation> EventIndexes<G> {
    pub(crate) fn new(
        tables: Arc<KvTables>,
        objects: &Arc<Objects<G>>,
        trees: Arc<SentTrees>,
    ) -> Self {
        debug_assert!(
            objects
                .kv_tables()
                .is_some_and(|held| Arc::ptr_eq(&held, &tables)),
            "the tables lent are the holder's own"
        );
        debug_assert!(
            objects
                .sent_trees()
                .is_some_and(|held| Arc::ptr_eq(&held, &trees)),
            "the trees lent are the holder's own"
        );
        Self {
            tables,
            trees,
            objects: Arc::downgrade(objects),
        }
    }

    pub(crate) fn for_copies(
        tables: Arc<KvTables>,
        objects: &Arc<Objects<G>>,
        trees: &SentTrees,
    ) -> Self {
        Self {
            tables,
            trees: trees.for_copies(),
            objects: Arc::downgrade(objects),
        }
    }
}

impl<G: Generation> CacheIndexes for EventIndexes<G> {
    fn index(&self, model: &str) -> Option<Arc<dyn CacheIndex>> {
        let lent = self.tables.lend(model)?;
        let objects = Weak::clone(&self.objects);
        Some(Arc::new(EventIndex { lent, objects }))
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        self.tables.block_size(model)
    }

    fn token_tree(&self, model: &str, phase: Phase) -> Option<Arc<TokenTree>> {
        (phase == Phase::Single).then(|| self.trees.token_tree(model))
    }

    fn tree_generation(&self) -> u64 {
        self.trees.generation()
    }
}

struct EventIndex<G> {
    lent: LentIndex,
    objects: Weak<Objects<G>>,
}

impl<G: Generation> CacheIndex for EventIndex<G> {
    fn worker_number(&self, address: &str) -> Option<u32> {
        let objects = self.objects.upgrade()?;
        // The registry first: no lock of the holder is held across it.
        let object = objects.registry().get_id_by_url(address)?;
        let row = objects.standing(&object)?.row;
        self.lent.number_of(row)
    }

    fn peers(&self) -> Option<&PeerGroups> {
        Some(self.lent.peers())
    }

    fn numbers_reused(&self) -> u64 {
        self.lent.ids_reused()
    }

    fn holds_a_block(&self) -> bool {
        !self.lent.is_empty()
    }

    fn worker_blocks(&self, number: u32) -> usize {
        self.lent.blocks(number)
    }

    fn deepest_into(
        &self,
        block_hashes: &[u64],
        block_size: u32,
        within: &[u64],
        cap: usize,
        below: &mut dyn FnMut(u32) -> u32,
        kept: &mut Vec<(u32, u32)>,
    ) {
        let (chain, groups) = self.lent.chain();
        overlap::deepest_within_groups(
            chain,
            groups,
            block_hashes,
            block_size,
            within,
            cap,
            below,
            kept,
        );
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/kv_read/tests.rs"]
mod tests;
