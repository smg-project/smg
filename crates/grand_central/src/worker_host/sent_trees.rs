//! The trees of the prompts a host sent to its workers, one token tree a
//! model, kept beside the worker objects for a host whose engine decides
//! over their lists.
//!
//! The engine over worker lists keeps no tree. It asks its host for a
//! model's ([`CacheIndexes::token_tree`]), calls that tree's match for a
//! request whose maker names its entry, and leaves the rest to the host:
//! the tree's size, and a worker that left. This is that rest, for a host
//! that keeps its worker objects here.
//!
//! **A tree's page is two ids** ([`SentTrees::PAGE`]). Such a host holds no
//! token id of a prompt. Its requests name their entries by the hashes of
//! their blocks, each hash as two ids, so a page is one hash and a match is
//! whole hashes. One page leads an entry, the request's cache partition as
//! a seed, so two partitions share no entry. A request hashed by its text
//! is named by the hashes of its windows the same way, behind that seed
//! with every bit turned: the two kinds share no entry in the one tree.
//!
//! **A worker that left** is told by the holder of the worker objects, in
//! the turn that ends its object ([`SentTrees::left`]). The turn queues
//! the worker's address and walks no tree. The next pass takes out every
//! entry under that address. So a worker registered at the address ahead
//! of that pass loses what it was sent by then too.
//!
//! **A worker's next life at its address** is no removal where its object
//! is laid in the standing one's place, at a leader's write and at a
//! follower's event, and it is its old life's worker with models added:
//! it stands in every list its old life stood in, and its row states
//! every other fact as its old life's did. The holder tells nobody
//! there, and the trees keep what the address was sent, as the trees a
//! gateway lends its engine keep it. So an engine that restarted into
//! such a next life is read as warm until each prefix is sent again: one
//! cold run a prefix. A next life that left a model or changed its role
//! is told as a worker that left is. Its entries in a list it left would
//! name nobody and hide another worker's shorter match there: a match
//! answers the tenants of its deepest node alone. The old life's models
//! are the ones its row stated: the registry writes a worker's lists from
//! its registration, and a refresh of its cards moves none. A standby's
//! restore is told too: it ends the worker that stands at such an address
//! first. A worker that stated no model stood under the wildcard, which
//! is no model's list: it left none by stating its first.
//!
//! A next life whose row moves any other fact is told as well: a wire,
//! who dials it, what it states for a hard demand, a label. A request's
//! places are read by such facts, so a request that took the old life can
//! find the next no place, and the address's entries would hide another
//! worker's shorter match from it. The incarnation is not compared.
//! Neither is a KV transfer engine id that states a value among the
//! labels: a health loop writes it behind a registration, and a worker's
//! object holds it as no label. An id that states no value is a label
//! like any other, and is compared.
//!
//! **The size** is the model's `index` entry of the document in force: its
//! `max_size`, in tokens summed over the workers, met once every `sweep_s`
//! seconds. A page counts as one block of the document's size, whatever
//! size its request stated: the tree is held to `max_size` divided by that
//! size, in pages, and to one page at least. The engine's own record of
//! sent prefixes is held by the same rule under a tree index, over the
//! size its model's workers registered where they registered one. Between
//! two passes a tree grows past it. An entry whose cadence is the longest
//! starts no pass, and its tree is held to no size, as a gateway's is. A
//! document that changes a model's entry changes what the tree that stands
//! is held to from its next pass on: the tree is the same tree, and
//! nothing of it leaves at the apply.
//!
//! Both run in one pass, off every decision and off the holder's turn
//! ([`SentTrees::due`], [`Pass::run`]): the host asks what is due on a tick
//! of its own and hands the work to a thread that may block. One pass runs
//! at a time, and a tick that finds one running starts none.
//!
//! A tree is made at its model's first ask and stands for the host's life.
//! Nothing empties it where a replica stops leading: a replica that leads
//! again reads what it wrote before, less the workers that left since.
//!
//! [`CacheIndexes::token_tree`]: crate::engine::CacheIndexes::token_tree

use std::{
    collections::HashMap,
    mem,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use kv_index::{TenantId, TokenTree};
use parking_lot::Mutex;

use crate::document::AppliedSpec;

/// One model's tree, and when its size was last met.
struct Kept {
    tree: Arc<TokenTree>,
    met: Instant,
}

/// What stands between two passes.
#[derive(Default)]
struct Standing {
    /// A model's tree, by the id the engine asks it by: the first worker's
    /// card that answers the request's model name, else the id that worker
    /// registered. The size's pass reads the model's `index` entry by the
    /// same id.
    models: HashMap<Box<str>, Kept>,
    /// The addresses of the workers that left since the last pass.
    left: Vec<TenantId>,
}

/// A host's trees of sent prefixes, a model each.
#[derive(Default)]
pub(crate) struct SentTrees {
    standing: Mutex<Standing>,
    /// Whether a pass's work runs. The tick alone sets it, and the pass
    /// clears it at its end.
    passing: Arc<AtomicBool>,
}

impl SentTrees {
    /// The page of every tree made here, in ids: one block hash, as the two
    /// ids a request names it by.
    pub(crate) const PAGE: usize = 2;

    /// The tree of `model`, made at its first ask. Every later ask is handed
    /// the same tree. The engine asks where it reads a list's table, not
    /// for a request.
    pub(crate) fn token_tree(&self, model: &str) -> Arc<TokenTree> {
        let mut standing = self.standing.lock();
        if let Some(kept) = standing.models.get(model) {
            return Arc::clone(&kept.tree);
        }
        let tree = Arc::new(TokenTree::with_config(Self::PAGE, Default::default()));
        let kept = Kept {
            tree: Arc::clone(&tree),
            met: Instant::now(),
        };
        standing.models.insert(model.into(), kept);
        tree
    }

    /// The worker at `address` left: its entries leave every tree at the
    /// next pass. Called in the holder's turn, which waits for one push.
    pub(crate) fn left(&self, address: &str) {
        self.standing.lock().left.push(TenantId::from(address));
    }

    /// The work that is due at `now` under `spec`, the document in force:
    /// the workers that left since the last pass, and each tree whose
    /// `index` entry's cadence is past. `None` where nothing is due, and
    /// while an earlier pass still runs: the workers that left then wait
    /// for the next tick. One caller asks, on its own tick.
    pub(crate) fn due(&self, spec: &AppliedSpec, now: Instant) -> Option<Pass> {
        if self.passing.load(Ordering::Acquire) {
            return None;
        }
        let mut standing = self.standing.lock();
        let left = mem::take(&mut standing.left);
        let mut trees = Vec::new();
        let mut sized = Vec::new();
        // A page is one block: the bound's tokens over the document's block
        // size, and one page at least. The engine's own record is held by
        // the same rule, over the size its workers registered.
        let block = u64::from(spec.block_size().max(1));
        for (model, kept) in &mut standing.models {
            if !left.is_empty() {
                trees.push(Arc::clone(&kept.tree));
            }
            let entry = spec.index_for(model);
            let every = Duration::from_secs(u64::from(entry.sweep_s));
            if entry.sweep_s != u32::MAX && now.saturating_duration_since(kept.met) >= every {
                kept.met = now;
                let pages = usize::try_from((entry.max_size / block).max(1)).unwrap_or(usize::MAX);
                sized.push((Arc::clone(&kept.tree), pages.saturating_mul(Self::PAGE)));
            }
        }
        if trees.is_empty() && sized.is_empty() {
            return None;
        }
        self.passing.store(true, Ordering::Release);
        Some(Pass {
            left,
            trees,
            sized,
            passing: Arc::clone(&self.passing),
        })
    }
}

/// One pass's work, for a thread that may block: it walks whole trees.
pub(crate) struct Pass {
    /// The workers that left, taken out of each of `trees`.
    left: Vec<TenantId>,
    trees: Vec<Arc<TokenTree>>,
    /// The trees whose cadence is past, each with the size it is held to.
    sized: Vec<(Arc<TokenTree>, usize)>,
    passing: Arc<AtomicBool>,
}

impl Pass {
    /// Takes the workers that left out of every tree, then brings each tree
    /// that is due down to its size. It runs beside the decisions that walk
    /// the same trees, as a gateway's pass over its trees does.
    pub(crate) fn run(self) {
        for tree in &self.trees {
            for worker in &self.left {
                tree.remove_tenant_all(worker);
            }
        }
        for (tree, size) in &self.sized {
            tree.evict_tenant_by_size(*size);
        }
    }
}

impl Drop for Pass {
    /// The next tick may start a pass: said where the work ends, and where
    /// it never ran.
    fn drop(&mut self) {
        self.passing.store(false, Ordering::Release);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/sent_trees/tests.rs"]
mod tests;
