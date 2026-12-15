//! The host lends the engine one sent-prefix tree per model through
//! [`CacheIndexes::token_tree`](crate::engine::CacheIndexes::token_tree). For requests
//! that name an entry, the tree matches whole hashes of token blocks or text windows.
//! The host holds no prompt token IDs. The first page separates cache partitions by
//! seed, with all bits inverted for text to keep the two kinds apart.
//!
//! Only the deepest matching node supplies tenants. A stale or ineligible worker can
//! therefore hide another worker's shorter match. The holder calls [`SentTrees::left`]
//! when an object ends, including when a standby restore ends the old object first.
//!
//! On a leader write or follower event, `Held::tell_a_list_left` in `objects` checks a
//! key's next life replacing the object at the same address. It queues removal if the
//! worker leaves a registered list, changes role or changes any fact besides models
//! that the comparison covers. Such changes can affect eligibility. Adding a first
//! model loses no list because the wildcard covers all workers. The comparison skips
//! incarnation and nonempty KV transfer engine IDs, which a health loop sets as a field.
//! Empty IDs remain labels and count.
//!
//! As in a gateway, adding models alone in such a replacement preserves prefixes.
//! A restarted engine can then look warm until each prefix is sent again, costing
//! one cold run per prefix.
//!
//! Trees may exceed their limits between size sweeps. A spec change leaves the tree
//! intact and takes effect at the next pass.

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

struct Kept {
    tree: Arc<TokenTree>,
    met: Instant,
}

#[derive(Default)]
struct Standing {
    /// The tree and spec lookup share a model ID. Use the first worker's matching card ID
    /// for the requested name, falling back to that worker's registered ID.
    models: HashMap<Box<str>, Kept>,
    left: Vec<TenantId>,
}

#[derive(Default)]
pub(crate) struct SentTrees {
    standing: Mutex<Standing>,
    passing: Arc<AtomicBool>,
}

impl SentTrees {
    /// IDs per page. Matching must stop at a whole hash (two halves).
    pub(crate) const PAGE: usize = 2;

    /// The engine asks when reading a list's table, outside individual requests.
    /// The same tree survives for the host's lifetime. Losing leadership never clears it.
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

    /// Queue only the address in the holder's turn. The next pass removes it from every tree,
    /// including entries sent to a new worker at that address before the pass.
    pub(crate) fn left(&self, address: &str) {
        self.standing.lock().left.push(TenantId::from(address));
    }

    /// One caller ticks outside decisions and the holder's turn. Return `None` if nothing
    /// is due or a pass is outstanding. Departures during a pass wait for another tick.
    /// Check size every `sweep_s` seconds unless `u32::MAX` disables sizing, as in a gateway.
    /// Each model's `max_size` counts tokens across workers. Allow at least one page and
    /// charge one spec block per page regardless of request size. The engine's own record
    /// under a tree index uses the registered block size when available.
    pub(crate) fn due(&self, spec: &AppliedSpec, now: Instant) -> Option<Pass> {
        if self.passing.load(Ordering::Acquire) {
            return None;
        }
        let mut standing = self.standing.lock();
        let left = mem::take(&mut standing.left);
        let mut trees = Vec::new();
        let mut sized = Vec::new();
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
    left: Vec<TenantId>,
    trees: Vec<Arc<TokenTree>>,
    sized: Vec<(Arc<TokenTree>, usize)>,
    passing: Arc<AtomicBool>,
}

impl Pass {
    /// Remove departed workers before sizing, concurrently with decisions as in a gateway.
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
    /// Even an unrun pass must release the next tick.
    fn drop(&mut self) {
        self.passing.store(false, Ordering::Release);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/sent_trees/tests.rs"]
mod tests;
