//! Only the deepest matching node supplies tenants, so a stale or ineligible worker can hide
//! another worker's shorter match.
//! A same-address replacement queues its address too where it leaves a list or moves a fact other
//! than its models (`Held::tell_a_list_left`).

use std::{
    collections::HashMap,
    mem,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, OnceLock,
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
    models: HashMap<Box<str>, Kept>,
    left: Vec<TenantId>,
    retired: Vec<Arc<TokenTree>>,
}

#[derive(Default)]
pub(crate) struct SentTrees {
    standing: Mutex<Standing>,
    passing: Arc<AtomicBool>,
    generation: AtomicU64,
    copies: OnceLock<Arc<SentTrees>>,
}

impl SentTrees {
    /// IDs per page. Matching must stop at a whole hash (two halves).
    pub(crate) const PAGE: usize = 2;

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

    pub(crate) fn for_copies(&self) -> Arc<Self> {
        Arc::clone(self.copies.get_or_init(Arc::default))
    }

    /// Queue only the address in the holder's turn. The next pass removes it from every tree,
    /// including entries sent to a new worker at that address before the pass.
    pub(crate) fn left(&self, address: &str) {
        self.standing.lock().left.push(TenantId::from(address));
        if let Some(copies) = self.copies.get() {
            copies.left(address);
        }
    }

    fn trees_for(&self, model: Option<&str>) -> Vec<Arc<TokenTree>> {
        let s = self.standing.lock();
        let pick = |k: &Kept| Arc::clone(&k.tree);
        match model {
            Some(n) => s.models.get(n).map(pick).into_iter().collect(),
            None => s.models.values().map(pick).collect(),
        }
    }

    pub(crate) fn forget_workers<S: AsRef<str>>(&self, addresses: &[S], model: Option<&str>) {
        if !addresses.is_empty() {
            for tree in self.trees_for(model) {
                for a in addresses {
                    tree.remove_tenant_all(&TenantId::from(a.as_ref()));
                }
            }
            if let Some(copies) = self.copies.get() {
                copies.forget_workers(addresses, model);
            }
        }
    }

    pub(crate) fn forget_all(&self, model: Option<&str>) {
        for tree in self.trees_for(model) {
            tree.evict_tenant_by_size(0);
        }
        if let Some(copies) = self.copies.get() {
            copies.forget_all(model);
        }
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Caller holds `standing`.
    fn retire(&self, s: &mut Standing) {
        s.left.clear();
        let old = mem::take(&mut s.models);
        s.retired.extend(old.into_values().map(|kept| kept.tree));
        self.generation.fetch_add(1, Ordering::Release);
    }

    /// Read `still_in_force` while holding `standing`: `token_tree` takes the same lock, so a
    /// newer world's copy decisions cannot add a tree between the check and the retire.
    fn retire_if_unused(&self, still_in_force: impl FnOnce() -> bool) -> Option<Pass> {
        let mut s = self.standing.lock();
        if !still_in_force() {
            return None;
        }
        if !s.models.is_empty() {
            self.retire(&mut s);
        }
        if self.passing.load(Ordering::Acquire) {
            return None;
        }
        s.left.clear();
        let retired = mem::take(&mut s.retired);
        (!retired.is_empty()).then(|| {
            self.passing.store(true, Ordering::Release);
            Pass {
                left: Vec::new(),
                trees: Vec::new(),
                sized: Vec::new(),
                retired,
                passing: Arc::clone(&self.passing),
                next: None,
            }
        })
    }

    pub(crate) fn reset(&self) {
        self.retire(&mut self.standing.lock());
        if let Some(copies) = self.copies.get() {
            copies.reset();
        }
    }

    pub(crate) fn due_all(
        &self,
        spec: &AppliedSpec,
        copies: Option<&AppliedSpec>,
        now: Instant,
        still_in_force: impl FnOnce() -> bool,
    ) -> Option<Pass> {
        let live = self.due(spec, now);
        let copy = self.copies.get().and_then(|trees| match copies {
            Some(spec) => trees.due(spec, now),
            None => trees.retire_if_unused(still_in_force),
        });
        let Some(mut live) = live else { return copy };
        live.next = copy.map(Box::new);
        Some(live)
    }

    /// `None` if nothing is due or a pass is outstanding; `u32::MAX` for `sweep_s` disables sizing.
    pub(crate) fn due(&self, spec: &AppliedSpec, now: Instant) -> Option<Pass> {
        if self.passing.load(Ordering::Acquire) {
            return None;
        }
        let mut standing = self.standing.lock();
        let left = mem::take(&mut standing.left);
        let retired = mem::take(&mut standing.retired);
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
        if trees.is_empty() && sized.is_empty() && retired.is_empty() {
            return None;
        }
        self.passing.store(true, Ordering::Release);
        Some(Pass {
            left,
            trees,
            sized,
            retired,
            passing: Arc::clone(&self.passing),
            next: None,
        })
    }
}

/// Run on a thread that may block: it walks whole trees.
pub(crate) struct Pass {
    left: Vec<TenantId>,
    trees: Vec<Arc<TokenTree>>,
    sized: Vec<(Arc<TokenTree>, usize)>,
    retired: Vec<Arc<TokenTree>>,
    passing: Arc<AtomicBool>,
    next: Option<Box<Pass>>,
}

impl Pass {
    pub(crate) fn run(mut self) {
        for tree in &self.trees {
            for worker in &self.left {
                tree.remove_tenant_all(worker);
            }
        }
        for (tree, size) in &self.sized {
            tree.evict_tenant_by_size(*size);
        }
        for tree in self.retired.drain(..) {
            if let Err(tree) = Arc::try_unwrap(tree) {
                tree.evict_tenant_by_size(0);
            }
        }
        if let Some(next) = self.next.take() {
            next.run();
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
