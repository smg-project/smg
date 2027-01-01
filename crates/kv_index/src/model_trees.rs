use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};

use dashmap::DashMap;
use parking_lot::Mutex;
use rustc_hash::FxBuildHasher;

use crate::{common::FIRST_STAMP, TenantId, TokenTree, Tree};

/// A model's tree is never replaced, so a caller may keep its handle.
#[derive(Debug)]
pub struct ModelTrees {
    string_trees: DashMap<String, Arc<Tree>, FxBuildHasher>,
    token_trees: DashMap<String, Arc<TokenTree>, FxBuildHasher>,
    page_size: usize,
    clock: Mutex<StampClock>,
}

/// Which trees a stamp comes from: each kind counts its own accesses.
#[derive(Debug, Clone, Copy)]
pub enum StampKind {
    String,
    Token,
}

/// Turns the counter value the trees stamp an access with into an age and back. Both ways round
/// towards older, so an entry that gateways hand to each other never gains time.
#[derive(Debug, Clone)]
pub struct StampClock {
    started: Instant,
    /// The time of each eviction pass and the stamp it took of each [`StampKind`], oldest first.
    passes: VecDeque<(Instant, [u64; 2])>,
}

impl StampClock {
    pub fn started_before(&self, idle_secs: u32, now: Instant) -> bool {
        now.saturating_duration_since(self.started) >= Duration::from_secs(u64::from(idle_secs))
    }

    pub fn idle_secs(&self, kind: StampKind, stamp: u64, now: Instant) -> u32 {
        let later = self
            .passes
            .partition_point(|(_, taken)| taken[kind as usize] <= stamp);
        let since = match later.checked_sub(1) {
            Some(pass) => self.passes[pass].0,
            None => self.started,
        };
        let idle = now.saturating_duration_since(since).as_secs() + 1;
        u32::try_from(idle.saturating_add(FIRST_STAMP.saturating_sub(stamp))).unwrap_or(u32::MAX)
    }

    pub fn stamp(&self, kind: StampKind, idle_secs: u32, now: Instant) -> u64 {
        let idle = Duration::from_secs(u64::from(idle_secs));
        let later = self
            .passes
            .partition_point(|(at, _)| now.saturating_duration_since(*at) >= idle);
        if let Some(pass) = later.checked_sub(1) {
            return self.passes[pass].1[kind as usize];
        }
        let up = now.saturating_duration_since(self.started);
        FIRST_STAMP - 1 - idle.saturating_sub(up).as_secs()
    }
}

/// Reads first: `DashMap::entry` takes the shard's exclusive lock on every call, and all requests
/// for a model hit one shard, so they would serialize.
fn tree_for_model<V>(
    trees: &DashMap<String, Arc<V>, FxBuildHasher>,
    model_id: &str,
    new_tree: impl FnOnce() -> V,
) -> Arc<V> {
    if let Some(tree) = trees.get(model_id) {
        return Arc::clone(tree.value());
    }
    trees
        .entry(model_id.to_string())
        .or_insert_with(|| Arc::new(new_tree()))
        .value()
        .clone()
}

impl ModelTrees {
    /// Nothing ages under a TTL this long or longer.
    pub const NO_TTL: Duration = Duration::from_secs(u32::MAX as u64);

    /// No tree yet.
    pub fn new(page_size: usize) -> Self {
        Self {
            string_trees: DashMap::with_hasher(FxBuildHasher),
            token_trees: DashMap::with_hasher(FxBuildHasher),
            page_size: page_size.max(1),
            clock: Mutex::new(StampClock {
                started: Instant::now(),
                passes: VecDeque::new(),
            }),
        }
    }

    /// `model_id`'s string tree, where one was made.
    pub fn string_tree(&self, model_id: &str) -> Option<Arc<Tree>> {
        self.string_trees
            .get(model_id)
            .map(|tree| Arc::clone(tree.value()))
    }

    /// `model_id`'s token tree, where one was made.
    pub fn token_tree(&self, model_id: &str) -> Option<Arc<TokenTree>> {
        self.token_trees
            .get(model_id)
            .map(|tree| Arc::clone(tree.value()))
    }

    /// `model_id`'s string tree, made on first sight.
    pub fn string_tree_or_new(&self, model_id: &str) -> Arc<Tree> {
        tree_for_model(&self.string_trees, model_id, Tree::new)
    }

    /// `model_id`'s token tree, made on first sight.
    pub fn token_tree_or_new(&self, model_id: &str) -> Arc<TokenTree> {
        tree_for_model(&self.token_trees, model_id, || {
            TokenTree::with_config(self.page_size, Default::default())
        })
    }

    pub fn string_tree_count(&self) -> usize {
        self.string_trees.len()
    }

    pub fn token_tree_count(&self) -> usize {
        self.token_trees.len()
    }

    /// Every model's token tree, copied out so a pass over them holds no lock of
    /// this store and a model's first tree is not kept waiting.
    pub fn token_trees(&self) -> Vec<Arc<TokenTree>> {
        self.token_trees
            .iter()
            .map(|tree| Arc::clone(tree.value()))
            .collect()
    }

    /// Every model's string tree, copied out as [`Self::token_trees`] does.
    pub fn string_trees(&self) -> Vec<Arc<Tree>> {
        self.string_trees
            .iter()
            .map(|tree| Arc::clone(tree.value()))
            .collect()
    }

    /// Every string tree with its model, copied out as [`Self::token_trees`] does.
    pub fn string_trees_by_model(&self) -> Vec<(String, Arc<Tree>)> {
        self.string_trees
            .iter()
            .map(|tree| (tree.key().clone(), Arc::clone(tree.value())))
            .collect()
    }

    /// Inserts the empty prompt for `tenant` in the two trees of `model_id`, making them if the
    /// model is new.
    pub fn add_tenant(&self, model_id: &str, tenant: &str) {
        self.string_tree_or_new(model_id).insert_text("", tenant);
        self.token_tree_or_new(model_id).insert_tokens(&[], tenant);
    }

    /// A removed worker's tenant count never grows again, so size-based eviction alone would retain
    /// its subtree forever.
    pub fn remove_tenant(&self, tenant: &TenantId) {
        for tree in self.string_trees() {
            tree.remove_tenant_all(tenant);
        }
        for tree in self.token_trees() {
            tree.remove_tenant_all(tenant);
        }
    }

    /// Purges `tenants` from the two trees of `model_id`, and from no other model's.
    pub fn remove_tenants_from_model(&self, model_id: &str, tenants: &[TenantId]) {
        if let Some(tree) = self.string_tree(model_id) {
            for tenant in tenants {
                tree.remove_tenant_all(tenant);
            }
        }
        if let Some(tree) = self.token_tree(model_id) {
            for tenant in tenants {
                tree.remove_tenant_all(tenant);
            }
        }
    }

    pub fn stamp_clock(&self) -> StampClock {
        self.clock.lock().clone()
    }

    /// Evicts what no request used for `ttl`, less than two intervals late, from every tree.
    pub fn evict_idle(&self, ttl: Duration, now: Instant) {
        if ttl >= Self::NO_TTL {
            return;
        }
        let [chars, tokens] = {
            let mut clock = self.clock.lock();
            let up = now.saturating_duration_since(clock.started);
            let mut cutoff = [FIRST_STAMP - ttl.saturating_sub(up).as_secs(); 2];
            let taken = [Tree::next_stamp(), TokenTree::next_stamp()];
            clock.passes.push_back((now, taken));
            let expired = clock
                .passes
                .partition_point(|(at, _)| now.saturating_duration_since(*at) >= ttl);
            if let Some(pass) = expired.checked_sub(1) {
                // It stays, to date what was used between it and the next one.
                clock.passes.drain(..pass);
                cutoff = clock.passes[0].1.map(|stamp| stamp + 1);
            }
            cutoff
        };
        for tree in self.string_trees() {
            tree.evict_idle(chars);
        }
        for tree in self.token_trees() {
            tree.evict_idle(tokens);
        }
    }

    /// Snapshots the model entries first so no map guard is held across eviction or `each`.
    pub fn evict_string_trees(&self, max_size: usize, mut each: impl FnMut(&str, &Tree)) {
        let entries: Vec<(String, Arc<Tree>)> = self
            .string_trees
            .iter()
            .map(|entry| (entry.key().clone(), Arc::clone(entry.value())))
            .collect();
        for (model_id, tree) in entries {
            tree.evict_tenant_by_size(max_size);
            each(&model_id, &tree);
        }
    }

    /// Snapshots the model entries first so no map guard is held across eviction or `each`.
    pub fn evict_token_trees(&self, max_size: usize, mut each: impl FnMut(&str, &TokenTree)) {
        let entries: Vec<(String, Arc<TokenTree>)> = self
            .token_trees
            .iter()
            .map(|entry| (entry.key().clone(), Arc::clone(entry.value())))
            .collect();
        for (model_id, tree) in entries {
            tree.evict_tenant_by_size(max_size);
            each(&model_id, &tree);
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/model_trees/tests.rs"]
mod tests;
