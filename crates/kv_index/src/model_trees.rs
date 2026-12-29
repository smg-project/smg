use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};

use dashmap::DashMap;
use parking_lot::Mutex;
use rustc_hash::FxBuildHasher;

use crate::{TenantId, TokenTree, Tree};

/// A model's tree is never replaced, so a caller may keep its handle.
#[derive(Debug)]
pub struct ModelTrees {
    string_trees: DashMap<String, Arc<Tree>, FxBuildHasher>,
    token_trees: DashMap<String, Arc<TokenTree>, FxBuildHasher>,
    page_size: usize,
    /// When each pass of [`ModelTrees::evict_idle`] ran and the stamps it found, oldest first: the
    /// trees stamp an access with a counter, which these turn into an age.
    passes: Mutex<VecDeque<(Instant, u64, u64)>>,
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
    /// No tree yet.
    pub fn new(page_size: usize) -> Self {
        Self {
            string_trees: DashMap::with_hasher(FxBuildHasher),
            token_trees: DashMap::with_hasher(FxBuildHasher),
            page_size: page_size.max(1),
            passes: Mutex::new(VecDeque::new()),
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

    /// Evicts what no request used for `ttl`, less than two intervals late, from every tree.
    /// Nothing ages under a `ttl` of `u32::MAX` seconds or more.
    pub fn evict_idle(&self, ttl: Duration, now: Instant) {
        if ttl >= Duration::from_secs(u64::from(u32::MAX)) {
            return;
        }
        let mut cutoff = None;
        {
            let mut passes = self.passes.lock();
            passes.push_back((now, Tree::next_stamp(), TokenTree::next_stamp()));
            while passes
                .front()
                .is_some_and(|(at, ..)| now.saturating_duration_since(*at) >= ttl)
            {
                cutoff = passes.pop_front();
            }
        }
        let Some((_, chars, tokens)) = cutoff else {
            return;
        };
        for tree in self.string_trees() {
            tree.evict_idle(chars);
        }
        for tree in self.token_trees() {
            tree.evict_idle(tokens);
        }
    }

    /// `each` runs under the read guard of the model's map entry: it must not make a tree of this
    /// store.
    pub fn evict_string_trees(&self, max_size: usize, mut each: impl FnMut(&str, &Tree)) {
        for tree_ref in &self.string_trees {
            let tree = tree_ref.value();
            tree.evict_tenant_by_size(max_size);
            each(tree_ref.key(), tree);
        }
    }

    /// As [`Self::evict_string_trees`], `each` must not make a tree of this store.
    pub fn evict_token_trees(&self, max_size: usize, mut each: impl FnMut(&str, &TokenTree)) {
        for tree_ref in &self.token_trees {
            let tree = tree_ref.value();
            tree.evict_tenant_by_size(max_size);
            each(tree_ref.key(), tree);
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/model_trees/tests.rs"]
mod tests;
