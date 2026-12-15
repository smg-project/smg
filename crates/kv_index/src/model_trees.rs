//! One string tree and one token tree per model.

use std::sync::Arc;

use dashmap::DashMap;
use rustc_hash::FxBuildHasher;

use crate::{TenantId, TokenTree, Tree};

/// The trees of one router, by model: a string tree for text prompts and a
/// token tree for tokenized ones. A model's tree is made when the model is
/// first seen and is never replaced, so a handle on it stays the model's
/// tree.
///
/// A tenant is a worker, by the name its router sends to. The owner bounds
/// the trees ([`Self::evict_string_trees`], [`Self::evict_token_trees`]) and
/// takes a worker that left out of them ([`Self::remove_tenant`],
/// [`Self::remove_tenants_from_model`]).
#[derive(Debug)]
pub struct ModelTrees {
    string_trees: DashMap<String, Arc<Tree>, FxBuildHasher>,
    token_trees: DashMap<String, Arc<TokenTree>, FxBuildHasher>,
    /// The page of every token tree made here, in tokens.
    page_size: usize,
}

/// The per-model tree, created on first sight.
///
/// Reads first: `DashMap::entry` takes the shard's *exclusive* lock (and a
/// `String` key allocation) on every call, and every request for a model lands
/// on the same shard, so the selection hot path would serialize on it. A shared
/// read plus an `Arc` clone is uncontended; only a model's first request pays
/// for the insert.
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
    /// No tree yet. A token tree made here holds pages of `page_size`
    /// tokens, one at least.
    pub fn new(page_size: usize) -> Self {
        // Keyed by the operator's model ids and read on every request: the Fx
        // hasher.
        Self {
            string_trees: DashMap::with_hasher(FxBuildHasher),
            token_trees: DashMap::with_hasher(FxBuildHasher),
            page_size: page_size.max(1),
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

    /// How many models have a string tree.
    pub fn string_tree_count(&self) -> usize {
        self.string_trees.len()
    }

    /// How many models have a token tree.
    pub fn token_tree_count(&self) -> usize {
        self.token_trees.len()
    }

    /// Every model's token tree, copied out: a pass of the owner's over the
    /// trees holds no lock of this store, so a model's first tree is not
    /// kept waiting behind it.
    pub fn token_trees(&self) -> Vec<Arc<TokenTree>> {
        self.token_trees
            .iter()
            .map(|tree| Arc::clone(tree.value()))
            .collect()
    }

    /// Every model's string tree, copied out as [`Self::token_trees`]
    /// copies the token trees.
    pub fn string_trees(&self) -> Vec<Arc<Tree>> {
        self.string_trees
            .iter()
            .map(|tree| Arc::clone(tree.value()))
            .collect()
    }

    /// Inserts the empty prompt for `tenant` in the two trees of `model_id`,
    /// making them where the model is new. The string tree then holds the
    /// tenant at its root and routes to it before it has served a request.
    /// The token tree stores no prompt under one page, so it holds nothing
    /// for the tenant yet.
    pub fn add_tenant(&self, model_id: &str, tenant: &str) {
        self.string_tree_or_new(model_id).insert_text("", tenant);
        self.token_tree_or_new(model_id).insert_tokens(&[], tenant);
    }

    /// Purges `tenant` from every model's string and token tree. A removed
    /// worker's tenant count never grows again, so size-based eviction alone
    /// would retain its subtree forever.
    pub fn remove_tenant(&self, tenant: &TenantId) {
        // Both kinds are copied out: a purge can make three passes over a
        // tree, and it runs under no lock of this store.
        for tree in self.string_trees() {
            tree.remove_tenant_all(tenant);
        }
        for tree in self.token_trees() {
            tree.remove_tenant_all(tenant);
        }
    }

    /// Purges `tenants` from the two trees of `model_id`, and from no other
    /// model's.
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

    /// Evicts every model's string tree down to the size `max_size`
    /// ([`Tree::evict_tenant_by_size`]) and hands each tree to `each` once
    /// its own eviction is done. `each` runs under the read guard of the
    /// model's map entry: it must not make a tree of this store.
    pub fn evict_string_trees(&self, max_size: usize, mut each: impl FnMut(&str, &Tree)) {
        for tree_ref in &self.string_trees {
            let tree = tree_ref.value();
            tree.evict_tenant_by_size(max_size);
            each(tree_ref.key(), tree);
        }
    }

    /// [`Self::evict_string_trees`] for the token trees, `max_size` in
    /// tokens ([`TokenTree::evict_tenant_by_size`]).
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
