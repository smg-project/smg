//! Radix tree implementations for prefix matching and cache-aware routing.
//!
//! This module provides radix tree data structures that mirror SGLang's
//! scheduler memory management patterns. Two implementations are available:
//!
//! - [`StringTree`]: Character-based tree for HTTP router (text input)
//! - [`TokenTree`]: Token-based tree for gRPC router (pre-tokenized input)
//!
//! Both implementations support:
//! - Multi-tenant prefix tracking with LRU eviction
//! - Concurrent access via DashMap and RwLock
//! - Efficient prefix matching with match counts
//!
//! [`ModelTrees`] keeps one tree of each kind per model.
//! [`ModelPlacements`] keeps one placement map per model.

mod block;
pub mod chain_index;
/// Churn generator shared by the churn bench and the gate test; not a public API.
#[doc(hidden)]
pub mod churn;
mod common;
pub mod groups;
mod keyed;
mod lane_map;
pub mod lane_pool;
mod model_trees;
mod path_hash;
mod placements;
mod prefetch;
pub mod reference;
pub mod salt;
pub mod sharded;
pub mod snapshot;
mod string_tree;
mod token_tree;

pub use block::{
    chain_prefix_hash, compute_content_hash, compute_request_content_hashes, ApplyError,
    ContentHash, OverlapScores, SequenceHash, StoredBlock, WorkerId, WorkerIdExhausted, XXH3_SEED,
};
pub use chain_index::{BlockRef, ChainIndex, ChainIndexStats};
pub use common::{BoundedEviction, MatchResult, TenantId, CANCEL_CHECK_EVERY};
pub use groups::{Cap, Group, GroupCap, GroupKind, GroupViews, GroupViewsRead, WorkerGroups};
pub use lane_map::ChainBlockMap;
pub use lane_pool::{
    Claimed, Control, LaneHooks, LanePool, LanePoolConfig, PoolMetrics, QueueFull,
};
pub use model_trees::ModelTrees;
pub use path_hash::{hash_node_path, hash_token_path, GLOBAL_EVICTION_HASH};
pub use placements::{
    hash_token_head, live_holders_in, record_in, ModelPlacements, PlacementHolder, PlacementMap,
    PLACEMENT_HOLDER_CAP,
};
pub use reference::{request_prefix_hashes, ReferenceIndexer};
pub use sharded::{ShardedChainIndex, SHARD_SHIFT};
// Re-export under names matching old tree.rs API for easier migration
pub use string_tree::Tree;
pub use string_tree::{
    PrefixMatchResult as StringMatchResult, PrefixMatchResult, Tree as StringTree,
};
pub use token_tree::{PrefixMatchResult as TokenMatchResult, TokenTree};

/// Trait for radix tree implementations.
///
/// This trait provides a unified interface for both string-based and token-based
/// radix trees used in cache-aware routing.
pub trait RadixTree: Send + Sync {
    /// The key type for this tree (e.g., &str or &[u32])
    type Key: ?Sized;

    /// The result type returned by prefix matching
    type MatchResult: MatchResult;

    /// Insert a key with associated tenant.
    ///
    /// If the key already exists or shares a prefix with existing keys,
    /// the tree structure is updated to track the tenant association.
    fn insert(&self, key: &Self::Key, tenant: &str);

    /// Find the longest matching prefix and return the associated tenant.
    ///
    /// Returns `None` if no prefix matches.
    fn prefix_match(&self, key: &Self::Key) -> Option<TenantId>;

    /// Find the longest matching prefix with detailed match counts.
    ///
    /// Returns match result with:
    /// - `tenant`: The tenant that owns the matched prefix
    /// - `matched_count`: Number of units (chars/tokens) matched
    /// - `input_count`: Total units in the input key
    fn prefix_match_with_counts(&self, key: &Self::Key) -> Self::MatchResult;

    /// Evict cached entries for a tenant to reduce memory usage.
    ///
    /// # Arguments
    /// * `tenant` - The tenant whose entries should be evicted
    /// * `max_units` - Maximum units (chars/tokens) to retain for this tenant
    fn evict(&self, tenant: &TenantId, max_units: usize);

    // Tenant purge lives on the concrete trees (`remove_tenant_all`), not the trait.

    /// Get the current size (in units) for a tenant.
    fn tenant_size(&self, tenant: &TenantId) -> usize;

    /// Reset the tree to empty state.
    fn reset(&self);
}
