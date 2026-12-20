//! Radix tree implementations for prefix matching and cache-aware routing.
//!
//! The trees mirror SGLang's scheduler memory management patterns:
//!
//! - [`StringTree`]: character-based, for the HTTP router (text input)
//! - [`TokenTree`]: token-based, for the gRPC router (pre-tokenized input)
//!
//! Both support multi-tenant prefix tracking with LRU eviction, concurrent access via DashMap and
//! RwLock, and prefix matching with match counts.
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
pub use common::{MatchResult, TenantId};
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
// `Tree` and `StringMatchResult` keep the names of the former `tree.rs` API.
pub use string_tree::Tree;
pub use string_tree::{
    PrefixMatchResult as StringMatchResult, PrefixMatchResult, Tree as StringTree,
};
pub use token_tree::{PrefixMatchResult as TokenMatchResult, TokenTree};

/// Unified interface of the string-based and token-based radix trees used in cache-aware routing.
pub trait RadixTree: Send + Sync {
    /// The key type for this tree (e.g., &str or &[u32])
    type Key: ?Sized;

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

    /// Evict cached entries for `tenant` to reduce memory usage, retaining at most `max_units`
    /// (chars/tokens) for it.
    fn evict(&self, tenant: &TenantId, max_units: usize);

    // Tenant purge lives on the concrete trees (`remove_tenant_all`), not the trait.

    /// Get the current size (in units) for a tenant.
    fn tenant_size(&self, tenant: &TenantId) -> usize;

    fn reset(&self);
}
