//! Token-based radix tree for gRPC router with pre-tokenized input.
//!
//! This implementation uses token IDs (`u32`) instead of characters,
//! matching SGLang's Python scheduler which operates on token arrays.
//!
//! **Page-aligned design**: Following SGLang's radix cache, tokens are grouped
//! into pages (default 16 tokens). Only page-aligned prefixes are cached.
//! Sequences shorter than PAGE_SIZE get no cache benefit (matching engine behavior).
//!
//! Benefits:
//! - O(1) page-key comparisons vs O(n) single-token lookups
//! - Aligned with SGLang's internal KV cache page structure
//! - Reduced hash table overhead (1 lookup per PAGE_SIZE tokens)

use std::{
    collections::{HashMap, VecDeque},
    hash::{BuildHasherDefault, Hasher},
    sync::{
        atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering},
        Arc, Weak,
    },
};

use dashmap::{mapref::entry::Entry, DashMap};
use parking_lot::{Mutex as ParkingLotMutex, RwLock as ParkingLotRwLock};
use rustc_hash::FxBuildHasher;
use tracing::debug;

use super::{
    common::{
        ensure_tenant_row, intern_tenant, matched_tenants_for_candidates, CandidateVisitor,
        MatchResult, TenantId, MATCHED_TENANTS_CAP,
    },
    RadixTree,
};

/// Token ID type (matches SGLang's token representation)
pub type TokenId = u32;

/// Default page size for token grouping (matches SGLang's default radix cache page size).
/// Configure per tree via `TokenTree::with_config` to match the backend's
/// KV page size; affinity below one backend page is unusable by the engine.
pub const PAGE_SIZE: usize = 16;

/// Children map key: a 64-bit digest of a node edge's first page.
/// A digest (not the tokens) keeps the key size independent of page size;
/// collisions are caught by the token comparison every walk already does,
/// and the insert path treats them as a non-match.
pub type TokenPageKey = u64;

type NodeRef = Arc<Node>;

/// Shard counts for DashMaps to balance concurrency vs allocation overhead.
/// Root node has more shards due to higher contention.
const ROOT_SHARD_COUNT: usize = 32;
/// A node's tenant and children maps hold a handful of entries, so their
/// shards buy no concurrency and cost twice: every shard a walk enters is one
/// allocation (dashmap's iterator wraps each shard guard in an `Arc`), so the
/// holders read of every match allocates once per shard, and every shard is
/// a cache-padded lock in every node. Two is dashmap's minimum.
const NODE_SHARD_COUNT: usize = 2;

/// Upper bound on unaligned remote hash aliases retained per aligned node so
/// many distinct suffixes sharing one live aligned prefix cannot grow the alias
/// table without bound while the tree stays under its token budget, while
/// distinct live aligned nodes each keep their own aliases.
pub(crate) const MAX_REMOTE_HASH_ALIASES_PER_NODE: usize = 256;

/// Result of applying a remote tenant delta by path hash on a [`TokenTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HashInsertOutcome {
    /// No live canonical or alias node matched the hash.
    Miss,
    /// Matched the node's canonical page-aligned path hash with `path_len` tokens.
    Exact {
        /// Token length of the matched canonical path.
        path_len: usize,
    },
    /// Matched a remote alias recorded whenever the local aligned key differs
    /// from the sender's key (for example, truncated to a coarser `page_size`
    /// or rebuilt with different namespace marker padding).
    Alias {
        /// Effective prompt token length of the sender's key (excluding any
        /// namespace marker and padding), used for sibling capability checks.
        remote_len: usize,
    },
}

struct RemoteHashAlias {
    node: Weak<Node>,
    remote_len: usize,
}

/// Eviction policy matching SGLang's scheduler options.
/// The gateway should use the same policy as the backend worker to stay in sync.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EvictionPolicy {
    /// Least Recently Used - evict oldest by last access time (default)
    #[default]
    Lru,
    /// Least Frequently Used - evict by (hit_count, last_access_time)
    Lfu,
    /// First In First Out - evict oldest by creation time
    Fifo,
    /// Most Recently Used - evict newest by last access time
    Mru,
    /// First In Last Out (stack) - evict newest by creation time
    Filo,
    /// Priority-based - evict by (priority, last_access_time), lower priority first
    Priority,
}

/// Align token count to page boundary (truncate to nearest page).
/// Matches SGLang's: `page_aligned_len = len(key) // page_size * page_size`
#[inline]
fn align_to_page(len: usize, page_size: usize) -> usize {
    (len / page_size) * page_size
}

/// What a hashed insert does with its hash at the node the path ends at.
#[derive(Clone, Copy)]
enum Naming {
    /// A plain insert: no hash.
    None,
    /// The node takes the hash and an earlier, different one leaves: a
    /// request's insert names the newest sequence that ended at the node.
    Newest(u64),
    /// The node takes the hash only when it carries none: a repair page
    /// fills what the tree has not named itself and displaces nothing.
    UnlessNamed(u64),
}

/// Digest of the first `page_size` tokens (FxHash-style multiplication mixing).
#[inline]
fn page_key_of(tokens: &[TokenId], page_size: usize) -> TokenPageKey {
    debug_assert!(tokens.len() >= page_size);
    let mut acc = 0u64;
    for &tok in &tokens[..page_size] {
        acc = acc
            .wrapping_add(tok as u64)
            .wrapping_mul(0x517cc1b727220a95);
    }
    acc
}

/// Length of the common prefix of `a` and `b` in whole pages (a multiple of
/// `page_size`). The walks round the common prefix down to the page in any
/// case, so the pages are compared as slices instead of the tokens one by
/// one: the trailing partial page a token-wise count would have found is the
/// one the rounding discards. The usual outcome is that one run is a prefix
/// of the other (a re-insert, a hit on a full node): one compare of the
/// whole aligned span settles it, and only a diverging node counts pages.
#[inline]
fn common_page_prefix(a: &[TokenId], b: &[TokenId], page_size: usize) -> usize {
    let span = align_to_page(a.len().min(b.len()), page_size);
    if a[..span] == b[..span] {
        return span;
    }
    let pages = a
        .chunks_exact(page_size)
        .zip(b.chunks_exact(page_size))
        .take_while(|(a, b)| a == b)
        .count();
    pages * page_size
}

/// A fast hasher for token page keys.
/// Uses FxHash-style multiplication mixing for excellent distribution.
#[derive(Default)]
struct TokenPageHasher(u64);

impl Hasher for TokenPageHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    // Keys are u64 digests and hash via `write_u64`; fold any other input
    // through the same mix so the hasher stays total.
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self
                .0
                .wrapping_add(b as u64)
                .wrapping_mul(0x517cc1b727220a95);
        }
    }

    // The key is already a mixed digest (`page_key_of`); pass it through.
    #[inline(always)]
    fn write_u64(&mut self, key: u64) {
        self.0 = key;
    }
}

type TokenPageHasherBuilder = BuildHasherDefault<TokenPageHasher>;

/// Create a children DashMap with page-key lookup
#[inline]
fn new_children_map() -> DashMap<TokenPageKey, NodeRef, TokenPageHasherBuilder> {
    DashMap::with_hasher_and_shard_amount(TokenPageHasherBuilder::default(), NODE_SHARD_COUNT)
}

/// Per-tenant maps keyed by interned worker ids. Tenant ids are operator
/// controlled worker URLs, hashed on every request-path lookup, so a fast
/// non-keyed hash is the right trade; map order was already arbitrary (the
/// default hasher is randomly seeded per map).
type TenantMap<V> = DashMap<TenantId, V, FxBuildHasher>;

/// Create a tenant access time DashMap
#[inline]
fn new_tenant_map() -> TenantMap<u64> {
    DashMap::with_hasher_and_shard_amount(FxBuildHasher, NODE_SHARD_COUNT)
}

/// Result of a prefix match operation with token counts.
#[derive(Debug, Clone)]
pub struct PrefixMatchResult {
    /// The tenant that owns the matched prefix
    pub tenant: TenantId,
    /// Number of tokens matched
    pub matched_token_count: usize,
    /// Total number of tokens in the input
    pub input_token_count: usize,
    /// Tenants holding the deepest matched node (capped at
    /// `MATCHED_TENANTS_CAP`): every one of them has the matched prefix,
    /// so a router can pressure-select among them instead of being bound to
    /// the single cached `tenant`. Empty when nothing matched.
    pub matched_tenants: Vec<TenantId>,
}

impl MatchResult for PrefixMatchResult {
    fn tenant(&self) -> &TenantId {
        &self.tenant
    }

    fn matched_count(&self) -> usize {
        self.matched_token_count
    }

    fn input_count(&self) -> usize {
        self.input_token_count
    }
}

/// Global timestamp counter for LRU ordering
static GLOBAL_TIMESTAMP: AtomicU64 = AtomicU64::new(0);

fn next_timestamp() -> u64 {
    GLOBAL_TIMESTAMP.fetch_add(1, Ordering::Relaxed)
}

/// Node in the token-based radix tree.
/// Uses parking_lot RwLock for better performance (no poisoning, smaller size).
/// Parent pointers enable O(d) ancestor cleanup during eviction.
struct Node {
    /// Token sequence stored at this node (always page-aligned length, multiple of PAGE_SIZE)
    tokens: ParkingLotRwLock<Vec<TokenId>>,
    /// Children nodes keyed by first PAGE_SIZE tokens (page key)
    children: DashMap<TokenPageKey, NodeRef, TokenPageHasherBuilder>,
    /// Tenants that own this node with last access timestamps
    tenant_last_access_time: TenantMap<u64>,
    /// Cached last tenant for fast access: written when a lookup misses it
    /// (the next lookup of the node takes the fast path), refreshed on one
    /// touch in sixteen (the write-contention bound).
    last_tenant: ParkingLotRwLock<Option<TenantId>>,
    /// Parent node (Weak to avoid reference cycles). None for root.
    parent: ParkingLotRwLock<Weak<Node>>,
    /// This node's key in parent's children map (for O(1) removal)
    page_key: ParkingLotRwLock<Option<TokenPageKey>>,
    /// Hit count for LFU eviction policy (incremented on each access)
    hit_count: AtomicU64,
    /// Creation timestamp for FIFO/FILO eviction policies
    creation_time: u64,
    /// Priority for priority-based eviction (higher = less likely to evict)
    priority: AtomicI32,
    /// The 8-byte hash of the root-to-node token path, set when an insert
    /// that carried one ended here (see [`TokenTree::insert_tokens_with_hash`]);
    /// `0` when none did. A split leaves it on the node that keeps the path.
    path_hash: AtomicU64,
    /// Per-node LRU of unaligned remote alias hashes (at most
    /// `MAX_REMOTE_HASH_ALIASES_PER_NODE`) currently pointing at this node in
    /// `TokenTree::remote_hashed`. Empty `VecDeque` allocates no heap memory,
    /// so homogeneous meshes pay no heap overhead.
    remote_aliases: ParkingLotMutex<VecDeque<u64>>,
}

/// Takes the children apart by a stack: the derived drop would recurse one
/// frame per level, and a path is as deep as the sequences inserted along it
/// nest. Only the last owner of a child takes its children; a child another
/// holder keeps leaves them to its own drop.
impl Drop for Node {
    fn drop(&mut self) {
        fn take(
            children: &DashMap<TokenPageKey, NodeRef, TokenPageHasherBuilder>,
            stack: &mut Vec<NodeRef>,
        ) {
            children.retain(|_, child| {
                stack.push(Arc::clone(child));
                false
            });
        }
        if self.children.is_empty() {
            return;
        }
        let mut stack = Vec::new();
        take(&self.children, &mut stack);
        while let Some(child) = stack.pop() {
            if let Some(child) = Arc::into_inner(child) {
                take(&child.children, &mut stack);
            }
        }
    }
}

impl Node {
    fn new(tokens: Vec<TokenId>) -> Self {
        Self {
            tokens: ParkingLotRwLock::new(tokens),
            children: new_children_map(),
            tenant_last_access_time: new_tenant_map(),
            last_tenant: ParkingLotRwLock::new(None),
            parent: ParkingLotRwLock::new(Weak::new()),
            page_key: ParkingLotRwLock::new(None),
            hit_count: AtomicU64::new(0),
            creation_time: next_timestamp(),
            priority: AtomicI32::new(0),
            path_hash: AtomicU64::new(0),
            remote_aliases: ParkingLotMutex::new(VecDeque::new()),
        }
    }

    fn new_root() -> Self {
        Self {
            tokens: ParkingLotRwLock::new(Vec::new()),
            children: DashMap::with_hasher_and_shard_amount(
                TokenPageHasherBuilder::default(),
                ROOT_SHARD_COUNT,
            ),
            tenant_last_access_time: DashMap::with_hasher_and_shard_amount(
                FxBuildHasher,
                ROOT_SHARD_COUNT,
            ),
            last_tenant: ParkingLotRwLock::new(None),
            parent: ParkingLotRwLock::new(Weak::new()),
            page_key: ParkingLotRwLock::new(None),
            hit_count: AtomicU64::new(0),
            creation_time: 0,                   // Root is always oldest
            priority: AtomicI32::new(i32::MIN), // Root has minimum priority (matches SGLang)
            path_hash: AtomicU64::new(0),
            remote_aliases: ParkingLotMutex::new(VecDeque::new()),
        }
    }

    /// Set parent pointer and page key for this node
    fn set_parent(&self, parent: &NodeRef, key: TokenPageKey) {
        *self.parent.write() = Arc::downgrade(parent);
        *self.page_key.write() = Some(key);
    }

    /// Check if this node is empty (no tenants and no children)
    fn is_empty(&self) -> bool {
        self.tenant_last_access_time.is_empty() && self.children.is_empty()
    }

    /// Get any tenant that owns this node (for match results)
    fn get_any_tenant(&self) -> Option<TenantId> {
        // Fast path: check cached tenant (parking_lot has no poisoning)
        let guard = self.last_tenant.read();
        if let Some(ref tenant) = *guard {
            // Use borrowed lookup to avoid Arc clone for validation
            if self.tenant_last_access_time.contains_key(tenant.as_ref()) {
                return Some(Arc::clone(tenant));
            }
        }
        drop(guard);

        // Slow path: the first tenant in map order, written into the cache so
        // the next lookup takes the fast path (the string tree populates its
        // cache on the same miss). The shard walk behind `iter()` allocates
        // once per shard it enters, so a node that never caches pays it on
        // every match, and more the later its tenant's shard.
        let tenant = self
            .tenant_last_access_time
            .iter()
            .next()
            .map(|entry| Arc::clone(entry.key()))?;
        if let Some(mut guard) = self.last_tenant.try_write() {
            *guard = Some(Arc::clone(&tenant));
        }
        Some(tenant)
    }

    /// Up to [`MATCHED_TENANTS_CAP`] tenants of this node, in map order.
    fn matched_tenants(&self) -> Vec<TenantId> {
        self.tenant_last_access_time
            .iter()
            .take(MATCHED_TENANTS_CAP)
            .map(|entry| Arc::clone(entry.key()))
            .collect()
    }

    /// Up to [`MATCHED_TENANTS_CAP`] tenants of this node drawn from
    /// `visit_candidates`, probing the node's tenant map directly per candidate
    /// URL and stopping as soon as the cap (or node tenant count) is reached.
    fn matched_tenants_for_candidates(
        &self,
        visit_candidates: &mut CandidateVisitor<'_>,
    ) -> Vec<TenantId> {
        matched_tenants_for_candidates(&self.tenant_last_access_time, visit_candidates)
    }

    /// Update tenant access and cache (with probabilistic update to reduce contention).
    ///
    /// # Arguments
    /// * `tenant` - The tenant to touch
    /// * `track_lfu` - If true, increment hit_count for LFU policy (only needed when eviction_policy == LFU)
    /// Returns true when this call newly attached the tenant to the node —
    /// the atomic winner under concurrency, so token accounting tied to it is
    /// exact.
    fn touch_tenant(&self, tenant: &TenantId, ts: u64, track_lfu: bool) -> bool {
        // Conditionally increment hit count (only for LFU policy to reduce contention)
        if track_lfu {
            self.hit_count.fetch_add(1, Ordering::Relaxed);
        }

        // Fast path: try to update existing entry without Arc clone
        // DashMap supports Borrow<str> lookups, avoiding allocation
        let newly_attached =
            if let Some(mut entry) = self.tenant_last_access_time.get_mut(tenant.as_ref()) {
                *entry = ts;
                false
            } else {
                // Slow path: insert new entry (requires Arc clone)
                self.tenant_last_access_time
                    .insert(Arc::clone(tenant), ts)
                    .is_none()
            };

        // Probabilistic cache update (1/16 chance) to reduce write contention
        if ts & 0xF == 0 {
            if let Some(mut guard) = self.last_tenant.try_write() {
                *guard = Some(Arc::clone(tenant));
            }
        }

        newly_attached
    }

    /// `get_any_tenant` and `touch_tenant` in one map operation: stamp the
    /// cached tenant if it still owns this node, else the first tenant in map
    /// order. One write-locked lookup instead of a read-locked check followed
    /// by a write-locked update. `None` when no tenant owns the node (then
    /// nothing is stamped or counted, as before).
    ///
    /// A returned tenant is always one this call stamped: both branches pick
    /// and stamp under the same shard guard, so an eviction cannot remove the
    /// pick in between and leave the match naming a tenant that no longer
    /// owns the node. A match never re-attaches an evicted tenant.
    fn touch_any_tenant(&self, ts: u64, track_lfu: bool) -> Option<TenantId> {
        let cached = self.last_tenant.read().clone();
        let mut missed = false;
        let tenant = cached
            .filter(|tenant| {
                self.tenant_last_access_time
                    .get_mut(tenant.as_ref())
                    .map(|mut stamp| *stamp = ts)
                    .is_some()
            })
            .or_else(|| {
                missed = true;
                self.tenant_last_access_time
                    .iter_mut()
                    .next()
                    .map(|mut entry| {
                        *entry.value_mut() = ts;
                        Arc::clone(entry.key())
                    })
            })?;
        if track_lfu {
            self.hit_count.fetch_add(1, Ordering::Relaxed);
        }
        // A miss writes the cache (the next touch takes the fast path instead
        // of the per-shard walk); a hit refreshes it on one timestamp in
        // sixteen, the write-contention bound.
        if missed || ts & 0xF == 0 {
            if let Some(mut guard) = self.last_tenant.try_write() {
                *guard = Some(Arc::clone(&tenant));
            }
        }
        Some(tenant)
    }
}

/// Token-based radix tree for cache-aware routing.
pub struct TokenTree {
    root: NodeRef,
    /// Track total tokens per tenant for eviction decisions
    tenant_token_count: TenantMap<usize>,
    /// Tree-wide token total (sum of `tenant_token_count`); the budget
    /// checked by `evict_tenant_by_size`
    total_token_count: AtomicUsize,
    /// Eviction policy (should match the backend worker's policy)
    eviction_policy: EvictionPolicy,
    /// Page size for token grouping (should match the backend worker's page size)
    page_size: usize,
    /// The node each hashed insert ended at, by path hash, so a path named
    /// by its hash alone (a mesh delta) resolves to its node without a
    /// second copy of the tokens; an entry leaves with its node, under the
    /// same eviction (see [`TokenTree::cleanup_empty_ancestors_with_parent`]).
    hashed: DashMap<u64, Weak<Node>, FxBuildHasher>,
    /// Bounded, eviction-aware alias map from remote unaligned path hashes
    /// (e.g., a 48-token hash from a 16-token peer) to the locally aligned node
    /// (e.g., 32 tokens) for delta application only. Bounded per node by
    /// `MAX_REMOTE_HASH_ALIASES_PER_NODE` via `Node::remote_aliases`, so total
    /// aliases scale with live nodes bounded by the tree's token budget.
    /// [`TokenTree::entry_by_hash`] ignores this map so exact-path repair
    /// lookups never return a truncated prefix for a longer hash.
    remote_hashed: DashMap<u64, RemoteHashAlias, FxBuildHasher>,
    /// Bumped after [`TokenTree::clear`] empties the root so parked iterators
    /// stop instead of walking subtrees unlinked by clearing the root.
    clear_epoch: Arc<AtomicU64>,
}

impl std::fmt::Debug for TokenTree {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenTree")
            .field("tenant_count", &self.tenant_token_count.len())
            .field(
                "total_tokens",
                &self.total_token_count.load(Ordering::Relaxed),
            )
            .field("eviction_policy", &self.eviction_policy)
            .field("page_size", &self.page_size)
            .finish_non_exhaustive()
    }
}

impl Default for TokenTree {
    fn default() -> Self {
        Self::new()
    }
}

impl TokenTree {
    /// Create a new TokenTree with default settings (page_size=16, eviction_policy=LRU).
    pub fn new() -> Self {
        Self::with_config(PAGE_SIZE, EvictionPolicy::default())
    }

    /// Create a new TokenTree with a specific eviction policy (uses default page_size=16).
    /// The policy should match the backend worker's policy to stay in sync.
    pub fn with_policy(policy: EvictionPolicy) -> Self {
        Self::with_config(PAGE_SIZE, policy)
    }

    /// Create a new TokenTree with specific page size and eviction policy.
    ///
    /// # Arguments
    /// * `page_size` - Token page size for grouping (must match backend worker's page size).
    ///   SGLang supports: 1, 16, 32, 64, 128 depending on attention backend.
    ///   **Note**: Currently only page_size=16 is supported at compile time.
    /// * `policy` - Eviction policy (should match the backend worker's policy).
    ///
    /// # Panics
    /// Panics if `page_size` != 16 (compile-time limitation, future versions may support other sizes).
    pub fn with_config(page_size: usize, policy: EvictionPolicy) -> Self {
        assert!(page_size >= 1, "page_size must be at least 1");
        Self {
            root: Arc::new(Node::new_root()),
            tenant_token_count: DashMap::with_hasher_and_shard_amount(
                FxBuildHasher,
                ROOT_SHARD_COUNT,
            ),
            total_token_count: AtomicUsize::new(0),
            eviction_policy: policy,
            page_size,
            hashed: DashMap::with_hasher(FxBuildHasher),
            remote_hashed: DashMap::with_hasher(FxBuildHasher),
            clear_epoch: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Get the current eviction policy.
    pub fn eviction_policy(&self) -> EvictionPolicy {
        self.eviction_policy
    }

    /// Get the page size used for token grouping.
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// The length of the page-aligned prefix of a sequence of `len` tokens:
    /// what an insert of the sequence stores, so the path a hash of it names.
    pub fn aligned_len(&self, len: usize) -> usize {
        align_to_page(len, self.page_size)
    }

    /// Insert a token sequence with associated tenant.
    ///
    /// **Page-aligned**: Input is aligned to PAGE_SIZE boundary.
    /// Sequences shorter than PAGE_SIZE are skipped (no cache benefit).
    pub fn insert_tokens(&self, tokens: &[TokenId], tenant: &str) {
        self.insert_tokens_hashed(tokens, tenant, Naming::None);
    }

    /// [`Self::insert_tokens`], and the node the (page-aligned) path ends
    /// at remembers `path_hash`: the caller's [`crate::hash_token_path`] of
    /// the page-aligned prefix of `tokens`, the path the tree stores and the
    /// one a peer's delta names, so that [`Self::insert_tenant_by_hash`]
    /// finds the node later. The hash lives and dies with the node under the
    /// tree's own eviction. A sequence under one page inserts nothing and
    /// remembers nothing. The caller hashes, so a tree never asked by hash
    /// never pays for one.
    pub fn insert_tokens_with_hash(&self, tokens: &[TokenId], tenant: &str, path_hash: u64) {
        self.insert_tokens_hashed(tokens, tenant, Naming::Newest(path_hash));
    }

    /// [`Self::insert_tokens_with_hash`] for a path a peer repaired: the node
    /// takes `path_hash` only when it carries none, so a repair never
    /// displaces the hash this tree recorded from its own request. The
    /// request path and a repair page both hash a node's page-aligned path,
    /// so the two agree whenever their callers do; the rule guards the node's
    /// own record against any caller handing it another hash. A node the
    /// tree never named itself answers to the repair's hash.
    pub fn insert_tokens_with_hash_unless_named(
        &self,
        tokens: &[TokenId],
        tenant: &str,
        path_hash: u64,
    ) {
        self.insert_tokens_hashed(tokens, tenant, Naming::UnlessNamed(path_hash));
    }

    /// [`Self::insert_tokens_with_hash_unless_named`], and when `alias`
    /// names a distinct non-zero remote `(hash, remote_len)` pair (such as a
    /// longer prefix hash received from a peer with a smaller `page_size`),
    /// records a bounded, eviction-aware alias for
    /// [`Self::insert_tenant_by_hash`] without altering the node's canonical
    /// [`Self::entry_by_hash`] key. When `evict_alias_on_full` is `false`
    /// (bulk repair replay), an already-full per-node alias table keeps its
    /// existing hot/triggered aliases rather than evicting them in tree walk
    /// order; when `true` (targeted trigger refresh or exact-hit propagation),
    /// the alias is promoted to the hot back and evicts the coldest front entry.
    pub fn insert_tokens_with_hash_unless_named_and_alias(
        &self,
        tokens: &[TokenId],
        tenant: &str,
        path_hash: u64,
        alias: Option<(u64, usize)>,
        evict_alias_on_full: bool,
    ) {
        if let Some(end) = self.insert_tokens_hashed(tokens, tenant, Naming::UnlessNamed(path_hash))
        {
            if let Some((alias_hash, remote_len)) =
                alias.filter(|&(alias_hash, _)| alias_hash != 0 && alias_hash != path_hash)
            {
                self.record_remote_hash_alias(alias_hash, &end, remote_len, evict_alias_on_full);
            }
        }
    }

    fn record_remote_hash_alias(
        &self,
        alias_hash: u64,
        end: &NodeRef,
        remote_len: usize,
        evict_on_full: bool,
    ) {
        let mut aliases = end.remote_aliases.lock();
        if evict_on_full {
            if let Some(pos) = aliases.iter().position(|&h| h == alias_hash) {
                aliases.remove(pos);
            }
            aliases.push_back(alias_hash);
            self.remote_hashed.insert(
                alias_hash,
                RemoteHashAlias {
                    node: Arc::downgrade(end),
                    remote_len,
                },
            );
            while aliases.len() > MAX_REMOTE_HASH_ALIASES_PER_NODE {
                if let Some(victim) = aliases.pop_front() {
                    self.remote_hashed.remove_if(&victim, |_, alias| {
                        std::ptr::eq(alias.node.as_ptr(), Arc::as_ptr(end))
                    });
                }
            }
        } else if aliases.contains(&alias_hash) {
            // Bulk replay of an already-tracked alias keeps its current LRU position.
            self.remote_hashed.insert(
                alias_hash,
                RemoteHashAlias {
                    node: Arc::downgrade(end),
                    remote_len,
                },
            );
        } else if aliases.len() < MAX_REMOTE_HASH_ALIASES_PER_NODE {
            // Bulk replay inserts into the cold front so hot/targeted aliases at
            // the back are protected when capacity is later reached.
            aliases.push_front(alias_hash);
            self.remote_hashed.insert(
                alias_hash,
                RemoteHashAlias {
                    node: Arc::downgrade(end),
                    remote_len,
                },
            );
        }
    }

    fn touch_remote_hash_alias(node: &NodeRef, alias_hash: u64) {
        let mut aliases = node.remote_aliases.lock();
        if aliases.back() == Some(&alias_hash) {
            return;
        }
        if let Some(pos) = aliases.iter().position(|&h| h == alias_hash) {
            aliases.remove(pos);
            aliases.push_back(alias_hash);
        }
    }

    /// Promote `alias_hash` to the hot end of the existing live node matching
    /// aligned `tokens`, without creating nodes or attaching any tenants.
    /// Returns `true` when the exact aligned node is still live and owns at
    /// least one tenant, `false` if the node is absent or already purged.
    pub fn promote_remote_hash_alias(
        &self,
        tokens: &[TokenId],
        alias_hash: u64,
        remote_len: usize,
    ) -> bool {
        const MAX_RETRIES: usize = 8;
        let page_size = self.page_size;
        if alias_hash == 0
            || tokens.is_empty()
            || align_to_page(tokens.len(), page_size) != tokens.len()
        {
            return false;
        }
        let clear_epoch = self.clear_epoch.load(Ordering::Acquire);

        for attempt in 0..=MAX_RETRIES {
            let mut remaining = tokens;
            let mut parent = Arc::clone(&self.root);
            let mut current = Arc::clone(&self.root);

            while remaining.len() >= page_size {
                let page_key = page_key_of(remaining, page_size);
                let Some(child) = current
                    .children
                    .get(&page_key)
                    .map(|e| Arc::clone(e.value()))
                else {
                    return false;
                };

                let child_tokens = child.tokens.read();
                if !std::ptr::eq(child.parent.read().as_ptr(), Arc::as_ptr(&current)) {
                    drop(child_tokens);
                    if self.clear_epoch.load(Ordering::Acquire) != clear_epoch {
                        return false;
                    }
                    std::hint::spin_loop();
                    continue;
                }
                let child_len = child_tokens.len();
                let match_len = common_page_prefix(remaining, &child_tokens, page_size);
                drop(child_tokens);

                if match_len == child_len {
                    remaining = &remaining[match_len..];
                    parent = current;
                    current = child;
                } else {
                    return false;
                }
            }

            let has_tenants = !current.tenant_last_access_time.is_empty();
            let parent_unchanged =
                std::ptr::eq(current.parent.read().as_ptr(), Arc::as_ptr(&parent));
            let full_path = self.path_of(&current);
            if self.clear_epoch.load(Ordering::Acquire) != clear_epoch {
                return false;
            }
            if !has_tenants {
                if (!parent_unchanged || full_path.is_none()) && attempt < MAX_RETRIES {
                    std::hint::spin_loop();
                    continue;
                }
                return false;
            }
            if full_path.as_deref() != Some(tokens) || !parent_unchanged {
                if attempt < MAX_RETRIES {
                    std::hint::spin_loop();
                    continue;
                }
                return false;
            }

            if current.path_hash.load(Ordering::Relaxed) == alias_hash {
                return true;
            }
            self.record_remote_hash_alias(alias_hash, &current, remote_len, true);
            return true;
        }
        false
    }

    fn retain_live_remote_hashes(&self) {
        if !self.remote_hashed.is_empty() {
            self.remote_hashed
                .retain(|_, alias| alias.node.strong_count() > 0);
        }
    }

    /// Whether a live node in this tree currently owns canonical `path_hash`.
    pub fn has_canonical_hash(&self, path_hash: u64) -> bool {
        path_hash != 0
            && self
                .hashed
                .get(&path_hash)
                .and_then(|entry| entry.value().upgrade())
                .is_some_and(|node| {
                    node.path_hash.load(Ordering::Relaxed) == path_hash
                        && !node.tenant_last_access_time.is_empty()
                })
    }

    /// Look up the live root-to-node token path for canonical `path_hash`
    /// without snapshotting or sorting tenants.
    pub fn path_by_hash(&self, path_hash: u64) -> Option<Vec<TokenId>> {
        if path_hash == 0 {
            return None;
        }
        let epoch = self.clear_epoch.load(Ordering::Acquire);
        let node = self
            .hashed
            .get(&path_hash)
            .and_then(|entry| entry.value().upgrade())?;
        if node.path_hash.load(Ordering::Relaxed) != path_hash
            || node.tenant_last_access_time.is_empty()
        {
            return None;
        }
        let path = self.path_of(&node)?;
        if node.path_hash.load(Ordering::Relaxed) != path_hash
            || self.clear_epoch.load(Ordering::Acquire) != epoch
        {
            return None;
        }
        Some(path)
    }

    /// Attach `tenant` to the path an earlier hashed insert recorded under
    /// `path_hash`, as [`Self::insert_tokens`] of those tokens would: along
    /// the whole path. `false` when no live node carries the hash, the shape
    /// of a path the tree evicted or never held; the caller then asks a peer
    /// for the tokens. The path is read back from the node's parent chain,
    /// each edge with its parent under the node's tokens guard (the pair a
    /// split rewrites in one section), and inserted through the same descent
    /// as any other sequence, so the attach meets every split and eviction
    /// rule once, there.
    pub fn insert_tenant_by_hash(&self, path_hash: u64, tenant: &str) -> bool {
        self.insert_tenant_by_hash_outcome(path_hash, tenant) != HashInsertOutcome::Miss
    }

    /// [`Self::insert_tenant_by_hash`], returning whether the delta resolved
    /// against the node's canonical aligned hash ([`HashInsertOutcome::Exact`])
    /// or an unaligned remote alias ([`HashInsertOutcome::Alias`]).
    pub fn insert_tenant_by_hash_outcome(&self, path_hash: u64, tenant: &str) -> HashInsertOutcome {
        if let Some(node) = self
            .hashed
            .get(&path_hash)
            .and_then(|entry| entry.value().upgrade())
        {
            if let Some(path) = self.path_of(&node) {
                let path_len = path.len();
                self.insert_tokens_hashed(&path, tenant, Naming::Newest(path_hash));
                return HashInsertOutcome::Exact { path_len };
            }
        }
        let Some((node, remote_len)) = self.remote_hashed.get(&path_hash).and_then(|entry| {
            entry
                .value()
                .node
                .upgrade()
                .map(|node| (node, entry.value().remote_len))
        }) else {
            if !self.remote_hashed.is_empty() {
                self.remote_hashed
                    .remove_if(&path_hash, |_, alias| alias.node.strong_count() == 0);
            }
            return HashInsertOutcome::Miss;
        };
        let Some(path) = self.path_of(&node) else {
            self.remote_hashed.remove_if(&path_hash, |_, alias| {
                std::ptr::eq(alias.node.as_ptr(), Arc::as_ptr(&node))
            });
            return HashInsertOutcome::Miss;
        };
        // Promote the hit alias to the hot back of this node's LRU and keep
        // the node's canonical aligned hash intact while applying the delta.
        Self::touch_remote_hash_alias(&node, path_hash);
        self.insert_tokens_hashed(&path, tenant, Naming::None);
        HashInsertOutcome::Alias { remote_len }
    }

    /// Look up the live root-to-node tokens and sorted `(tenant, epoch)` pairs
    /// for `path_hash` without walking the tree from the root. Returns `None`
    /// if no live node currently owns `path_hash`, its ancestor chain was
    /// detached or cleared, or it holds no active tenants.
    #[expect(
        clippy::type_complexity,
        reason = "matches EntriesIter::Item tuple shape directly without adding a public alias"
    )]
    pub fn entry_by_hash(&self, path_hash: u64) -> Option<(Vec<TokenId>, Vec<(TenantId, u64)>)> {
        if path_hash == 0 {
            return None;
        }
        let epoch = self.clear_epoch.load(Ordering::Acquire);
        let node = self
            .hashed
            .get(&path_hash)
            .and_then(|entry| entry.value().upgrade())?;
        if node.path_hash.load(Ordering::Relaxed) != path_hash {
            return None;
        }
        // Snapshot tenants before the final reachability check so a tenant
        // attached to a detached leaf after path validation can never be returned.
        let tenants = snapshot_tenants(&node);
        if tenants.is_empty() {
            return None;
        }
        let path = self.path_of(&node)?;
        if node.path_hash.load(Ordering::Relaxed) != path_hash
            || self.clear_epoch.load(Ordering::Acquire) != epoch
        {
            return None;
        }
        Some((path, tenants))
    }

    /// Read-only, uncapped lookup of live `(tenant, epoch)` pairs holding the
    /// full page-aligned prefix `tokens` (either on a node ending at `tokens`
    /// or on a compressed edge whose prefix covers `tokens`), sorted by tenant
    /// id.
    ///
    /// Unlike [`Self::match_prefix_with_counts`], this never calls
    /// `touch_tenant` (so it cannot restore a concurrently evicted tenant) and
    /// does not truncate at `MATCHED_TENANTS_CAP`. If a concurrent split or
    /// eviction moves/detaches the selected node after descent, retries from
    /// the root up to a bounded budget so a live prefix owner on the new split
    /// parent is not missed. Returns an empty `Vec` if `tokens` is empty, not
    /// aligned to `self.page_size`, not covered by any live node, or cleared
    /// concurrently.
    pub fn tenants_for_prefix(&self, tokens: &[TokenId]) -> Vec<(TenantId, u64)> {
        const MAX_RETRIES: usize = 8;
        let page_size = self.page_size;
        if tokens.is_empty() || align_to_page(tokens.len(), page_size) != tokens.len() {
            return Vec::new();
        }
        let clear_epoch = self.clear_epoch.load(Ordering::Acquire);

        for attempt in 0..=MAX_RETRIES {
            let mut remaining = tokens;
            let mut parent = Arc::clone(&self.root);
            let mut current = Arc::clone(&self.root);
            let mut compressed_prefix = false;

            while remaining.len() >= page_size {
                let page_key = page_key_of(remaining, page_size);
                let Some(child) = current
                    .children
                    .get(&page_key)
                    .map(|e| Arc::clone(e.value()))
                else {
                    return Vec::new();
                };

                let child_tokens = child.tokens.read();
                if !std::ptr::eq(child.parent.read().as_ptr(), Arc::as_ptr(&current)) {
                    drop(child_tokens);
                    if self.clear_epoch.load(Ordering::Acquire) != clear_epoch {
                        return Vec::new();
                    }
                    std::hint::spin_loop();
                    continue;
                }
                let child_len = child_tokens.len();
                let match_len = common_page_prefix(remaining, &child_tokens, page_size);
                drop(child_tokens);

                if match_len == child_len {
                    remaining = &remaining[match_len..];
                    parent = current;
                    current = child;
                } else if match_len == remaining.len() {
                    // `remaining` is a page-aligned prefix of this compressed
                    // edge: every tenant on `child` holds all of `tokens`.
                    parent = current;
                    current = child;
                    compressed_prefix = true;
                    break;
                } else {
                    return Vec::new();
                }
            }

            // Snapshot tenants before reachability validation so a tenant
            // attached to a detached node after path validation is never
            // returned.
            let tenants = snapshot_tenants(&current);
            let parent_unchanged =
                std::ptr::eq(current.parent.read().as_ptr(), Arc::as_ptr(&parent));
            let full_path = self.path_of(&current);
            if self.clear_epoch.load(Ordering::Acquire) != clear_epoch {
                return Vec::new();
            }

            if tenants.is_empty() {
                if (!parent_unchanged || full_path.is_none()) && attempt < MAX_RETRIES {
                    std::hint::spin_loop();
                    continue;
                }
                return Vec::new();
            }

            let Some(full_path) = full_path else {
                if attempt < MAX_RETRIES {
                    std::hint::spin_loop();
                    continue;
                }
                return Vec::new();
            };
            if !full_path.starts_with(tokens) {
                if attempt < MAX_RETRIES {
                    std::hint::spin_loop();
                    continue;
                }
                return Vec::new();
            }
            if compressed_prefix && !parent_unchanged && attempt < MAX_RETRIES {
                std::hint::spin_loop();
                continue;
            }
            return tenants;
        }
        Vec::new()
    }

    /// How many paths a hash names (the size of the mesh lookup).
    pub fn hashed_paths(&self) -> usize {
        self.hashed.len()
    }

    /// The root-to-node tokens, verified hop by hop from `node` up to `self.root`.
    fn path_of(&self, node: &NodeRef) -> Option<Vec<TokenId>> {
        path_from_root(&self.root, node)
    }

    /// Apply `naming` at `node`, the end of an inserted path. The two named
    /// arms may race on one node (a repair page streams while requests
    /// route); their orders are chosen so that every interleaving ends with
    /// the request's hash on the node and one entry in the map: a request
    /// inserts its entry, swaps the node's hash and removes the earlier
    /// entry (`record_hash`); a repair that has read the node as unnamed
    /// claims it through [`Self::claim_unless_named`].
    fn record(&self, node: &NodeRef, naming: Naming) {
        match naming {
            Naming::None => {}
            Naming::Newest(path_hash) => self.record_hash(node, Some(path_hash)),
            Naming::UnlessNamed(path_hash) => {
                if node.path_hash.load(Ordering::Relaxed) == 0 {
                    self.claim_unless_named(node, path_hash);
                }
            }
        }
    }

    /// A repair's claim of a node it read as unnamed: insert the entry,
    /// compare-exchange the node's hash from 0, and take the entry back only
    /// when the exchange lost to a different hash. A request that named the
    /// node with this same hash in between wrote this same entry (the request
    /// path and a repair page hash a node's page-aligned path alike), so the
    /// entry is the request's as much as the repair's and stays; removing it
    /// would leave a named node that no lookup reaches until its eviction.
    fn claim_unless_named(&self, node: &NodeRef, path_hash: u64) {
        self.hashed.insert(path_hash, Arc::downgrade(node));
        if let Err(current) =
            node.path_hash
                .compare_exchange(0, path_hash, Ordering::Relaxed, Ordering::Relaxed)
        {
            if current != path_hash {
                self.hashed.remove_if(&path_hash, |_, weak| {
                    std::ptr::eq(weak.as_ptr(), Arc::as_ptr(node))
                });
            }
        }
    }

    /// Remember `node` as the end of the path hashed `path_hash`: the node
    /// carries the hash and the map names the node. A node that already
    /// carries it costs one load; a hash moving to another node (its earlier
    /// node was detached and the tokens re-inserted) replaces the entry; a
    /// node handed a second hash (two sequences that differ only inside
    /// their last, unaligned page end at one node) keeps the newer one and
    /// its earlier entry leaves the map, so a node is named once and the
    /// map holds at most one entry per hashed node.
    fn record_hash(&self, node: &NodeRef, path_hash: Option<u64>) {
        let Some(path_hash) = path_hash else {
            return;
        };
        if node.path_hash.load(Ordering::Relaxed) == path_hash {
            return;
        }
        self.hashed.insert(path_hash, Arc::downgrade(node));
        let earlier = node.path_hash.swap(path_hash, Ordering::Relaxed);
        if earlier != 0 && earlier != path_hash {
            self.hashed.remove_if(&earlier, |_, weak| {
                std::ptr::eq(weak.as_ptr(), Arc::as_ptr(node))
            });
        }
    }

    /// Drop the canonical hash and any per-node remote aliases naming `node`,
    /// if they still point to `node` (a re-inserted twin's entries stay), once
    /// the node has left the tree.
    fn forget_hash(&self, node: &NodeRef) {
        let path_hash = node.path_hash.load(Ordering::Relaxed);
        if path_hash != 0 {
            self.hashed.remove_if(&path_hash, |_, weak| {
                std::ptr::eq(weak.as_ptr(), Arc::as_ptr(node))
            });
        }
        let aliases = std::mem::take(&mut *node.remote_aliases.lock());
        for alias_hash in aliases {
            self.remote_hashed.remove_if(&alias_hash, |_, alias| {
                std::ptr::eq(alias.node.as_ptr(), Arc::as_ptr(node))
            });
        }
    }

    fn insert_tokens_hashed(
        &self,
        tokens: &[TokenId],
        tenant: &str,
        naming: Naming,
    ) -> Option<NodeRef> {
        let page_size = self.page_size;
        // Align to page boundary (truncate to nearest page)
        let aligned_len = align_to_page(tokens.len(), page_size);
        if aligned_len == 0 {
            // Sequence too short for cache benefit (matches SGLang behavior)
            return None;
        }
        let tokens = &tokens[..aligned_len];

        let tenant_id = intern_tenant(tenant);

        // Ensure tenant exists at root
        ensure_tenant_row(&self.root.tenant_last_access_time, &tenant_id);
        ensure_tenant_row(&self.tenant_token_count, &tenant_id);

        // Compute once: only track hit counts for LFU policy
        let track_lfu = self.eviction_policy == EvictionPolicy::Lfu;

        // Descend from the root inserting the whole sequence.
        let (tokens_added, ends_at) = Self::insert_from(
            Arc::clone(&self.root),
            tokens,
            Arc::clone(&tenant_id),
            next_timestamp(),
            track_lfu,
            page_size,
        );

        // Update tenant token count and tree-wide total
        self.add_tenant_tokens(tenant_id, tokens_added);
        if let Some(ref end) = ends_at {
            self.record(end, naming);
        }
        ends_at
    }

    /// Insert `remaining` for `tenant_id` starting the descent at `current`
    /// (treated as the parent of the first edge), returning the number of new
    /// tokens to add to the tenant's count and the node the sequence ends at
    /// (none when nothing was inserted). Holds the exact node-split /
    /// tenant-attach / counting logic of [`Self::insert_tokens`]; the caller
    /// owns root bookkeeping and folding the returned count into
    /// `tenant_token_count`.
    ///
    /// [`Self::match_and_insert_with`] reuses this to splice only the *unmatched
    /// suffix* at the fall-off node (after re-attaching the tenant to the matched
    /// ancestor nodes), so the already-matched prefix is never re-walked; except
    /// when its replay finds an edge gone (an eviction detached a path node while
    /// the caller chose the tenant): then it descends again from the root over the
    /// whole aligned sequence, so that the suffix lands under live nodes. The
    /// credit stays exact, since a node the replay already attached is a full
    /// match here and adds nothing, though such a node is touched a second time
    /// (under LFU its hit count rises twice for the one request), on that rare
    /// path alone.
    fn insert_from(
        mut current: NodeRef,
        mut remaining: &[TokenId],
        tenant_id: TenantId,
        ts: u64,
        track_lfu: bool,
        page_size: usize,
    ) -> (usize, Option<NodeRef>) {
        let mut tokens_added = 0usize;
        // The node the sequence ends at: the one a `Done` step names, else the
        // last node a full match descended into.
        let mut ends_at: Option<NodeRef> = None;

        // Result type to carry state out of the match block
        // This allows the entry guard to be dropped before we update current
        enum InsertStep {
            Done(usize, Option<NodeRef>),
            Continue {
                next: NodeRef,
                advance: usize,
                counted: usize,
            },
        }

        while remaining.len() >= page_size {
            // Use first PAGE_SIZE tokens as key for children lookup
            let page_key = page_key_of(remaining, page_size);

            let step = match current.children.entry(page_key) {
                Entry::Vacant(entry) => {
                    // No child with this page key - create new node
                    let new_node = Arc::new(Node::new(remaining.to_vec()));
                    new_node.set_parent(&current, page_key);
                    new_node.touch_tenant(&tenant_id, ts, track_lfu);
                    entry.insert(Arc::clone(&new_node));
                    InsertStep::Done(remaining.len(), Some(new_node))
                }
                Entry::Occupied(mut entry) => {
                    let child = Arc::clone(entry.get());
                    let child_tokens = child.tokens.read();
                    let child_len = child_tokens.len();

                    // The common prefix, in whole pages
                    let common_len = common_page_prefix(remaining, &child_tokens, page_size);

                    if common_len == 0 {
                        // No page-aligned match despite same page key (shouldn't happen)
                        drop(child_tokens);
                        InsertStep::Done(0, None)
                    } else if common_len == child_len {
                        // Full match with child - continue traversal. Count
                        // the tokens only on first attach (atomic via
                        // touch_tenant), or repeat traffic inflates
                        // `tenant_token_count`.
                        drop(child_tokens);
                        let newly_attached = child.touch_tenant(&tenant_id, ts, track_lfu);
                        InsertStep::Continue {
                            next: child,
                            advance: common_len,
                            counted: if newly_attached { common_len } else { 0 },
                        }
                    } else if common_len >= remaining.len() {
                        // Input is prefix of child - split child at page boundary
                        // Strategy: Create NEW intermediate node with prefix tokens,
                        // keep original child as suffix (preserving its children/tenants)
                        let common_len = align_to_page(remaining.len(), page_size);
                        let intermediate_node = Self::split_child(
                            &current,
                            &child,
                            child_tokens,
                            page_key,
                            common_len,
                            page_size,
                        );

                        // Attach before publication: the node is unreachable, so
                        // the return is authoritative and the prefix is credited
                        // exactly once even against a concurrent same-tenant
                        // replay that raced the clone in `split_child`.
                        let newly_attached =
                            intermediate_node.touch_tenant(&tenant_id, ts, track_lfu);

                        // Replace entry with intermediate node; the input ends at it.
                        entry.insert(Arc::clone(&intermediate_node));

                        let new_tokens = if newly_attached { common_len } else { 0 };
                        InsertStep::Done(new_tokens, Some(intermediate_node))
                    } else {
                        // Partial match - need to split and add new branch at page boundary
                        // Strategy: Create NEW intermediate node with common prefix,
                        // keep original child as one suffix, create new node for other suffix
                        let intermediate_node = Self::split_child(
                            &current,
                            &child,
                            child_tokens,
                            page_key,
                            common_len,
                            page_size,
                        );

                        // Create new node for the remaining input suffix; the input ends at it.
                        let new_remaining = &remaining[common_len..];
                        let mut new_branch: Option<NodeRef> = None;
                        let new_branch_tokens = if new_remaining.len() >= page_size {
                            let new_node = Arc::new(Node::new(new_remaining.to_vec()));
                            let new_page_key = page_key_of(new_remaining, page_size);
                            new_node.set_parent(&intermediate_node, new_page_key);
                            new_node.touch_tenant(&tenant_id, ts, track_lfu);
                            intermediate_node
                                .children
                                .insert(new_page_key, Arc::clone(&new_node));
                            new_branch = Some(new_node);
                            new_remaining.len()
                        } else {
                            0
                        };

                        // Attach before publication (see the prefix-split arm).
                        let newly_attached =
                            intermediate_node.touch_tenant(&tenant_id, ts, track_lfu);

                        // Replace entry with intermediate node
                        entry.insert(intermediate_node);

                        let common_tokens = if newly_attached { common_len } else { 0 };
                        InsertStep::Done(new_branch_tokens + common_tokens, new_branch)
                    }
                }
            };

            match step {
                InsertStep::Done(added, end) => {
                    tokens_added += added;
                    ends_at = end;
                    break;
                }
                InsertStep::Continue {
                    next,
                    advance,
                    counted,
                } => {
                    tokens_added += counted;
                    remaining = &remaining[advance..];
                    current = next;
                    if remaining.len() < page_size {
                        // The sequence ends at the node just descended into.
                        ends_at = Some(Arc::clone(&current));
                    }
                }
            }
        }

        // The caller folds this into `tenant_token_count` (once, after any
        // matched-prefix re-attach in match_and_insert_with).
        (tokens_added, ends_at)
    }

    /// Split `child`, the edge of `current` under `page_key`, at the page-aligned
    /// `common_len`: the child keeps its suffix, a new intermediate node takes the
    /// prefix, the child's tenants and metadata (it represents the same prefix)
    /// and the child's place under `current`, and the child hangs under it.
    /// `child_tokens` is the caller's read guard on the child, consumed here so
    /// the prefix is copied before the write lock is taken.
    ///
    /// The truncation, the tenant map's clone and the re-parent happen in one
    /// `tokens` write section: lock-free walkers read the length and validate
    /// the parent pointer under a `tokens` read guard, so they observe the
    /// pre-split node or the post-split one — never a truncated text still
    /// reachable through the stale edge (which would silently shift their depth
    /// on self-similar content). Replayers likewise credit the live length under
    /// the read guard, so the clone inherits exactly the tenants credited for
    /// the pre-split span.
    ///
    /// Returns the intermediate unpublished: nothing reaches it until the caller
    /// replaces `current`'s entry with it, after attaching its tenant (and, for
    /// a diverging input, the new branch), so the attach's return is
    /// authoritative.
    fn split_child(
        current: &NodeRef,
        child: &NodeRef,
        child_tokens: parking_lot::RwLockReadGuard<'_, Vec<TokenId>>,
        page_key: TokenPageKey,
        common_len: usize,
        page_size: usize,
    ) -> NodeRef {
        let prefix_tokens: Vec<TokenId> = child_tokens[..common_len].to_vec();
        let suffix_page_key = page_key_of(&child_tokens[common_len..], page_size);
        drop(child_tokens);

        let mut child_tokens_write = child.tokens.write();
        let tenant_map = child.tenant_last_access_time.clone();
        let last_tenant = child.last_tenant.read().clone();
        let suffix_tokens: Vec<TokenId> = child_tokens_write[common_len..].to_vec();
        *child_tokens_write = suffix_tokens;

        let intermediate_node = Arc::new(Node {
            tokens: ParkingLotRwLock::new(prefix_tokens),
            children: new_children_map(),
            tenant_last_access_time: tenant_map,
            last_tenant: ParkingLotRwLock::new(last_tenant),
            parent: ParkingLotRwLock::new(Arc::downgrade(current)),
            page_key: ParkingLotRwLock::new(Some(page_key)),
            hit_count: AtomicU64::new(child.hit_count.load(Ordering::Relaxed)),
            creation_time: child.creation_time,
            priority: AtomicI32::new(child.priority.load(Ordering::Relaxed)),
            path_hash: AtomicU64::new(0),
            remote_aliases: ParkingLotMutex::new(VecDeque::new()),
        });

        // Populate the fresh private intermediate node's child link before
        // exposing it via `child.parent` so upward readers never see a
        // half-linked split.
        intermediate_node
            .children
            .insert(suffix_page_key, Arc::clone(child));
        child.set_parent(&intermediate_node, suffix_page_key);
        drop(child_tokens_write);

        intermediate_node
    }

    /// Find longest matching prefix with detailed counts.
    ///
    /// **Page-aligned**: Input is aligned to PAGE_SIZE boundary before lookup.
    /// Sequences shorter than PAGE_SIZE return 0 matched tokens.
    pub fn match_prefix_with_counts(&self, tokens: &[TokenId]) -> PrefixMatchResult {
        let page_size = self.page_size;
        let input_token_count = tokens.len();

        // Align to page boundary (truncate to nearest page)
        let aligned_len = align_to_page(tokens.len(), page_size);
        if aligned_len == 0 {
            // Sequence too short for cache lookup (matches SGLang behavior)
            return PrefixMatchResult {
                tenant: self
                    .root
                    .get_any_tenant()
                    .unwrap_or_else(|| intern_tenant("empty")),
                matched_token_count: 0,
                input_token_count,
                matched_tenants: Vec::new(),
            };
        }
        let tokens = &tokens[..aligned_len];

        let mut matched_tokens = 0;
        let mut last_tenant: Option<TenantId> = None;
        let mut last_match_node: Option<NodeRef> = None;
        let mut remaining = tokens;
        let mut current = Arc::clone(&self.root);

        // Compute once: only track hit counts for LFU policy
        let track_lfu = self.eviction_policy == EvictionPolicy::Lfu;

        enum MatchStep {
            Done,
            Retry,
            Continue {
                next: NodeRef,
                advance: usize,
                tenant: Option<TenantId>,
            },
            PartialMatch {
                matched: usize,
                tenant: Option<TenantId>,
                node: NodeRef,
            },
        }

        while remaining.len() >= page_size {
            // Use first PAGE_SIZE tokens as key for children lookup
            let page_key = page_key_of(remaining, page_size);

            let step = match current.children.get(&page_key) {
                None => MatchStep::Done,
                Some(child_ref) => 'probe: {
                    let child = Arc::clone(child_ref.value());
                    drop(child_ref);

                    let child_tokens = child.tokens.read();
                    // Stale-edge check: a split re-parents the child inside
                    // the same `tokens` write section that truncates it, so a
                    // parent no longer equal to `current` means this text may
                    // start deeper than this edge (on self-similar content the
                    // suffix would still compare equal and silently shift the
                    // walk). Re-probe the edge until the split publishes.
                    if !std::ptr::eq(child.parent.read().as_ptr(), Arc::as_ptr(&current)) {
                        drop(child_tokens);
                        std::hint::spin_loop();
                        break 'probe MatchStep::Retry;
                    }

                    // The matched prefix, in whole pages
                    let match_len = common_page_prefix(remaining, &child_tokens, page_size);

                    if match_len == 0 {
                        MatchStep::Done
                    } else {
                        let tenant = child.get_any_tenant();

                        // If node has no tenants (all evicted), stop matching here
                        // This ensures we only route to workers that still have the prefix cached
                        if tenant.is_none() {
                            MatchStep::Done
                        } else {
                            // Update timestamp on match to keep LRU in sync with backend
                            // SGLang does: child.last_access_time = access_time
                            if let Some(ref t) = tenant {
                                child.touch_tenant(t, next_timestamp(), track_lfu);
                            }

                            if match_len < child_tokens.len() {
                                // Partial match within node (at page boundary)
                                drop(child_tokens);
                                MatchStep::PartialMatch {
                                    matched: match_len,
                                    tenant,
                                    node: child,
                                }
                            } else {
                                // Full match - continue
                                drop(child_tokens);
                                MatchStep::Continue {
                                    next: child,
                                    advance: match_len,
                                    tenant,
                                }
                            }
                        }
                    }
                }
            };

            match step {
                MatchStep::Done => break,
                MatchStep::Retry => continue,
                MatchStep::PartialMatch {
                    matched,
                    tenant,
                    node,
                } => {
                    matched_tokens += matched;
                    if let Some(t) = tenant {
                        last_tenant = Some(t);
                        last_match_node = Some(node);
                    }
                    break;
                }
                MatchStep::Continue {
                    next,
                    advance,
                    tenant,
                } => {
                    matched_tokens += advance;
                    if let Some(t) = tenant {
                        last_tenant = Some(t);
                        last_match_node = Some(Arc::clone(&next));
                    }
                    remaining = &remaining[advance..];
                    current = next;
                }
            }
        }

        PrefixMatchResult {
            tenant: last_tenant.unwrap_or_else(|| intern_tenant("empty")),
            matched_token_count: matched_tokens,
            input_token_count,
            matched_tenants: last_match_node
                .map(|node| node.matched_tenants())
                .unwrap_or_default(),
        }
    }

    /// Combined match + insert for a known `tenant` in a single descent.
    ///
    /// Thin wrapper over [`Self::match_and_insert_with`] for callers that already
    /// know the tenant to insert for before matching (e.g. the imbalanced
    /// min-load path, which routes by worker load, not cache affinity). Returns
    /// the match result for any cache bookkeeping the caller needs.
    pub fn match_and_insert(&self, tokens: &[TokenId], tenant: &str) -> PrefixMatchResult {
        self.match_and_insert_with(tokens, move |_| Some(tenant))
    }

    /// Match in a single descent, then insert for a tenant chosen from the match
    /// result — still one top-to-bottom traversal of the prefix.
    ///
    /// The inserting tenant is derived from the match outcome (route to the matched
    /// worker on a hit, else the least-loaded worker), so it is not known until the
    /// match completes. `select` is invoked once with the [`PrefixMatchResult`];
    /// `Some(tenant)` inserts `tokens` for it, `None` skips the insert.
    ///
    /// Equivalent to match-then-[`Self::insert_tokens`] single-threaded. Under
    /// concurrent node splits, `tenant_token_count` and routing stay exact (per-node
    /// advances are frozen at match time); only per-node access timestamps are
    /// approximate — a concurrently-split intermediate may miss a bump and evict
    /// slightly early.
    #[inline]
    pub fn match_and_insert_with<'t, F>(&self, tokens: &[TokenId], select: F) -> PrefixMatchResult
    where
        F: FnOnce(&PrefixMatchResult) -> Option<&'t str>,
    {
        // `select` runs exactly once; the Option carries the FnOnce through
        // the FnMut interface of the non-generic walk below.
        let mut select = Some(select);
        self.match_and_insert_dyn(tokens, None, None, &mut |result| {
            select.take().and_then(|select| select(result))
        })
    }

    /// [`Self::match_and_insert_with`], and, with `path_hash` given, the node
    /// the inserted path ends at remembers it (see [`Self::insert_tokens_with_hash`]);
    /// `None` is the plain fused walk, so one call site serves a caller that
    /// hashes only while something will ask by hash.
    #[inline]
    pub fn match_and_insert_with_hash<'t, F>(
        &self,
        tokens: &[TokenId],
        path_hash: Option<u64>,
        select: F,
    ) -> PrefixMatchResult
    where
        F: FnOnce(&PrefixMatchResult) -> Option<&'t str>,
    {
        let mut select = Some(select);
        self.match_and_insert_dyn(tokens, path_hash, None, &mut |result| {
            select.take().and_then(|select| select(result))
        })
    }

    /// [`Self::match_and_insert_with_hash`], probing candidate URLs directly
    /// via `visit_candidates` until `MATCHED_TENANTS_CAP` eligible holders are
    /// found, and walking back up to the deepest matched ancestor holding an
    /// eligible candidate when a deeper suffix only holds ineligible tenants
    /// (for example cross-role holders in a PD deployment).
    #[inline]
    pub fn match_and_insert_with_hash_for_candidates<'t, V, F>(
        &self,
        tokens: &[TokenId],
        path_hash: Option<u64>,
        mut visit_candidates: V,
        select: F,
    ) -> PrefixMatchResult
    where
        V: FnMut(&mut dyn FnMut(&str) -> bool),
        F: FnOnce(&PrefixMatchResult) -> Option<&'t str>,
    {
        let mut select = Some(select);
        self.match_and_insert_dyn(
            tokens,
            path_hash,
            Some(&mut visit_candidates),
            &mut |result| select.take().and_then(|select| select(result)),
        )
    }

    /// The whole fused descent, behind one indirect call. It is deliberately
    /// not generic over the closure: a generic walk is monomorphized into
    /// every calling crate and compiled at that crate's optimization level,
    /// whereas this body is compiled once, here, at this crate's.
    fn match_and_insert_dyn<'t>(
        &self,
        tokens: &[TokenId],
        path_hash: Option<u64>,
        visit_candidates: Option<&mut CandidateVisitor<'_>>,
        select: &mut dyn FnMut(&PrefixMatchResult) -> Option<&'t str>,
    ) -> PrefixMatchResult {
        let page_size = self.page_size;
        let input_token_count = tokens.len();

        let aligned_len = align_to_page(tokens.len(), page_size);
        if aligned_len == 0 {
            // Too short to cache: `insert_tokens` is a no-op regardless of the
            // selected tenant, so just resolve + return the match result. We
            // still invoke `select` so the caller's routing side effects (if
            // any) run, matching a separate match-then-(skipped)-insert.
            let result = PrefixMatchResult {
                tenant: self
                    .root
                    .get_any_tenant()
                    .unwrap_or_else(|| intern_tenant("empty")),
                matched_token_count: 0,
                input_token_count,
                matched_tenants: Vec::new(),
            };
            let _ = select(&result);
            return result;
        }
        let tokens = &tokens[..aligned_len];

        let track_lfu = self.eviction_policy == EvictionPolicy::Lfu;
        // One LRU stamp per request. Every node this request touches gets the
        // same value, which orders it after every earlier request and before
        // every later one, the only property eviction needs. That is one
        // contended atomic per request instead of one per node on the match
        // and another per node on the insert replay.
        let ts = next_timestamp();

        // ---- Phase 1: MATCH descent (mirrors match_prefix_with_counts) ----
        // Additionally record every traversed edge so insert can replay its
        // per-node work without re-walking, and capture the fall-off node +
        // remaining slice for the splice.
        let mut matched_tokens = 0usize;
        let mut remaining = tokens;
        // Every full-match node we descended through, in order, with the tenant
        // the match stamped on it (`None` once the match is frozen) and the page
        // key its edge was descended by, so the replay can confirm an edge still
        // exists before it attaches a tenant under it. Each node is cloned once,
        // into `path`; `current` indexes it (`None` = root). One list, so one
        // allocation a request.
        struct Step {
            node: NodeRef,
            stamped: Option<TenantId>,
            key: TokenPageKey,
            cumulative_tokens: usize,
        }
        let mut path: Vec<Step> = Vec::with_capacity(16);
        let mut current: Option<usize> = None;
        // Where the match resolved: the deepest full-match node that had a
        // tenant (an index into `path`), or the partial-match node.
        let mut last_full: Option<usize> = None;
        let mut partial: Option<(NodeRef, TenantId)> = None;
        // Once match would stop (all-evicted node / partial), freeze the match
        // result but keep descending for insert (insert's reach is a superset).
        let mut match_frozen = false;

        enum MatchStep {
            Stop,
            Retry,
            Continue {
                next: NodeRef,
                advance: usize,
                tenant: Option<TenantId>,
            },
        }

        while remaining.len() >= page_size {
            let page_key = page_key_of(remaining, page_size);
            let current_node = match current {
                Some(i) => &path[i].node,
                None => &self.root,
            };

            let step = match current_node.children.get(&page_key) {
                None => MatchStep::Stop,
                Some(child_ref) => 'probe: {
                    let child = Arc::clone(child_ref.value());
                    drop(child_ref);

                    let child_tokens = child.tokens.read();
                    // Stale-edge check (see `match_prefix_with_counts`).
                    if !std::ptr::eq(child.parent.read().as_ptr(), Arc::as_ptr(current_node)) {
                        drop(child_tokens);
                        std::hint::spin_loop();
                        break 'probe MatchStep::Retry;
                    }
                    let match_len = common_page_prefix(remaining, &child_tokens, page_size);

                    if match_len == 0 {
                        drop(child_tokens);
                        MatchStep::Stop
                    } else if match_len < child_tokens.len() {
                        // Partial match within the node: match stops here.
                        drop(child_tokens);
                        if !match_frozen {
                            if let Some(t) = child.touch_any_tenant(ts, track_lfu) {
                                matched_tokens += match_len;
                                partial = Some((child, t));
                            }
                            // (If the node is all-evicted, match records nothing
                            // and simply stops — same as match_prefix_with_counts.)
                            match_frozen = true;
                        }
                        // Insert also stops descending here (it will split this
                        // node). Do NOT push to `path`; the splice handles it.
                        MatchStep::Stop
                    } else {
                        // Full match: match continues (if not frozen) and insert
                        // continues regardless.
                        drop(child_tokens);
                        let mut tenant = None;
                        if !match_frozen {
                            match child.touch_any_tenant(ts, track_lfu) {
                                None => {
                                    // All-evicted: match stops, insert continues.
                                    match_frozen = true;
                                }
                                Some(t) => {
                                    matched_tokens += match_len;
                                    tenant = Some(t);
                                }
                            }
                        }
                        MatchStep::Continue {
                            next: child,
                            advance: match_len,
                            tenant,
                        }
                    }
                }
            };

            match step {
                MatchStep::Stop => break,
                MatchStep::Retry => continue,
                MatchStep::Continue {
                    next,
                    advance,
                    tenant,
                } => {
                    if tenant.is_some() {
                        last_full = Some(path.len());
                    }
                    path.push(Step {
                        node: next,
                        stamped: tenant,
                        key: page_key,
                        cumulative_tokens: matched_tokens,
                    });
                    remaining = &remaining[advance..];
                    current = Some(path.len() - 1);
                }
            }
        }

        // ---- Decide the insert tenant from the match result ----
        let (tenant, matched_tokens, matched_tenants) = if let Some(visit) = visit_candidates {
            // Probe from the deepest matched node upward until finding the
            // deepest node holding at least one eligible candidate, so a
            // deeper cross-role suffix never hides a shorter eligible hit.
            let mut resolved: Option<(TenantId, usize, Vec<TenantId>)> = None;
            if let Some((node, _)) = &partial {
                let tenants = node.matched_tenants_for_candidates(visit);
                if !tenants.is_empty() {
                    resolved = Some((Arc::clone(&tenants[0]), matched_tokens, tenants));
                }
            }
            if resolved.is_none() {
                if let Some(deepest) = last_full {
                    for step in path[..=deepest].iter().rev() {
                        let tenants = step.node.matched_tenants_for_candidates(visit);
                        if !tenants.is_empty() {
                            resolved =
                                Some((Arc::clone(&tenants[0]), step.cumulative_tokens, tenants));
                            break;
                        }
                    }
                }
            }
            resolved.unwrap_or_else(|| (intern_tenant("empty"), 0, Vec::new()))
        } else {
            match (&partial, last_full) {
                (Some((node, t)), _) => (Arc::clone(t), matched_tokens, node.matched_tenants()),
                (None, Some(i)) => (
                    path[i]
                        .stamped
                        .as_ref()
                        .map_or_else(|| intern_tenant("empty"), Arc::clone),
                    matched_tokens,
                    path[i].node.matched_tenants(),
                ),
                (None, None) => (intern_tenant("empty"), matched_tokens, Vec::new()),
            }
        };
        let result = PrefixMatchResult {
            tenant,
            matched_token_count: matched_tokens,
            input_token_count,
            matched_tenants,
        };
        let Some(tenant) = select(&result) else {
            // No insert (router selected no worker).
            return result;
        };
        // Intern through the shared pool so the stored Arc dedups with every
        // other call (matches insert_tokens' interning).
        let tenant_id = intern_tenant(tenant);

        // ---- Phase 2: INSERT replay for `tenant_id` (no second walk) ----
        // The root bookkeeping of insert_tokens: ensure-present, read first.
        ensure_tenant_row(&self.root.tenant_last_access_time, &tenant_id);
        ensure_tenant_row(&self.tenant_token_count, &tenant_id);

        let mut tokens_added = 0usize;

        // Replay insert's per-node work on every edge the match descended:
        // `insert_tokens` touches the inserting tenant on each full-match node
        // and counts its tokens.
        //
        // Nothing held the path while `select` ran. An eviction that emptied
        // a path node meanwhile has detached it from its parent, and a tenant
        // attached to a detached node is credited tokens no eviction can find
        // again. So each attach below is made under the parent's child entry
        // (its shard read guard), after confirming the entry still names the
        // node: the detach takes the same shard's write lock and removes the
        // node only while it is still empty (see
        // `cleanup_empty_ancestors_with_parent`), so the two serialize. A
        // detach that came first shows here as a lost edge; an attach that
        // came first leaves a node the detach keeps.
        let mut lost_edge = false;
        for (i, step) in path.iter().enumerate() {
            let (node, matched) = (&step.node, &step.stamped);
            // The match stamped this very tenant on this node a moment ago (the
            // common hit: the request routes to the worker it matched). While
            // it is still attached there is nothing to re-stamp or credit: the
            // stamp already is this request's `ts` and `touch_any_tenant` did
            // the `last_tenant` refresh, so only the LFU hit that the replay's
            // `touch_tenant` would have counted is still owed. A read-locked
            // lookup confirms the attachment; if an eviction took the tenant
            // off this node in between, fall through so the replay re-attaches
            // and credits it exactly as the two-pass version did. An eviction
            // that lands after this check is indistinguishable from one that
            // lands right after the request returns.
            if matched.as_ref().is_some_and(|t| Arc::ptr_eq(t, &tenant_id))
                && node
                    .tenant_last_access_time
                    .contains_key(tenant_id.as_ref())
            {
                if track_lfu {
                    node.hit_count.fetch_add(1, Ordering::Relaxed);
                }
                continue;
            }
            let parent = if i == 0 {
                &self.root
            } else {
                &path[i - 1].node
            };
            let edge = parent.children.get(&step.key);
            if !edge
                .as_ref()
                .is_some_and(|edge| Arc::ptr_eq(edge.value(), node))
            {
                lost_edge = true;
                break;
            }
            // Credit the live length under the `tokens` read guard: a
            // concurrent split truncates the node and clones its tenant map in
            // one `tokens` write section, so this ordering decides both what
            // the tenant now owns and whether the clone inherits it. The
            // match-time length would over-credit a node truncated since.
            // Count only newly-attached edges (atomic via touch_tenant).
            let node_tokens = node.tokens.read();
            if node.touch_tenant(&tenant_id, ts, track_lfu) {
                tokens_added += node_tokens.len();
            }
            drop(node_tokens);
            drop(edge);
        }

        if lost_edge {
            // A path node left the tree between the match and the replay. The
            // nodes credited above are attached and live; descend again from
            // the root for the whole aligned sequence. `insert_from` credits
            // only the edges it newly attaches, so nothing is counted twice,
            // and it splices the suffix under live nodes, so the prompt is
            // cached. One extra descent, in the rare case.
            let (added, ends_at) = Self::insert_from(
                Arc::clone(&self.root),
                tokens,
                Arc::clone(&tenant_id),
                ts,
                track_lfu,
                page_size,
            );
            tokens_added += added;
            if let Some(end) = ends_at {
                self.record_hash(&end, path_hash);
            }
        } else if remaining.len() >= page_size {
            // Splice only the unmatched suffix at the fall-off node
            // (`current`), reusing insert_tokens' exact descent loop. It
            // re-probes `current`'s children for `remaining` (a single
            // child-map op, not a re-walk of the matched prefix) and handles
            // the vacant / split / — and, under a concurrent split race,
            // full-match-continue — cases identically to a standalone
            // `insert_tokens`. The matched prefix above `current` was already
            // re-attached by the loop above and is never re-walked.
            let fall_off = match current {
                Some(i) => Arc::clone(&path[i].node),
                None => Arc::clone(&self.root),
            };
            let (added, ends_at) = Self::insert_from(
                fall_off,
                remaining,
                Arc::clone(&tenant_id),
                ts,
                track_lfu,
                page_size,
            );
            tokens_added += added;
            if let Some(end) = ends_at {
                self.record_hash(&end, path_hash);
            }
        } else {
            // The whole aligned sequence was matched: it ends at the deepest
            // node of the path (the replay above attached the tenant there).
            let end = match current {
                Some(i) => &path[i].node,
                None => &self.root,
            };
            self.record_hash(end, path_hash);
        }

        self.add_tenant_tokens(tenant_id, tokens_added);

        result
    }

    /// Legacy prefix_match API returning (matched_tokens, tenant_string).
    pub fn prefix_match_legacy(&self, tokens: &[TokenId]) -> (Vec<TokenId>, String) {
        let result = self.match_prefix_with_counts(tokens);
        let matched: Vec<TokenId> = tokens[..result.matched_token_count].to_vec();
        (matched, result.tenant.to_string())
    }

    /// Get token counts per tenant.
    pub fn get_tenant_token_counts(&self) -> HashMap<String, usize> {
        self.tenant_token_count
            .iter()
            .map(|entry| (entry.key().to_string(), *entry.value()))
            .collect()
    }

    /// Compute eviction priority for a node based on the configured policy.
    /// Returns (primary_key, tiebreaker) where lower values are evicted first.
    ///
    /// Uses wrapping arithmetic for u64→i64 conversion. This preserves relative ordering
    /// for values within i64::MAX of each other, which is sufficient since our timestamps
    /// are monotonic counters starting from 0.
    fn compute_eviction_priority(&self, node: &Node, last_access_time: u64) -> (i64, u64) {
        match self.eviction_policy {
            EvictionPolicy::Lru => {
                // Lower last_access_time = older = evict first
                // Wrapping cast preserves ordering for nearby values
                (last_access_time as i64, 0)
            }
            EvictionPolicy::Lfu => {
                // Lower hit_count = less used = evict first, tiebreak by last_access_time
                let hit_count = node.hit_count.load(Ordering::Relaxed);
                (hit_count as i64, last_access_time)
            }
            EvictionPolicy::Fifo => {
                // Lower creation_time = older = evict first
                (node.creation_time as i64, 0)
            }
            EvictionPolicy::Mru => {
                // Higher last_access_time = newer = evict first (negate for min-heap)
                // wrapping_neg handles i64::MIN correctly (wraps to itself)
                ((last_access_time as i64).wrapping_neg(), 0)
            }
            EvictionPolicy::Filo => {
                // Higher creation_time = newer = evict first (negate for min-heap)
                ((node.creation_time as i64).wrapping_neg(), 0)
            }
            EvictionPolicy::Priority => {
                // Lower priority = less important = evict first, tiebreak by last_access_time
                let priority = node.priority.load(Ordering::Relaxed);
                (priority as i64, last_access_time)
            }
        }
    }

    /// Evict entries for a tenant to reduce to max_tokens.
    /// Uses leaf-first eviction with the configured policy (matching SGLang's behavior).
    pub fn evict_tenant(&self, tenant: &TenantId, max_tokens: usize) {
        use std::{cmp::Reverse, collections::BinaryHeap};

        let current_count = self
            .tenant_token_count
            .get(tenant.as_ref())
            .map(|v| *v)
            .unwrap_or(0);

        if current_count <= max_tokens {
            return;
        }

        let to_evict = current_count - max_tokens;
        let mut evicted = 0;

        let mut leaves: Vec<(NodeRef, u64)> = Vec::new();
        self.collect_tenant_leaves(&self.root, tenant, &mut leaves);

        // Min-heap by eviction priority (policy-dependent)
        let mut heap: BinaryHeap<Reverse<((i64, u64), usize)>> = BinaryHeap::new();

        // Pre-allocate for initial leaves. Additional capacity for leaf promotions
        // (when a parent becomes a leaf after child eviction) will be handled by
        // Vec's amortized growth strategy.
        let mut leaf_data: Vec<NodeRef> = Vec::with_capacity(leaves.len());

        for (node, ts) in leaves.drain(..) {
            let priority = self.compute_eviction_priority(&node, ts);
            let idx = leaf_data.len();
            leaf_data.push(node);
            heap.push(Reverse((priority, idx)));
        }

        while evicted < to_evict {
            let Some(Reverse((_, idx))) = heap.pop() else {
                break;
            };

            let node = &leaf_data[idx];
            let (node_tokens, parent_became_leaf) = self.remove_tenant_and_cleanup(node, tenant);
            if node_tokens > 0 {
                evicted += node_tokens;

                // Incremental leaf promotion (matching SGLang's approach)
                if let Some((parent_node, parent_ts)) = parent_became_leaf {
                    let priority = self.compute_eviction_priority(&parent_node, parent_ts);
                    let new_idx = leaf_data.len();
                    leaf_data.push(parent_node);
                    heap.push(Reverse((priority, new_idx)));
                }
            }
        }

        self.sub_tenant_tokens(tenant, evicted);
        drop(heap);
        drop(leaf_data);
        self.retain_live_remote_hashes();

        debug!(
            tenant = %tenant.as_ref(),
            evicted = evicted,
            remaining = current_count.saturating_sub(evicted),
            policy = ?self.eviction_policy,
            "Evicted tokens from tenant (leaf-first)"
        );
    }

    /// Collect tenant-specific leaves (nodes where tenant exists but no children have tenant).
    fn collect_tenant_leaves(
        &self,
        node: &NodeRef,
        tenant_id: &TenantId,
        result: &mut Vec<(NodeRef, u64)>,
    ) {
        // A stack, not recursion, as in `collect_tenant_nodes_pruned`. A node
        // leaves it ahead of its children, and its children last first, so the
        // run this walk adds, reversed at the end, is the order of a walk of
        // the children first in map order: the heap of an eviction breaks ties
        // by that order.
        let start = result.len();
        let mut stack = vec![Arc::clone(node)];
        while let Some(node) = stack.pop() {
            let mut any_child_has_tenant = false;
            for child in &node.children {
                let child = child.value();
                if child
                    .tenant_last_access_time
                    .contains_key(tenant_id.as_ref())
                {
                    any_child_has_tenant = true;
                }
                stack.push(Arc::clone(child));
            }
            if any_child_has_tenant || Arc::ptr_eq(&node, &self.root) {
                continue;
            }
            let stamp = node
                .tenant_last_access_time
                .get(tenant_id.as_ref())
                .map(|ts| *ts);
            if let Some(ts) = stamp {
                result.push((node, ts));
            }
        }
        result[start..].reverse();
    }

    #[expect(
        clippy::unused_self,
        reason = "method logically belongs to the tree instance; keeps API consistent with collect_tenant_leaves"
    )]
    fn is_tenant_leaf(&self, node: &NodeRef, tenant_id: &TenantId) -> bool {
        if !node
            .tenant_last_access_time
            .contains_key(tenant_id.as_ref())
        {
            return false;
        }
        for child_entry in &node.children {
            if child_entry
                .value()
                .tenant_last_access_time
                .contains_key(tenant_id.as_ref())
            {
                return false;
            }
        }
        true
    }

    /// Remove tenant from node and clean up empty ancestors.
    /// Returns (tokens_removed, Option<(parent_node, ts)> if parent became a leaf).
    fn remove_tenant_and_cleanup(
        &self,
        node: &NodeRef,
        tenant_id: &TenantId,
    ) -> (usize, Option<(NodeRef, u64)>) {
        // The ownership leaves and the length is read under one `tokens` read
        // guard, as a replay credits it: a concurrent split truncates the node
        // and clones its tenant map in one `tokens` write section, so it hands
        // the tenant's prefix to the new node with its count, or it runs behind
        // both steps. Read apart, a split between the two debited the truncated
        // length alone: the prefix stayed counted with no node behind it.
        let tokens = node.tokens.read();
        if node
            .tenant_last_access_time
            .remove(tenant_id.as_ref())
            .is_none()
        {
            return (0, None);
        }

        let node_tokens = tokens.len();
        // The guard ends ahead of the clean-up, which takes the parent's
        // entry: a splitting insert holds that entry while it waits to write
        // these tokens.
        drop(tokens);
        let parent_leaf_info = self.cleanup_empty_ancestors_with_parent(node, tenant_id);

        (node_tokens, parent_leaf_info)
    }

    /// Remove empty nodes walking up via parent pointers.
    /// Returns Some((parent_node, ts)) if a parent became a tenant-leaf.
    fn cleanup_empty_ancestors_with_parent(
        &self,
        node: &NodeRef,
        tenant_id: &TenantId,
    ) -> Option<(NodeRef, u64)> {
        let mut current = Arc::clone(node);
        let mut parent_leaf_info: Option<(NodeRef, u64)> = None;

        loop {
            if !current.is_empty() {
                if parent_leaf_info.is_none() && self.is_tenant_leaf(&current, tenant_id) {
                    if let Some(ts) = current.tenant_last_access_time.get(tenant_id.as_ref()) {
                        parent_leaf_info = Some((Arc::clone(&current), *ts));
                    }
                }
                break;
            }

            let parent_weak = current.parent.read();
            let Some(parent) = parent_weak.upgrade() else {
                break;
            };
            drop(parent_weak);

            let page_key_guard = current.page_key.read();
            let Some(page_key) = *page_key_guard else {
                break;
            };
            drop(page_key_guard);

            // Detach only if the parent still holds this exact node under the key,
            // and only while the node is still empty. The children map is concurrent
            // and this walk runs during eviction, so a store can install a different
            // node under the same page key after the emptiness check above, and the
            // fused walk's insert replay can attach a tenant to this very node under
            // this entry's shard read guard (it confirms the edge first, see
            // `match_and_insert_dyn`). Removing the key unconditionally would drop
            // that live replacement, or a node whose tenant was just credited for
            // it, with every descendant it owns: the index silently shrinks or the
            // credit leaks. `remove_if` evaluates the predicate under the shard
            // lock, so the checks and the removal cannot be split.
            let detached = parent
                .children
                .remove_if(&page_key, |_, child| {
                    Arc::ptr_eq(child, &current) && child.is_empty()
                })
                .is_some();
            if detached {
                // The node left the tree: its path hash's entry goes with it.
                self.forget_hash(&current);
            }

            if parent_leaf_info.is_none() && self.is_tenant_leaf(&parent, tenant_id) {
                if let Some(ts) = parent.tenant_last_access_time.get(tenant_id.as_ref()) {
                    parent_leaf_info = Some((Arc::clone(&parent), *ts));
                }
            }

            current = parent;
        }

        parent_leaf_info
    }

    /// Get the token count for a specific tenant.
    pub fn tenant_token_size(&self, tenant: &TenantId) -> usize {
        // Use borrowed lookup to avoid Arc hash overhead
        self.tenant_token_count
            .get(tenant.as_ref())
            .map(|v| *v)
            .unwrap_or(0)
    }

    /// Tree-wide token total (sum of per-tenant counts).
    pub fn total_token_size(&self) -> usize {
        self.total_token_count.load(Ordering::Relaxed)
    }

    /// Fold `tokens` into a tenant's count and the tree-wide total.
    fn add_tenant_tokens(&self, tenant_id: TenantId, tokens: usize) {
        if tokens == 0 {
            return;
        }
        self.tenant_token_count
            .entry(tenant_id)
            .and_modify(|c| *c += tokens)
            .or_insert(tokens);
        self.total_token_count.fetch_add(tokens, Ordering::Relaxed);
    }

    /// Subtract evicted `tokens` from a tenant's count and the tree-wide
    /// total, clamped to the tenant's current count so the two stay in sync.
    fn sub_tenant_tokens(&self, tenant: &TenantId, tokens: usize) {
        if tokens == 0 {
            return;
        }
        if let Some(mut count) = self.tenant_token_count.get_mut(tenant.as_ref()) {
            let removed = tokens.min(*count);
            *count -= removed;
            self.total_token_count.fetch_sub(removed, Ordering::Relaxed);
        }
    }

    /// Clear the tree to empty state. Not synchronized with concurrent
    /// mutation: callers must quiesce writers first.
    pub fn clear(&self) {
        self.clear_inner(|| {});
    }

    /// Clear helper accepting an optional test checkpoint between clearing
    /// `root.children` and clearing `root.tenant_last_access_time`.
    fn clear_inner(&self, between_children_and_tenants: impl FnOnce()) {
        self.root.children.clear();
        between_children_and_tenants();
        self.root.tenant_last_access_time.clear();
        self.tenant_token_count.clear();
        self.total_token_count.store(0, Ordering::Relaxed);
        self.hashed.clear();
        self.remote_hashed.clear();
        // Advance after clearing root so iterators created concurrently never
        // observe pre-clear entries as valid after clear() returns.
        self.clear_epoch.fetch_add(1, Ordering::Release);
    }

    /// Remove a tenant from every node (including the root), detach nodes
    /// the removal emptied, and drop the tenant's token-count entry once it
    /// reads zero. Size-based eviction never fires for a tenant whose count
    /// no longer grows, so removed workers must be purged eagerly.
    ///
    /// Inserts for the tenant may run beside the purge, so its count is
    /// debited by what each removal took out, as eviction debits, and is
    /// never dropped whole. An insert counts behind the nodes it attached,
    /// and a split hands the tenant's prefix to a new node: a count dropped
    /// whole left such a node standing uncounted, so the total read short
    /// by it and the tenant's next purge returned at a count of zero. A
    /// node a split makes between a walk and its child's removal names the
    /// tenant, counted, behind that walk: while the count reads above zero
    /// the purge walks the whole tree again, `PURGE_PASSES` passes at most,
    /// until a walk finds no node. What the last walk leaves stays
    /// the tenant's, counted, until its next purge. What can still drift is
    /// a count with no node behind it: a node attached ahead of the walk
    /// whose insert counts behind the debit. Such a count stays with the
    /// tenant's entry.
    pub fn remove_tenant_all(&self, tenant_id: &TenantId) {
        let expected_tokens = self.tenant_token_size(tenant_id);
        self.root.tenant_last_access_time.remove(tenant_id.as_ref());
        if expected_tokens == 0 {
            self.drop_count_at_zero(tenant_id);
            return;
        }

        let mut nodes: Vec<NodeRef> = Vec::new();
        Self::collect_tenant_nodes_pruned(&self.root, tenant_id, &mut nodes);

        // Inserts and leaf-first eviction keep tenant ownership prefix-closed,
        // so the pruned walk normally sees exactly the maintained token count.
        // Fall back to a complete walk if imported or concurrently-mutated
        // state violates that invariant.
        let collected_tokens: usize = nodes.iter().map(|node| node.tokens.read().len()).sum();
        if collected_tokens != expected_tokens {
            nodes.clear();
            self.collect_tenant_nodes(&self.root, tenant_id, &mut nodes);
        }
        let mut passes = 1;
        loop {
            let mut removed = 0;
            for node in &nodes {
                removed += self.remove_tenant_and_cleanup(node, tenant_id).0;
            }
            self.sub_tenant_tokens(tenant_id, removed);
            // Another tenant's insert that split a node between the walk and
            // that node's removal left the tenant's prefix on a node the walk
            // never saw, under ancestors this pass cleared: the count still
            // holds it, and only the complete walk reaches it.
            if passes == Self::PURGE_PASSES || self.tenant_token_size(tenant_id) == 0 {
                break;
            }
            passes += 1;
            nodes.clear();
            self.collect_tenant_nodes(&self.root, tenant_id, &mut nodes);
            if nodes.is_empty() {
                break;
            }
        }
        self.drop_count_at_zero(tenant_id);
        drop(nodes);
        self.retain_live_remote_hashes();
    }

    /// The passes one purge makes at most: its first, and one more for each
    /// pass that ends with the tenant's count above zero. The first pass
    /// walks the tree twice where its pruned walk and the count disagree.
    const PURGE_PASSES: usize = 3;

    /// Drops a tenant's count entry where it reads zero, and only there: an
    /// insert may have counted since the entry was last read.
    fn drop_count_at_zero(&self, tenant_id: &TenantId) {
        self.tenant_token_count
            .remove_if(tenant_id.as_ref(), |_, count| *count == 0);
    }

    /// Fast tenant walk for the common prefix-closed ownership shape. If a
    /// child does not contain the tenant, none of its descendants can contain
    /// it either, so the entire unrelated subtree can be skipped.
    fn collect_tenant_nodes_pruned(
        node: &NodeRef,
        tenant_id: &TenantId,
        result: &mut Vec<NodeRef>,
    ) {
        // A stack, not recursion: a path is as deep as the sequences inserted
        // along it nest, and a frame per level would overflow the thread.
        let mut stack = vec![Arc::clone(node)];
        while let Some(node) = stack.pop() {
            for child in &node.children {
                let child = child.value();
                if !child
                    .tenant_last_access_time
                    .contains_key(tenant_id.as_ref())
                {
                    continue;
                }
                result.push(Arc::clone(child));
                stack.push(Arc::clone(child));
            }
        }
    }

    /// Collect every node owning `tenant_id`. The root is excluded (never
    /// detached); the caller drops its entry directly.
    fn collect_tenant_nodes(
        &self,
        node: &NodeRef,
        tenant_id: &TenantId,
        result: &mut Vec<NodeRef>,
    ) {
        // A stack, not recursion, as in `collect_tenant_nodes_pruned`.
        let mut stack = vec![Arc::clone(node)];
        while let Some(node) = stack.pop() {
            if !Arc::ptr_eq(&node, &self.root)
                && node
                    .tenant_last_access_time
                    .contains_key(tenant_id.as_ref())
            {
                result.push(Arc::clone(&node));
            }
            for child in &node.children {
                stack.push(Arc::clone(child.value()));
            }
        }
    }

    /// Evict cache entries until the tree-wide token total is at or under
    /// `max_size`. Matches the StringTree API.
    ///
    /// The budget is shared across all tenants of this tree: eviction triggers
    /// on the tree-wide total (no single tenant has to exceed anything) and
    /// removes leaves in policy order across tenants — least recently used
    /// first under LRU — using the same leaf-first machinery as
    /// [`Self::evict_tenant`].
    pub fn evict_tenant_by_size(&self, max_size: usize) {
        use std::{cmp::Reverse, collections::BinaryHeap};

        let initial_total = self.total_token_size();
        if initial_total <= max_size {
            return;
        }

        let mut leaves: Vec<(NodeRef, TenantId, u64)> = Vec::new();
        self.collect_all_tenant_leaves(&self.root, &mut leaves);

        // Min-heap by eviction priority (policy-dependent), across all tenants
        let mut heap: BinaryHeap<Reverse<((i64, u64), usize)>> = BinaryHeap::new();
        let mut leaf_data: Vec<(NodeRef, TenantId)> = Vec::with_capacity(leaves.len());

        for (node, tenant, ts) in leaves.drain(..) {
            let priority = self.compute_eviction_priority(&node, ts);
            let idx = leaf_data.len();
            leaf_data.push((node, tenant));
            heap.push(Reverse((priority, idx)));
        }

        while self.total_token_size() > max_size {
            let Some(Reverse((_, idx))) = heap.pop() else {
                break;
            };

            let (node, tenant) = {
                let (node, tenant) = &leaf_data[idx];
                (Arc::clone(node), Arc::clone(tenant))
            };
            // Verify this node is still a leaf for this tenant: a concurrent
            // insert may have attached the tenant to a descendant.
            if !self.is_tenant_leaf(&node, &tenant) {
                continue;
            }
            let (node_tokens, parent_became_leaf) = self.remove_tenant_and_cleanup(&node, &tenant);
            if node_tokens > 0 {
                self.sub_tenant_tokens(&tenant, node_tokens);

                // Incremental leaf promotion (matching SGLang's approach)
                if let Some((parent_node, parent_ts)) = parent_became_leaf {
                    let priority = self.compute_eviction_priority(&parent_node, parent_ts);
                    let new_idx = leaf_data.len();
                    leaf_data.push((parent_node, tenant));
                    heap.push(Reverse((priority, new_idx)));
                }
            }
        }

        // The pass's own holds on the leaves and the promoted parents go
        // first, so a node this pass detached counts as gone below.
        drop(heap);
        drop(leaf_data);
        // An entry whose node left without passing `forget_hash` (a record
        // that crossed the node's detach) leaves here, so the map never
        // outgrows the tree's hashed nodes by more than one eviction pass.
        self.hashed.retain(|_, node| node.strong_count() > 0);
        self.retain_live_remote_hashes();

        debug!(
            evicted = initial_total.saturating_sub(self.total_token_size()),
            remaining = self.total_token_size(),
            max_size = max_size,
            policy = ?self.eviction_policy,
            "Evicted tokens to tree-wide budget (leaf-first)"
        );
    }

    /// Collect `(node, tenant, ts)` for every tenant-leaf of every tenant.
    fn collect_all_tenant_leaves(
        &self,
        node: &NodeRef,
        result: &mut Vec<(NodeRef, TenantId, u64)>,
    ) {
        // A stack, not recursion, in the order of `collect_tenant_leaves`. The
        // run of one node is reversed as it is pushed, so it keeps its order
        // when the run of the walk is reversed at the end.
        let start = result.len();
        let mut stack = vec![Arc::clone(node)];
        while let Some(node) = stack.pop() {
            // The children are named under the guards of the child map and
            // walked behind them: the walk below a child holds no shard of its
            // parent.
            let first_child = stack.len();
            stack.extend(node.children.iter().map(|child| Arc::clone(child.value())));

            // Root is never eligible for eviction
            if Arc::ptr_eq(&node, &self.root) {
                continue;
            }
            let children = &stack[first_child..];
            let run = result.len();
            if children.is_empty() {
                // No child was listed: each of the node's tenants is queued
                // straight from the stamp map, as no child is asked under its
                // guard. A child attached since is met by the leaf check where
                // the entry is popped.
                for entry in &node.tenant_last_access_time {
                    result.push((Arc::clone(&node), Arc::clone(entry.key()), *entry.value()));
                }
            } else {
                // The tenants are named first, and the guard of the stamp map
                // ends with the list: no child is probed under it, so a match
                // that stamps this node does not wait behind a probe.
                let tenants: Vec<TenantId> = node
                    .tenant_last_access_time
                    .iter()
                    .map(|entry| Arc::clone(entry.key()))
                    .collect();
                for tenant in tenants {
                    let any_child_has_tenant = children
                        .iter()
                        .any(|child| child.tenant_last_access_time.contains_key(tenant.as_ref()));
                    if any_child_has_tenant {
                        continue;
                    }
                    let stamp = node
                        .tenant_last_access_time
                        .get(tenant.as_ref())
                        .map(|ts| *ts);
                    if let Some(ts) = stamp {
                        result.push((Arc::clone(&node), tenant, ts));
                    }
                }
            }
            result[run..].reverse();
        }
        result[start..].reverse();
    }

    /// Lazily walk the tree in pre-order, yielding each node's
    /// `(prefix_tokens, [(tenant, epoch)])` pair without
    /// materializing the full tree as a single buffer.
    /// Empty-tenant nodes are skipped (they're routing
    /// intermediates, not real entries). Children are visited in
    /// lexicographic page-key order so callers paging the
    /// iterator can resume by re-running and skipping the first
    /// N items if the tree is unchanged.
    ///
    /// The walk is not atomic — concurrent `insert_tokens` may
    /// split or replace nodes mid-walk; the iterator may then
    /// reflect a mix of pre- and post-split state. Acceptable
    /// for mesh sync (eventual consistency).
    pub fn iter_entries(&self) -> EntriesIter {
        EntriesIter::new(self)
    }
}

/// Reconstruct and verify the root-to-`node` token sequence by walking parent
/// pointers upward and confirming `parent.children` still points to each node
/// via `Arc::ptr_eq`.
///
/// Every token split holds `parent.children.entry(page_key)` across
/// `split_child` (updating `child.parent`/`page_key` inside `tokens.write()`
/// before releasing the slot) and strictly shortens an ancestor edge by at
/// least one page. Thus an unchanged `(parent, page_key)` link after a missed
/// probe confirms detachment/replacement and returns `None` immediately, while
/// retries only re-check the affected hop on real splits (bounded by the finite
/// page count of the path).
fn path_from_root(root: &NodeRef, node: &NodeRef) -> Option<Vec<TokenId>> {
    let mut edges: Vec<Vec<TokenId>> = Vec::new();
    let mut current = Arc::clone(node);
    while !Arc::ptr_eq(&current, root) {
        let (page_key, parent) = {
            let _tokens = current.tokens.read();
            let parent = current.parent.read().upgrade()?;
            let page_key = (*current.page_key.read())?;
            (page_key, parent)
        };
        // Lock order matches `split_child`: `parent.children` read guard then
        // `current.tokens.read()`. Copying tokens only after confirming the
        // parent slot avoids allocating on detached or retried hops.
        let edge = parent
            .children
            .get(&page_key)
            .filter(|child| Arc::ptr_eq(child.value(), &current))
            .map(|_| current.tokens.read().clone());
        let Some(edge) = edge else {
            let same_link = {
                let _tokens = current.tokens.read();
                current
                    .parent
                    .read()
                    .upgrade()
                    .is_some_and(|p| Arc::ptr_eq(&p, &parent))
                    && *current.page_key.read() == Some(page_key)
            };
            if same_link {
                return None;
            }
            // Retry only this hop: verified edges below `current` remain valid
            // because splits only shorten `current` and insert a parent above it.
            std::thread::yield_now();
            continue;
        };
        edges.push(edge);
        current = parent;
    }
    let mut path = Vec::with_capacity(edges.iter().map(Vec::len).sum());
    for edge in edges.iter().rev() {
        path.extend_from_slice(edge);
    }
    Some(path)
}

/// Iterator yielded by [`TokenTree::iter_entries`]. Owns
/// `Arc<Node>` clones for the path it's currently inside so it
/// survives across awaits or temporary releases of `&TokenTree`.
pub struct EntriesIter {
    /// Root retained while the walk is active; released once exhausted or cleared.
    root: Option<NodeRef>,
    /// Shared clear counter captured at iterator creation.
    clear_epoch: Arc<AtomicU64>,
    expected_clear_epoch: u64,
    /// DFS frame stack. The top frame's `remaining_children` is
    /// the queue of children we still have to visit at the
    /// current depth.
    stack: Vec<EntryFrame>,
    /// Single mutable accumulated path-from-root tokens across the traversal.
    path: Vec<TokenId>,
    /// Pre-staged emission (the root entry when non-empty).
    pending: Option<EntryItem>,
}

type EntryItem = (Vec<TokenId>, Vec<(TenantId, u64)>);

struct EntryFrame {
    node: NodeRef,
    remaining_children: std::vec::IntoIter<NodeRef>,
    /// Token length of `EntriesIter::path` at `node`.
    prefix_len: usize,
}

impl EntriesIter {
    fn new(tree: &TokenTree) -> Self {
        let clear_epoch = Arc::clone(&tree.clear_epoch);
        let expected_clear_epoch = clear_epoch.load(Ordering::Acquire);
        let root_tenants = snapshot_tenants(&tree.root);
        let pending = (!root_tenants.is_empty()).then(|| (Vec::<TokenId>::new(), root_tenants));
        let children = collect_sorted_children(&tree.root);
        let stack = if children.is_empty() {
            Vec::new()
        } else {
            vec![EntryFrame {
                node: Arc::clone(&tree.root),
                remaining_children: children.into_iter(),
                prefix_len: 0,
            }]
        };
        let root = (pending.is_some() || !stack.is_empty()).then(|| Arc::clone(&tree.root));
        Self {
            root,
            clear_epoch,
            expected_clear_epoch,
            stack,
            path: Vec::new(),
            pending,
        }
    }

    /// Release all retained node and buffer state when iteration ends or resets.
    fn finish(&mut self) -> Option<EntryItem> {
        self.pending = None;
        self.root = None;
        self.stack = Vec::new();
        self.path = Vec::new();
        None
    }
}

impl Iterator for EntriesIter {
    type Item = EntryItem;

    fn next(&mut self) -> Option<Self::Item> {
        if self.clear_epoch.load(Ordering::Acquire) != self.expected_clear_epoch {
            return self.finish();
        }
        let root = Arc::clone(self.root.as_ref()?);
        if let Some(entry) = self.pending.take() {
            return Some(entry);
        }
        loop {
            let Some((frame_node, frame_prefix_len, child)) = self.stack.last_mut().map(|frame| {
                (
                    Arc::clone(&frame.node),
                    frame.prefix_len,
                    frame.remaining_children.next(),
                )
            }) else {
                return self.finish();
            };
            let Some(child) = child else {
                self.stack.pop();
                if let Some(parent_frame) = self.stack.last() {
                    self.path.truncate(parent_frame.prefix_len);
                    continue;
                }
                return self.finish();
            };

            self.path.truncate(frame_prefix_len);
            // Snapshot tenants and children before reading/verifying attachment
            // so purged leaves skip immediately without path rebuild retries.
            let tenants = snapshot_tenants(&child);
            let grandchildren = collect_sorted_children(&child);
            if tenants.is_empty() && grandchildren.is_empty() {
                continue;
            }

            let (parent_matches, page_key) = {
                let guard = child.tokens.read();
                let parent_matches =
                    std::ptr::eq(child.parent.read().as_ptr(), Arc::as_ptr(&frame_node));
                let page_key = *child.page_key.read();
                if parent_matches {
                    self.path.extend_from_slice(&guard);
                }
                (parent_matches, page_key)
            };

            let live = match (parent_matches, page_key) {
                (true, Some(pk))
                    if frame_node
                        .children
                        .get(&pk)
                        .is_some_and(|entry| Arc::ptr_eq(entry.value(), &child)) =>
                {
                    true
                }
                _ => match path_from_root(&root, &child) {
                    Some(rebuilt) => {
                        self.path = rebuilt;
                        true
                    }
                    None => false,
                },
            };
            if !live {
                self.path.truncate(frame_prefix_len);
                continue;
            }

            let child_prefix_len = self.path.len();
            if !grandchildren.is_empty() {
                self.stack.push(EntryFrame {
                    node: child,
                    remaining_children: grandchildren.into_iter(),
                    prefix_len: child_prefix_len,
                });
            }
            if !tenants.is_empty() {
                if self.clear_epoch.load(Ordering::Acquire) != self.expected_clear_epoch {
                    return self.finish();
                }
                return Some((self.path.clone(), tenants));
            }
        }
    }
}

fn snapshot_tenants(node: &NodeRef) -> Vec<(TenantId, u64)> {
    let mut tenants: Vec<(TenantId, u64)> = node
        .tenant_last_access_time
        .iter()
        .map(|entry| (Arc::clone(entry.key()), *entry.value()))
        .collect();
    tenants.sort_by(|a, b| a.0.cmp(&b.0));
    tenants
}

fn collect_sorted_children(node: &NodeRef) -> Vec<NodeRef> {
    let mut children: Vec<(TokenPageKey, NodeRef)> = node
        .children
        .iter()
        .map(|entry| (*entry.key(), entry.value().clone()))
        .collect();
    // Lexicographic order over the page key — deterministic
    // traversal across hash-shard layouts.
    children.sort_by_key(|(k, _)| *k);
    children.into_iter().map(|(_, n)| n).collect()
}

impl RadixTree for TokenTree {
    type Key = [TokenId];
    type MatchResult = PrefixMatchResult;

    fn insert(&self, key: &Self::Key, tenant: &str) {
        self.insert_tokens(key, tenant);
    }

    fn prefix_match(&self, key: &Self::Key) -> Option<TenantId> {
        let result = self.match_prefix_with_counts(key);
        if result.matched_token_count > 0 {
            Some(result.tenant)
        } else {
            None
        }
    }

    fn prefix_match_with_counts(&self, key: &Self::Key) -> Self::MatchResult {
        self.match_prefix_with_counts(key)
    }

    fn evict(&self, tenant: &TenantId, max_units: usize) {
        self.evict_tenant(tenant, max_units);
    }

    fn tenant_size(&self, tenant: &TenantId) -> usize {
        self.tenant_token_size(tenant)
    }

    fn reset(&self) {
        self.clear();
    }
}

#[cfg(test)]
#[path = "../tests/unit/token_tree/tests.rs"]
mod tests;
