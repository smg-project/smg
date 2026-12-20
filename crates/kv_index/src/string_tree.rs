use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    hash::{BuildHasherDefault, Hasher},
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc, Weak,
    },
};

use dashmap::{mapref::entry::Entry, DashMap};
use parking_lot::RwLock;
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};

use super::{
    common::{ensure_tenant_row, intern_tenant, MatchResult, TenantId, MATCHED_TENANTS_CAP},
    RadixTree,
};
use crate::snapshot::{SnapshotNode, TreeSnapshot};

type NodeRef = Arc<Node>;

/// Shard counts for DashMaps to balance concurrency vs allocation overhead.
/// Default DashMap uses num_cpus * 4 shards (e.g., 256 on 64-core machines).
///
/// Root node uses higher shard count since ALL requests pass through it.
/// Other nodes use lower count as traffic diverges through the tree: their
/// tenant and children maps hold a handful of entries, every shard a walk
/// enters is one allocation (dashmap's iterator wraps each shard guard in an
/// `Arc`), and every shard is a cache-padded lock in every node, so they take
/// dashmap's minimum of two.
///
/// This reduces memory by ~90% vs default while maintaining good concurrency.
const ROOT_SHARD_COUNT: usize = 32;
const NODE_SHARD_COUNT: usize = 2;

/// What a node counts in the size budget beside the characters of its text,
/// for each tenant that stands on it: a node holds its maps and its header
/// whatever the length of its text.
pub(crate) const NODE_WEIGHT: usize = 1024;

/// Create a children DashMap for non-root nodes
#[inline]
fn new_children_map() -> DashMap<char, NodeRef, CharHasherBuilder> {
    DashMap::with_hasher_and_shard_amount(CharHasherBuilder::default(), NODE_SHARD_COUNT)
}

/// Per-tenant maps keyed by interned worker ids. Tenant ids are operator
/// controlled worker URLs, hashed on every request-path lookup, so a fast
/// non-keyed hash is the right trade; map order was already arbitrary (the
/// default hasher is randomly seeded per map).
type TenantMap<V> = DashMap<TenantId, V, FxBuildHasher>;

/// Create a tenant access time DashMap for non-root nodes
#[inline]
fn new_tenant_map() -> TenantMap<u64> {
    DashMap::with_hasher_and_shard_amount(FxBuildHasher, NODE_SHARD_COUNT)
}

/// Result of a prefix match operation, including char counts to avoid recomputation.
#[derive(Debug, Clone)]
pub struct PrefixMatchResult {
    /// The tenant that owns the matched prefix (zero-copy)
    pub tenant: TenantId,
    /// Number of characters matched
    pub matched_char_count: usize,
    /// Total number of characters in the input text
    pub input_char_count: usize,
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
        self.matched_char_count
    }

    fn input_count(&self) -> usize {
        self.input_char_count
    }
}

/// A fast identity hasher for single-character keys (used in children DashMap).
/// Since chars have good distribution already, we use identity hashing with mixing.
#[derive(Default)]
struct CharHasher(u64);

impl Hasher for CharHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        // Fast path for 4-byte (char) writes - avoid loop
        if bytes.len() == 4 {
            let val = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            // Mix with golden ratio for better distribution
            self.0 = (val as u64).wrapping_mul(0x9E3779B97F4A7C15);
            return;
        }
        // Fallback for other sizes (shouldn't happen for char keys)
        for &byte in bytes {
            self.0 = self.0.wrapping_mul(0x100000001b3).wrapping_add(byte as u64);
        }
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        // Chars are u32 - use golden ratio multiplication for distribution
        self.0 = (i as u64).wrapping_mul(0x9E3779B97F4A7C15);
    }
}

type CharHasherBuilder = BuildHasherDefault<CharHasher>;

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

/// Advance a string slice by N characters, returning the remaining slice.
/// Returns empty string if n >= char count.
/// Optimized: uses direct byte slicing for ASCII, falls back to char_indices for UTF-8.
#[inline]
fn advance_by_chars(s: &str, n: usize) -> &str {
    if n == 0 {
        return s;
    }
    if n >= s.len() {
        return "";
    }
    // Fast path: if first N bytes are all ASCII, we can slice directly
    let bytes = s.as_bytes();
    if bytes[..n].is_ascii() {
        // Safe: we verified all bytes in [0..n] are ASCII (valid UTF-8 boundary)
        return &s[n..];
    }
    // Slow path: UTF-8 requires char-by-char traversal
    s.char_indices()
        .nth(n)
        .map(|(idx, _)| &s[idx..])
        .unwrap_or("")
}

/// Get the first N characters of a string as a new String.
/// More efficient than chars().take(n).collect() for known bounds.
#[inline]
fn take_chars(s: &str, n: usize) -> String {
    if n == 0 {
        return String::new();
    }
    s.char_indices()
        .nth(n)
        .map(|(idx, _)| s[..idx].to_string())
        .unwrap_or_else(|| s.to_string())
}

#[cfg(test)]
thread_local! {
    /// Characters [`NodeText::split_at_char`] walked on this thread to find a
    /// byte index. A test reads it to pin that an insert splits an edge
    /// without that walk.
    static SPLIT_WALK_CHARS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Optional one-shot test override for [`path_from_root_status`]'s retry
    /// budget (`Some(0)` forces `PathLookup::RetryExhausted` once).
    static PATH_LOOKUP_RETRY_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Node text with cached character count to avoid repeated O(n) chars().count() calls.
#[derive(Debug)]
struct NodeText {
    /// The actual text stored in this node
    text: String,
    /// Cached character count (UTF-8 chars, not bytes)
    char_count: usize,
}

impl NodeText {
    #[inline]
    fn new(text: String) -> Self {
        let char_count = text.chars().count();
        Self { text, char_count }
    }

    #[inline]
    fn empty() -> Self {
        Self {
            text: String::new(),
            char_count: 0,
        }
    }

    #[inline]
    fn char_count(&self) -> usize {
        self.char_count
    }

    #[inline]
    fn as_str(&self) -> &str {
        &self.text
    }

    #[inline]
    fn first_char(&self) -> Option<char> {
        self.text.chars().next()
    }

    /// Split the text at a character boundary, returning the prefix and suffix.
    /// This is more efficient than slice_by_chars as it computes both at once.
    #[inline]
    fn split_at_char(&self, char_idx: usize) -> (NodeText, NodeText) {
        if char_idx == 0 {
            return (NodeText::empty(), self.clone_text());
        }
        if char_idx >= self.char_count {
            return (self.clone_text(), NodeText::empty());
        }

        // Find byte index for the character boundary
        #[cfg(test)]
        SPLIT_WALK_CHARS.set(SPLIT_WALK_CHARS.get() + char_idx);
        let byte_idx = self
            .text
            .char_indices()
            .nth(char_idx)
            .map(|(i, _)| i)
            .unwrap_or(self.text.len());

        self.split_at(char_idx, byte_idx)
    }

    /// Split the text at a boundary the caller already located: `char_idx`
    /// characters and `byte_idx` bytes from the start, as
    /// [`shared_prefix_len`] reports them for this text, with `char_idx` at
    /// most the text's character count. Both halves are copied by the byte
    /// index: nothing walks the text to find it again.
    #[inline]
    fn split_at(&self, char_idx: usize, byte_idx: usize) -> (NodeText, NodeText) {
        let prefix = NodeText {
            text: self.text[..byte_idx].to_string(),
            char_count: char_idx,
        };
        let suffix = NodeText {
            text: self.text[byte_idx..].to_string(),
            char_count: self.char_count - char_idx,
        };
        (prefix, suffix)
    }

    #[inline]
    fn clone_text(&self) -> NodeText {
        NodeText {
            text: self.text.clone(),
            char_count: self.char_count,
        }
    }
}

impl Clone for NodeText {
    fn clone(&self) -> Self {
        self.clone_text()
    }
}

/// Global epoch counter for LRU ordering.
/// Uses a simple incrementing counter instead of wall clock time.
///
/// Benefits:
/// - No syscall overhead (vs SystemTime::now())
/// - Smaller memory footprint (u64 vs u128)
/// - Perfectly monotonic (no clock skew issues)
///
/// For LRU eviction, relative ordering is all that matters.
static EPOCH_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Get the next epoch value for LRU timestamp ordering.
/// Uses fetch_add for lock-free, monotonically increasing values.
/// Relaxed ordering is sufficient since we only need eventual consistency
/// for approximate LRU behavior.
#[inline]
fn get_epoch() -> u64 {
    EPOCH_COUNTER.fetch_add(1, Ordering::Relaxed)
}

struct Node {
    /// Children nodes indexed by first character.
    /// Using custom hasher optimized for char keys.
    children: DashMap<char, NodeRef, CharHasherBuilder>,
    /// Node text with cached character count
    text: RwLock<NodeText>,
    /// Per-tenant last access epoch for LRU ordering. Using TenantId (`Arc<str>`) for cheap cloning.
    tenant_last_access_time: TenantMap<u64>,
    /// Parent pointer for upward traversal during timestamp updates.
    /// Uses Weak to avoid Arc reference cycles (parent -> child -> parent).
    parent: RwLock<Option<Weak<Node>>>,
    /// Cached last-accessed tenant for O(1) lookup during prefix match.
    /// Avoids O(shards) DashMap iteration in the common case.
    last_tenant: RwLock<Option<TenantId>>,
    /// The 8-byte hash of the root-to-node path, set when an insert that
    /// carried one ended here (see [`Tree::insert_text_with_hash`]); `0`
    /// when none did. A split leaves it on the node that keeps the path.
    path_hash: AtomicU64,
}

/// Takes the children apart by a stack: the derived drop would recurse one
/// frame per level, and a path is as deep as the texts inserted along it
/// nest. Only the last owner of a child takes its children; a child another
/// holder keeps leaves them to its own drop.
impl Drop for Node {
    fn drop(&mut self) {
        fn take(children: &DashMap<char, NodeRef, CharHasherBuilder>, stack: &mut Vec<NodeRef>) {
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
    /// Up to [`MATCHED_TENANTS_CAP`] tenants of this node, in map order.
    fn matched_tenants(&self) -> Vec<TenantId> {
        self.tenant_last_access_time
            .iter()
            .take(MATCHED_TENANTS_CAP)
            .map(|entry| Arc::clone(entry.key()))
            .collect()
    }

    /// Attach `tenant` with `timestamp` unless already present. Returns true
    /// when this call newly attached the tenant — the atomic winner under
    /// concurrency, so char accounting tied to it is exact.
    fn attach_tenant_if_absent(&self, tenant: &TenantId, timestamp: u64) -> bool {
        match self.tenant_last_access_time.entry(Arc::clone(tenant)) {
            Entry::Occupied(_) => false,
            Entry::Vacant(entry) => {
                entry.insert(timestamp);
                true
            }
        }
    }

    /// No tenant owns this node and nothing hangs below it: the shape an
    /// eviction detaches from its parent.
    fn is_empty(&self) -> bool {
        self.children.is_empty() && self.tenant_last_access_time.is_empty()
    }
}

/// True when `node`'s parent pointer currently designates `parent`. A split
/// re-parents a node inside the same `text` write section that truncates it,
/// so walkers check this under their `text` read guard to reject a child
/// re-probed through a stale edge mid-split.
fn node_parent_is(node: &NodeRef, parent: &NodeRef) -> bool {
    node.parent
        .read()
        .as_ref()
        .is_some_and(|w| std::ptr::eq(w.as_ptr(), Arc::as_ptr(parent)))
}

pub struct Tree {
    root: NodeRef,
    /// Per-tenant size: the characters of the nodes a tenant stands on plus
    /// `NODE_WEIGHT` for each of them. Using TenantId for consistency.
    tenant_char_count: TenantMap<usize>,
    /// Tree-wide total (sum of `tenant_char_count`); the budget
    /// checked by `evict_tenant_by_size`
    total_char_count: AtomicUsize,
    /// The node each hashed insert ended at, by path hash, so a path named
    /// by its hash alone (a mesh delta) resolves to its node without a
    /// second copy of the text; an entry leaves with its node, under the
    /// same eviction (see [`Tree::detach_if_empty`]). The root is never
    /// named: the empty text ends there, every tenant holds it, and a
    /// repair page carries it as its first entry.
    hashed: DashMap<u64, Weak<Node>, FxBuildHasher>,
    /// Bumped after [`Tree::clear`] empties the root so parked iterators stop
    /// instead of walking subtrees unlinked by clearing the root.
    clear_epoch: Arc<AtomicU64>,
    /// Number of in-flight [`Tree::merge_tree`] calls and a monotonic epoch
    /// bumped on merge entry/exit so [`EntriesIter`] falls back to full
    /// root-to-node verification whenever a concurrent merge may replace edges.
    active_merges: Arc<AtomicUsize>,
    merge_epoch: Arc<AtomicU64>,
}

impl std::fmt::Debug for Tree {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tree")
            .field("tenant_count", &self.tenant_char_count.len())
            .field(
                "total_chars",
                &self.total_char_count.load(Ordering::Relaxed),
            )
            .field("hashed_paths", &self.hashed.len())
            .finish_non_exhaustive()
    }
}

// For the heap

struct EvictionEntry {
    timestamp: u64,
    tenant: TenantId,
    node: NodeRef,
}

impl Eq for EvictionEntry {}

impl PartialOrd for EvictionEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for EvictionEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.timestamp.cmp(&other.timestamp)
    }
}

impl PartialEq for EvictionEntry {
    fn eq(&self, other: &Self) -> bool {
        self.timestamp == other.timestamp
    }
}

// For char operations
// Note that in rust, `.len()` or slice is operated on the "byte" level. It causes issues for UTF-8 characters because one character might use multiple bytes.
// https://en.wikipedia.org/wiki/UTF-8

/// Count matching prefix characters between two strings: the character
/// count of `shared_prefix_len`, one scan on the ASCII path and the
/// multi-byte path alike.
#[inline]
fn shared_prefix_count(a: &str, b: &str) -> usize {
    shared_prefix_len(a, b).0
}

/// Common prefix of `a` and `b` as (chars, bytes), so the caller can slice
/// past it without a second walk over the matched text. Inlined into its
/// callers explicitly: left to the inliner, the fused walk lost it once the
/// helper had a second caller (a call per entry compared, measured).
#[inline(always)]
fn shared_prefix_len(a: &str, b: &str) -> (usize, usize) {
    let a_bytes = a.as_bytes();
    let b_bytes = b.as_bytes();
    let common_byte_len = common_byte_prefix(a_bytes, b_bytes);
    if a_bytes[..common_byte_len].is_ascii() {
        return (common_byte_len, common_byte_len);
    }
    // The byte position may sit inside a character: back it to that
    // character's first byte (at most three bytes) and count the whole
    // characters before it. The two strings agree byte for byte up to the
    // position, so their character boundaries coincide there.
    let bytes = a.floor_char_boundary(common_byte_len);
    (a[..bytes].chars().count(), bytes)
}

/// The bytes `a` and `b` share from the start. The span of the shorter run is
/// compared as one slice: on the tree's walks the input usually runs through
/// a node's whole text, so one compare settles it, and only a difference goes
/// on to `first_differing_byte`. The count is the one the byte-wise scan gave,
/// for every pair.
#[inline]
fn common_byte_prefix(a: &[u8], b: &[u8]) -> usize {
    let len = a.len().min(b.len());
    let (a, b) = (&a[..len], &b[..len]);
    if a == b {
        len
    } else {
        first_differing_byte(a, b)
    }
}

/// The index of the first differing byte of two runs of one length that are
/// known to differ: the equal 32-byte chunks in front of it are skipped whole
/// (32 bytes is the widest constant compare the compiler expands in line on
/// the baseline target; a 64-byte chunk became a library call per chunk,
/// measured), then the first unequal word of eight bytes names the byte by
/// the lowest set bit of its xor (the lowest-addressed byte, read
/// little-endian), and the bytes under one word at the end go one at a time.
/// Out of line and cold: the walks' usual outcome, per node compared, never
/// reaches it, and their hot paths stay as small as before (smaller: the word
/// loop and the tail were inlined into every walk). Per operation, a prompt
/// that departs from every cached text reaches it once, at the node it
/// departs from: `#[cold]` keeps the locate step out of the walks' code, it
/// does not say the step is rare per request.
#[cold]
#[inline(never)]
fn first_differing_byte(a: &[u8], b: &[u8]) -> usize {
    const CHUNK: usize = 32;
    const WORD: usize = 8;
    let (a_chunks, _) = a.as_chunks::<CHUNK>();
    let (b_chunks, _) = b.as_chunks::<CHUNK>();
    let start = a_chunks
        .iter()
        .zip(b_chunks)
        .take_while(|(x, y)| x == y)
        .count()
        * CHUNK;
    let (a, b) = (&a[start..], &b[start..]);
    let (a_words, a_tail) = a.as_chunks::<WORD>();
    let (b_words, b_tail) = b.as_chunks::<WORD>();
    for (i, (x, y)) in a_words.iter().zip(b_words).enumerate() {
        let differing = u64::from_le_bytes(*x) ^ u64::from_le_bytes(*y);
        if differing != 0 {
            return start + i * WORD + differing.trailing_zeros() as usize / 8;
        }
    }
    start
        + a_words.len() * WORD
        + a_tail
            .iter()
            .zip(b_tail)
            .position(|(x, y)| x != y)
            .unwrap_or(a_tail.len())
}

impl Default for Tree {
    fn default() -> Self {
        Self::new()
    }
}

impl Tree {
    /*
    Thread-safe multi tenant radix tree

    1. Storing data for multiple tenants (the overlap of multiple radix tree)
    2. Node-level lock to enable concurrent access on nodes
    3. Leaf LRU eviction based on tenant access time

    Optimizations:
    - Cached character counts in NodeText to avoid O(n) chars().count() calls
    - Interned tenant IDs (Arc<str>) for cheap cloning and comparison
    - Batched timestamp updates to reduce syscalls
    - Custom hasher for char keys in children DashMap
    */

    pub fn new() -> Self {
        Tree {
            // Root uses higher shard count since ALL requests pass through it
            root: Arc::new(Node {
                children: DashMap::with_hasher_and_shard_amount(
                    CharHasherBuilder::default(),
                    ROOT_SHARD_COUNT,
                ),
                text: RwLock::new(NodeText::empty()),
                tenant_last_access_time: DashMap::with_hasher_and_shard_amount(
                    FxBuildHasher,
                    ROOT_SHARD_COUNT,
                ),
                parent: RwLock::new(None),
                last_tenant: RwLock::new(None),
                path_hash: AtomicU64::new(0),
            }),
            tenant_char_count: DashMap::with_hasher_and_shard_amount(
                FxBuildHasher,
                ROOT_SHARD_COUNT,
            ),
            total_char_count: AtomicUsize::new(0),
            hashed: DashMap::with_hasher(FxBuildHasher),
            clear_epoch: Arc::new(AtomicU64::new(0)),
            active_merges: Arc::new(AtomicUsize::new(0)),
            merge_epoch: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn insert_text(&self, text: &str, tenant: &str) {
        self.insert_text_hashed(text, tenant, Naming::None);
    }

    /// [`Self::insert_text`], and the node the path ends at remembers
    /// `path_hash` (the caller's [`crate::hash_node_path`] of `text`) so
    /// that [`Self::insert_tenant_by_hash`] finds it later. The hash lives
    /// and dies with the node under the tree's own eviction. The caller
    /// hashes, so a tree never asked by hash never pays for one.
    pub fn insert_text_with_hash(&self, text: &str, tenant: &str, path_hash: u64) {
        self.insert_text_hashed(text, tenant, Naming::Newest(path_hash));
    }

    /// [`Self::insert_text_with_hash`] for a path a peer repaired: the node
    /// takes `path_hash` only when it carries none, so a repair never
    /// displaces the hash this tree recorded from its own request; a node the
    /// tree never named itself answers to the repair's hash. (Here a request
    /// and a repair name one text by one hash; the rule is the token tree's,
    /// kept in the twin.)
    pub fn insert_text_with_hash_unless_named(&self, text: &str, tenant: &str, path_hash: u64) {
        self.insert_text_hashed(text, tenant, Naming::UnlessNamed(path_hash));
    }

    /// Attach `tenant` to the path an earlier hashed insert recorded under
    /// `path_hash`, as [`Self::insert_text`] of that text would: along the
    /// whole path, with the end node's LRU stamp. `false` when no live node
    /// carries the hash, the shape of a path the tree evicted or never
    /// held; the caller then asks a peer for the text. The text is read
    /// back from the node's parent chain, each edge with its parent under
    /// the node's text guard (the pair a split rewrites in one section),
    /// and inserted through the same descent as any other text, so the
    /// attach meets every split and eviction rule once, there.
    pub fn insert_tenant_by_hash(&self, path_hash: u64, tenant: &str) -> bool {
        let Some(node) = self
            .hashed
            .get(&path_hash)
            .and_then(|entry| entry.value().upgrade())
        else {
            return false;
        };
        let Some(path) = self.path_of(&node) else {
            return false;
        };
        self.insert_text_hashed(&path, tenant, Naming::Newest(path_hash));
        true
    }

    /// Look up the live root-to-node text path and sorted `(tenant, epoch)`
    /// pairs for `path_hash` without walking the tree from the root. Returns
    /// `None` if no live node currently owns `path_hash`, its ancestor chain
    /// was detached or cleared, it holds no active tenants, or an active
    /// `merge_tree` exhausts the bounded merge-transition retries.
    pub fn entry_by_hash(&self, path_hash: u64) -> Option<(String, Vec<(TenantId, u64)>)> {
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

    /// How many paths a hash names (the size of the mesh lookup).
    pub fn hashed_paths(&self) -> usize {
        self.hashed.len()
    }

    /// The root-to-node text, verified hop by hop from `node` up to `self.root`.
    fn path_of(&self, node: &NodeRef) -> Option<String> {
        path_from_root(&self.root, node, &self.active_merges, &self.merge_epoch)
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
    /// path and a repair page hash a node's whole text alike), so the
    /// entry is the request's as much as the repair's and stays; removing it
    /// would leave a named node that no lookup reaches until its eviction.
    fn claim_unless_named(&self, node: &NodeRef, path_hash: u64) {
        if Arc::ptr_eq(node, &self.root) {
            return;
        }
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
    /// node was detached and the text re-inserted) replaces the entry; a
    /// node handed a second hash keeps the newer one and its earlier entry
    /// leaves the map (one text ends at one node here; the rule is the token
    /// tree's, where two sequences that differ only inside their last page
    /// end at one node), so the map holds at most one entry per hashed node.
    fn record_hash(&self, node: &NodeRef, path_hash: Option<u64>) {
        let Some(path_hash) = path_hash else {
            return;
        };
        if Arc::ptr_eq(node, &self.root) || node.path_hash.load(Ordering::Relaxed) == path_hash {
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

    /// Drop the entry that names `node`, if it still does (a re-inserted
    /// twin's entry stays), once the node has left the tree.
    fn forget_hash(&self, node: &NodeRef) {
        let path_hash = node.path_hash.load(Ordering::Relaxed);
        if path_hash != 0 {
            self.hashed.remove_if(&path_hash, |_, weak| {
                std::ptr::eq(weak.as_ptr(), Arc::as_ptr(node))
            });
        }
    }

    fn insert_text_hashed(&self, text: &str, tenant: &str, naming: Naming) {
        // Insert text into tree with given tenant
        // Use slice-based traversal to avoid Vec<char> allocation

        // Intern the tenant ID once for reuse
        let tenant_id = intern_tenant(tenant);

        // Ensure tenant exists at root (don't update timestamp - root is never evicted)
        ensure_tenant_row(&self.root.tenant_last_access_time, &tenant_id);
        ensure_tenant_row(&self.tenant_char_count, &tenant_id);

        // Descend from the root inserting the whole text.
        self.insert_from(text, None, tenant_id, naming);
    }

    /// Insert `text` for `tenant_id`, reusing [`Self::insert_text`]'s node-split
    /// / tenant-attach / leaf-timestamp logic. The descent starts at the root,
    /// or at `resume`: a node the caller matched, given as the edge that
    /// reaches it (its parent and that edge's char), the node, and the bytes
    /// of `text` its path covers. The caller owns the root bookkeeping
    /// (`tenant_last_access_time` / `tenant_char_count` entries) and, when resuming
    /// below the root, attaching `tenant_id` to the ancestor nodes on the matched
    /// path (which this method does not touch).
    ///
    /// Below the root each step is made under the edge that reaches the node
    /// it stands on: the edge is confirmed to still name the node and its
    /// shard read guard is held through the step, as the replay of
    /// [`Self::match_and_insert_with`] holds it for an attach. An eviction
    /// detaches a node only while it is empty, under that shard's write lock
    /// (see `detach_if_empty`), so a node a suffix is spliced under is in the
    /// tree and stays there. After a lost edge (the node was detached or
    /// split since the descent reached it) the descent starts again at the
    /// root over the whole text; this method credits only the edges it newly
    /// attaches, so nothing is counted twice. The access-time stamp behind the
    /// loop is written with no edge held.
    fn insert_from(
        &self,
        text: &str,
        resume: Option<(NodeRef, char, NodeRef, usize)>,
        tenant_id: TenantId,
        naming: Naming,
    ) {
        // The edge that reaches `prev` (none at the root, which never leaves
        // the tree), the node the next step is made under, and the text
        // still to insert below it.
        let (mut above, mut prev, mut remaining) = match resume {
            Some((parent, key, node, covered)) => (Some((parent, key)), node, &text[covered..]),
            None => (None, Arc::clone(&self.root), text),
        };

        // Result type to carry state out of the match block
        // This allows the entry guard to be dropped before we update prev
        enum InsertStep {
            Done,
            Continue {
                next_prev: NodeRef,
                advance_bytes: usize,
            },
        }

        while let Some(first_char) = remaining.chars().next() {
            let edge = above
                .as_ref()
                .and_then(|(parent, key)| parent.children.get(key));
            if above.is_some()
                && !edge
                    .as_ref()
                    .is_some_and(|edge| Arc::ptr_eq(edge.value(), &prev))
            {
                drop(edge);
                (above, prev, remaining) = (None, Arc::clone(&self.root), text);
                continue;
            }

            // Use entry API for atomic check-and-insert semantics (required for thread safety)
            let step = match prev.children.entry(first_char) {
                Entry::Vacant(entry) => {
                    // No match - create new node with remaining text (this is the leaf)
                    // Compute remaining char count lazily - only here when creating leaf
                    let remaining_char_count = remaining.chars().count();
                    let epoch = get_epoch();

                    let new_node = Arc::new(Node {
                        children: new_children_map(),
                        text: RwLock::new(NodeText::new(remaining.to_string())),
                        tenant_last_access_time: new_tenant_map(),
                        parent: RwLock::new(Some(Arc::downgrade(&prev))),
                        last_tenant: RwLock::new(Some(Arc::clone(&tenant_id))),
                        path_hash: AtomicU64::new(0),
                    });

                    // Attach tenant to the new leaf node with timestamp
                    self.add_tenant_chars(&tenant_id, remaining_char_count + NODE_WEIGHT);
                    new_node
                        .tenant_last_access_time
                        .insert(Arc::clone(&tenant_id), epoch);
                    // The leaf ends the inserted text.
                    self.record(&new_node, naming);

                    entry.insert(new_node);
                    InsertStep::Done
                }

                Entry::Occupied(mut entry) => {
                    let matched_node = entry.get().clone();

                    let matched_node_text = matched_node.text.read();
                    let matched_node_text_count = matched_node_text.char_count();
                    let matched_node_text_str = matched_node_text.as_str();

                    // Use slice-based comparison - no allocation
                    let (shared_count, shared_bytes) =
                        shared_prefix_len(remaining, matched_node_text_str);

                    if shared_count < matched_node_text_count {
                        // Split the matched node
                        let (matched_text, contracted_text) =
                            matched_node_text.split_at(shared_count, shared_bytes);
                        let matched_text_count = shared_count;

                        // Drop read lock before creating new node
                        drop(matched_node_text);

                        let Some(first_new_char) = contracted_text.first_char() else {
                            // split_at_char with shared_count < char_count guarantees non-empty suffix
                            return;
                        };

                        // Truncate to the suffix, clone the tenant map, and
                        // re-parent under the new prefix node in one `text`
                        // write section: lock-free walkers read the text and
                        // validate the parent pointer under a `text` read
                        // guard, so they observe the pre-split node or the
                        // post-split one — never a truncated text still
                        // reachable through the stale edge (which would
                        // silently shift their depth on self-similar content).
                        // Replayers likewise credit the live char count under
                        // the read guard, so the clone inherits exactly the
                        // tenants credited for the pre-split span.
                        let mut matched_node_text_write = matched_node.text.write();
                        let tenant_map = matched_node.tenant_last_access_time.clone();
                        let last_tenant = matched_node.last_tenant.read().clone();
                        let new_node = Arc::new(Node {
                            text: RwLock::new(matched_text),
                            children: new_children_map(),
                            parent: RwLock::new(Some(Arc::downgrade(&prev))),
                            tenant_last_access_time: tenant_map,
                            last_tenant: RwLock::new(last_tenant),
                            path_hash: AtomicU64::new(0),
                        });
                        // The prefix node is one node more for each tenant
                        // of the cloned map: its characters stand in their
                        // counts already, its weight does not. Counted here,
                        // before any walker can reach the node.
                        for entry in &new_node.tenant_last_access_time {
                            self.add_tenant_chars(entry.key(), NODE_WEIGHT);
                        }
                        // Populate the fresh private split node's child link
                        // before exposing it via `matched_node.parent` so
                        // upward readers never observe a half-linked split.
                        new_node
                            .children
                            .insert(first_new_char, Arc::clone(&matched_node));
                        *matched_node.parent.write() = Some(Arc::downgrade(&new_node));
                        *matched_node_text_write = contracted_text;
                        drop(matched_node_text_write);

                        // Attach before publication (intermediate - no timestamp
                        // update): the node is unreachable, so the return is
                        // authoritative and the prefix is credited exactly once
                        // even against a concurrent same-tenant replay that
                        // raced the clone above.
                        if new_node.attach_tenant_if_absent(&tenant_id, 0) {
                            self.add_tenant_chars(&tenant_id, matched_text_count + NODE_WEIGHT);
                        }

                        entry.insert(Arc::clone(&new_node));

                        InsertStep::Continue {
                            next_prev: new_node,
                            advance_bytes: shared_bytes,
                        }
                    } else {
                        // Full match - move to next node (intermediate - no timestamp update)
                        drop(matched_node_text);

                        // Ensure tenant exists at this intermediate node,
                        // counting only on first attach (atomic) so a
                        // concurrent same-tenant attach can't double-credit.
                        self.attach_counted(
                            &matched_node,
                            &tenant_id,
                            matched_node_text_count + NODE_WEIGHT,
                        );

                        InsertStep::Continue {
                            next_prev: matched_node,
                            advance_bytes: shared_bytes,
                        }
                    }
                }
            };

            // Entry guard is now dropped - safe to update prev
            drop(edge);
            match step {
                InsertStep::Done => return, // New leaf created with timestamp, we're done
                InsertStep::Continue {
                    next_prev,
                    advance_bytes,
                } => {
                    above = Some((prev, first_char));
                    prev = next_prev;
                    remaining = &remaining[advance_bytes..];
                }
            }
        }

        // Loop exited normally (remaining empty) - prev is the leaf node
        // Update its timestamp for LRU ordering
        let epoch = get_epoch();
        prev.tenant_last_access_time
            .insert(Arc::clone(&tenant_id), epoch);
        self.record(&prev, naming);
    }

    /// Performs prefix matching and returns detailed result with char counts.
    /// Optimized: no string allocations, deferred char counting.
    pub fn match_prefix_with_counts(&self, text: &str) -> PrefixMatchResult {
        let mut remaining = text;
        let mut matched_chars = 0;
        // The characters the walk advanced past (its full matches), so the
        // input's count is theirs plus the remainder's: the fused walk's shape.
        let mut consumed_chars = 0usize;
        let mut prev = Arc::clone(&self.root);

        while let Some(first_char) = remaining.chars().next() {
            let child_node = prev.children.get(&first_char).map(|e| e.value().clone());

            if let Some(matched_node) = child_node {
                let matched_text_guard = matched_node.text.read();
                // Stale-edge check: a split re-parents the child inside the
                // same `text` write section that truncates it, so a parent no
                // longer equal to `prev` means this text may start deeper than
                // this edge (on self-similar content the suffix would still
                // compare equal and silently shift the walk). Re-probe the
                // edge until the split publishes.
                if !node_parent_is(&matched_node, &prev) {
                    drop(matched_text_guard);
                    std::hint::spin_loop();
                    continue;
                }
                let matched_node_text_count = matched_text_guard.char_count();

                // Use slice-based comparison - no allocation
                let (shared_count, shared_bytes) =
                    shared_prefix_len(remaining, matched_text_guard.as_str());
                drop(matched_text_guard);

                if shared_count == matched_node_text_count {
                    // Full match with current node's text, continue to next node
                    matched_chars += shared_count;
                    consumed_chars += shared_count;
                    remaining = &remaining[shared_bytes..];
                    prev = matched_node;
                } else {
                    // Partial match - still use this node for tenant selection
                    matched_chars += shared_count;
                    prev = matched_node;
                    break;
                }
            } else {
                // No match found, stop here
                break;
            }
        }

        let curr = prev;

        // Only the remainder is counted here: nothing on a hit, the whole
        // input only on a miss at the root.
        let input_char_count = consumed_chars + remaining.chars().count();

        // The tenant pick (the `last_tenant` cache first, the tenant map on a
        // miss), its cache populate on that slow path, the probabilistic
        // timestamp touch and the result are the tail the fused walk shares
        // with this match.
        let (tenant, took_slow_path) = self.resolve_tenant_readonly(&curr);
        self.finish_match(
            &curr,
            tenant,
            took_slow_path,
            matched_chars,
            input_char_count,
        )
    }

    /// Read-only resolution of a node's "owning" tenant: the `last_tenant`
    /// cache when it still names a tenant of the node, else the first tenant
    /// of the node's map (the slow path), **without** the cache-populate or
    /// probabilistic timestamp side effects. Returns the tenant plus whether
    /// the slow path was taken; [`Self::finish_match`] replays the single
    /// deferred side effect on the final node.
    ///
    /// Both [`Self::match_prefix_with_counts`] and the fused walk behind
    /// [`Self::match_and_insert_with`] resolve through it; the fused walk does
    /// so **before** its insert adds the inserting tenant to the node, which
    /// keeps the "match runs fully before insert" ordering for the (otherwise
    /// non-deterministic) slow-path tenant pick.
    #[expect(
        clippy::unused_self,
        reason = "method logically belongs to the tree; the match's tenant resolution"
    )]
    fn resolve_tenant_readonly(&self, node: &NodeRef) -> (TenantId, bool) {
        let cached = node.last_tenant.read();
        if let Some(ref t) = *cached {
            if node.tenant_last_access_time.contains_key(t.as_ref()) {
                return (Arc::clone(t), false);
            }
        }
        drop(cached);
        let t = node
            .tenant_last_access_time
            .iter()
            .next()
            .map(|kv| Arc::clone(kv.key()))
            .unwrap_or_else(|| intern_tenant("empty"));
        (t, true)
    }

    /// Combined match + insert for a known `tenant` in a single descent.
    ///
    /// Thin wrapper over [`Self::match_and_insert_with`] for callers that already
    /// know the tenant to insert for before matching (e.g. the imbalanced
    /// min-load path, which routes by worker load, not cache affinity). Returns
    /// the match result for any cache bookkeeping the caller needs.
    pub fn match_and_insert(&self, text: &str, tenant: &str) -> PrefixMatchResult {
        self.match_and_insert_with(text, move |_| Some(tenant))
    }

    /// String analogue of `TokenTree::match_and_insert_with`: match in a single
    /// descent, then insert for the tenant `select` returns from the
    /// [`PrefixMatchResult`] (`None` skips the insert). The matched prefix is
    /// compared once. The match runs fully before any insert mutation, so the
    /// tenant pick observes the un-polluted tree; only insert's timestamps shift
    /// by a few ticks, immaterial to LRU.
    #[inline]
    pub fn match_and_insert_with<'t, F>(&self, text: &str, select: F) -> PrefixMatchResult
    where
        F: FnOnce(&PrefixMatchResult) -> Option<&'t str>,
    {
        // `select` runs exactly once; the Option carries the FnOnce through
        // the FnMut interface of the non-generic walk below.
        let mut select = Some(select);
        self.match_and_insert_dyn(text, None, &mut |result| {
            select.take().and_then(|select| select(result))
        })
    }

    /// [`Self::match_and_insert_with`], and, with `path_hash` given, the node
    /// the inserted path ends at remembers it (see [`Self::insert_text_with_hash`]);
    /// `None` is the plain fused walk, so one call site serves a caller that
    /// hashes only while something will ask by hash.
    #[inline]
    pub fn match_and_insert_with_hash<'t, F>(
        &self,
        text: &str,
        path_hash: Option<u64>,
        select: F,
    ) -> PrefixMatchResult
    where
        F: FnOnce(&PrefixMatchResult) -> Option<&'t str>,
    {
        let mut select = Some(select);
        self.match_and_insert_dyn(text, path_hash, &mut |result| {
            select.take().and_then(|select| select(result))
        })
    }

    /// The whole fused descent, behind one indirect call. It is deliberately
    /// not generic over the closure: a generic walk is monomorphized into
    /// every calling crate and compiled at that crate's optimization level,
    /// whereas this body is compiled once, here, at this crate's.
    fn match_and_insert_dyn<'t>(
        &self,
        text: &str,
        path_hash: Option<u64>,
        select: &mut dyn FnMut(&PrefixMatchResult) -> Option<&'t str>,
    ) -> PrefixMatchResult {
        // ---- Phase 1: MATCH descent (mirrors match_prefix_with_counts) ----
        // Record the full-match nodes (for ancestor re-attach) and the fall-off
        // point (node + remaining slice) for the suffix splice. No mutation here
        // beyond match's own deferred touch below, so the tenant pick sees the
        // un-polluted tree exactly like the standalone match.
        let mut remaining = text;
        let mut matched_chars = 0usize;
        // Chars consumed by full-match nodes; with the unmatched tail this gives
        // the input length without another pass over `text`.
        let mut consumed_chars = 0usize;
        // Every full-match node we descended through, in order. Each node is
        // cloned once, into `path`; `current` indexes it (`None` = root).
        let mut path: Vec<NodeRef> = Vec::with_capacity(16);
        // The char each edge of `path` was descended by, so the replay can
        // confirm an edge still exists before it attaches a tenant under it.
        let mut keys: Vec<char> = Vec::with_capacity(16);
        let mut current: Option<usize> = None;
        // The child the match ended inside, when it ended on a partial match.
        let mut partial: Option<NodeRef> = None;

        while let Some(first_char) = remaining.chars().next() {
            let current_node = match current {
                Some(i) => &path[i],
                None => &self.root,
            };
            let child_node = current_node
                .children
                .get(&first_char)
                .map(|e| e.value().clone());

            let Some(matched_node) = child_node else {
                // No child for this char: match stops at `current`.
                break;
            };

            let matched_text_guard = matched_node.text.read();
            // Stale-edge check (see `match_prefix_with_counts`).
            if !node_parent_is(&matched_node, current_node) {
                drop(matched_text_guard);
                std::hint::spin_loop();
                continue;
            }
            let matched_node_text_count = matched_text_guard.char_count();
            let (shared_count, shared_bytes) =
                shared_prefix_len(remaining, matched_text_guard.as_str());
            drop(matched_text_guard);

            if shared_count == matched_node_text_count {
                // Full match -> continue. Record for ancestor re-attach.
                matched_chars += shared_count;
                consumed_chars += shared_count;
                remaining = &remaining[shared_bytes..];
                path.push(matched_node);
                keys.push(first_char);
                current = Some(path.len() - 1);
            } else {
                // Partial match: match stops, resolving on this child node.
                matched_chars += shared_count;
                partial = Some(matched_node);
                // `current` stays the parent — the splice re-probes it and
                // splits the partial child exactly like `insert_text`.
                break;
            }
        }
        let input_char_count = consumed_chars + remaining.chars().count();

        // ---- Match side effect + result (verbatim match_prefix_with_counts) ----
        // The node match resolves its tenant on: the partial child, the deepest
        // full-match node, or the root if nothing matched.
        let match_curr: &NodeRef = match (&partial, current) {
            (Some(node), _) => node,
            (None, Some(i)) => &path[i],
            (None, None) => &self.root,
        };
        let (match_tenant, match_slow) = self.resolve_tenant_readonly(match_curr);
        let result = self.finish_match(
            match_curr,
            match_tenant,
            match_slow,
            matched_chars,
            input_char_count,
        );

        // ---- Decide the insert tenant from the match result ----
        let Some(tenant) = select(&result) else {
            return result;
        };
        // Intern through the shared pool so the stored Arc dedups (matches
        // insert_text's interning).
        let tenant_id = intern_tenant(tenant);

        // ---- Phase 2: INSERT for `tenant_id` without re-walking the prefix ----
        // The root bookkeeping of insert_text: ensure-present, read first.
        ensure_tenant_row(&self.root.tenant_last_access_time, &tenant_id);
        ensure_tenant_row(&self.tenant_char_count, &tenant_id);

        // Re-attach the inserting tenant to every full-match ancestor node, the
        // epoch-0 intermediate attach `insert_text` performs while descending.
        //
        // Nothing held the path while `select` ran. An eviction that emptied a
        // path node meanwhile has detached it from its parent, and a tenant
        // attached to a detached node is credited chars no eviction can find
        // again. So each attach below is made under the parent's child entry
        // (its shard read guard), after confirming the entry still names the
        // node: the detach takes the same shard's write lock and removes the
        // node only while it is still empty (see `detach_if_empty`), so the
        // two serialize. A detach that came first shows here as a lost edge;
        // an attach that came first leaves a node the detach keeps.
        let mut lost_edge = false;
        for (i, node) in path.iter().enumerate() {
            // Already attached (the common hit: the request routes to the
            // worker it matched): nothing to credit, no write lock.
            if node
                .tenant_last_access_time
                .contains_key(tenant_id.as_ref())
            {
                continue;
            }
            let parent = if i == 0 { &self.root } else { &path[i - 1] };
            let edge = parent.children.get(&keys[i]);
            if !edge
                .as_ref()
                .is_some_and(|edge| Arc::ptr_eq(edge.value(), node))
            {
                lost_edge = true;
                break;
            }
            // Credit the live char count under the `text` read guard: a
            // concurrent split truncates the node and clones its tenant map in
            // one `text` write section, so this ordering decides both what the
            // tenant now owns and whether the clone inherits it. The
            // match-time count would over-credit a node truncated since.
            // Count only on first attach (atomic).
            let text_guard = node.text.read();
            self.attach_counted(node, &tenant_id, text_guard.char_count() + NODE_WEIGHT);
            drop(text_guard);
            drop(edge);
        }

        if lost_edge {
            // A path node left the tree between the match and the replay. The
            // nodes credited above are attached and live; descend again from
            // the root for the whole text. `insert_from` credits only the
            // edges it newly attaches, so nothing is counted twice, and it
            // splices the suffix under live nodes, so the prompt is cached.
            // One extra descent, in the rare case.
            self.insert_from(
                text,
                None,
                tenant_id,
                path_hash.map_or(Naming::None, Naming::Newest),
            );
        } else if remaining.is_empty() {
            // Loop-end: `current` is the final leaf; give it the real timestamp
            // (insert_text's tail). It already received the epoch-0 attach above
            // if it is on the path.
            let epoch = get_epoch();
            let leaf = match current {
                Some(i) => &path[i],
                None => &self.root,
            };
            leaf.tenant_last_access_time
                .insert(Arc::clone(&tenant_id), epoch);
            self.record_hash(leaf, path_hash);
        } else {
            // Fall-off: splice only the unmatched suffix below `current`,
            // reusing insert_text's exact loop (handles split-continue + the
            // final-leaf real timestamp). The matched prefix is not re-walked.
            // The replay passed `current` unchecked where the tenant stood on
            // it already, and an eviction may have emptied and detached it
            // since: the splice confirms the edge that reaches it and holds
            // it (see `insert_from`).
            let resume = current.map(|i| {
                let parent = if i == 0 { &self.root } else { &path[i - 1] };
                (
                    Arc::clone(parent),
                    keys[i],
                    Arc::clone(&path[i]),
                    text.len() - remaining.len(),
                )
            });
            self.insert_from(
                text,
                resume,
                tenant_id,
                path_hash.map_or(Naming::None, Naming::Newest),
            );
        }

        result
    }

    /// The match's tail, shared by [`Self::match_prefix_with_counts`] and the
    /// fused walk behind [`Self::match_and_insert_with`]: replay the single
    /// deferred side effect of the tenant resolution (populate the
    /// `last_tenant` cache on the slow path), then the probabilistic 1-in-8
    /// timestamp touch on the resolved final node, and build the match result,
    /// which takes `tenant` as it is (the callers hand over the id they
    /// resolved, so the tail costs what the inline one did).
    #[expect(
        clippy::unused_self,
        reason = "method logically belongs to the tree; the match's tail"
    )]
    fn finish_match(
        &self,
        match_node: &NodeRef,
        tenant: TenantId,
        took_slow_path: bool,
        matched_chars: usize,
        input_char_count: usize,
    ) -> PrefixMatchResult {
        // On the slow path the original resolution populates the cache.
        if took_slow_path {
            *match_node.last_tenant.write() = Some(Arc::clone(&tenant));
        }

        // Probabilistic (1 in 8) timestamp touch on the resolved tenant, to keep
        // the contention on the tenant map low (LRU eviction needs no exact
        // timestamps), skipping the synthetic "empty" tenant so a tenant no
        // insert ever named does not enter the tree.
        let epoch = get_epoch();
        if epoch & 0x7 == 0 && tenant.as_ref() != "empty" {
            match_node
                .tenant_last_access_time
                .insert(Arc::clone(&tenant), epoch);
        }

        PrefixMatchResult {
            tenant,
            matched_char_count: matched_chars,
            input_char_count,
            matched_tenants: if matched_chars > 0 {
                match_node.matched_tenants()
            } else {
                Vec::new()
            },
        }
    }

    /// Legacy prefix_match API for backward compatibility.
    /// Note: This computes matched_text which has allocation overhead.
    pub fn prefix_match_legacy(&self, text: &str) -> (String, String) {
        let result = self.match_prefix_with_counts(text);
        let matched_text = take_chars(text, result.matched_char_count);
        (matched_text, result.tenant.to_string())
    }

    pub fn prefix_match_tenant(&self, text: &str, tenant: &str) -> String {
        // Use slice-based traversal - no Vec<char> allocation

        // Intern tenant ID once for efficient lookups
        let tenant_id = intern_tenant(tenant);

        let mut remaining = text;
        let mut matched_chars = 0;
        let mut prev = Arc::clone(&self.root);

        while let Some(first_char) = remaining.chars().next() {
            let child_node = prev.children.get(&first_char).map(|e| e.value().clone());

            if let Some(matched_node) = child_node {
                // Only continue matching if this node belongs to the specified tenant
                if !matched_node
                    .tenant_last_access_time
                    .contains_key(tenant_id.as_ref())
                {
                    break;
                }

                let matched_text_guard = matched_node.text.read();
                // Stale-edge check (see `match_prefix_with_counts`).
                if !node_parent_is(&matched_node, &prev) {
                    drop(matched_text_guard);
                    std::hint::spin_loop();
                    continue;
                }
                let matched_node_text_count = matched_text_guard.char_count();

                // Use slice-based comparison - no allocation
                let (shared_count, shared_bytes) =
                    shared_prefix_len(remaining, matched_text_guard.as_str());
                drop(matched_text_guard);

                if shared_count == matched_node_text_count {
                    // Full match with current node's text, continue to next node
                    matched_chars += shared_count;
                    remaining = &remaining[shared_bytes..];
                    prev = matched_node;
                } else {
                    // Partial match - still use this node for timestamp update
                    matched_chars += shared_count;
                    prev = matched_node;
                    break;
                }
            } else {
                // No match found, stop here
                break;
            }
        }

        let curr = prev;

        // Only update timestamp if we found a match for the specified tenant.
        // Update matched node only - ancestor propagation is unnecessary.
        if curr
            .tenant_last_access_time
            .contains_key(tenant_id.as_ref())
        {
            let epoch = get_epoch();
            curr.tenant_last_access_time
                .insert(Arc::clone(&tenant_id), epoch);
        }

        // Build result from original input using char count
        take_chars(text, matched_chars)
    }

    /// Return the list of tenants for which this node is a leaf.
    /// A tenant is a leaf at this node if no children have that tenant.
    fn leaf_of(node: &NodeRef) -> Vec<TenantId> {
        let mut candidates: HashMap<TenantId, bool> = node
            .tenant_last_access_time
            .iter()
            .map(|entry| (Arc::clone(entry.key()), true))
            .collect();

        for child in &node.children {
            for tenant in &child.value().tenant_last_access_time {
                // Mark as non-leaf if any child has this tenant
                candidates.insert(Arc::clone(tenant.key()), false);
            }
        }

        candidates
            .into_iter()
            .filter(|(_, is_leaf)| *is_leaf)
            .map(|(tenant, _)| tenant)
            .collect()
    }

    /// Evict cache entries until the tree-wide size
    /// ([`Self::total_char_size`]) is at or under `max_size`.
    ///
    /// The budget is shared across all tenants of this tree: eviction triggers
    /// on the tree-wide total (no single tenant has to exceed anything) and
    /// removes leaves in LRU order across tenants, least recently used first.
    pub fn evict_tenant_by_size(&self, max_size: usize) {
        if self.total_char_size() <= max_size {
            return;
        }

        // Collect leaves across all tenants
        let mut stack = vec![Arc::clone(&self.root)];
        let mut pq = BinaryHeap::new();

        while let Some(curr) = stack.pop() {
            for child in &curr.children {
                stack.push(Arc::clone(child.value()));
            }

            // Root is never eligible for eviction
            if Arc::ptr_eq(&curr, &self.root) {
                continue;
            }

            // Add leaves to priority queue
            for tenant in Tree::leaf_of(&curr) {
                if let Some(timestamp) = curr.tenant_last_access_time.get(tenant.as_ref()) {
                    pq.push(Reverse(EvictionEntry {
                        timestamp: *timestamp,
                        tenant: Arc::clone(&tenant),
                        node: Arc::clone(&curr),
                    }));
                }
            }
        }

        // Process eviction until the tree-wide total obeys the budget
        while self.total_char_size() > max_size {
            let Some(Reverse(entry)) = pq.pop() else {
                break;
            };
            let EvictionEntry { tenant, node, .. } = entry;

            // Root is never eligible for eviction (re-enters via promotion)
            if Arc::ptr_eq(&node, &self.root) {
                continue;
            }

            // Verify this node is still a leaf for this tenant (may have changed)
            // A node is a leaf for a tenant if no children have that tenant
            let is_still_leaf = node.tenant_last_access_time.contains_key(tenant.as_ref())
                && !node.children.iter().any(|child| {
                    child
                        .value()
                        .tenant_last_access_time
                        .contains_key(tenant.as_ref())
                });
            if !is_still_leaf {
                continue;
            }

            // Remove tenant from node, and decrement by what it held there
            let node_len = self.remove_tenant_from_node(&node, &tenant);
            self.sub_tenant_chars(&tenant, node_len);

            // Get parent reference outside of the borrow scope
            // Use Weak::upgrade() to get a strong reference if the parent still exists
            let parent_opt = node.parent.read().as_ref().and_then(Weak::upgrade);

            // Detach the node once it is empty (`detach_if_empty` repeats the
            // checks under the parent's shard lock).
            if node.is_empty() {
                if let Some(ref parent) = parent_opt {
                    self.detach_if_empty(parent, &node);
                }
            }

            // If parent has this tenant and no other children have it,
            // parent becomes a new leaf - add to priority queue
            if let Some(ref parent) = parent_opt {
                if parent.tenant_last_access_time.contains_key(tenant.as_ref()) {
                    let has_child_with_tenant = parent.children.iter().any(|child| {
                        child
                            .value()
                            .tenant_last_access_time
                            .contains_key(tenant.as_ref())
                    });

                    if !has_child_with_tenant {
                        // Add parent to priority queue as new leaf
                        if let Some(timestamp) = parent.tenant_last_access_time.get(tenant.as_ref())
                        {
                            pq.push(Reverse(EvictionEntry {
                                timestamp: *timestamp,
                                tenant: Arc::clone(&tenant),
                                node: Arc::clone(parent),
                            }));
                        }
                    }
                }
            }
        }

        // An entry whose node left without passing `forget_hash` (a record
        // that crossed the node's detach) leaves here, so the map never
        // outgrows the tree's hashed nodes by more than one eviction pass.
        self.hashed.retain(|_, node| node.strong_count() > 0);
    }

    pub fn get_tenant_char_count(&self) -> HashMap<String, usize> {
        self.tenant_char_count
            .iter()
            .map(|entry| (entry.key().to_string(), *entry.value()))
            .collect()
    }

    pub fn get_used_size_per_tenant(&self) -> HashMap<String, usize> {
        // perform a DFS to traverse all nodes and calculate the total size used by each tenant

        let mut used_size_per_tenant: HashMap<String, usize> = HashMap::new();
        let mut stack = vec![Arc::clone(&self.root)];

        while let Some(curr) = stack.pop() {
            // Use cached char count instead of chars().count()
            let node_size = curr.text.read().char_count() + self.weight_of(&curr);

            for tenant in &curr.tenant_last_access_time {
                let size = used_size_per_tenant
                    .entry(tenant.key().to_string())
                    .or_insert(0);
                *size += node_size;
            }

            for child in &curr.children {
                stack.push(Arc::clone(child.value()));
            }
        }

        used_size_per_tenant
    }

    /// Evict entries for a specific tenant to reduce to max_chars.
    pub fn evict_by_tenant(&self, tenant: &TenantId, max_chars: usize) {
        let current_count = self.tenant_char_count.get(tenant).map(|v| *v).unwrap_or(0);

        if current_count <= max_chars {
            return;
        }

        // Use existing eviction logic by temporarily setting a target
        // We need to evict (current_count - max_chars) chars
        self.evict_tenant_entries(tenant, current_count - max_chars);
    }

    /// Remove a tenant from all nodes in the tree (including root), detach
    /// nodes the removal emptied, and drop the tenant's char-count entry
    /// once it reads zero. Used for mesh eviction propagation and worker
    /// removal — size-based eviction never fires for a tenant whose count no
    /// longer grows.
    ///
    /// Inserts for the tenant may run beside the purge, so its count is
    /// debited by what each removal took out, as eviction debits, and is
    /// never dropped whole: a count dropped whole left a node attached or
    /// split off meanwhile standing uncounted. While the count reads
    /// above zero behind a pass, the purge walks the whole tree again,
    /// `PURGE_PASSES` passes at most, until a walk finds no node: a split
    /// by another tenant may have handed the tenant's prefix to a node
    /// the walk never saw. A node a split makes in the last pass between
    /// the walk and its child's removal stays the tenant's, counted, until
    /// its next purge. An insert counts a node ahead of attaching the tenant
    /// to it (see `attach_counted`), so that count is written when the purge
    /// takes the ownership. What can still drift is a count with no node
    /// behind it where a merge or a restore attached the node ahead of the
    /// walk and counts behind the debit. Such a count stays with the
    /// tenant's entry.
    pub fn remove_tenant_all(&self, tenant_id: &TenantId) {
        let expected_chars = self.tenant_char_size(tenant_id);

        // collect_tenant_nodes skips root (root is never LRU-evicted),
        // but global removal must include it.
        self.remove_tenant_from_node(&self.root, tenant_id);
        if expected_chars == 0 {
            self.drop_count_at_zero(tenant_id);
            return;
        }

        let mut nodes: Vec<(NodeRef, u64)> = Vec::new();
        Self::collect_tenant_nodes_pruned(&self.root, tenant_id, &mut nodes);

        // Normal inserts attach a tenant to every ancestor, allowing the
        // pruned walk above to skip unrelated subtrees. Older snapshots and
        // targeted eviction may not preserve that prefix-closed invariant;
        // the maintained byte count detects that shape and falls back to the
        // complete walk for correctness.
        let collected_chars: usize = nodes
            .iter()
            .map(|(node, _)| node.text.read().char_count() + NODE_WEIGHT)
            .sum();
        if collected_chars != expected_chars {
            nodes.clear();
            self.collect_tenant_nodes(&self.root, tenant_id, &mut nodes);
        }
        let mut passes = 1;
        loop {
            let mut removed = 0;
            for (node, _) in &nodes {
                removed += self.remove_tenant_from_node(node, tenant_id);
                self.detach_empty_ancestors(node);
            }
            self.sub_tenant_chars(tenant_id, removed);
            // Another tenant's insert that split a node between the walk and
            // that node's removal left the tenant's prefix on a node the walk
            // never saw, under ancestors this pass cleared: the count still
            // holds it, and only the complete walk reaches it.
            if passes == Self::PURGE_PASSES || self.tenant_char_size(tenant_id) == 0 {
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
    }

    /// The passes one purge makes at most: its first, and one more for each
    /// pass that ends with the tenant's count above zero. The first pass
    /// walks the tree twice where its pruned walk and the count disagree.
    const PURGE_PASSES: usize = 3;

    /// Drops a tenant's count entry where it reads zero, and only there: an
    /// insert may have counted since the entry was last read.
    fn drop_count_at_zero(&self, tenant_id: &TenantId) {
        self.tenant_char_count
            .remove_if(tenant_id, |_, count| *count == 0);
    }

    /// Fast tenant walk for the common prefix-closed ownership shape. If a
    /// child does not contain the tenant, none of its descendants can contain
    /// it either, so the entire unrelated subtree can be skipped.
    fn collect_tenant_nodes_pruned(
        node: &NodeRef,
        tenant_id: &TenantId,
        result: &mut Vec<(NodeRef, u64)>,
    ) {
        // A stack, not recursion: a path is as deep as the texts inserted
        // along it nest, and a frame per level would overflow the thread.
        let mut stack = vec![Arc::clone(node)];
        while let Some(node) = stack.pop() {
            for child in &node.children {
                let child = child.value();
                let Some(ts) = child.tenant_last_access_time.get(tenant_id) else {
                    continue;
                };
                result.push((Arc::clone(child), *ts));
                drop(ts);
                stack.push(Arc::clone(child));
            }
        }
    }

    /// Detach `node` from its parent when it has no tenants and no children
    /// (the `evict_tenant_by_size` empty-node rule), walking up so ancestors
    /// emptied by the detach are removed too. The root (no parent) is never
    /// detached.
    fn detach_empty_ancestors(&self, node: &NodeRef) {
        let mut current = Arc::clone(node);
        while current.is_empty() {
            let Some(parent) = current.parent.read().as_ref().and_then(Weak::upgrade) else {
                break;
            };
            self.detach_if_empty(&parent, &current);
            current = parent;
        }
    }

    /// Remove `node` from `parent`'s children, only while the parent still holds
    /// this exact node under its first char and the node is still empty. The
    /// children map is concurrent: an insert can install a split's prefix node
    /// under the same char after the caller's emptiness check, and the fused
    /// walk's insert replay attaches a tenant to this very node under this
    /// entry's shard read guard once it has confirmed the edge (see
    /// `match_and_insert_dyn`), as an insert splices a suffix below this node
    /// (see `insert_from`). Removing the key unconditionally would drop that
    /// live replacement, or a node whose tenant was just credited for it, with
    /// every descendant it owns: the index silently shrinks or the credit leaks.
    /// `remove_if` evaluates the predicate under the shard lock, so the checks
    /// and the removal cannot be split. The first char is read before the entry
    /// is taken: a split writes this node's text while it holds the parent's
    /// entry, the reverse order. A node that left the tree takes its path
    /// hash's entry with it.
    fn detach_if_empty(&self, parent: &NodeRef, node: &NodeRef) {
        let first_char = node.text.read().first_char();
        if let Some(first_char) = first_char {
            let detached = parent
                .children
                .remove_if(&first_char, |_, child| {
                    Arc::ptr_eq(child, node) && child.is_empty()
                })
                .is_some();
            if detached {
                self.forget_hash(node);
            }
        }
    }

    /// Evict a specific number of chars for a tenant using LRU ordering.
    fn evict_tenant_entries(&self, tenant_id: &TenantId, chars_to_evict: usize) {
        if chars_to_evict == 0 {
            return;
        }

        let mut evicted = 0;

        // Collect nodes with timestamps for LRU eviction
        let mut nodes_with_time: Vec<(NodeRef, u64)> = Vec::new();
        self.collect_tenant_nodes(&self.root, tenant_id, &mut nodes_with_time);

        // Sort by timestamp (oldest first)
        nodes_with_time.sort_by_key(|(_, ts)| *ts);

        for (node, _) in nodes_with_time {
            if evicted >= chars_to_evict {
                break;
            }

            evicted += self.remove_tenant_from_node(&node, tenant_id);
        }

        // Update tenant char count and tree-wide total
        self.sub_tenant_chars(tenant_id, evicted);
    }

    fn collect_tenant_nodes(
        &self,
        node: &NodeRef,
        tenant_id: &TenantId,
        result: &mut Vec<(NodeRef, u64)>,
    ) {
        // A stack, not recursion, as in `collect_tenant_nodes_pruned`.
        let mut stack = vec![Arc::clone(node)];
        while let Some(node) = stack.pop() {
            // Skip root node as it should never be evicted
            if !Arc::ptr_eq(&node, &self.root) {
                if let Some(ts) = node.tenant_last_access_time.get(tenant_id) {
                    result.push((Arc::clone(&node), *ts));
                }
            }
            let start = stack.len();
            for child in &node.children {
                stack.push(Arc::clone(child.value()));
            }
            // Popped in map order, as the recursion took them: the eviction
            // by tenant sorts by time with a stable sort, so equal times keep
            // this order.
            stack[start..].reverse();
        }
    }

    /// Removes a tenant's ownership of a node and returns the size it held
    /// there, the node's chars and its weight, zero where it held none.
    ///
    /// The ownership leaves and the length is read under one `text` read
    /// guard, as a replay credits it: a split truncates the node and clones
    /// its tenant map in one `text` write section, so it hands the tenant's
    /// prefix to the new node with its count, or it runs behind both steps.
    /// Read apart, a split between the two left the count off by the prefix:
    /// high where the length was read behind the removal, short where it was
    /// read ahead.
    fn remove_tenant_from_node(&self, node: &NodeRef, tenant_id: &TenantId) -> usize {
        let text = node.text.read();
        if node.tenant_last_access_time.remove(tenant_id).is_none() {
            return 0;
        }
        text.char_count() + self.weight_of(node)
    }

    /// A tenant's share of [`Self::total_char_size`].
    pub fn tenant_char_size(&self, tenant: &TenantId) -> usize {
        self.tenant_char_count.get(tenant).map(|v| *v).unwrap_or(0)
    }

    /// Tree-wide size (sum of per-tenant counts): for each tenant the
    /// characters of the nodes it stands on plus 1,024 for each of them.
    pub fn total_char_size(&self) -> usize {
        self.total_char_count.load(Ordering::Relaxed)
    }

    /// What `node` counts beside its characters for each tenant on it. The
    /// root is one node whatever the tree holds: it counts nothing.
    fn weight_of(&self, node: &NodeRef) -> usize {
        if Arc::ptr_eq(node, &self.root) {
            0
        } else {
            NODE_WEIGHT
        }
    }

    /// Fold `chars` into a tenant's count and the tree-wide total.
    fn add_tenant_chars(&self, tenant_id: &TenantId, chars: usize) {
        if chars == 0 {
            return;
        }
        self.tenant_char_count
            .entry(Arc::clone(tenant_id))
            .and_modify(|count| *count += chars)
            .or_insert(chars);
        self.total_char_count.fetch_add(chars, Ordering::Relaxed);
    }

    /// Attach `tenant_id` to `node` where it does not stand there yet, and
    /// count `size` for it. The count is written ahead of the ownership and
    /// taken back where another insert attached the tenant first: a removal
    /// that takes the ownership finds its count written, so the debit is
    /// whole and no count is left with no node behind it.
    fn attach_counted(&self, node: &NodeRef, tenant_id: &TenantId, size: usize) {
        if node
            .tenant_last_access_time
            .contains_key(tenant_id.as_ref())
        {
            return;
        }
        self.add_tenant_chars(tenant_id, size);
        if !node.attach_tenant_if_absent(tenant_id, 0) {
            self.sub_tenant_chars(tenant_id, size);
            // A removal of the tenant that ran since the count was written
            // took it off the root and found the row above zero, so the row
            // leaves at zero, as it does behind a removal. An eviction never
            // takes the root and keeps a zero row: the tenant stays registered.
            if !self
                .root
                .tenant_last_access_time
                .contains_key(tenant_id.as_ref())
            {
                self.drop_count_at_zero(tenant_id);
            }
        }
    }

    /// Subtract evicted `chars` from a tenant's count and the tree-wide
    /// total, clamped to the tenant's current count so the two stay in sync.
    fn sub_tenant_chars(&self, tenant_id: &TenantId, chars: usize) {
        if chars == 0 {
            return;
        }
        if let Some(mut count) = self.tenant_char_count.get_mut(tenant_id.as_ref()) {
            let removed = chars.min(*count);
            *count -= removed;
            self.total_char_count.fetch_sub(removed, Ordering::Relaxed);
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
        // Clear root's children
        self.root.children.clear();
        between_children_and_tenants();
        // Clear root's tenant timestamps (except keep structure)
        self.root.tenant_last_access_time.clear();
        // Clear tenant char counts
        self.tenant_char_count.clear();
        self.total_char_count.store(0, Ordering::Relaxed);
        self.hashed.clear();
        // Reset root text
        *self.root.text.write() = NodeText::new(String::new());
        // Advance after clearing root so iterators created concurrently never
        // observe pre-clear entries as valid after clear() returns.
        self.clear_epoch.fetch_add(1, Ordering::Release);
    }

    fn append_subtree(root: &NodeRef, is_last: bool, result: &mut String) {
        use std::fmt::Write as _;

        let mut prefix = String::new();
        let mut stack: Vec<(NodeRef, bool, usize)> = vec![(Arc::clone(root), is_last, 0)];

        while let Some((node, is_last, prefix_len)) = stack.pop() {
            prefix.truncate(prefix_len);
            result.push_str(&prefix);
            result.push_str(if is_last { "└── " } else { "├── " });

            let node_text = node.text.read();
            let _ = write!(result, "'{}' [", node_text.as_str());
            drop(node_text);

            let mut tenant_info = Vec::new();
            for entry in &node.tenant_last_access_time {
                let tenant_id = entry.key();
                let epoch = entry.value();
                tenant_info.push(format!("{tenant_id} | epoch:{epoch}"));
            }

            result.push_str(&tenant_info.join(", "));
            result.push_str("]\n");

            // Clone children before descending so no shard guard stays live.
            let children: Vec<NodeRef> = node
                .children
                .iter()
                .map(|entry| Arc::clone(entry.value()))
                .collect();
            let child_count = children.len();
            if child_count > 0 {
                prefix.push_str(if is_last { "    " } else { "│   " });
                let child_prefix_len = prefix.len();
                for (i, child) in children.into_iter().enumerate().rev() {
                    let is_last_child = i == child_count - 1;
                    stack.push((child, is_last_child, child_prefix_len));
                }
            }
        }
    }

    #[expect(
        clippy::print_stdout,
        reason = "diagnostic method intended for debugging and test output"
    )]
    pub fn pretty_print(&self) {
        if self.root.children.is_empty() {
            return;
        }

        let mut result = String::new();
        let children: Vec<NodeRef> = self
            .root
            .children
            .iter()
            .map(|entry| Arc::clone(entry.value()))
            .collect();
        let child_count = children.len();

        for (i, child) in children.iter().enumerate() {
            let is_last = i == child_count - 1;
            Tree::append_subtree(child, is_last, &mut result);
        }

        println!("{result}");
    }

    /// Create a compact snapshot of the tree for mesh synchronization.
    ///
    /// Walks the tree depth-first (pre-order) and emits each node's edge
    /// label + tenant list.  Shared prefixes are stored once — a tree
    /// with 2048 entries sharing 80% prefixes serializes to ~2-4 MB
    /// instead of ~40 MB as flat insert operations.
    ///
    /// # Concurrency
    ///
    /// This traversal is NOT atomic — concurrent `insert_text` calls may
    /// split or replace nodes during the walk.  The per-node DashMap and
    /// RwLock guards ensure individual reads are safe, but the snapshot
    /// may reflect a mix of pre-split and post-split state.  This is
    /// acceptable for mesh sync (eventual consistency).
    pub fn snapshot(&self) -> TreeSnapshot {
        let mut nodes = Vec::new();
        let mut stack = vec![Arc::clone(&self.root)];
        let mut children: Vec<(char, NodeRef)> = Vec::new();

        while let Some(node) = stack.pop() {
            let edge = node.text.read().as_str().to_string();

            let tenants: Vec<(String, u64)> = node
                .tenant_last_access_time
                .iter()
                .map(|entry| (entry.key().to_string(), *entry.value()))
                .collect();

            // Capture children before writing child_count so the count matches visited nodes.
            children.clear();
            children.extend(
                node.children
                    .iter()
                    .map(|entry| (*entry.key(), entry.value().clone())),
            );
            children.sort_by_key(|(c, _)| *c);

            nodes.push(SnapshotNode {
                edge,
                tenants,
                child_count: children.len() as u32,
            });

            // Reverse so stack pop visits children in ascending char order.
            for (_, child) in children.drain(..).rev() {
                stack.push(child);
            }
        }

        TreeSnapshot { nodes }
    }

    /// Lazily walk the tree in pre-order, yielding each node's
    /// `(prefix, [(tenant, epoch)])` pair without materializing
    /// the full tree as a single buffer. Empty-tenant nodes are
    /// skipped (they're routing intermediates, not real entries).
    /// Children are visited in deterministic char-sorted order so
    /// callers paging the iterator can resume by re-running and
    /// skipping the first N items if the tree is unchanged.
    ///
    /// Like [`Tree::snapshot`], the walk is not atomic — concurrent
    /// `insert_text` may split or replace nodes mid-walk; the
    /// iterator may then reflect a mix of pre- and post-split
    /// state. Acceptable for mesh sync (eventual consistency).
    pub fn iter_entries(&self) -> EntriesIter {
        EntriesIter::new(self)
    }
}

/// Bounded retries for [`path_from_root_status`] when an active [`Tree::merge_tree`]
/// leaves a link unresolved across a hop without changing `(parent, first_char)`.
const MAX_PATH_REBUILD_RETRIES: usize = 8;

/// Outcome of walking parent pointers from a node back to `root`.
#[derive(Debug, PartialEq, Eq)]
enum PathLookup {
    /// Node and every ancestor are still attached to `root`.
    Found(String),
    /// Node or an ancestor was confirmed detached or replaced.
    Detached,
    /// An active `merge_tree` exhausted the bounded merge-transition retry
    /// budget without confirming detachment.
    RetryExhausted,
}

/// Reconstruct and verify the root-to-`node` text by walking parent pointers
/// upward and confirming `parent.children` still points to each node via
/// `Arc::ptr_eq`. Retries only the affected hop when a concurrent split
/// reparents `current` (bounded by the path's finite character length); uses a
/// bounded retry budget for unresolved active-merge transitions and returns
/// [`PathLookup::Detached`] immediately when a merge-idle hop confirms
/// detachment or replacement.
fn path_from_root_status(
    root: &NodeRef,
    node: &NodeRef,
    active_merges: &AtomicUsize,
    merge_epoch: &AtomicU64,
) -> PathLookup {
    #[cfg(test)]
    let max_merge_retries = PATH_LOOKUP_RETRY_OVERRIDE
        .with(std::cell::Cell::take)
        .unwrap_or(MAX_PATH_REBUILD_RETRIES);
    #[cfg(not(test))]
    let max_merge_retries = MAX_PATH_REBUILD_RETRIES;

    if max_merge_retries == 0 {
        return PathLookup::RetryExhausted;
    }

    let mut edges: Vec<String> = Vec::new();
    let mut current = Arc::clone(node);
    let mut merge_retries = 0usize;
    while !Arc::ptr_eq(&current, root) {
        let merge_epoch_before = merge_epoch.load(Ordering::Acquire);
        let merge_idle_before = active_merges.load(Ordering::Acquire) == 0;
        let (first_char, parent) = {
            let text = current.text.read();
            let Some(parent) = current.parent.read().as_ref().and_then(Weak::upgrade) else {
                return PathLookup::Detached;
            };
            let Some(first_char) = text.first_char() else {
                return PathLookup::Detached;
            };
            (first_char, parent)
        };
        // Lock order matches `insert_from`: `parent.children` read guard then
        // `current.text.read()` -> `current.parent.read()`.
        let edge = parent
            .children
            .get(&first_char)
            .filter(|child| Arc::ptr_eq(child.value(), &current))
            .and_then(|_| {
                let text = current.text.read();
                node_parent_is(&current, &parent).then(|| text.as_str().to_string())
            });
        let Some(edge) = edge else {
            // When no `merge_tree` is active across this hop, the only
            // split writer is `insert_from`, which updates `current.parent`
            // while holding `parent.children.entry(first_char)`. Thus an
            // unchanged `(parent, first_char)` link proves `current` was
            // detached or replaced rather than split.
            let same_link = {
                let text = current.text.read();
                text.first_char() == Some(first_char) && node_parent_is(&current, &parent)
            };
            let merge_idle = merge_idle_before
                && active_merges.load(Ordering::Acquire) == 0
                && merge_epoch.load(Ordering::Acquire) == merge_epoch_before;
            if same_link {
                if merge_idle {
                    return PathLookup::Detached;
                }
                merge_retries += 1;
                if merge_retries >= max_merge_retries {
                    return PathLookup::RetryExhausted;
                }
            }
            // Retry only this hop: verified edges below `current` remain valid
            // because splits only shorten `current` and insert a parent above it.
            std::thread::yield_now();
            continue;
        };
        edges.push(edge);
        current = parent;
    }
    let mut path = String::with_capacity(edges.iter().map(String::len).sum());
    for edge in edges.iter().rev() {
        path.push_str(edge);
    }
    PathLookup::Found(path)
}

/// Convenience wrapper returning `Some(path)` only when `node` was verified
/// attached to `root`.
fn path_from_root(
    root: &NodeRef,
    node: &NodeRef,
    active_merges: &AtomicUsize,
    merge_epoch: &AtomicU64,
) -> Option<String> {
    match path_from_root_status(root, node, active_merges, merge_epoch) {
        PathLookup::Found(path) => Some(path),
        PathLookup::Detached | PathLookup::RetryExhausted => None,
    }
}

/// Iterator yielded by [`Tree::iter_entries`]. Owns `Arc<Node>`
/// clones for the path it's currently inside so it survives
/// across awaits or any temporary release of `&Tree`.
pub struct EntriesIter {
    /// Root retained while the walk is active; released once exhausted or cleared.
    root: Option<NodeRef>,
    /// Shared clear counter captured at iterator creation.
    clear_epoch: Arc<AtomicU64>,
    expected_clear_epoch: u64,
    /// Shared merge activity counters observed per frame.
    active_merges: Arc<AtomicUsize>,
    merge_epoch: Arc<AtomicU64>,
    /// DFS frame stack. The top frame's `remaining_children` is
    /// the queue of children we still have to visit at the
    /// current depth.
    stack: Vec<EntryFrame>,
    /// Single mutable accumulated path-from-root across the traversal.
    path: String,
    /// Pre-staged emission (the root entry when non-empty).
    pending: Option<(String, Vec<(TenantId, u64)>)>,
}

struct EntryFrame {
    node: NodeRef,
    remaining_children: std::vec::IntoIter<NodeRef>,
    /// Byte length of `EntriesIter::path` at `node`.
    prefix_len: usize,
    /// Last idle `merge_epoch` at which `node` was verified reachable from root.
    verified_merge_epoch: u64,
}

impl EntriesIter {
    fn new(tree: &Tree) -> Self {
        let clear_epoch = Arc::clone(&tree.clear_epoch);
        let expected_clear_epoch = clear_epoch.load(Ordering::Acquire);
        let active_merges = Arc::clone(&tree.active_merges);
        let merge_epoch = Arc::clone(&tree.merge_epoch);
        let initial_merge_epoch = {
            let now = merge_epoch.load(Ordering::Acquire);
            if active_merges.load(Ordering::Acquire) == 0 {
                now
            } else {
                now.wrapping_sub(1)
            }
        };
        let root_tenants = snapshot_tenants(&tree.root);
        let pending = (!root_tenants.is_empty()).then(|| (String::new(), root_tenants));
        let children = collect_sorted_children(&tree.root);
        let stack = if children.is_empty() {
            Vec::new()
        } else {
            vec![EntryFrame {
                node: Arc::clone(&tree.root),
                remaining_children: children.into_iter(),
                prefix_len: 0,
                verified_merge_epoch: initial_merge_epoch,
            }]
        };
        let root = (pending.is_some() || !stack.is_empty()).then(|| Arc::clone(&tree.root));
        Self {
            root,
            clear_epoch,
            expected_clear_epoch,
            active_merges,
            merge_epoch,
            stack,
            path: String::new(),
            pending,
        }
    }

    /// Release all retained node and buffer state when iteration ends or resets.
    fn finish(&mut self) -> Option<(String, Vec<(TenantId, u64)>)> {
        self.pending = None;
        self.root = None;
        self.stack = Vec::new();
        self.path = String::new();
        None
    }
}

impl Iterator for EntriesIter {
    type Item = (String, Vec<(TenantId, u64)>);

    fn next(&mut self) -> Option<Self::Item> {
        if self.clear_epoch.load(Ordering::Acquire) != self.expected_clear_epoch {
            return self.finish();
        }
        let root = Arc::clone(self.root.as_ref()?);
        if let Some(entry) = self.pending.take() {
            return Some(entry);
        }
        loop {
            let Some((frame_node, mut frame_prefix_len, mut frame_merge_epoch, child)) =
                self.stack.last_mut().map(|frame| {
                    (
                        Arc::clone(&frame.node),
                        frame.prefix_len,
                        frame.verified_merge_epoch,
                        frame.remaining_children.next(),
                    )
                })
            else {
                return self.finish();
            };
            let Some(child) = child else {
                self.stack.pop();
                if let Some(parent_frame) = self.stack.last() {
                    if self.path.len() >= parent_frame.prefix_len
                        && self.path.is_char_boundary(parent_frame.prefix_len)
                    {
                        self.path.truncate(parent_frame.prefix_len);
                    }
                    continue;
                }
                return self.finish();
            };

            // Snapshot tenants and children before any frame or path rebuild so
            // purged empty leaves skip immediately without walking ancestors.
            let tenants = snapshot_tenants(&child);
            let grandchildren = collect_sorted_children(&child);
            if tenants.is_empty() && grandchildren.is_empty() {
                continue;
            }

            let mut frame_verified = true;
            let cur_merge_epoch = self.merge_epoch.load(Ordering::Acquire);
            if frame_merge_epoch != cur_merge_epoch
                && self.active_merges.load(Ordering::Acquire) == 0
            {
                if Arc::ptr_eq(&frame_node, &root) {
                    self.path.clear();
                    frame_prefix_len = 0;
                    if self.active_merges.load(Ordering::Acquire) == 0
                        && self.merge_epoch.load(Ordering::Acquire) == cur_merge_epoch
                    {
                        frame_merge_epoch = cur_merge_epoch;
                        if let Some(top) = self.stack.last_mut() {
                            top.prefix_len = 0;
                            top.verified_merge_epoch = cur_merge_epoch;
                        }
                    }
                } else {
                    match path_from_root_status(
                        &root,
                        &frame_node,
                        &self.active_merges,
                        &self.merge_epoch,
                    ) {
                        PathLookup::Found(rebuilt) => {
                            self.path = rebuilt;
                            frame_prefix_len = self.path.len();
                            if let Some(top) = self.stack.last_mut() {
                                top.prefix_len = frame_prefix_len;
                                if self.active_merges.load(Ordering::Acquire) == 0
                                    && self.merge_epoch.load(Ordering::Acquire) == cur_merge_epoch
                                {
                                    frame_merge_epoch = cur_merge_epoch;
                                    top.verified_merge_epoch = cur_merge_epoch;
                                }
                            }
                        }
                        PathLookup::Detached => {
                            self.stack.pop();
                            if let Some(parent_frame) = self.stack.last() {
                                if self.path.len() >= parent_frame.prefix_len
                                    && self.path.is_char_boundary(parent_frame.prefix_len)
                                {
                                    self.path.truncate(parent_frame.prefix_len);
                                }
                                continue;
                            }
                            return self.finish();
                        }
                        PathLookup::RetryExhausted => {
                            // Keep the frame and validate this queued child
                            // individually rather than discarding live siblings.
                            frame_verified = false;
                        }
                    }
                }
            }

            if frame_verified {
                if self.path.len() < frame_prefix_len
                    || !self.path.is_char_boundary(frame_prefix_len)
                {
                    match path_from_root_status(
                        &root,
                        &frame_node,
                        &self.active_merges,
                        &self.merge_epoch,
                    ) {
                        PathLookup::Found(rebuilt) => {
                            self.path = rebuilt;
                            frame_prefix_len = self.path.len();
                            if let Some(top) = self.stack.last_mut() {
                                top.prefix_len = frame_prefix_len;
                            }
                        }
                        PathLookup::Detached => {
                            self.stack.pop();
                            if let Some(parent_frame) = self.stack.last() {
                                if self.path.len() >= parent_frame.prefix_len
                                    && self.path.is_char_boundary(parent_frame.prefix_len)
                                {
                                    self.path.truncate(parent_frame.prefix_len);
                                }
                                continue;
                            }
                            return self.finish();
                        }
                        PathLookup::RetryExhausted => {
                            frame_verified = false;
                        }
                    }
                } else {
                    self.path.truncate(frame_prefix_len);
                }
            }

            let fast_path_allowed = frame_verified
                && self.active_merges.load(Ordering::Acquire) == 0
                && self.merge_epoch.load(Ordering::Acquire) == frame_merge_epoch;
            let (parent_matches, first_char) = if fast_path_allowed {
                let guard = child.text.read();
                let first_char = guard.first_char();
                let parent_matches = node_parent_is(&child, &frame_node);
                if parent_matches {
                    self.path.push_str(guard.as_str());
                }
                (parent_matches, first_char)
            } else {
                (false, None)
            };

            let live = match (parent_matches, first_char) {
                (true, Some(fc))
                    if self.active_merges.load(Ordering::Acquire) == 0
                        && self.merge_epoch.load(Ordering::Acquire) == frame_merge_epoch
                        && frame_node
                            .children
                            .get(&fc)
                            .is_some_and(|entry| Arc::ptr_eq(entry.value(), &child)) =>
                {
                    true
                }
                _ => match path_from_root(&root, &child, &self.active_merges, &self.merge_epoch) {
                    Some(rebuilt) => {
                        self.path = rebuilt;
                        true
                    }
                    None => false,
                },
            };
            if !live {
                if self.path.len() >= frame_prefix_len
                    && self.path.is_char_boundary(frame_prefix_len)
                {
                    self.path.truncate(frame_prefix_len);
                }
                continue;
            }

            let child_prefix_len = self.path.len();
            if !grandchildren.is_empty() {
                let child_merge_epoch = {
                    let now = self.merge_epoch.load(Ordering::Acquire);
                    if self.active_merges.load(Ordering::Acquire) == 0 && now == cur_merge_epoch {
                        now
                    } else {
                        now.wrapping_sub(1)
                    }
                };
                self.stack.push(EntryFrame {
                    node: child,
                    remaining_children: grandchildren.into_iter(),
                    prefix_len: child_prefix_len,
                    verified_merge_epoch: child_merge_epoch,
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

/// Guard keeping `active_merges` and `merge_epoch` paired across `merge_tree`.
struct MergeEpochGuard<'a> {
    active_merges: &'a AtomicUsize,
    merge_epoch: &'a AtomicU64,
}

impl Drop for MergeEpochGuard<'_> {
    fn drop(&mut self) {
        self.merge_epoch.fetch_add(1, Ordering::Release);
        self.active_merges.fetch_sub(1, Ordering::Release);
    }
}

struct RemoteNode {
    text: NodeText,
    tenants: FxHashMap<TenantId, u64>,
    last_tenant: Option<TenantId>,
    children: Vec<(char, usize)>,
}

fn snapshot_tenant_map(node: &NodeRef) -> FxHashMap<TenantId, u64> {
    node.tenant_last_access_time
        .iter()
        .map(|entry| (Arc::clone(entry.key()), *entry.value()))
        .collect()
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
    let mut children: Vec<(char, NodeRef)> = node
        .children
        .iter()
        .map(|entry| (*entry.key(), entry.value().clone()))
        .collect();
    children.sort_by_key(|(c, _)| *c);
    children.into_iter().map(|(_, n)| n).collect()
}

impl Tree {
    /// Reconstruct a tree from a snapshot.
    ///
    /// The snapshot must be in pre-order (parent before children) with
    /// `child_count` fields indicating tree structure.
    pub fn from_snapshot(snapshot: &TreeSnapshot) -> Self {
        let tree = Tree::new();
        if snapshot.nodes.is_empty() {
            return tree;
        }

        let nodes = &snapshot.nodes;
        let mut idx = 0usize;
        let root_children = tree.populate_restored_node(&tree.root, &nodes[idx]);
        idx += 1;

        let mut stack: Vec<(NodeRef, u32)> = Vec::new();
        if root_children > 0 {
            stack.push((Arc::clone(&tree.root), root_children));
        }

        while let Some((target, remaining)) = stack.last_mut() {
            if *remaining == 0 || idx >= nodes.len() {
                stack.pop();
                continue;
            }
            *remaining -= 1;

            let child_snap = &nodes[idx];
            let Some(first_char) = child_snap.edge.chars().next() else {
                Self::skip_snapshot_subtree(nodes, &mut idx);
                continue;
            };

            let child_node = Arc::new(Node {
                children: new_children_map(),
                text: RwLock::new(NodeText::empty()),
                tenant_last_access_time: new_tenant_map(),
                parent: RwLock::new(Some(Arc::downgrade(target))),
                last_tenant: RwLock::new(None),
                path_hash: AtomicU64::new(0),
            });

            // Duplicate first char replaces the already-restored earlier subtree; release its counts.
            if let Some(replaced) = target.children.insert(first_char, Arc::clone(&child_node)) {
                tree.release_tenant_counts(&replaced);
            }

            let child_count = tree.populate_restored_node(&child_node, child_snap);
            idx += 1;

            if child_count > 0 {
                stack.push((child_node, child_count));
            }
        }

        tree
    }

    fn populate_restored_node(&self, target: &NodeRef, snap_node: &SnapshotNode) -> u32 {
        // Set edge text
        *target.text.write() = NodeText::new(snap_node.edge.clone());

        // Set tenants
        let edge_chars = snap_node.edge.chars().count();
        for (tenant_str, epoch) in &snap_node.tenants {
            let tenant_id = intern_tenant(tenant_str);
            let listed_before = target
                .tenant_last_access_time
                .insert(Arc::clone(&tenant_id), *epoch)
                .is_some();

            // Track char counts: once a membership, also where the snapshot
            // lists a tenant twice on one node (the entry listed last stands).
            if !listed_before {
                self.add_tenant_chars(&tenant_id, edge_chars + self.weight_of(target));
            }
        }

        snap_node.child_count
    }

    fn skip_snapshot_subtree(nodes: &[SnapshotNode], idx: &mut usize) {
        let mut remaining = 1usize;
        while remaining > 0 && *idx < nodes.len() {
            remaining -= 1;
            let cc = nodes[*idx].child_count as usize;
            *idx += 1;
            remaining = remaining.saturating_add(cc);
        }
    }

    /// Merge a remote snapshot into this tree.
    ///
    /// Reconstructs the remote tree from the snapshot, then walks both
    /// trees iteratively, handling three cases for each child:
    /// 1. Exact edge match → descend into both subtrees
    /// 2. Local edge is prefix of remote → descend into local, continue with remainder
    /// 3. Shared prefix shorter than both → split local node, attach remote remainder
    pub fn merge_snapshot(&self, snapshot: &TreeSnapshot) {
        if snapshot.nodes.is_empty() {
            return;
        }
        // Reconstruct the remote tree, then merge tree-to-tree
        let remote_tree = Tree::from_snapshot(snapshot);
        self.merge_tree(&remote_tree);
    }

    /// Merge another tree into this tree.
    ///
    /// Walks both trees iteratively. At each node, merges tenant maps
    /// (remote wins on newer epoch) and reconciles children using the
    /// three-case edge comparison.
    pub fn merge_tree(&self, remote: &Tree) {
        let remote_nodes = Self::clone_remote_for_merge(&remote.root);
        self.active_merges.fetch_add(1, Ordering::AcqRel);
        self.merge_epoch.fetch_add(1, Ordering::Release);
        let _guard = MergeEpochGuard {
            active_merges: &self.active_merges,
            merge_epoch: &self.merge_epoch,
        };
        self.merge_nodes(&self.root, &remote_nodes);
    }

    fn clone_remote_for_merge(remote_root: &NodeRef) -> Vec<RemoteNode> {
        let (root_text, root_tenants, root_last_tenant) = {
            let text_guard = remote_root.text.read();
            let text = text_guard.clone_text();
            let tenants = snapshot_tenant_map(remote_root);
            let last_tenant = remote_root.last_tenant.read().clone();
            (text, tenants, last_tenant)
        };

        let mut nodes = vec![RemoteNode {
            text: root_text,
            tenants: root_tenants,
            last_tenant: root_last_tenant,
            children: Vec::new(),
        }];
        let mut parents = vec![0usize];
        let mut sources = vec![Arc::clone(remote_root)];
        let mut captured = Vec::new();

        // Pass 1: iterative BFS snapshot (parent < child) capturing each child under its parent's shard guard.
        let mut cursor = 0usize;
        while cursor < nodes.len() {
            captured.clear();
            captured.extend(sources[cursor].children.iter().map(|entry| {
                let key = *entry.key();
                let child = Arc::clone(entry.value());
                let text_guard = child.text.read();
                let text = text_guard.clone_text();
                let tenants = snapshot_tenant_map(&child);
                let last_tenant = child.last_tenant.read().clone();
                drop(text_guard);
                (key, child, text, tenants, last_tenant)
            }));
            captured.sort_by_key(|(key, _, _, _, _)| *key);
            let mut child_links = Vec::with_capacity(captured.len());
            for (key, child, text, tenants, last_tenant) in captured.drain(..) {
                let child_idx = nodes.len();
                nodes.push(RemoteNode {
                    text,
                    tenants,
                    last_tenant,
                    children: Vec::new(),
                });
                parents.push(cursor);
                sources.push(child);
                child_links.push((key, child_idx));
            }
            nodes[cursor].children = child_links;
            cursor += 1;
        }

        // Pass 2: top-down reconciliation. Pull up tenants attached to live ancestors
        // post-snapshot; drop evicted or ancestor-dropped tenants while keeping static gaps.
        let mut dropped_any = vec![false; nodes.len()];
        let mut cascaded_drops: Vec<FxHashSet<TenantId>> =
            (0..nodes.len()).map(|_| FxHashSet::default()).collect();
        let mut to_drop: Vec<TenantId> = Vec::new();
        let mut ancestor_fills: Vec<(usize, TenantId, u64)> = Vec::new();
        for i in 1..nodes.len() {
            let parent = parents[i];
            to_drop.clear();
            ancestor_fills.clear();
            for tid in nodes[i].tenants.keys() {
                if nodes[parent].tenants.contains_key(tid) {
                    continue;
                }
                if cascaded_drops[parent].contains(tid) {
                    to_drop.push(Arc::clone(tid));
                } else if let Some(parent_epoch) =
                    sources[parent].tenant_last_access_time.get(tid.as_ref())
                {
                    let mut chain = vec![(parent, *parent_epoch)];
                    drop(parent_epoch);
                    let mut ancestor = parent;
                    let mut can_pull = true;
                    while ancestor > 0 {
                        ancestor = parents[ancestor];
                        if nodes[ancestor].tenants.contains_key(tid) {
                            break;
                        }
                        if cascaded_drops[ancestor].contains(tid) {
                            can_pull = false;
                            break;
                        }
                        let Some(epoch) =
                            sources[ancestor].tenant_last_access_time.get(tid.as_ref())
                        else {
                            can_pull = false;
                            break;
                        };
                        chain.push((ancestor, *epoch));
                    }
                    if can_pull {
                        for (a, epoch) in chain {
                            ancestor_fills.push((a, Arc::clone(tid), epoch));
                        }
                    } else {
                        to_drop.push(Arc::clone(tid));
                    }
                } else if !sources[i]
                    .tenant_last_access_time
                    .contains_key(tid.as_ref())
                {
                    to_drop.push(Arc::clone(tid));
                }
            }
            for (ancestor, tid, epoch) in ancestor_fills.drain(..) {
                nodes[ancestor].tenants.insert(tid, epoch);
            }
            for tid in to_drop.drain(..) {
                nodes[i].tenants.remove(&tid);
                dropped_any[i] = true;
                cascaded_drops[i].insert(tid);
            }
        }

        // Pass 3: bottom-up prune of reconcile-emptied leaves and stale `last_tenant` cleanup.
        let mut pruned = vec![false; nodes.len()];
        for i in (0..nodes.len()).rev() {
            nodes[i].last_tenant = nodes[i]
                .last_tenant
                .take()
                .filter(|t| nodes[i].tenants.contains_key(t));
            if !nodes[i].children.is_empty() {
                let before = nodes[i].children.len();
                nodes[i]
                    .children
                    .retain(|&(_, child_idx)| !pruned[child_idx]);
                if nodes[i].children.len() < before {
                    dropped_any[i] = true;
                }
            }
            if i > 0
                && nodes[i].tenants.is_empty()
                && nodes[i].children.is_empty()
                && dropped_any[i]
            {
                pruned[i] = true;
            }
        }

        nodes
    }

    fn merge_nodes(&self, local_root: &NodeRef, remote_nodes: &[RemoteNode]) {
        enum PendingRemote {
            Children {
                node_idx: usize,
                next_child: usize,
            },
            Remainder {
                node_idx: usize,
                key: char,
                text: Option<NodeText>,
            },
        }

        struct MergeFrame {
            local: NodeRef,
            pending: PendingRemote,
        }

        self.merge_remote_tenants(local_root, &remote_nodes[0].tenants, || {
            local_root.text.read().char_count()
        });
        if remote_nodes[0].children.is_empty() {
            return;
        }

        let mut stack = vec![MergeFrame {
            local: Arc::clone(local_root),
            pending: PendingRemote::Children {
                node_idx: 0,
                next_child: 0,
            },
        }];

        while let Some(frame) = stack.last_mut() {
            let (rc, remote_idx, remainder_text) = match &mut frame.pending {
                PendingRemote::Children {
                    node_idx,
                    next_child,
                } => {
                    let Some(&(rc, child_idx)) = remote_nodes[*node_idx].children.get(*next_child)
                    else {
                        stack.pop();
                        continue;
                    };
                    *next_child += 1;
                    (rc, child_idx, None)
                }
                PendingRemote::Remainder {
                    node_idx,
                    key,
                    text,
                } => {
                    let Some(rem_text) = text.take() else {
                        stack.pop();
                        continue;
                    };
                    (*key, *node_idx, Some(rem_text))
                }
            };
            let local = Arc::clone(&frame.local);
            let remote_node = &remote_nodes[remote_idx];
            let remote_text = remainder_text.as_ref().unwrap_or(&remote_node.text);

            let mut cloned_graft: Option<(NodeRef, FxHashMap<TenantId, usize>)> = None;
            loop {
                match local.children.entry(rc) {
                    Entry::Vacant(entry) => {
                        if let Some((cloned, deltas)) = cloned_graft.take() {
                            for (tenant_id, chars) in deltas {
                                self.add_tenant_chars(&tenant_id, chars);
                            }
                            entry.insert(cloned);
                            break;
                        }
                        // Drop `entry` before cloning so the shard write lock covers only delta credit and insert.
                        drop(entry);
                        cloned_graft = Some(Self::clone_subtree_as(
                            remote_nodes,
                            remote_idx,
                            remote_text.clone_text(),
                            Some(&local),
                        ));
                    }
                    Entry::Occupied(mut entry) => {
                        let local_child = Arc::clone(entry.get());
                        let local_text = local_child.text.read();
                        let local_chars = local_text.char_count();
                        let remote_chars = remote_text.char_count();
                        let shared = shared_prefix_count(local_text.as_str(), remote_text.as_str());

                        if shared == local_chars && shared == remote_chars {
                            self.merge_remote_tenants(&local_child, &remote_node.tenants, || {
                                local_chars
                            });
                            drop(local_text);
                            drop(entry);

                            if !remote_node.children.is_empty() {
                                stack.push(MergeFrame {
                                    local: local_child,
                                    pending: PendingRemote::Children {
                                        node_idx: remote_idx,
                                        next_child: 0,
                                    },
                                });
                            }
                        } else if shared == local_chars {
                            self.merge_remote_tenants(&local_child, &remote_node.tenants, || {
                                local_chars
                            });
                            drop(local_text);
                            drop(entry);

                            let remote_remainder = advance_by_chars(remote_text.as_str(), shared);
                            if let Some(rem_first) = remote_remainder.chars().next() {
                                stack.push(MergeFrame {
                                    local: local_child,
                                    pending: PendingRemote::Remainder {
                                        node_idx: remote_idx,
                                        key: rem_first,
                                        text: Some(NodeText::new(remote_remainder.to_string())),
                                    },
                                });
                            }
                        } else {
                            // Hold `entry` across the split so readers never observe the truncated suffix under `rc`.
                            if shared == 0 {
                                drop(local_text);
                                drop(entry);
                                break;
                            }
                            let (split_text, local_remainder_text) =
                                local_text.split_at_char(shared);
                            drop(local_text);

                            let Some(local_remainder_first) = local_remainder_text.first_char()
                            else {
                                drop(entry);
                                break;
                            };

                            let mut local_child_text_write = local_child.text.write();
                            let split_node = Arc::new(Node {
                                children: new_children_map(),
                                text: RwLock::new(split_text),
                                tenant_last_access_time: local_child
                                    .tenant_last_access_time
                                    .clone(),
                                parent: RwLock::new(Some(Arc::downgrade(&local))),
                                last_tenant: RwLock::new(local_child.last_tenant.read().clone()),
                                path_hash: AtomicU64::new(0),
                            });
                            for t in &split_node.tenant_last_access_time {
                                self.add_tenant_chars(t.key(), NODE_WEIGHT);
                            }
                            self.merge_remote_tenants(&split_node, &remote_node.tenants, || shared);

                            split_node
                                .children
                                .insert(local_remainder_first, Arc::clone(&local_child));
                            *local_child.parent.write() = Some(Arc::downgrade(&split_node));
                            *local_child_text_write = local_remainder_text;
                            drop(local_child_text_write);

                            entry.insert(Arc::clone(&split_node));
                            drop(entry);

                            let remote_remainder = advance_by_chars(remote_text.as_str(), shared);
                            if let Some(rem_first) = remote_remainder.chars().next() {
                                stack.push(MergeFrame {
                                    local: split_node,
                                    pending: PendingRemote::Remainder {
                                        node_idx: remote_idx,
                                        key: rem_first,
                                        text: Some(NodeText::new(remote_remainder.to_string())),
                                    },
                                });
                            } else if !remote_node.children.is_empty() {
                                stack.push(MergeFrame {
                                    local: split_node,
                                    pending: PendingRemote::Children {
                                        node_idx: remote_idx,
                                        next_child: 0,
                                    },
                                });
                            }
                        }
                        break;
                    }
                }
            }
        }
    }

    /// Merge a remote node's tenants into `node`: a tenant the node does not
    /// carry is attached with the remote epoch and credited the node's edge
    /// (`edge_chars`, read only then); a tenant both carry keeps the newer
    /// epoch.
    fn merge_remote_tenants(
        &self,
        node: &NodeRef,
        remote_tenants: &FxHashMap<TenantId, u64>,
        edge_chars: impl Fn() -> usize,
    ) {
        for (tenant_id, &remote_epoch) in remote_tenants {
            let is_new = !node
                .tenant_last_access_time
                .contains_key(tenant_id.as_ref());

            let should_update = node
                .tenant_last_access_time
                .get(tenant_id.as_ref())
                .map(|local_epoch| remote_epoch > *local_epoch)
                .unwrap_or(true);

            if should_update {
                node.tenant_last_access_time
                    .insert(Arc::clone(tenant_id), remote_epoch);

                if is_new {
                    self.add_tenant_chars(tenant_id, edge_chars() + self.weight_of(node));
                }
            }
        }
    }

    /// Walk a subtree that a restore replaced and take its tenant char
    /// counts back out of the tree-level `tenant_char_count` map. A count
    /// left at zero leaves where the root does not list the tenant, as it
    /// does behind a removal.
    fn release_tenant_counts(&self, node: &NodeRef) {
        let mut stack = vec![Arc::clone(node)];
        while let Some(curr) = stack.pop() {
            let edge_chars = curr.text.read().char_count();
            for entry in &curr.tenant_last_access_time {
                let tenant_id = entry.key();
                self.sub_tenant_chars(tenant_id, edge_chars + NODE_WEIGHT);
                if !self
                    .root
                    .tenant_last_access_time
                    .contains_key(tenant_id.as_ref())
                {
                    self.drop_count_at_zero(tenant_id);
                }
            }
            for child_entry in &curr.children {
                stack.push(Arc::clone(child_entry.value()));
            }
        }
    }

    /// Deep-clone a private remote arena subtree and aggregate per-tenant size deltas.
    fn clone_subtree_as(
        remote_nodes: &[RemoteNode],
        root_idx: usize,
        root_text: NodeText,
        parent: Option<&NodeRef>,
    ) -> (NodeRef, FxHashMap<TenantId, usize>) {
        let mut deltas: FxHashMap<TenantId, usize> = FxHashMap::default();
        let build_node = |node: &RemoteNode,
                          text: NodeText,
                          parent_ref: Option<&NodeRef>,
                          deltas: &mut FxHashMap<TenantId, usize>|
         -> NodeRef {
            let chars = text.char_count();
            let tenant_map = new_tenant_map();
            for (tenant_id, &epoch) in &node.tenants {
                tenant_map.insert(Arc::clone(tenant_id), epoch);
                *deltas.entry(Arc::clone(tenant_id)).or_insert(0) += chars + NODE_WEIGHT;
            }
            Arc::new(Node {
                children: new_children_map(),
                text: RwLock::new(text),
                tenant_last_access_time: tenant_map,
                parent: RwLock::new(parent_ref.map(Arc::downgrade)),
                last_tenant: RwLock::new(node.last_tenant.clone()),
                path_hash: AtomicU64::new(0),
            })
        };

        let root_clone = build_node(&remote_nodes[root_idx], root_text, parent, &mut deltas);
        let mut stack = vec![(root_idx, Arc::clone(&root_clone))];
        while let Some((src_idx, dst)) = stack.pop() {
            for &(key, child_idx) in &remote_nodes[src_idx].children {
                let child = &remote_nodes[child_idx];
                let dst_child = build_node(child, child.text.clone_text(), Some(&dst), &mut deltas);
                dst.children.insert(key, Arc::clone(&dst_child));
                stack.push((child_idx, dst_child));
            }
        }

        (root_clone, deltas)
    }
}

impl RadixTree for Tree {
    type Key = str;
    type MatchResult = PrefixMatchResult;

    fn insert(&self, key: &Self::Key, tenant: &str) {
        self.insert_text(key, tenant);
    }

    fn prefix_match(&self, key: &Self::Key) -> Option<TenantId> {
        let result = self.match_prefix_with_counts(key);
        if result.matched_char_count > 0 {
            Some(result.tenant)
        } else {
            None
        }
    }

    fn prefix_match_with_counts(&self, key: &Self::Key) -> Self::MatchResult {
        self.match_prefix_with_counts(key)
    }

    fn evict(&self, tenant: &TenantId, max_units: usize) {
        self.evict_by_tenant(tenant, max_units);
    }

    fn tenant_size(&self, tenant: &TenantId) -> usize {
        self.tenant_char_size(tenant)
    }

    fn reset(&self) {
        self.clear();
    }
}

//  Unit tests
#[cfg(test)]
#[expect(clippy::print_stdout, reason = "test diagnostics")]
#[path = "../tests/unit/string_tree/tests.rs"]
mod tests;
