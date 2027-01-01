use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap, HashSet},
    hash::{BuildHasherDefault, Hasher},
    sync::{
        atomic::{fence, AtomicU32, AtomicU64, AtomicUsize, Ordering},
        Arc, Weak,
    },
};

use crossbeam_queue::SegQueue;
use crossbeam_utils::CachePadded;
use dashmap::{mapref::entry::Entry, DashMap};
use parking_lot::RwLock;
use rustc_hash::FxBuildHasher;

#[cfg(test)]
use super::common::MATCHED_TENANTS_CAP;
use super::{
    common::{
        acquire_leaf_state, credit_size_row, ensure_root_rows, intern_tenant, EvictGuard,
        MatchResult, NodeTenants, SizeKey, SizeMap, TenantBitset, TenantHashBuilder, TenantId,
        TenantKey, TenantsReadGuard, FIRST_STAMP, MAX_HIT_RETRIES,
    },
    RadixTree,
};
use crate::snapshot::{SnapshotNode, TreeSnapshot};

type NodeRef = Arc<Node>;

const ROOT_SHARD_COUNT: usize = 32;
const NODE_SHARD_COUNT: usize = 2;

/// Size a node counts per tenant beside its text's characters, since it holds its maps and header
/// whatever the text length.
pub(crate) const NODE_WEIGHT: usize = 1024;

#[inline]
fn new_children_map() -> DashMap<char, NodeRef, CharHasherBuilder> {
    DashMap::with_hasher_and_shard_amount(CharHasherBuilder::default(), NODE_SHARD_COUNT)
}

#[inline]
fn new_tenant_map() -> NodeTenants {
    NodeTenants::new()
}

/// Result of a prefix match: the tenant to route to, the matched and input character counts and
/// the tenants holding the matched prefix.
#[derive(Debug, Clone)]
pub struct PrefixMatchResult {
    pub tenant: TenantId,
    pub matched_char_count: usize,
    pub input_char_count: usize,
    /// Capped at `MATCHED_TENANTS_CAP`; every one holds the matched prefix. Empty when nothing
    /// matched.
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

#[derive(Default)]
struct CharHasher(u64);

impl Hasher for CharHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        if bytes.len() == 4 {
            let val = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            self.0 = (val as u64).wrapping_mul(0x9E3779B97F4A7C15);
            return;
        }
        for &byte in bytes {
            self.0 = self.0.wrapping_mul(0x100000001b3).wrapping_add(byte as u64);
        }
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.0 = (i as u64).wrapping_mul(0x9E3779B97F4A7C15);
    }
}

type CharHasherBuilder = BuildHasherDefault<CharHasher>;

#[derive(Clone, Copy)]
enum Naming<'t> {
    None,
    /// A request's own insert for this tenant, named later by [`Tree::take_ends`].
    Sent(&'t TenantKey),
    Newest(u64),
    UnlessNamed(u64),
}

/// The nodes requests' inserts ended at, pushed without a lock.
#[derive(Default)]
struct Ends {
    most: AtomicUsize,
    /// Grows by small blocks that a take frees: most models' trees keep few ends.
    log: Box<SegQueue<(Weak<Node>, TenantKey)>>,
    left_out: AtomicU64,
}

impl Ends {
    #[inline]
    fn push(&self, node: &NodeRef, tenant: &TenantKey) {
        let most = self.most.load(Ordering::Relaxed);
        if most == 0 {
            return;
        }
        if self.log.len() < most {
            let end = (Arc::downgrade(node), TenantKey::clone(tenant));
            self.log.push(end);
        } else {
            self.left_out.fetch_add(1, Ordering::Relaxed);
        }
        #[cfg(test)]
        tests::on_end_kept();
    }
}

#[inline]
fn advance_by_chars(s: &str, n: usize) -> &str {
    if n == 0 {
        return s;
    }
    if n >= s.len() {
        return "";
    }
    let bytes = s.as_bytes();
    if bytes[..n].is_ascii() {
        return &s[n..];
    }
    s.char_indices()
        .nth(n)
        .map(|(idx, _)| &s[idx..])
        .unwrap_or("")
}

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

macro_rules! hook {
    ($f:ident $(($($a:expr),*))?) => {{
        #[cfg(test)]
        tests::$f($($($a),*)?);
    }};
}

#[cfg(test)]
type TestHook = Box<dyn FnOnce()>;

#[cfg(test)]
thread_local! {
    static SPLIT_WALK_CHARS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CHILD_TENANT_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PATH_LOOKUP_RETRY_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    static MERGE_AFTER_CLONE_HOOK: std::cell::RefCell<Option<TestHook>> =
        const { std::cell::RefCell::new(None) };
    static BEFORE_LOOKUP_TOUCH_HOOK: std::cell::RefCell<Option<TestHook>> =
        const { std::cell::RefCell::new(None) };
}

#[derive(Debug)]
struct NodeText {
    text: String,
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

    #[inline]
    fn split_at_char(&self, char_idx: usize) -> (NodeText, NodeText) {
        if char_idx == 0 {
            return (NodeText::empty(), self.clone_text());
        }
        if char_idx >= self.char_count {
            return (self.clone_text(), NodeText::empty());
        }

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
static EPOCH_COUNTER: AtomicU64 = AtomicU64::new(FIRST_STAMP);

/// Get the next epoch value for LRU timestamp ordering.
/// Uses fetch_add for lock-free, monotonically increasing values.
/// Relaxed ordering is sufficient since we only need eventual consistency
/// for approximate LRU behavior.
#[inline]
fn get_epoch() -> u64 {
    EPOCH_COUNTER.fetch_add(1, Ordering::Relaxed)
}

/// Shared prefix-extension guard serialized against [`EvictGuard`].
struct ExtendGuard<'a>(&'a AtomicU32);
impl<'a> ExtendGuard<'a> {
    fn lock(node: &'a Node) -> Self {
        hook!(on_extend_lock(&node.leaf_state));
        acquire_leaf_state(&node.leaf_state);
        Self(&node.leaf_state)
    }
}
impl Drop for ExtendGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

struct Node {
    /// Children nodes indexed by first character.
    /// Using custom hasher optimized for char keys.
    children: DashMap<char, NodeRef, CharHasherBuilder>,
    /// Bumped under the child shard write lock before every insert, split publish, or detach.
    children_epoch: AtomicU64,
    text: RwLock<NodeText>,
    tenant_last_access_time: NodeTenants,
    parent: RwLock<Option<Weak<Node>>>,
    /// Parent `Arc<Node>` address for lock-free stale-edge checks (compared only, never dereferenced).
    parent_ptr: AtomicUsize,
    last_tenant: RwLock<Option<TenantKey>>,
    leaf_state: AtomicU32,
    /// Hash of the root-to-node path set by a hashed insert ending here; `0` when none did.
    path_hash: AtomicU64,
}

/// Takes children apart by a stack because the derived drop recurses one frame per level; a child
/// another holder keeps leaves its children to its own drop.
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
    #[inline(always)]
    fn tenants_of_hit(&self, named: &mut TenantKey) -> Vec<TenantId> {
        hook!(on_hit_gap);
        self.tenant_last_access_time.tenants_of_hit(named)
    }

    /// Raises `tenant`'s stamp to an `epoch` drawn before the call, or lowers a stamp ahead of the
    /// local clock to a fresh draw. A newer local stamp stays. False if `tenant` was not here.
    #[inline(always)]
    fn touch_drawn(&self, tenant: &TenantKey, epoch: u64) -> bool {
        hook!(on_touch_drawn);
        self.tenant_last_access_time
            .restamp_drawn(tenant, epoch, get_epoch)
    }

    /// Returns true when this call newly attached the tenant, the atomic winner under concurrency,
    /// so char accounting tied to it is exact.
    fn attach_tenant_if_absent(&self, tenant: &TenantKey, timestamp: u64) -> bool {
        self.tenant_last_access_time
            .upsert(tenant, timestamp, |_| {})
    }

    fn is_empty(&self) -> bool {
        self.children.is_empty() && self.tenant_last_access_time.is_empty()
    }
}

type ParentFilter<'a> = Option<(&'a NodeRef, &'a TenantHashMap<u64>)>;

const LOCK_CHUNK_BUDGET: usize = 16;

struct LockedMatch(NodeRef, TenantKey, Vec<TenantId>, bool, usize, bool);

const INLINE_PATH_CAP: usize = 8;
const OVERFLOW_INITIAL_CAP: usize = 16;

/// Stack-inline path for `match_and_insert_dyn`: `0..=8` hops stay inline; `9+` spill once at 16.
#[derive(Default)]
struct InlinePath {
    len: usize,
    nodes: [Option<NodeRef>; INLINE_PATH_CAP],
    keys: [char; INLINE_PATH_CAP],
    overflow: Vec<(NodeRef, char)>,
}

impl InlinePath {
    fn len(&self) -> usize {
        self.len
    }
    fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline(always)]
    fn node(&self, idx: usize) -> Option<&NodeRef> {
        if idx < INLINE_PATH_CAP {
            self.nodes[idx].as_ref()
        } else {
            self.overflow_node(idx)
        }
    }
    #[cold]
    #[inline(never)]
    fn overflow_node(&self, idx: usize) -> Option<&NodeRef> {
        self.overflow.get(idx - INLINE_PATH_CAP).map(|(n, _)| n)
    }
    fn key(&self, idx: usize) -> char {
        if idx < INLINE_PATH_CAP {
            self.keys[idx]
        } else {
            self.overflow[idx - INLINE_PATH_CAP].1
        }
    }
    fn parent<'a>(&'a self, root: &'a NodeRef, idx: usize) -> &'a NodeRef {
        idx.checked_sub(1)
            .and_then(|p| self.node(p))
            .unwrap_or(root)
    }
    #[inline(always)]
    fn last_node<'a>(&'a self, root: &'a NodeRef) -> &'a NodeRef {
        match self.len {
            1..=INLINE_PATH_CAP => self.nodes[self.len - 1].as_ref().unwrap_or(root),
            _ => self.overflow.last().map_or(root, |(n, _)| n),
        }
    }
    #[inline(always)]
    fn push(&mut self, node: NodeRef, key: char) {
        if self.len < INLINE_PATH_CAP {
            self.nodes[self.len] = Some(node);
            self.keys[self.len] = key;
            self.len += 1;
        } else {
            self.push_overflow(node, key);
        }
    }
    #[cold]
    #[inline(never)]
    fn push_overflow(&mut self, node: NodeRef, key: char) {
        if self.overflow.len() == self.overflow.capacity() {
            self.overflow
                .reserve(self.overflow.len().max(OVERFLOW_INITIAL_CAP));
        }
        self.overflow.push((node, key));
        self.len += 1;
    }
}

fn lost_on_parent(pf: ParentFilter<'_>, t: &TenantKey) -> bool {
    pf.is_some_and(|(p, pt)| pt.contains_key(t) && !p.tenant_last_access_time.contains_key(t))
}

/// A split re-parents a node in the same `text` write section that truncates it, so walkers check
/// this under their `text` read guard to reject a child seen through a stale edge.
#[inline]
fn node_parent_is(node: &NodeRef, parent: &NodeRef) -> bool {
    node.parent_ptr.load(Ordering::Acquire) == Arc::as_ptr(parent) as usize
}

pub struct Tree {
    root: NodeRef,
    tenant_char_count: SizeMap,
    total_char_count: AtomicUsize,
    /// The root is never named: the empty text ends there and every tenant holds it.
    hashed: DashMap<u64, Weak<Node>, FxBuildHasher>,
    clear_epoch: Arc<AtomicU64>,
    active_merges: Arc<AtomicUsize>,
    merge_epoch: Arc<AtomicU64>,
    /// Slots whose root tenant and size rows are present.
    root_tenants: TenantBitset,
    ends: Ends,
    quiesce: Box<MutationQuiesce>,
}

struct MutationQuiesce {
    mutations_started: CachePadded<AtomicU64>,
    mutations_finished: CachePadded<AtomicU64>,
    quiesce_waiters: CachePadded<AtomicUsize>,
    quiesce_lock: RwLock<()>,
}

struct MutationGuard<'a> {
    quiesce: &'a MutationQuiesce,
}

impl Drop for MutationGuard<'_> {
    fn drop(&mut self) {
        self.quiesce
            .mutations_finished
            .fetch_add(1, Ordering::Release);
    }
}

struct QuiesceWaitersGuard<'a> {
    quiesce: &'a MutationQuiesce,
}

impl Drop for QuiesceWaitersGuard<'_> {
    fn drop(&mut self) {
        self.quiesce.quiesce_waiters.fetch_sub(1, Ordering::SeqCst);
    }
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

#[inline]
fn shared_prefix_count(a: &str, b: &str) -> usize {
    shared_prefix_len(a, b).0
}

/// Common prefix of `a` and `b` as (chars, bytes); `#[inline]` outlines it across callers.
#[inline(always)]
fn shared_prefix_len(a: &str, b: &str) -> (usize, usize) {
    let a_bytes = a.as_bytes();
    let common_byte_len = common_byte_prefix(a_bytes, b.as_bytes());
    counted_prefix(a, &a_bytes[..common_byte_len])
}

/// `shared` (a byte prefix of `a`) as (chars, bytes); `#[inline]` outlines it across callers.
#[inline(always)]
fn counted_prefix(a: &str, shared: &[u8]) -> (usize, usize) {
    let common_byte_len = shared.len();
    if shared.is_ascii() {
        return (common_byte_len, common_byte_len);
    }
    // The two strings agree byte for byte up to the position, so their character boundaries
    // coincide there.
    let bytes = a.floor_char_boundary(common_byte_len);
    (a[..bytes].chars().count(), bytes)
}

/// `None` if `input` starts with `text`, else the shared byte prefix; inlined in the fused walk.
#[inline(always)]
fn partial_shared_prefix<'a>(input: &'a [u8], text: &[u8]) -> Option<&'a [u8]> {
    match input.split_at_checked(text.len()) {
        Some((head, _)) if head == text => None,
        Some((head, _)) => Some(&head[..first_differing_byte(head, text)]),
        None => {
            let text_head = &text[..input.len()];
            if input == text_head {
                Some(input)
            } else {
                Some(&input[..first_differing_byte(input, text_head)])
            }
        }
    }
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

/// `a` and `b` have one length and differ.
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
    // Thread-safe multi-tenant radix tree with node-level locks and leaf LRU eviction based on
    // tenant access time.

    pub fn new() -> Self {
        Tree {
            root: Arc::new(Node {
                children: DashMap::with_hasher_and_shard_amount(
                    CharHasherBuilder::default(),
                    ROOT_SHARD_COUNT,
                ),
                text: RwLock::new(NodeText::empty()),
                tenant_last_access_time: NodeTenants::new(),
                parent: RwLock::new(None),
                parent_ptr: AtomicUsize::new(0),
                last_tenant: RwLock::new(None),
                leaf_state: AtomicU32::new(0),
                path_hash: AtomicU64::new(0),
                children_epoch: AtomicU64::new(0),
            }),
            tenant_char_count: DashMap::with_hasher_and_shard_amount(
                TenantHashBuilder::default(),
                ROOT_SHARD_COUNT,
            ),
            total_char_count: AtomicUsize::new(0),
            hashed: DashMap::with_hasher(FxBuildHasher),
            clear_epoch: Arc::new(AtomicU64::new(0)),
            active_merges: Arc::new(AtomicUsize::new(0)),
            merge_epoch: Arc::new(AtomicU64::new(0)),
            root_tenants: TenantBitset::new(),
            ends: Ends::default(),
            quiesce: Box::new(MutationQuiesce {
                mutations_started: CachePadded::new(AtomicU64::new(0)),
                mutations_finished: CachePadded::new(AtomicU64::new(0)),
                quiesce_waiters: CachePadded::new(AtomicUsize::new(0)),
                quiesce_lock: RwLock::new(()),
            }),
        }
    }

    #[inline]
    fn enter_mutation(&self) -> MutationGuard<'_> {
        let q = &self.quiesce;
        while q.quiesce_waiters.load(Ordering::Acquire) != 0 {
            drop(q.quiesce_lock.read());
        }
        q.mutations_started.fetch_add(1, Ordering::SeqCst);
        MutationGuard { quiesce: q }
    }

    pub fn insert_text(&self, text: &str, tenant: &str) {
        self.insert_text_hashed(text, tenant, Naming::None);
    }

    /// Inserts `text` for `tenant` and names the node it ends at by `path_hash` (the caller's
    /// [`crate::hash_node_path`] of `text`) so that [`Self::insert_tenant_by_hash`] finds it.
    pub fn insert_text_with_hash(&self, text: &str, tenant: &str, path_hash: u64) {
        self.insert_text_hashed(text, tenant, Naming::Newest(path_hash));
    }

    /// Like [`Self::insert_text_with_hash`] for a path a peer repaired, but the end node takes
    /// `path_hash` only when it carries no hash yet, and an access at `stamp` (now for `None`)
    /// counts as no later one. `Some(0)` is older than any access: it renews nothing.
    pub fn insert_text_with_hash_unless_named(
        &self,
        text: &str,
        tenant: &str,
        path_hash: u64,
        stamp: Option<u64>,
    ) {
        self.insert_text_stamped(text, tenant, Naming::UnlessNamed(path_hash), stamp);
    }

    /// `false` when no live node carries the hash (evicted or never held); the caller then asks a
    /// peer for the text.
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

    /// Look up the live root-to-node text path and sorted `(tenant, epoch)` pairs for `path_hash`
    /// without walking the tree from the root.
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

    /// From here on keeps where each request's insert ended, about `most` between two takes.
    pub fn keep_ends(&self, most: usize) {
        self.ends.most.store(most, Ordering::Relaxed);
    }

    /// Names the node of every end kept since the last call by its path hash, hands `each` that
    /// hash and the tenant, and returns how many ends a full log left out. A path is hashed once
    /// in its node's life, on the caller's thread.
    pub fn take_ends(&self, mut each: impl FnMut(u64, &TenantId)) -> u64 {
        let log = &self.ends.log;
        for (node, tenant) in (0..log.len()).map_while(|_| log.pop()) {
            let held = |node: &NodeRef| node.tenant_last_access_time.contains_key(&tenant);
            let named = node
                .upgrade()
                .filter(held)
                .and_then(|node| self.name_of(&node));
            if let Some(path_hash) = named {
                each(path_hash, &tenant);
            }
        }
        self.ends.left_out.swap(0, Ordering::Relaxed)
    }

    fn name_of(&self, node: &NodeRef) -> Option<u64> {
        if node.path_hash.load(Ordering::Relaxed) == 0 {
            let path = self.path_of(node)?;
            self.record_if_live(node, Naming::Newest(crate::hash_node_path(&path)));
        }
        Some(node.path_hash.load(Ordering::Relaxed)).filter(|&path_hash| path_hash != 0)
    }

    /// Number of entries in the map from path hash to node.
    pub fn hashed_paths(&self) -> usize {
        self.hashed.len()
    }

    fn path_of(&self, node: &NodeRef) -> Option<String> {
        path_from_root(&self.root, node, &self.active_merges, &self.merge_epoch)
    }

    /// The named arms may race on one node; their orders make every interleaving end with the
    /// request's hash on the node and one entry in the map.
    fn record(&self, node: &NodeRef, naming: Naming) {
        match naming {
            Naming::None => {}
            Naming::Sent(tenant) => self.ends.push(node, tenant),
            Naming::Newest(path_hash) => self.record_hash(node, Some(path_hash)),
            Naming::UnlessNamed(path_hash) => {
                if node.path_hash.load(Ordering::Relaxed) == 0 {
                    self.claim_unless_named(node, path_hash);
                }
            }
        }
    }

    fn node_link(node: &NodeRef) -> Option<(NodeRef, char)> {
        let text = node.text.read();
        let parent = node.parent.read().as_ref().and_then(Weak::upgrade)?;
        Some((parent, text.first_char()?))
    }

    fn record_if_live(&self, node: &NodeRef, naming: Naming) {
        let skip = match naming {
            Naming::None => true,
            Naming::Sent(tenant) => return self.ends.push(node, tenant),
            Naming::Newest(h) => node.path_hash.load(Ordering::Relaxed) == h,
            Naming::UnlessNamed(_) => node.path_hash.load(Ordering::Relaxed) != 0,
        };
        if skip || Arc::ptr_eq(node, &self.root) {
            return;
        }
        while let Some((parent, first_char)) = Self::node_link(node) {
            let edge = parent.children.get(&first_char);
            if edge.as_ref().is_some_and(|e| Arc::ptr_eq(e.value(), node)) {
                if !node.is_empty() {
                    self.record(node, naming);
                }
                return;
            }
            drop(edge);
            if node.text.read().first_char() == Some(first_char) && node_parent_is(node, &parent) {
                return;
            }
            std::hint::spin_loop();
        }
    }

    fn make_leaf(
        &self,
        parent: &NodeRef,
        text: &str,
        t: &TenantKey,
        stamp: Option<u64>,
    ) -> NodeRef {
        let leaf = Arc::new(Node {
            children: new_children_map(),
            text: RwLock::new(NodeText::new(text.to_string())),
            tenant_last_access_time: new_tenant_map(),
            parent: RwLock::new(Some(Arc::downgrade(parent))),
            parent_ptr: AtomicUsize::new(Arc::as_ptr(parent) as usize),
            last_tenant: RwLock::new(Some(TenantKey::clone(t))),
            leaf_state: AtomicU32::new(0),
            path_hash: AtomicU64::new(0),
            children_epoch: AtomicU64::new(0),
        });
        self.add_tenant_chars(t, text.chars().count() + NODE_WEIGHT);
        leaf.tenant_last_access_time
            .insert(TenantKey::clone(t), stamp.unwrap_or_else(get_epoch));
        leaf
    }

    /// The entry stays when the exchange lost to this same hash: a request wrote that same entry,
    /// and removing it would leave a named node no lookup reaches.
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

    fn forget_hash(&self, node: &NodeRef) {
        let path_hash = node.path_hash.load(Ordering::Relaxed);
        if path_hash != 0 {
            self.hashed.remove_if(&path_hash, |_, weak| {
                std::ptr::eq(weak.as_ptr(), Arc::as_ptr(node))
            });
        }
    }

    fn insert_text_hashed(&self, text: &str, tenant: &str, naming: Naming) {
        self.insert_text_stamped(text, tenant, naming, None);
    }

    fn insert_text_stamped(&self, text: &str, tenant: &str, naming: Naming, stamp: Option<u64>) {
        let _mutation = self.enter_mutation();
        let tenant_id = intern_tenant(tenant);

        ensure_root_rows(
            &self.root_tenants,
            &self.root.tenant_last_access_time,
            &self.tenant_char_count,
            &tenant_id,
        );

        self.insert_from(text, None, tenant_id, naming, stamp);
    }

    /// The caller owns the root bookkeeping and, when resuming below the root, attaching
    /// `tenant_id` to the ancestors on the matched path. Each step holds the edge's shard read
    /// guard.
    fn insert_from(
        &self,
        text: &str,
        resume: Option<(NodeRef, char, NodeRef, usize)>,
        tenant_id: TenantKey,
        naming: Naming,
        stamp: Option<u64>,
    ) {
        // The edge that reaches `prev` (none at the root, which never leaves
        // the tree), the node the next step is made under, and the text
        // still to insert below it.
        let (mut above, mut prev, mut remaining) = match resume {
            Some((parent, key, node, covered)) => (Some((parent, key)), node, &text[covered..]),
            None => (None, Arc::clone(&self.root), text),
        };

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
            let _extend = above.is_some().then(|| ExtendGuard::lock(&prev));
            if above.is_some() && !prev.tenant_last_access_time.contains_key(&tenant_id) {
                drop((_extend, edge));
                (above, prev, remaining) = (None, Arc::clone(&self.root), text);
                continue;
            }
            hook!(on_extend_publish(above.is_some()));

            let step = match prev.children.entry(first_char) {
                Entry::Vacant(entry) => {
                    let leaf = self.make_leaf(&prev, remaining, &tenant_id, stamp);
                    // Recorded linked, since a take reads the end's path, and under the edge's
                    // lock, so no eviction comes between.
                    prev.children_epoch.fetch_add(1, Ordering::SeqCst);
                    let linked = entry.insert(leaf);
                    self.record(linked.value(), naming);
                    InsertStep::Done
                }

                Entry::Occupied(mut entry) => {
                    let matched_node = entry.get().clone();

                    let matched_node_text = matched_node.text.read();
                    let matched_node_text_count = matched_node_text.char_count();
                    let matched_node_text_str = matched_node_text.as_str();

                    let (shared_count, shared_bytes) =
                        shared_prefix_len(remaining, matched_node_text_str);

                    if shared_count < matched_node_text_count {
                        let (matched_text, contracted_text) =
                            matched_node_text.split_at(shared_count, shared_bytes);
                        let matched_text_count = shared_count;

                        drop(matched_node_text);

                        let Some(first_new_char) = contracted_text.first_char() else {
                            return;
                        };

                        // Truncate, clone the tenant map and re-parent in one `text` write section,
                        // so lock-free walkers never see a truncated text still reachable through
                        // the stale edge.
                        let mut matched_node_text_write = matched_node.text.write();
                        let mut tenant_map = matched_node.tenant_last_access_time.clone();
                        // The prefix node counts one node weight more per cloned tenant, before any
                        // walker can reach it; only the inserting tenant may restore its root row.
                        tenant_map.for_each_key_mut(|k| {
                            if k == &tenant_id {
                                self.add_tenant_chars(k, NODE_WEIGHT);
                            } else {
                                self.credit_tenant_chars(k, NODE_WEIGHT);
                            }
                        });
                        let last_tenant = matched_node.last_tenant.read().clone();
                        let new_node = Arc::new(Node {
                            text: RwLock::new(matched_text),
                            children: new_children_map(),
                            parent: RwLock::new(Some(Arc::downgrade(&prev))),
                            parent_ptr: AtomicUsize::new(Arc::as_ptr(&prev) as usize),
                            tenant_last_access_time: tenant_map,
                            last_tenant: RwLock::new(last_tenant),
                            leaf_state: AtomicU32::new(0),
                            path_hash: AtomicU64::new(0),
                            children_epoch: AtomicU64::new(0),
                        });
                        // Attach and credit before exposing `new_node` via `matched_node.parent`.
                        if new_node.attach_tenant_if_absent(&tenant_id, 0) {
                            self.add_tenant_chars(&tenant_id, matched_text_count + NODE_WEIGHT);
                        }
                        let suffix = &remaining[shared_bytes..];
                        if let Some(suffix_first) = suffix.chars().next() {
                            let leaf = self.make_leaf(&new_node, suffix, &tenant_id, stamp);
                            new_node.children.insert(suffix_first, Arc::clone(&leaf));
                            self.record(&leaf, naming);
                        } else {
                            new_node.touch_drawn(&tenant_id, stamp.unwrap_or_else(get_epoch));
                        }
                        // Populate the split node's child link before exposing it via
                        // `matched_node.parent`, so upward readers never see a half-linked split.
                        new_node
                            .children
                            .insert(first_new_char, Arc::clone(&matched_node));
                        hook!(on_split_link(&new_node));
                        *matched_node.parent.write() = Some(Arc::downgrade(&new_node));
                        matched_node
                            .parent_ptr
                            .store(Arc::as_ptr(&new_node) as usize, Ordering::Release);
                        *matched_node_text_write = contracted_text;
                        drop(matched_node_text_write);

                        hook!(on_split_attach);

                        prev.children_epoch.fetch_add(1, Ordering::SeqCst);
                        entry.insert(Arc::clone(&new_node));
                        if !suffix.is_empty() {
                            return;
                        }

                        InsertStep::Continue {
                            next_prev: new_node,
                            advance_bytes: shared_bytes,
                        }
                    } else {
                        drop(matched_node_text);

                        let size = matched_node_text_count + NODE_WEIGHT;
                        if shared_bytes < remaining.len() {
                            self.attach_counted(&matched_node, &tenant_id, size, 0);
                        } else {
                            let epoch = stamp.unwrap_or_else(get_epoch);
                            self.attach_end(&matched_node, &tenant_id, size, epoch);
                        }

                        InsertStep::Continue {
                            next_prev: matched_node,
                            advance_bytes: shared_bytes,
                        }
                    }
                }
            };

            drop(_extend);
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

        // Loop exited normally (remaining empty) - prev is the leaf node, now stamped, or the root
        hook!(on_insert_end);
        if above.is_none() {
            prev.touch_drawn(&tenant_id, stamp.unwrap_or_else(get_epoch));
        }
        self.record_if_live(&prev, naming);
    }

    /// Confirms a non-root node is held while `missing` stays absent across an unchanged
    /// `children_epoch`, returning that epoch so the hit step can re-check it after reading holders.
    #[inline(never)]
    fn held_without_child(node: &NodeRef, missing: char) -> Option<u64> {
        let e0 = node.children_epoch.load(Ordering::Acquire);
        if node.children.contains_key(&missing) {
            return None;
        }
        hook!(on_missing_child_check);
        if node.tenant_last_access_time.is_empty() {
            return None;
        }
        fence(Ordering::SeqCst);
        (node.children_epoch.load(Ordering::Acquire) == e0).then_some(e0)
    }

    #[cold]
    #[inline(never)]
    fn edge_overlap(node: &Node, remaining: &str) -> (usize, usize, bool) {
        let guard = node.text.read();
        let (shared, bytes) = shared_prefix_len(remaining, guard.as_str());
        (shared, bytes, shared < guard.char_count())
    }

    #[cold]
    #[inline(never)]
    fn collect_from(parent: &Node, remaining: &str, chunk: &mut Vec<NodeRef>) {
        let (mut rem, mut curr) = (remaining, parent);
        while let Some(ch) = rem.chars().next() {
            let Some(edge) = curr.children.get(&ch) else {
                break;
            };
            let child = Arc::clone(edge.value());
            let (_, bytes, partial) = Self::edge_overlap(&child, rem);
            drop(edge);
            hook!(on_fallback_step);
            chunk.push(child);
            if partial {
                break;
            }
            rem = &rem[bytes..];
            curr = &chunk[chunk.len() - 1];
        }
    }

    #[cold]
    #[inline(never)]
    fn snapshot_locked_nodes(nodes: &[(NodeRef, usize)], ends_inside: bool) -> Option<LockedMatch> {
        let tenants: Vec<TenantsReadGuard<'_>> = nodes
            .iter()
            .map(|(n, _)| n.tenant_last_access_time.read_guard())
            .collect();
        let idx = tenants.iter().rposition(|g| !g.is_empty())?;
        let (node, matched) = (&nodes[idx].0, nodes[idx].1);
        let cached = node.last_tenant.try_read().and_then(|g| g.clone());
        let mut named = cached.clone().unwrap_or_else(|| intern_tenant("empty"));
        let holders = tenants[idx].tenants_of_hit(&mut named);
        let write_cached = cached.as_ref() != Some(&named);
        drop(tenants);
        Some(LockedMatch(
            Arc::clone(node),
            named,
            holders,
            write_cached,
            matched,
            ends_inside && idx + 1 == nodes.len(),
        ))
    }

    /// Locks live edges root-down from `parent` in iterative chunks (one extra stack frame only
    /// when an edge changes since `collect_from`, up to `budget`), then every path node's
    /// `NodeTenants` read guard root-down: nobody waits on an edge guard while holding a
    /// `NodeTenants` guard, nobody else holds two `NodeTenants` guards, and `last_tenant` is only
    /// tried. Returns `None` if `budget` runs out before the match ends.
    #[cold]
    #[inline(never)]
    fn lock_chunk(
        parent: &Node,
        remaining: &str,
        (matched, consumed, budget): (usize, usize, usize),
        nodes: &mut Vec<(NodeRef, usize)>,
    ) -> Option<(usize, Option<LockedMatch>)> {
        let mut chunk = Vec::with_capacity(16);
        Self::collect_from(parent, remaining, &mut chunk);
        let (mut guards, mut missing) = (Vec::with_capacity(chunk.len()), None);
        let (mut rem, mut m, mut c) = (remaining, matched, consumed);
        let mut curr = parent;

        let step_changed =
            |child: &NodeRef, rem: &str, m: usize, c: usize, nodes: &mut Vec<(NodeRef, usize)>| {
                let (shared, bytes, partial) = Self::edge_overlap(child, rem);
                let next_m = m + shared;
                nodes.push((Arc::clone(child), next_m));
                if partial {
                    return Some((
                        c + rem.chars().count(),
                        Self::snapshot_locked_nodes(nodes, true),
                    ));
                }
                if budget == 0 {
                    return None;
                }
                Self::lock_chunk(
                    child,
                    &rem[bytes..],
                    (next_m, c + shared, budget - 1),
                    nodes,
                )
            };

        for expected in &chunk {
            let Some(ch) = rem.chars().next() else {
                break;
            };
            let Some(edge) = curr.children.get(&ch) else {
                break;
            };
            if Arc::ptr_eq(edge.value(), expected) {
                let (shared, bytes, partial) = Self::edge_overlap(expected, rem);
                guards.push(edge);
                m += shared;
                nodes.push((Arc::clone(expected), m));
                if partial {
                    let snap = Self::snapshot_locked_nodes(nodes, true);
                    drop(guards);
                    return Some((c + rem.chars().count(), snap));
                }
                c += shared;
                rem = &rem[bytes..];
                curr = expected;
                continue;
            }
            let child = Arc::clone(edge.value());
            let res = step_changed(&child, rem, m, c, nodes);
            drop((edge, guards));
            return res;
        }

        if let Some(ch) = rem.chars().next() {
            match curr.children.entry(ch) {
                Entry::Vacant(vacant) => missing = Some(vacant),
                Entry::Occupied(entry) => {
                    let child = Arc::clone(entry.get());
                    let res = step_changed(&child, rem, m, c, nodes);
                    drop((entry, guards));
                    return res;
                }
            }
        }

        let snap = Self::snapshot_locked_nodes(nodes, false);
        drop((missing, guards));
        Some((c + rem.chars().count(), snap))
    }

    #[cold]
    #[inline(never)]
    fn walk_quiesced(&self, text: &str) -> (usize, LockedMatch) {
        let (mut rem, mut matched, mut consumed) = (text, 0usize, 0usize);
        let mut curr: Option<NodeRef> = None;
        let mut deepest: Option<(NodeRef, usize, bool)> = None;
        while let Some(ch) = rem.chars().next() {
            let parent = curr.as_deref().unwrap_or(&self.root);
            let Some(child) = parent.children.get(&ch).map(|e| Arc::clone(e.value())) else {
                break;
            };
            let (shared, bytes, partial) = Self::edge_overlap(&child, rem);
            matched += shared;
            if !child.tenant_last_access_time.is_empty() {
                deepest = Some((Arc::clone(&child), matched, partial));
            }
            if partial {
                break;
            }
            consumed += shared;
            rem = &rem[bytes..];
            curr = Some(child);
        }
        let input = consumed + rem.chars().count();
        if let Some((node, matched_chars, partial)) = deepest {
            let cached = node.last_tenant.read().clone();
            let mut named = cached.clone().unwrap_or_else(|| intern_tenant("empty"));
            let holders = node
                .tenant_last_access_time
                .read_guard()
                .tenants_of_hit(&mut named);
            let write_cached = cached.as_ref() != Some(&named);
            return (
                input,
                LockedMatch(node, named, holders, write_cached, matched_chars, partial),
            );
        }
        let cached = self.root.last_tenant.read().clone();
        let tenant = cached
            .as_ref()
            .filter(|t| self.root.tenant_last_access_time.contains_key(*t))
            .cloned()
            .or_else(|| self.root.tenant_last_access_time.first_key())
            .unwrap_or_else(|| intern_tenant("empty"));
        let slow = cached.as_ref() != Some(&tenant);
        (
            input,
            LockedMatch(Arc::clone(&self.root), tenant, Vec::new(), slow, 0, false),
        )
    }

    /// Exact final pass after `MAX_HIT_RETRIES` optimistic attempts lost to structural change on
    /// this path: quiesces mutations via `self.quiesce` and walks the frozen tree iteratively.
    #[cold]
    #[inline(never)]
    fn match_prefix_quiesced(&self, text: &str) -> (usize, LockedMatch) {
        let q = &self.quiesce;
        // Declared before `waiters` so drop clears `quiesce_waiters` before unlocking.
        let _quiesce_guard = q.quiesce_lock.write();
        q.quiesce_waiters.fetch_add(1, Ordering::SeqCst);
        let _waiters = QuiesceWaitersGuard { quiesce: q };
        loop {
            let f0 = q.mutations_finished.load(Ordering::Acquire);
            let s0 = q.mutations_started.load(Ordering::SeqCst);
            if s0 != f0 {
                std::thread::yield_now();
                continue;
            }
            let answer = self.walk_quiesced(text);
            if q.mutations_started.load(Ordering::SeqCst) == s0 {
                return answer;
            }
        }
    }

    /// Retries `lock_chunk` up to `MAX_HIT_RETRIES` times without waiting for whole-tree passes;
    /// if every attempt loses to structural change on this path, quiesces mutations for one exact
    /// walk.
    #[cold]
    #[inline(never)]
    fn match_prefix_held(&self, text: &str) -> PrefixMatchResult {
        let mut nodes = Vec::with_capacity(16);
        for _ in 0..MAX_HIT_RETRIES {
            nodes.clear();
            if let Some((input, matched)) =
                Self::lock_chunk(&self.root, text, (0, 0, LOCK_CHUNK_BUDGET), &mut nodes)
            {
                return match matched {
                    Some(LockedMatch(node, named, holders, write_cached, matched, partial)) => self
                        .finish_lookup_matched(
                            &node,
                            (named, holders, write_cached),
                            matched,
                            input,
                            partial,
                        ),
                    None => {
                        let (tenant, slow) = self.resolve_lookup(&self.root, 0);
                        self.finish_lookup_matched(
                            &self.root,
                            (tenant, Vec::new(), slow),
                            0,
                            input,
                            false,
                        )
                    }
                };
            }
            std::hint::spin_loop();
        }
        let (input, LockedMatch(node, named, holders, write_cached, matched, partial)) =
            self.match_prefix_quiesced(text);
        self.finish_lookup_matched(
            &node,
            (named, holders, write_cached),
            matched,
            input,
            partial,
        )
    }

    #[expect(
        clippy::unused_self,
        reason = "method logically belongs to the tree; lookup tenant resolution"
    )]
    #[inline(always)]
    fn resolve_lookup(&self, node: &NodeRef, matched_chars: usize) -> (TenantKey, bool) {
        hook!(on_hit_gap);
        let cached = node.last_tenant.read();
        if let Some(ref t) = *cached {
            if matched_chars != 0 || node.tenant_last_access_time.contains_key(t) {
                return (TenantKey::clone(t), false);
            }
        }
        drop(cached);
        let t = node
            .tenant_last_access_time
            .first_key()
            .unwrap_or_else(|| intern_tenant("empty"));
        (t, true)
    }

    #[expect(
        clippy::unused_self,
        reason = "method logically belongs to the tree; lookup tail"
    )]
    #[inline(always)]
    fn finish_lookup_matched(
        &self,
        match_node: &NodeRef,
        (tenant, matched_tenants, write_cached): (TenantKey, Vec<TenantId>, bool),
        matched_chars: usize,
        input_char_count: usize,
        ends_inside: bool,
    ) -> PrefixMatchResult {
        if write_cached {
            *match_node.last_tenant.write() = Some(TenantKey::clone(&tenant));
        }

        let epoch = get_epoch();
        #[cfg(test)]
        let sample = epoch & 0x7 == 0 || tests::force_sample();
        #[cfg(not(test))]
        let sample = epoch & 0x7 == 0;
        if sample && !ends_inside && tenant.as_ref() != "empty" {
            match_node.touch_drawn(&tenant.clone(), epoch);
        }

        PrefixMatchResult {
            tenant: tenant.into(),
            matched_char_count: matched_chars,
            input_char_count,
            matched_tenants,
        }
    }

    /// Matches `text` against the tree and returns the tenant to route to with the matched and
    /// input character counts.
    pub fn match_prefix_with_counts(&self, text: &str) -> PrefixMatchResult {
        let mut remaining = text;
        let mut matched_chars = 0;
        let mut consumed_chars = 0usize;
        let mut prev = Arc::clone(&self.root);
        let mut partial_parent = 0usize;
        let mut missing_child_epoch = None;

        while let Some(first_char) = remaining.chars().next() {
            let child_node = prev.children.get(&first_char).map(|e| e.value().clone());

            if let Some(matched_node) = child_node {
                let matched_text_guard = matched_node.text.read();
                // A parent no longer equal to `prev` means a split is mid-publish and this text may
                // start deeper than the edge; re-probe the edge until the split publishes.
                if !node_parent_is(&matched_node, &prev) {
                    drop(matched_text_guard);
                    std::hint::spin_loop();
                    continue;
                }
                let matched_node_text_count = matched_text_guard.char_count();

                let (shared_count, shared_bytes) =
                    shared_prefix_len(remaining, matched_text_guard.as_str());
                let is_full = shared_count == matched_node_text_count;
                let unowned_partial = !is_full && matched_node.tenant_last_access_time.is_empty();
                drop(matched_text_guard);
                if unowned_partial {
                    return self.match_prefix_held(text);
                }

                if is_full {
                    matched_chars += shared_count;
                    consumed_chars += shared_count;
                    remaining = &remaining[shared_bytes..];
                    prev = matched_node;
                } else {
                    matched_chars += shared_count;
                    partial_parent = Arc::as_ptr(&prev) as usize;
                    prev = matched_node;
                    break;
                }
            } else {
                if matched_chars != 0 {
                    let Some(e0) = Self::held_without_child(&prev, first_char) else {
                        return self.match_prefix_held(text);
                    };
                    missing_child_epoch = Some(e0);
                }
                break;
            }
        }

        let curr = prev;
        let input_char_count = consumed_chars + remaining.chars().count();
        let Some((result, _)) = self.finish_fast_hit(
            &curr,
            partial_parent,
            missing_child_epoch,
            matched_chars,
            input_char_count,
        ) else {
            return self.match_prefix_held(text);
        };
        result
    }

    #[inline(always)]
    fn finish_fast_hit(
        &self,
        curr: &NodeRef,
        partial_parent: usize,
        missing_child_epoch: Option<u64>,
        matched_chars: usize,
        input_char_count: usize,
    ) -> Option<(PrefixMatchResult, TenantKey)> {
        let (mut tenant, took_slow_path) = self.resolve_lookup(curr, matched_chars);
        let cached = tenant.clone();
        let matched_tenants = if matched_chars > 0 {
            let tenants = curr.tenants_of_hit(&mut tenant);
            if tenants.is_empty()
                || (partial_parent != 0
                    && curr.parent_ptr.load(Ordering::Acquire) != partial_parent)
                || missing_child_epoch.is_some_and(|e0| {
                    fence(Ordering::SeqCst);
                    curr.children_epoch.load(Ordering::Acquire) != e0
                })
            {
                return None;
            }
            tenants
        } else {
            Vec::new()
        };
        let matched_key = TenantKey::clone(&tenant);
        let write_cached = took_slow_path || tenant != cached;
        let result = self.finish_lookup_matched(
            curr,
            (tenant, matched_tenants, write_cached),
            matched_chars,
            input_char_count,
            partial_parent != 0,
        );
        Some((result, matched_key))
    }

    /// Matches `text` and inserts it for `tenant` in one walk down the tree.
    pub fn match_and_insert(&self, text: &str, tenant: &str) -> PrefixMatchResult {
        self.match_and_insert_with(text, move |_| Some(tenant))
    }

    /// Matches `text` in one walk down the tree, then inserts it for the tenant `select` picks from
    /// the [`PrefixMatchResult`]; `None` from `select` skips the insert.
    #[inline]
    pub fn match_and_insert_with<'t, F>(&self, text: &str, select: F) -> PrefixMatchResult
    where
        F: FnOnce(&PrefixMatchResult) -> Option<&'t str>,
    {
        let mut select = Some(select);
        self.match_and_insert_dyn(text, None, &mut |result| {
            select.take().and_then(|select| select(result))
        })
    }

    /// Like [`Self::match_and_insert_with`], and with `path_hash` given the node the inserted path
    /// ends at is named by it (see [`Self::insert_text_with_hash`]).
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

    /// Deliberately not generic over the closure: a generic walk would be monomorphized and
    /// compiled at each calling crate's optimization level.
    fn match_and_insert_dyn<'t>(
        &self,
        text: &str,
        path_hash: Option<u64>,
        select: &mut dyn FnMut(&PrefixMatchResult) -> Option<&'t str>,
    ) -> PrefixMatchResult {
        let mut remaining = text;
        let mut matched_chars = 0usize;
        let mut consumed_chars = 0usize;
        let mut path = InlinePath::default();
        let mut partial: Option<NodeRef> = None;

        while let Some(first_char) = remaining.chars().next() {
            let current_node = path.last_node(&self.root);
            let child_node = current_node
                .children
                .get(&first_char)
                .map(|e| e.value().clone());

            let Some(matched_node) = child_node else {
                break;
            };

            let matched_text_guard = matched_node.text.read();
            if !node_parent_is(&matched_node, current_node) {
                drop(matched_text_guard);
                std::hint::spin_loop();
                continue;
            }
            let matched_node_text = matched_text_guard.as_str().as_bytes();
            match partial_shared_prefix(remaining.as_bytes(), matched_node_text) {
                None => {
                    // Full match: record for ancestor re-attach.
                    let matched_node_text_count = matched_text_guard.char_count();
                    let matched_node_text_len = matched_node_text.len();
                    drop(matched_text_guard);
                    matched_chars += matched_node_text_count;
                    consumed_chars += matched_node_text_count;
                    remaining = &remaining[matched_node_text_len..];
                    path.push(matched_node, first_char);
                }
                Some(shared) => {
                    drop(matched_text_guard);
                    matched_chars += counted_prefix(remaining, shared).0;
                    partial = Some(matched_node);
                    // `current` stays the parent: splice re-probes and splits `partial`.
                    break;
                }
            }
        }
        let mut missing_child_epoch = None;
        let last_node = path.last_node(&self.root);
        let current = path.len().checked_sub(1);
        match (&partial, current) {
            (Some(p), _) if p.tenant_last_access_time.is_empty() => {
                return self.match_and_insert_held(text, path_hash, select);
            }
            (None, Some(_)) => {
                if let Some(first_char) = remaining.chars().next() {
                    let Some(e0) = Self::held_without_child(last_node, first_char) else {
                        return self.match_and_insert_held(text, path_hash, select);
                    };
                    missing_child_epoch = Some(e0);
                }
            }
            _ => {}
        }
        let input_char_count = consumed_chars + remaining.chars().count();

        let match_curr: &NodeRef = match (&partial, current) {
            (Some(node), _) => node,
            (None, Some(_)) => last_node,
            (None, None) => &self.root,
        };
        let partial_parent = partial
            .as_ref()
            .map_or(0, |_| Arc::as_ptr(last_node) as usize);
        let Some((result, matched_key)) = self.finish_fast_hit(
            match_curr,
            partial_parent,
            missing_child_epoch,
            matched_chars,
            input_char_count,
        ) else {
            return self.match_and_insert_held(text, path_hash, select);
        };

        let Some(tenant) = select(&result) else {
            return result;
        };
        let _mutation = self.enter_mutation();
        let tenant_id = if matched_key.as_ref() == tenant {
            matched_key
        } else {
            intern_tenant(tenant)
        };

        ensure_root_rows(
            &self.root_tenants,
            &self.root.tenant_last_access_time,
            &self.tenant_char_count,
            &tenant_id,
        );

        let sent_for = TenantKey::clone(&tenant_id);
        let sent = if text.is_empty() {
            Naming::None
        } else {
            Naming::Sent(&sent_for)
        };

        // Each attach is made under the parent's child entry after confirming it still names the
        // node, so it serializes with `detach_if_empty` and never credits a detached node.
        let mut lost_edge = false;
        // Where on the path the text ends (past it if it goes on), and the stamp for that node.
        let end = path.len().wrapping_sub(usize::from(remaining.is_empty()));
        let end_stamp = if remaining.is_empty() { get_epoch() } else { 0 };
        let mut parent_ptr = Arc::as_ptr(&self.root) as usize;
        for i in 0..path.len() {
            let Some(node) = path.node(i) else {
                break;
            };
            if i == end {
                // Check `parent_ptr` under `node.text.read()` before touching tenants so a split
                // cannot reparent `node` between `touch_drawn` and the parent check.
                let _text = node.text.read();
                if node.parent_ptr.load(Ordering::Acquire) != parent_ptr {
                    lost_edge = true;
                    break;
                }
                if node.touch_drawn(&tenant_id, end_stamp) {
                    parent_ptr = Arc::as_ptr(node) as usize;
                    continue;
                }
            } else if node.tenant_last_access_time.contains_key(&tenant_id) {
                if node.parent_ptr.load(Ordering::Acquire) != parent_ptr {
                    lost_edge = true;
                    break;
                }
                parent_ptr = Arc::as_ptr(node) as usize;
                continue;
            }
            let parent = path.parent(&self.root, i);
            let _extend = (i > 0).then(|| ExtendGuard::lock(parent));
            if i > 0 && !parent.tenant_last_access_time.contains_key(&tenant_id) {
                lost_edge = true;
                break;
            }
            hook!(on_extend_publish(i > 0));
            let edge = parent.children.get(&path.key(i));
            if !edge
                .as_ref()
                .is_some_and(|edge| Arc::ptr_eq(edge.value(), node))
            {
                lost_edge = true;
                break;
            }
            // Credit the live char count under the `text` read guard: a concurrent split truncates
            // and clones the tenant map in one write section, so the match-time count could
            // over-credit.
            let text_guard = node.text.read();
            let size = text_guard.char_count() + NODE_WEIGHT;
            if i == end {
                self.attach_end(node, &tenant_id, size, end_stamp);
            } else {
                self.attach_counted(node, &tenant_id, size, 0);
            }
            drop(text_guard);
            drop(edge);
            parent_ptr = Arc::as_ptr(node) as usize;
        }

        if lost_edge {
            self.insert_from(
                text,
                None,
                tenant_id,
                path_hash.map_or(sent, Naming::Newest),
                (end_stamp != 0).then_some(end_stamp),
            );
        } else if remaining.is_empty() {
            hook!(on_insert_end);
            let leaf = match current {
                Some(_) => last_node,
                None => &self.root,
            };
            if path.is_empty() {
                leaf.touch_drawn(&tenant_id, end_stamp);
            }
            self.record_if_live(leaf, path_hash.map_or(sent, Naming::Newest));
        } else {
            let resume = current.map(|i| {
                let parent = path.parent(&self.root, i);
                (
                    Arc::clone(parent),
                    path.key(i),
                    Arc::clone(last_node),
                    text.len() - remaining.len(),
                )
            });
            self.insert_from(
                text,
                resume,
                tenant_id,
                path_hash.map_or(sent, Naming::Newest),
                None,
            );
        }

        result
    }

    #[cold]
    #[inline(never)]
    fn match_and_insert_held<'t>(
        &self,
        text: &str,
        path_hash: Option<u64>,
        select: &mut dyn FnMut(&PrefixMatchResult) -> Option<&'t str>,
    ) -> PrefixMatchResult {
        let result = self.match_prefix_held(text);
        let Some(tenant) = select(&result) else {
            return result;
        };
        let tenant_id = intern_tenant(tenant);
        let naming = path_hash.map_or(Naming::Sent(&tenant_id), Naming::Newest);
        self.insert_text_stamped(text, tenant, naming, None);
        result
    }

    /// Returns the prefix of `text` the tree matched and the tenant to route to.
    pub fn prefix_match_legacy(&self, text: &str) -> (String, String) {
        let result = self.match_prefix_with_counts(text);
        let matched_text = take_chars(text, result.matched_char_count);
        (matched_text, result.tenant.to_string())
    }

    pub fn prefix_match_tenant(&self, text: &str, tenant: &str) -> String {
        let tenant_id = intern_tenant(tenant);

        let mut remaining = text;
        let mut matched_chars = 0;
        let mut prev = Arc::clone(&self.root);

        while let Some(first_char) = remaining.chars().next() {
            let child_node = prev.children.get(&first_char).map(|e| e.value().clone());

            if let Some(matched_node) = child_node {
                if !matched_node
                    .tenant_last_access_time
                    .contains_key(&tenant_id)
                {
                    break;
                }

                let matched_text_guard = matched_node.text.read();
                if !node_parent_is(&matched_node, &prev) {
                    drop(matched_text_guard);
                    std::hint::spin_loop();
                    continue;
                }
                let matched_node_text_count = matched_text_guard.char_count();

                let (shared_count, shared_bytes) =
                    shared_prefix_len(remaining, matched_text_guard.as_str());
                drop(matched_text_guard);

                if shared_count == matched_node_text_count {
                    matched_chars += shared_count;
                    remaining = &remaining[shared_bytes..];
                    prev = matched_node;
                } else {
                    matched_chars += shared_count;
                    prev = matched_node;
                    break;
                }
            } else {
                break;
            }
        }

        let curr = prev;

        #[cfg(test)]
        if let Some(hook) = BEFORE_LOOKUP_TOUCH_HOOK.with(|cell| cell.borrow_mut().take()) {
            hook();
        }
        curr.tenant_last_access_time.restamp(&tenant_id, get_epoch);

        take_chars(text, matched_chars)
    }

    fn leaf_of(node: &NodeRef) -> Vec<TenantId> {
        let mut candidates: HashMap<TenantId, bool> = node
            .tenant_last_access_time
            .iter()
            .map(|entry| (Arc::clone(entry.key()), true))
            .collect();

        for child in &node.children {
            for tenant in &child.value().tenant_last_access_time {
                candidates.insert(Arc::clone(tenant.key()), false);
            }
        }

        candidates
            .into_iter()
            .filter(|(_, is_leaf)| *is_leaf)
            .map(|(tenant, _)| tenant)
            .collect()
    }

    /// Takes a stamp that no access gets, as a cutoff for [`Self::evict_idle`].
    pub fn next_stamp() -> u64 {
        EPOCH_COUNTER.fetch_add(1, Ordering::Relaxed)
    }

    /// Evict each entry last accessed before `cutoff`, whatever the tree's size. A path stays while
    /// a longer one of its tenant does.
    pub fn evict_idle(&self, cutoff: u64) {
        let _mutation = self.enter_mutation();
        let mut nodes = vec![Arc::clone(&self.root)];
        let mut next = 0;
        while let Some(node) = nodes.get(next).cloned() {
            nodes.extend(node.children.iter().map(|child| Arc::clone(child.value())));
            next += 1;
        }
        // Children first, so one visit settles a node, one that no tenant stands on included.
        for node in nodes.iter().skip(1).rev() {
            let stamps = &node.tenant_last_access_time;
            let mut idle: HashSet<_, FxBuildHasher> = stamps
                .iter()
                .filter(|entry| *entry.value() < cutoff)
                .map(|entry| TenantKey::clone(entry.key()))
                .collect();
            // An insert stamps only its last node, so most tenants of a shared prefix are idle here.
            for child in &node.children {
                if idle.is_empty() {
                    break;
                }
                for entry in &child.value().tenant_last_access_time {
                    idle.remove(entry.key());
                }
            }
            for tenant in idle {
                let evict = EvictGuard::lock(&node.leaf_state);
                let has_longer = node.children.iter().any(|child| {
                    #[cfg(test)]
                    CHILD_TENANT_CHECKS.with(|n| n.set(n.get() + 1));
                    let tenants = &child.value().tenant_last_access_time;
                    tenants.contains_key(&tenant)
                });
                if !has_longer {
                    self.remove_and_debit_node_if(node, &tenant, |stamp| *stamp < cutoff);
                }
                drop(evict);
            }
            self.detach_empty_ancestors(node);
        }
        self.hashed.retain(|_, node| node.strong_count() > 0);
    }

    /// Evict cache entries until the tree-wide size ([`Self::total_char_size`]) is at or under
    /// `max_size`.
    pub fn evict_tenant_by_size(&self, max_size: usize) {
        if self.total_char_size() <= max_size {
            return;
        }
        let _mutation = self.enter_mutation();

        let mut stack = vec![Arc::clone(&self.root)];
        let mut pq = BinaryHeap::new();

        while let Some(curr) = stack.pop() {
            for child in &curr.children {
                stack.push(Arc::clone(child.value()));
            }

            if Arc::ptr_eq(&curr, &self.root) {
                continue;
            }

            for tenant in Tree::leaf_of(&curr) {
                if let Some(timestamp) = curr.tenant_last_access_time.get(tenant.as_ref()) {
                    pq.push(Reverse(EvictionEntry {
                        timestamp,
                        tenant: Arc::clone(&tenant),
                        node: Arc::clone(&curr),
                    }));
                }
            }
        }

        while self.total_char_size() > max_size {
            let Some(Reverse(entry)) = pq.pop() else {
                break;
            };
            let EvictionEntry { tenant, node, .. } = entry;

            if Arc::ptr_eq(&node, &self.root) {
                continue;
            }

            let _evict = EvictGuard::lock(&node.leaf_state);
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
            hook!(on_evict_leaf);
            if self.total_char_size() <= max_size {
                break;
            }

            self.remove_and_debit_node(&node, &tenant);
            drop(_evict);
            hook!(on_evict_parent);

            let parent_opt = node.parent.read().as_ref().and_then(Weak::upgrade);

            if node.is_empty() {
                if let Some(ref parent) = parent_opt {
                    self.detach_if_empty(parent, &node);
                }
            }

            if let Some(ref parent) = parent_opt {
                if parent.tenant_last_access_time.contains_key(tenant.as_ref()) {
                    let has_child_with_tenant = parent.children.iter().any(|child| {
                        child
                            .value()
                            .tenant_last_access_time
                            .contains_key(tenant.as_ref())
                    });

                    if !has_child_with_tenant {
                        if let Some(timestamp) = parent.tenant_last_access_time.get(tenant.as_ref())
                        {
                            pq.push(Reverse(EvictionEntry {
                                timestamp,
                                tenant: Arc::clone(&tenant),
                                node: Arc::clone(parent),
                            }));
                        }
                    }
                }
            }
        }

        // An entry whose node left without passing `forget_hash` (a record that crossed the node's
        // detach) leaves here, at an eviction pass that gets past the budget check.
        self.hashed.retain(|_, node| node.strong_count() > 0);
    }

    pub fn get_tenant_char_count(&self) -> HashMap<String, usize> {
        self.tenant_char_count
            .iter()
            .map(|entry| (entry.key().to_string(), *entry.value()))
            .collect()
    }

    pub fn get_used_size_per_tenant(&self) -> HashMap<String, usize> {
        let mut used_size_per_tenant: HashMap<String, usize> = HashMap::new();
        let mut stack = vec![Arc::clone(&self.root)];

        while let Some(curr) = stack.pop() {
            let node_size = curr.text.read().char_count() + self.weight_of(&curr);

            for tenant in &curr.tenant_last_access_time {
                let size = used_size_per_tenant
                    .entry(tenant.key().as_ref().to_owned())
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

        let _mutation = self.enter_mutation();
        self.evict_tenant_entries(tenant, current_count - max_chars);
    }

    /// Remove a tenant from all nodes in the tree (including root), detach nodes the removal
    /// emptied, and drop the tenant's char-count entry once it reads zero.
    pub fn remove_tenant_all(&self, tenant_id: &TenantId) {
        let _mutation = self.enter_mutation();

        // Strip root before reading `expected_chars` so an insert that already credited before
        // root removal cannot trigger the zero-count early return with a stripped root.
        self.remove_tenant_from_node(&self.root, tenant_id);
        let expected_chars = self.tenant_char_size(tenant_id);
        if expected_chars == 0 {
            self.drop_count_at_zero(tenant_id);
            return;
        }

        let mut nodes: Vec<(NodeRef, u64)> = Vec::new();
        Self::collect_tenant_nodes_pruned(&self.root, tenant_id, &mut nodes);

        // Older snapshots and targeted eviction may break the prefix-closed invariant; a count
        // mismatch falls back to the complete walk.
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
            for (node, _) in &nodes {
                self.remove_and_debit_node(node, tenant_id);
                self.detach_empty_ancestors(node);
            }
            // A split by another tenant may have handed the tenant's prefix to a node the walk
            // never saw; only the complete walk reaches it.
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

    const PURGE_PASSES: usize = 3;

    /// Drops a count row only where it reads zero (an insert may have counted since the purge read
    /// it), clearing its root row under the count shard lock in `ensure_root_rows_cold` order.
    fn drop_count_at_zero(&self, tenant_id: &TenantId) {
        self.tenant_char_count.remove_if(tenant_id, |key, count| {
            if *count == 0 {
                self.root
                    .tenant_last_access_time
                    .remove_if(tenant_id.as_ref(), |root_key, _| {
                        self.root_tenants.remove(root_key.slot());
                        true
                    });
                self.root_tenants.remove(key.slot());
                true
            } else {
                false
            }
        });
    }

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
                result.push((Arc::clone(child), ts));
                stack.push(Arc::clone(child));
            }
        }
    }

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

    /// `remove_if` checks the node is still this child and empty under the shard lock. The first
    /// char is read before taking the entry because a split locks in the reverse order.
    fn detach_if_empty(&self, parent: &NodeRef, node: &NodeRef) {
        let first_char = node.text.read().first_char();
        if let Some(first_char) = first_char {
            let detached = parent
                .children
                .remove_if(&first_char, |_, child| {
                    if Arc::ptr_eq(child, node) && child.is_empty() {
                        parent.children_epoch.fetch_add(1, Ordering::SeqCst);
                        true
                    } else {
                        false
                    }
                })
                .is_some();
            if detached {
                self.forget_hash(node);
            }
        }
    }

    fn evict_tenant_entries(&self, tenant_id: &TenantId, chars_to_evict: usize) {
        if chars_to_evict == 0 {
            return;
        }

        let mut evicted = 0;

        let mut nodes_with_time: Vec<(NodeRef, u64)> = Vec::new();
        self.collect_tenant_nodes(&self.root, tenant_id, &mut nodes_with_time);

        nodes_with_time.sort_by_key(|(_, ts)| *ts);

        for (node, _) in nodes_with_time {
            if evicted >= chars_to_evict {
                break;
            }

            evicted += self.remove_and_debit_node(&node, tenant_id);
        }
    }

    fn collect_tenant_nodes(
        &self,
        node: &NodeRef,
        tenant_id: &TenantId,
        result: &mut Vec<(NodeRef, u64)>,
    ) {
        let mut stack = vec![Arc::clone(node)];
        while let Some(node) = stack.pop() {
            if !Arc::ptr_eq(&node, &self.root) {
                if let Some(ts) = node.tenant_last_access_time.get(tenant_id) {
                    result.push((Arc::clone(&node), ts));
                }
            }
            let start = stack.len();
            for child in &node.children {
                stack.push(Arc::clone(child.value()));
            }
            // Popped in map order: eviction by tenant sorts by time with a stable sort, so equal
            // times keep this order.
            stack[start..].reverse();
        }
    }

    /// Removes `tenant_id` from a non-root `node` and debits `tenant_char_count` atomically under
    /// `node.text.read()` -> `tenant_char_count` so no eviction leaves an undebited removed node.
    fn remove_and_debit_node_if(
        &self,
        node: &NodeRef,
        tenant_id: &TenantId,
        should_remove: impl FnOnce(&u64) -> bool,
    ) -> usize {
        debug_assert!(!Arc::ptr_eq(node, &self.root));
        let text = node.text.read();
        let chars = text.char_count() + NODE_WEIGHT;
        let mut removed = false;
        let mut should_remove = Some(should_remove);
        self.tenant_char_count
            .remove_if_mut(tenant_id.as_ref(), |key, count| {
                let Some(pred) = should_remove.take() else {
                    return false;
                };
                if node
                    .tenant_last_access_time
                    .remove_if(tenant_id.as_ref(), |_, stamp| pred(stamp))
                    .is_none()
                {
                    return false;
                }
                removed = true;
                let debit = chars.min(*count);
                *count -= debit;
                self.total_char_count.fetch_sub(debit, Ordering::Relaxed);
                if *count == 0
                    && !self
                        .root
                        .tenant_last_access_time
                        .contains_key(tenant_id.as_ref())
                {
                    self.root_tenants.remove(key.slot());
                    true
                } else {
                    false
                }
            });
        if let Some(pred) = should_remove {
            if node
                .tenant_last_access_time
                .remove_if(tenant_id.as_ref(), |_, stamp| pred(stamp))
                .is_some()
            {
                removed = true;
            }
        }
        if removed {
            chars
        } else {
            0
        }
    }

    fn remove_and_debit_node(&self, node: &NodeRef, tenant_id: &TenantId) -> usize {
        self.remove_and_debit_node_if(node, tenant_id, |_| true)
    }

    /// The ownership is removed and the length read under one `text` read guard, so a concurrent
    /// split cannot leave the count off by the prefix.
    fn remove_tenant_from_node(&self, node: &NodeRef, tenant_id: &TenantId) -> usize {
        let text = node.text.read();
        let removed = if Arc::ptr_eq(node, &self.root) {
            node.tenant_last_access_time
                .remove_if(tenant_id.as_ref(), |key, _| {
                    self.root_tenants.remove(key.slot());
                    true
                })
                .is_some()
        } else {
            node.tenant_last_access_time.remove(tenant_id).is_some()
        };
        if !removed {
            return 0;
        }
        text.char_count() + self.weight_of(node)
    }

    /// A tenant's share of [`Self::total_char_size`].
    pub fn tenant_char_size(&self, tenant: &TenantId) -> usize {
        self.tenant_char_count.get(tenant).map(|v| *v).unwrap_or(0)
    }

    /// Tree-wide size (sum of per-tenant counts): for each tenant the characters of the nodes it
    /// stands on plus 1,024 for each of them.
    pub fn total_char_size(&self) -> usize {
        self.total_char_count.load(Ordering::Relaxed)
    }

    fn weight_of(&self, node: &NodeRef) -> usize {
        if Arc::ptr_eq(node, &self.root) {
            0
        } else {
            NODE_WEIGHT
        }
    }

    fn add_tenant_chars(&self, tenant_id: &TenantKey, chars: usize) {
        if chars == 0 {
            return;
        }
        let rows = &self.tenant_char_count;
        let mut size = rows.get_mut(tenant_id).unwrap_or_else(|| {
            rows.entry(SizeKey::from(TenantKey::clone(tenant_id)))
                .or_insert(0)
        });
        *size += chars;
        self.total_char_count.fetch_add(chars, Ordering::Relaxed);
        // A concurrent `remove_tenant_all` can strip the root row after `ensure_root_rows` ran;
        // restore both under this count guard, preserving `ensure_root_rows_cold` lock order.
        if !self.root_tenants.contains(tenant_id.slot()) {
            self.restore_root_row(tenant_id);
        }
    }

    #[cold]
    #[inline(never)]
    fn restore_root_row(&self, tenant: &TenantKey) {
        let _root = self.root.tenant_last_access_time.ensure_zero_guard(tenant);
        self.root_tenants.insert(tenant.slot());
    }

    /// Credits `tenant_char_count` without touching `root`; use only for bystander split clones
    /// and snapshot restores, never for an inserting tenant that may need its root row restored.
    fn credit_tenant_chars(&self, tenant_id: &TenantKey, chars: usize) {
        if chars == 0 {
            return;
        }
        credit_size_row(&self.tenant_char_count, tenant_id, chars);
        self.total_char_count.fetch_add(chars, Ordering::Relaxed);
    }

    #[cold]
    #[inline(never)]
    fn drop_zero_count_if_off_root(&self, tenant_id: &TenantKey) {
        self.tenant_char_count.remove_if(tenant_id, |key, count| {
            if *count == 0 && !self.root.tenant_last_access_time.contains_key(tenant_id) {
                self.root_tenants.remove(key.slot());
                true
            } else {
                false
            }
        });
    }

    /// Atomically attaches `tenant_id`, credits `size`, and restores the root row under one
    /// `tenant_char_count` shard lock so no speculative credit or rollback exists.
    fn attach_with_count(
        &self,
        tenant_id: &TenantKey,
        size: usize,
        attach: impl FnOnce() -> bool,
    ) -> bool {
        let mut guard = self.tenant_char_count.get_mut(tenant_id);
        if guard.is_none() {
            match self
                .tenant_char_count
                .entry(SizeKey::from(TenantKey::clone(tenant_id)))
            {
                Entry::Occupied(occupied) => guard = Some(occupied.into_ref()),
                Entry::Vacant(vacant) => {
                    if attach() {
                        let _held = vacant.insert(size);
                        self.total_char_count.fetch_add(size, Ordering::Relaxed);
                        if !self.root_tenants.contains(tenant_id.slot()) {
                            self.restore_root_row(tenant_id);
                        }
                        return true;
                    }
                    if self.root.tenant_last_access_time.contains_key(tenant_id) {
                        vacant.insert(0);
                    }
                    return false;
                }
            }
        }
        let Some(mut count) = guard else {
            return false;
        };
        if attach() {
            *count += size;
            self.total_char_count.fetch_add(size, Ordering::Relaxed);
            if !self.root_tenants.contains(tenant_id.slot()) {
                self.restore_root_row(tenant_id);
            }
            true
        } else {
            let is_zero = *count == 0;
            drop(count);
            if is_zero {
                self.drop_zero_count_if_off_root(tenant_id);
            }
            false
        }
    }

    /// Attaches `tenant_id` and credits `size` atomically under `tenant_char_count`. Returns
    /// whether this call attached.
    fn attach_counted(&self, node: &Node, tenant_id: &TenantKey, size: usize, stamp: u64) -> bool {
        if node.tenant_last_access_time.contains_key(tenant_id) {
            return false;
        }
        self.attach_with_count(tenant_id, size, || {
            node.attach_tenant_if_absent(tenant_id, stamp)
        })
    }

    /// Stamps the node a text ends at, or attaches and counts `tenant_id` atomically under
    /// `tenant_char_count`.
    fn attach_end(&self, node: &Node, tenant_id: &TenantKey, size: usize, epoch: u64) {
        if !node.touch_drawn(tenant_id, epoch) {
            hook!(on_end_attach);
            self.attach_with_count(tenant_id, size, || {
                node.tenant_last_access_time.upsert_max(tenant_id, epoch)
            });
        }
    }

    /// A row debited to zero leaves once the root stops listing the tenant, which only a removal
    /// does; the root is read under the count's shard lock, the ensure_root_rows_cold order.
    fn sub_tenant_chars(&self, tenant_id: &TenantId, chars: usize) {
        if chars == 0 {
            return;
        }
        self.tenant_char_count
            .remove_if_mut(tenant_id.as_ref(), |key, count| {
                let removed = chars.min(*count);
                *count -= removed;
                self.total_char_count.fetch_sub(removed, Ordering::Relaxed);
                if *count == 0
                    && !self
                        .root
                        .tenant_last_access_time
                        .contains_key(tenant_id.as_ref())
                {
                    self.root_tenants.remove(key.slot());
                    true
                } else {
                    false
                }
            });
    }

    /// Not synchronized with concurrent mutation: callers must quiesce writers first.
    pub fn clear(&self) {
        self.clear_inner(|| {});
    }

    fn clear_inner(&self, between_children_and_tenants: impl FnOnce()) {
        let _mutation = self.enter_mutation();
        self.root.children_epoch.fetch_add(1, Ordering::SeqCst);
        self.root.children.clear();
        between_children_and_tenants();
        self.root_tenants.clear();
        self.root.tenant_last_access_time.clear();
        self.tenant_char_count.clear();
        self.root_tenants.clear();
        self.total_char_count.store(0, Ordering::Relaxed);
        self.hashed.clear();
        // An open iterator keeps the nodes, and so the names, of these ends.
        for _ in 0..self.ends.log.len() {
            self.ends.log.pop();
        }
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

const MAX_PATH_REBUILD_RETRIES: usize = 8;

#[derive(Debug, PartialEq, Eq)]
enum PathLookup {
    Found(String),
    Detached,
    RetryExhausted,
}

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
        // Lock order matches `insert_from`: `parent.children` read guard, then `current.text.read()`.
        let edge = parent
            .children
            .get(&first_char)
            .filter(|child| Arc::ptr_eq(child.value(), &current))
            .and_then(|_| {
                let text = current.text.read();
                // A merge split re-parents `current` before it replaces this edge.
                node_parent_is(&current, &parent).then(|| text.as_str().to_string())
            });
        let Some(edge) = edge else {
            // With no `merge_tree` active, an unchanged `(parent, first_char)` link proves
            // `current` was detached or replaced rather than split.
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

/// Iterator yielded by [`Tree::iter_entries`].
pub struct EntriesIter {
    root: Option<NodeRef>,
    clear_epoch: Arc<AtomicU64>,
    expected_clear_epoch: u64,
    active_merges: Arc<AtomicUsize>,
    merge_epoch: Arc<AtomicU64>,
    stack: Vec<EntryFrame>,
    path: String,
    pending: Option<(String, Vec<(TenantId, u64)>)>,
}

struct EntryFrame {
    node: NodeRef,
    remaining_children: std::vec::IntoIter<NodeRef>,
    prefix_len: usize,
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

type TenantHashMap<V> = HashMap<TenantKey, V, TenantHashBuilder>;

struct RemoteNode {
    text: NodeText,
    tenants: TenantHashMap<u64>,
    last_tenant: Option<TenantKey>,
    children: Vec<(char, usize)>,
}

fn snapshot_tenant_map(node: &NodeRef) -> TenantHashMap<u64> {
    node.tenant_last_access_time
        .iter()
        .map(|entry| (TenantKey::clone(entry.key()), *entry.value()))
        .collect()
}

fn snapshot_tenants(node: &NodeRef) -> Vec<(TenantId, u64)> {
    node.tenant_last_access_time.snapshot_sorted()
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
    /// The snapshot must be in pre-order (parent before children) with `child_count` giving the
    /// structure.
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
                parent_ptr: AtomicUsize::new(Arc::as_ptr(target) as usize),
                last_tenant: RwLock::new(None),
                leaf_state: AtomicU32::new(0),
                path_hash: AtomicU64::new(0),
                children_epoch: AtomicU64::new(0),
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
        *target.text.write() = NodeText::new(snap_node.edge.clone());

        let edge_chars = snap_node.edge.chars().count();
        for (tenant_str, epoch) in &snap_node.tenants {
            let tenant_id = intern_tenant(tenant_str);
            let listed_before = target
                .tenant_last_access_time
                .insert(TenantKey::clone(&tenant_id), *epoch)
                .is_some();

            if !listed_before {
                if Arc::ptr_eq(target, &self.root) {
                    self.tenant_char_count
                        .entry(SizeKey::from(TenantKey::clone(&tenant_id)))
                        .or_insert(0);
                    self.root_tenants.insert(tenant_id.slot());
                } else {
                    self.credit_tenant_chars(&tenant_id, edge_chars + NODE_WEIGHT);
                }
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
        let remote_tree = Tree::from_snapshot(snapshot);
        self.merge_tree(&remote_tree);
    }

    /// Merge another tree into this tree from one consistent capture of `remote` (remote wins on a
    /// newer epoch). After 8 tries that each meet a write to `remote` in flight, the capture blocks
    /// new writes to `remote` until the in-flight ones finish and the capture ends.
    pub fn merge_tree(&self, remote: &Tree) {
        if Arc::ptr_eq(&self.root, &remote.root) {
            return;
        }
        let remote_nodes = Self::clone_remote_for_merge(remote);
        #[cfg(test)]
        if let Some(hook) = MERGE_AFTER_CLONE_HOOK.with(|cell| cell.borrow_mut().take()) {
            hook();
        }
        let _mutation = self.enter_mutation();
        self.active_merges.fetch_add(1, Ordering::AcqRel);
        self.merge_epoch.fetch_add(1, Ordering::Release);
        let _guard = MergeEpochGuard {
            active_merges: &self.active_merges,
            merge_epoch: &self.merge_epoch,
        };
        self.merge_nodes(&self.root, &remote_nodes);
    }

    fn capture_remote_tree(remote_root: &NodeRef) -> Vec<RemoteNode> {
        struct CapturedChild {
            key: char,
            source: NodeRef,
            text: NodeText,
            tenants: TenantHashMap<u64>,
            last_tenant: Option<TenantKey>,
        }

        let (root_text, root_tenants, root_last_tenant) = {
            let text_guard = remote_root.text.read();
            let text = text_guard.clone_text();
            let tenants = snapshot_tenant_map(remote_root);
            let last_tenant = remote_root
                .last_tenant
                .read()
                .clone()
                .filter(|t| tenants.contains_key(t));
            (text, tenants, last_tenant)
        };

        let mut nodes = vec![RemoteNode {
            text: root_text,
            tenants: root_tenants,
            last_tenant: root_last_tenant,
            children: Vec::new(),
        }];
        let mut sources = vec![Arc::clone(remote_root)];
        let mut captured: Vec<CapturedChild> = Vec::new();

        let mut cursor = 0usize;
        while cursor < nodes.len() {
            captured.clear();
            captured.extend(sources[cursor].children.iter().map(|entry| {
                let key = *entry.key();
                let source = Arc::clone(entry.value());
                let text_guard = source.text.read();
                let text = text_guard.clone_text();
                let tenants = snapshot_tenant_map(&source);
                let last_tenant = source
                    .last_tenant
                    .read()
                    .clone()
                    .filter(|t| tenants.contains_key(t));
                drop(text_guard);
                CapturedChild {
                    key,
                    source,
                    text,
                    tenants,
                    last_tenant,
                }
            }));
            captured.sort_by_key(|child| child.key);
            let mut child_links = Vec::with_capacity(captured.len());
            for child in captured.drain(..) {
                let child_idx = nodes.len();
                nodes.push(RemoteNode {
                    text: child.text,
                    tenants: child.tenants,
                    last_tenant: child.last_tenant,
                    children: Vec::new(),
                });
                sources.push(child.source);
                child_links.push((child.key, child_idx));
            }
            nodes[cursor].children = child_links;
            cursor += 1;
        }

        nodes
    }

    fn clone_remote_for_merge(remote: &Tree) -> Vec<RemoteNode> {
        const OPTIMISTIC_ATTEMPTS: usize = 8;
        // Declared before `waiters_guard` so drop clears `quiesce_waiters` before unlocking.
        let mut quiesce_guard = None;
        let mut waiters_guard = None;
        let mut attempts = 0usize;

        let q = &remote.quiesce;
        loop {
            if attempts == OPTIMISTIC_ATTEMPTS {
                quiesce_guard = Some(q.quiesce_lock.write());
                q.quiesce_waiters.fetch_add(1, Ordering::SeqCst);
                waiters_guard = Some(QuiesceWaitersGuard { quiesce: q });
            }

            let f0 = q.mutations_finished.load(Ordering::Acquire);
            let s0 = q.mutations_started.load(Ordering::SeqCst);
            if s0 != f0 {
                attempts = attempts.saturating_add(1);
                std::thread::yield_now();
                continue;
            }

            let arena = Self::capture_remote_tree(&remote.root);
            if q.mutations_started.load(Ordering::SeqCst) == s0 {
                drop(waiters_guard);
                drop(quiesce_guard);
                return arena;
            }
            attempts = attempts.saturating_add(1);
        }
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

        self.merge_remote_tenants(local_root, None, &remote_nodes[0].tenants, || {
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
            let pt = match frame.pending {
                PendingRemote::Children { node_idx, .. }
                | PendingRemote::Remainder { node_idx, .. } => &remote_nodes[node_idx].tenants,
            };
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
            let pf = (!Arc::ptr_eq(&local, &self.root)).then_some((&local, pt));
            let mut above = pf.and_then(|_| Self::node_link(&local));
            let remote_node = &remote_nodes[remote_idx];
            let rt = &remote_node.tenants;
            let remote_text = remainder_text.as_ref().unwrap_or(&remote_node.text);

            let mut cloned_graft: Option<(NodeRef, TenantHashMap<usize>)> = None;
            loop {
                let edge = above.as_ref().and_then(|(p, k)| p.children.get(k));
                if pf.is_some() && !edge.as_deref().is_some_and(|e| Arc::ptr_eq(e, &local)) {
                    drop(edge);
                    above = above.and_then(|(ap, ak)| {
                        Self::node_link(&local).filter(|(p, k)| !Arc::ptr_eq(p, &ap) || *k != ak)
                    });
                    if above.is_some() {
                        continue;
                    }
                    stack.pop();
                    break;
                }
                let _extend = pf.map(|(p, _)| ExtendGuard::lock(p));
                hook!(on_extend_publish(pf.is_some() && cloned_graft.is_some()));
                match local.children.entry(rc) {
                    Entry::Vacant(entry) => {
                        if let Some((cloned, deltas)) = cloned_graft.take() {
                            if deltas.keys().any(|t| lost_on_parent(pf, t)) {
                                drop((entry, _extend, edge));
                                continue;
                            }
                            for (tenant_id, chars) in deltas {
                                self.add_tenant_chars(&tenant_id, chars);
                            }
                            local.children_epoch.fetch_add(1, Ordering::SeqCst);
                            entry.insert(cloned);
                            break;
                        }
                        // Drop `entry` before cloning so the shard write lock covers only delta credit and insert.
                        drop((entry, _extend, edge));
                        cloned_graft = Self::clone_subtree_as(
                            remote_nodes,
                            remote_idx,
                            remote_text.clone_text(),
                            Some(&local),
                            pf,
                        );
                        hook!(on_clone_done(pf.is_some()));
                        if cloned_graft.is_none() {
                            break;
                        }
                    }
                    Entry::Occupied(mut entry) => {
                        let local_child = Arc::clone(entry.get());
                        let local_text = local_child.text.read();
                        let local_chars = local_text.char_count();
                        let remote_chars = remote_text.char_count();
                        let shared = shared_prefix_count(local_text.as_str(), remote_text.as_str());

                        if shared == local_chars && shared == remote_chars {
                            self.merge_remote_tenants(&local_child, pf, rt, || local_chars);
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
                            self.merge_remote_tenants(&local_child, pf, rt, || local_chars);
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
                            let mut tenant_map = local_child.tenant_last_access_time.clone();
                            tenant_map
                                .for_each_key_mut(|k| self.credit_tenant_chars(k, NODE_WEIGHT));
                            let split_node = Arc::new(Node {
                                children: new_children_map(),
                                text: RwLock::new(split_text),
                                tenant_last_access_time: tenant_map,
                                parent: RwLock::new(Some(Arc::downgrade(&local))),
                                parent_ptr: AtomicUsize::new(Arc::as_ptr(&local) as usize),
                                last_tenant: RwLock::new(local_child.last_tenant.read().clone()),
                                leaf_state: AtomicU32::new(0),
                                path_hash: AtomicU64::new(0),
                                children_epoch: AtomicU64::new(0),
                            });
                            self.merge_remote_tenants(&split_node, pf, rt, || shared);

                            split_node
                                .children
                                .insert(local_remainder_first, Arc::clone(&local_child));
                            *local_child.parent.write() = Some(Arc::downgrade(&split_node));
                            local_child
                                .parent_ptr
                                .store(Arc::as_ptr(&split_node) as usize, Ordering::Release);
                            *local_child_text_write = local_remainder_text;
                            drop(local_child_text_write);

                            local.children_epoch.fetch_add(1, Ordering::SeqCst);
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

    fn merge_remote_tenants(
        &self,
        node: &NodeRef,
        parent: ParentFilter<'_>,
        remote_tenants: &TenantHashMap<u64>,
        edge_chars: impl Fn() -> usize,
    ) {
        let weight = self.weight_of(node);
        for (tenant_id, &remote_epoch) in remote_tenants {
            if lost_on_parent(parent, tenant_id) {
                continue;
            }
            if !node.tenant_last_access_time.contains_key(tenant_id)
                && self.attach_counted(node, tenant_id, edge_chars() + weight, remote_epoch)
            {
                hook!(on_merge_attach(weight > 0));
            } else {
                node.tenant_last_access_time
                    .touch_existing(tenant_id, remote_epoch);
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
        pf: ParentFilter<'_>,
    ) -> Option<(NodeRef, TenantHashMap<usize>)> {
        hook!(on_clone_start(pf.is_some()));
        let lost = std::cell::RefCell::new(TenantHashMap::<bool>::default());
        let mut deltas: TenantHashMap<usize> = TenantHashMap::default();
        let build_node = |node: &RemoteNode,
                          text: NodeText,
                          parent_ref: Option<&NodeRef>,
                          deltas: &mut TenantHashMap<usize>|
         -> NodeRef {
            let chars = text.char_count();
            let tenant_map = new_tenant_map();
            let mut lost = lost.borrow_mut();
            for (tenant_id, &epoch) in &node.tenants {
                if pf.is_some()
                    && *lost.entry(TenantKey::clone(tenant_id)).or_insert_with(|| {
                        hook!(on_clone_probe);
                        lost_on_parent(pf, tenant_id)
                    })
                {
                    continue;
                }
                tenant_map.insert(TenantKey::clone(tenant_id), epoch);
                *deltas.entry(TenantKey::clone(tenant_id)).or_insert(0) += chars + NODE_WEIGHT;
            }
            let last = node
                .last_tenant
                .clone()
                .filter(|t| tenant_map.contains_key(t));
            Arc::new(Node {
                children: new_children_map(),
                text: RwLock::new(text),
                tenant_last_access_time: tenant_map,
                parent: RwLock::new(parent_ref.map(Arc::downgrade)),
                parent_ptr: AtomicUsize::new(parent_ref.map_or(0, |p| Arc::as_ptr(p) as usize)),
                last_tenant: RwLock::new(last),
                leaf_state: AtomicU32::new(0),
                path_hash: AtomicU64::new(0),
                children_epoch: AtomicU64::new(0),
            })
        };

        let root_clone = build_node(&remote_nodes[root_idx], root_text, parent, &mut deltas);
        let mut stack = vec![(root_idx, Arc::clone(&root_clone))];
        let mut edges = Vec::new();
        while let Some((src_idx, dst)) = stack.pop() {
            for &(key, child_idx) in &remote_nodes[src_idx].children {
                hook!(on_clone_child(pf.is_some()));
                let child = &remote_nodes[child_idx];
                let dst_child = build_node(child, child.text.clone_text(), Some(&dst), &mut deltas);
                dst.children.insert(key, Arc::clone(&dst_child));
                if pf.is_some() && dst_child.tenant_last_access_time.is_empty() {
                    edges.push((Arc::clone(&dst), key, Arc::clone(&dst_child)));
                }
                stack.push((child_idx, dst_child));
            }
        }
        for (p, k, _) in edges.into_iter().rev().filter(|(_, _, c)| c.is_empty()) {
            p.children.remove(&k);
        }
        (pf.is_none() || !root_clone.is_empty()).then_some((root_clone, deltas))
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

#[cfg(test)]
#[expect(clippy::print_stdout, reason = "test diagnostics")]
#[path = "../tests/unit/string_tree/tests.rs"]
mod tests;
