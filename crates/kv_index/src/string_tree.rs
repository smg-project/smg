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
use rustc_hash::FxBuildHasher;

use super::{
    common::{
        credit_size_row, ensure_root_rows, intern_tenant, MatchResult, SizeMap, TenantBitset,
        TenantHashBuilder, TenantId, TenantKey, TenantMap, MATCHED_TENANTS_CAP,
    },
    RadixTree,
};
use crate::snapshot::{SnapshotNode, TreeSnapshot};

type NodeRef = Arc<Node>;
type NodePair = (NodeRef, NodeRef);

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
fn new_tenant_map() -> TenantMap<u64> {
    DashMap::with_hasher_and_shard_amount(TenantHashBuilder::default(), NODE_SHARD_COUNT)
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
enum Naming {
    None,
    Newest(u64),
    UnlessNamed(u64),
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

#[cfg(test)]
thread_local! {
    static SPLIT_WALK_CHARS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PATH_LOOKUP_RETRY_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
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
static EPOCH_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Get the next epoch value for LRU timestamp ordering.
/// Uses fetch_add for lock-free, monotonically increasing values.
/// Relaxed ordering is sufficient since we only need eventual consistency
/// for approximate LRU behavior.
#[inline]
fn get_epoch() -> u64 {
    EPOCH_COUNTER.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug)]
struct Node {
    /// Children nodes indexed by first character.
    /// Using custom hasher optimized for char keys.
    children: DashMap<char, NodeRef, CharHasherBuilder>,
    text: RwLock<NodeText>,
    tenant_last_access_time: TenantMap<u64>,
    parent: RwLock<Option<Weak<Node>>>,
    /// Parent `Arc<Node>` address for lock-free stale-edge checks (compared only, never dereferenced).
    parent_ptr: AtomicUsize,
    last_tenant: RwLock<Option<TenantKey>>,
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
    fn matched_tenants(&self) -> Vec<TenantId> {
        self.tenant_last_access_time
            .iter()
            .take(MATCHED_TENANTS_CAP)
            .map(|entry| Arc::clone(entry.key()))
            .collect()
    }

    /// Returns true when this call newly attached the tenant, the atomic winner under concurrency,
    /// so char accounting tied to it is exact.
    fn attach_tenant_if_absent(&self, tenant: &TenantKey, timestamp: u64) -> bool {
        match self.tenant_last_access_time.entry(TenantKey::clone(tenant)) {
            Entry::Occupied(_) => false,
            Entry::Vacant(entry) => {
                entry.insert(timestamp);
                true
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.children.is_empty() && self.tenant_last_access_time.is_empty()
    }
}

/// A split re-parents a node in the same `text` write section that truncates it, so walkers check
/// this under their `text` read guard to reject a child seen through a stale edge.
#[inline]
fn node_parent_is(node: &NodeRef, parent: &NodeRef) -> bool {
    node.parent_ptr.load(Ordering::Acquire) == Arc::as_ptr(parent) as usize
}

#[derive(Debug)]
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
                tenant_last_access_time: DashMap::with_hasher_and_shard_amount(
                    TenantHashBuilder::default(),
                    ROOT_SHARD_COUNT,
                ),
                parent: RwLock::new(None),
                parent_ptr: AtomicUsize::new(0),
                last_tenant: RwLock::new(None),
                path_hash: AtomicU64::new(0),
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
        }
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
    /// `path_hash` only when it carries no hash yet.
    pub fn insert_text_with_hash_unless_named(&self, text: &str, tenant: &str, path_hash: u64) {
        self.insert_text_hashed(text, tenant, Naming::UnlessNamed(path_hash));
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
            Naming::Newest(path_hash) => self.record_hash(node, Some(path_hash)),
            Naming::UnlessNamed(path_hash) => {
                if node.path_hash.load(Ordering::Relaxed) == 0 {
                    self.claim_unless_named(node, path_hash);
                }
            }
        }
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
        let tenant_id = intern_tenant(tenant);

        ensure_root_rows(
            &self.root_tenants,
            &self.root.tenant_last_access_time,
            &self.tenant_char_count,
            &tenant_id,
        );

        self.insert_from(text, None, tenant_id, naming);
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
            // the evictor's child check waits on this guard
            let parent_text = above.as_ref().map(|_| {
                let g = prev.text.read();
                prev.tenant_last_access_time.get(&tenant_id).map(|_| g)
            });
            if matches!(parent_text, Some(None)) {
                drop((parent_text, edge));
                (above, prev, remaining) = (None, Arc::clone(&self.root), text);
                continue;
            }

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
                        parent_ptr: AtomicUsize::new(Arc::as_ptr(&prev) as usize),
                        last_tenant: RwLock::new(Some(TenantKey::clone(&tenant_id))),
                        path_hash: AtomicU64::new(0),
                    });

                    self.add_tenant_chars(&tenant_id, remaining_char_count + NODE_WEIGHT);
                    new_node
                        .tenant_last_access_time
                        .insert(TenantKey::clone(&tenant_id), epoch);
                    self.record(&new_node, naming);

                    entry.insert(new_node);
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
                        let tenant_map = matched_node.tenant_last_access_time.clone();
                        let last_tenant = matched_node.last_tenant.read().clone();
                        let new_node = Arc::new(Node {
                            text: RwLock::new(matched_text),
                            children: new_children_map(),
                            parent: RwLock::new(Some(Arc::downgrade(&prev))),
                            parent_ptr: AtomicUsize::new(Arc::as_ptr(&prev) as usize),
                            tenant_last_access_time: tenant_map,
                            last_tenant: RwLock::new(last_tenant),
                            path_hash: AtomicU64::new(0),
                        });
                        // The prefix node counts one node weight more per cloned tenant, before any
                        // walker can reach it.
                        for entry in &new_node.tenant_last_access_time {
                            self.add_tenant_chars(entry.key(), NODE_WEIGHT);
                        }
                        // Populate the split node's child link before exposing it via
                        // `matched_node.parent`, so upward readers never see a half-linked split.
                        new_node
                            .children
                            .insert(first_new_char, Arc::clone(&matched_node));
                        *matched_node.parent.write() = Some(Arc::downgrade(&new_node));
                        matched_node
                            .parent_ptr
                            .store(Arc::as_ptr(&new_node) as usize, Ordering::Release);
                        *matched_node_text_write = contracted_text;
                        drop(matched_node_text_write);

                        // Attach before publication: the node is unreachable, so the return is
                        // authoritative and the prefix is credited exactly once even against a
                        // concurrent same-tenant replay.
                        if new_node.attach_tenant_if_absent(&tenant_id, 0) {
                            self.add_tenant_chars(&tenant_id, matched_text_count + NODE_WEIGHT);
                        }

                        entry.insert(Arc::clone(&new_node));

                        InsertStep::Continue {
                            next_prev: new_node,
                            advance_bytes: shared_bytes,
                        }
                    } else {
                        self.attach_counted(
                            &matched_node,
                            &tenant_id,
                            matched_node_text_count + NODE_WEIGHT,
                        );
                        drop(matched_node_text);

                        InsertStep::Continue {
                            next_prev: matched_node,
                            advance_bytes: shared_bytes,
                        }
                    }
                }
            };

            drop(parent_text);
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

        // Stamp only if still owned so a concurrent eviction cannot suffer an uncounted reattach;
        // hold the guard across hash publication so eviction cannot detach before `record`.
        let epoch = get_epoch();
        if let Some(mut stamp) = prev.tenant_last_access_time.get_mut(&tenant_id) {
            *stamp = epoch;
            self.record(&prev, naming);
        };
    }

    /// Matches `text` against the tree and returns the tenant to route to with the matched and
    /// input character counts.
    pub fn match_prefix_with_counts(&self, text: &str) -> PrefixMatchResult {
        let mut remaining = text;
        let mut matched_chars = 0;
        let mut consumed_chars = 0usize;
        let mut prev = Arc::clone(&self.root);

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
                drop(matched_text_guard);

                if shared_count == matched_node_text_count {
                    matched_chars += shared_count;
                    consumed_chars += shared_count;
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

        let input_char_count = consumed_chars + remaining.chars().count();

        let (tenant, took_slow_path) = self.resolve_tenant_readonly(&curr);
        self.finish_match(
            &curr,
            tenant,
            took_slow_path,
            matched_chars,
            input_char_count,
        )
    }

    /// The fused walk resolves through this before its insert adds the inserting tenant, so the
    /// slow-path tenant pick sees the tree as a standalone match would.
    #[expect(
        clippy::unused_self,
        reason = "method logically belongs to the tree; the match's tenant resolution"
    )]
    fn resolve_tenant_readonly(&self, node: &NodeRef) -> (TenantKey, bool) {
        let cached = node.last_tenant.read();
        if let Some(ref t) = *cached {
            if node.tenant_last_access_time.contains_key(t) {
                return (TenantKey::clone(t), false);
            }
        }
        drop(cached);
        let t = node
            .tenant_last_access_time
            .iter()
            .next()
            .map(|kv| TenantKey::clone(kv.key()))
            .unwrap_or_else(|| intern_tenant("empty"));
        (t, true)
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
        let mut path: Vec<NodeRef> = Vec::with_capacity(16);
        let mut keys: Vec<char> = Vec::with_capacity(16);
        let mut current: Option<usize> = None;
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
                    path.push(matched_node);
                    keys.push(first_char);
                    current = Some(path.len() - 1);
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
        let input_char_count = consumed_chars + remaining.chars().count();

        let match_curr: &NodeRef = match (&partial, current) {
            (Some(node), _) => node,
            (None, Some(i)) => &path[i],
            (None, None) => &self.root,
        };
        let (match_tenant, match_slow) = self.resolve_tenant_readonly(match_curr);
        let matched_key = TenantKey::clone(&match_tenant);
        let result = self.finish_match(
            match_curr,
            match_tenant,
            match_slow,
            matched_chars,
            input_char_count,
        );

        let Some(tenant) = select(&result) else {
            return result;
        };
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

        // Each attach is made under the parent's child entry after confirming it still names the
        // node, so it serializes with `detach_if_empty` and never credits a detached node.
        let mut lost_edge = false;
        for (i, node) in path.iter().enumerate() {
            if node.tenant_last_access_time.contains_key(&tenant_id) {
                continue;
            }
            let parent = if i == 0 { &self.root } else { &path[i - 1] };
            // the evictor's child check waits on this guard
            let parent_text = i.checked_sub(1).map(|_| {
                let g = parent.text.read();
                parent.tenant_last_access_time.get(&tenant_id).map(|_| g)
            });
            if matches!(parent_text, Some(None)) {
                lost_edge = true;
                break;
            }
            let edge = parent.children.get(&keys[i]);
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
            self.attach_counted(node, &tenant_id, text_guard.char_count() + NODE_WEIGHT);
            drop(text_guard);
            drop(edge);
            drop(parent_text);
        }

        if lost_edge {
            self.insert_from(
                text,
                None,
                tenant_id,
                path_hash.map_or(Naming::None, Naming::Newest),
            );
        } else if remaining.is_empty() {
            let epoch = get_epoch();
            let leaf = match current {
                Some(i) => &path[i],
                None => &self.root,
            };
            if let Some(mut stamp) = leaf.tenant_last_access_time.get_mut(&tenant_id) {
                *stamp = epoch;
                self.record_hash(leaf, path_hash);
            }
        } else {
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

    #[expect(
        clippy::unused_self,
        reason = "method logically belongs to the tree; the match's tail"
    )]
    fn finish_match(
        &self,
        match_node: &NodeRef,
        tenant: TenantKey,
        took_slow_path: bool,
        matched_chars: usize,
        input_char_count: usize,
    ) -> PrefixMatchResult {
        if took_slow_path {
            *match_node.last_tenant.write() = Some(TenantKey::clone(&tenant));
        }

        // Touch only 1 in 8 to keep tenant-map contention low, and skip the synthetic "empty"
        // tenant so it never enters the tree.
        let epoch = get_epoch();
        if epoch & 0x7 == 0 && tenant.as_ref() != "empty" {
            match_node
                .tenant_last_access_time
                .alter(&tenant, |_, _| epoch);
        }

        PrefixMatchResult {
            tenant: tenant.into(),
            matched_char_count: matched_chars,
            input_char_count,
            matched_tenants: if matched_chars > 0 {
                match_node.matched_tenants()
            } else {
                Vec::new()
            },
        }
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

        curr.tenant_last_access_time
            .alter(&tenant_id, |_, _| get_epoch());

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

    /// Evict cache entries until the tree-wide size ([`Self::total_char_size`]) is at or under
    /// `max_size`.
    pub fn evict_tenant_by_size(&self, max_size: usize) {
        if self.total_char_size() <= max_size {
            return;
        }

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
                        timestamp: *timestamp,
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
            if let Some((node, timestamp)) = self.evict_leaf_and_promote(&node, &tenant) {
                pq.push(Reverse(EvictionEntry {
                    timestamp,
                    tenant,
                    node,
                }));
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

        self.evict_tenant_entries(tenant, max_chars);
    }

    /// Remove a tenant from all nodes in the tree (including root), detach nodes the removal
    /// emptied, and drop the tenant's char-count entry once it reads zero.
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
            let mut removed = 0;
            for (node, _) in &nodes {
                removed += self.remove_tenant_from_node(node, tenant_id);
                self.detach_empty_ancestors(node);
            }
            self.sub_tenant_chars(tenant_id, removed);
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
    const MAX_EVICTION_PASSES: usize = 4;

    /// Only where it reads zero: an insert may have counted since the purge read the count.
    fn drop_count_at_zero(&self, tenant_id: &TenantId) {
        self.tenant_char_count.remove_if(tenant_id, |key, count| {
            if *count == 0 {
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
                result.push((Arc::clone(child), *ts));
                drop(ts);
                stack.push(Arc::clone(child));
            }
        }
    }

    /// Reads `(first_char, parent)` under one `text` guard (`text` before `parent`, matching a
    /// split) so the pair is never half-split.
    fn node_link(node: &NodeRef) -> Option<(char, NodeRef)> {
        let text = node.text.read();
        Some((text.first_char()?, node.parent.read().as_ref()?.upgrade()?))
    }

    /// Detaches `node` and emptied ancestors, retrying when a split re-parents one (each split
    /// shortens the edge, so this ends; holding both `Arc`s avoids ABA); returns the lowest
    /// surviving non-root ancestor.
    fn detach_empty_ancestors(&self, node: &NodeRef) -> Option<NodeRef> {
        let mut current = Arc::clone(node);
        while current.is_empty() {
            let (first_char, parent) = Self::node_link(&current)?;
            if !self.detach_if_empty(&parent, first_char, &current) {
                if !current.is_empty() {
                    break;
                }
                let (new_char, new_parent) = Self::node_link(&current)?;
                if (new_char, Arc::as_ptr(&new_parent)) != (first_char, Arc::as_ptr(&parent)) {
                    continue;
                }
            }
            if Arc::ptr_eq(&parent, &self.root) {
                return None;
            }
            current = parent;
        }
        let candidate = if Arc::ptr_eq(&current, node) {
            current.parent.read().as_ref().and_then(Weak::upgrade)?
        } else {
            current
        };
        (!Arc::ptr_eq(&candidate, &self.root)).then_some(candidate)
    }

    /// `remove_if` checks the node is still this child and empty under the shard lock; the caller
    /// reads `first_char` via `node_link` before taking the entry (reverse of split order).
    fn detach_if_empty(&self, parent: &NodeRef, first_char: char, node: &NodeRef) -> bool {
        let detached = parent
            .children
            .remove_if(&first_char, |_, c| Arc::ptr_eq(c, node) && c.is_empty())
            .is_some();
        if detached {
            self.forget_hash(node);
        }
        detached
    }

    fn has_child_with_tenant(node: &NodeRef, tenant_id: &TenantId) -> bool {
        node.children
            .iter()
            .any(|c| c.tenant_last_access_time.contains_key(tenant_id))
    }

    /// Holds `text` for writing across the child check and the removal; a path that gives a child a
    /// tenant holds the parent's `text` for reading after confirming the parent still owns it.
    fn evict_leaf_and_promote(&self, node: &NodeRef, tenant: &TenantId) -> Option<(NodeRef, u64)> {
        let text = node.text.write();
        if Self::has_child_with_tenant(node, tenant)
            || node.tenant_last_access_time.remove(tenant).is_none()
        {
            return None;
        }
        self.sub_tenant_chars(tenant, text.char_count() + NODE_WEIGHT);
        drop(text);
        let mut cur = self
            .detach_empty_ancestors(node)
            .filter(|_| !Self::has_child_with_tenant(node, tenant))?;
        while !Arc::ptr_eq(&cur, &self.root) {
            if let Some(ts) = cur.tenant_last_access_time.get(tenant).map(|v| *v) {
                let live = Self::node_link(&cur).is_some_and(|(ch, p)| {
                    p.children.get(&ch).is_some_and(|c| Arc::ptr_eq(&c, &cur))
                });
                return (live && !Self::has_child_with_tenant(&cur, tenant)).then_some((cur, ts));
            }
            let next = cur.parent.read().as_ref()?.upgrade()?;
            cur = next;
        }
        None
    }

    fn evict_tenant_entries(&self, tenant: &TenantId, max_chars: usize) {
        let (mut nodes, mut pq, mut stack) = (Vec::new(), BinaryHeap::new(), Vec::new());
        'passes: for _ in 0..Self::MAX_EVICTION_PASSES {
            nodes.clear();
            stack.extend(self.root.children.iter().map(|c| c.value().clone()));
            while let Some(node) = stack.pop() {
                stack.extend(node.children.iter().map(|c| Arc::clone(&c)));
                if !Self::has_child_with_tenant(&node, tenant) {
                    if let Some(ts) = node.tenant_last_access_time.get(tenant).map(|v| *v) {
                        pq.push(Reverse((ts, nodes.len())));
                        nodes.push(node);
                    }
                }
            }
            while self.tenant_char_size(tenant) > max_chars {
                let Some(Reverse((_, idx))) = pq.pop() else {
                    continue 'passes;
                };
                if let Some((parent, ts)) = self.evict_leaf_and_promote(&nodes[idx], tenant) {
                    pq.push(Reverse((ts, nodes.len())));
                    nodes.push(parent);
                }
            }
            break;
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
                    result.push((Arc::clone(&node), *ts));
                }
            }
            for child in &node.children {
                stack.push(Arc::clone(child.value()));
            }
        }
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
        credit_size_row(&self.tenant_char_count, tenant_id, chars);
        self.total_char_count.fetch_add(chars, Ordering::Relaxed);
    }

    /// The count is written ahead of the ownership and taken back if another insert attached first,
    /// so a removal always finds the count it debits.
    fn attach_counted(&self, node: &NodeRef, tenant_id: &TenantKey, size: usize) {
        if node.tenant_last_access_time.contains_key(tenant_id) {
            return;
        }
        self.add_tenant_chars(tenant_id, size);
        if !node.attach_tenant_if_absent(tenant_id, 0) {
            self.sub_tenant_chars(tenant_id, size);
            // A removal of the tenant that ran since the count was written took it off the root, so
            // the row leaves at zero; an eviction never takes the root and keeps a zero row.
            if !self.root.tenant_last_access_time.contains_key(tenant_id) {
                self.drop_count_at_zero(tenant_id);
            }
        }
    }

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

    /// Not synchronized with concurrent mutation: callers must quiesce writers first.
    pub fn clear(&self) {
        self.clear_inner(|| {});
    }

    fn clear_inner(&self, between_children_and_tenants: impl FnOnce()) {
        self.root.children.clear();
        between_children_and_tenants();
        self.root_tenants.clear();
        self.root.tenant_last_access_time.clear();
        self.tenant_char_count.clear();
        self.root_tenants.clear();
        self.total_char_count.store(0, Ordering::Relaxed);
        self.hashed.clear();
        *self.root.text.write() = NodeText::new(String::new());
        // Advance after clearing root so iterators created concurrently never
        // observe pre-clear entries as valid after clear() returns.
        self.clear_epoch.fetch_add(1, Ordering::Release);
    }

    fn node_to_string(node: &NodeRef, prefix: &str, is_last: bool) -> String {
        let mut result = String::new();

        // Add prefix and branch character
        result.push_str(prefix);
        result.push_str(if is_last { "└── " } else { "├── " });

        // Add node text
        let node_text = node.text.read();
        result.push_str(&format!("'{}' [", node_text.as_str()));

        // Add tenant information with epoch values
        let mut tenant_info = Vec::new();
        for entry in &node.tenant_last_access_time {
            let tenant_id = entry.key();
            let epoch = entry.value();
            tenant_info.push(format!("{tenant_id} | epoch:{epoch}"));
        }

        result.push_str(&tenant_info.join(", "));
        result.push_str("]\n");

        // Process children
        let children: Vec<_> = node.children.iter().collect();
        let child_count = children.len();

        for (i, entry) in children.iter().enumerate() {
            let is_last_child = i == child_count - 1;
            let new_prefix = format!("{}{}", prefix, if is_last { "    " } else { "│   " });

            result.push_str(&Tree::node_to_string(
                entry.value(),
                &new_prefix,
                is_last_child,
            ));
        }

        result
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
        let children: Vec<_> = self.root.children.iter().collect();
        let child_count = children.len();

        for (i, entry) in children.iter().enumerate() {
            let is_last = i == child_count - 1;
            result.push_str(&Tree::node_to_string(entry.value(), "", is_last));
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
        Self::snapshot_node(&self.root, &mut nodes);
        TreeSnapshot { nodes }
    }

    fn snapshot_node(node: &Node, out: &mut Vec<SnapshotNode>) {
        let text = node.text.read();
        let edge = text.as_str().to_string();
        drop(text);

        // Collect tenants with their epochs
        let tenants: Vec<(String, u64)> = node
            .tenant_last_access_time
            .iter()
            .map(|entry| (entry.key().to_string(), *entry.value()))
            .collect();

        // Capture children list BEFORE writing child_count to ensure
        // the count matches the actual children we visit.
        let mut children: Vec<(char, NodeRef)> = node
            .children
            .iter()
            .map(|entry| (*entry.key(), entry.value().clone()))
            .collect();
        children.sort_by_key(|(c, _)| *c);

        out.push(SnapshotNode {
            edge,
            tenants,
            child_count: children.len() as u32,
        });

        for (_, child) in children {
            Self::snapshot_node(&child, out);
        }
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
    /// The snapshot must be in pre-order (parent before children) with `child_count` giving the
    /// structure.
    pub fn from_snapshot(snapshot: &TreeSnapshot) -> Self {
        let tree = Tree::new();
        if snapshot.nodes.is_empty() {
            return tree;
        }

        let mut idx = 0;
        tree.restore_node(&tree.root, &snapshot.nodes, &mut idx);
        tree
    }

    fn restore_node(&self, target: &NodeRef, nodes: &[SnapshotNode], idx: &mut usize) {
        if *idx >= nodes.len() {
            return;
        }

        let snap_node = &nodes[*idx];
        *idx += 1;

        // Set edge text
        *target.text.write() = NodeText::new(snap_node.edge.clone());

        let edge_chars = snap_node.edge.chars().count();
        for (tenant_str, epoch) in &snap_node.tenants {
            let tenant_id = intern_tenant(tenant_str);
            let listed_before = target
                .tenant_last_access_time
                .insert(TenantKey::clone(&tenant_id), *epoch)
                .is_some();

            if !listed_before {
                self.add_tenant_chars(&tenant_id, edge_chars + self.weight_of(target));
            }
        }

        // Restore children
        for _ in 0..snap_node.child_count {
            if *idx >= nodes.len() {
                break;
            }
            let child_snap = &nodes[*idx];
            let Some(first_char) = child_snap.edge.chars().next() else {
                // Empty edge for a child node — skip it. Advance idx
                // past this node and all its descendants.
                fn skip(nodes: &[SnapshotNode], idx: &mut usize) {
                    if *idx >= nodes.len() {
                        return;
                    }
                    let cc = nodes[*idx].child_count;
                    *idx += 1;
                    for _ in 0..cc {
                        skip(nodes, idx);
                    }
                }
                skip(nodes, idx);
                continue;
            };

            let child_node = Arc::new(Node {
                children: new_children_map(),
                text: RwLock::new(NodeText::empty()),
                tenant_last_access_time: new_tenant_map(),
                parent: RwLock::new(Some(Arc::downgrade(target))),
                parent_ptr: AtomicUsize::new(Arc::as_ptr(target) as usize),
                last_tenant: RwLock::new(None),
                path_hash: AtomicU64::new(0),
            });

            self.restore_node(&child_node, nodes, idx);
            // A later child under the same first character replaces the
            // earlier one: the replaced subtree gives its credit back.
            if let Some(replaced) = target.children.insert(first_char, child_node) {
                self.release_tenant_counts(&replaced);
            }
        }
    }

    /// Merge a remote snapshot into this tree.
    ///
    /// Reconstructs the remote tree from the snapshot, then walks both
    /// trees recursively, handling three cases for each child:
    /// 1. Exact edge match → recurse into both subtrees
    /// 2. Local edge is prefix of remote → descend into local, continue with remainder
    /// 3. Shared prefix shorter than both → split local node, attach remote remainder
    pub fn merge_snapshot(&self, snapshot: &TreeSnapshot) {
        if snapshot.nodes.is_empty() {
            return;
        }
        let remote_tree = Tree::from_snapshot(snapshot);
        self.merge_tree(&remote_tree);
    }

    /// Merge another tree into this tree.
    ///
    /// Walks both trees recursively. At each node, merges tenant maps
    /// (remote wins on newer epoch) and reconciles children using the
    /// three-case edge comparison.
    pub fn merge_tree(&self, remote: &Tree) {
        if std::ptr::eq(self, remote) {
            return;
        }
        self.active_merges.fetch_add(1, Ordering::AcqRel);
        self.merge_epoch.fetch_add(1, Ordering::Release);
        let _guard = MergeEpochGuard {
            active_merges: &self.active_merges,
            merge_epoch: &self.merge_epoch,
        };
        self.merge_remote_tenants(&self.root, &remote.root.tenant_last_access_time, || 0);
        self.merge_nodes(None, &self.root, &remote.root);
    }

    fn merge_nodes(&self, at: Option<(&NodeRef, char)>, local: &NodeRef, remote: &NodeRef) -> bool {
        let mut remote_children = Vec::new();
        for e in &remote.children {
            remote_children.push((*e.key(), Arc::clone(e.value())));
        }
        if remote_children.is_empty() {
            return true;
        }
        let mut remote_keys = Vec::new();
        if at.is_some() {
            for e in &remote.tenant_last_access_time {
                remote_keys.push(TenantKey::clone(e.key()));
            }
        }
        'children: for (rc, mut remote_child) in remote_children {
            while let Some((nl, nr)) = {
                let remote_edge = loop {
                    let text = remote_child.text.read();
                    if node_parent_is(&remote_child, remote) && text.first_char() == Some(rc) {
                        break text.as_str().to_string();
                    }
                    drop(text);
                    let Some(next) = remote.children.get(&rc).map(|e| Arc::clone(e.value())) else {
                        continue 'children;
                    };
                    remote_child = next;
                };
                let _edge = at.map(|(p, k)| p.children.get(&k).filter(|e| Arc::ptr_eq(e, local)));
                if matches!(_edge, Some(None)) {
                    return false;
                }
                // the evictor's child check waits on this guard
                let _parent_text = at.map(|_| {
                    let g = local.text.read();
                    remote_keys
                        .iter()
                        .all(|k| local.tenant_last_access_time.contains_key(k))
                        .then_some(g)
                });
                if matches!(_parent_text, Some(None)) {
                    return false;
                }
                self.merge_child(local, rc, Arc::clone(&remote_child), remote_edge)
            } {
                if self.merge_nodes(Some((local, rc)), &nl, &nr) {
                    break;
                }
            }
        }
        true
    }

    fn merge_child(
        &self,
        local: &NodeRef,
        rc: char,
        remote_child: NodeRef,
        remote_edge: String,
    ) -> Option<NodePair> {
        match local.children.entry(rc) {
            Entry::Occupied(mut local_entry) => {
                let local_child = local_entry.get().clone();
                let local_text = local_child.text.read();
                let local_edge = local_text.as_str().to_string();
                let shared = shared_prefix_count(&local_edge, &remote_edge);

                if shared == local_edge.chars().count() && shared == remote_edge.chars().count() {
                    // Case 1: exact match — recurse
                    let rt = &remote_child.tenant_last_access_time;
                    self.merge_remote_tenants(&local_child, rt, || local_text.char_count());
                    drop(local_text);
                    Some((local_child, remote_child))
                } else if shared == local_edge.chars().count() {
                    // Case 2: local edge is a prefix of remote edge.
                    // Descend into local child. The remote child's edge
                    // has a remainder that maps to a deeper level.
                    //
                    // First, merge remote tenants into local_child (the prefix node).
                    // The remote tenant owns the full path including this prefix.
                    self.merge_remote_tenants(
                        &local_child,
                        &remote_child.tenant_last_access_time,
                        || local_edge.chars().count(),
                    );
                    drop((local_text, local_entry));

                    let remote_remainder = advance_by_chars(&remote_edge, shared);
                    let rem_first = remote_remainder.chars().next()?;

                    // Carry the merged remote tenants on the virtual entry so
                    // the recursive step revalidates them against eviction.
                    let trimmed_remote = Self::clone_subtree_as(
                        &remote_child,
                        NodeText::new(remote_remainder.to_string()),
                        None,
                    )?;
                    let below_local_child = Arc::new(Node {
                        children: new_children_map(),
                        text: RwLock::new(NodeText::empty()),
                        tenant_last_access_time: trimmed_remote.tenant_last_access_time.clone(),
                        parent: RwLock::new(None),
                        parent_ptr: AtomicUsize::new(0),
                        last_tenant: RwLock::new(None),
                        path_hash: AtomicU64::new(0),
                    });
                    *trimmed_remote.parent.write() = Some(Arc::downgrade(&below_local_child));
                    let ptr = Arc::as_ptr(&below_local_child) as usize;
                    trimmed_remote.parent_ptr.store(ptr, Ordering::Release);
                    below_local_child.children.insert(rem_first, trimmed_remote);
                    Some((local_child, below_local_child))
                } else {
                    // Case 3: shared prefix shorter than at least one edge.
                    // Covers both "shorter than both" and "remote is prefix of local".
                    // Split local node at the shared prefix point,
                    // then attach remote remainder as a sibling.

                    // Split local edge: "Hello world" at shared=6 →
                    //   split_node edge: "Hello "
                    //   local_child edge becomes: "world"
                    let (split_text, local_remainder_text) = local_text.split_at_char(shared);
                    drop(local_text);

                    // Case 3 guarantees shared < local_edge, so remainder is non-empty.
                    let local_remainder_first = local_remainder_text.first_char()?;

                    // Create the split node (intermediate).
                    // Tenants: union of local and remote at the shared prefix.
                    let mut local_child_text_write = local_child.text.write();
                    let split_node = Arc::new(Node {
                        children: new_children_map(),
                        text: RwLock::new(split_text),
                        tenant_last_access_time: local_child.tenant_last_access_time.clone(),
                        parent: RwLock::new(Some(Arc::downgrade(local))),
                        parent_ptr: AtomicUsize::new(Arc::as_ptr(local) as usize),
                        last_tenant: RwLock::new(local_child.last_tenant.read().clone()),
                        path_hash: AtomicU64::new(0),
                    });
                    // One node more for each tenant cloned from the local
                    // child: its characters are counted, its weight is not.
                    for entry in &split_node.tenant_last_access_time {
                        self.add_tenant_chars(entry.key(), NODE_WEIGHT);
                    }
                    // Union remote tenants into the split node, updating
                    // tenant_char_count for newly added tenants.
                    let split_chars = shared;
                    self.merge_remote_tenants(
                        &split_node,
                        &remote_child.tenant_last_access_time,
                        || split_chars,
                    );

                    // Push local child down as child of split node. Re-parent
                    // inside the same `text` write section as the truncation
                    // so walkers validating the parent under a `text` read
                    // guard never see the truncated edge as top-level.
                    split_node
                        .children
                        .insert(local_remainder_first, Arc::clone(&local_child));
                    *local_child.parent.write() = Some(Arc::downgrade(&split_node));
                    local_child
                        .parent_ptr
                        .store(Arc::as_ptr(&split_node) as usize, Ordering::Release);
                    *local_child_text_write = local_remainder_text;
                    drop(local_child_text_write);

                    // Create remote remainder as another child of split node,
                    // its children cloned under it with their parent pointers
                    // rewritten.
                    let remote_remainder = advance_by_chars(&remote_edge, shared);
                    if let Some(rem_first) = remote_remainder.chars().next() {
                        if let Some(remote_subtree) = Self::clone_subtree_as(
                            &remote_child,
                            NodeText::new(remote_remainder.to_string()),
                            Some(&split_node),
                        ) {
                            self.accumulate_tenant_counts(&remote_subtree);
                            split_node.children.insert(rem_first, remote_subtree);
                        }
                        local_entry.insert(split_node);
                        None
                    } else {
                        // The remote edge ended at the split point (it is a
                        // prefix of the local edge): its children belong under
                        // the split entry, each compared against the local
                        // remainder in the children loop; the tenants re-merge
                        // as a no-op (same tenants, same epochs).
                        local_entry.insert(Arc::clone(&split_node));
                        Some((split_node, remote_child))
                    }
                }
            }
            Entry::Vacant(vacant) => {
                // No local child at this char — copy entire remote subtree
                let text = NodeText::new(remote_edge);
                if let Some(cloned) = Self::clone_subtree_as(&remote_child, text, Some(local)) {
                    self.accumulate_tenant_counts(&cloned);
                    vacant.insert(cloned);
                }
                None
            }
        }
    }

    fn merge_remote_tenants(
        &self,
        node: &NodeRef,
        remote_tenants: &TenantMap<u64>,
        edge_chars: impl Fn() -> usize,
    ) {
        let remote_entries: Vec<(TenantKey, u64)> = remote_tenants
            .iter()
            .map(|e| (TenantKey::clone(e.key()), *e.value()))
            .collect();
        for (tenant_id, remote_epoch) in remote_entries {
            match node.tenant_last_access_time.entry(tenant_id) {
                Entry::Occupied(mut local) => {
                    if remote_epoch > *local.get() {
                        *local.get_mut() = remote_epoch;
                    }
                }
                Entry::Vacant(vacant) => {
                    self.add_tenant_chars(vacant.key(), edge_chars() + self.weight_of(node));
                    vacant.insert(remote_epoch);
                }
            }
        }
    }

    /// Walk a subtree and accumulate tenant char counts into the
    /// tree-level `tenant_char_count` map.  Called after grafting a
    /// remote subtree into the local tree so that size tracking and
    /// eviction remain correct.
    fn accumulate_tenant_counts(&self, node: &NodeRef) {
        let edge_chars = node.text.read().char_count();
        for entry in &node.tenant_last_access_time {
            self.add_tenant_chars(entry.key(), edge_chars + NODE_WEIGHT);
        }
        for child_entry in &node.children {
            self.accumulate_tenant_counts(child_entry.value());
        }
    }

    /// Walk a subtree that a restore replaced and take its tenant char
    /// counts back out of the tree-level `tenant_char_count` map: the
    /// reverse of `accumulate_tenant_counts`. A count left at zero leaves
    /// where the root does not list the tenant, as it does behind a removal.
    fn release_tenant_counts(&self, node: &NodeRef) {
        let edge_chars = node.text.read().char_count();
        for entry in &node.tenant_last_access_time {
            let tenant_id = entry.key();
            self.sub_tenant_chars(tenant_id, edge_chars + NODE_WEIGHT);
            if !self.root.tenant_last_access_time.contains_key(tenant_id) {
                self.drop_count_at_zero(tenant_id);
            }
        }
        for child_entry in &node.children {
            self.release_tenant_counts(child_entry.value());
        }
    }

    /// Deep clone a subtree, setting parent pointers correctly.
    fn clone_subtree(node: &NodeRef, parent: Option<&NodeRef>) -> Option<NodeRef> {
        let text = node.text.read().clone_text();
        Self::clone_subtree_as(node, text, parent)
    }

    /// Deep clone a subtree whose root carries `text` instead of the node's own
    /// edge (a remote edge trimmed to the part below a local prefix), setting
    /// parent pointers correctly.
    fn clone_subtree_as(
        node: &NodeRef,
        text: NodeText,
        parent: Option<&NodeRef>,
    ) -> Option<NodeRef> {
        let new_node = Arc::new(Node {
            children: new_children_map(),
            text: RwLock::new(text),
            tenant_last_access_time: node.tenant_last_access_time.clone(),
            parent: RwLock::new(parent.map(Arc::downgrade)),
            parent_ptr: AtomicUsize::new(parent.map_or(0, |p| Arc::as_ptr(p) as usize)),
            last_tenant: RwLock::new(node.last_tenant.read().clone()),
            path_hash: AtomicU64::new(0),
        });

        for entry in &node.children {
            if let Some(child_clone) = Self::clone_subtree(entry.value(), Some(&new_node)) {
                new_node.children.insert(*entry.key(), child_clone);
            }
        }

        (!new_node.is_empty()).then_some(new_node)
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
