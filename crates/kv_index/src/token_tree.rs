//! Token-based radix tree over pre-tokenized input; only page-aligned prefixes are cached, as in
//! SGLang's radix cache, so a sequence shorter than one page gets no benefit.

use std::{
    borrow::Borrow,
    collections::{HashMap, HashSet, VecDeque},
    hash::{BuildHasherDefault, Hash, Hasher},
    sync::{
        atomic::{AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering},
        Arc, Weak,
    },
};

use dashmap::{mapref::entry::Entry, DashMap};
use parking_lot::RwLock as ParkingLotRwLock;
use rustc_hash::FxBuildHasher;
use tracing::debug;

use super::{
    common::{
        acquire_leaf_state, ensure_root_rows, intern_tenant, EvictGuard, MatchResult, NodeTenants,
        SizeKey, SizeMap, TenantBitset, TenantEntry, TenantHashBuilder, TenantId, TenantKey,
        FIRST_STAMP, MATCHED_TENANTS_CAP, MAX_HIT_RETRIES,
    },
    RadixTree,
};

pub type TokenId = u32;

/// Default page size, SGLang's radix cache default. `TokenTree::with_config` sets it per tree to
/// the backend's KV page size; affinity below one backend page is unusable by the engine.
pub const PAGE_SIZE: usize = 16;

/// A digest of an edge's first page, so keys can collide: walks compare the tokens, and insert
/// treats a collision as a non-match.
pub type TokenPageKey = u64;

type NodeRef = Arc<Node>;

const ROOT_SHARD_COUNT: usize = 32;
const NODE_SHARD_COUNT: usize = 2;

/// Eviction policy, matching SGLang's scheduler options.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EvictionPolicy {
    #[default]
    Lru,
    Lfu,
    Fifo,
    Mru,
    Filo,
    Priority,
}

#[inline]
fn align_to_page(len: usize, page_size: usize) -> usize {
    (len / page_size) * page_size
}

#[derive(Clone, Copy)]
enum Naming {
    None,
    Newest(u64),
    UnlessNamed(u64),
}

enum AncestorLookup {
    Found(NodeRef),
    Root,
    Detached,
}

enum AncestorPromotion {
    Promote(NodeRef, u64),
    None,
    Detached,
}

enum LeafCheck {
    Eligible(u64),
    Blocked,
    UnownedOrDetached,
}

#[derive(Clone, Copy)]
enum Debit {
    KeepRoot,
    ClearRootAtZero,
}

enum LeafRemoval<T> {
    Removed(T),
    HasChild,
    BudgetMet,
}

#[derive(Clone)]
enum UnownedStop {
    Root(Weak<Node>),
    Detached,
    Owner {
        owner: Weak<Node>,
        below: Weak<Node>,
    },
}

#[derive(Clone, Debug)]
struct TokenSpan {
    buf: Arc<[TokenId]>,
    start: u32,
    len: u32,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<TokenSpan>() == size_of::<Vec<TokenId>>());

impl TokenSpan {
    fn empty() -> Self {
        static EMPTY: std::sync::OnceLock<Arc<[TokenId]>> = std::sync::OnceLock::new();
        Self {
            buf: Arc::clone(EMPTY.get_or_init(|| Arc::from([]))),
            start: 0,
            len: 0,
        }
    }

    fn from_slice(tokens: &[TokenId]) -> Self {
        if tokens.is_empty() {
            return Self::empty();
        }
        assert!(
            tokens.len() <= u32::MAX as usize,
            "token span length exceeds u32::MAX"
        );
        #[cfg(test)]
        TOKEN_SPAN_COPIED_TOKENS.with(|n| n.set(n.get() + tokens.len()));
        Self {
            buf: Arc::from(tokens),
            start: 0,
            len: tokens.len() as u32,
        }
    }

    /// Slices `offset..offset + len`, compacting when the backing buffer exceeds twice the view so
    /// evicted siblings cannot pin dead memory.
    fn slice_compact(&self, offset: usize, len: usize) -> Self {
        debug_assert!(offset + len <= self.len as usize);
        if len.saturating_mul(2) >= self.buf.len() {
            Self {
                buf: Arc::clone(&self.buf),
                start: self.start + offset as u32,
                len: len as u32,
            }
        } else {
            Self::from_slice(&self[offset..offset + len])
        }
    }

    fn subspan(&self, offset: usize, len: usize) -> Self {
        debug_assert!(offset + len <= self.len as usize);
        Self {
            buf: Arc::clone(&self.buf),
            start: self.start + offset as u32,
            len: len as u32,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn shares_slice_at(&self, offset: usize, other: &Self) -> bool {
        Arc::ptr_eq(&self.buf, &other.buf) && self.start as usize + offset == other.start as usize
    }

    #[inline]
    fn is_contiguous_with(&self, next: &Self) -> bool {
        Arc::ptr_eq(&self.buf, &next.buf) && self.start.checked_add(self.len) == Some(next.start)
    }
}

impl std::ops::Deref for TokenSpan {
    type Target = [TokenId];

    #[inline]
    fn deref(&self) -> &[TokenId] {
        let start = self.start as usize;
        &self.buf[start..start + self.len as usize]
    }
}

impl PartialEq<[TokenId]> for TokenSpan {
    fn eq(&self, other: &[TokenId]) -> bool {
        &**self == other
    }
}

impl<const N: usize> PartialEq<[TokenId; N]> for TokenSpan {
    fn eq(&self, other: &[TokenId; N]) -> bool {
        &**self == other.as_slice()
    }
}

struct BranchNode {
    parent: usize,
    key: TokenPageKey,
    tokens: TokenSpan,
    seen_len: usize,
    rebinds: Vec<(usize, TokenSpan)>,
    children: HashMap<TokenPageKey, usize, TokenPageHasherBuilder>,
}

/// Monotone compressed-span radix trie tracking surviving initial-collection prefixes across
/// broken-link retries.
struct BranchTracker {
    nodes: Vec<BranchNode>,
    active: Vec<usize>,
    free: Vec<usize>,
    alive_tokens: usize,
}

impl BranchTracker {
    fn from_edges(edges: Vec<(usize, TokenSpan)>, page_size: usize) -> Self {
        let mut nodes = Vec::with_capacity(edges.len() + 1);
        nodes.push(BranchNode {
            parent: 0,
            key: 0,
            tokens: TokenSpan::empty(),
            seen_len: 0,
            rebinds: Vec::new(),
            children: HashMap::default(),
        });
        let mut active = Vec::with_capacity(edges.len());
        let mut edge_to_node = Vec::with_capacity(edges.len() + 1);
        edge_to_node.push(0usize);
        let mut alive_tokens = 0;
        for (parent_edge, mut tokens) in edges {
            #[cfg(test)]
            PURGE_TRACKER_STEPS.with(|n| n.set(n.get() + 1));
            let parent_id = edge_to_node[parent_edge];
            let len = align_to_page(tokens.len(), page_size);
            if len == 0 {
                edge_to_node.push(parent_id);
                continue;
            }
            tokens.len = len as u32;
            #[cfg(test)]
            PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.set(n.get() + page_size));
            let key = page_key_of(&tokens, page_size);
            let child_id = if let Some(&existing) = nodes[parent_id].children.get(&key) {
                existing
            } else {
                let id = nodes.len();
                nodes.push(BranchNode {
                    parent: parent_id,
                    key,
                    tokens,
                    seen_len: 0,
                    rebinds: Vec::new(),
                    children: HashMap::default(),
                });
                nodes[parent_id].children.insert(key, id);
                active.push(id);
                alive_tokens += len;
                id
            };
            edge_to_node.push(child_id);
        }
        #[cfg(test)]
        PURGE_TRACKER_PEAK_NODES.with(|n| n.set(n.get().max(nodes.len())));
        Self {
            nodes,
            active,
            free: Vec::new(),
            alive_tokens,
        }
    }

    fn alloc_node(&mut self, parent: usize, key: TokenPageKey, tokens: TokenSpan) -> usize {
        if let Some(id) = self.free.pop() {
            let node = &mut self.nodes[id];
            node.parent = parent;
            node.key = key;
            node.tokens = tokens;
            node.seen_len = 0;
            node.rebinds.clear();
            node.children.clear();
            id
        } else {
            let id = self.nodes.len();
            self.nodes.push(BranchNode {
                parent,
                key,
                tokens,
                seen_len: 0,
                rebinds: Vec::new(),
                children: HashMap::default(),
            });
            #[cfg(test)]
            PURGE_TRACKER_PEAK_NODES.with(|n| n.set(n.get().max(self.nodes.len())));
            id
        }
    }

    fn retire_node(&mut self, id: usize) {
        let node = &mut self.nodes[id];
        node.parent = 0;
        node.key = 0;
        node.tokens = TokenSpan::empty();
        node.seen_len = 0;
        node.rebinds.clear();
        node.children = HashMap::default();
        self.free.push(id);
    }

    fn might_match(
        &self,
        (node_id, offset): (usize, usize),
        tokens: &TokenSpan,
        page_size: usize,
    ) -> bool {
        if tokens.len() < page_size {
            return false;
        }
        let node = &self.nodes[node_id];
        if offset < node.tokens.len() {
            if node.tokens.shares_slice_at(offset, tokens) {
                return true;
            }
            #[cfg(test)]
            PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.set(n.get() + page_size));
            tokens[..page_size] == node.tokens[offset..offset + page_size]
        } else if offset == node.tokens.len() && !node.children.is_empty() {
            #[cfg(test)]
            PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.set(n.get() + page_size));
            node.children.contains_key(&page_key_of(tokens, page_size))
        } else {
            false
        }
    }

    fn mark_edge(
        &mut self,
        (mut id, mut off): (usize, usize),
        mut tokens: TokenSpan,
        page_size: usize,
    ) -> Option<(usize, usize)> {
        let aligned = align_to_page(tokens.len(), page_size);
        if aligned == 0 {
            return Some((id, off));
        }
        tokens.len = aligned as u32;
        while !tokens.is_empty() {
            let node = &mut self.nodes[id];
            if off == node.tokens.len() {
                if node.children.is_empty() {
                    return None;
                }
                #[cfg(test)]
                PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.set(n.get() + page_size));
                id = *node.children.get(&page_key_of(&tokens, page_size))?;
                off = 0;
                continue;
            }
            #[cfg(test)]
            PURGE_TRACKER_STEPS.with(|n| n.set(n.get() + 1));
            let avail_len = node.tokens.len() - off;
            let (matched, shared) = if node.tokens.shares_slice_at(off, &tokens) {
                (align_to_page(tokens.len().min(avail_len), page_size), true)
            } else {
                let avail = &node.tokens[off..];
                #[cfg(test)]
                PURGE_TRACKER_COMPARED_TOKENS
                    .with(|n| n.set(n.get() + tokens.len().min(avail.len())));
                (common_page_prefix(&tokens, avail, page_size), false)
            };
            if matched == 0 {
                return None;
            }
            let start_off = off;
            off += matched;
            node.seen_len = node.seen_len.max(off);
            if !shared {
                node.rebinds.push((start_off, tokens.subspan(0, matched)));
            }
            tokens.start += matched as u32;
            tokens.len -= matched as u32;
            if matched < avail_len && !tokens.is_empty() {
                return None;
            }
        }
        Some((id, off))
    }

    fn finish_mark(&mut self, page_size: usize) -> bool {
        let mut new_alive = 0;
        let mut new_active = Vec::new();
        let mut segments: Vec<TokenSpan> = Vec::new();
        let mut changed = false;
        let mut i = 0;
        while i < self.active.len() {
            #[cfg(test)]
            PURGE_TRACKER_STEPS.with(|n| n.set(n.get() + 1));
            let id = self.active[i];
            let (old_len, next, mut rebinds, old_tokens) = {
                let node = &mut self.nodes[id];
                let old_len = node.tokens.len();
                let seen = std::mem::take(&mut node.seen_len);
                let rebinds = std::mem::take(&mut node.rebinds);
                let next = old_len.min(seen);
                if next == 0 {
                    changed = true;
                    let parent = node.parent;
                    let key = node.key;
                    if self.nodes[parent].children.get(&key) == Some(&id) {
                        self.nodes[parent].children.remove(&key);
                    }
                    self.retire_node(id);
                    self.active.swap_remove(i);
                    continue;
                }
                if rebinds.is_empty() {
                    if next < old_len {
                        node.children.clear();
                    }
                    node.tokens.len = next as u32;
                    new_alive += next;
                    i += 1;
                    continue;
                }
                changed = true;
                (old_len, next, rebinds, node.tokens.clone())
            };

            rebinds.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.len().cmp(&a.1.len())));
            segments.clear();
            let push_segment = |segments: &mut Vec<TokenSpan>, seg: TokenSpan| {
                if let Some(last) = segments.last_mut().filter(|s| s.is_contiguous_with(&seg)) {
                    last.len += seg.len;
                } else {
                    segments.push(seg);
                }
            };
            let mut cursor = 0usize;
            for (start_off, span) in rebinds {
                if start_off < cursor || start_off >= next {
                    continue;
                }
                let seg_len = span.len().min(next - start_off);
                if seg_len == 0 {
                    continue;
                }
                if start_off > cursor {
                    push_segment(
                        &mut segments,
                        old_tokens.subspan(cursor, start_off - cursor),
                    );
                }
                push_segment(&mut segments, span.subspan(0, seg_len));
                cursor = start_off + seg_len;
            }
            if cursor < next {
                push_segment(&mut segments, old_tokens.subspan(cursor, next - cursor));
            }

            if segments.len() == 1 {
                let node = &mut self.nodes[id];
                if next < old_len {
                    node.children.clear();
                }
                if let Some(seg) = segments.pop() {
                    node.tokens = seg;
                }
            } else {
                let tail_children = if next == old_len {
                    std::mem::take(&mut self.nodes[id].children)
                } else {
                    self.nodes[id].children.clear();
                    HashMap::default()
                };
                let mut drain = segments.drain(..);
                if let Some(first) = drain.next() {
                    self.nodes[id].tokens = first;
                }
                let mut prev = id;
                for seg in drain {
                    #[cfg(test)]
                    PURGE_TRACKER_COMPARED_TOKENS.with(|n| n.set(n.get() + page_size));
                    let key = page_key_of(&seg, page_size);
                    let child_id = self.alloc_node(prev, key, seg);
                    self.nodes[prev].children.insert(key, child_id);
                    new_active.push(child_id);
                    prev = child_id;
                }
                if !tail_children.is_empty() {
                    for &grandchild in tail_children.values() {
                        self.nodes[grandchild].parent = prev;
                    }
                    self.nodes[prev].children = tail_children;
                }
            }
            new_alive += next;
            i += 1;
        }
        self.active.extend(new_active);
        if changed {
            let mut coalesced = false;
            for idx in 0..self.active.len() {
                let id = self.active[idx];
                if self.nodes[id].tokens.is_empty() || self.nodes[id].children.len() != 1 {
                    continue;
                }
                let parent = self.nodes[id].parent;
                if parent != 0
                    && self.nodes[parent].children.len() == 1
                    && self.nodes[parent]
                        .tokens
                        .is_contiguous_with(&self.nodes[id].tokens)
                {
                    continue;
                }
                let Some(&first_child) = self.nodes[id].children.values().next() else {
                    continue;
                };
                if !self.nodes[id]
                    .tokens
                    .is_contiguous_with(&self.nodes[first_child].tokens)
                {
                    continue;
                }
                let mut tail_children = std::mem::take(&mut self.nodes[id].children);
                while tail_children.len() == 1 {
                    let Some(&child_id) = tail_children.values().next() else {
                        break;
                    };
                    if !self.nodes[id]
                        .tokens
                        .is_contiguous_with(&self.nodes[child_id].tokens)
                    {
                        break;
                    }
                    #[cfg(test)]
                    PURGE_TRACKER_STEPS.with(|n| n.set(n.get() + 1));
                    let child_len = self.nodes[child_id].tokens.len;
                    tail_children = std::mem::take(&mut self.nodes[child_id].children);
                    self.retire_node(child_id);
                    self.nodes[id].tokens.len += child_len;
                    coalesced = true;
                }
                for &gc in tail_children.values() {
                    #[cfg(test)]
                    PURGE_TRACKER_REPARENTS.with(|n| n.set(n.get() + 1));
                    self.nodes[gc].parent = id;
                }
                self.nodes[id].children = tail_children;
            }
            if coalesced {
                self.active.retain(|&id| !self.nodes[id].tokens.is_empty());
            }
        }
        let shrank = new_alive < self.alive_tokens;
        self.alive_tokens = new_alive;
        shrank
    }
}

#[cfg(test)]
type ReplayAfterParentHook = Box<dyn FnMut(&NodeRef)>;

#[cfg(test)]
thread_local! {
    static CHILD_TENANT_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static EVICT_ANCESTOR_HOPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PURGE_ANCESTOR_HOPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PURGE_COLLECT_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PURGE_COLLECT_CHILDREN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PURGE_TRACKER_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PURGE_TRACKER_REPARENTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PURGE_TRACKER_PEAK_NODES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TOKEN_SPAN_COPIED_TOKENS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PURGE_TRACKER_COMPARED_TOKENS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static RETRY_ANCESTRY_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static REPLAY_AFTER_PARENT_CHECK: std::cell::RefCell<Option<ReplayAfterParentHook>> =
        const { std::cell::RefCell::new(None) };
}

/// Borrowed counterpart to [`ExtendGuard`] for cold replay attach steps.
struct ExtendRef<'a> {
    node: &'a Node,
    locked: bool,
}

impl<'a> ExtendRef<'a> {
    #[inline]
    fn lock(node: &'a Node) -> Self {
        acquire_leaf_state(&node.leaf_state);
        Self { node, locked: true }
    }
}

impl Drop for ExtendRef<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.locked {
            self.node.leaf_state.fetch_sub(1, Ordering::Release);
        }
    }
}

/// Lock order: parent `children` shard, child `leaf_state`, child `tokens`, `tenant_token_count`,
/// then node/root `tenant_last_access_time` or `hashed` rows taken by credit, debit, and hash
/// registration under the guard. Never lock a parent shard while held, and never wait for a leaf
/// guard while holding any of those rows.
struct ExtendGuard {
    node: NodeRef,
    locked: bool,
}

impl ExtendGuard {
    #[inline]
    fn unlocked(node: NodeRef) -> Self {
        Self {
            node,
            locked: false,
        }
    }

    #[inline]
    fn locked_private(node: NodeRef) -> Self {
        debug_assert_eq!(node.leaf_state.load(Ordering::Relaxed), 0);
        node.leaf_state.store(1, Ordering::Relaxed);
        Self { node, locked: true }
    }

    #[inline]
    fn acquire(&mut self) {
        debug_assert!(!self.locked);
        acquire_leaf_state(&self.node.leaf_state);
        self.locked = true;
    }

    #[inline]
    fn unlock(&mut self) {
        if self.locked {
            self.node.leaf_state.fetch_sub(1, Ordering::Release);
            self.locked = false;
        }
    }
}

impl std::ops::Deref for ExtendGuard {
    type Target = NodeRef;

    #[inline]
    fn deref(&self) -> &NodeRef {
        &self.node
    }
}

impl Drop for ExtendGuard {
    #[inline]
    fn drop(&mut self) {
        self.unlock();
    }
}

type ChildWitnesses = HashMap<(usize, TenantKey), Vec<Weak<Node>>, FxBuildHasher>;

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

#[derive(Default)]
struct TokenPageHasher(u64);

impl Hasher for TokenPageHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self
                .0
                .wrapping_add(b as u64)
                .wrapping_mul(0x517cc1b727220a95);
        }
    }

    #[inline(always)]
    fn write_u64(&mut self, key: u64) {
        self.0 = key;
    }
}

type TokenPageHasherBuilder = BuildHasherDefault<TokenPageHasher>;

#[inline]
fn new_children_map() -> DashMap<TokenPageKey, NodeRef, TokenPageHasherBuilder> {
    DashMap::with_hasher_and_shard_amount(TokenPageHasherBuilder::default(), NODE_SHARD_COUNT)
}

#[inline]
fn new_tenant_map() -> NodeTenants {
    NodeTenants::new()
}

/// Result of a prefix match: the tenant to route to, the matched and input token counts and the
/// tenants holding the matched prefix.
#[derive(Debug, Clone)]
pub struct PrefixMatchResult {
    pub tenant: TenantId,
    pub matched_token_count: usize,
    pub input_token_count: usize,
    /// At most `MATCHED_TENANTS_CAP` tenants holding the matched prefix; if more hold it,
    /// `tenant` may lie outside this list. Empty when nothing matched.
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
static GLOBAL_TIMESTAMP: AtomicU64 = AtomicU64::new(FIRST_STAMP);

fn next_timestamp() -> u64 {
    GLOBAL_TIMESTAMP.fetch_add(1, Ordering::Relaxed)
}

struct Node {
    tokens: ParkingLotRwLock<TokenSpan>,
    children: DashMap<TokenPageKey, NodeRef, TokenPageHasherBuilder>,
    tenant_last_access_time: NodeTenants,
    last_tenant: ParkingLotRwLock<Option<TenantKey>>,
    parent: ParkingLotRwLock<Weak<Node>>,
    /// Parent `Arc<Node>` address for lock-free stale-edge checks (compared only, never dereferenced).
    parent_ptr: AtomicUsize,
    page_key: ParkingLotRwLock<Option<TokenPageKey>>,
    hit_count: AtomicU64,
    creation_time: u64,
    priority: AtomicI32,
    /// High bit serializes leaf eviction against shared child extenders in the low bits.
    leaf_state: AtomicU32,
    /// `0` when no hashed insert ended here; a split leaves the hash on the node that keeps the
    /// path.
    path_hash: AtomicU64,
}

/// Takes the children apart with a stack because the derived drop would recurse one frame per
/// level; only the last owner of a child takes its children.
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
    fn new(tokens: impl AsRef<[TokenId]>) -> Self {
        Self {
            tokens: ParkingLotRwLock::new(TokenSpan::from_slice(tokens.as_ref())),
            children: new_children_map(),
            tenant_last_access_time: new_tenant_map(),
            last_tenant: ParkingLotRwLock::new(None),
            parent: ParkingLotRwLock::new(Weak::new()),
            parent_ptr: AtomicUsize::new(0),
            page_key: ParkingLotRwLock::new(None),
            hit_count: AtomicU64::new(0),
            creation_time: next_timestamp(),
            priority: AtomicI32::new(0),
            leaf_state: AtomicU32::new(0),
            path_hash: AtomicU64::new(0),
        }
    }

    fn new_root() -> Self {
        Self {
            tokens: ParkingLotRwLock::new(TokenSpan::empty()),
            children: DashMap::with_hasher_and_shard_amount(
                TokenPageHasherBuilder::default(),
                ROOT_SHARD_COUNT,
            ),
            tenant_last_access_time: NodeTenants::new(),
            last_tenant: ParkingLotRwLock::new(None),
            parent: ParkingLotRwLock::new(Weak::new()),
            parent_ptr: AtomicUsize::new(0),
            page_key: ParkingLotRwLock::new(None),
            hit_count: AtomicU64::new(0),
            creation_time: 0,                   // Root is always oldest
            priority: AtomicI32::new(i32::MIN), // Root has minimum priority (matches SGLang)
            leaf_state: AtomicU32::new(0),
            path_hash: AtomicU64::new(0),
        }
    }

    fn set_parent(&self, parent: &NodeRef, key: TokenPageKey) {
        *self.parent.write() = Arc::downgrade(parent);
        self.parent_ptr
            .store(Arc::as_ptr(parent) as usize, Ordering::Release);
        *self.page_key.write() = Some(key);
    }

    fn is_empty(&self) -> bool {
        self.tenant_last_access_time.is_empty() && self.children.is_empty()
    }

    fn get_any_tenant(&self) -> Option<TenantKey> {
        let guard = self.last_tenant.read();
        if let Some(ref tenant) = *guard {
            if self.tenant_last_access_time.contains_key(tenant) {
                return Some(TenantKey::clone(tenant));
            }
        }
        drop(guard);

        let tenant = self.tenant_last_access_time.first_key()?;
        if let Some(mut guard) = self.last_tenant.try_write() {
            *guard = Some(TenantKey::clone(&tenant));
        }
        Some(tenant)
    }

    #[inline(always)]
    fn matched_tenants(&self, named: &mut TenantKey) -> Vec<TenantId> {
        #[cfg(test)]
        tests::on_hit_gap(self);
        self.tenant_last_access_time.tenants_of_hit(named)
    }

    #[cold]
    #[inline(never)]
    fn capture_hit_keys(
        &self,
        named: &mut TenantKey,
        out: &mut [Option<TenantKey>; MATCHED_TENANTS_CAP],
    ) -> usize {
        #[cfg(test)]
        tests::on_hit_gap(self);
        self.tenant_last_access_time.capture_hit_keys(named, out)
    }

    #[inline(never)]
    fn touch_existing_tenant(&self, tenant: &TenantKey, ts: u64, track_lfu: bool) -> bool {
        if !self.tenant_last_access_time.touch_existing(tenant, ts) {
            return false;
        }
        if track_lfu {
            self.hit_count.fetch_add(1, Ordering::Relaxed);
        }
        if ts & 0xF == 0 {
            if let Some(mut guard) = self.last_tenant.try_write() {
                *guard = Some(TenantKey::clone(tenant));
            }
        }
        true
    }

    /// Returns true when this call newly attached the tenant: the atomic winner under concurrency,
    /// so token accounting tied to it is exact.
    fn touch_tenant(&self, tenant: &TenantKey, ts: u64, track_lfu: bool) -> bool {
        if track_lfu {
            self.hit_count.fetch_add(1, Ordering::Relaxed);
        }

        let newly_attached = self.tenant_last_access_time.upsert_max(tenant, ts);

        if ts & 0xF == 0 {
            if let Some(mut guard) = self.last_tenant.try_write() {
                *guard = Some(TenantKey::clone(tenant));
            }
        }

        newly_attached
    }

    /// For a match that ends inside this edge: no stamp, as the unused rest would share it.
    fn tenant_of_part(&self, track_lfu: bool) -> Option<TenantKey> {
        #[cfg(test)]
        tests::on_hit_gap(self);
        let tenant = self.get_any_tenant()?;
        if track_lfu {
            self.hit_count.fetch_add(1, Ordering::Relaxed);
        }
        Some(tenant)
    }

    /// A returned tenant is always one this call stamped, picked and stamped under the same
    /// `NodeTenants` read guard; `None` when unowned, and a match never re-attaches an evicted
    /// tenant.
    #[inline(always)]
    fn touch_any_tenant(&self, ts: u64, track_lfu: bool) -> Option<TenantKey> {
        #[cfg(test)]
        tests::on_hit_gap(self);
        // `TenantKey` is a `&'static` pointer copy, so drop `last_tenant`'s read guard before
        // taking `NodeTenants` to keep the shared read window minimal.
        let cached = self.last_tenant.read().clone();
        if let Some(tenant) = cached {
            if self.tenant_last_access_time.touch_existing(&tenant, ts) {
                if track_lfu {
                    self.hit_count.fetch_add(1, Ordering::Relaxed);
                }
                return Some(tenant);
            }
        }
        self.touch_any_tenant_miss(ts, track_lfu)
    }

    #[cold]
    #[inline(never)]
    fn touch_any_tenant_miss(&self, ts: u64, track_lfu: bool) -> Option<TenantKey> {
        let tenant = self.tenant_last_access_time.touch_first(ts)?;
        if track_lfu {
            self.hit_count.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(mut guard) = self.last_tenant.try_write() {
            *guard = Some(TenantKey::clone(&tenant));
        }
        Some(tenant)
    }
}

/// Token-based radix tree for cache-aware routing.
pub struct TokenTree {
    root: NodeRef,
    tenant_token_count: SizeMap,
    total_token_count: AtomicUsize,
    eviction_policy: EvictionPolicy,
    page_size: usize,
    hashed: DashMap<u64, Weak<Node>, FxBuildHasher>,
    /// Bumped after [`TokenTree::clear`] empties the root so parked iterators
    /// stop instead of walking subtrees unlinked by clearing the root.
    clear_epoch: Arc<AtomicU64>,
    /// Slots whose root tenant and size rows are present.
    root_tenants: TenantBitset,
}

/// A split re-parents a node in the same `tokens` write section that truncates it, so walkers check
/// this under their `tokens` read guard to reject a child seen through a stale edge.
#[inline]
fn node_parent_is(node: &NodeRef, parent: &NodeRef) -> bool {
    node.parent_ptr.load(Ordering::Acquire) == Arc::as_ptr(parent) as usize
}

struct ReplayStep {
    node: NodeRef,
    stamped: Option<TenantKey>,
    key: TokenPageKey,
    end: usize,
}

const INLINE_REST_CAP: usize = 6;

#[expect(
    clippy::large_enum_variant,
    reason = "stack-inline tail avoids heap allocation up to 8 hops while keeping Empty init/drop to one tag"
)]
enum InlineRest {
    Empty,
    Inline {
        slots: [Option<ReplayStep>; INLINE_REST_CAP],
        len: usize,
        overflow: Vec<ReplayStep>,
    },
}

/// Stack-inline replay path for `match_and_insert_inner`: 0..=2 hops touch only `first`/`second`
/// without zeroing or dropping the 6-slot tail; 3..=8 hops stay inline and >8 spill to `overflow`.
struct InlinePath {
    len: usize,
    first: Option<ReplayStep>,
    second: Option<ReplayStep>,
    rest: InlineRest,
}

const EMPTY_PATH: InlinePath = InlinePath::new();

impl InlinePath {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            len: 0,
            first: None,
            second: None,
            rest: InlineRest::Empty,
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    fn get(&self, idx: usize) -> Option<&ReplayStep> {
        match idx {
            0 => self.first.as_ref(),
            1 => self.second.as_ref(),
            _ => self.get_rest(idx - 2),
        }
    }

    #[cold]
    #[inline(never)]
    fn get_rest(&self, idx: usize) -> Option<&ReplayStep> {
        match &self.rest {
            InlineRest::Empty => None,
            InlineRest::Inline {
                slots,
                len,
                overflow,
            } => {
                if idx < *len {
                    slots[idx].as_ref()
                } else {
                    overflow.get(idx - *len)
                }
            }
        }
    }

    #[inline(always)]
    fn last(&self) -> Option<&ReplayStep> {
        self.len.checked_sub(1).and_then(|i| self.get(i))
    }

    #[inline(always)]
    fn push(&mut self, step: ReplayStep) {
        match self.len {
            0 => self.first = Some(step),
            1 => self.second = Some(step),
            _ => self.push_rest(step),
        }
        self.len += 1;
    }

    #[cold]
    #[inline(never)]
    fn push_rest(&mut self, step: ReplayStep) {
        match &mut self.rest {
            InlineRest::Empty => {
                let mut slots = [const { None }; INLINE_REST_CAP];
                slots[0] = Some(step);
                self.rest = InlineRest::Inline {
                    slots,
                    len: 1,
                    overflow: Vec::new(),
                };
            }
            InlineRest::Inline {
                slots,
                len,
                overflow,
            } => {
                if let Some(slot) = slots.get_mut(*len) {
                    *slot = Some(step);
                    *len += 1;
                } else {
                    overflow.push(step);
                }
            }
        }
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<ReplayStep> {
        let step = match self.len {
            0 => return None,
            1 => self.first.take(),
            2 => self.second.take(),
            _ => self.pop_rest(),
        };
        self.len -= 1;
        step
    }

    #[cold]
    #[inline(never)]
    fn pop_rest(&mut self) -> Option<ReplayStep> {
        match &mut self.rest {
            InlineRest::Empty => None,
            InlineRest::Inline {
                slots,
                len,
                overflow,
            } => {
                if !overflow.is_empty() {
                    return overflow.pop();
                }
                let idx = len.checked_sub(1)?;
                *len = idx;
                let step = slots[idx].take();
                if idx == 0 {
                    self.rest = InlineRest::Empty;
                }
                step
            }
        }
    }

    #[inline(always)]
    fn prefix(&self, len: usize) -> PathPrefix<'_> {
        PathPrefix { path: self, len }
    }
}

#[derive(Clone, Copy)]
struct PathPrefix<'a> {
    path: &'a InlinePath,
    len: usize,
}

impl PathPrefix<'_> {
    const EMPTY: PathPrefix<'static> = PathPrefix {
        path: &EMPTY_PATH,
        len: 0,
    };

    #[inline(always)]
    fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    fn get(&self, idx: usize) -> Option<&ReplayStep> {
        (idx < self.len).then(|| self.path.get(idx)).flatten()
    }
}

struct RetryInsert<'a, 't> {
    tokens: &'a [TokenId],
    input_token_count: usize,
    path_hash: Option<u64>,
    select: &'a mut dyn FnMut(&PrefixMatchResult) -> Option<&'t str>,
    credited_path: PathPrefix<'a>,
    emptied: &'a NodeRef,
    emptied_end: usize,
}

/// Tracks `(creation_time, edge_end)` for nodes that already received this hit's LFU count. A
/// split copies `creation_time` and `hit_count` onto a shorter prefix (`<= edge_end`), whereas a
/// suffix already split off before credit has a strictly larger `edge_end` and still gets counted.
enum LfuCredited<'a> {
    Walk1 {
        inline: [(u64, usize); 8],
        len: usize,
        overflow: Vec<(u64, usize)>,
    },
    Retry(&'a mut HashMap<u64, usize, FxBuildHasher>),
}

impl LfuCredited<'_> {
    fn walk1() -> Self {
        Self::Walk1 {
            inline: [(0, 0); 8],
            len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline(always)]
    fn contains(&self, creation_time: u64, edge_end: usize) -> bool {
        match self {
            Self::Walk1 { .. } => false,
            Self::Retry(map) => map.get(&creation_time).is_some_and(|&end| edge_end <= end),
        }
    }

    #[inline(always)]
    fn record(&mut self, creation_time: u64, edge_end: usize) {
        match self {
            Self::Walk1 {
                inline,
                len,
                overflow,
            } => match inline.get_mut(*len) {
                Some(slot) => {
                    *slot = (creation_time, edge_end);
                    *len += 1;
                }
                None => overflow.push((creation_time, edge_end)),
            },
            Self::Retry(map) => {
                map.insert(creation_time, edge_end);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn into_map(self) -> HashMap<u64, usize, FxBuildHasher> {
        let mut map = HashMap::with_hasher(FxBuildHasher);
        if let Self::Walk1 {
            inline,
            len,
            overflow,
        } = self
        {
            map.extend(inline[..len].iter().copied());
            map.extend(overflow);
        }
        map
    }
}

enum ReplayOwned {
    Owned,
    Missing,
    LostEdge,
}

#[cold]
#[inline(never)]
fn replay_serialized_owned_step(
    node: &NodeRef,
    expected_parent: &NodeRef,
    tenant_id: &TenantKey,
    ts: u64,
    track_lfu: bool,
) -> ReplayOwned {
    // Hold `tokens` read guard across parent validation and update so a concurrent
    // `split_child` either reparents first (triggering retry) or copies the updated state.
    let _tokens = node.tokens.read();
    if !node_parent_is(node, expected_parent) {
        return ReplayOwned::LostEdge;
    }
    #[cfg(test)]
    if let Some(mut f) = REPLAY_AFTER_PARENT_CHECK.with(|h| h.borrow_mut().take()) {
        f(node);
        REPLAY_AFTER_PARENT_CHECK.with(|h| *h.borrow_mut() = Some(f));
    }
    if node.touch_existing_tenant(tenant_id, ts, track_lfu) {
        ReplayOwned::Owned
    } else {
        ReplayOwned::Missing
    }
}

#[inline(always)]
fn replay_owned_step<'a>(
    node: &NodeRef,
    expected_parent: impl FnOnce() -> &'a NodeRef,
    stamped: Option<&TenantKey>,
    tenant_id: &TenantKey,
    ts: u64,
    track_lfu: bool,
) -> ReplayOwned {
    if track_lfu {
        return replay_serialized_owned_step(node, expected_parent(), tenant_id, ts, true);
    }
    if stamped.is_some_and(|t| t == tenant_id) {
        let Some(existing) = node.tenant_last_access_time.get(tenant_id) else {
            return ReplayOwned::Missing;
        };
        if existing < ts {
            return replay_serialized_owned_step(node, expected_parent(), tenant_id, ts, false);
        }
        ReplayOwned::Owned
    } else if node_parent_is(node, expected_parent()) {
        if node.touch_existing_tenant(tenant_id, ts, false) {
            ReplayOwned::Owned
        } else {
            ReplayOwned::Missing
        }
    } else {
        ReplayOwned::LostEdge
    }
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
    /// A tree with the default page size (`PAGE_SIZE`) and LRU eviction.
    pub fn new() -> Self {
        Self::with_config(PAGE_SIZE, EvictionPolicy::default())
    }

    /// A tree with `policy` and the default page size (`PAGE_SIZE`).
    pub fn with_policy(policy: EvictionPolicy) -> Self {
        Self::with_config(PAGE_SIZE, policy)
    }

    /// `page_size` must match the backend worker's page size, and `policy` should match its
    /// eviction policy.
    pub fn with_config(page_size: usize, policy: EvictionPolicy) -> Self {
        assert!(page_size >= 1, "page_size must be at least 1");
        Self {
            root: Arc::new(Node::new_root()),
            tenant_token_count: DashMap::with_hasher_and_shard_amount(
                TenantHashBuilder::default(),
                ROOT_SHARD_COUNT,
            ),
            total_token_count: AtomicUsize::new(0),
            eviction_policy: policy,
            page_size,
            hashed: DashMap::with_hasher(FxBuildHasher),
            clear_epoch: Arc::new(AtomicU64::new(0)),
            root_tenants: TenantBitset::new(),
        }
    }

    pub fn eviction_policy(&self) -> EvictionPolicy {
        self.eviction_policy
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// `len` rounded down to a whole number of pages: how many tokens of a sequence of `len` an
    /// insert stores.
    pub fn aligned_len(&self, len: usize) -> usize {
        align_to_page(len, self.page_size)
    }

    /// Inserts the page-aligned prefix of `tokens` for `tenant`; under one page inserts nothing.
    pub fn insert_tokens(&self, tokens: &[TokenId], tenant: &str) {
        self.insert_tokens_hashed(tokens, tenant, Naming::None);
    }

    /// `path_hash` is the caller's [`crate::hash_token_path`] of the page-aligned prefix of
    /// `tokens`; a sequence under one page inserts and remembers nothing.
    pub fn insert_tokens_with_hash(&self, tokens: &[TokenId], tenant: &str, path_hash: u64) {
        self.insert_tokens_hashed(tokens, tenant, Naming::Newest(path_hash));
    }

    /// The node takes `path_hash` only when it carries none, so a repair never displaces the hash
    /// this tree recorded from its own request. `stamp` is the access's, now for `None`.
    pub fn insert_tokens_with_hash_unless_named(
        &self,
        tokens: &[TokenId],
        tenant: &str,
        path_hash: u64,
        stamp: Option<u64>,
    ) {
        self.insert_tokens_stamped(tokens, tenant, Naming::UnlessNamed(path_hash), stamp, || {});
    }

    /// `false` when no live node carries the hash (evicted or never held); the caller then asks a
    /// peer for the tokens.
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
        self.insert_tokens_hashed(&path, tenant, Naming::Newest(path_hash));
        true
    }

    /// Look up the live root-to-node tokens and sorted `(tenant, epoch)` pairs for `path_hash`
    /// without walking the tree from the root.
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

    /// Number of entries in the map from path hash to node.
    pub fn hashed_paths(&self) -> usize {
        self.hashed.len()
    }

    fn path_of(&self, node: &NodeRef) -> Option<Vec<TokenId>> {
        path_from_root(&self.root, node)
    }

    /// Request and repair may race on one node; their step orders make every interleaving end with
    /// the request's hash on the node and one map entry.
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

    /// Take the entry back only when the exchange lost to a different hash: a request that named
    /// the node with this same hash wrote this same entry.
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

    fn forget_hash(&self, node: &NodeRef) {
        let path_hash = node.path_hash.load(Ordering::Relaxed);
        if path_hash != 0 {
            self.hashed.remove_if(&path_hash, |_, weak| {
                std::ptr::eq(weak.as_ptr(), Arc::as_ptr(node))
            });
        }
    }

    fn insert_tokens_hashed(&self, tokens: &[TokenId], tenant: &str, naming: Naming) {
        self.insert_tokens_stamped(tokens, tenant, naming, None, || {});
    }

    fn insert_tokens_stamped(
        &self,
        tokens: &[TokenId],
        tenant: &str,
        naming: Naming,
        stamp: Option<u64>,
        before_record: impl FnOnce(),
    ) {
        let page_size = self.page_size;
        let aligned_len = align_to_page(tokens.len(), page_size);
        if aligned_len == 0 {
            return;
        }
        let tokens = &tokens[..aligned_len];

        let tenant_id = intern_tenant(tenant);

        ensure_root_rows(
            &self.root_tenants,
            &self.root.tenant_last_access_time,
            &self.tenant_token_count,
            &tenant_id,
        );

        let track_lfu = self.eviction_policy == EvictionPolicy::Lfu;

        let ends_at = self.insert_from_crediting(
            ExtendGuard::unlocked(Arc::clone(&self.root)),
            tokens,
            tenant_id,
            stamp.unwrap_or_else(next_timestamp),
            track_lfu,
            page_size,
        );

        before_record();
        if let Some(end) = ends_at {
            self.record(&end, naming);
        }
    }

    /// Out-of-line entry for production inserts so `match_and_insert_inner` does not inline
    /// `insert_from_inner` twice and bloat its match/replay register pressure.
    #[inline(never)]
    fn insert_from_crediting(
        &self,
        current: ExtendGuard,
        remaining: &[TokenId],
        tenant_id: TenantKey,
        ts: u64,
        track_lfu: bool,
        page_size: usize,
    ) -> Option<ExtendGuard> {
        Self::insert_from_inner::<false>(
            current,
            remaining,
            &tenant_id,
            ts,
            track_lfu,
            page_size,
            PathPrefix::EMPTY,
            |n| self.add_tenant_tokens_ref(&tenant_id, n),
        )
        .1
    }

    #[cold]
    #[inline(never)]
    fn retry_insert_from_root(
        &self,
        tokens: &[TokenId],
        tenant_id: TenantKey,
        ts: u64,
        track_lfu: bool,
        page_size: usize,
        replayed: PathPrefix<'_>,
    ) -> Option<ExtendGuard> {
        Self::insert_from_inner::<true>(
            ExtendGuard::unlocked(Arc::clone(&self.root)),
            tokens,
            &tenant_id,
            ts,
            track_lfu,
            page_size,
            replayed,
            |n| self.add_tenant_tokens_ref(&tenant_id, n),
        )
        .1
    }

    /// The caller owns root bookkeeping; `credit` runs for each newly attached node under its guard,
    /// and the returned terminal node stays locked for hash registration. Non-root `current` must
    /// arrive locked with `tenant_id` already touched or verified under it.
    #[cfg(test)]
    fn insert_from(
        current: ExtendGuard,
        remaining: &[TokenId],
        tenant_id: TenantKey,
        ts: u64,
        track_lfu: bool,
        page_size: usize,
        credit: impl FnMut(usize),
    ) -> (usize, Option<ExtendGuard>) {
        Self::insert_from_inner::<false>(
            current,
            remaining,
            &tenant_id,
            ts,
            track_lfu,
            page_size,
            PathPrefix::EMPTY,
            credit,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "const-specialized shared insert/retry descent loop"
    )]
    fn insert_from_inner<const REVALIDATE: bool>(
        mut current: ExtendGuard,
        mut remaining: &[TokenId],
        tenant_id: &TenantKey,
        ts: u64,
        track_lfu: bool,
        page_size: usize,
        replayed: PathPrefix<'_>,
        mut credit: impl FnMut(usize),
    ) -> (usize, Option<ExtendGuard>) {
        let mut tokens_added = 0usize;
        let mut replayed_idx = 0usize;
        // The node the sequence ends at: the one a `Done` step names, else the
        // last node a full match descended into.
        let mut ends_at: Option<ExtendGuard> = None;

        // Carries state out of the match so the entry guard drops before `current` changes or
        // `credit` runs.
        enum InsertStep {
            Done(usize, Option<ExtendGuard>, Option<ExtendGuard>),
            Continue {
                next: ExtendGuard,
                advance: usize,
                counted: usize,
            },
        }

        while remaining.len() >= page_size {
            debug_assert!(
                current.locked || current.parent_ptr.load(Ordering::Relaxed) == 0,
                "only the root may be extended without holding its leaf guard"
            );
            let page_key = page_key_of(remaining, page_size);

            let step = match current.children.entry(page_key) {
                Entry::Vacant(entry) => {
                    let new_node = ExtendGuard::locked_private(Arc::new(Node::new(remaining)));
                    new_node.set_parent(&current, page_key);
                    new_node.touch_tenant(tenant_id, ts, track_lfu);
                    entry.insert(Arc::clone(&new_node));
                    InsertStep::Done(remaining.len(), Some(new_node), None)
                }
                Entry::Occupied(mut entry) => {
                    let child = Arc::clone(entry.get());
                    let child_tokens = child.tokens.read();
                    let child_len = child_tokens.len();

                    let common_len = common_page_prefix(remaining, &child_tokens, page_size);

                    if common_len == 0 {
                        drop(child_tokens);
                        InsertStep::Done(0, None, None)
                    } else if common_len == child_len {
                        // Full match: continue. Count the tokens only on first attach (atomic in
                        // `touch_tenant`), or repeat traffic inflates `tenant_token_count`.
                        drop(child_tokens);
                        let already_replayed = if REVALIDATE && track_lfu {
                            if let Some(step) = replayed.get(replayed_idx) {
                                if Arc::ptr_eq(&child, &step.node) {
                                    replayed_idx += 1;
                                    true
                                } else {
                                    #[cfg(test)]
                                    RETRY_ANCESTRY_CHECKS.with(|n| n.set(n.get() + 1));
                                    // Only splits copy `creation_time`, and one made before the
                                    // replay fails its parent check: this prefix has the hit.
                                    if child.creation_time == step.node.creation_time {
                                        true
                                    } else {
                                        replayed_idx = replayed.len();
                                        false
                                    }
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        let mut next = ExtendGuard::unlocked(child);
                        next.acquire();
                        let newly_attached =
                            next.touch_tenant(tenant_id, ts, track_lfu && !already_replayed);
                        InsertStep::Continue {
                            next,
                            advance: common_len,
                            counted: if newly_attached { common_len } else { 0 },
                        }
                    } else if common_len >= remaining.len() {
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
                            intermediate_node.touch_tenant(tenant_id, ts, track_lfu);

                        // Replace entry with intermediate node; the input ends at it.
                        entry.insert(Arc::clone(&intermediate_node));

                        let new_tokens = if newly_attached { common_len } else { 0 };
                        InsertStep::Done(new_tokens, Some(intermediate_node), None)
                    } else {
                        let intermediate_node = Self::split_child(
                            &current,
                            &child,
                            child_tokens,
                            page_key,
                            common_len,
                            page_size,
                        );

                        let new_remaining = &remaining[common_len..];
                        let mut new_branch: Option<ExtendGuard> = None;
                        let new_branch_tokens = if new_remaining.len() >= page_size {
                            let new_node =
                                ExtendGuard::locked_private(Arc::new(Node::new(new_remaining)));
                            let new_page_key = page_key_of(new_remaining, page_size);
                            new_node.set_parent(&intermediate_node, new_page_key);
                            new_node.touch_tenant(tenant_id, ts, track_lfu);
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
                            intermediate_node.touch_tenant(tenant_id, ts, track_lfu);

                        entry.insert(Arc::clone(&intermediate_node));

                        let common_tokens = if newly_attached { common_len } else { 0 };
                        InsertStep::Done(
                            new_branch_tokens + common_tokens,
                            new_branch,
                            Some(intermediate_node),
                        )
                    }
                }
            };

            match step {
                InsertStep::Done(added, end, extra) => {
                    if added > 0 {
                        credit(added);
                    }
                    tokens_added += added;
                    ends_at = end;
                    drop(extra);
                    break;
                }
                InsertStep::Continue {
                    next,
                    advance,
                    counted,
                } => {
                    if counted > 0 {
                        credit(counted);
                    }
                    tokens_added += counted;
                    remaining = &remaining[advance..];
                    if remaining.len() < page_size {
                        ends_at = Some(next);
                        break;
                    }
                    current = next;
                }
            }
        }

        (tokens_added, ends_at)
    }

    /// Truncation, tenant-map clone and re-parent happen in one `tokens` write section, so
    /// lock-free walkers see the pre-split or post-split node, never a truncated text via a stale
    /// edge.
    fn split_child(
        current: &NodeRef,
        child: &NodeRef,
        child_tokens: parking_lot::RwLockReadGuard<'_, TokenSpan>,
        page_key: TokenPageKey,
        common_len: usize,
        page_size: usize,
    ) -> ExtendGuard {
        let prefix_tokens = child_tokens.slice_compact(0, common_len);
        let suffix_page_key = page_key_of(&child_tokens[common_len..], page_size);
        drop(child_tokens);

        let mut child_tokens_write = child.tokens.write();
        let tenant_map = child.tenant_last_access_time.clone();
        let last_tenant = child.last_tenant.read().clone();
        let suffix_len = child_tokens_write.len() - common_len;
        if suffix_len.saturating_mul(2) >= child_tokens_write.buf.len() {
            child_tokens_write.start += common_len as u32;
            child_tokens_write.len = suffix_len as u32;
        } else {
            *child_tokens_write = TokenSpan::from_slice(&child_tokens_write[common_len..]);
        }

        let intermediate_node = ExtendGuard::locked_private(Arc::new(Node {
            tokens: ParkingLotRwLock::new(prefix_tokens),
            children: new_children_map(),
            tenant_last_access_time: tenant_map,
            last_tenant: ParkingLotRwLock::new(last_tenant),
            parent: ParkingLotRwLock::new(Arc::downgrade(current)),
            parent_ptr: AtomicUsize::new(Arc::as_ptr(current) as usize),
            page_key: ParkingLotRwLock::new(Some(page_key)),
            hit_count: AtomicU64::new(child.hit_count.load(Ordering::Relaxed)),
            creation_time: child.creation_time,
            priority: AtomicI32::new(child.priority.load(Ordering::Relaxed)),
            leaf_state: AtomicU32::new(0),
            path_hash: AtomicU64::new(0),
        }));

        // Link the child under the still-private intermediate node before exposing it via
        // `child.parent`, so upward readers never see a half-linked split.
        intermediate_node
            .children
            .insert(suffix_page_key, Arc::clone(child));
        child.set_parent(&intermediate_node, suffix_page_key);
        drop(child_tokens_write);

        intermediate_node
    }

    /// Matches `tokens` against the tree and returns the tenant to route to with the matched and
    /// input token counts.
    pub fn match_prefix_with_counts(&self, tokens: &[TokenId]) -> PrefixMatchResult {
        let page_size = self.page_size;
        let input_token_count = tokens.len();

        let aligned_len = align_to_page(tokens.len(), page_size);
        if aligned_len == 0 {
            return PrefixMatchResult {
                tenant: self
                    .root
                    .get_any_tenant()
                    .unwrap_or_else(|| intern_tenant("empty"))
                    .into(),
                matched_token_count: 0,
                input_token_count,
                matched_tenants: Vec::new(),
            };
        }
        let tokens = &tokens[..aligned_len];
        let track_lfu = self.eviction_policy == EvictionPolicy::Lfu;
        let mut walk1 = LfuCredited::walk1();
        if let Some(result) =
            self.match_prefix_once::<false>(tokens, input_token_count, track_lfu, &mut walk1)
        {
            return result;
        }
        let credited = if track_lfu {
            walk1.into_map()
        } else {
            HashMap::with_hasher(FxBuildHasher)
        };
        self.match_prefix_retry(tokens, input_token_count, track_lfu, credited)
    }

    #[cold]
    #[inline(never)]
    fn match_prefix_retry(
        &self,
        tokens: &[TokenId],
        input_token_count: usize,
        track_lfu: bool,
        mut credited: HashMap<u64, usize, FxBuildHasher>,
    ) -> PrefixMatchResult {
        for _ in 0..MAX_HIT_RETRIES {
            let mut seen = LfuCredited::Retry(&mut credited);
            if let Some(result) =
                self.match_prefix_once::<false>(tokens, input_token_count, track_lfu, &mut seen)
            {
                return result;
            }
            std::hint::spin_loop();
        }
        let mut seen = LfuCredited::Retry(&mut credited);
        self.match_prefix_once::<true>(tokens, input_token_count, track_lfu, &mut seen)
            .unwrap_or_else(|| PrefixMatchResult {
                tenant: intern_tenant("empty").into(),
                matched_token_count: 0,
                input_token_count,
                matched_tenants: Vec::new(),
            })
    }

    fn match_prefix_once<const CAPTURE: bool>(
        &self,
        tokens: &[TokenId],
        input_token_count: usize,
        track_lfu: bool,
        credited: &mut LfuCredited<'_>,
    ) -> Option<PrefixMatchResult> {
        let page_size = self.page_size;
        let mut matched_tokens = 0;
        let mut last_tenant: Option<TenantKey> = None;
        let mut last_match_node: Option<NodeRef> = None;
        let mut last_partial = false;
        let mut best_keys = [const { None }; MATCHED_TENANTS_CAP];
        let mut best_len = 0usize;
        let mut best_matched = 0usize;
        let mut best_named: Option<TenantKey> = None;
        let mut best_node: Option<(NodeRef, bool, bool)> = None;
        let mut remaining = tokens;
        let mut current = Arc::clone(&self.root);

        enum MatchStep {
            Done,
            Retry,
            Continue {
                next: NodeRef,
                advance: usize,
                tenant: Option<TenantKey>,
            },
            PartialMatch {
                matched: usize,
                tenant: Option<TenantKey>,
                node: NodeRef,
            },
        }

        while remaining.len() >= page_size {
            let page_key = page_key_of(remaining, page_size);

            let step = match current.children.get(&page_key) {
                None => MatchStep::Done,
                Some(child_ref) => 'probe: {
                    let child = Arc::clone(child_ref.value());
                    drop(child_ref);

                    let child_tokens = child.tokens.read();
                    // Stale-edge check: a split re-parents the child in the same `tokens` write
                    // section that truncates it, so a parent other than `current` means this text
                    // may start deeper; re-probe.
                    if !node_parent_is(&child, &current) {
                        drop(child_tokens);
                        std::hint::spin_loop();
                        break 'probe MatchStep::Retry;
                    }

                    let match_len = common_page_prefix(remaining, &child_tokens, page_size);

                    if match_len == 0 {
                        MatchStep::Done
                    } else {
                        let edge_len = child_tokens.len();
                        let partial = match_len < edge_len;
                        let edge_end = matched_tokens + edge_len;
                        let should_lfu =
                            track_lfu && !credited.contains(child.creation_time, edge_end);
                        let mut tenant = if partial {
                            child.tenant_of_part(should_lfu)
                        } else {
                            child.touch_any_tenant(next_timestamp(), should_lfu)
                        };

                        if tenant.is_none() {
                            MatchStep::Done
                        } else {
                            if should_lfu {
                                credited.record(child.creation_time, edge_end);
                            }
                            if CAPTURE {
                                if let Some(mut named) = tenant.take() {
                                    let walked = named.clone();
                                    let mut step_keys = [const { None }; MATCHED_TENANTS_CAP];
                                    let count = child.capture_hit_keys(&mut named, &mut step_keys);
                                    if count == 0 {
                                        break 'probe MatchStep::Done;
                                    }
                                    best_keys = step_keys;
                                    best_len = count;
                                    best_matched = matched_tokens + match_len;
                                    best_named = Some(named.clone());
                                    best_node =
                                        Some((Arc::clone(&child), named != walked, partial));
                                    tenant = Some(named);
                                }
                            }
                            drop(child_tokens);
                            if partial {
                                MatchStep::PartialMatch {
                                    matched: match_len,
                                    tenant,
                                    node: child,
                                }
                            } else {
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
                        last_partial = true;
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

        if CAPTURE {
            return Some(match (best_named, best_node) {
                (Some(named), Some((node, switched, partial))) => {
                    if !partial && switched {
                        node.touch_existing_tenant(&named, next_timestamp(), false);
                    }
                    let mut matched_tenants = Vec::with_capacity(best_len);
                    for key in best_keys[..best_len].iter().flatten() {
                        matched_tenants.push(TenantId::from(key.clone()));
                    }
                    PrefixMatchResult {
                        tenant: named.into(),
                        matched_token_count: best_matched,
                        input_token_count,
                        matched_tenants,
                    }
                }
                _ => PrefixMatchResult {
                    tenant: intern_tenant("empty").into(),
                    matched_token_count: 0,
                    input_token_count,
                    matched_tenants: Vec::new(),
                },
            });
        }

        let mut matched_tenants = Vec::new();
        if let (Some(node), Some(named)) = (last_match_node, &mut last_tenant) {
            let walked = named.clone();
            matched_tenants = node.matched_tenants(named);
            if matched_tenants.is_empty() {
                return None;
            }
            if !last_partial && *named != walked {
                node.touch_existing_tenant(named, next_timestamp(), false);
            }
        }
        Some(PrefixMatchResult {
            tenant: last_tenant.unwrap_or_else(|| intern_tenant("empty")).into(),
            matched_token_count: matched_tokens,
            input_token_count,
            matched_tenants,
        })
    }

    /// Matches `tokens` and inserts them for `tenant` in one walk down the tree.
    pub fn match_and_insert(&self, tokens: &[TokenId], tenant: &str) -> PrefixMatchResult {
        self.match_and_insert_with(tokens, move |_| Some(tenant))
    }

    /// Match in a single descent, then insert for a tenant chosen from the match result, still one
    /// top-to-bottom traversal of the prefix.
    ///
    /// The inserting tenant is derived from the match outcome (route to the matched worker on a
    /// hit, else the least-loaded worker), so it is not known until the match completes. `select`
    /// is invoked once with the [`PrefixMatchResult`]; `Some(tenant)` inserts `tokens` for it,
    /// `None` skips the insert.
    ///
    /// Equivalent to match-then-[`Self::insert_tokens`] single-threaded. Under concurrent node
    /// splits, `tenant_token_count` and routing stay exact (per-node advances are frozen at match
    /// time); only per-node access timestamps are approximate: a concurrently-split intermediate
    /// may miss a bump and evict slightly early.
    #[inline]
    pub fn match_and_insert_with<'t, F>(&self, tokens: &[TokenId], select: F) -> PrefixMatchResult
    where
        F: FnOnce(&PrefixMatchResult) -> Option<&'t str>,
    {
        let mut select = Some(select);
        self.match_and_insert_dyn(tokens, None, &mut |result| {
            select.take().and_then(|select| select(result))
        })
    }

    /// Like [`Self::match_and_insert_with`], and with `path_hash` given the node the inserted path
    /// ends at is named by it (see [`Self::insert_tokens_with_hash`]).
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
        self.match_and_insert_dyn(tokens, path_hash, &mut |result| {
            select.take().and_then(|select| select(result))
        })
    }

    /// Deliberately not generic over the closure: a generic walk is monomorphized into every
    /// calling crate at that crate's optimization level.
    fn match_and_insert_dyn<'t>(
        &self,
        tokens: &[TokenId],
        path_hash: Option<u64>,
        select: &mut dyn FnMut(&PrefixMatchResult) -> Option<&'t str>,
    ) -> PrefixMatchResult {
        self.match_and_insert_inner(tokens, path_hash, select, || {})
    }

    fn match_and_insert_inner<'t>(
        &self,
        tokens: &[TokenId],
        path_hash: Option<u64>,
        select: &mut dyn FnMut(&PrefixMatchResult) -> Option<&'t str>,
        before_record: impl FnOnce(),
    ) -> PrefixMatchResult {
        let page_size = self.page_size;
        let input_token_count = tokens.len();

        let aligned_len = align_to_page(tokens.len(), page_size);
        if aligned_len == 0 {
            // `select` still runs, so the caller's routing side effects happen as with a separate
            // match then skipped insert.
            let result = PrefixMatchResult {
                tenant: self
                    .root
                    .get_any_tenant()
                    .unwrap_or_else(|| intern_tenant("empty"))
                    .into(),
                matched_token_count: 0,
                input_token_count,
                matched_tenants: Vec::new(),
            };
            let _ = select(&result);
            return result;
        }
        let tokens = &tokens[..aligned_len];

        let track_lfu = self.eviction_policy == EvictionPolicy::Lfu;
        // One LRU stamp per request: it orders the request after every earlier one and before every
        // later one, the only property eviction needs.
        let ts = next_timestamp();

        let mut matched_tokens = 0usize;
        let mut remaining = tokens;
        let mut path = InlinePath::new();
        // How many steps of the path, from its start, have a tenant.
        let mut held = 0usize;
        let mut partial: Option<(NodeRef, TenantKey, usize)> = None;

        enum MatchStep {
            Stop,
            Retry,
            Continue {
                next: NodeRef,
                advance: usize,
                tenant: Option<TenantKey>,
            },
        }

        #[inline(never)]
        fn default_page_key(page: &[TokenId; PAGE_SIZE]) -> TokenPageKey {
            page_key_of(page, PAGE_SIZE)
        }

        while remaining.len() >= page_size {
            let page_key = match remaining.first_chunk::<PAGE_SIZE>() {
                Some(page) if page_size == PAGE_SIZE => default_page_key(page),
                _ => page_key_of(remaining, page_size),
            };
            let current_node = path.last().map_or(&self.root, |step| &step.node);

            let step = match current_node.children.get(&page_key) {
                None => MatchStep::Stop,
                Some(child_ref) => 'probe: {
                    let child = Arc::clone(child_ref.value());
                    drop(child_ref);

                    let child_tokens = child.tokens.read();
                    if !node_parent_is(&child, current_node) {
                        drop(child_tokens);
                        std::hint::spin_loop();
                        break 'probe MatchStep::Retry;
                    }
                    let match_len = common_page_prefix(remaining, &child_tokens, page_size);

                    if match_len == 0 {
                        drop(child_tokens);
                        MatchStep::Stop
                    } else if match_len < child_tokens.len() {
                        // Under the guard: a split must not come between the match and its tenant.
                        let edge_len = child_tokens.len();
                        let tenant = (held == path.len()).then(|| child.tenant_of_part(track_lfu));
                        drop(child_tokens);
                        if let Some(t) = tenant.flatten() {
                            let edge_end = matched_tokens + edge_len;
                            matched_tokens += match_len;
                            partial = Some((child, t, edge_end));
                        }
                        MatchStep::Stop
                    } else {
                        let mut tenant = None;
                        if held == path.len() {
                            tenant = child.touch_any_tenant(ts, track_lfu);
                        }
                        drop(child_tokens);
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
                        matched_tokens += advance;
                        held = path.len() + 1;
                    }
                    path.push(ReplayStep {
                        node: next,
                        stamped: tenant,
                        key: page_key,
                        end: matched_tokens,
                    });
                    remaining = &remaining[advance..];
                }
            }
        }

        let mut matched_key = None;
        let mut matched_tenants = Vec::new();
        let last = match &partial {
            Some((node, t, end)) => Some((node, t, *end)),
            None => held
                .checked_sub(1)
                .and_then(|i| path.get(i))
                .and_then(|step| Some((&step.node, step.stamped.as_ref()?, step.end))),
        };
        if let Some((node, t, emptied_end)) = last {
            let mut named = t.clone();
            matched_tenants = node.matched_tenants(&mut named);
            if matched_tenants.is_empty() {
                let mut retry = RetryInsert {
                    tokens,
                    input_token_count,
                    path_hash,
                    select,
                    credited_path: path.prefix(held),
                    emptied: node,
                    emptied_end,
                };
                return self.retry_match_and_insert(&mut retry, before_record);
            }
            if partial.is_none() && named != *t {
                node.touch_existing_tenant(&named, ts, false);
            }
            matched_key = Some(named);
        }
        let tenant = match &matched_key {
            Some(k) => Arc::clone(k),
            None => intern_tenant("empty").into(),
        };
        let result = PrefixMatchResult {
            tenant,
            matched_token_count: matched_tokens,
            input_token_count,
            matched_tenants,
        };
        let Some(tenant) = select(&result) else {
            return result;
        };
        let tenant_id = matched_key
            .filter(|k| k.as_ref() == tenant)
            .unwrap_or_else(|| intern_tenant(tenant));

        ensure_root_rows(
            &self.root_tenants,
            &self.root.tenant_last_access_time,
            &self.tenant_token_count,
            &tenant_id,
        );

        let need_terminal_guard = remaining.len() >= page_size || path_hash.is_some();
        let mut held_leaf: Option<ExtendGuard> = None;

        // Non-terminal steps that already own `tenant_id` need no leaf guard: eviction cannot strip
        // an ancestor while a descendant still owns the tenant, and a cold attach acquires the
        // parent guard and re-verifies ownership before touching the child.
        let path_len = path.len();
        let mut lost_edge = false;
        let mut replayed_len = 0usize;
        let mut terminal_locked = false;
        let mut prev_node: Option<&NodeRef> = None;
        for i in 0..path_len {
            let Some(step) = path.get(i) else {
                break;
            };
            let acquire_guard = need_terminal_guard && i + 1 == path_len;
            let mut guard = acquire_guard.then(|| ExtendRef::lock(&step.node));
            match replay_owned_step(
                &step.node,
                || prev_node.unwrap_or(&self.root),
                step.stamped.as_ref(),
                &tenant_id,
                ts,
                track_lfu,
            ) {
                ReplayOwned::Owned => {
                    if let Some(g) = guard.as_mut() {
                        g.locked = false;
                        terminal_locked = true;
                    }
                }
                ReplayOwned::LostEdge => {
                    drop(guard);
                    lost_edge = true;
                    replayed_len = i;
                    break;
                }
                ReplayOwned::Missing => {
                    // Release child guard before locking parent's leaf guard and children shard.
                    drop(guard);
                    let keep = acquire_guard.then_some(&mut terminal_locked);
                    if !self.replay_attach_step(
                        prev_node, &step.node, step.key, &tenant_id, ts, track_lfu, keep,
                    ) {
                        lost_edge = true;
                        replayed_len = i;
                        break;
                    }
                }
            }
            prev_node = Some(&step.node);
        }
        if !lost_edge {
            if let Some(last) = path.pop() {
                held_leaf = Some(ExtendGuard {
                    node: last.node,
                    locked: terminal_locked,
                });
            }
        }

        if lost_edge {
            drop(held_leaf);
            // A path node left the tree or lost parent ownership between match and replay; descend
            // from the root, merging timestamps and reattaching missing owners without repeating
            // LFU hits on already-replayed steps.
            let ends_at = self.retry_insert_from_root(
                tokens,
                tenant_id,
                ts,
                track_lfu,
                page_size,
                path.prefix(replayed_len),
            );
            before_record();
            if let Some(end) = ends_at {
                self.record_hash(&end, path_hash);
            }
        } else if remaining.len() >= page_size {
            let fall_off =
                held_leaf.unwrap_or_else(|| ExtendGuard::unlocked(Arc::clone(&self.root)));
            let ends_at = self
                .insert_from_crediting(fall_off, remaining, tenant_id, ts, track_lfu, page_size);
            before_record();
            if let Some(end) = ends_at {
                self.record_hash(&end, path_hash);
            }
        } else {
            before_record();
            let end = held_leaf.as_deref().unwrap_or(&self.root);
            self.record_hash(end, path_hash);
        }

        result
    }

    #[cold]
    #[inline(never)]
    fn retry_match_and_insert<'t>(
        &self,
        retry: &mut RetryInsert<'_, 't>,
        before_record: impl FnOnce(),
    ) -> PrefixMatchResult {
        let track_lfu = self.eviction_policy == EvictionPolicy::Lfu;
        let mut credited = HashMap::with_hasher(FxBuildHasher);
        if track_lfu {
            for i in 0..retry.credited_path.len() {
                if let Some(step) = retry.credited_path.get(i) {
                    credited.insert(step.node.creation_time, step.end);
                }
            }
            credited.insert(retry.emptied.creation_time, retry.emptied_end);
        }
        let result =
            self.match_prefix_retry(retry.tokens, retry.input_token_count, track_lfu, credited);
        if let Some(tenant) = (retry.select)(&result) {
            let naming = retry.path_hash.map_or(Naming::None, Naming::Newest);
            self.insert_tokens_stamped(retry.tokens, tenant, naming, None, before_record);
        }
        result
    }

    /// Cold replay attach: locks `parent`'s leaf guard (verifying it still owns `tenant_id`),
    /// checks the child edge under the shard guard, attaches under `node`'s leaf guard and
    /// `tokens` read guard, and credits newly attached tokens before unlocking.
    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "cold replay attach path kept out of line from match_and_insert_inner"
    )]
    fn replay_attach_step(
        &self,
        parent: Option<&NodeRef>,
        node: &NodeRef,
        key: TokenPageKey,
        tenant_id: &TenantKey,
        ts: u64,
        track_lfu: bool,
        keep_guard: Option<&mut bool>,
    ) -> bool {
        let _parent_guard = match parent {
            Some(p) => {
                let guard = ExtendRef::lock(p);
                if !p.tenant_last_access_time.contains_key(tenant_id) {
                    return false;
                }
                Some(guard)
            }
            None => None,
        };
        let parent_node = parent.unwrap_or(&self.root);
        let edge = parent_node.children.get(&key);
        if !edge
            .as_ref()
            .is_some_and(|edge| Arc::ptr_eq(edge.value(), node))
        {
            return false;
        }
        // Credit the live length under the `tokens` read guard; a concurrent split truncates
        // and clones the tenant map in one write section, and the match-time length would
        // over-credit.
        let mut node_guard = ExtendRef::lock(node);
        let node_tokens = node.tokens.read();
        let added = if node.touch_tenant(tenant_id, ts, track_lfu) {
            node_tokens.len()
        } else {
            0
        };
        drop(node_tokens);
        drop(edge);
        if added > 0 {
            self.add_tenant_tokens_ref(tenant_id, added);
        }
        if let Some(locked) = keep_guard {
            node_guard.locked = false;
            *locked = true;
        }
        true
    }

    /// Returns the prefix of `tokens` the tree matched and the tenant to route to.
    pub fn prefix_match_legacy(&self, tokens: &[TokenId]) -> (Vec<TokenId>, String) {
        let result = self.match_prefix_with_counts(tokens);
        let matched: Vec<TokenId> = tokens[..result.matched_token_count].to_vec();
        (matched, result.tenant.to_string())
    }

    pub fn get_tenant_token_counts(&self) -> HashMap<String, usize> {
        self.tenant_token_count
            .iter()
            .map(|entry| (entry.key().to_string(), *entry.value()))
            .collect()
    }

    /// Lower values are evicted first; wrapping u64→i64 casts preserve order since timestamps are
    /// monotonic counters far below `i64::MAX`.
    fn compute_eviction_priority(&self, node: &Node, last_access_time: u64) -> (i64, u64) {
        match self.eviction_policy {
            EvictionPolicy::Lru => {
                // Oldest first; the wrapping cast keeps order for nearby values
                (last_access_time as i64, 0)
            }
            EvictionPolicy::Lfu => {
                let hit_count = node.hit_count.load(Ordering::Relaxed);
                (hit_count as i64, last_access_time)
            }
            EvictionPolicy::Fifo => {
                // Oldest creation first
                (node.creation_time as i64, 0)
            }
            EvictionPolicy::Mru => {
                // Negated so the newest pops first from the min-heap; `wrapping_neg` handles
                // i64::MIN.
                ((last_access_time as i64).wrapping_neg(), 0)
            }
            EvictionPolicy::Filo => {
                // Newest creation first (negated for the min-heap)
                ((node.creation_time as i64).wrapping_neg(), 0)
            }
            EvictionPolicy::Priority => {
                let priority = node.priority.load(Ordering::Relaxed);
                (priority as i64, last_access_time)
            }
        }
    }

    /// Evict entries for a tenant down to `max_tokens`, leaf-first in the configured policy's
    /// order.
    pub fn evict_tenant(&self, tenant: &TenantId, max_tokens: usize) {
        self.evict_tenant_inner(tenant, max_tokens, || {}, || {});
    }

    fn evict_tenant_inner(
        &self,
        tenant: &TenantId,
        max_tokens: usize,
        step: impl FnMut(),
        after_remove: impl FnMut(),
    ) {
        self.evict_tenant_with_hooks(tenant, max_tokens, step, after_remove, |_| {});
    }

    fn evict_tenant_with_hooks(
        &self,
        tenant: &TenantId,
        max_tokens: usize,
        mut step: impl FnMut(),
        mut after_remove: impl FnMut(),
        mut before_leaf_check: impl FnMut(&NodeRef),
    ) {
        use std::{cmp::Reverse, collections::BinaryHeap};

        if self.tenant_token_size(tenant) <= max_tokens {
            return;
        }

        let over_budget = || self.tenant_token_size(tenant) > max_tokens;

        let mut leaves: Vec<(NodeRef, u64)> = Vec::new();
        let mut heap: BinaryHeap<Reverse<((i64, u64), usize)>> = BinaryHeap::new();
        let mut leaf_data: Vec<NodeRef> = Vec::new();
        let mut seen: HashSet<usize, FxBuildHasher> = HashSet::with_hasher(FxBuildHasher);
        let mut blocked: HashMap<usize, (Weak<Node>, Vec<TokenPageKey>), FxBuildHasher> =
            HashMap::with_hasher(FxBuildHasher);
        let mut unowned: HashMap<usize, (Weak<Node>, UnownedStop), FxBuildHasher> =
            HashMap::with_hasher(FxBuildHasher);
        let mut unowned_path: Vec<NodeRef> = Vec::new();
        let (mut total_evicted, mut stalled, mut passes) = (0usize, 0usize, 0usize);

        while passes < Self::MAX_EVICTION_PASSES {
            let pass_start = self.tenant_token_size(tenant);
            if pass_start <= max_tokens {
                break;
            }
            passes += 1;

            leaves.clear();
            self.collect_tenant_leaves(&self.root, tenant, &mut leaves);
            if leaves.is_empty() {
                break;
            }

            heap.clear();
            leaf_data.clear();
            seen.clear();
            blocked.clear();
            unowned.clear();
            leaf_data.reserve(leaves.len());
            seen.reserve(leaves.len());

            for (node, ts) in leaves.drain(..) {
                if !seen.insert(Arc::as_ptr(&node) as usize) {
                    continue;
                }
                let priority = self.compute_eviction_priority(&node, ts);
                let idx = leaf_data.len();
                leaf_data.push(node);
                heap.push(Reverse((priority, idx)));
            }

            let mut evicted = 0usize;
            let mut broken_link = false;
            while over_budget() {
                step();
                if !over_budget() {
                    break;
                }
                let Some(Reverse((_, idx))) = heap.pop() else {
                    break;
                };

                let node = &leaf_data[idx];
                seen.remove(&(Arc::as_ptr(node) as usize));
                let (node_tokens, promotion) = match self.remove_tenant_and_cleanup_with(
                    node,
                    tenant,
                    Debit::KeepRoot,
                    |cur| cur > max_tokens,
                    &seen,
                    &mut blocked,
                    &mut unowned,
                    &mut unowned_path,
                    over_budget,
                    &mut after_remove,
                    &mut before_leaf_check,
                ) {
                    LeafRemoval::Removed(result) => result,
                    LeafRemoval::HasChild => continue,
                    LeafRemoval::BudgetMet => break,
                };
                evicted += node_tokens;

                match promotion {
                    AncestorPromotion::Promote(parent_node, parent_ts) if over_budget() => {
                        if seen.insert(Arc::as_ptr(&parent_node) as usize) {
                            let priority = self.compute_eviction_priority(&parent_node, parent_ts);
                            let new_idx = leaf_data.len();
                            leaf_data.push(parent_node);
                            heap.push(Reverse((priority, new_idx)));
                        }
                    }
                    AncestorPromotion::Detached => broken_link = true,
                    AncestorPromotion::Promote(..) | AncestorPromotion::None => {}
                }
            }

            step();
            total_evicted += evicted;

            let pass_end = self.tenant_token_size(tenant);
            stalled = if pass_end < pass_start {
                0
            } else {
                stalled + 1
            };
            if !broken_link || pass_end <= max_tokens || stalled >= Self::MAX_NON_SHRINKING_PASSES {
                break;
            }
        }

        debug!(
            tenant = %tenant.as_ref(),
            evicted = total_evicted,
            remaining = self.tenant_token_size(tenant),
            policy = ?self.eviction_policy,
            "Evicted tokens from tenant (leaf-first)"
        );
    }

    fn collect_tenant_leaves(
        &self,
        node: &NodeRef,
        tenant_id: &TenantId,
        result: &mut Vec<(NodeRef, u64)>,
    ) {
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
            let stamp = node.tenant_last_access_time.get(tenant_id.as_ref());
            if let Some(ts) = stamp {
                result.push((node, ts));
            }
        }
        result[start..].reverse();
    }

    #[cfg(test)]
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
        !Self::has_child_with_tenant(node, tenant_id.as_ref())
    }

    fn has_child_with_tenant<Q: Hash + Eq + ?Sized>(node: &NodeRef, tenant: &Q) -> bool
    where
        TenantKey: Borrow<Q>,
    {
        node.children.iter().any(|c| {
            #[cfg(test)]
            CHILD_TENANT_CHECKS.with(|n| n.set(n.get() + 1));
            c.value().tenant_last_access_time.contains_key(tenant)
        })
    }

    /// Returns `HasChild` if a child still holds `tenant_id`, `BudgetMet` if `allow_remove`
    /// returned false after locking `tenant_token_count`, else the removed count and parent snapshot.
    /// The count is zero where the tenant's stamp is not under `before`.
    fn remove_tenant_if_leaf<Q: Hash + Eq + ?Sized>(
        &self,
        node: &NodeRef,
        tenant_id: &Q,
        debit: Debit,
        before: u64,
        allow_remove: impl FnOnce(usize) -> bool,
    ) -> LeafRemoval<(usize, AncestorLookup)>
    where
        SizeKey: Borrow<Q>,
        TenantKey: Borrow<Q>,
    {
        let _evict = EvictGuard::lock(&node.leaf_state);
        if Self::has_child_with_tenant(node, tenant_id) {
            return LeafRemoval::HasChild;
        }
        match self.remove_tenant_tokens(node, tenant_id, debit, before, allow_remove) {
            Some(removal) => LeafRemoval::Removed(removal),
            None => LeafRemoval::BudgetMet,
        }
    }

    fn remove_tenant_if_leaf_or_blockers<Q: Hash + Eq + ?Sized>(
        &self,
        node: &NodeRef,
        tenant_id: &Q,
    ) -> Result<(usize, AncestorLookup), Vec<TokenPageKey>>
    where
        SizeKey: Borrow<Q>,
        TenantKey: Borrow<Q>,
    {
        let _evict = EvictGuard::lock(&node.leaf_state);
        let blockers = Self::collect_tenant_blockers(node, tenant_id);
        if !blockers.is_empty() {
            return Err(blockers);
        }
        Ok(self
            .remove_tenant_tokens(node, tenant_id, Debit::KeepRoot, u64::MAX, |_| true)
            .unwrap_or((0, AncestorLookup::Root)))
    }

    fn collect_tenant_blockers<Q: Hash + Eq + ?Sized>(
        node: &NodeRef,
        tenant_id: &Q,
    ) -> Vec<TokenPageKey>
    where
        TenantKey: Borrow<Q>,
    {
        let mut blockers = Vec::new();
        for c in &node.children {
            #[cfg(test)]
            CHILD_TENANT_CHECKS.with(|n| n.set(n.get() + 1));
            if c.value().tenant_last_access_time.contains_key(tenant_id) {
                blockers.push(*c.key());
            }
        }
        blockers
    }

    fn has_live_blocker<Q: Hash + Eq + ?Sized>(
        node: &NodeRef,
        tenant_id: &Q,
        keys: &mut Vec<TokenPageKey>,
    ) -> bool
    where
        TenantKey: Borrow<Q>,
    {
        while keys.last().is_some_and(|key| {
            node.children
                .get(key)
                .is_none_or(|c| !c.value().tenant_last_access_time.contains_key(tenant_id))
        }) {
            keys.pop();
        }
        !keys.is_empty()
    }

    #[cfg(test)]
    fn remove_tenant_and_cleanup(
        &self,
        node: &NodeRef,
        tenant_id: &TenantId,
    ) -> (usize, Option<(NodeRef, u64)>) {
        let seen = HashSet::with_hasher(FxBuildHasher);
        let mut blocked = HashMap::with_hasher(FxBuildHasher);
        let mut unowned = HashMap::with_hasher(FxBuildHasher);
        let mut unowned_path = Vec::new();
        match self.remove_tenant_and_cleanup_with(
            node,
            tenant_id,
            Debit::KeepRoot,
            |_| true,
            &seen,
            &mut blocked,
            &mut unowned,
            &mut unowned_path,
            || true,
            || {},
            |_| {},
        ) {
            LeafRemoval::Removed((tokens, AncestorPromotion::Promote(p, ts))) => {
                (tokens, Some((p, ts)))
            }
            LeafRemoval::Removed((
                tokens,
                AncestorPromotion::None | AncestorPromotion::Detached,
            )) => (tokens, None),
            LeafRemoval::HasChild | LeafRemoval::BudgetMet => (0, None),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "eviction helper sharing pass dedup sets, live-budget predicate, and test hooks"
    )]
    fn remove_tenant_and_cleanup_with(
        &self,
        node: &NodeRef,
        tenant_id: &TenantId,
        debit: Debit,
        allow_remove: impl FnOnce(usize) -> bool,
        seen: &HashSet<usize, FxBuildHasher>,
        blocked: &mut HashMap<usize, (Weak<Node>, Vec<TokenPageKey>), FxBuildHasher>,
        unowned: &mut HashMap<usize, (Weak<Node>, UnownedStop), FxBuildHasher>,
        unowned_path: &mut Vec<NodeRef>,
        want_parent: impl Fn() -> bool,
        mut after_remove: impl FnMut(),
        mut before_leaf_check: impl FnMut(&NodeRef),
    ) -> LeafRemoval<(usize, AncestorPromotion)> {
        let (node_tokens, parent_snapshot) = match self.remove_tenant_if_leaf(
            node,
            tenant_id.as_ref(),
            debit,
            u64::MAX,
            allow_remove,
        ) {
            LeafRemoval::Removed(removal) => removal,
            LeafRemoval::HasChild => return LeafRemoval::HasChild,
            LeafRemoval::BudgetMet => return LeafRemoval::BudgetMet,
        };
        let mut check = |start| {
            self.eligible_tenant_ancestor(
                start,
                tenant_id,
                seen,
                blocked,
                unowned,
                unowned_path,
                &mut before_leaf_check,
            )
        };
        let promotion = if node_tokens == 0 {
            if want_parent() {
                check(parent_snapshot)
            } else {
                AncestorPromotion::None
            }
        } else {
            after_remove();
            let detached = self.detach_empty_ancestors_lookup(node);
            if want_parent() {
                match detached {
                    AncestorLookup::Root => AncestorPromotion::None,
                    AncestorLookup::Found(candidate) => {
                        match check(AncestorLookup::Found(candidate)) {
                            AncestorPromotion::Detached => check(parent_snapshot),
                            other => other,
                        }
                    }
                    AncestorLookup::Detached => check(parent_snapshot),
                }
            } else {
                AncestorPromotion::None
            }
        };
        LeafRemoval::Removed((node_tokens, promotion))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "ancestor walk shares pass-scoped seen, blocker, and unowned-hop caches"
    )]
    fn eligible_tenant_ancestor(
        &self,
        mut next: AncestorLookup,
        tenant_id: &TenantId,
        seen: &HashSet<usize, FxBuildHasher>,
        blocked: &mut HashMap<usize, (Weak<Node>, Vec<TokenPageKey>), FxBuildHasher>,
        unowned: &mut HashMap<usize, (Weak<Node>, UnownedStop), FxBuildHasher>,
        unowned_path: &mut Vec<NodeRef>,
        mut before_leaf_check: impl FnMut(&NodeRef),
    ) -> AncestorPromotion {
        unowned_path.clear();
        let mut last_unowned: Option<NodeRef> = None;
        let owner_stop = |owner: &NodeRef, below: &Option<NodeRef>| {
            below.as_ref().map(|below| UnownedStop::Owner {
                owner: Arc::downgrade(owner),
                below: Arc::downgrade(below),
            })
        };
        let (promotion, stop) = loop {
            let node = match next {
                AncestorLookup::Found(node) => node,
                AncestorLookup::Root => {
                    let stop = last_unowned
                        .as_ref()
                        .map(|top| UnownedStop::Root(Arc::downgrade(top)));
                    break (AncestorPromotion::None, stop);
                }
                AncestorLookup::Detached => {
                    break (AncestorPromotion::Detached, Some(UnownedStop::Detached));
                }
            };
            #[cfg(test)]
            EVICT_ANCESTOR_HOPS.with(|n| n.set(n.get() + 1));
            let ptr = Arc::as_ptr(&node) as usize;
            if seen.contains(&ptr) {
                unowned.remove(&ptr);
                break (AncestorPromotion::None, owner_stop(&node, &last_unowned));
            }
            if node
                .tenant_last_access_time
                .contains_key(tenant_id.as_ref())
            {
                unowned.remove(&ptr);
                before_leaf_check(&node);
                match self.classify_tenant_leaf(&node, tenant_id, blocked) {
                    LeafCheck::Eligible(ts) => {
                        let stop = owner_stop(&node, &last_unowned);
                        break (AncestorPromotion::Promote(node, ts), stop);
                    }
                    LeafCheck::Blocked => {
                        break (AncestorPromotion::None, owner_stop(&node, &last_unowned));
                    }
                    LeafCheck::UnownedOrDetached => {}
                }
            }
            // Any reattachment into a cached unowned chain must first attach its topmost hop (or
            // split that hop away from its recorded parent), so checking both validates the whole
            // shortcut in O(1).
            let mut invalidate_cached = false;
            if let Some((_, cached)) = unowned.get(&ptr) {
                match cached {
                    UnownedStop::Root(top_weak) => {
                        let Some(top) = top_weak.upgrade() else {
                            unowned_path.push(node);
                            break (AncestorPromotion::Detached, Some(UnownedStop::Detached));
                        };
                        if !top.tenant_last_access_time.contains_key(tenant_id.as_ref())
                            && node_parent_is(&top, &self.root)
                        {
                            let stop = (!unowned_path.is_empty())
                                .then(|| UnownedStop::Root(top_weak.clone()));
                            break (AncestorPromotion::None, stop);
                        }
                        invalidate_cached = true;
                    }
                    UnownedStop::Detached => {
                        let stop = (!unowned_path.is_empty()).then_some(UnownedStop::Detached);
                        break (AncestorPromotion::Detached, stop);
                    }
                    UnownedStop::Owner {
                        owner: owner_weak,
                        below: below_weak,
                    } => {
                        let (Some(owner), Some(below)) =
                            (owner_weak.upgrade(), below_weak.upgrade())
                        else {
                            unowned_path.push(node);
                            break (AncestorPromotion::Detached, Some(UnownedStop::Detached));
                        };
                        if !below
                            .tenant_last_access_time
                            .contains_key(tenant_id.as_ref())
                            && node_parent_is(&below, &owner)
                        {
                            if seen.contains(&(Arc::as_ptr(&owner) as usize)) {
                                let stop = (!unowned_path.is_empty()).then(|| UnownedStop::Owner {
                                    owner: owner_weak.clone(),
                                    below: below_weak.clone(),
                                });
                                break (AncestorPromotion::None, stop);
                            }
                            unowned_path.push(node);
                            last_unowned = Some(below);
                            next = AncestorLookup::Found(owner);
                            continue;
                        }
                        invalidate_cached = true;
                    }
                }
            }
            if invalidate_cached {
                unowned.remove(&ptr);
            }
            next = self.parent_lookup(&node);
            last_unowned = Some(Arc::clone(&node));
            unowned_path.push(node);
        };
        if let Some(stop) = stop {
            for hop in unowned_path.drain(..) {
                let pin = Arc::downgrade(&hop);
                unowned.insert(Arc::as_ptr(&hop) as usize, (pin, stop.clone()));
            }
        }
        promotion
    }

    fn classify_tenant_leaf(
        &self,
        node: &NodeRef,
        tenant_id: &TenantId,
        blocked: &mut HashMap<usize, (Weak<Node>, Vec<TokenPageKey>), FxBuildHasher>,
    ) -> LeafCheck {
        let tenant = tenant_id.as_ref();
        let ptr = Arc::as_ptr(node) as usize;
        if let Some((_, keys)) = blocked.get_mut(&ptr) {
            if Self::has_live_blocker(node, tenant, keys) {
                if node.tenant_last_access_time.contains_key(tenant) {
                    return LeafCheck::Blocked;
                }
                blocked.remove(&ptr);
                return LeafCheck::UnownedOrDetached;
            }
            blocked.remove(&ptr);
        }
        if walk_edges(&self.root, node, true, |_| ()).is_none()
            || !node.tenant_last_access_time.contains_key(tenant)
        {
            return LeafCheck::UnownedOrDetached;
        }
        let keys = Self::collect_tenant_blockers(node, tenant);
        if !keys.is_empty() {
            return if node.tenant_last_access_time.contains_key(tenant) {
                blocked.insert(ptr, (Arc::downgrade(node), keys));
                LeafCheck::Blocked
            } else {
                LeafCheck::UnownedOrDetached
            };
        }
        match node.tenant_last_access_time.get(tenant) {
            Some(ts) => LeafCheck::Eligible(ts),
            None => LeafCheck::UnownedOrDetached,
        }
    }

    fn parent_lookup(&self, node: &NodeRef) -> AncestorLookup {
        match node.parent.read().upgrade() {
            Some(parent) if Arc::ptr_eq(&parent, &self.root) => AncestorLookup::Root,
            Some(parent) => AncestorLookup::Found(parent),
            None if Arc::ptr_eq(node, &self.root) => AncestorLookup::Root,
            None => AncestorLookup::Detached,
        }
    }

    fn remove_tenant_tokens<Q: Hash + Eq + ?Sized>(
        &self,
        node: &NodeRef,
        tenant_id: &Q,
        debit: Debit,
        before: u64,
        allow_remove: impl FnOnce(usize) -> bool,
    ) -> Option<(usize, AncestorLookup)>
    where
        SizeKey: Borrow<Q>,
        TenantKey: Borrow<Q>,
    {
        // Ownership removal and length read share one `tokens` read guard, so a concurrent split
        // cannot leave the tenant's prefix counted with no node behind it.
        let tokens = node.tokens.read();
        let parent_snapshot = self.parent_lookup(node);
        if !node.tenant_last_access_time.contains_key(tenant_id) {
            return Some((0, parent_snapshot));
        }
        let strip = || {
            let removed = if Arc::ptr_eq(node, &self.root) {
                self.clear_root_row(tenant_id)
            } else {
                node.tenant_last_access_time
                    .remove_if(tenant_id, |_, stamp| *stamp < before)
                    .is_some()
            };
            if removed {
                tokens.len()
            } else {
                0
            }
        };
        // Hold `tenant_token_count` across ownership removal so no concurrent sweep sees the
        // stripped node while its tokens still count toward live budget.
        let mut allow_remove = Some(allow_remove);
        let mut removed_len = None;
        self.tenant_token_count
            .remove_if_mut(tenant_id, |key, count| {
                if !allow_remove.take().is_some_and(|f| f(*count)) {
                    return false;
                }
                let len = strip();
                removed_len = Some(len);
                let dec = match len {
                    0 => return false,
                    len => len.min(*count),
                };
                *count -= dec;
                self.total_token_count.fetch_sub(dec, Ordering::Relaxed);
                // Only a purge takes the root row before the count reaches zero, so a tenant
                // already off the root drops its zero row and a live tenant keeps it.
                if *count == 0 {
                    let drop_row = match debit {
                        Debit::ClearRootAtZero => !self.clear_root_row(tenant_id),
                        Debit::KeepRoot => {
                            !self.root.tenant_last_access_time.contains_key(tenant_id)
                        }
                    };
                    if drop_row {
                        self.root_tenants.remove(key.slot());
                        return true;
                    }
                }
                false
            });
        if let Some(allow_remove) = allow_remove {
            if !allow_remove(0) {
                return None;
            }
            removed_len = Some(strip());
        }
        removed_len.map(|len| (len, parent_snapshot))
    }

    /// Remove empty nodes walking up via parent pointers.
    /// Returns Some((parent_node, ts)) if a non-root ancestor became a tenant-leaf.
    #[cfg(test)]
    fn cleanup_empty_ancestors_with_parent(
        &self,
        node: &NodeRef,
        tenant_id: &TenantId,
    ) -> Option<(NodeRef, u64)> {
        let candidate = self.detach_empty_ancestors(node)?;
        self.eligible_tenant_leaf(&candidate, tenant_id)
    }

    #[cfg(test)]
    fn eligible_tenant_leaf(&self, node: &NodeRef, tenant_id: &TenantId) -> Option<(NodeRef, u64)> {
        walk_edges(&self.root, node, true, |_| ())?;
        if !self.is_tenant_leaf(node, tenant_id) {
            return None;
        }
        let ts = node.tenant_last_access_time.get(tenant_id.as_ref())?;
        Some((Arc::clone(node), ts))
    }

    /// Detach `node` and emptied ancestors, returning the first non-empty non-root ancestor.
    fn detach_empty_ancestors(&self, node: &NodeRef) -> Option<NodeRef> {
        match self.detach_empty_ancestors_lookup(node) {
            AncestorLookup::Found(parent) => Some(parent),
            AncestorLookup::Root | AncestorLookup::Detached => None,
        }
    }

    fn detach_empty_ancestors_lookup(&self, node: &NodeRef) -> AncestorLookup {
        let mut current = Arc::clone(node);
        if !current.is_empty() {
            return self.parent_lookup(&current);
        }

        loop {
            let parent_weak = current.parent.read();
            let Some(parent) = parent_weak.upgrade() else {
                return if Arc::ptr_eq(&current, &self.root) {
                    AncestorLookup::Root
                } else {
                    AncestorLookup::Detached
                };
            };
            drop(parent_weak);

            let page_key_guard = current.page_key.read();
            let Some(page_key) = *page_key_guard else {
                return AncestorLookup::Root;
            };
            drop(page_key_guard);

            // Detach only if the parent still holds this exact node and it is still empty, checked
            // under the shard lock by `remove_if`; else a live replacement or a just-credited node
            // is dropped.
            let detached = parent
                .children
                .remove_if(&page_key, |_, child| {
                    Arc::ptr_eq(child, &current) && child.is_empty()
                })
                .is_some();
            if detached {
                self.forget_hash(&current);
            }
            if Arc::ptr_eq(&parent, &self.root) {
                return AncestorLookup::Root;
            }
            if !detached || !parent.is_empty() {
                return AncestorLookup::Found(parent);
            }

            current = parent;
        }
    }

    pub fn tenant_token_size(&self, tenant: &TenantId) -> usize {
        self.tenant_token_count
            .get(tenant.as_ref())
            .map(|v| *v)
            .unwrap_or(0)
    }

    /// Tree-wide token total (sum of per-tenant counts).
    pub fn total_token_size(&self) -> usize {
        self.total_token_count.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    fn add_tenant_tokens(&self, tenant_id: TenantKey, tokens: usize) {
        self.add_tenant_tokens_ref(&tenant_id, tokens);
    }

    fn add_tenant_tokens_ref(&self, tenant_id: &TenantKey, tokens: usize) {
        if tokens == 0 {
            return;
        }
        let rows = &self.tenant_token_count;
        let mut size = rows.get_mut(tenant_id).unwrap_or_else(|| {
            rows.entry(SizeKey::from(TenantKey::clone(tenant_id)))
                .or_insert(0)
        });
        let was_zero = *size == 0;
        *size += tokens;
        self.total_token_count.fetch_add(tokens, Ordering::Relaxed);
        // A size sweep can zero the count and clear the root row after `ensure_root_rows` ran;
        // restore both under this size-row guard, locking as `ensure_root_rows_cold` does.
        if was_zero && !self.root_tenants.contains(tenant_id.slot()) {
            self.restore_root_row(tenant_id);
        }
    }

    #[cold]
    #[inline(never)]
    fn restore_root_row(&self, tenant: &TenantKey) {
        let rows = &self.root.tenant_last_access_time;
        let _root = rows.ensure_zero_guard(tenant);
        self.root_tenants.insert(tenant.slot());
    }

    /// Callers holding a `tenant_token_count` guard match `ensure_root_rows_cold` lock order:
    /// `tenant_token_count` then `root.tenant_last_access_time`.
    fn clear_root_row<Q: Hash + Eq + ?Sized>(&self, tenant: &Q) -> bool
    where
        TenantKey: Borrow<Q>,
    {
        self.root
            .tenant_last_access_time
            .remove_if(tenant, |k, _| {
                self.root_tenants.remove(k.slot());
                true
            })
            .is_some()
    }

    #[cfg(test)]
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

    /// Not synchronized with concurrent mutation: callers must quiesce writers first.
    pub fn clear(&self) {
        self.clear_inner(|| {});
    }

    fn clear_inner(&self, between_children_and_tenants: impl FnOnce()) {
        self.root.children.clear();
        between_children_and_tenants();
        self.root_tenants.clear();
        self.root.tenant_last_access_time.clear();
        self.tenant_token_count.clear();
        self.root_tenants.clear();
        self.total_token_count.store(0, Ordering::Relaxed);
        self.hashed.clear();
        // Advance after clearing root so iterators created concurrently never
        // observe pre-clear entries as valid after clear() returns.
        self.clear_epoch.fetch_add(1, Ordering::Release);
    }

    /// Inserts may run beside the purge, so the count is debited by what each removal took out,
    /// never dropped whole; removed workers must be purged eagerly.
    pub fn remove_tenant_all(&self, tenant_id: &TenantId) {
        self.remove_tenant_all_inner(tenant_id, |_| {}, || {}, |_| {});
    }

    fn remove_tenant_all_inner(
        &self,
        tenant_id: &TenantId,
        mut after_collect: impl FnMut(usize),
        mut after_remove: impl FnMut(),
        mut after_recollect: impl FnMut(usize),
    ) {
        let expected_tokens = self.tenant_token_size(tenant_id);
        self.root
            .tenant_last_access_time
            .remove_if(tenant_id.as_ref(), |key, _| {
                self.root_tenants.remove(key.slot());
                true
            });
        if expected_tokens == 0 {
            self.drop_count_at_zero(tenant_id);
            return;
        }

        let collect_initial = |pruned: bool,
                               nodes: &mut Vec<NodeRef>,
                               edges: &mut Vec<(usize, TokenSpan)>,
                               root_keys: &mut Vec<TokenPageKey>| {
            Self::collect_tenant_nodes_walk(
                &self.root,
                tenant_id,
                nodes,
                pruned,
                None,
                pruned.then_some(root_keys),
                Some(0usize),
                edges,
                |_, _, _| true,
                |edges, parent_idx, tokens| {
                    let idx = edges.len() + 1;
                    edges.push((parent_idx?, tokens));
                    Some(idx)
                },
            )
        };
        let mut nodes: Vec<NodeRef> = Vec::new();
        let mut initial_edges: Vec<(usize, TokenSpan)> = Vec::new();
        let mut active_root_keys: Vec<TokenPageKey> = Vec::new();
        let mut next_root_keys: Vec<TokenPageKey> = Vec::new();
        let mut collected_tokens =
            collect_initial(true, &mut nodes, &mut initial_edges, &mut active_root_keys);
        if collected_tokens != expected_tokens {
            nodes.clear();
            initial_edges.clear();
            active_root_keys.clear();
            collected_tokens =
                collect_initial(false, &mut nodes, &mut initial_edges, &mut active_root_keys);
        }
        let mut min_balance = expected_tokens.max(self.tenant_token_size(tenant_id));
        let mut min_collected = collected_tokens;
        after_collect(1);
        let mut queued: HashSet<usize, FxBuildHasher> = HashSet::with_hasher(FxBuildHasher);
        let mut seen_unowned: HashMap<_, (_, Option<Weak<Node>>), _> =
            HashMap::with_hasher(FxBuildHasher);
        let mut witnesses: HashMap<_, (_, Vec<TokenPageKey>), _> =
            HashMap::with_hasher(FxBuildHasher);
        let mut unowned_path = Vec::new();
        let mut pending: VecDeque<NodeRef> = VecDeque::new();
        let mut tracker: Option<BranchTracker> = None;
        let mut passes = 1;
        let mut budget_passes = 1;
        loop {
            queued.clear();
            queued.reserve(nodes.len());
            nodes.retain(|node| queued.insert(Arc::as_ptr(node) as usize));
            seen_unowned.clear();
            witnesses.clear();
            pending.clear();

            let mut broken_link = false;
            while let Some((node, from_pending)) = nodes
                .pop()
                .map(|n| (n, false))
                .or_else(|| pending.pop_front().map(|n| (n, true)))
            {
                let node_ptr = Arc::as_ptr(&node) as usize;
                queued.remove(&node_ptr);
                let (node_tokens, parent_snapshot) = if from_pending
                    && walk_edges(&self.root, &node, true, |_| ()).is_none()
                {
                    (0, self.parent_lookup(&node))
                } else {
                    let removal =
                        match self.remove_tenant_if_leaf_or_blockers(&node, tenant_id.as_ref()) {
                            Ok(removal) => removal,
                            Err(blockers) => {
                                witnesses.insert(node_ptr, (Arc::downgrade(&node), blockers));
                                continue;
                            }
                        };
                    after_remove();
                    removal
                };
                let detached_parent = if node_tokens > 0 {
                    self.detach_empty_ancestors(&node)
                } else {
                    None
                };
                for mut next in [
                    parent_snapshot,
                    detached_parent.map_or(AncestorLookup::Root, AncestorLookup::Found),
                ] {
                    unowned_path.clear();
                    let stop: Option<Weak<Node>> = loop {
                        let parent = match next {
                            AncestorLookup::Found(parent) => parent,
                            AncestorLookup::Root => break None,
                            AncestorLookup::Detached => {
                                broken_link = true;
                                break None;
                            }
                        };
                        #[cfg(test)]
                        PURGE_ANCESTOR_HOPS.with(|n| n.set(n.get() + 1));
                        let ptr = Arc::as_ptr(&parent) as usize;
                        if queued.contains(&ptr) {
                            break Some(Arc::downgrade(&parent));
                        }
                        if let Some((_, cached)) = seen_unowned.get(&ptr) {
                            let Some(owner_weak) = cached else { break None };
                            let Some(owner) = owner_weak.upgrade() else {
                                broken_link = true;
                                break None;
                            };
                            if queued.contains(&(Arc::as_ptr(&owner) as usize)) {
                                break Some(owner_weak.clone());
                            }
                            unowned_path.push(parent);
                            next = AncestorLookup::Found(owner);
                            continue;
                        }
                        if parent
                            .tenant_last_access_time
                            .contains_key(tenant_id.as_ref())
                        {
                            let owner = Arc::downgrade(&parent);
                            if let Some((_, blockers)) = witnesses.get_mut(&ptr) {
                                if Self::has_live_blocker(&parent, tenant_id.as_ref(), blockers) {
                                    break Some(owner);
                                }
                                witnesses.remove(&ptr);
                            }
                            queued.insert(ptr);
                            pending.push_back(parent);
                            break Some(owner);
                        }
                        next = self.parent_lookup(&parent);
                        unowned_path.push(parent);
                    };
                    for hop in unowned_path.drain(..) {
                        let pin = Arc::downgrade(&hop);
                        seen_unowned.insert(Arc::as_ptr(&hop) as usize, (pin, stop.clone()));
                    }
                }
            }
            let remaining = self.tenant_token_size(tenant_id);
            if remaining == 0 || (!broken_link && budget_passes == Self::PURGE_PASSES) {
                break;
            }
            nodes.clear();
            next_root_keys.clear();
            let balance_shrank = remaining < min_balance;
            let need_tracker = tracker
                .as_ref()
                .map_or(!initial_edges.is_empty(), |t| t.alive_tokens > 0);
            let scoped = broken_link && !active_root_keys.is_empty();
            let root_filter = scoped.then_some(active_root_keys.as_slice());
            let (mut got, tracker_shrank) = if need_tracker {
                let tr = tracker.get_or_insert_with(|| {
                    BranchTracker::from_edges(std::mem::take(&mut initial_edges), self.page_size)
                });
                let got = Self::collect_tenant_nodes_walk(
                    &self.root,
                    tenant_id,
                    &mut nodes,
                    true,
                    root_filter,
                    Some(&mut next_root_keys),
                    Some((0usize, 0usize)),
                    tr,
                    |tr, cursor, tokens| tr.might_match(cursor, tokens, self.page_size),
                    |tr, cursor, tokens| tr.mark_edge(cursor?, tokens, self.page_size),
                );
                let shrank = tr.finish_mark(self.page_size);
                (got, shrank)
            } else {
                let got = Self::collect_tenant_nodes_pruned_keys(
                    &self.root,
                    tenant_id,
                    &mut nodes,
                    root_filter,
                    &mut next_root_keys,
                );
                (got, false)
            };
            std::mem::swap(&mut active_root_keys, &mut next_root_keys);
            after_recollect(passes + 1);
            let mut unscoped = !scoped;
            let retry_progress = broken_link
                && (balance_shrank || (!scoped && got < min_collected) || tracker_shrank);
            min_balance = min_balance.min(remaining);
            if !retry_progress || nodes.is_empty() {
                if budget_passes == Self::PURGE_PASSES {
                    break;
                }
                budget_passes += 1;
                if scoped && got != remaining {
                    nodes.clear();
                    active_root_keys.clear();
                    got = Self::collect_tenant_nodes_pruned_keys(
                        &self.root,
                        tenant_id,
                        &mut nodes,
                        None,
                        &mut active_root_keys,
                    );
                    unscoped = true;
                }
                if got != remaining {
                    active_root_keys.clear();
                    let full = Self::collect_tenant_nodes(&self.root, tenant_id, &mut nodes);
                    got = if full > 0 { full } else { got };
                    unscoped = true;
                }
            }
            if nodes.is_empty() {
                break;
            }
            if unscoped {
                min_collected = min_collected.min(got);
            }
            passes += 1;
            after_collect(passes);
        }
        self.drop_count_at_zero(tenant_id);
    }

    const PURGE_PASSES: usize = 3;

    /// Drops a tenant's count entry where it reads zero, and only there: an
    /// insert may have counted since the entry was last read.
    fn drop_count_at_zero(&self, tenant_id: &TenantId) {
        self.tenant_token_count
            .remove_if(tenant_id.as_ref(), |key, count| {
                if *count == 0 {
                    self.clear_root_row(tenant_id.as_ref());
                    self.root_tenants.remove(key.slot());
                    true
                } else {
                    false
                }
            });
    }

    fn collect_tenant_nodes_pruned_keys(
        node: &NodeRef,
        tenant_id: &TenantId,
        result: &mut Vec<NodeRef>,
        root_keys: Option<&[TokenPageKey]>,
        found_root_keys: &mut Vec<TokenPageKey>,
    ) -> usize {
        Self::collect_tenant_nodes_walk(
            node,
            tenant_id,
            result,
            true,
            root_keys,
            Some(found_root_keys),
            None::<()>,
            &mut (),
            |(), (), _| false,
            |(), _, _| None,
        )
    }

    #[cfg(test)]
    fn collect_tenant_nodes_pruned(
        node: &NodeRef,
        tenant_id: &TenantId,
        result: &mut Vec<NodeRef>,
    ) -> usize {
        Self::collect_tenant_nodes_walk(
            node,
            tenant_id,
            result,
            true,
            None,
            None,
            None::<()>,
            &mut (),
            |(), (), _| false,
            |(), _, _| None,
        )
    }

    fn collect_tenant_nodes(
        node: &NodeRef,
        tenant_id: &TenantId,
        result: &mut Vec<NodeRef>,
    ) -> usize {
        Self::collect_tenant_nodes_walk(
            node,
            tenant_id,
            result,
            false,
            None,
            None,
            None::<()>,
            &mut (),
            |(), (), _| false,
            |(), _, _| None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared traversal kernel parameterized by caller state and guard-free tracking callbacks"
    )]
    fn collect_tenant_nodes_walk<S, T: Copy>(
        node: &NodeRef,
        tenant_id: &TenantId,
        result: &mut Vec<NodeRef>,
        pruned: bool,
        root_keys: Option<&[TokenPageKey]>,
        mut found_root_keys: Option<&mut Vec<TokenPageKey>>,
        start_id: Option<T>,
        state: &mut S,
        mut want_edge: impl FnMut(&S, T, &TokenSpan) -> bool,
        mut track: impl FnMut(&mut S, Option<T>, TokenSpan) -> Option<T>,
    ) -> usize {
        // A stack, not recursion: a path is as deep as the sequences inserted
        // along it nest, and a frame per level would overflow the thread.
        let tenant = tenant_id.as_ref();
        let mut collected = 0;
        let mut stack = vec![(Arc::clone(node), start_id)];
        let mut edges: Vec<(NodeRef, TokenSpan)> = Vec::new();
        let mut is_root = true;
        while let Some((node, parent_id)) = stack.pop() {
            #[cfg(test)]
            PURGE_COLLECT_VISITS.with(|n| n.set(n.get() + 1));
            let at_root = std::mem::replace(&mut is_root, false);
            let mut visit_child = |key: TokenPageKey, child: &NodeRef| {
                if !child.tenant_last_access_time.contains_key(tenant) {
                    if !pruned {
                        stack.push((Arc::clone(child), None));
                    }
                    return;
                }
                if at_root && pruned {
                    if let Some(keys) = found_root_keys.as_deref_mut() {
                        keys.push(key);
                    }
                }
                // Read while the parent's shard guard is held: `split_child` truncates under that
                // shard's write lock, so a concurrent split cannot drop its prefix from the sum.
                let tokens = child.tokens.read();
                collected += tokens.len();
                if parent_id.is_some_and(|id| want_edge(state, id, &tokens)) {
                    let span = tokens.clone();
                    drop(tokens);
                    edges.push((Arc::clone(child), span));
                } else {
                    drop(tokens);
                    result.push(Arc::clone(child));
                    stack.push((Arc::clone(child), None));
                }
            };
            if let Some(keys) = at_root.then_some(root_keys).flatten() {
                for &key in keys {
                    #[cfg(test)]
                    PURGE_COLLECT_CHILDREN.with(|n| n.set(n.get() + 1));
                    if let Some(child) = node.children.get(&key) {
                        visit_child(key, child.value());
                    }
                }
            } else {
                for child in &node.children {
                    #[cfg(test)]
                    PURGE_COLLECT_CHILDREN.with(|n| n.set(n.get() + 1));
                    visit_child(*child.key(), child.value());
                }
            }
            for (child, tokens) in edges.drain(..) {
                let child_id = track(state, parent_id, tokens);
                result.push(Arc::clone(&child));
                stack.push((child, child_id));
            }
        }
        collected
    }

    const MAX_EVICTION_PASSES: usize = 32;
    const MAX_NON_SHRINKING_PASSES: usize = 3;

    /// Takes a stamp that no access gets, as a cutoff for [`Self::evict_idle`].
    pub fn next_stamp() -> u64 {
        GLOBAL_TIMESTAMP.fetch_add(1, Ordering::Relaxed)
    }

    /// As [`crate::Tree::evict_idle`], whatever the eviction policy.
    pub fn evict_idle(&self, cutoff: u64) {
        let mut nodes = vec![Arc::clone(&self.root)];
        let mut next = 0;
        while let Some(node) = nodes.get(next).cloned() {
            nodes.extend(node.children.iter().map(|child| Arc::clone(child.value())));
            next += 1;
        }
        // Children first, so one visit settles a node.
        for node in nodes.iter().skip(1).rev() {
            let stamps = &node.tenant_last_access_time;
            let mut idle: HashSet<_, FxBuildHasher> = stamps
                .iter()
                .filter(|entry| *entry.value() < cutoff)
                .map(|entry| TenantKey::clone(entry.key()))
                .collect();
            // A match stamps any one tenant of a node, so a branch may be fresher than its prefix.
            for child in &node.children {
                if idle.is_empty() {
                    break;
                }
                for entry in &child.value().tenant_last_access_time {
                    idle.remove(entry.key());
                }
            }
            for tenant in idle {
                self.remove_tenant_if_leaf(node, &tenant, Debit::ClearRootAtZero, cutoff, |_| true);
            }
            self.detach_empty_ancestors(node);
        }
        self.hashed.retain(|_, node| node.strong_count() > 0);
        drop(nodes);
        self.drop_evicted_tails();
    }

    /// A prefix split off an edge may view all of it and so keep an evicted rest in memory.
    fn drop_evicted_tails(&self) {
        let mut stack = vec![Arc::clone(&self.root)];
        while let Some(node) = stack.pop() {
            stack.extend(node.children.iter().map(|child| Arc::clone(child.value())));
            let has_dead_tail = |span: &TokenSpan| {
                span.start as usize + span.len() < span.buf.len()
                    && Arc::strong_count(&span.buf) == 1
            };
            if has_dead_tail(&node.tokens.read()) {
                let mut tokens = node.tokens.write();
                *tokens = TokenSpan::from_slice(&tokens);
            }
        }
    }

    /// Evict cache entries until the tree-wide token total is at or under `max_size`.
    pub fn evict_tenant_by_size(&self, max_size: usize) {
        self.evict_tenant_by_size_inner(max_size, || {});
    }

    fn evict_tenant_by_size_inner(&self, max_size: usize, mut after_pass: impl FnMut()) {
        use std::{cmp::Reverse, collections::BinaryHeap};

        let initial_total = self.total_token_size();
        if initial_total <= max_size {
            return;
        }

        let (mut leaves, mut leaf_data, mut pins) = (Vec::new(), Vec::new(), Vec::new());
        let mut promoted = HashSet::with_hasher(FxBuildHasher);
        let mut witnesses = ChildWitnesses::with_hasher(FxBuildHasher);
        let (mut stalled, mut passes) = (0usize, 0usize);

        while passes < Self::MAX_EVICTION_PASSES {
            let pass_start = self.total_token_size();
            if pass_start <= max_size {
                break;
            }
            passes += 1;
            self.collect_all_tenant_leaves(&self.root, &mut leaves, &mut witnesses, &mut pins);
            if leaves.is_empty() {
                break;
            }

            leaf_data.reserve(leaves.len());
            let mut heap: BinaryHeap<_> = leaves
                .drain(..)
                .map(|(node, tenant, ts)| {
                    let priority = self.compute_eviction_priority(&node, ts);
                    leaf_data.push(Some((node, tenant)));
                    Reverse((priority, leaf_data.len() - 1))
                })
                .collect();

            let (mut exhausted, mut pass_end) = (false, None);
            while self.total_token_size() > max_size {
                let Some(Reverse((_, idx))) = heap.pop() else {
                    exhausted = true;
                    break;
                };
                let Some((node, tenant)) = leaf_data[idx].take() else {
                    continue;
                };
                promoted.remove(&(Arc::as_ptr(&node) as usize, TenantKey::clone(&tenant)));
                let (node_tokens, _) = match self.remove_tenant_if_leaf(
                    &node,
                    &tenant,
                    Debit::ClearRootAtZero,
                    u64::MAX,
                    |_| self.total_token_size() > max_size,
                ) {
                    LeafRemoval::Removed(removal) => removal,
                    LeafRemoval::HasChild => continue,
                    LeafRemoval::BudgetMet => break,
                };
                let Some(parent) = (if node_tokens == 0 {
                    match self.nearest_tenant_ancestor(&node, &tenant) {
                        AncestorLookup::Found(parent) => Some(parent),
                        AncestorLookup::Root => None,
                        AncestorLookup::Detached => {
                            let cur = self.total_token_size();
                            if passes < Self::MAX_EVICTION_PASSES
                                && (stalled + 1 < Self::MAX_NON_SHRINKING_PASSES
                                    || cur < pass_start)
                            {
                                pass_end = Some(cur);
                                exhausted = true;
                                break;
                            }
                            None
                        }
                    }
                } else {
                    self.detach_empty_ancestors(&node)
                }) else {
                    continue;
                };
                let key = (Arc::as_ptr(&parent) as usize, TenantKey::clone(&tenant));
                if promoted.contains(&key) {
                    continue;
                }
                if let Some(list) = witnesses.get_mut(&key) {
                    // No `tokens` guard: detached nodes never regain tenants, and `split_child`
                    // copies tenants before re-parenting, so a witness naming `parent` proves one.
                    while list.last().is_some_and(|w| {
                        w.upgrade().is_none_or(|c| {
                            !c.tenant_last_access_time.contains_key(&tenant)
                                || !node_parent_is(&c, &parent)
                        })
                    }) {
                        list.pop();
                    }
                    if !list.is_empty() {
                        continue;
                    }
                    witnesses.remove(&key);
                }
                // `walk_edges` blocks while a split holds the entry that publishes `parent`, so an
                // unpublished prefix is judged with its new branch linked; detached parents fail.
                if walk_edges(&self.root, &parent, true, |_| ()).is_none()
                    || Self::has_child_with_tenant(&parent, &tenant)
                {
                    continue;
                }
                if let Some(parent_ts) = parent.tenant_last_access_time.get(&tenant) {
                    promoted.insert(key);
                    let priority = self.compute_eviction_priority(&parent, parent_ts);
                    leaf_data.push(Some((parent, tenant)));
                    heap.push(Reverse((priority, leaf_data.len() - 1)));
                }
            }

            drop(heap);
            leaf_data.clear();
            promoted.clear();
            witnesses.clear();
            pins.clear();
            after_pass();

            let pass_end = pass_end.unwrap_or_else(|| self.total_token_size());
            stalled = if pass_end < pass_start {
                0
            } else {
                stalled + 1
            };
            if !exhausted || pass_end <= max_size || stalled >= Self::MAX_NON_SHRINKING_PASSES {
                break;
            }
        }

        // An entry whose node left without passing `forget_hash` (a record that crossed the detach)
        // leaves here.
        self.hashed.retain(|_, node| node.strong_count() > 0);

        debug!(
            evicted = initial_total.saturating_sub(self.total_token_size()),
            remaining = self.total_token_size(),
            max_size = max_size,
            passes = passes,
            policy = ?self.eviction_policy,
            "Evicted tokens to tree-wide budget (leaf-first)"
        );
    }

    fn nearest_tenant_ancestor(&self, node: &NodeRef, tenant: &TenantKey) -> AncestorLookup {
        let mut current = Arc::clone(node);
        loop {
            let Some(parent) = current.parent.read().upgrade() else {
                return AncestorLookup::Detached;
            };
            if Arc::ptr_eq(&parent, &self.root) {
                return AncestorLookup::Root;
            }
            if parent.tenant_last_access_time.contains_key(tenant) {
                return walk_edges(&self.root, &parent, false, |_| ())
                    .map_or(AncestorLookup::Detached, |()| AncestorLookup::Found(parent));
            }
            current = parent;
        }
    }

    fn collect_all_tenant_leaves(
        &self,
        node: &NodeRef,
        result: &mut Vec<(NodeRef, TenantKey, u64)>,
        witnesses: &mut ChildWitnesses,
        pins: &mut Vec<Weak<Node>>,
    ) {
        let start = result.len();
        let mut stack = vec![Arc::clone(node)];
        while let Some(node) = stack.pop() {
            let first_child = stack.len();
            stack.extend(node.children.iter().map(|child| Arc::clone(child.value())));

            if Arc::ptr_eq(&node, &self.root) {
                continue;
            }
            let children = &stack[first_child..];
            let run = result.len();
            if children.is_empty() {
                for entry in &node.tenant_last_access_time {
                    let tenant = TenantKey::clone(entry.key());
                    result.push((Arc::clone(&node), tenant, *entry.value()));
                }
            } else {
                // The tenants are named first, so the stamp map's guard ends with the list and no
                // child is probed under it.
                let tenants = node.tenant_last_access_time.iter();
                let node_ptr = Arc::as_ptr(&node) as usize;
                pins.push(Arc::downgrade(&node));
                for child in children {
                    for entry in &child.tenant_last_access_time {
                        witnesses
                            .entry((node_ptr, TenantKey::clone(entry.key())))
                            .or_default()
                            .push(Arc::downgrade(child));
                    }
                }
                for TenantEntry {
                    key: tenant,
                    timestamp: ts,
                } in tenants
                {
                    let key = (node_ptr, tenant);
                    if !witnesses.contains_key(&key) {
                        result.push((Arc::clone(&node), key.1, ts));
                    }
                }
            }
            result[run..].reverse();
        }
        result[start..].reverse();
    }

    /// The walk is not atomic: a concurrent insert may split or replace nodes mid-walk; children
    /// are visited in page-key order, so a caller can resume by skipping N items if the tree is
    /// unchanged.
    pub fn iter_entries(&self) -> EntriesIter {
        EntriesIter::new(self)
    }
}

/// Every split holds the parent's child entry across `split_child`, so an unchanged `(parent,
/// page_key)` link after a missed probe means the node was detached and returns `None`.
fn walk_edges(root: &NodeRef, at: &NodeRef, once: bool, mut f: impl FnMut(&NodeRef)) -> Option<()> {
    let mut current = Arc::clone(at);
    while !Arc::ptr_eq(&current, root) {
        let (page_key, parent) = {
            let _tokens = current.tokens.read();
            let parent = current.parent.read().upgrade()?;
            let page_key = (*current.page_key.read())?;
            (page_key, parent)
        };
        // Lock order matches `split_child`: `parent.children` read guard then
        // `current.tokens.read()`.
        let edge = parent
            .children
            .get(&page_key)
            .filter(|child| Arc::ptr_eq(child.value(), &current))
            .map(|_| f(&current));
        let Some(()) = edge else {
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
            std::thread::yield_now();
            continue;
        };
        if once {
            break;
        }
        current = parent;
    }
    Some(())
}

fn path_from_root(root: &NodeRef, node: &NodeRef) -> Option<Vec<TokenId>> {
    let mut edges: Vec<TokenSpan> = Vec::new();
    walk_edges(root, node, false, |n| edges.push(n.tokens.read().clone()))?;
    let mut path = Vec::with_capacity(edges.iter().map(|e| e.len()).sum());
    for edge in edges.iter().rev() {
        path.extend_from_slice(edge);
    }
    Some(path)
}

/// Iterator yielded by [`TokenTree::iter_entries`].
pub struct EntriesIter {
    root: Option<NodeRef>,
    clear_epoch: Arc<AtomicU64>,
    expected_clear_epoch: u64,
    stack: Vec<EntryFrame>,
    path: Vec<TokenId>,
    pending: Option<EntryItem>,
}

type EntryItem = (Vec<TokenId>, Vec<(TenantId, u64)>);

struct EntryFrame {
    node: NodeRef,
    remaining_children: std::vec::IntoIter<NodeRef>,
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
            let tenants = snapshot_tenants(&child);
            let grandchildren = collect_sorted_children(&child);
            if tenants.is_empty() && grandchildren.is_empty() {
                continue;
            }

            let (parent_matches, page_key) = {
                let guard = child.tokens.read();
                let parent_matches = node_parent_is(&child, &frame_node);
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
    node.tenant_last_access_time.snapshot_sorted()
}

fn collect_sorted_children(node: &NodeRef) -> Vec<NodeRef> {
    let mut children: Vec<(TokenPageKey, NodeRef)> = node
        .children
        .iter()
        .map(|entry| (*entry.key(), entry.value().clone()))
        .collect();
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
