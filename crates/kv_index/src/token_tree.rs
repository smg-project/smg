//! Token-based radix tree over pre-tokenized input; only page-aligned prefixes are cached, as in
//! SGLang's radix cache, so a sequence shorter than one page gets no benefit.

use std::{
    borrow::Borrow,
    collections::{HashMap, HashSet},
    hash::{BuildHasherDefault, Hash, Hasher},
    sync::{
        atomic::{fence, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering},
        Arc, Weak,
    },
};

use dashmap::{mapref::entry::Entry, DashMap};
use parking_lot::{Mutex as ParkingLotMutex, RwLock as ParkingLotRwLock};
use rustc_hash::FxBuildHasher;
use tracing::debug;

use super::{
    common::{
        ensure_root_rows, intern_tenant, MatchResult, SizeKey, SizeMap, TenantBitset,
        TenantHashBuilder, TenantId, TenantKey, TenantMap, MATCHED_TENANTS_CAP,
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
fn new_tenant_map() -> TenantMap<u64> {
    DashMap::with_hasher_and_shard_amount(TenantHashBuilder::default(), NODE_SHARD_COUNT)
}

/// Result of a prefix match: the tenant to route to, the matched and input token counts and the
/// tenants holding the matched prefix.
#[derive(Debug, Clone)]
pub struct PrefixMatchResult {
    pub tenant: TenantId,
    pub matched_token_count: usize,
    pub input_token_count: usize,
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

enum TokenBuf {
    Owned(Box<[TokenId]>, ParkingLotMutex<()>),
    Shared(Arc<[TokenId]>, ParkingLotMutex<()>),
}

fn token_buf(t: &[TokenId], max: usize) -> TokenBuf {
    // Small slices stay boxed; splits keep retained backing `<= 2x` (`< 4x` post-eviction).
    let owned = || TokenBuf::Owned(Box::from(t), ParkingLotMutex::new(()));
    let shared = || TokenBuf::Shared(Arc::from(t), ParkingLotMutex::new(()));
    (t.len() <= max).then(owned).unwrap_or_else(shared)
}

struct Node {
    buf: TokenBuf,
    /// Seqlock guarding `(base, parent_ptr)`: odd while a split writes.
    version: AtomicU32,
    base: AtomicUsize,
    end: usize,
    children: DashMap<TokenPageKey, NodeRef, TokenPageHasherBuilder>,
    tenant_last_access_time: TenantMap<u64>,
    last_tenant: ParkingLotRwLock<Option<TenantKey>>,
    parent: ParkingLotRwLock<Weak<Node>>,
    /// Parent `Arc<Node>` address for lock-free stale-edge checks (compared only, never dereferenced).
    parent_ptr: AtomicUsize,
    page_key: ParkingLotRwLock<Option<TokenPageKey>>,
    hit_count: AtomicU64,
    creation_time: u64,
    priority: AtomicI32,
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
    fn new(tokens: &[TokenId], page_size: usize) -> Self {
        Self {
            buf: token_buf(tokens, page_size.saturating_mul(4)),
            version: AtomicU32::new(0),
            base: AtomicUsize::new(0),
            end: tokens.len(),
            children: new_children_map(),
            tenant_last_access_time: new_tenant_map(),
            last_tenant: ParkingLotRwLock::new(None),
            parent: ParkingLotRwLock::new(Weak::new()),
            parent_ptr: AtomicUsize::new(0),
            page_key: ParkingLotRwLock::new(None),
            hit_count: AtomicU64::new(0),
            creation_time: next_timestamp(),
            priority: AtomicI32::new(0),
            path_hash: AtomicU64::new(0),
        }
    }

    fn new_root() -> Self {
        Self {
            buf: TokenBuf::Owned(Box::from([]), ParkingLotMutex::new(())),
            version: AtomicU32::new(0),
            base: AtomicUsize::new(0),
            end: 0,
            children: DashMap::with_hasher_and_shard_amount(
                TokenPageHasherBuilder::default(),
                ROOT_SHARD_COUNT,
            ),
            tenant_last_access_time: DashMap::with_hasher_and_shard_amount(
                TenantHashBuilder::default(),
                ROOT_SHARD_COUNT,
            ),
            last_tenant: ParkingLotRwLock::new(None),
            parent: ParkingLotRwLock::new(Weak::new()),
            parent_ptr: AtomicUsize::new(0),
            page_key: ParkingLotRwLock::new(None),
            hit_count: AtomicU64::new(0),
            creation_time: 0,                   // Root is always oldest
            priority: AtomicI32::new(i32::MIN), // Root has minimum priority (matches SGLang)
            path_hash: AtomicU64::new(0),
        }
    }

    fn snapshot_span(&self) -> (usize, usize) {
        loop {
            for _ in 0..64u32 {
                let v = self.version.load(Ordering::Acquire);
                let b = self.base.load(Ordering::Relaxed);
                let p = self.parent_ptr.load(Ordering::Relaxed);
                fence(Ordering::Acquire);
                if self.version.load(Ordering::Relaxed) == (v & !1) {
                    #[cfg(test)]
                    tests::after_snapshot_hook();
                    return (b, p);
                }
                #[cfg(test)]
                tests::on_snapshot_retry_hook();
                std::hint::spin_loop();
            }
            std::thread::yield_now();
        }
    }

    /// Splits, removals and new attachments hold it, so a walker that sees a tenant change made
    /// under it after a split also sees that split's `parent_ptr`, which the matchers recheck.
    /// An extension also checks, under the parent's lock, that the parent still holds the tenant,
    /// and removal refuses while a child holds it: a non-root parent holds its children's tenants.
    fn write_lock(&self) -> &ParkingLotMutex<()> {
        let (TokenBuf::Owned(_, l) | TokenBuf::Shared(_, l)) = &self.buf;
        l
    }

    fn token_len(&self) -> usize {
        self.end - self.base.load(Ordering::Acquire)
    }

    fn slice(&self, base: Option<usize>) -> &[TokenId] {
        let s: &[TokenId] = match &self.buf {
            TokenBuf::Owned(b, _) => b,
            TokenBuf::Shared(a, _) => a,
        };
        &s[base.unwrap_or_else(|| self.base.load(Ordering::Acquire))..self.end]
    }

    fn edge(&self, k: TokenPageKey, c: &NodeRef, hold: bool) -> Option<Option<impl Sized + '_>> {
        let get = || self.children.get(&k).filter(|e| Arc::ptr_eq(e.value(), c));
        (!hold).then_some(None).or_else(|| get().map(Some))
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

        let tenant = self
            .tenant_last_access_time
            .iter()
            .next()
            .map(|entry| TenantKey::clone(entry.key()))?;
        if let Some(mut guard) = self.last_tenant.try_write() {
            *guard = Some(TenantKey::clone(&tenant));
        }
        Some(tenant)
    }

    fn matched_tenants(&self) -> Vec<TenantId> {
        self.tenant_last_access_time
            .iter()
            .take(MATCHED_TENANTS_CAP)
            .map(|entry| Arc::clone(entry.key()))
            .collect()
    }

    fn touch_existing(&self, t: &TenantKey, stamp: Option<u64>, hit: u8) -> bool {
        let m = &self.tenant_last_access_time;
        let touch = |ts| m.get_mut(t).map(|mut s| *s = (*s).max(ts)).is_some();
        let ok = stamp.map_or_else(|| m.contains_key(t), touch);
        let r = ok && stamp.is_some_and(|ts| ts & 0xF == 0);
        let w = r.then(|| self.last_tenant.try_write()).flatten();
        w.into_iter().for_each(|mut c| *c = Some(t.clone()));
        (ok && hit != 0).then(|| self.hit_count.fetch_add(1, Ordering::Relaxed));
        ok
    }

    /// Returns true when this call newly attached the tenant: the atomic winner under concurrency,
    /// so token accounting tied to it is exact.
    fn touch_tenant(&self, tenant: &TenantKey, ts: u64, track_lfu: bool) -> bool {
        if track_lfu {
            self.hit_count.fetch_add(1, Ordering::Relaxed);
        }

        let newly_attached = if let Some(mut entry) = self.tenant_last_access_time.get_mut(tenant) {
            *entry = ts;
            false
        } else {
            self.tenant_last_access_time
                .insert(TenantKey::clone(tenant), ts)
                .is_none()
        };

        if ts & 0xF == 0 {
            if let Some(mut guard) = self.last_tenant.try_write() {
                *guard = Some(TenantKey::clone(tenant));
            }
        }

        newly_attached
    }

    /// A returned tenant is always one this call stamped, picked and stamped under the same shard
    /// guard; `None` when no tenant owns the node, and a match never re-attaches an evicted tenant.
    fn touch_any_tenant(&self, ts: u64, track_lfu: bool) -> Option<TenantKey> {
        let cached = self.last_tenant.read().clone();
        let mut missed = false;
        let tenant = cached
            .filter(|tenant| {
                self.tenant_last_access_time
                    .get_mut(tenant)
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
                        TenantKey::clone(entry.key())
                    })
            })?;
        if track_lfu {
            self.hit_count.fetch_add(1, Ordering::Relaxed);
        }
        if missed || ts & 0xF == 0 {
            if let Some(mut guard) = self.last_tenant.try_write() {
                *guard = Some(TenantKey::clone(&tenant));
            }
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

/// Rejects a child reached through a stale edge; a split re-parents it under `Node::write_lock`.
#[inline]
fn node_parent_is(node: &NodeRef, parent: &NodeRef) -> bool {
    node.parent_ptr.load(Ordering::Acquire) == Arc::as_ptr(parent) as usize
}

type Resume<H> = Option<(usize, NodeRef, TokenPageKey, NodeRef, Option<H>)>;

enum Budget {
    Tenant(usize),
    Tree(usize),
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
    /// this tree recorded from its own request.
    pub fn insert_tokens_with_hash_unless_named(
        &self,
        tokens: &[TokenId],
        tenant: &str,
        path_hash: u64,
    ) {
        self.insert_tokens_hashed(tokens, tenant, Naming::UnlessNamed(path_hash));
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
        #[cfg(test)]
        tests::before_record_hash_hook();
        walk_edges(&self.root, node, true, |n| self.claim_live(n, path_hash));
    }

    fn claim_live(&self, node: &NodeRef, path_hash: u64) {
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
        #[cfg(test)]
        tests::before_record_hash_hook();
        walk_edges(&self.root, node, true, |n| self.set_hash(n, path_hash));
    }

    fn set_hash(&self, node: &NodeRef, path_hash: u64) {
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

        let ends_at = self.insert_from(
            (Resume::<()>::None, HashMap::default()),
            tokens,
            TenantKey::clone(&tenant_id),
            next_timestamp(),
            track_lfu,
            page_size,
        );

        if let Some(end) = ends_at {
            self.record(&end, naming);
        }
    }

    /// Serializes new attachment and token credit under `write_lock` against concurrent removals.
    fn attach_and_credit(&self, n: &Node, t: &TenantKey, ts: u64, hit: u8) {
        if !n.touch_existing(t, Some(ts), hit) {
            let (_w, ok) = (n.write_lock().lock(), n.touch_tenant(t, ts, hit != 0));
            ok.then(|| self.add_tenant_tokens(t.clone(), n.token_len()));
        }
    }

    /// The caller owns root bookkeeping; each node is credited before removal can strip it.
    /// `lfu` maps `creation_time` to the credited end offset so retries skip surviving nodes and
    /// split ancestors in O(1) (even if intermediates expire) while crediting new nodes.
    fn insert_from(
        &self,
        (r, mut lfu): (Resume<impl Sized>, rustc_hash::FxHashMap<u64, usize>),
        tokens: &[TokenId],
        tenant_id: TenantKey,
        ts: u64,
        track_lfu: bool,
        page_size: usize,
    ) -> Option<NodeRef> {
        let root = || (None, Arc::clone(&self.root), tokens, None);
        let (mut above, mut current, mut remaining, mut held) =
            r.map_or_else(root, |(o, p, k, n, h)| (Some((p, k)), n, &tokens[o..], h));
        // The node the sequence ends at: the one a `Done` step names, else the
        // last node a full match descended into.
        let mut ends_at: Option<NodeRef> = None;

        // Carries state out of the match so the entry guard drops before `current` changes.
        enum InsertStep {
            Done(Option<NodeRef>),
            Continue { next: NodeRef, advance: usize },
        }

        while remaining.len() >= page_size {
            #[cfg(test)]
            if held.is_none() {
                tests::before_insert_step_hook();
            }
            let a = above.as_ref().filter(|_| held.is_none());
            let Some(guards) = a.map_or(Some(None), |(p, k)| {
                let (e, wg) = (p.edge(*k, &current, true)?, current.write_lock().lock());
                let ok = current.tenant_last_access_time.contains_key(&tenant_id);
                ok.then_some(Some((wg, e)))
            }) else {
                (above, current, remaining) = (None, Arc::clone(&self.root), tokens);
                continue;
            };
            let page_key = page_key_of(remaining, page_size);

            let step = match current.children.entry(page_key) {
                Entry::Vacant(entry) => {
                    let new_node = Arc::new(Node::new(remaining, page_size));
                    new_node.set_parent(&current, page_key);
                    new_node.touch_tenant(&tenant_id, ts, track_lfu);
                    self.add_tenant_tokens(tenant_id, remaining.len());
                    entry.insert(Arc::clone(&new_node));
                    return Some(new_node);
                }
                Entry::Occupied(mut entry) => {
                    let child = Arc::clone(entry.get());
                    let child_tokens = child.slice(None);
                    let child_len = child_tokens.len();

                    let common_len = common_page_prefix(remaining, child_tokens, page_size);
                    let (created, start) = (child.creation_time, tokens.len() - remaining.len());
                    let hit = track_lfu && lfu.get(&created).copied().unwrap_or(0) <= start;
                    hit.then(|| lfu.insert(created, start + common_len));

                    if common_len == 0 {
                        InsertStep::Done(None)
                    } else if common_len == child_len {
                        // Full match: continue. Count the tokens only on first attach (atomic in
                        // `touch_tenant`), or repeat traffic inflates `tenant_token_count`.
                        self.attach_and_credit(&child, &tenant_id, ts, u8::from(hit));
                        InsertStep::Continue {
                            next: child,
                            advance: common_len,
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
                        // Attach and credit before publication against concurrent removals/replays.
                        self.attach_and_credit(&intermediate_node, &tenant_id, ts, u8::from(hit));
                        entry.insert(Arc::clone(&intermediate_node));
                        InsertStep::Done(Some(intermediate_node))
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
                        let mut new_branch: Option<NodeRef> = None;
                        if new_remaining.len() >= page_size {
                            let new_node = Arc::new(Node::new(new_remaining, page_size));
                            let new_page_key = page_key_of(new_remaining, page_size);
                            new_node.set_parent(&intermediate_node, new_page_key);
                            new_node.touch_tenant(&tenant_id, ts, track_lfu);
                            self.add_tenant_tokens(tenant_id.clone(), new_remaining.len());
                            intermediate_node
                                .children
                                .insert(new_page_key, Arc::clone(&new_node));
                            new_branch = Some(new_node);
                        }
                        self.attach_and_credit(&intermediate_node, &tenant_id, ts, u8::from(hit));
                        entry.insert(intermediate_node);
                        InsertStep::Done(new_branch)
                    }
                }
            };

            drop((guards, held.take()));

            match step {
                InsertStep::Done(end) => {
                    ends_at = end;
                    break;
                }
                InsertStep::Continue { next, advance } => {
                    above = Some((current, page_key));
                    remaining = &remaining[advance..];
                    current = next;
                    if remaining.len() < page_size {
                        ends_at = Some(Arc::clone(&current));
                    }
                }
            }
        }

        ends_at
    }

    /// Advances `child.base` and re-parents it under `write_lock` and one seqlock version pair.
    fn split_child(
        current: &NodeRef,
        child: &NodeRef,
        child_tokens: &[TokenId],
        page_key: TokenPageKey,
        common_len: usize,
        page_size: usize,
    ) -> NodeRef {
        use TokenBuf::Shared;
        let suffix_page_key = page_key_of(&child_tokens[common_len..], page_size);
        let _wguard = child.write_lock().lock();
        let (old, lock) = (child.base.load(Ordering::Relaxed), ParkingLotMutex::new(()));
        let (sb, prefix) = (old + common_len, &child_tokens[..common_len]);
        let tenant_map = child.tenant_last_access_time.clone();
        let last_tenant = child.last_tenant.read().clone();
        // Share a `Shared` `buf` at or past half capacity; copy tight otherwise.
        let (buf, base, end) = match &child.buf {
            Shared(a, _) if sb >= a.len() / 2 => (Shared(Arc::clone(a), lock), old, sb),
            _ => (token_buf(prefix, page_size), 0, common_len),
        };
        let intermediate_node = Arc::new(Node {
            buf,
            version: AtomicU32::new(0),
            base: AtomicUsize::new(base),
            end,
            children: new_children_map(),
            tenant_last_access_time: tenant_map,
            last_tenant: ParkingLotRwLock::new(last_tenant),
            parent: ParkingLotRwLock::new(Arc::downgrade(current)),
            parent_ptr: AtomicUsize::new(Arc::as_ptr(current) as usize),
            page_key: ParkingLotRwLock::new(Some(page_key)),
            hit_count: AtomicU64::new(child.hit_count.load(Ordering::Relaxed)),
            creation_time: child.creation_time,
            priority: AtomicI32::new(child.priority.load(Ordering::Relaxed)),
            path_hash: AtomicU64::new(0),
        });

        // Link the child under the still-private intermediate node before exposing it via
        // `child.parent`, so upward readers never see a half-linked split.
        intermediate_node
            .children
            .insert(suffix_page_key, Arc::clone(child));
        child.version.fetch_add(1, Ordering::Relaxed);
        fence(Ordering::Release);
        child.base.store(sb, Ordering::Release);
        child.set_parent(&intermediate_node, suffix_page_key);
        child.version.fetch_add(1, Ordering::Release);
        intermediate_node
    }

    /// MRU and LFU need a full hit recorded on the prefix a concurrent split creates; LRU does not,
    /// since that prefix becomes a leaf only after its fresher suffix is evicted.
    fn holds_full_hit_edge(&self) -> bool {
        use EvictionPolicy::{Lfu, Mru};
        matches!(self.eviction_policy, Lfu | Mru)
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

        let mut matched_tokens = 0;
        let mut last_tenant: Option<TenantKey> = None;
        let mut last_match_node: Option<NodeRef> = None;
        let mut partial_tenants: Option<Vec<TenantId>> = None;
        let mut remaining = tokens;
        let mut current = Arc::clone(&self.root);

        let track_lfu = self.eviction_policy == EvictionPolicy::Lfu;
        let hold_edge = self.holds_full_hit_edge();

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

                    let (base, p_ptr) = child.snapshot_span();
                    if p_ptr != Arc::as_ptr(&current) as usize {
                        std::hint::spin_loop();
                        break 'probe MatchStep::Retry;
                    }
                    let child_tokens = child.slice(Some(base));

                    let match_len = common_page_prefix(remaining, child_tokens, page_size);

                    if match_len == 0 {
                        MatchStep::Done
                    } else {
                        let partial = match_len < child_tokens.len();
                        let Some(_e) = current.edge(page_key, &child, partial || hold_edge) else {
                            break 'probe MatchStep::Retry;
                        };
                        let tenant = child.touch_any_tenant(next_timestamp(), track_lfu);

                        if tenant.is_none() {
                            if !node_parent_is(&child, &current) {
                                break 'probe MatchStep::Retry;
                            }
                            MatchStep::Done
                        } else {
                            partial_tenants = partial.then(|| child.matched_tenants());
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
            tenant: last_tenant.unwrap_or_else(|| intern_tenant("empty")).into(),
            matched_token_count: matched_tokens,
            input_token_count,
            matched_tenants: partial_tenants
                .or_else(|| last_match_node.map(|node| node.matched_tenants()))
                .unwrap_or_default(),
        }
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
        let hold_edge = self.holds_full_hit_edge();
        // One LRU stamp per request: it orders the request after every earlier one and before every
        // later one, the only property eviction needs.
        let ts = next_timestamp();

        let mut matched_tokens = 0usize;
        let mut remaining = tokens;
        struct Step {
            node: NodeRef,
            stamped: Option<TenantKey>,
            key: TokenPageKey,
            end: usize,
        }
        let mut path: Vec<Step> = Vec::with_capacity(16);
        let mut current: Option<usize> = None;
        let mut last_full: Option<usize> = None;
        let mut partial: Option<(TenantKey, Vec<TenantId>)> = None;
        let mut match_frozen = false;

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
            let current_node = match current {
                Some(i) => &path[i].node,
                None => &self.root,
            };

            let step = match current_node.children.get(&page_key) {
                None => MatchStep::Stop,
                Some(child_ref) => 'probe: {
                    let child = Arc::clone(child_ref.value());
                    drop(child_ref);

                    let (base, p_ptr) = child.snapshot_span();
                    if p_ptr != Arc::as_ptr(current_node) as usize {
                        std::hint::spin_loop();
                        break 'probe MatchStep::Retry;
                    }
                    let child_tokens = child.slice(Some(base));
                    let match_len = common_page_prefix(remaining, child_tokens, page_size);

                    if match_len == 0 {
                        MatchStep::Stop
                    } else if match_len < child_tokens.len() {
                        if !match_frozen {
                            let Some(_e) = current_node.edge(page_key, &child, true) else {
                                break 'probe MatchStep::Retry;
                            };
                            if let Some(t) = child.touch_any_tenant(ts, track_lfu) {
                                matched_tokens += match_len;
                                partial = Some((t, child.matched_tenants()));
                            }
                            match_frozen = true;
                        }
                        MatchStep::Stop
                    } else {
                        let mut tenant = None;
                        if !match_frozen {
                            let Some(_e) = current_node.edge(page_key, &child, hold_edge) else {
                                break 'probe MatchStep::Retry;
                            };
                            match child.touch_any_tenant(ts, track_lfu) {
                                None => {
                                    if !node_parent_is(&child, current_node) {
                                        break 'probe MatchStep::Retry;
                                    }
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
                        end: tokens.len() - remaining.len() + advance,
                    });
                    remaining = &remaining[advance..];
                    current = Some(path.len() - 1);
                }
            }
        }

        let (matched_key, matched_tenants) = match (partial, last_full) {
            (Some((t, holders)), _) => (Some(t), holders),
            (None, Some(i)) => (path[i].stamped.clone(), path[i].node.matched_tenants()),
            (None, None) => (None, Vec::new()),
        };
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

        // Each replay attach is made under the parent's child entry after confirming it still names
        // the node; the detach takes that shard's write lock, so the two serialize.
        let mut lost_edge = false;
        let (mut held, mut at) = (None, 0usize);
        for (i, step) in path.iter().enumerate() {
            (held, at) = (None, i);
            #[cfg(test)]
            tests::before_replay_step_hook();
            let (node, matched) = (&step.node, &step.stamped);
            let keep = (remaining.len() >= page_size).then(|| path.len() - 1) == Some(i);
            if !(keep || track_lfu)
                && matched.as_ref().is_some_and(|t| t == &tenant_id)
                && node.tenant_last_access_time.contains_key(&tenant_id)
            {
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
            let (wg, mut _guards) = (keep.then(|| node.write_lock().lock()), None);
            let stamp = (!matched.as_ref().is_some_and(|t| t == &tenant_id)).then_some(ts);
            if node.touch_existing(&tenant_id, stamp, u8::from(track_lfu)) {
                held = wg.zip(edge);
                continue;
            }
            drop(wg);
            if i != 0 {
                drop(edge);
                let pw = parent.write_lock().lock();
                let ok = parent.tenant_last_access_time.contains_key(&tenant_id);
                let Some(e) = ok.then(|| parent.edge(step.key, node, true)).flatten() else {
                    lost_edge = true;
                    break;
                };
                _guards = Some((e, pw));
            }
            self.attach_and_credit(node, &tenant_id, ts, u8::from(track_lfu));
        }

        let seen = |n| HashMap::from_iter(path[..n].iter().map(|s| (s.node.creation_time, s.end)));
        if lost_edge {
            // A path node left the tree between match and replay; descend again from the root, and
            // `insert_from` credits only newly attached edges, so nothing is counted twice.
            let ends_at = self.insert_from(
                (Resume::<()>::None, seen(if track_lfu { at } else { 0 })),
                tokens,
                TenantKey::clone(&tenant_id),
                ts,
                track_lfu,
                page_size,
            );
            if let Some(end) = ends_at {
                self.record_hash(&end, path_hash);
            }
        } else if remaining.len() >= page_size {
            let r = path.split_last().map(|(s, rest)| {
                let p = rest.last().map_or(&self.root, |x| &x.node);
                (s.end, Arc::clone(p), s.key, Arc::clone(&s.node), held)
            });
            let ends_at = self.insert_from(
                (r, seen(if track_lfu { path.len() } else { 0 })),
                tokens,
                TenantKey::clone(&tenant_id),
                ts,
                track_lfu,
                page_size,
            );
            if let Some(end) = ends_at {
                self.record_hash(&end, path_hash);
            }
        } else {
            drop(held);
            let end = match current {
                Some(i) => &path[i].node,
                None => &self.root,
            };
            self.record_hash(end, path_hash);
        }

        result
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
    /// monotonic counters from 0.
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
        use std::{cmp::Reverse, collections::BinaryHeap};

        let current_count = self
            .tenant_token_count
            .get(tenant.as_ref())
            .map(|v| *v)
            .unwrap_or(0);

        if current_count <= max_tokens {
            return;
        }

        let mut evicted = 0;
        let (mut prev, mut stalled, mut passes, mut stale) = (current_count, 0, 1, 0);

        let mut leaves: Vec<(NodeRef, u64)> = Vec::new();
        self.collect_tenant_leaves(&self.root, tenant, &mut leaves);

        let mut heap: BinaryHeap<Reverse<((i64, u64), usize)>> = BinaryHeap::new();

        let mut leaf_data: Vec<NodeRef> = Vec::with_capacity(leaves.len());

        for (node, ts) in leaves.drain(..) {
            let priority = self.compute_eviction_priority(&node, ts);
            let idx = leaf_data.len();
            leaf_data.push(node);
            heap.push(Reverse((priority, idx)));
        }

        let mut q = rustc_hash::FxHashSet::from_iter(leaf_data.iter().map(Arc::as_ptr));
        while let Some(live) = Some(self.tenant_token_size(tenant)).filter(|&n| n > max_tokens) {
            leaves.retain(|(n, _)| q.insert(Arc::as_ptr(n)));
            for (n, ts) in leaves.drain(..) {
                let p = self.compute_eviction_priority(&n, ts);
                heap.push(Reverse((p, leaf_data.len())));
                leaf_data.push(n);
            }
            let Some(Reverse((_, idx))) = heap.pop() else {
                leaf_data.clear();
                q.clear();
                (prev, stalled, stale) = (live, if live < prev { 0 } else { stalled + 1 }, 0);
                if passes < Self::MAX_EVICTION_PASSES && stalled < Self::MAX_NON_SHRINKING_PASSES {
                    passes += 1;
                    self.collect_tenant_leaves(&self.root, tenant, &mut leaves);
                    continue;
                }
                break;
            };

            let node = &leaf_data[idx];
            q.remove(&Arc::as_ptr(node));
            let (node_tokens, parent_became_leaf) =
                self.remove_tenant_and_cleanup(node, tenant, max_tokens);
            if node_tokens > 0 {
                evicted += node_tokens;

                if let Some((parent_node, parent_ts)) = parent_became_leaf {
                    q.insert(Arc::as_ptr(&parent_node));
                    let priority = self.compute_eviction_priority(&parent_node, parent_ts);
                    let new_idx = leaf_data.len();
                    leaf_data.push(parent_node);
                    heap.push(Reverse((priority, new_idx)));
                }
            } else if node.tenant_last_access_time.contains_key(tenant.as_ref()) {
                if stale == Self::MAX_EVICTION_PASSES {
                    heap.clear();
                } else {
                    stale += 1;
                    self.collect_tenant_leaves(node, tenant, &mut leaves);
                }
            }
        }

        debug!(
            tenant = %tenant.as_ref(),
            evicted = evicted,
            remaining = current_count.saturating_sub(evicted),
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
        #[cfg(test)]
        if Arc::ptr_eq(node, &self.root) {
            tests::before_collect_leaves_hook();
        }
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
        #[cfg(test)]
        if Arc::ptr_eq(node, &self.root) {
            tests::after_collect_leaves_hook();
        }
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
        !Self::has_child_with_tenant(node, tenant_id.as_ref())
    }

    fn has_child_with_tenant<Q: Hash + Eq + ?Sized>(node: &NodeRef, tenant: &Q) -> bool
    where
        TenantKey: Borrow<Q>,
    {
        node.children
            .iter()
            .any(|c| c.value().tenant_last_access_time.contains_key(tenant))
    }

    fn remove_tenant_and_cleanup(
        &self,
        node: &NodeRef,
        tenant_id: &TenantId,
        max: usize,
    ) -> (usize, Option<(NodeRef, u64)>) {
        let node_tokens = self.remove_tenant_tokens(node, tenant_id.as_ref(), Budget::Tenant(max));
        let parent = (node_tokens > 0)
            .then(|| self.cleanup_empty_ancestors_with_parent(node, tenant_id))
            .flatten();
        (node_tokens, parent)
    }

    /// Checks leaf status and budget, strips `tenant_id`, and debits under `(write_lock, count shard)`.
    fn remove_tenant_tokens(&self, node: &NodeRef, tenant_id: &str, budget: Budget) -> usize {
        let _wguard = node.write_lock().lock();
        let leaf = !Self::has_child_with_tenant(node, tenant_id);
        let entry = leaf.then(|| self.tenant_token_count.get_mut(tenant_id));
        let mut count = match (entry, &budget) {
            (Some(Some(count)), Budget::Tenant(max)) if *count > *max => count,
            (Some(Some(count)), Budget::Tree(max)) if self.total_token_size() > *max => count,
            _ => return 0,
        };
        #[cfg(test)]
        tests::before_evict_remove_hook();
        // Eviction skips `self.root`, but keep its bit cleared under the shard lock if passed.
        let removed = if Arc::ptr_eq(node, &self.root) {
            node.tenant_last_access_time
                .remove_if(tenant_id, |key, _| {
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

        let (len, debited) = (node.token_len(), node.token_len().min(*count));
        *count -= debited;
        self.total_token_count.fetch_sub(debited, Ordering::Relaxed);
        (matches!(budget, Budget::Tree(_)) && *count == 0).then(|| self.clear_root_row(tenant_id));
        len
    }

    /// Remove empty nodes walking up via parent pointers.
    /// Returns Some((parent_node, ts)) if a non-root ancestor became a tenant-leaf.
    fn cleanup_empty_ancestors_with_parent(
        &self,
        node: &NodeRef,
        tenant_id: &TenantId,
    ) -> Option<(NodeRef, u64)> {
        let kept = !node.is_empty() && Self::has_child_with_tenant(node, tenant_id.as_ref());
        let candidate = self.detach_empty_ancestors(node)?;
        walk_edges(&self.root, &candidate, true, |_| ())?;
        if kept || !self.is_tenant_leaf(&candidate, tenant_id) {
            return None;
        }
        let ts = *candidate.tenant_last_access_time.get(tenant_id.as_ref())?;
        Some((candidate, ts))
    }

    /// Detach `node` and emptied ancestors, returning the first non-empty non-root ancestor.
    fn detach_empty_ancestors(&self, node: &NodeRef) -> Option<NodeRef> {
        let mut current = Arc::clone(node);
        if !current.is_empty() {
            let parent = current.parent.read().upgrade()?;
            return (!Arc::ptr_eq(&parent, &self.root)).then_some(parent);
        }

        loop {
            let parent_weak = current.parent.read();
            let parent = parent_weak.upgrade()?;
            drop(parent_weak);

            let page_key_guard = current.page_key.read();
            let page_key = (*page_key_guard)?;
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
            if !detached || Arc::ptr_eq(&parent, &self.root) || !parent.is_empty() {
                return (!Arc::ptr_eq(&parent, &self.root)).then_some(parent);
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

    fn add_tenant_tokens(&self, tenant_id: TenantKey, tokens: usize) {
        if tokens == 0 {
            return;
        }
        #[cfg(test)]
        tests::before_credit_hook();
        let rows = &self.tenant_token_count;
        let mut size = rows.get_mut(&tenant_id).unwrap_or_else(|| {
            rows.entry(SizeKey::from(TenantKey::clone(&tenant_id)))
                .or_insert(0)
        });
        let was_zero = *size == 0;
        *size += tokens;
        self.total_token_count.fetch_add(tokens, Ordering::Relaxed);
        // A size sweep can zero the count and clear the root row after `ensure_root_rows` ran;
        // restore both under this size-row guard, locking as `ensure_root_rows_cold` does.
        if was_zero && !self.root_tenants.contains(tenant_id.slot()) {
            self.restore_root_row(&tenant_id);
        }
    }

    #[cold]
    #[inline(never)]
    fn restore_root_row(&self, tenant: &TenantKey) {
        let rows = &self.root.tenant_last_access_time;
        let _root = rows.entry(TenantKey::clone(tenant)).or_insert(0);
        self.root_tenants.insert(tenant.slot());
    }

    /// Callers holding a `tenant_token_count` guard match `ensure_root_rows_cold` lock order:
    /// `tenant_token_count` then `root.tenant_last_access_time`.
    fn clear_root_row<Q: Hash + Eq + ?Sized>(&self, tenant: &Q)
    where
        TenantKey: Borrow<Q>,
    {
        self.root.tenant_last_access_time.remove_if(tenant, |k, _| {
            self.root_tenants.remove(k.slot());
            true
        });
    }

    #[cfg(test)]
    fn sub_tenant_tokens_inner<Q: Hash + Eq + ?Sized>(
        &self,
        tenant: &Q,
        tokens: usize,
        clear_root_at_zero: bool,
    ) where
        SizeKey: Borrow<Q>,
        TenantKey: Borrow<Q>,
    {
        if tokens == 0 {
            return;
        }
        if let Some(mut count) = self.tenant_token_count.get_mut(tenant) {
            let removed = tokens.min(*count);
            *count -= removed;
            self.total_token_count.fetch_sub(removed, Ordering::Relaxed);
            if clear_root_at_zero && *count == 0 {
                self.clear_root_row(tenant);
            }
        }
    }

    #[cfg(test)]
    fn sub_tenant_tokens(&self, tenant: &TenantId, tokens: usize) {
        self.sub_tenant_tokens_inner(tenant.as_ref(), tokens, false);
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

        let mut nodes: Vec<NodeRef> = Vec::new();
        Self::collect_tenant_nodes_pruned(&self.root, tenant_id, &mut nodes);

        let collected_tokens: usize = nodes.iter().map(|node| node.token_len()).sum();
        if collected_tokens != expected_tokens {
            nodes.clear();
            self.collect_tenant_nodes(&self.root, tenant_id, &mut nodes);
        }
        let mut passes = 1;
        let (mut pass_start, mut stalled) = (expected_tokens, 0usize);
        loop {
            #[cfg(test)]
            tests::before_purge_pass_hook();
            nodes.reverse();
            for node in &nodes {
                let n = self.remove_tenant_tokens(node, tenant_id.as_ref(), Budget::Tenant(0));
                (n != 0).then(|| self.detach_empty_ancestors(node));
            }
            let (live, max) = (self.tenant_token_size(tenant_id), Self::MAX_EVICTION_PASSES);
            (pass_start, stalled) = (live, if live < pass_start { 0 } else { stalled + 1 });
            if live == 0 || passes == max || stalled == Self::MAX_NON_SHRINKING_PASSES {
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

    fn collect_tenant_nodes(
        &self,
        node: &NodeRef,
        tenant_id: &TenantId,
        result: &mut Vec<NodeRef>,
    ) {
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

    const MAX_EVICTION_PASSES: usize = 32;
    const MAX_NON_SHRINKING_PASSES: usize = 3;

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
                if Self::has_child_with_tenant(&node, &tenant) {
                    continue;
                }
                let node_tokens = self.remove_tenant_tokens(&node, &tenant, Budget::Tree(max_size));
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
                    let kept = !node.is_empty() && Self::has_child_with_tenant(&node, &tenant);
                    let candidate = self.detach_empty_ancestors(&node);
                    candidate.filter(|_| !kept)
                }) else {
                    continue;
                };
                let key = (Arc::as_ptr(&parent) as usize, TenantKey::clone(&tenant));
                if promoted.contains(&key) {
                    continue;
                }
                if let Some(list) = witnesses.get_mut(&key) {
                    // No `write_lock`: detached nodes never regain tenants, and `split_child`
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
                if let Some(parent_ts) = parent.tenant_last_access_time.get(&tenant).map(|ts| *ts) {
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
                let tenants: Vec<(TenantKey, u64)> = node
                    .tenant_last_access_time
                    .iter()
                    .map(|entry| (TenantKey::clone(entry.key()), *entry.value()))
                    .collect();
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
                for (tenant, ts) in tenants {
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
#[inline(never)]
fn walk_edges(root: &NodeRef, at: &NodeRef, once: bool, mut f: impl FnMut(&NodeRef)) -> Option<()> {
    let mut current = Arc::clone(at);
    while !Arc::ptr_eq(&current, root) {
        let (page_key, parent) = {
            let _wguard = current.write_lock().lock();
            let parent = current.parent.read().upgrade()?;
            let page_key = (*current.page_key.read())?;
            (page_key, parent)
        };
        let edge = parent
            .children
            .get(&page_key)
            .filter(|child| Arc::ptr_eq(child.value(), &current))
            .map(|_| f(&current));
        let Some(()) = edge else {
            let same_link = {
                let _wguard = current.write_lock().lock();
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
    let mut edges: Vec<Vec<TokenId>> = Vec::new();
    walk_edges(root, node, false, |n| edges.push(n.slice(None).to_vec()))?;
    let mut path = Vec::with_capacity(edges.iter().map(Vec::len).sum());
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
                let _wguard = child.write_lock().lock();
                let parent_matches = node_parent_is(&child, &frame_node);
                let page_key = *child.page_key.read();
                if parent_matches {
                    self.path.extend_from_slice(child.slice(None));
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
