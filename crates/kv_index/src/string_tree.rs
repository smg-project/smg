use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    hash::{BuildHasherDefault, Hasher},
    sync::{
        atomic::{fence, AtomicU64, AtomicUsize, Ordering},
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
type NodeHead = (NodeText, TenantMap<u64>);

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
use std::sync::atomic::AtomicBool;

#[cfg(test)]
thread_local! {
    static SPLIT_WALK_CHARS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SNAPSHOT_RETRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SNAPSHOT_RETRY_SIGNAL: std::cell::RefCell<Option<Arc<AtomicBool>>> =
        const { std::cell::RefCell::new(None) };
    static CLONE_REVALIDATE_SIGNAL: std::cell::RefCell<Option<(usize, Arc<AtomicBool>)>> =
        const { std::cell::RefCell::new(None) };
    static CLONE_ENTER_SIGNAL: std::cell::RefCell<Option<(Arc<AtomicUsize>, Arc<AtomicBool>)>> =
        const { std::cell::RefCell::new(None) };
    static PATH_LOOKUP_RETRY_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Immutable UTF-8 buffer with seqlock-guarded `(base, char_count)` and fixed `end`.
/// Splits share `buf` when `suffix_base >= buf.len() / 2` (<2x live bytes in any split order,
/// <4x after suffix eviction) and serialize under `write_lock`.
struct NodeText {
    buf: Arc<str>,
    version: AtomicU64,
    base: AtomicUsize,
    char_count: AtomicUsize,
    end: usize,
    write_lock: parking_lot::Mutex<()>,
}

#[cfg(test)]
fn note_snapshot_retry() {
    SNAPSHOT_RETRIES.set(SNAPSHOT_RETRIES.get() + 1);
    SNAPSHOT_RETRY_SIGNAL.with(|slot| {
        if let Some(flag) = slot.borrow().as_ref() {
            flag.store(true, Ordering::Release);
        }
    });
}

#[cfg(test)]
fn note_clone_revalidate(node: &NodeRef, has_bad: bool) {
    if has_bad {
        CLONE_REVALIDATE_SIGNAL.with(|slot| {
            if let Some((target, flag)) = slot.borrow().as_ref() {
                if *target == Arc::as_ptr(node) as usize {
                    flag.store(true, Ordering::Release);
                }
            }
        });
    }
}

#[cfg(test)]
fn note_clone_enter(node: &NodeRef) {
    CLONE_ENTER_SIGNAL.with(|slot| {
        if let Some((target, flag)) = slot.borrow().as_ref() {
            if target.load(Ordering::Acquire) == Arc::as_ptr(node) as usize {
                flag.store(true, Ordering::Release);
            }
        }
    });
}

impl std::fmt::Debug for NodeText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NodeText({:?})", self.as_str())
    }
}

struct Span<'a>(usize, &'a [u8], usize, usize);
struct SplitText {
    prefix: NodeText,
    suffix_base: usize,
    suffix_chars: usize,
    first_char: char,
}
struct TextGuard<'a>(&'a NodeText, parking_lot::MutexGuard<'a, ()>);

impl NodeText {
    #[inline]
    fn new(text: String) -> Self {
        let char_count = text.chars().count();
        Self::slice(text.as_str(), 0, text.len(), char_count)
    }

    #[inline]
    fn empty() -> Self {
        Self::slice("", 0, 0, 0)
    }

    fn slice(buf: impl Into<Arc<str>>, base: usize, end: usize, char_count: usize) -> Self {
        Self {
            buf: buf.into(),
            version: AtomicU64::new(0),
            base: AtomicUsize::new(base),
            char_count: AtomicUsize::new(char_count),
            end,
            write_lock: parking_lot::Mutex::new(()),
        }
    }

    fn write_guard(&self) -> TextGuard<'_> {
        TextGuard(self, self.write_lock.lock())
    }

    #[inline]
    fn char_count(&self) -> usize {
        self.char_count.load(Ordering::Acquire)
    }

    #[inline]
    fn as_str(&self) -> &str {
        self.snap_str(None).0
    }

    #[inline]
    fn first_char(&self) -> Option<char> {
        self.as_str().chars().next()
    }

    fn try_snapshot(&self, parent: Option<&AtomicUsize>) -> Option<Span<'_>> {
        let (a, r, s) = (Ordering::Acquire, Ordering::Relaxed, self);
        let (v, b, c) = (s.version.load(a), s.base.load(r), s.char_count.load(r));
        let (p, ()) = (parent.map_or(0, |x| x.load(r)), fence(a));
        (s.version.load(r) == (v & !1)).then(|| Span(b, &s.buf.as_bytes()[b..s.end], c, p))
    }

    #[inline(always)]
    fn snapshot(&self, parent: Option<&AtomicUsize>) -> Span<'_> {
        Option::unwrap_or_else(self.try_snapshot(parent), || self.retry(parent))
    }

    #[cold]
    fn retry(&self, parent: Option<&AtomicUsize>) -> Span<'_> {
        #[cfg(test)]
        note_snapshot_retry();
        let mut waits = std::iter::repeat_n(std::hint::spin_loop as fn(), 64);
        loop {
            waits.next().unwrap_or(std::thread::yield_now)();
            if let Some(span) = self.try_snapshot(parent) {
                return span;
            }
        }
    }

    fn snap_str(&self, parent: Option<&AtomicUsize>) -> (&str, usize) {
        let Span(base, _, _, ptr) = self.snapshot(parent);
        (&self.buf[base..self.end], ptr)
    }

    #[inline]
    fn clone_text(&self) -> NodeText {
        Self::new(self.as_str().to_string())
    }
}

impl Clone for NodeText {
    fn clone(&self) -> Self {
        self.clone_text()
    }
}

impl TextGuard<'_> {
    fn plan_split(&self, other: &str, known: Option<(usize, (usize, usize))>) -> Option<SplitText> {
        let (base, end, buf) = (self.0.base.load(Ordering::Relaxed), self.0.end, &self.0.buf);
        let hit = known.filter(|k| k.0 == base).map(|k| k.1);
        #[cfg(test)]
        if hit.is_none() {
            SPLIT_WALK_CHARS.set(SPLIT_WALK_CHARS.get() + 1);
        }
        let (sc, sb) = hit.unwrap_or_else(|| shared_prefix_len(other, &buf.as_bytes()[base..end]));
        let suffix_base = (sc != 0).then_some(base + sb)?;
        Some(SplitText {
            first_char: buf[suffix_base..end].chars().next()?,
            prefix: if suffix_base >= buf.len() / 2 {
                NodeText::slice(Arc::clone(buf), base, suffix_base, sc)
            } else {
                NodeText::slice(&buf[base..suffix_base], 0, sb, sc)
            },
            suffix_base,
            suffix_chars: self.0.char_count.load(Ordering::Relaxed) - sc,
        })
    }

    fn write_span(&self, base: usize, chars: usize, f: impl FnOnce()) {
        let (t, r, _) = (self.0, Ordering::Relaxed, &self.1);
        let (v, ()) = (t.version.fetch_add(1, r), fence(Ordering::Release));
        t.base.store(base, r);
        t.char_count.store(chars, r);
        f();
        t.version.store(v + 2, Ordering::Release);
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
    text: NodeText,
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
    fn reparent(&self, g: TextGuard<'_>, base: usize, chars: usize, p: &NodeRef) {
        debug_assert!(std::ptr::eq(g.0, &self.text));
        g.write_span(base, chars, || {
            *self.parent.write() = Some(Arc::downgrade(p));
            AtomicUsize::store(&self.parent_ptr, Arc::as_ptr(p) as usize, Ordering::Release);
        });
    }

    /// Lock-free prefix probe verifying `parent_ptr == parent`; `None` signals a stale edge.
    #[inline(always)]
    fn probe_prefix(&self, rem: &str, parent: &NodeRef) -> Option<((usize, usize), usize)> {
        let Span(_, edge, chars, ptr) = self.text.snapshot(Some(&self.parent_ptr));
        (ptr == Arc::as_ptr(parent) as usize).then(|| (shared_prefix_len(rem, edge), chars))
    }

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

/// A split moves a child below a new prefix node, so a walker holding a pre-split child checks
/// this on a tenant miss to retry from the previous parent rather than stopping early.
#[inline]
fn node_parent_is(node: &NodeRef, parent: &NodeRef) -> bool {
    node.parent_ptr.load(Ordering::Acquire) == Arc::as_ptr(parent) as usize
}

fn prune(u: &Node, l: Option<&NodeRef>, rem: &str, b: &[TenantKey]) -> bool {
    if let (Some(s), Some(c)) = (l.filter(|_| !b.is_empty()), rem.chars().next()) {
        let n = s.children.get(&c).map(|e| Arc::clone(e.value()));
        return match n.as_ref().map(|x| x.probe_prefix(rem, s)) {
            Some(Some(((sc, sb), k))) if sc == k => prune(u, n.as_ref(), &rem[sb..], b),
            Some(None) => prune(u, l, rem, b),
            _ => prune(u, None, "", b),
        };
    }
    let ok = |t: &_| !b.contains(t) || l.is_some_and(|s| s.tenant_last_access_time.contains_key(t));
    u.tenant_last_access_time.retain(|t, _| ok(t));
    u.children.retain(|_, c| prune(c, l, c.text.as_str(), b));
    !u.is_empty()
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
    shared_prefix_len(a, b.as_bytes()).0
}

/// Common prefix of `a` and `b` as (chars, bytes); `#[inline]` outlines it across callers.
#[inline(always)]
fn shared_prefix_len(a: &str, b: &[u8]) -> (usize, usize) {
    let a_bytes = a.as_bytes();
    let common_byte_len = common_byte_prefix(a_bytes, b);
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
                text: NodeText::empty(),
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

            let step = match prev.children.entry(first_char) {
                Entry::Vacant(entry) => {
                    // No match - create new node with remaining text (this is the leaf)
                    // Compute remaining char count lazily - only here when creating leaf
                    let remaining_char_count = remaining.chars().count();
                    let epoch = get_epoch();

                    let new_node = Arc::new(Node {
                        children: new_children_map(),
                        text: NodeText::slice(remaining, 0, remaining.len(), remaining_char_count),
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

                    let Span(b, e, matched_node_text_count, _) = matched_node.text.snapshot(None);
                    let (shared_count, shared_bytes) = shared_prefix_len(remaining, e);

                    if shared_count < matched_node_text_count {
                        let matched_text_count = shared_count;
                        // Truncate, clone the tenant map and re-parent under `write_lock` and one
                        // seqlock section so walkers never see truncated text on a stale edge.
                        let g = matched_node.text.write_guard();
                        let known = (b, (shared_count, shared_bytes));
                        let Some(split) = g.plan_split(remaining, Some(known)) else {
                            return;
                        };

                        let tenant_map = matched_node.tenant_last_access_time.clone();
                        let last_tenant = matched_node.last_tenant.read().clone();
                        let new_node = Arc::new(Node {
                            text: split.prefix,
                            children: new_children_map(),
                            parent: RwLock::new(Some(Arc::downgrade(&prev))),
                            parent_ptr: AtomicUsize::new(Arc::as_ptr(&prev) as usize),
                            tenant_last_access_time: tenant_map,
                            last_tenant: RwLock::new(last_tenant),
                            path_hash: AtomicU64::new(0),
                        });

                        // One node more for each tenant cloned into the split prefix.
                        for entry in &new_node.tenant_last_access_time {
                            self.add_tenant_chars(entry.key(), NODE_WEIGHT);
                        }

                        // Link the suffix under `new_node` before updating
                        // `matched_node.parent`, so upward readers never see a half-linked split.
                        new_node
                            .children
                            .insert(split.first_char, Arc::clone(&matched_node));
                        matched_node.reparent(g, split.suffix_base, split.suffix_chars, &new_node);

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

                        InsertStep::Continue {
                            next_prev: matched_node,
                            advance_bytes: shared_bytes,
                        }
                    }
                }
            };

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
            .insert(TenantKey::clone(&tenant_id), epoch);
        self.record(&prev, naming);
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
                let Some(probe) = matched_node.probe_prefix(remaining, &prev) else {
                    std::hint::spin_loop();
                    continue;
                };
                let ((shared_count, shared_bytes), matched_node_text_count) = probe;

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

            let Span(_, matched_node_text, matched_node_text_count, p_ptr) =
                matched_node.text.snapshot(Some(&matched_node.parent_ptr));
            if p_ptr != Arc::as_ptr(current_node) as usize {
                std::hint::spin_loop();
                continue;
            }
            match partial_shared_prefix(remaining.as_bytes(), matched_node_text) {
                None => {
                    // Full match: record for ancestor re-attach.
                    let matched_node_text_len = matched_node_text.len();
                    matched_chars += matched_node_text_count;
                    consumed_chars += matched_node_text_count;
                    remaining = &remaining[matched_node_text_len..];
                    path.push(matched_node);
                    keys.push(first_char);
                    current = Some(path.len() - 1);
                }
                Some(shared) => {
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
            let edge = parent.children.get(&keys[i]);
            if !edge
                .as_ref()
                .is_some_and(|edge| Arc::ptr_eq(edge.value(), node))
            {
                lost_edge = true;
                break;
            }
            // Every split takes this entry for writing, so the count cannot change while `edge`
            // is held.
            self.attach_counted(node, &tenant_id, node.text.char_count() + NODE_WEIGHT);
            drop(edge);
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
            leaf.tenant_last_access_time
                .insert(TenantKey::clone(&tenant_id), epoch);
            self.record_hash(leaf, path_hash);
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
                .insert(TenantKey::clone(&tenant), epoch);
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
                    if !node_parent_is(&matched_node, &prev) {
                        std::hint::spin_loop();
                        continue;
                    }
                    break;
                }

                let Some(probe) = matched_node.probe_prefix(remaining, &prev) else {
                    std::hint::spin_loop();
                    continue;
                };
                let ((shared_count, shared_bytes), matched_node_text_count) = probe;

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

        if curr.tenant_last_access_time.contains_key(&tenant_id) {
            let epoch = get_epoch();
            curr.tenant_last_access_time
                .insert(TenantKey::clone(&tenant_id), epoch);
        }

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

            if Arc::ptr_eq(&node, &self.root) {
                continue;
            }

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

            let node_len = self.remove_tenant_from_node(&node, &tenant);
            self.sub_tenant_chars(&tenant, node_len);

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
                                timestamp: *timestamp,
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
            let node_size = curr.text.char_count() + self.weight_of(&curr);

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

        self.evict_tenant_entries(tenant, current_count - max_chars);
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
            .map(|(node, _)| node.text.char_count() + NODE_WEIGHT)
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

    /// `remove_if` checks the node is still this child and empty under the shard lock; the first
    /// char is read first because `remove_if` needs the key.
    fn detach_if_empty(&self, parent: &NodeRef, node: &NodeRef) {
        let first_char = node.text.first_char();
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

            evicted += self.remove_tenant_from_node(&node, tenant_id);
        }

        self.sub_tenant_chars(tenant_id, evicted);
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
            let start = stack.len();
            for child in &node.children {
                stack.push(Arc::clone(child.value()));
            }
            // Popped in map order: eviction by tenant sorts by time with a stable sort, so equal
            // times keep this order.
            stack[start..].reverse();
        }
    }

    /// Ownership is removed and the length read under `text.write_lock`, so a concurrent split
    /// cannot leave the count off by the prefix.
    fn remove_tenant_from_node(&self, node: &NodeRef, tenant_id: &TenantId) -> usize {
        let (_wguard, text) = (node.text.write_guard(), &node.text);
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
        NodeText::write_guard(&self.root.text).write_span(self.root.text.end, 0, || {});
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
        let node_text = &node.text;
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
    /// text seqlock ensure individual reads are safe, but the snapshot
    /// may reflect a mix of pre-split and post-split state.  This is
    /// acceptable for mesh sync (eventual consistency).
    pub fn snapshot(&self) -> TreeSnapshot {
        let mut nodes = Vec::new();
        Self::snapshot_node(&Self::clone_subtree(&self.root, None), &mut nodes);
        TreeSnapshot { nodes }
    }

    fn snapshot_node(node: &Node, out: &mut Vec<SnapshotNode>) {
        let text = &node.text;
        let edge = text.as_str().to_string();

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
            let (_g, text) = (current.text.write_guard(), &current.text);
            let Some(parent) = current.parent.read().as_ref().and_then(Weak::upgrade) else {
                return PathLookup::Detached;
            };
            let Some(first_char) = text.first_char() else {
                return PathLookup::Detached;
            };
            (first_char, parent)
        };
        let edge = parent
            .children
            .get(&first_char)
            .filter(|child| Arc::ptr_eq(child.value(), &current))
            .and_then(|_| {
                let (edge, p_ptr) = current.text.snap_str(Some(&current.parent_ptr));
                (p_ptr == Arc::as_ptr(&parent) as usize).then(|| edge.to_string())
            });
        let Some(edge) = edge else {
            // With no `merge_tree` active, an unchanged `(parent, first_char)` link proves
            // `current` was detached or replaced rather than split.
            let same_link = {
                let (edge, p_ptr) = current.text.snap_str(Some(&current.parent_ptr));
                edge.starts_with(first_char) && p_ptr == Arc::as_ptr(&parent) as usize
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
    node: Weak<Node>,
    remaining_children: std::vec::IntoIter<Weak<Node>>,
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
                node: Arc::downgrade(&tree.root),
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
                        frame.node.upgrade(),
                        frame.prefix_len,
                        frame.verified_merge_epoch,
                        frame.remaining_children.by_ref().find_map(|w| w.upgrade()),
                    )
                })
            else {
                return self.finish();
            };
            let (Some(frame_node), Some(child)) = (frame_node, child) else {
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
                let (edge, p_ptr) = child.text.snap_str(Some(&child.parent_ptr));
                let first_char = edge.chars().next();
                let parent_matches = p_ptr == Arc::as_ptr(&frame_node) as usize;
                if parent_matches {
                    self.path.push_str(edge);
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
                    node: Arc::downgrade(&child),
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

fn collect_sorted_children(node: &NodeRef) -> Vec<Weak<Node>> {
    let mut children: Vec<(char, Weak<Node>)> = node
        .children
        .iter()
        .map(|entry| (*entry.key(), Arc::downgrade(entry.value())))
        .collect();
    children.sort_by_key(|(c, _)| *c);
    children.into_iter().map(|(_, n)| n).collect()
}

impl Tree {
    /// The snapshot must be in pre-order (parent before children) with `child_count` giving the
    /// structure.
    pub fn from_snapshot(snapshot: &TreeSnapshot) -> Self {
        let mut tree = Tree::new();
        if snapshot.nodes.is_empty() {
            return tree;
        }
        let _ = Arc::get_mut(&mut tree.root)
            .map(|r| std::mem::replace(&mut r.text, NodeText::new(snapshot.nodes[0].edge.clone())));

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
                text: NodeText::new(child_snap.edge.clone()),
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
        self.merge(&remote_tree.root);
    }

    /// Merge another tree into this tree.
    ///
    /// Walks both trees recursively. At each node, merges tenant maps
    /// (remote wins on newer epoch) and reconciles children using the
    /// three-case edge comparison.
    pub fn merge_tree(&self, remote: &Tree) {
        (!std::ptr::eq(self, remote)).then(|| self.merge(&Self::clone_subtree(&remote.root, None)));
    }

    fn merge(&self, remote: &NodeRef) {
        self.active_merges.fetch_add(1, Ordering::AcqRel);
        self.merge_epoch.fetch_add(1, Ordering::Release);
        let _guard = MergeEpochGuard {
            active_merges: &self.active_merges,
            merge_epoch: &self.merge_epoch,
        };
        let rt = &remote.tenant_last_access_time;
        self.merge_remote_tenants(&self.root, rt, || self.root.text.char_count());
        self.merge_nodes(&self.root, remote);
    }

    fn merge_nodes(&self, local: &NodeRef, remote: &NodeRef) {
        // Merge children (`remote` is a private detached tree).
        for remote_entry in &remote.children {
            let rc = *remote_entry.key();
            let remote_child = remote_entry.value().clone();
            let remote_edge = remote_child.text.as_str().to_string();

            let entry = local.children.entry(rc);
            if let Entry::Occupied(mut local_entry) = entry {
                let local_child = local_entry.get().clone();
                let g = local_child.text.write_guard();
                let local_edge = local_child.text.as_str().to_string();
                let shared = shared_prefix_count(&local_edge, &remote_edge);
                let t = &remote_child.tenant_last_access_time;

                if shared == local_edge.chars().count() && shared == remote_edge.chars().count() {
                    // Case 1: exact match — merge tenants under guard, then recurse
                    self.merge_remote_tenants(&local_child, t, || shared);
                    drop((g, local_entry));
                    self.merge_nodes(&local_child, &remote_child);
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
                    drop((g, local_entry));

                    let remote_remainder = advance_by_chars(&remote_edge, shared);
                    let Some(rem_first) = remote_remainder.chars().next() else {
                        continue;
                    };

                    // The remote continues below the local child's edge. Merge
                    // the remainder as the one child of a tenant-less virtual
                    // entry standing in for the local child: the children loop
                    // then compares the remainder's edge against the local
                    // child's own child under the same first char (exact,
                    // prefix or diverging) and grafts it when there is none.
                    // The two entries share that first char only, so they are
                    // never merged as one path.
                    let trimmed_remote = Self::clone_subtree_as(
                        &remote_child,
                        NodeText::new(remote_remainder.to_string()),
                        None,
                    );
                    let below_local_child = Arc::new(Node {
                        children: new_children_map(),
                        text: NodeText::empty(),
                        tenant_last_access_time: new_tenant_map(),
                        parent: RwLock::new(None),
                        parent_ptr: AtomicUsize::new(0),
                        last_tenant: RwLock::new(None),
                        path_hash: AtomicU64::new(0),
                    });
                    below_local_child.children.insert(rem_first, trimmed_remote);
                    self.merge_nodes(&local_child, &below_local_child);
                } else {
                    // Case 3: shared prefix shorter than at least one edge.
                    // Covers both "shorter than both" and "remote is prefix of local".
                    // Split local node at the shared prefix point,
                    // then attach remote remainder as a sibling.
                    let Some(split) = g.plan_split(&remote_edge, None) else {
                        continue;
                    };

                    // Create the split node (intermediate).
                    // Tenants: union of local and remote at the shared prefix.
                    let split_node = Arc::new(Node {
                        children: new_children_map(),
                        text: split.prefix,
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

                    // Push local child down under `split_node` and update its span and parent
                    // in one seqlock section so walkers never see the truncated edge top-level.
                    split_node
                        .children
                        .insert(split.first_char, Arc::clone(&local_child));
                    local_child.reparent(g, split.suffix_base, split.suffix_chars, &split_node);

                    // Publish through the held entry so concurrent inserts cannot split or
                    // overwrite the re-parented child.
                    local_entry.insert(Arc::clone(&split_node));

                    // Create remote remainder as another child of split node,
                    // its children cloned under it with their parent pointers
                    // rewritten.
                    let remote_remainder = advance_by_chars(&remote_edge, shared);
                    if let Some(rem_first) = remote_remainder.chars().next() {
                        let remote_subtree = Self::clone_subtree_as(
                            &remote_child,
                            NodeText::new(remote_remainder.to_string()),
                            Some(&split_node),
                        );
                        self.accumulate_tenant_counts(&remote_subtree);
                        split_node.children.insert(rem_first, remote_subtree);
                    } else {
                        // The remote edge ended at the split point (it is a
                        // prefix of the local edge): its children belong under
                        // the split entry, each compared against the local
                        // remainder in the children loop.
                        drop(local_entry);
                        self.merge_nodes(&split_node, &remote_child);
                    }
                }
            } else if let Entry::Vacant(vacant) = entry {
                // No local child at this char — copy entire remote subtree
                let cloned = Self::clone_subtree(&remote_child, Some(local));
                self.accumulate_tenant_counts(&cloned);
                vacant.insert(cloned);
            }
        }
    }

    fn merge_remote_tenants(
        &self,
        node: &NodeRef,
        remote_tenants: &TenantMap<u64>,
        edge_chars: impl Fn() -> usize,
    ) {
        for entry in remote_tenants {
            let tenant_id = TenantKey::clone(entry.key());
            let remote_epoch = *entry.value();

            let is_new = !node.tenant_last_access_time.contains_key(&tenant_id);

            let should_update = node
                .tenant_last_access_time
                .get(&tenant_id)
                .map(|local_epoch| remote_epoch > *local_epoch)
                .unwrap_or(true);

            if should_update {
                node.tenant_last_access_time
                    .insert(TenantKey::clone(&tenant_id), remote_epoch);

                if is_new {
                    self.add_tenant_chars(&tenant_id, edge_chars() + self.weight_of(node));
                }
            }
        }
    }

    /// Walk a subtree and accumulate tenant char counts into the
    /// tree-level `tenant_char_count` map.  Called after grafting a
    /// remote subtree into the local tree so that size tracking and
    /// eviction remain correct.
    fn accumulate_tenant_counts(&self, node: &NodeRef) {
        let edge_chars = node.text.char_count();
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
        let edge_chars = node.text.char_count();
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
    fn clone_subtree(node: &NodeRef, parent: Option<&NodeRef>) -> NodeRef {
        let text = node.text.clone();
        Self::clone_subtree_as(node, text, parent)
    }

    /// Deep clone a subtree whose root carries `text`, refreshing descendant tenants present on
    /// `node` and recapturing any child edge replaced or evicted since capture.
    fn clone_subtree_as(node: &NodeRef, text: NodeText, parent: Option<&NodeRef>) -> NodeRef {
        Self::clone_head(node, (text, node.tenant_last_access_time.clone()), parent).0
    }

    const CLONE_RECAPTURES: u8 = 4;

    /// Deep clone `node` with `head`, returning `(clone, pruned)` where `pruned` is true if any
    /// child was dropped.
    fn clone_head(node: &NodeRef, head: NodeHead, parent: Option<&NodeRef>) -> (NodeRef, bool) {
        #[cfg(test)]
        note_clone_enter(node);
        let new_node = Arc::new(Node {
            children: new_children_map(),
            text: head.0,
            tenant_last_access_time: head.1,
            parent: RwLock::new(parent.map(Arc::downgrade)),
            parent_ptr: AtomicUsize::new(parent.map_or(0, |p| Arc::as_ptr(p) as usize)),
            last_tenant: RwLock::new(node.last_tenant.read().clone()),
            path_hash: AtomicU64::new(0),
        });

        let (m, cp) = (&new_node.tenant_last_access_time, TenantKey::clone);
        let (n, ch, mut pruned) = (&node.tenant_last_access_time, &node.children, false);
        let f = |t: &_| m.contains_key(t) || n.get(t).map(|v| m.insert(cp(t), *v)).is_some();
        // Call only under the parent's `children` shard guard so no split lands between edge and map.
        let snap = |e: &NodeRef| {
            let t = e.text.clone();
            (Arc::clone(e), (t, e.tenant_last_access_time.clone()))
        };
        for (k, mut edge) in Vec::from_iter(ch.iter().map(|e| (*e.key(), Some(snap(&e))))) {
            // Bounded unlocked recaptures before pinning the replacement edge.
            let (mut t, mut r, mut pin) = (0..Self::CLONE_RECAPTURES, false, None);
            while let Some((kid, h)) = edge.take() {
                let (c, d) = Self::clone_head(&kid, h, Some(&new_node));
                let (ct, em) = (&c.tenant_last_access_time, !r && !d && c.is_empty());
                let mut b = Vec::from_iter(ct.iter().filter(|x| !f(x.key())).map(|x| cp(x.key())));
                if !b.is_empty() || em {
                    #[cfg(test)]
                    note_clone_revalidate(node, !b.is_empty());
                    // `node`, its shard, then the child, as a split orders the last two: blocks
                    // removals on `node` and child during revalidation and recapture.
                    let grab = || Some((node.text.write_guard(), ch.get(&k)?));
                    let Some((pg, e)) = pin.take().or_else(grab) else {
                        break;
                    };
                    let (cg, l) = (e.text.write_guard(), &e.tenant_last_access_time);
                    let eq = Arc::ptr_eq(&e, &kid);
                    b.retain(|x| !(eq && l.contains_key(x)));
                    l.iter().for_each(|x| _ = f(x.key()));
                    let go = (!b.is_empty() || em && !(eq && e.is_empty())) && t.next().is_some();
                    if go || !eq {
                        (edge, r) = (Some(snap(&e)), r || go);
                        pin = (drop(cg), (!go).then_some((pg, e))).1;
                        continue;
                    }
                    ct.retain(|t, _| !b.contains(t));
                }
                // A recaptured branch drops emptied nodes; once out of retries, it drops only
                // tenants also absent from the live source so live descendants stay intact.
                let ok = r && prune(&c, Some(&kid), "", &b) || !r && (!d || !c.is_empty());
                ok.then(|| new_node.children.insert(k, c));
            }
            pruned |= !new_node.children.contains_key(&k);
        }

        (new_node, pruned)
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
