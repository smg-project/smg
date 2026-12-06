//! Bounded shared external-tier (L3) prefix lane for [`ChainIndex`].
//!
//! External-tier blocks share the same run headers, content/engine hash arrays, and child tables
//! as per-worker `Device`/`Host` blocks (`Run::external`), with zero duplicate hash arrays and
//! zero interference with per-worker bitsets, partial tables, or block counts.
//!
//! Because distributed external KV stores frequently evict silently without notifying every engine
//! stream, `ExternalLane` bounds residency strictly by `capacity` via an O(1) intrusive
//! doubly-linked LRU queue keyed by canonical position-aware content prefix hashes
//! ([`SequenceHash`]), and cleans up `(worker, incarnation, SequenceHash)` engine aliases on every
//! eviction or invalidation.
//!
//! Lock order: `ExternalLane::state` -> `Run::meta` (child -> parent). Local `Device`/`Host`
//! worker paths and lock-free readers never lock `ExternalLane::state`.

use std::{collections::VecDeque, sync::atomic::AtomicBool};

use super::*;

/// Sentinel index for the ends of the intrusive LRU doubly-linked list.
const NONE_NODE: u32 = u32::MAX;
/// Maximum distinct `(worker, incarnation, seq_hash)` engine aliases retained per external block.
const MAX_ENGINE_ALIASES: usize = 8;

/// One engine's process-salted alias for a canonical external block.
#[derive(Clone, Copy, PartialEq, Eq)]
struct EngineAlias {
    worker: u32,
    incarnation: u64,
    seq_hash: SequenceHash,
}

/// One node in the intrusive LRU queue of externally held blocks.
struct ExternalNode {
    prefix_hash: SequenceHash,
    parent_prefix: Option<SequenceHash>,
    /// Root prefix hash of the tree containing this node (`prefix_hash` at root, inherited from
    /// parent otherwise). Enables O(1) disjoint-tree checks during LRU eviction without walking
    /// ancestors.
    root_prefix: SequenceHash,
    at: BlockRef,
    /// Prefix chain length from root (`1` at root, `parent.chain_len + 1` under a parent).
    /// Enables O(1) capacity checks on external alias hits without walking ancestors.
    chain_len: u32,
    prev: u32,
    next: u32,
    primary: Option<EngineAlias>,
    /// Additional engine aliases when multiple workers/incarnations store the same canonical
    /// prefix; empty in the single-engine common case, capped at `MAX_ENGINE_ALIASES - 1`.
    extra: Vec<EngineAlias>,
    live: bool,
}

/// Mutable state of the shared external lane, guarded by [`ExternalLane::state`].
///
/// Allocates zero heap bytes at rest (`Default` leaves all maps and vectors empty).
///
/// Invariant: `by_prefix ∪ ancestors` is always strictly prefix-closed up to `ROOT`, disjoint,
/// every entry in `ancestors` has a non-empty `children` set, and
/// `by_prefix.len() + ancestors.len() <= capacity` regardless of transient per-worker local
/// residency.
struct ExternalState {
    by_prefix: FxHashMap<SequenceHash, u32>,
    by_engine: FxHashMap<(u32, u64, SequenceHash), SequenceHash>,
    /// Direct parent -> direct child edges for all nodes in `by_prefix ∪ ancestors`, using
    /// `FxHashSet` for O(1) insertion and removal regardless of fan-out.
    children: FxHashMap<SequenceHash, FxHashSet<SequenceHash>>,
    /// Non-external ancestor prefixes retained solely to keep live external descendants reachable
    /// from `ROOT` (e.g. explicitly removed middle blocks or local-only/bridge prefixes): maps
    /// `prefix_hash -> (direct_parent_prefix, root_prefix)`.
    ancestors: FxHashMap<SequenceHash, (Option<SequenceHash>, SequenceHash)>,
    nodes: Vec<ExternalNode>,
    free_nodes: Vec<u32>,
    /// Oldest node (deterministic LRU eviction victim), or `NONE_NODE`.
    head: u32,
    /// Newest node (MRU), or `NONE_NODE`.
    tail: u32,
    #[cfg(test)]
    anc_walk_steps: usize,
}

impl Default for ExternalState {
    fn default() -> Self {
        Self {
            by_prefix: FxHashMap::default(),
            by_engine: FxHashMap::default(),
            children: FxHashMap::default(),
            ancestors: FxHashMap::default(),
            nodes: Vec::new(),
            free_nodes: Vec::new(),
            head: NONE_NODE,
            tail: NONE_NODE,
            #[cfg(test)]
            anc_walk_steps: 0,
        }
    }
}

impl ExternalState {
    fn attach_tail(&mut self, id: u32) {
        let old_tail = self.tail;
        let node = &mut self.nodes[id as usize];
        node.prev = old_tail;
        node.next = NONE_NODE;
        if old_tail == NONE_NODE {
            self.head = id;
        } else {
            self.nodes[old_tail as usize].next = id;
        }
        self.tail = id;
    }

    fn detach(&mut self, id: u32) {
        let prev = self.nodes[id as usize].prev;
        let next = self.nodes[id as usize].next;
        if prev == NONE_NODE {
            self.head = next;
        } else {
            self.nodes[prev as usize].next = next;
        }
        if next == NONE_NODE {
            self.tail = prev;
        } else {
            self.nodes[next as usize].prev = prev;
        }
        let node = &mut self.nodes[id as usize];
        node.prev = NONE_NODE;
        node.next = NONE_NODE;
    }

    fn move_to_tail(&mut self, id: u32) {
        if self.tail == id {
            return;
        }
        self.detach(id);
        self.attach_tail(id);
    }

    fn remove_alias_from_node(&mut self, id: u32, alias: EngineAlias) {
        let node = &mut self.nodes[id as usize];
        if node.primary == Some(alias) {
            node.primary = if node.extra.is_empty() {
                None
            } else {
                Some(node.extra.remove(0))
            };
        } else if let Some(pos) = node.extra.iter().position(|&existing| existing == alias) {
            node.extra.remove(pos);
        }
    }

    fn add_alias(&mut self, id: u32, prefix_hash: SequenceHash, alias: EngineAlias) {
        let key = (alias.worker, alias.incarnation, alias.seq_hash);
        if let Some(&old_prefix) = self.by_engine.get(&key) {
            if old_prefix == prefix_hash {
                let node = &self.nodes[id as usize];
                if node.primary == Some(alias) || node.extra.contains(&alias) {
                    return;
                }
            } else if let Some(&old_id) = self.by_prefix.get(&old_prefix) {
                self.remove_alias_from_node(old_id, alias);
            }
        }
        let evicted = {
            let node = &mut self.nodes[id as usize];
            if node.primary == Some(alias) || node.extra.contains(&alias) {
                None
            } else if node.primary.is_none() {
                node.primary = Some(alias);
                None
            } else if node.extra.len() < MAX_ENGINE_ALIASES - 1 {
                node.extra.push(alias);
                None
            } else {
                let oldest = node.primary.replace(node.extra.remove(0));
                node.extra.push(alias);
                oldest
            }
        };
        if let Some(ev) = evicted {
            let ev_key = (ev.worker, ev.incarnation, ev.seq_hash);
            if self.by_engine.get(&ev_key) == Some(&prefix_hash) {
                self.by_engine.remove(&ev_key);
            }
        }
        self.by_engine.insert(key, prefix_hash);
    }

    #[inline]
    fn budget_used(&self) -> usize {
        self.by_prefix.len().saturating_add(self.ancestors.len())
    }

    fn insert_ancestor(
        &mut self,
        prefix_hash: SequenceHash,
        parent_prefix: Option<SequenceHash>,
        root_prefix: SequenceHash,
    ) {
        if let Some(parent) = parent_prefix {
            self.children.entry(parent).or_default().insert(prefix_hash);
        }
        self.ancestors
            .insert(prefix_hash, (parent_prefix, root_prefix));
    }

    /// Detach `child` from `parent`'s child set and prune any non-external ancestors that become
    /// childless as a result, stopping at `dont_prune` (if provided) so an ancestor pinned by an
    /// in-flight store is not dropped while replacing its previous child.
    fn unlink_from_parent_and_prune(
        &mut self,
        mut child: SequenceHash,
        mut parent: Option<SequenceHash>,
        dont_prune: Option<SequenceHash>,
    ) {
        while let Some(p) = parent {
            if let Some(siblings) = self.children.get_mut(&p) {
                siblings.remove(&child);
                if !siblings.is_empty() {
                    break;
                }
                self.children.remove(&p);
            }
            if dont_prune == Some(p) {
                break;
            }
            let Some((gp, _)) = self.ancestors.remove(&p) else {
                break;
            };
            child = p;
            parent = gp;
        }
    }

    fn prune_if_empty_ancestor(&mut self, prefix_hash: SequenceHash) {
        if self.children.contains_key(&prefix_hash) {
            return;
        }
        if let Some((parent, _)) = self.ancestors.remove(&prefix_hash) {
            self.unlink_from_parent_and_prune(prefix_hash, parent, None);
        }
    }

    fn alloc_node(
        &mut self,
        prefix_hash: SequenceHash,
        parent_prefix: Option<SequenceHash>,
        root_prefix: SequenceHash,
        at: BlockRef,
        chain_len: u32,
    ) -> u32 {
        self.ancestors.remove(&prefix_hash);
        if let Some(parent) = parent_prefix {
            self.children.entry(parent).or_default().insert(prefix_hash);
        }
        if let Some(id) = self.free_nodes.pop() {
            let node = &mut self.nodes[id as usize];
            debug_assert!(!node.live);
            node.prefix_hash = prefix_hash;
            node.parent_prefix = parent_prefix;
            node.root_prefix = root_prefix;
            node.at = at;
            node.chain_len = chain_len;
            node.prev = NONE_NODE;
            node.next = NONE_NODE;
            node.primary = None;
            node.extra.clear();
            node.live = true;
            id
        } else {
            let id = self.nodes.len() as u32;
            self.nodes.push(ExternalNode {
                prefix_hash,
                parent_prefix,
                root_prefix,
                at,
                chain_len,
                prev: NONE_NODE,
                next: NONE_NODE,
                primary: None,
                extra: Vec::new(),
                live: true,
            });
            id
        }
    }

    /// Detach `id` from LRU, `by_prefix`, and `by_engine` without altering `children` or
    /// `ancestors`; the caller decides whether to retain an ancestor or prune upward.
    fn remove_node_raw(
        &mut self,
        id: u32,
    ) -> (SequenceHash, Option<SequenceHash>, SequenceHash, BlockRef) {
        self.detach(id);
        let (prefix_hash, parent_prefix, root_prefix, at, primary) = {
            let node = &mut self.nodes[id as usize];
            debug_assert!(node.live);
            node.live = false;
            (
                node.prefix_hash,
                node.parent_prefix,
                node.root_prefix,
                node.at,
                node.primary.take(),
            )
        };
        self.by_prefix.remove(&prefix_hash);
        if let Some(alias) = primary {
            let key = (alias.worker, alias.incarnation, alias.seq_hash);
            if self.by_engine.get(&key) == Some(&prefix_hash) {
                self.by_engine.remove(&key);
            }
        }
        while let Some(alias) = self.nodes[id as usize].extra.pop() {
            let key = (alias.worker, alias.incarnation, alias.seq_hash);
            if self.by_engine.get(&key) == Some(&prefix_hash) {
                self.by_engine.remove(&key);
            }
        }
        self.free_nodes.push(id);
        (prefix_hash, parent_prefix, root_prefix, at)
    }

    /// Evict `id` from `self` and unconditionally cascade-evict its external descendants (both
    /// live entries and retained non-external ancestors) in `self.children`, then prune any
    /// childless ancestors above `id` (stopping at `dont_prune` if specified). Runs still held by
    /// a local worker remain alive in the slab via `unlink_locked`'s `!self.has_holders(run_id)`.
    fn evict_node(
        &mut self,
        id: u32,
        evicted_entries: &mut Vec<(SequenceHash, BlockRef)>,
        evicted_prefixes: &mut FxHashSet<SequenceHash>,
        dont_prune: Option<SequenceHash>,
    ) {
        let (root_prefix, root_parent, _, root_at) = self.remove_node_raw(id);
        evicted_entries.push((root_prefix, root_at));
        evicted_prefixes.insert(root_prefix);
        let mut queue = VecDeque::new();
        if let Some(direct) = self.children.remove(&root_prefix) {
            queue.extend(direct);
        }
        while let Some(child_prefix) = queue.pop_front() {
            if let Some(&child_id) = self.by_prefix.get(&child_prefix) {
                let (_, _, _, child_at) = self.remove_node_raw(child_id);
                evicted_entries.push((child_prefix, child_at));
                evicted_prefixes.insert(child_prefix);
            } else if self.ancestors.remove(&child_prefix).is_some() {
                evicted_prefixes.insert(child_prefix);
            }
            if let Some(grand) = self.children.remove(&child_prefix) {
                queue.extend(grand);
            }
        }
        self.unlink_from_parent_and_prune(root_prefix, root_parent, dont_prune);
    }

    fn reset(&mut self) {
        self.by_prefix.clear();
        self.by_engine.clear();
        self.children.clear();
        self.ancestors.clear();
        self.nodes.clear();
        self.free_nodes.clear();
        self.head = NONE_NODE;
        self.tail = NONE_NODE;
    }

    #[cfg(debug_assertions)]
    fn debug_assert_invariants(&self, cap: usize) {
        debug_assert!(
            self.budget_used() <= cap,
            "external budget {} exceeded cap {cap}",
            self.budget_used()
        );
        for (prefix, &node_id) in &self.by_prefix {
            let node = &self.nodes[node_id as usize];
            debug_assert!(!self.ancestors.contains_key(prefix));
            if let Some(parent) = node.parent_prefix {
                if let Some(&parent_id) = self.by_prefix.get(&parent) {
                    let parent_node = &self.nodes[parent_id as usize];
                    debug_assert_eq!(
                        node.root_prefix, parent_node.root_prefix,
                        "live node root_prefix diverged from live parent"
                    );
                    debug_assert_eq!(
                        node.chain_len,
                        parent_node.chain_len + 1,
                        "live node chain_len diverged from live parent"
                    );
                } else if let Some(&(_, anc_root)) = self.ancestors.get(&parent) {
                    debug_assert_eq!(
                        node.root_prefix, anc_root,
                        "live node root_prefix diverged from ancestor parent"
                    );
                } else {
                    debug_assert!(false, "live node parent missing from by_prefix ∪ ancestors");
                }
                debug_assert!(
                    self.children
                        .get(&parent)
                        .is_some_and(|c| c.contains(prefix)),
                    "live node missing from parent children set"
                );
            } else {
                debug_assert_eq!(node.root_prefix, *prefix, "root node root_prefix mismatch");
                debug_assert_eq!(node.chain_len, 1, "root node chain_len must be 1");
            }
        }
        for (ancestor, &(parent, anc_root)) in &self.ancestors {
            debug_assert!(!self.by_prefix.contains_key(ancestor));
            debug_assert!(
                self.children.get(ancestor).is_some_and(|c| !c.is_empty()),
                "ancestor has empty children set"
            );
            if let Some(p) = parent {
                if let Some(&pid) = self.by_prefix.get(&p) {
                    debug_assert_eq!(anc_root, self.nodes[pid as usize].root_prefix);
                } else if let Some(&(_, p_root)) = self.ancestors.get(&p) {
                    debug_assert_eq!(anc_root, p_root);
                } else {
                    debug_assert!(false, "ancestor parent missing from by_prefix ∪ ancestors");
                }
                debug_assert!(
                    self.children.get(&p).is_some_and(|c| c.contains(ancestor)),
                    "ancestor missing from parent children set"
                );
            } else {
                debug_assert_eq!(anc_root, *ancestor, "root ancestor root_prefix mismatch");
            }
        }
    }
}

/// Shared external-tier lane owned by a [`ChainIndex`].
pub(super) struct ExternalLane {
    /// Set once on first enablement (`capacity > 0` or cross-shard enablement) and never cleared.
    /// Lives on its own cache line so worker hot paths read a clean shared line with zero RMWs
    /// when the external lane is disabled.
    ever_enabled: CachePadded<AtomicBool>,
    capacity: AtomicUsize,
    live_blocks: AtomicUsize,
    evictions: AtomicUsize,
    invalidations: AtomicUsize,
    engine_conflicts: AtomicUsize,
    cap_refusals: AtomicUsize,
    splits_by_hole: AtomicUsize,
    /// Transition counter: odd while an external write or clear is in flight, even when idle.
    /// Monotonically increases so `is_empty()` can detect both concurrent stores and concurrent
    /// clears without taking any lock.
    epoch: AtomicU64,
    /// `true` while `clear_external_locked(full_scan = true)` is sweeping the slab, preventing
    /// concurrent worker splits from copying a stale nonzero external cutoff into a recycled run.
    pub(super) clearing: AtomicBool,
    /// Number of worker `split_locked` calls currently splitting an externally covered run.
    /// `clear_external_locked(full_scan = true)` drains this to zero after setting `clearing`
    /// so no in-flight split can publish a nonzero `suffix_ext` behind the sweep cursor.
    active_splits: AtomicUsize,
    state: Mutex<ExternalState>,
}

pub(super) struct SplitGuard<'a>(&'a AtomicUsize);

impl Drop for SplitGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

struct EpochGuard<'a>(&'a AtomicU64);

impl<'a> EpochGuard<'a> {
    fn enter(epoch: &'a AtomicU64) -> Self {
        epoch.fetch_add(1, Ordering::AcqRel);
        Self(epoch)
    }
}

impl Drop for EpochGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

struct ClearingGuard<'a>(&'a AtomicBool);

impl<'a> ClearingGuard<'a> {
    fn enter(clearing: &'a AtomicBool) -> Self {
        clearing.store(true, Ordering::SeqCst);
        Self(clearing)
    }
}

impl Drop for ClearingGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Resolved parent block coordinate and optional expected run generation for an external store.
#[derive(Clone, Copy)]
struct ExternalOrigin {
    at: BlockRef,
    generation: Option<u32>,
}

impl ExternalLane {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            ever_enabled: CachePadded::new(AtomicBool::new(capacity > 0)),
            capacity: AtomicUsize::new(capacity),
            live_blocks: AtomicUsize::new(0),
            evictions: AtomicUsize::new(0),
            invalidations: AtomicUsize::new(0),
            engine_conflicts: AtomicUsize::new(0),
            cap_refusals: AtomicUsize::new(0),
            splits_by_hole: AtomicUsize::new(0),
            epoch: AtomicU64::new(0),
            clearing: AtomicBool::new(false),
            active_splits: AtomicUsize::new(0),
            state: Mutex::new(ExternalState::default()),
        }
    }

    #[inline]
    pub(super) fn is_ever_enabled(&self) -> bool {
        self.ever_enabled.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn mark_enabled(&self) {
        self.ever_enabled.store(true, Ordering::SeqCst);
    }

    #[inline]
    pub(super) fn enter_split(&self) -> SplitGuard<'_> {
        self.active_splits.fetch_add(1, Ordering::SeqCst);
        SplitGuard(&self.active_splits)
    }

    #[inline]
    pub(super) fn capacity(&self) -> usize {
        self.capacity.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn live_blocks(&self) -> usize {
        self.live_blocks.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn is_clearing(&self) -> bool {
        // SeqCst load pairs with `ClearingGuard::enter`'s SeqCst store and `enter_split`'s SeqCst
        // RMW to form a Dekker store-load barrier on weak architectures (e.g. ARMv8).
        self.clearing.load(Ordering::SeqCst)
    }

    #[inline]
    pub(super) fn evictions(&self) -> usize {
        self.evictions.load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn invalidations(&self) -> usize {
        self.invalidations.load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn engine_conflicts(&self) -> usize {
        self.engine_conflicts.load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn cap_refusals(&self) -> usize {
        self.cap_refusals.load(Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn splits_by_hole(&self) -> usize {
        self.splits_by_hole.load(Ordering::Relaxed)
    }

    pub(super) fn debug_counts(&self) -> (usize, usize, usize) {
        let state = self.state.lock();
        (
            state.by_prefix.len(),
            state.nodes.len(),
            state.by_engine.len(),
        )
    }

    pub(super) fn debug_ancestor_count(&self) -> usize {
        self.state.lock().ancestors.len()
    }
}

impl ChainIndex {
    /// Default maximum distinct blocks retained in the shared external-tier lane when enabled.
    pub const DEFAULT_EXTERNAL_CAPACITY: usize = 262_144;

    /// Configure the shared external-tier capacity bound. Setting `0` empties the shared external
    /// lane without disturbing per-worker holdings; lowering below the live count evicts oldest
    /// blocks deterministically from the LRU head.
    pub fn set_external_capacity(&self, capacity: usize) {
        if capacity > 0 {
            self.ensure_worker_incarnations();
            self.external.mark_enabled();
        }
        let mut state = self.external.state.lock();
        self.external.capacity.store(capacity, Ordering::Release);
        let epoch_guard = EpochGuard::enter(&self.external.epoch);
        if capacity == 0 {
            self.clear_external_locked(&mut state, &epoch_guard, false);
            return;
        }
        let mut evicted_entries = Vec::new();
        let mut evicted_prefixes = FxHashSet::default();
        while state.budget_used() > capacity {
            let head = state.head;
            if head == NONE_NODE {
                break;
            }
            state.evict_node(head, &mut evicted_entries, &mut evicted_prefixes, None);
        }
        let evicted_refs: Vec<BlockRef> = evicted_entries.into_iter().map(|(_, at)| at).collect();
        if !evicted_refs.is_empty() {
            self.external
                .evictions
                .fetch_add(evicted_refs.len(), Ordering::Relaxed);
            if self.remove_external_from_runs(evicted_refs) {
                self.clear_external_locked(&mut state, &epoch_guard, true);
                return;
            }
        }
        #[cfg(debug_assertions)]
        state.debug_assert_invariants(capacity);
        self.external
            .live_blocks
            .store(state.by_prefix.len(), Ordering::Release);
    }

    /// Maximum distinct blocks retained in the shared external-tier lane (`0` = disabled).
    #[inline]
    pub fn external_capacity(&self) -> usize {
        self.external.capacity()
    }

    /// Number of distinct blocks currently held in the shared external-tier lane.
    #[inline]
    pub fn external_block_count(&self) -> usize {
        self.external.live_blocks()
    }

    /// Whether the shared external-tier lane currently holds at least one block.
    #[inline]
    pub fn has_external_blocks(&self) -> bool {
        self.external.live_blocks() > 0
    }

    /// Diagnostic counts `(by_prefix, nodes, by_engine)` of the external lane's internal state.
    #[doc(hidden)]
    pub fn debug_external_state_counts(&self) -> (usize, usize, usize) {
        self.external.debug_counts()
    }

    /// Diagnostic count of retained non-external ancestor prefixes (`ancestors.len()`).
    #[doc(hidden)]
    pub fn debug_external_ancestor_count(&self) -> usize {
        self.external.debug_ancestor_count()
    }

    /// Store `blocks` in the shared external lane after `parent` (`None` = root).
    ///
    /// Resolves `parent` first in `worker`'s external alias map (at its current incarnation),
    /// then in `local_map` (supporting decode KV offload of tail blocks whose prompt prefix
    /// was indexed on the worker's local Device/Host lane). Entries read from `local_map` must
    /// carry the run generation recorded by [`Self::apply_stored`]; generation-free entries
    /// (such as manual [`ChainBlockMap::insert`] entries) are rejected with
    /// [`ApplyError::ParentBlockNotFound`] so reused slab slots cannot alias. Returns the number
    /// of blocks placed.
    pub fn apply_external_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        local_map: Option<&ChainBlockMap>,
    ) -> Result<usize, ApplyError> {
        let incarnation = self.worker_incarnation(worker);
        self.apply_external_stored_with_incarnation(
            worker,
            worker,
            incarnation,
            blocks,
            parent,
            local_map,
            None,
            None,
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) fn apply_external_stored_with_incarnation(
        &self,
        worker: u32,
        local_worker: u32,
        incarnation: u64,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        local_map: Option<&ChainBlockMap>,
        fallback_parent_prefix: Option<SequenceHash>,
        fallback_parent_chain: Option<&[u64]>,
    ) -> Result<usize, ApplyError> {
        if blocks.is_empty() || self.external.capacity() == 0 {
            return Ok(0);
        }
        let mut state = self.external.state.lock();
        let cap = self.external.capacity.load(Ordering::Acquire);
        if cap == 0 {
            return Ok(0);
        }

        // Advance epoch to odd before linking any run under ROOT; the guard advances to even after
        // `live_blocks` is updated (or on any early return).
        let epoch_guard = EpochGuard::enter(&self.external.epoch);

        // Resolve parent location, canonical prefix hash, root prefix, and ancestor depth
        // (`base_chain_len`).
        let mut materialized_bridge: Option<ExternalOrigin> = None;
        // Ancestors along a local-map or materialized-bridge parent chain:
        // `(prefix_hash, parent_prefix)`.
        let mut ancestor_chain: Vec<(SequenceHash, Option<SequenceHash>)> = Vec::new();
        let (origin, parent_prefix, parent_root, base_chain_len) = match parent {
            None => (None, None, None, 0usize),
            Some(parent_hash) => {
                let engine_key = (worker, incarnation, parent_hash);
                if let Some(&prefix_hash) = state.by_engine.get(&engine_key) {
                    if let Some(&node_id) = state.by_prefix.get(&prefix_hash) {
                        let stored_at = state.nodes[node_id as usize].at;
                        let chain_len = state.nodes[node_id as usize].chain_len as usize;
                        let root_prefix = state.nodes[node_id as usize].root_prefix;
                        match self.resolve(stored_at) {
                            Some((resolved, generation)) => {
                                state.nodes[node_id as usize].at = resolved;
                                (
                                    Some(ExternalOrigin {
                                        at: resolved,
                                        generation: Some(generation),
                                    }),
                                    Some(prefix_hash),
                                    Some(root_prefix),
                                    chain_len,
                                )
                            }
                            None => return Err(ApplyError::ParentBlockNotFound),
                        }
                    } else {
                        return Err(ApplyError::ParentBlockNotFound);
                    }
                } else if let Some((at, expected_gen)) =
                    local_map.and_then(|map| map.get_with_generation(parent_hash))
                {
                    let Some(((resolved, generation), prefix_hash, chain)) =
                        self.local_parent_origin(local_worker, at, expected_gen)
                    else {
                        return Err(ApplyError::ParentBlockNotFound);
                    };
                    if chain.len() >= cap {
                        self.external
                            .evictions
                            .fetch_add(blocks.len(), Ordering::Relaxed);
                        return Ok(0);
                    }
                    ancestor_chain.reserve(chain.len());
                    let mut prev: Option<SequenceHash> = None;
                    for &content in &chain {
                        let next = match prev {
                            None => SequenceHash(content),
                            Some(p) => chain_prefix_hash(p, ContentHash(content)),
                        };
                        ancestor_chain.push((next, prev));
                        prev = Some(next);
                    }
                    let root_prefix = ancestor_chain.first().map(|&(p, _)| p);
                    (
                        Some(ExternalOrigin {
                            at: resolved,
                            generation: Some(generation),
                        }),
                        Some(prefix_hash),
                        root_prefix,
                        chain.len(),
                    )
                } else if let Some(prefix_hash) = fallback_parent_prefix {
                    if let Some(&node_id) = state.by_prefix.get(&prefix_hash) {
                        let stored_at = state.nodes[node_id as usize].at;
                        let chain_len = state.nodes[node_id as usize].chain_len as usize;
                        let root_prefix = state.nodes[node_id as usize].root_prefix;
                        match self.resolve(stored_at) {
                            Some((resolved, generation)) => {
                                state.nodes[node_id as usize].at = resolved;
                                (
                                    Some(ExternalOrigin {
                                        at: resolved,
                                        generation: Some(generation),
                                    }),
                                    Some(prefix_hash),
                                    Some(root_prefix),
                                    chain_len,
                                )
                            }
                            None => return Err(ApplyError::ParentBlockNotFound),
                        }
                    } else if let Some(chain) = fallback_parent_chain.filter(|c| !c.is_empty()) {
                        // All `chain.len()` prefix ancestors plus at least one child block must
                        // fit within `cap`; bail before materializing any bridge blocks if not.
                        if chain.len() >= cap {
                            self.external
                                .evictions
                                .fetch_add(blocks.len(), Ordering::Relaxed);
                            return Ok(0);
                        }
                        let (bridge, created_blocks) =
                            match self.materialize_external_parent_chain(chain) {
                                Ok(res) => res,
                                Err(err) => {
                                    if matches!(err, ApplyError::ArenaCapReached { .. }) {
                                        self.external.cap_refusals.fetch_add(1, Ordering::Relaxed);
                                    }
                                    return Err(err);
                                }
                            };
                        ancestor_chain.reserve(chain.len());
                        let mut prev: Option<SequenceHash> = None;
                        for &content in chain {
                            let next = match prev {
                                None => SequenceHash(content),
                                Some(p) => chain_prefix_hash(p, ContentHash(content)),
                            };
                            ancestor_chain.push((next, prev));
                            prev = Some(next);
                        }
                        let root_prefix = ancestor_chain.first().map(|&(p, _)| p);
                        if created_blocks > 0 {
                            materialized_bridge = Some(bridge);
                        }
                        (Some(bridge), Some(prefix_hash), root_prefix, chain.len())
                    } else {
                        return Err(ApplyError::ParentBlockNotFound);
                    }
                } else {
                    return Err(ApplyError::ParentBlockNotFound);
                }
            }
        };

        // Never place more blocks in one call than the remaining prefix-tree capacity
        // (`cap - base_chain_len`) can retain: tail blocks past the budget would be immediately
        // evicted anyway, so capping avoids allocating dead tail words in the arena.
        let batch_budget = cap.saturating_sub(base_chain_len);
        if batch_budget == 0 {
            if let Some(bridge) = materialized_bridge {
                self.cleanup_empty_bridge(bridge);
            }
            self.external
                .evictions
                .fetch_add(blocks.len(), Ordering::Relaxed);
            return Ok(0);
        }
        let to_store = &blocks[..blocks.len().min(batch_budget)];
        let mut overflow_evictions = blocks.len() - to_store.len();

        enum TerminalWalk {
            Done,
            NoParent,
            AtCap,
        }

        let mut all_pending: Vec<Placed> = Vec::new();
        let outcome = loop {
            let mut pending: Vec<Placed> = Vec::new();
            let step = self.external_store_walk_once(to_store, origin, &mut pending);
            all_pending.extend(pending);
            match step {
                Walk::Restart => continue,
                Walk::Done => break TerminalWalk::Done,
                Walk::NoParent => break TerminalWalk::NoParent,
                Walk::AtCap(_) => break TerminalWalk::AtCap,
            }
        };

        let conflict_count: usize = all_pending.iter().map(|p| p.conflicts).sum();
        if conflict_count > 0 {
            self.external
                .engine_conflicts
                .fetch_add(conflict_count, Ordering::Relaxed);
        }
        if matches!(outcome, TerminalWalk::AtCap) {
            self.external.cap_refusals.fetch_add(1, Ordering::Relaxed);
        }

        let placed = all_pending
            .iter()
            .map(|p| p.start + p.count)
            .max()
            .unwrap_or(0);

        if placed == 0 {
            if let Some(bridge) = materialized_bridge {
                self.cleanup_empty_bridge(bridge);
            }
        }

        let mut retained_placed = 0usize;
        if placed > 0 {
            let mut placed_refs: Vec<Option<BlockRef>> = vec![None; placed];
            for p in &all_pending {
                let end = (p.start + p.count).min(placed);
                for (i, slot) in placed_refs[p.start..end].iter_mut().enumerate() {
                    *slot = Some(BlockRef {
                        run: p.run,
                        offset: p.offset + i as u32,
                    });
                }
            }

            // Compute canonical position-aware prefix hashes and direct parent prefix hashes for
            // `to_store[..placed]`.
            let mut entries: Vec<(SequenceHash, Option<SequenceHash>, BlockRef, SequenceHash)> =
                Vec::with_capacity(placed);
            let mut cur_prefix = parent_prefix;
            for (i, stored) in to_store[..placed].iter().enumerate() {
                let prev_prefix = cur_prefix;
                let next_prefix = match prev_prefix {
                    None => SequenceHash(stored.content_hash.0),
                    Some(prev) => chain_prefix_hash(prev, stored.content_hash),
                };
                cur_prefix = Some(next_prefix);
                if let Some(at) = placed_refs[i] {
                    entries.push((next_prefix, prev_prefix, at, stored.seq_hash));
                }
            }

            let max_retain = cap.saturating_sub(base_chain_len);
            let retain_len = entries.len().min(max_retain);
            let (retained_entries, excess_entries) = entries.split_at(retain_len);

            let mut evicted_entries: Vec<(SequenceHash, BlockRef)> = Vec::new();
            let mut evicted_prefixes: FxHashSet<SequenceHash> = FxHashSet::default();
            let mut dropped_from_batch: Vec<(SequenceHash, BlockRef)> = Vec::new();

            for &(prefix_hash, _, at, _) in excess_entries {
                if state.by_prefix.contains_key(&prefix_hash) {
                    overflow_evictions += 1;
                } else {
                    evicted_entries.push((prefix_hash, at));
                }
            }

            if retain_len > 0 {
                let batch_root = parent_root.unwrap_or(retained_entries[0].0);

                // Pass 1: touch already-present `ancestor_chain` (empty on alias hits) and
                // already-present `retained_entries` to `tail`, then register any missing
                // `ancestor_chain` entries so `by_prefix ∪ ancestors` stays prefix-closed up to
                // `ROOT`. Zero ancestry walks on alias hits below capacity or while evicting
                // disjoint root trees.
                for &(bp, _) in &ancestor_chain {
                    if let Some(&node_id) = state.by_prefix.get(&bp) {
                        state.move_to_tail(node_id);
                    }
                }
                for &(prefix_hash, _, _, _) in retained_entries {
                    if let Some(&node_id) = state.by_prefix.get(&prefix_hash) {
                        state.move_to_tail(node_id);
                    }
                }
                for &(bp, bp_parent) in &ancestor_chain {
                    if !state.by_prefix.contains_key(&bp) && !state.ancestors.contains_key(&bp) {
                        state.insert_ancestor(bp, bp_parent, batch_root);
                    }
                }
                let pin = ancestor_chain.last().map(|&(bp, _)| bp);
                let mut protected: Option<FxHashSet<SequenceHash>> = None;

                // Pass 2: insert/touch `retained_entries` in reverse order (`B_{k-1} ..= B_0`) so
                // chain heads sit closest to `tail` (MRU) and leaf tails sit closer to `head`.
                for (idx, &(prefix_hash, entry_parent, at, seq_hash)) in
                    retained_entries.iter().enumerate().rev()
                {
                    let alias = EngineAlias {
                        worker,
                        incarnation,
                        seq_hash,
                    };
                    if let Some(&node_id) = state.by_prefix.get(&prefix_hash) {
                        state.nodes[node_id as usize].at = at;
                        state.add_alias(node_id, prefix_hash, alias);
                        state.move_to_tail(node_id);
                    } else {
                        while {
                            let net_needed =
                                usize::from(!state.ancestors.contains_key(&prefix_hash));
                            state.budget_used().saturating_add(net_needed) > cap
                        } {
                            let mut head = state.head;
                            if head == NONE_NODE {
                                break;
                            }
                            if state.nodes[head as usize].root_prefix == batch_root {
                                let prot = protected.get_or_insert_with(|| {
                                    let mut set = FxHashSet::with_capacity_and_hasher(
                                        base_chain_len.saturating_add(retain_len),
                                        Default::default(),
                                    );
                                    let mut anc_path: Vec<SequenceHash> =
                                        Vec::with_capacity(base_chain_len);
                                    let mut cur = parent_prefix;
                                    while let Some(p) = cur {
                                        #[cfg(test)]
                                        {
                                            state.anc_walk_steps += 1;
                                        }
                                        anc_path.push(p);
                                        if let Some(&node_id) = state.by_prefix.get(&p) {
                                            cur = state.nodes[node_id as usize].parent_prefix;
                                        } else if let Some(&(anc_parent, _)) =
                                            state.ancestors.get(&p)
                                        {
                                            cur = anc_parent;
                                        } else {
                                            break;
                                        }
                                    }
                                    for &p in anc_path.iter().rev() {
                                        set.insert(p);
                                        if let Some(&node_id) = state.by_prefix.get(&p) {
                                            state.move_to_tail(node_id);
                                        }
                                    }
                                    for &(pfx, _, _, _) in retained_entries.iter().rev() {
                                        set.insert(pfx);
                                        if let Some(&node_id) = state.by_prefix.get(&pfx) {
                                            state.move_to_tail(node_id);
                                        }
                                    }
                                    set
                                });
                                head = state.head;
                                if head == NONE_NODE
                                    || prot.contains(&state.nodes[head as usize].prefix_hash)
                                {
                                    break;
                                }
                            }
                            state.evict_node(
                                head,
                                &mut evicted_entries,
                                &mut evicted_prefixes,
                                pin,
                            );
                        }
                        let net_needed = usize::from(!state.ancestors.contains_key(&prefix_hash));
                        if parent_prefix.is_some_and(|p| evicted_prefixes.contains(&p))
                            || state.budget_used().saturating_add(net_needed) > cap
                        {
                            dropped_from_batch.push((prefix_hash, at));
                            continue;
                        }
                        let chain_len = (base_chain_len + idx + 1) as u32;
                        let node_id =
                            state.alloc_node(prefix_hash, entry_parent, batch_root, at, chain_len);
                        state.by_prefix.insert(prefix_hash, node_id);
                        state.add_alias(node_id, prefix_hash, alias);
                        state.attach_tail(node_id);
                    }
                }

                if let Some(p) = parent_prefix.filter(|p| evicted_prefixes.contains(p)) {
                    for &(prefix_hash, _, _, _) in retained_entries {
                        if let Some(&node_id) = state.by_prefix.get(&prefix_hash) {
                            let (pfx, pfx_parent, _, at) = state.remove_node_raw(node_id);
                            state.unlink_from_parent_and_prune(pfx, pfx_parent, None);
                            evicted_entries.push((pfx, at));
                        }
                    }
                    state.children.remove(&p);
                    evicted_entries.extend(dropped_from_batch);
                } else if !dropped_from_batch.is_empty() {
                    evicted_entries.extend(dropped_from_batch);
                }

                if let Some(last_bp) = pin {
                    state.prune_if_empty_ancestor(last_bp);
                }
            }

            retained_placed = retained_entries
                .iter()
                .filter(|(p, _, _, _)| state.by_prefix.contains_key(p))
                .count();

            // Never clear `run.external` for any block currently retained in `state.by_prefix`.
            let evicted_refs: Vec<BlockRef> = evicted_entries
                .into_iter()
                .filter(|(prefix_hash, _)| !state.by_prefix.contains_key(prefix_hash))
                .map(|(_, at)| at)
                .collect();

            if !evicted_refs.is_empty() {
                self.external
                    .evictions
                    .fetch_add(evicted_refs.len(), Ordering::Relaxed);
                if self.remove_external_from_runs(evicted_refs) {
                    self.clear_external_locked(&mut state, &epoch_guard, true);
                    if matches!(outcome, TerminalWalk::AtCap) {
                        return Err(ApplyError::ArenaCapReached { placed: 0 });
                    }
                    return Ok(0);
                }
            }

            if retained_placed == 0 {
                if let Some(bridge) = materialized_bridge {
                    self.cleanup_empty_bridge(bridge);
                }
            }

            #[cfg(debug_assertions)]
            state.debug_assert_invariants(cap);

            self.external
                .live_blocks
                .store(state.by_prefix.len(), Ordering::Release);
        }

        match outcome {
            TerminalWalk::Done => {
                if overflow_evictions > 0 {
                    self.external
                        .evictions
                        .fetch_add(overflow_evictions, Ordering::Relaxed);
                }
                Ok(retained_placed)
            }
            TerminalWalk::NoParent => Err(ApplyError::ParentBlockNotFound),
            TerminalWalk::AtCap => Err(ApplyError::ArenaCapReached {
                placed: retained_placed,
            }),
        }
    }

    /// Forget `hashes` (named by `worker`'s engine hashes at its current incarnation)
    /// from the shared external lane. Unknown hashes are ignored.
    pub fn apply_external_removed(&self, worker: u32, hashes: &[SequenceHash]) {
        let incarnation = self.worker_incarnation(worker);
        self.apply_external_removed_with_incarnation(worker, incarnation, hashes);
    }

    pub(crate) fn apply_external_removed_with_incarnation(
        &self,
        worker: u32,
        incarnation: u64,
        hashes: &[SequenceHash],
    ) {
        if hashes.is_empty() || !self.has_external_blocks() {
            return;
        }
        let mut state = self.external.state.lock();
        let cap = self.external.capacity.load(Ordering::Acquire);
        let epoch_guard = EpochGuard::enter(&self.external.epoch);
        let mut refs: Vec<BlockRef> = Vec::new();
        for &hash in hashes {
            let key = (worker, incarnation, hash);
            let Some(&prefix_hash) = state.by_engine.get(&key) else {
                continue;
            };
            if let Some(&node_id) = state.by_prefix.get(&prefix_hash) {
                let (removed_prefix, parent, root_prefix, at) = state.remove_node_raw(node_id);
                if state.children.contains_key(&removed_prefix) {
                    // Net budget delta is `0` (`-1` live + `1` ancestor), so removals never exceed
                    // `cap`.
                    state.insert_ancestor(removed_prefix, parent, root_prefix);
                } else {
                    state.unlink_from_parent_and_prune(removed_prefix, parent, None);
                }
                refs.push(at);
            }
        }
        if refs.is_empty() {
            return;
        }
        if self.remove_external_from_runs(refs) {
            self.clear_external_locked(&mut state, &epoch_guard, true);
            return;
        }
        #[cfg(debug_assertions)]
        if cap > 0 {
            state.debug_assert_invariants(cap);
        }
        self.external
            .live_blocks
            .store(state.by_prefix.len(), Ordering::Release);
    }

    /// Forget shared external residency along the content-hash prefix `content_hashes`
    /// starting at block index `from_block` (`0` clears the whole matched chain).
    /// Returns the number of external blocks invalidated.
    pub fn invalidate_external_from<T>(
        &self,
        content_hashes: &[T],
        hash_of: impl Fn(&T) -> u64,
        from_block: usize,
    ) -> usize {
        if from_block >= content_hashes.len() || !self.has_external_blocks() {
            return 0;
        }
        // Compute prefix keys before acquiring `self.external.state` so caller-supplied `hash_of`
        // closures cannot deadlock by re-entering the index.
        let mut prefixes: Vec<SequenceHash> = Vec::with_capacity(content_hashes.len());
        let mut prefix: Option<SequenceHash> = None;
        for item in content_hashes {
            let content = ContentHash(hash_of(item));
            let next_prefix = match prefix {
                None => SequenceHash(content.0),
                Some(prev) => chain_prefix_hash(prev, content),
            };
            prefix = Some(next_prefix);
            prefixes.push(next_prefix);
        }
        let mut state = self.external.state.lock();
        let cap = self.external.capacity.load(Ordering::Acquire);
        let epoch_guard = EpochGuard::enter(&self.external.epoch);
        let mut refs: Vec<BlockRef> = Vec::new();
        for &next_prefix in prefixes.iter().skip(from_block) {
            if let Some(&node_id) = state.by_prefix.get(&next_prefix) {
                let (removed_prefix, parent, root_prefix, at) = state.remove_node_raw(node_id);
                if state.children.contains_key(&removed_prefix) {
                    state.insert_ancestor(removed_prefix, parent, root_prefix);
                } else {
                    state.unlink_from_parent_and_prune(removed_prefix, parent, None);
                }
                refs.push(at);
            }
        }
        let invalidated = refs.len();
        if invalidated == 0 {
            return 0;
        }
        self.external
            .invalidations
            .fetch_add(invalidated, Ordering::Relaxed);
        if self.remove_external_from_runs(refs) {
            self.clear_external_locked(&mut state, &epoch_guard, true);
            return invalidated;
        }
        #[cfg(debug_assertions)]
        if cap > 0 {
            state.debug_assert_invariants(cap);
        }
        self.external
            .live_blocks
            .store(state.by_prefix.len(), Ordering::Release);
        invalidated
    }

    /// Mark this shard as participating in an external-enabled [`crate::ShardedChainIndex`] so
    /// worker stores populate opt-in lane-map run generations for cross-shard decode-offload
    /// `local_map` parent chaining, without enabling an external lane on this shard itself.
    pub(crate) fn mark_external_enabled(&self) {
        self.external.mark_enabled();
    }

    /// Empty the shared external lane without disturbing per-worker holdings.
    pub fn clear_external(&self) {
        let mut state = self.external.state.lock();
        let epoch_guard = EpochGuard::enter(&self.external.epoch);
        self.clear_external_locked(&mut state, &epoch_guard, false);
    }

    fn clear_external_locked(
        &self,
        state: &mut ExternalState,
        _epoch_guard: &EpochGuard<'_>,
        full_scan: bool,
    ) {
        let mut freed = Vec::new();
        if full_scan {
            // Set `clearing` (SeqCst) and drain all in-flight splits of externally covered runs
            // before sweeping the slab. Once `active_splits == 0`, every pre-existing split has
            // finished publishing and every new split sees `clearing == true` and clamps
            // `external = 0`, guaranteeing zero stale `external > 0` runs remain after the sweep.
            let _clearing_guard = ClearingGuard::enter(&self.external.clearing);
            // SeqCst load pairs with `enter_split`'s SeqCst fetch_add and `ClearingGuard::enter`'s
            // SeqCst store to complete the Dekker barrier on weak memory architectures.
            while self.external.active_splits.load(Ordering::SeqCst) != 0 {
                std::hint::spin_loop();
            }
            let allocated = self.slab.allocated() as u32;
            for run_id in 1..allocated {
                let run = self.slab.run(run_id);
                if run.external.load(Ordering::Acquire) == 0 {
                    continue;
                }
                let mut meta = self.lock_run(run_id);
                if meta.dead || run.external.load(Ordering::Relaxed) == 0 {
                    continue;
                }
                run.external.store(0, Ordering::Release);
                if !self.has_holders(run_id) && run.children.load(Ordering::Relaxed) == NONE {
                    self.unlink_locked(run_id, &mut meta, &mut freed);
                }
                drop(meta);
                self.recycle(&mut freed);
            }
        } else {
            let mut seen: FxHashSet<(u32, Option<u32>)> = FxHashSet::default();
            let mut work: Vec<(u32, Option<u32>)> = Vec::new();
            for node in &state.nodes {
                if node.live && seen.insert((node.at.run, None)) {
                    work.push((node.at.run, None));
                }
            }
            while let Some((run_id, generation)) = work.pop() {
                if run_id == GONE || run_id == ROOT {
                    continue;
                }
                let run = self.slab.run(run_id);
                let mut meta = self.lock_run(run_id);
                if meta.dead || generation.is_some_and(|g| g != run.generation()) {
                    continue;
                }
                for (_, suffix, suffix_generation) in self
                    .arena
                    .forward_records(run.forwards.load(Ordering::Relaxed))
                {
                    if suffix != GONE && seen.insert((suffix, Some(suffix_generation))) {
                        work.push((suffix, Some(suffix_generation)));
                    }
                }
                if run.external.load(Ordering::Relaxed) > 0 {
                    run.external.store(0, Ordering::Release);
                    if !self.has_holders(run_id) && run.children.load(Ordering::Relaxed) == NONE {
                        self.unlink_locked(run_id, &mut meta, &mut freed);
                    }
                }
                drop(meta);
                self.recycle(&mut freed);
            }
        }
        state.reset();
        self.external.live_blocks.store(0, Ordering::Release);
    }

    /// Resolve a `local_map` parent `BlockRef` for `local_worker`, validating the original run
    /// generation recorded inline by `apply_stored` and verifying that `local_worker` still holds
    /// that position. Returns `((resolved_ref, resolved_gen), canonical_prefix_hash,
    /// content_chain)` by walking parent links up to `ROOT` under seqlock snapshots.
    pub(crate) fn local_parent_origin(
        &self,
        local_worker: u32,
        origin: BlockRef,
        expected_gen: Option<u32>,
    ) -> Option<((BlockRef, u32), SequenceHash, Vec<u64>)> {
        // Require the inline run generation recorded by `apply_stored`: generation-free entries
        // (e.g. manually inserted via `ChainBlockMap::insert`) cannot prove the slab slot has not
        // been recycled and are rejected with `ParentBlockNotFound`.
        let expected_gen = expected_gen?;
        if (local_worker as usize) >= self.max_workers {
            return None;
        }
        let mut segments: Vec<Vec<u64>> = Vec::new();
        'retry: loop {
            segments.clear();
            let (resolved, resolved_gen) = self.resolve_from(origin, Some(expected_gen))?;
            if resolved.run == ROOT {
                return None;
            }
            let mut run_id = resolved.run;
            let mut expected = resolved_gen;
            let mut take_count = resolved.offset as usize + 1;
            let mut first_run = true;
            loop {
                let run = self.slab.run(run_id);
                let (window, version) = run.snapshot();
                if (version >> 32) as u32 != expected || window.len == 0 {
                    continue 'retry;
                }
                let len = window.len as usize;
                if take_count == 0 || take_count > len {
                    continue 'retry;
                }
                let worker_holds = if first_run {
                    self.held_in(run_id, &window, local_worker) > resolved.offset as usize
                } else {
                    true
                };
                let start = run.start();
                let parent_id = run.parent.load(Ordering::Acquire);
                let hashes = self.arena.words(window.block + window.base, take_count);
                let mut seg = Vec::with_capacity(take_count);
                for slot in hashes {
                    seg.push(slot.load(Ordering::Relaxed));
                }
                let next_parent = if parent_id == ROOT {
                    None
                } else {
                    let parent = self.slab.run(parent_id);
                    let parent_gen = parent.generation();
                    let parent_start = parent.start();
                    Some((parent_id, parent_gen, parent_start))
                };
                if run.parent.load(Ordering::Acquire) != parent_id || !run.confirm(version) {
                    continue 'retry;
                }
                if !worker_holds {
                    return None;
                }
                first_run = false;
                segments.push(seg);
                let Some((parent_id, parent_gen, parent_start)) = next_parent else {
                    if start != 0 {
                        continue 'retry;
                    }
                    break;
                };
                if start <= parent_start {
                    continue 'retry;
                }
                take_count = start - parent_start;
                run_id = parent_id;
                expected = parent_gen;
            }
            let total: usize = segments.iter().map(Vec::len).sum();
            let mut chain = Vec::with_capacity(total);
            let mut prefix: Option<SequenceHash> = None;
            for seg in segments.iter().rev() {
                for &content in seg {
                    let next = match prefix {
                        None => SequenceHash(content),
                        Some(p) => chain_prefix_hash(p, ContentHash(content)),
                    };
                    chain.push(content);
                    prefix = Some(next);
                }
            }
            return prefix.map(|p| ((resolved, resolved_gen), p, chain));
        }
    }

    /// Ensure the content-hash prefix `chain` exists on shard 0 with `external = 0` so a
    /// nonzero-shard worker can offload an external tail whose parent exists only in its local
    /// lane, matching shard-0 decode-offload semantics.
    fn materialize_external_parent_chain(
        &self,
        chain: &[u64],
    ) -> Result<(ExternalOrigin, usize), ApplyError> {
        let mut run_id = ROOT;
        let mut expected = self.slab.run(ROOT).generation();
        let mut offset = 0usize;
        let mut remaining = chain;
        loop {
            let run = self.slab.run(run_id);
            let meta = self.lock_run(run_id);
            if meta.dead || run.generation() != expected || offset > run.len() {
                drop(meta);
                run_id = ROOT;
                expected = self.slab.run(ROOT).generation();
                offset = 0;
                remaining = chain;
                continue;
            }
            let len = run.len();
            if offset < len {
                let base = run.base.load(Ordering::Relaxed) + offset as u32;
                let hashes = self
                    .arena
                    .words(run.block.load(Ordering::Relaxed) + base, len - offset);
                let mut matched = 0usize;
                while matched < remaining.len()
                    && matched < hashes.len()
                    && hashes[matched].load(Ordering::Relaxed) == remaining[matched]
                {
                    matched += 1;
                }
                let reach = offset + matched;
                if matched == remaining.len() {
                    let generation = run.generation();
                    return Ok((
                        ExternalOrigin {
                            at: BlockRef {
                                run: run_id,
                                offset: (reach - 1) as u32,
                            },
                            generation: Some(generation),
                        },
                        0,
                    ));
                }
                remaining = &remaining[matched..];
                offset = reach;
            }
            let head = remaining[0];
            let children = run.children.load(Ordering::Relaxed);
            if let Some((child, generation)) = self
                .arena
                .table_find(children, self.child_key(offset, head))
            {
                drop(meta);
                run_id = child;
                expected = generation;
                offset = 0;
                continue;
            }
            if !self.arena.array_fits(capacity_for(remaining.len())) {
                return Err(ApplyError::ArenaCapReached { placed: 0 });
            }
            let Some(block) = self
                .arena
                .alloc_array(remaining.iter().copied(), capacity_for(remaining.len()))
            else {
                return Err(ApplyError::ArenaCapReached { placed: 0 });
            };
            // Bridge runs carry content hashes only: mark `engine: NONE` so `match_run` never
            // treats raw content hashes as chained engine sequence hashes.
            let Some(new_id) = self.slab.alloc(
                run.start() + offset,
                run_id,
                Window {
                    block,
                    base: 0,
                    engine: NONE,
                    len: remaining.len() as u32,
                    children: NONE,
                    partials: NONE,
                    forwards: NONE,
                    external: 0,
                },
            ) else {
                self.arena.array_release(block);
                return Err(ApplyError::ArenaCapReached { placed: 0 });
            };
            match self.link_child(run, offset, head, new_id) {
                Ok(None) => {
                    let generation = self.slab.run(new_id).generation();
                    return Ok((
                        ExternalOrigin {
                            at: BlockRef {
                                run: new_id,
                                offset: (remaining.len() - 1) as u32,
                            },
                            generation: Some(generation),
                        },
                        remaining.len(),
                    ));
                }
                Ok(Some((existing, generation))) => {
                    let mut freed = Vec::new();
                    self.discard_external_run(new_id, &mut freed);
                    self.recycle(&mut freed);
                    drop(meta);
                    run_id = existing;
                    expected = generation;
                    offset = 0;
                }
                Err(AtCap) => {
                    let mut freed = Vec::new();
                    self.discard_external_run(new_id, &mut freed);
                    self.recycle(&mut freed);
                    return Err(ApplyError::ArenaCapReached { placed: 0 });
                }
            }
        }
    }

    fn cleanup_empty_bridge(&self, bridge: ExternalOrigin) {
        let Some((resolved, generation)) = self.resolve_from(bridge.at, bridge.generation) else {
            return;
        };
        if resolved.run == ROOT {
            return;
        }
        let run = self.slab.run(resolved.run);
        let mut meta = self.lock_run(resolved.run);
        if meta.dead || run.generation() != generation {
            return;
        }
        let mut freed = Vec::new();
        if !self.has_holders(resolved.run) && run.children.load(Ordering::Relaxed) == NONE {
            self.unlink_locked(resolved.run, &mut meta, &mut freed);
        }
        drop(meta);
        self.recycle(&mut freed);
    }

    fn discard_external_run(&self, run_id: u32, freed: &mut Vec<u32>) {
        let mut meta = self.slab.run(run_id).meta.lock();
        self.slab.run(run_id).external.store(0, Ordering::Relaxed);
        self.kill(run_id, &mut meta, freed);
    }

    fn external_store_walk_once(
        &self,
        blocks: &[StoredBlock],
        origin: Option<ExternalOrigin>,
        pending: &mut Vec<Placed>,
    ) -> Walk {
        let (mut run_id, mut offset, mut expected) = match origin {
            None => (ROOT, 0usize, self.slab.run(ROOT).generation()),
            Some(origin) => {
                let Some((at, generation)) = self.resolve_from(origin.at, origin.generation) else {
                    return Walk::NoParent;
                };
                (at.run, at.offset as usize + 1, generation)
            }
        };
        let mut remaining = blocks;
        let mut force_lock = false;
        loop {
            let run = self.slab.run(run_id);
            let (window, version) = run.snapshot();
            if (version >> 32) as u32 != expected || (run_id != ROOT && window.len == 0) {
                return Walk::Restart;
            }
            let len = window.len as usize;
            if offset > len {
                return Walk::Restart;
            }
            let block_start = blocks.len() - remaining.len();
            let plan = if force_lock {
                force_lock = false;
                Plan::Lock
            } else if offset < len {
                let ext = window.external as usize;
                let data = window.block + window.base + offset as u32;
                let hashes = self.arena.words(data, len - offset);
                let engines = (window.engine != NONE).then(|| {
                    self.arena
                        .words(window.engine + window.base + offset as u32, len - offset)
                });
                let (matched, conflicts) = self.match_run(hashes, engines, remaining, false);
                if matched == 0 && offset > 0 {
                    // Diverges right at `offset`: branch directly off `run_id` at `offset`
                    // without splitting, even when `ext < offset` (e.g., decode offload via
                    // `local_map` diverging inside a locally held run).
                    self.plan_child(&window, offset, remaining[0].content_hash.0)
                } else if ext >= offset && matched > 0 && offset + matched <= ext {
                    Plan::Skip(matched, conflicts)
                } else {
                    Plan::Lock
                }
            } else {
                self.plan_child(&window, len, remaining[0].content_hash.0)
            };
            if !run.confirm(version) {
                continue;
            }
            match plan {
                Plan::InsertAt(at) => {
                    if !self.arena.array_fits(capacity_for(remaining.len())) {
                        return Walk::AtCap(0);
                    }
                    let head = remaining[0].content_hash.0;
                    let Some(block) = self.arena.alloc_array(
                        remaining.iter().map(|stored| stored.content_hash.0),
                        capacity_for(remaining.len()),
                    ) else {
                        return Walk::AtCap(0);
                    };
                    let Some(engine) = self.arena.alloc_array(
                        remaining.iter().map(|stored| stored.seq_hash.0),
                        self.arena.array_capacity(block),
                    ) else {
                        self.arena.array_release(block);
                        return Walk::AtCap(0);
                    };
                    let Some(new_id) = self.slab.alloc(
                        0,
                        run_id,
                        Window {
                            block,
                            base: 0,
                            engine,
                            len: remaining.len() as u32,
                            children: NONE,
                            partials: NONE,
                            forwards: NONE,
                            external: remaining.len() as u32,
                        },
                    ) else {
                        self.arena.array_release(block);
                        self.arena.array_release(engine);
                        return Walk::AtCap(0);
                    };
                    match self.insert_child(run_id, new_id, at, head, version) {
                        Claim::Inserted => {
                            pending.push(Placed {
                                run: new_id,
                                generation: self.slab.run(new_id).generation(),
                                offset: 0,
                                start: block_start,
                                count: remaining.len(),
                                conflicts: 0,
                            });
                            return Walk::Done;
                        }
                        Claim::Exists(child, generation) => {
                            let mut freed = Vec::new();
                            self.discard_external_run(new_id, &mut freed);
                            self.recycle(&mut freed);
                            run_id = child;
                            expected = generation;
                            offset = 0;
                        }
                        Claim::Full => {
                            let mut freed = Vec::new();
                            self.discard_external_run(new_id, &mut freed);
                            self.recycle(&mut freed);
                            force_lock = true;
                        }
                        Claim::Changed => {
                            let mut freed = Vec::new();
                            self.discard_external_run(new_id, &mut freed);
                            self.recycle(&mut freed);
                            return Walk::Restart;
                        }
                    }
                }
                Plan::Skip(matched, conflicts) => {
                    pending.push(Placed {
                        run: run_id,
                        generation: expected,
                        offset: offset as u32,
                        start: block_start,
                        count: matched,
                        conflicts,
                    });
                    if matched == remaining.len() {
                        return Walk::Done;
                    }
                    remaining = &remaining[matched..];
                    offset += matched;
                }
                Plan::Descend(child, generation) => {
                    run_id = child;
                    expected = generation;
                    offset = 0;
                }
                Plan::Lock => {
                    let mut meta = self.lock_run(run_id);
                    if meta.dead || run.generation() != expected || offset > run.len() {
                        return Walk::Restart;
                    }
                    let next = match self.external_store_in_run(
                        run_id,
                        &mut meta,
                        offset,
                        remaining,
                        block_start,
                        pending,
                    ) {
                        InRun::Done => return Walk::Done,
                        InRun::Continue(rest) => {
                            remaining = rest;
                            let end = run.len();
                            self.external_store_at(
                                run_id,
                                &meta,
                                end,
                                remaining,
                                blocks.len() - remaining.len(),
                                pending,
                            )
                        }
                        InRun::ContinueAt(rest, at) => {
                            remaining = rest;
                            self.external_store_at(
                                run_id,
                                &meta,
                                at,
                                remaining,
                                blocks.len() - remaining.len(),
                                pending,
                            )
                        }
                        InRun::MoveTo(child, generation) => Ok(Some((child, generation))),
                        InRun::AtCap => Err(AtCap),
                    };
                    let mut freed = Vec::new();
                    if next.is_err()
                        && run_id != ROOT
                        && !meta.dead
                        && !self.has_holders(run_id)
                        && run.children.load(Ordering::Relaxed) == NONE
                    {
                        self.unlink_locked(run_id, &mut meta, &mut freed);
                    }
                    drop(meta);
                    self.recycle(&mut freed);
                    match next {
                        Ok(Some((child, generation))) => {
                            run_id = child;
                            expected = generation;
                            offset = 0;
                        }
                        Ok(None) => return Walk::Done,
                        Err(AtCap) => return Walk::AtCap(0),
                    }
                }
            }
        }
    }

    fn external_store_in_run<'b>(
        &self,
        run_id: u32,
        meta: &mut RunMeta,
        offset: usize,
        remaining: &'b [StoredBlock],
        block_start: usize,
        pending: &mut Vec<Placed>,
    ) -> InRun<'b> {
        let run = self.slab.run(run_id);
        let len = run.len();
        if offset >= len {
            return InRun::Continue(remaining);
        }
        let ext = run.external.load(Ordering::Relaxed) as usize;
        if ext < offset {
            // If `remaining[0]` diverges right at `offset`, hang it off `run_id` at `offset`
            // directly instead of splitting and linking at `offset = 0` of a suffix (walks never
            // descend from offset 0 of a non-root run).
            if offset > 0 && self.hash_at(run, offset) != remaining[0].content_hash.0 {
                return InRun::ContinueAt(remaining, offset);
            }
            let Ok(suffix) = self.split_locked(run_id, meta, offset) else {
                return InRun::AtCap;
            };
            if suffix == GONE {
                return InRun::Continue(remaining);
            }
            self.external.splits_by_hole.fetch_add(1, Ordering::Relaxed);
            return InRun::MoveTo(suffix, self.slab.run(suffix).generation());
        }
        let base = run.base.load(Ordering::Relaxed) + offset as u32;
        let data = run.block.load(Ordering::Relaxed) + base;
        let hashes = self.arena.words(data, len - offset);
        let engine = run.engine.load(Ordering::Relaxed);
        let engines = (engine != NONE).then(|| self.arena.words(engine + base, len - offset));
        let (matched, conflicts) = self.match_run(hashes, engines, remaining, false);
        let available = len - offset;
        let reach = offset + matched;
        let diverges = matched < available && matched < remaining.len();
        if reach > ext {
            run.external.store(reach as u32, Ordering::Release);
        }
        if matched > 0 {
            pending.push(Placed {
                run: run_id,
                generation: run.generation(),
                offset: offset as u32,
                start: block_start,
                count: matched,
                conflicts,
            });
        }
        if matched == remaining.len() {
            return InRun::Done;
        }
        if diverges {
            return InRun::ContinueAt(&remaining[matched..], reach);
        }
        InRun::Continue(&remaining[matched..])
    }

    fn external_store_at(
        &self,
        run_id: u32,
        _meta: &RunMeta,
        offset: usize,
        remaining: &[StoredBlock],
        block_start: usize,
        pending: &mut Vec<Placed>,
    ) -> Result<Option<(u32, u32)>, AtCap> {
        let run = self.slab.run(run_id);
        let head = remaining[0].content_hash.0;
        let children = run.children.load(Ordering::Relaxed);
        if let Some(found) = self
            .arena
            .table_find(children, self.child_key(offset, head))
        {
            return Ok(Some(found));
        }
        let len = run.len();
        debug_assert!(
            run_id == ROOT || offset > 0,
            "a child never hangs off offset 0 of a non-root run"
        );
        debug_assert!(
            offset <= len,
            "a child hangs off the run: {offset} <= {len}"
        );
        let ext = run.external.load(Ordering::Relaxed) as usize;
        let own_leaf = offset == len
            && run_id != ROOT
            && children == NONE
            && run.forwards.load(Ordering::Relaxed) == NONE
            && !self.has_worker_holders(run_id)
            && ext == len;
        let (target, first) = if own_leaf {
            self.append(run, remaining)?;
            run.external
                .store((len + remaining.len()) as u32, Ordering::Release);
            (run_id, len)
        } else {
            if !self.arena.array_fits(capacity_for(remaining.len())) {
                return Err(AtCap);
            }
            let block = self
                .arena
                .alloc_array(
                    remaining.iter().map(|stored| stored.content_hash.0),
                    capacity_for(remaining.len()),
                )
                .ok_or(AtCap)?;
            let Some(engine) = self.arena.alloc_array(
                remaining.iter().map(|stored| stored.seq_hash.0),
                self.arena.array_capacity(block),
            ) else {
                self.arena.array_release(block);
                return Err(AtCap);
            };
            let Some(new_id) = self.slab.alloc(
                run.start() + offset,
                run_id,
                Window {
                    block,
                    base: 0,
                    engine,
                    len: remaining.len() as u32,
                    children: NONE,
                    partials: NONE,
                    forwards: NONE,
                    external: remaining.len() as u32,
                },
            ) else {
                self.arena.array_release(block);
                self.arena.array_release(engine);
                return Err(AtCap);
            };
            match self.link_child(run, offset, head, new_id) {
                Ok(None) => {}
                Ok(Some(existing)) => {
                    let mut freed = Vec::new();
                    self.discard_external_run(new_id, &mut freed);
                    self.recycle(&mut freed);
                    return Ok(Some(existing));
                }
                Err(AtCap) => {
                    let mut freed = Vec::new();
                    self.discard_external_run(new_id, &mut freed);
                    self.recycle(&mut freed);
                    return Err(AtCap);
                }
            }
            (new_id, 0)
        };
        pending.push(Placed {
            run: target,
            generation: self.slab.run(target).generation(),
            offset: first as u32,
            start: block_start,
            count: remaining.len(),
            conflicts: 0,
        });
        Ok(None)
    }

    /// Clear external holdings at `refs`, forwarding offsets across splits and splitting holes.
    /// Returns `true` if an arena/slab cap prevented a hole split and caused extra blocks to be
    /// dropped (the caller then clears the external lane so counts never drift).
    fn remove_external_from_runs(&self, refs: Vec<BlockRef>) -> bool {
        let mut work = group_by_run(refs);
        for removal in &work {
            if removal.run != GONE {
                prefetch_read(std::ptr::from_ref(self.slab.run(removal.run)));
            }
        }
        let mut freed = Vec::new();
        let mut forgot = false;
        while let Some(removal) = work.pop() {
            forgot |= self.remove_external_from_run(removal, &mut work, &mut freed);
            self.recycle(&mut freed);
        }
        forgot
    }

    fn remove_external_from_run(
        &self,
        removal: Removal,
        work: &mut Vec<Removal>,
        freed: &mut Vec<u32>,
    ) -> bool {
        if removal.run == GONE {
            return false;
        }
        let run = self.slab.run(removal.run);
        let mut meta = self.lock_run(removal.run);
        if meta.dead
            || removal
                .generation
                .is_some_and(|generation| generation != run.generation())
        {
            return false;
        }
        let mut offsets = reforward(
            &self.arena,
            run.forwards.load(Ordering::Relaxed),
            removal.offsets,
            work,
        );
        if offsets.is_empty() {
            return false;
        }
        let mut ext = run.external.load(Ordering::Relaxed) as usize;
        if ext == 0 {
            return false;
        }
        offsets.sort_unstable();
        offsets.dedup();
        offsets.retain(|&offset| (offset as usize) < ext);
        if offsets.is_empty() {
            return false;
        }
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for &offset in &offsets {
            let offset = offset as usize;
            match ranges.last_mut() {
                Some((_, high)) if *high + 1 == offset => *high = offset,
                _ => ranges.push((offset, offset)),
            }
        }
        let mut forgot = false;
        for (low, high) in ranges.into_iter().rev() {
            let end = high + 1;
            if end < ext {
                if self.split_locked(removal.run, &mut meta, end).is_ok() {
                    self.external.splits_by_hole.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.external.cap_refusals.fetch_add(1, Ordering::Relaxed);
                    forgot = true;
                }
            }
            run.external.store(low as u32, Ordering::Release);
            ext = low;
            if ext == 0 {
                break;
            }
        }
        if !self.has_holders(removal.run) && run.children.load(Ordering::Relaxed) == NONE {
            self.unlink_locked(removal.run, &mut meta, freed);
        }
        forgot
    }
}

#[cfg(test)]
#[path = "../../tests/unit/chain_index/external/tests.rs"]
mod tests;
