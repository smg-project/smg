//! Composition root for the gateway's mesh sync adapters.
//!
//! [`MeshAdapters::start`] is the single call server startup makes to bring
//! the CRDT bridge online: it registers each adapter's namespace with the
//! right merge strategy, constructs the adapters against the gateway's
//! registries, and starts their inbound sync loops. It must run before the
//! mesh server's gossip starts so every remote op merges through its
//! registered engine.

use std::{cmp::Ordering, collections::BTreeMap, fmt, sync::Arc};

use smg_mesh::{
    gossip::NodeStatus, ClusterState, MergeStrategy, MeshKV, StreamConfig, StreamRouting,
};
use tracing::debug;

use super::adapters::{
    tree_sync::{
        PeerList, RepairEntry, TreeRepairPage, TreeSyncAdapter, REPAIR_PAGE_PREFIX,
        REPAIR_REQUEST_PREFIX, TENANT_DELTA_PREFIX,
    },
    WorkerSyncAdapter,
};
use crate::{
    policies::{
        as_cache_aware, CacheAwarePolicy, PolicyRegistry, TreeHandle, TreeKind, TreeSeedState,
    },
    routers::common::snapshot::WorkerRegistry,
};

/// Buffer budget for the broadcast tenant-delta namespace (`td:`). Undersized
/// buffers FIFO-evict pending deltas before drain — the receiver then repairs
/// through the (much more expensive) `tree:req:`/`tree:page:` path. Sized to
/// cover a few gossip rounds of steady-state routing traffic.
const TD_BUFFER_BYTES: usize = 4 * 1024 * 1024;

/// Buffer budget for the targeted repair-request namespace. Requests
/// carry small per-session metadata (session id, requester + target
/// peer id, model id, tree kind, an opaque resume cursor, and a
/// reason enum) so this stays modest.
const REPAIR_REQ_BUFFER_BYTES: usize = 256 * 1024;

/// Buffer budget for the targeted repair-page namespace. Raised from 32 MiB to
/// 64 MiB so multi-policy cold-start replay streams have extra headroom in the
/// shared drop-oldest send buffer before the next gossip round drains it.
const REPAIR_PAGE_BUFFER_BYTES: usize = 64 * 1024 * 1024;

/// Owns the started mesh sync adapters. Mesh on means every adapter here is
/// constructed, its namespace registered, and its inbound loop running —
/// mesh off is represented by the absence of the whole struct.
#[derive(Debug)]
pub struct MeshAdapters {
    worker: Arc<WorkerSyncAdapter>,
    tree: Arc<TreeSyncAdapter>,
}

impl MeshAdapters {
    /// Register the `worker:` (last-writer-wins) CRDT namespace plus the
    /// `td:` / `tree:req:` / `tree:page:` stream namespaces, construct the
    /// adapters, and start their inbound sync loops. One call because the
    /// adapters' `start` methods are not idempotent (each call spawns another
    /// subscription task).
    ///
    /// MUST be called before `MeshServer::start` spawns gossip: a remote op
    /// arriving for an unregistered prefix would merge through the default
    /// last-writer-wins engine with the wrong semantics, and a remote tenant
    /// delta arriving before the tree adapter subscribes would be dropped.
    ///
    /// After construction the tree adapter is attached to `policy_registry`,
    /// which propagates it (and raises the mesh flag) to every
    /// existing and future [`CacheAwarePolicy`] instance.
    ///
    /// # Panics
    ///
    /// Panics if any adapter's `start` invariants are violated — the
    /// concrete sources are a double `start` call on the same [`MeshKV`]
    /// (each adapter registers exactly one drain per prefix) and an
    /// empty `node_name` (asserted by every adapter).
    pub fn start(
        mesh_kv: &MeshKV,
        node_name: String,
        worker_registry: Arc<WorkerRegistry>,
        cluster_state: ClusterState,
        policy_registry: Arc<PolicyRegistry>,
    ) -> Arc<Self> {
        let worker_ns = mesh_kv.configure_crdt_prefix("worker:", MergeStrategy::LastWriterWins);
        let td_ns = mesh_kv.configure_stream_prefix(
            TENANT_DELTA_PREFIX,
            StreamConfig {
                max_buffer_bytes: TD_BUFFER_BYTES,
                routing: StreamRouting::Broadcast,
            },
        );
        let repair_req_ns = mesh_kv.configure_stream_prefix(
            REPAIR_REQUEST_PREFIX,
            StreamConfig {
                max_buffer_bytes: REPAIR_REQ_BUFFER_BYTES,
                routing: StreamRouting::Targeted,
            },
        );
        let repair_page_ns = mesh_kv.configure_stream_prefix(
            REPAIR_PAGE_PREFIX,
            StreamConfig {
                max_buffer_bytes: REPAIR_PAGE_BUFFER_BYTES,
                routing: StreamRouting::Targeted,
            },
        );
        let worker = WorkerSyncAdapter::new(
            worker_ns,
            worker_registry,
            node_name.clone(),
            cluster_state.clone(),
        );
        let peers: Arc<dyn PeerList> =
            Arc::new(ClusterStatePeerList::new(cluster_state, node_name.clone()));
        let tree_handle: Arc<dyn TreeHandle> =
            Arc::new(PolicyRegistryTreeHandle::new(policy_registry.clone()));
        let tree = TreeSyncAdapter::new(
            td_ns,
            repair_req_ns,
            repair_page_ns,
            tree_handle,
            peers,
            node_name,
        );
        worker.start();
        tree.start();
        // Only after the adapter is subscribed to the `td:` stream do we
        // let policies start writing to it — otherwise the very first
        // hot-path delta races the subscription setup and is dropped.
        policy_registry.set_mesh_tree_sync(Some(tree.clone()));
        Arc::new(Self { worker, tree })
    }

    /// Worker sync adapter.
    pub fn worker(&self) -> &Arc<WorkerSyncAdapter> {
        &self.worker
    }

    /// Tree sync adapter (cache-aware tenant deltas + repair).
    pub fn tree(&self) -> &Arc<TreeSyncAdapter> {
        &self.tree
    }
}

/// [`PeerList`] impl backed by the mesh [`ClusterState`]. Reports every
/// node whose `NodeStatus == Alive` other than this node. Read on the
/// gossip tick (repair scan), so a read-lock is fine.
struct ClusterStatePeerList {
    state: ClusterState,
    self_name: String,
}

impl ClusterStatePeerList {
    fn new(state: ClusterState, self_name: String) -> Self {
        Self { state, self_name }
    }
}

impl fmt::Debug for ClusterStatePeerList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClusterStatePeerList")
            .field("self_name", &self.self_name)
            .finish_non_exhaustive()
    }
}

impl PeerList for ClusterStatePeerList {
    fn alive_peers(&self) -> Vec<String> {
        let state = self.state.read();
        state
            .values()
            .filter(|node| node.status == NodeStatus::Alive as i32 && node.name != self.self_name)
            .map(|node| node.name.clone())
            .collect()
    }
}

/// [`TreeHandle`] that dispatches per-`model_id` to whichever
/// [`CacheAwarePolicy`] the registry has for that model. Non-cache-aware
/// policies (or absent models) return the "unknown hash / no local tree"
/// defaults so the adapter can request repair or skip the update.
struct PolicyRegistryTreeHandle {
    registry: Arc<PolicyRegistry>,
}

impl PolicyRegistryTreeHandle {
    fn new(registry: Arc<PolicyRegistry>) -> Self {
        Self { registry }
    }

    /// Visit all distinct tree-mode [`CacheAwarePolicy`] instances reachable for
    /// `model_id` (excluding hash-mode policies, which never sweep radix trees),
    /// in most-specific-first order (per-model → default → PD/EPD roles).
    fn with_tree_policies<R>(
        &self,
        model_id: &str,
        log_if_empty: bool,
        f: impl FnOnce(&[&CacheAwarePolicy]) -> R,
    ) -> R {
        let policies = self.registry.policies_for_model(model_id);
        let tree_policies: Vec<&CacheAwarePolicy> = policies
            .iter()
            .filter_map(|p| as_cache_aware(p.as_ref()).filter(|ca| ca.uses_prefix_tree()))
            .collect();
        if log_if_empty && tree_policies.is_empty() {
            debug!(
                model_id,
                candidate_policies = policies.len(),
                "tree-sync bridge: no cache-aware policy for model on this node",
            );
        }
        f(&tree_policies)
    }
}

impl fmt::Debug for PolicyRegistryTreeHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PolicyRegistryTreeHandle")
            .finish_non_exhaustive()
    }
}

impl TreeHandle for PolicyRegistryTreeHandle {
    fn apply_known_remote_insert(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        node_hash: u64,
        worker_url: &str,
    ) -> bool {
        // Apply the delta to every tree-mode cache-aware policy in the chain
        // that knows this hash so PD/EPD deployments keep both prefill and
        // decode trees updated when a shared or decode-only prefix gains a
        // new worker.
        self.with_tree_policies(model_id, true, |policies| {
            let mut applied = false;
            for policy in policies {
                if policy.apply_known_remote_insert(model_id, tree_kind, node_hash, worker_url) {
                    applied = true;
                }
            }
            applied
        })
    }

    fn tree_seed_state(&self, model_id: &str, tree_kind: TreeKind) -> TreeSeedState {
        self.with_tree_policies(model_id, false, |policies| {
            if policies.is_empty() {
                return TreeSeedState::NoPolicy;
            }
            let generation = policy_set_generation(policies);
            if policies.iter().all(|policy| {
                matches!(
                    policy.tree_seed_state(model_id, tree_kind),
                    TreeSeedState::Seeded(_)
                )
            }) {
                TreeSeedState::Seeded(generation)
            } else {
                TreeSeedState::Unseeded(generation)
            }
        })
    }

    fn mark_tree_seeded(&self, model_id: &str, tree_kind: TreeKind, expected_generation: u64) {
        self.with_tree_policies(model_id, false, |policies| {
            if policies.is_empty() || policy_set_generation(policies) != expected_generation {
                return;
            }
            for policy in policies {
                policy.mark_tree_seeded(model_id, tree_kind, policy.instance_id());
            }
        });
    }

    fn supports_hash_lookup(&self, model_id: &str) -> bool {
        self.with_tree_policies(model_id, false, |policies| !policies.is_empty())
    }

    fn lookup_repair_entry(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        node_hash: u64,
    ) -> Option<RepairEntry> {
        // Merge tenant sets across all tree-mode policies holding this path:
        // first resolve by hash, then check any policy that missed hash lookup
        // by exact path so unhashed split nodes are included too.
        self.with_tree_policies(model_id, true, |policies| {
            let mut merged: Option<RepairEntry> = None;
            let mut missed: Vec<&CacheAwarePolicy> = Vec::new();
            for &policy in policies {
                if let Some(entry) = policy.lookup_repair_entry(model_id, tree_kind, node_hash) {
                    match &mut merged {
                        Some(dst) => merge_repair_entry(dst, entry),
                        None => merged = Some(entry),
                    }
                } else {
                    missed.push(policy);
                }
            }
            if let Some(ref mut entry) = merged {
                for policy in missed {
                    let tenants = policy.lookup_tenants_for_entry(model_id, entry);
                    if !tenants.is_empty() {
                        merge_repair_tenants(repair_entry_tenants_mut(entry), tenants);
                    }
                }
            }
            merged
        })
    }

    fn open_repair_stream(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
    ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>> {
        // Walk every tree-mode cache-aware policy's tree for `model_id` so
        // PD/EPD deployments stream both prefill and decode trees. Merge
        // streams incrementally in shared traversal order (`MergeRepairStream`)
        // so shared paths ship once in O(K) memory and without scanning a
        // duplicate tail in one `next()` call.
        self.with_tree_policies(model_id, true, |policies| {
            let mut streams: Vec<(usize, Box<dyn Iterator<Item = RepairEntry> + Send>)> =
                Vec::new();
            for &policy in policies {
                if let Some(stream) = policy.open_repair_stream(model_id, tree_kind) {
                    streams.push((policy.block_size(), stream));
                }
            }
            build_merged_repair_stream(tree_kind, streams)
        })
    }

    fn apply_repair_page(&self, page: &TreeRepairPage) -> usize {
        // Seed every tree-mode cache-aware policy in the chain from the same
        // page: in PD/EPD deployments both the prefill role and the decode
        // role maintain their own routing tree and each needs the peer's state.
        self.with_tree_policies(&page.model_id, true, |policies| {
            let mut total: usize = 0;
            for policy in policies {
                total = total.saturating_add(policy.apply_repair_page(page));
            }
            total
        })
    }
}

fn policy_set_generation(policies: &[&CacheAwarePolicy]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for policy in policies {
        for byte in policy.instance_id().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    if hash == 0 {
        1
    } else {
        hash
    }
}

fn merge_repair_entry(dst: &mut RepairEntry, src: RepairEntry) {
    match (dst, src) {
        (
            RepairEntry::String {
                path: dst_path,
                tenants: dst_tenants,
            },
            RepairEntry::String {
                path: src_path,
                tenants: src_tenants,
            },
        ) if *dst_path == src_path => merge_repair_tenants(dst_tenants, src_tenants),
        (
            RepairEntry::Token {
                tokens: dst_tokens,
                tenants: dst_tenants,
            },
            RepairEntry::Token {
                tokens: src_tokens,
                tenants: src_tenants,
            },
        ) if *dst_tokens == src_tokens => merge_repair_tenants(dst_tenants, src_tenants),
        _ => {}
    }
}

fn merge_repair_tenants(dst: &mut Vec<(Arc<str>, u64)>, src: Vec<(Arc<str>, u64)>) {
    for (tenant, epoch) in src {
        if let Some((_, existing)) = dst.iter_mut().find(|(t, _)| *t == tenant) {
            *existing = (*existing).max(epoch);
        } else {
            dst.push((tenant, epoch));
        }
    }
    dst.sort_by(|a, b| a.0.cmp(&b.0));
}

fn build_merged_repair_stream(
    tree_kind: TreeKind,
    mut streams: Vec<(usize, Box<dyn Iterator<Item = RepairEntry> + Send>)>,
) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>> {
    if streams.len() <= 1 {
        return streams.pop().map(|(_, stream)| stream);
    }
    match tree_kind {
        TreeKind::String => {
            let iter_streams = streams.into_iter().map(|(_, stream)| stream).collect();
            Some(Box::new(MergeRepairStream::new(iter_streams, 0)))
        }
        TreeKind::Token => {
            let mut by_block_size: BTreeMap<
                usize,
                Vec<Box<dyn Iterator<Item = RepairEntry> + Send>>,
            > = BTreeMap::new();
            for (block_size, stream) in streams {
                by_block_size.entry(block_size).or_default().push(stream);
            }
            let mut group_iters: Vec<Box<dyn Iterator<Item = RepairEntry> + Send>> =
                Vec::with_capacity(by_block_size.len());
            for (block_size, mut group) in by_block_size {
                if group.len() <= 1 {
                    if let Some(only) = group.pop() {
                        group_iters.push(only);
                    }
                } else {
                    group_iters.push(Box::new(MergeRepairStream::new(group, block_size)));
                }
            }
            if group_iters.len() <= 1 {
                group_iters.pop()
            } else {
                Some(Box::new(group_iters.into_iter().flatten()))
            }
        }
    }
}

/// Incremental k-way merge stream across multiple policy repair iterators.
/// Keeps at most one pending entry per policy stream (`O(K)` memory) and merges
/// entries sharing the smallest path in shared traversal order (`str::cmp` for
/// strings, `cmp_token_entry_order` for same-block-size token trees) so
/// each step advances at most one entry per stream without scanning a
/// duplicate tail in a single `next()` call.
struct MergeRepairStream {
    streams: Vec<Box<dyn Iterator<Item = RepairEntry> + Send>>,
    pending: Vec<Option<RepairEntry>>,
    exhausted: Vec<bool>,
    token_page_size: usize,
}

impl MergeRepairStream {
    fn new(
        streams: Vec<Box<dyn Iterator<Item = RepairEntry> + Send>>,
        token_page_size: usize,
    ) -> Self {
        let len = streams.len();
        let mut pending = Vec::with_capacity(len);
        pending.resize_with(len, || None);
        Self {
            streams,
            pending,
            exhausted: vec![false; len],
            token_page_size,
        }
    }

    fn refill_pending(&mut self) {
        for i in 0..self.streams.len() {
            if !self.exhausted[i] && self.pending[i].is_none() {
                match self.streams[i].next() {
                    Some(entry) => self.pending[i] = Some(entry),
                    None => self.exhausted[i] = true,
                }
            }
        }
    }
}

impl Iterator for MergeRepairStream {
    type Item = RepairEntry;

    fn next(&mut self) -> Option<RepairEntry> {
        self.refill_pending();
        let mut min_idx: Option<usize> = None;
        for i in 0..self.pending.len() {
            let Some(candidate) = self.pending[i].as_ref() else {
                continue;
            };
            match min_idx {
                None => min_idx = Some(i),
                Some(best) => {
                    let best_entry = self.pending[best].as_ref()?;
                    if cmp_repair_entry_order(candidate, best_entry, self.token_page_size)
                        == Ordering::Less
                    {
                        min_idx = Some(i);
                    }
                }
            }
        }
        let best = min_idx?;
        let mut merged = self.pending[best].take()?;
        for slot in &mut self.pending {
            if let Some(other) = slot.as_ref() {
                if repair_entry_same_path(&merged, other) {
                    if let Some(other) = slot.take() {
                        merge_repair_entry(&mut merged, other);
                    }
                }
            }
        }
        Some(merged)
    }
}

fn token_page_key(page: &[u32]) -> u64 {
    let mut acc = 0u64;
    for &tok in page {
        acc = acc
            .wrapping_add(u64::from(tok))
            .wrapping_mul(0x517cc1b727220a95);
    }
    acc
}

pub(crate) fn cmp_token_entry_order(a: &[u32], b: &[u32], page_size: usize) -> Ordering {
    if page_size == 0 {
        return a.cmp(b);
    }
    for (pa, pb) in a.chunks(page_size).zip(b.chunks(page_size)) {
        let ord = if pa.len() == page_size && pb.len() == page_size {
            token_page_key(pa)
                .cmp(&token_page_key(pb))
                .then_with(|| pa.cmp(pb))
        } else {
            pa.cmp(pb)
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    a.len().cmp(&b.len())
}

fn cmp_repair_entry_order(a: &RepairEntry, b: &RepairEntry, token_page_size: usize) -> Ordering {
    match (a, b) {
        (RepairEntry::String { path: pa, .. }, RepairEntry::String { path: pb, .. }) => pa.cmp(pb),
        (RepairEntry::Token { tokens: ta, .. }, RepairEntry::Token { tokens: tb, .. }) => {
            cmp_token_entry_order(ta, tb, token_page_size)
        }
        (RepairEntry::String { .. }, RepairEntry::Token { .. }) => Ordering::Less,
        (RepairEntry::Token { .. }, RepairEntry::String { .. }) => Ordering::Greater,
    }
}

fn repair_entry_same_path(a: &RepairEntry, b: &RepairEntry) -> bool {
    match (a, b) {
        (RepairEntry::String { path: pa, .. }, RepairEntry::String { path: pb, .. }) => pa == pb,
        (RepairEntry::Token { tokens: ta, .. }, RepairEntry::Token { tokens: tb, .. }) => ta == tb,
        _ => false,
    }
}

fn repair_entry_tenants_mut(entry: &mut RepairEntry) -> &mut Vec<(Arc<str>, u64)> {
    match entry {
        RepairEntry::String { tenants, .. } | RepairEntry::Token { tenants, .. } => tenants,
    }
}

#[cfg(test)]
#[path = "../../tests/unit/mesh/wiring/tests.rs"]
mod tests;
