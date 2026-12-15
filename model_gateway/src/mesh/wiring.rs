//! Composition root for the gateway's mesh sync adapters.
//!
//! [`MeshAdapters::start`] is the single call server startup makes to bring
//! the CRDT bridge online: it registers each adapter's namespace with the
//! right merge strategy, constructs the adapters against the gateway's
//! registries, and starts their inbound sync loops. It must run before the
//! mesh server's gossip starts so every remote op merges through its
//! registered engine.

use std::{
    collections::{HashMap, VecDeque},
    fmt,
    sync::Arc,
};

use parking_lot::Mutex;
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
        as_cache_aware, normalize_model_key, CacheAwarePolicy, CacheNamespace, PolicyRegistry,
        RepairPath, TreeHandle, TreeKind, TreeSeedState,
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
/// 64 MiB for extra headroom in the shared drop-oldest send buffer before the
/// next gossip round drains it.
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

/// Global cap on cached `(model_key, token_path_hash) -> effective prompt_len` entries.
/// Bounded globally to avoid model-churn leaks and scoped by `policy_set_generation`
/// so policy changes invalidate stale prompt lengths immediately.
const MAX_CACHED_TOKEN_PROMPT_LENS: usize = 4096;

#[derive(Default)]
struct PromptLenCache {
    entries: HashMap<(String, u64), (u64, usize)>,
    order: VecDeque<(String, u64)>,
}

impl PromptLenCache {
    fn get(&mut self, model_key: &str, generation: u64, node_hash: u64) -> Option<usize> {
        if self.entries.is_empty() {
            return None;
        }
        let key = (model_key.to_string(), node_hash);
        let &(entry_gen, prompt_len) = self.entries.get(&key)?;
        if entry_gen == generation {
            return Some(prompt_len);
        }
        self.entries.remove(&key);
        self.order.retain(|queued| queued != &key);
        None
    }

    fn insert(
        &mut self,
        model_key: &str,
        generation: u64,
        node_hash: u64,
        prompt_len: usize,
        evict_on_full: bool,
    ) {
        let key = (model_key.to_string(), node_hash);
        if let Some(existing) = self.entries.get_mut(&key) {
            *existing = (generation, prompt_len);
            if evict_on_full && self.order.back() != Some(&key) {
                self.order.retain(|queued| queued != &key);
                self.order.push_back(key);
            }
            return;
        }
        if self.entries.len() >= MAX_CACHED_TOKEN_PROMPT_LENS {
            if !evict_on_full {
                return;
            }
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
        self.entries.insert(key.clone(), (generation, prompt_len));
        if evict_on_full {
            self.order.push_back(key);
        } else {
            self.order.push_front(key);
        }
    }
}

/// [`TreeHandle`] dispatching per-`model_id` across active [`CacheAwarePolicy`] instances.
pub(crate) struct PolicyRegistryTreeHandle {
    registry: Arc<PolicyRegistry>,
    prompt_lens: Mutex<PromptLenCache>,
}

impl PolicyRegistryTreeHandle {
    pub(crate) fn new(registry: Arc<PolicyRegistry>) -> Self {
        Self {
            registry,
            prompt_lens: Mutex::new(PromptLenCache::default()),
        }
    }

    fn cached_token_prompt_len(
        &self,
        model_id: &str,
        generation: u64,
        node_hash: u64,
    ) -> Option<usize> {
        let model_key = normalize_model_key(model_id);
        self.prompt_lens
            .lock()
            .get(model_key, generation, node_hash)
    }

    fn record_token_prompt_len(
        &self,
        model_id: &str,
        generation: u64,
        node_hash: u64,
        prompt_len: usize,
        evict_on_full: bool,
    ) {
        if node_hash == 0 {
            return;
        }
        let model_key = normalize_model_key(model_id);
        self.prompt_lens
            .lock()
            .insert(model_key, generation, node_hash, prompt_len, evict_on_full);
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
        // Apply to every tree-mode policy holding this hash. On canonical Exact hit, propagate
        // the path to missed policies; on Alias-only hit, trigger repair if a finer missed
        // token policy can represent at least one page of `remote_len`.
        self.with_tree_policies(model_id, true, |policies| {
            let mut exact_policy: Option<(&CacheAwarePolicy, usize)> = None;
            let mut alias_remote_len: Option<usize> = None;
            let mut missed: Vec<&CacheAwarePolicy> = Vec::new();
            for &policy in policies {
                match policy
                    .apply_known_remote_insert_outcome(model_id, tree_kind, node_hash, worker_url)
                {
                    kv_index::HashInsertOutcome::Exact { path_len } => {
                        exact_policy.get_or_insert((policy, path_len));
                    }
                    kv_index::HashInsertOutcome::Alias { remote_len } => {
                        alias_remote_len =
                            Some(alias_remote_len.map_or(remote_len, |prev| prev.max(remote_len)));
                    }
                    kv_index::HashInsertOutcome::Miss => {
                        missed.push(policy);
                    }
                }
            }
            if let Some((exact, path_len)) = exact_policy {
                if missed.is_empty() {
                    return true;
                }
                let policy_gen =
                    (tree_kind == TreeKind::Token).then(|| policy_set_generation(policies));
                let effective_len = policy_gen
                    .and_then(|pg| self.cached_token_prompt_len(model_id, pg, node_hash))
                    .unwrap_or(path_len);
                let capable_missed: Vec<&CacheAwarePolicy> = missed
                    .into_iter()
                    .filter(|policy| {
                        tree_kind != TreeKind::Token || policy.block_size() <= effective_len
                    })
                    .collect();
                if !capable_missed.is_empty() {
                    let Some(path) = exact.lookup_path_by_hash(model_id, tree_kind, node_hash)
                    else {
                        return false;
                    };
                    if let (RepairPath::Token(tokens), Some(pg)) = (&path, policy_gen) {
                        let prompt_len = CacheNamespace::prompt_token_len(tokens);
                        if prompt_len < tokens.len()
                            && capable_missed
                                .iter()
                                .any(|policy| policy.block_size() > prompt_len)
                        {
                            self.record_token_prompt_len(model_id, pg, node_hash, prompt_len, true);
                        }
                    }
                    for policy in capable_missed {
                        policy.apply_remote_insert_for_path(model_id, &path, node_hash, worker_url);
                    }
                }
                return true;
            }
            let Some(remote_len) = alias_remote_len else {
                if tree_kind == TreeKind::Token && !policies.is_empty() {
                    let policy_gen = policy_set_generation(policies);
                    if let Some(prompt_len) =
                        self.cached_token_prompt_len(model_id, policy_gen, node_hash)
                    {
                        if policies
                            .iter()
                            .all(|policy| policy.block_size() > prompt_len)
                        {
                            return true;
                        }
                    }
                }
                return false;
            };
            let capable_policy_missed = tree_kind == TreeKind::Token
                && missed
                    .into_iter()
                    .any(|policy| remote_len >= policy.block_size());
            !capable_policy_missed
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
        self.open_repair_stream_bound(model_id, tree_kind, None, None)
            .map(|(_, stream)| stream)
    }

    fn open_repair_stream_bound(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        preferred_policy_id: Option<u64>,
        preferred_hash: Option<u64>,
    ) -> Option<(u64, Box<dyn Iterator<Item = RepairEntry> + Send>)> {
        // Reopen the pinned policy on cursor retry, prefer the canonical holder of `preferred_hash`
        // for `UnknownHash` repairs, or fall back to the first populated stream.
        self.with_tree_policies(model_id, true, |policies| {
            let open_populated = |policy: &CacheAwarePolicy| {
                let stream = policy.open_repair_stream(model_id, tree_kind)?;
                match probe_repair_stream(stream) {
                    ProbedRepairStream::Populated(stream) => Some((policy.instance_id(), stream)),
                    ProbedRepairStream::RootOnly(_) | ProbedRepairStream::Empty => None,
                }
            };
            if let Some(target_id) = preferred_policy_id {
                return policies
                    .iter()
                    .find(|policy| policy.instance_id() == target_id)
                    .and_then(|policy| open_populated(policy));
            }
            if let Some(target_hash) = preferred_hash {
                if let Some(hit) = policies
                    .iter()
                    .filter(|policy| policy.has_canonical_hash(model_id, tree_kind, target_hash))
                    .find_map(|policy| open_populated(policy))
                {
                    return Some(hit);
                }
            }
            let mut first_root_only: Option<(u64, RepairEntry)> = None;
            let mut first_empty: Option<u64> = None;
            for policy in policies {
                let Some(stream) = policy.open_repair_stream(model_id, tree_kind) else {
                    continue;
                };
                let policy_id = policy.instance_id();
                match probe_repair_stream(stream) {
                    ProbedRepairStream::Empty => {
                        first_empty.get_or_insert(policy_id);
                    }
                    ProbedRepairStream::Populated(stream) => {
                        return Some((policy_id, stream));
                    }
                    ProbedRepairStream::RootOnly(root_entry) => {
                        if first_root_only.is_none() {
                            first_root_only = Some((policy_id, root_entry));
                        }
                    }
                }
            }
            if let Some((policy_id, root_entry)) = first_root_only {
                return Some((
                    policy_id,
                    Box::new(std::iter::once(root_entry))
                        as Box<dyn Iterator<Item = RepairEntry> + Send>,
                ));
            }
            first_empty.map(|policy_id| {
                (
                    policy_id,
                    Box::new(std::iter::empty()) as Box<dyn Iterator<Item = RepairEntry> + Send>,
                )
            })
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
            if page.tree_kind == TreeKind::Token && !policies.is_empty() {
                let generation = policy_set_generation(policies);
                for entry in &page.entries {
                    if let RepairEntry::Token { tokens, .. } = entry {
                        if let Some(prompt_len) = unrepresentable_prompt_len(policies, tokens) {
                            let hash = kv_index::hash_token_path(tokens);
                            self.record_token_prompt_len(
                                &page.model_id,
                                generation,
                                hash,
                                prompt_len,
                                false,
                            );
                        }
                    }
                }
            }
            total
        })
    }

    fn promote_remote_alias(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        tokens: &[u32],
        remote_hash: u64,
    ) {
        if tree_kind != TreeKind::Token || remote_hash == 0 {
            return;
        }
        self.with_tree_policies(model_id, false, |policies| {
            for policy in policies {
                policy.promote_remote_alias(model_id, tree_kind, tokens, remote_hash);
            }
            if let Some(prompt_len) = unrepresentable_prompt_len(policies, tokens) {
                let generation = policy_set_generation(policies);
                self.record_token_prompt_len(model_id, generation, remote_hash, prompt_len, true);
            }
        });
    }
}

fn unrepresentable_prompt_len(policies: &[&CacheAwarePolicy], tokens: &[u32]) -> Option<usize> {
    if tokens.is_empty() {
        return None;
    }
    let min_block_size = policies.iter().map(|p| p.block_size()).min()?;
    CacheNamespace::realign_keyed_tokens(tokens, min_block_size)
        .is_none()
        .then(|| CacheNamespace::prompt_token_len(tokens))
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

enum ProbedRepairStream {
    Empty,
    RootOnly(RepairEntry),
    Populated(Box<dyn Iterator<Item = RepairEntry> + Send>),
}

/// Peek at most two entries from `stream` to classify it as empty, root-only
/// (`""` / `[]`), or populated (contains at least one non-root path), chaining
/// any peeked entries back in front when populated.
fn probe_repair_stream(
    mut stream: Box<dyn Iterator<Item = RepairEntry> + Send>,
) -> ProbedRepairStream {
    let is_root = |e: &RepairEntry| match e {
        RepairEntry::String { path, .. } => path.is_empty(),
        RepairEntry::Token { tokens, .. } => tokens.is_empty(),
    };
    match stream.next() {
        None => ProbedRepairStream::Empty,
        Some(first) if !is_root(&first) => {
            ProbedRepairStream::Populated(Box::new(std::iter::once(first).chain(stream)))
        }
        Some(root_entry) => {
            // `EntriesIter` always emits at most one root entry (`""` / `[]`) first.
            if let Some(second) = stream.next() {
                ProbedRepairStream::Populated(Box::new(
                    [root_entry, second].into_iter().chain(stream),
                ))
            } else {
                ProbedRepairStream::RootOnly(root_entry)
            }
        }
    }
}

fn merge_repair_tenants(dst: &mut Vec<(Arc<str>, u64)>, src: Vec<(Arc<str>, u64)>) {
    if src.is_empty() {
        return;
    }
    dst.extend(src);
    dst.sort_by(|a, b| a.0.cmp(&b.0));
    dst.dedup_by(|later, kept| {
        if later.0 == kept.0 {
            kept.1 = kept.1.max(later.1);
            true
        } else {
            false
        }
    });
}

fn repair_entry_tenants_mut(entry: &mut RepairEntry) -> &mut Vec<(Arc<str>, u64)> {
    match entry {
        RepairEntry::String { tenants, .. } | RepairEntry::Token { tenants, .. } => tenants,
    }
}

#[cfg(test)]
#[path = "../../tests/unit/mesh/wiring/tests.rs"]
mod tests;
