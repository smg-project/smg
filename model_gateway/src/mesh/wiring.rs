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

use dashmap::DashMap;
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

/// Per-model cap on cached `(token_path_hash -> effective prompt_len)` entries
/// learned from repair pages and namespaced exact-hit propagation. Bounded and
/// scoped to `policy_set_generation` so installing a finer-grained policy
/// immediately invalidates stale entries without crediting any prompt overlap.
const MAX_CACHED_TOKEN_PROMPT_LENS_PER_MODEL: usize = 4096;

struct TokenPromptLenCache {
    generation: u64,
    prompt_lens: HashMap<u64, usize>,
    order: VecDeque<u64>,
}

impl TokenPromptLenCache {
    fn new(generation: u64) -> Self {
        Self {
            generation,
            prompt_lens: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn reset_if_stale(&mut self, generation: u64) {
        if self.generation != generation {
            self.generation = generation;
            self.prompt_lens.clear();
            self.order.clear();
        }
    }

    fn get(&mut self, generation: u64, node_hash: u64) -> Option<usize> {
        self.reset_if_stale(generation);
        self.prompt_lens.get(&node_hash).copied()
    }

    fn insert(&mut self, generation: u64, node_hash: u64, prompt_len: usize) {
        self.reset_if_stale(generation);
        if let Some(existing) = self.prompt_lens.get_mut(&node_hash) {
            *existing = prompt_len;
            return;
        }
        while self.prompt_lens.len() >= MAX_CACHED_TOKEN_PROMPT_LENS_PER_MODEL {
            if let Some(oldest) = self.order.pop_front() {
                self.prompt_lens.remove(&oldest);
            } else {
                break;
            }
        }
        self.prompt_lens.insert(node_hash, prompt_len);
        self.order.push_back(node_hash);
    }
}

/// [`TreeHandle`] that dispatches per-`model_id` to whichever
/// [`CacheAwarePolicy`] the registry has for that model. Non-cache-aware
/// policies (or absent models) return the "unknown hash / no local tree"
/// defaults so the adapter can request repair or skip the update.
pub(crate) struct PolicyRegistryTreeHandle {
    registry: Arc<PolicyRegistry>,
    /// Bounded, policy-generation-scoped cache of effective prompt lengths for
    /// token hashes confirmed unrepresentable by all (or coarser) local
    /// policies. Empty until a heterogeneous short/namespaced key is observed.
    token_prompt_lens: DashMap<String, Mutex<TokenPromptLenCache>>,
}

impl PolicyRegistryTreeHandle {
    pub(crate) fn new(registry: Arc<PolicyRegistry>) -> Self {
        Self {
            registry,
            token_prompt_lens: DashMap::new(),
        }
    }

    fn cached_token_prompt_len(
        &self,
        model_id: &str,
        generation: u64,
        node_hash: u64,
    ) -> Option<usize> {
        let model_key = normalize_model_key(model_id);
        let entry = self.token_prompt_lens.get(model_key)?;
        let mut guard = entry.lock();
        guard.get(generation, node_hash)
    }

    fn record_token_prompt_len(
        &self,
        model_id: &str,
        generation: u64,
        node_hash: u64,
        prompt_len: usize,
    ) {
        if node_hash == 0 {
            return;
        }
        let model_key = normalize_model_key(model_id);
        if let Some(entry) = self.token_prompt_lens.get(model_key) {
            entry.lock().insert(generation, node_hash, prompt_len);
            return;
        }
        let entry = self
            .token_prompt_lens
            .entry(model_key.to_string())
            .or_insert_with(|| Mutex::new(TokenPromptLenCache::new(generation)));
        entry.lock().insert(generation, node_hash, prompt_len);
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
        // new worker. When one policy hits canonically (`Exact`), propagate
        // the resolved path and worker to every missed policy (updating
        // evicted, replaced, unhashed-split, or alias-evicted siblings without
        // a network repair). If only an unaligned alias matched while any
        // missed token policy can store at least one page of `remote_len`,
        // return `false` so repair restores that sibling.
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
                        if prompt_len < tokens.len() {
                            self.record_token_prompt_len(model_id, pg, node_hash, prompt_len);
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
        // Defer multi-policy stream merging until bounded repair-page windows
        // land in the downstream `tree_sync` responder PR; meanwhile, reopen
        // the exact pinned policy on cursor-resumed retries, prefer the policy
        // canonically holding `preferred_hash` on `UnknownHash` repairs, or
        // skip non-tree, empty, and root-only trees so the first populated
        // tree stream is served.
        self.with_tree_policies(model_id, true, |policies| {
            if let Some(target_id) = preferred_policy_id {
                return policies
                    .iter()
                    .find(|policy| policy.instance_id() == target_id)
                    .and_then(|policy| policy.open_repair_stream(model_id, tree_kind))
                    .and_then(|stream| match probe_repair_stream(stream) {
                        // Keep resuming the pinned policy only while it still
                        // holds cached prefixes; if it became empty or
                        // root-only, return `None` so the responder restarts
                        // from entry 0 against any populated sibling policy.
                        ProbedRepairStream::Populated(stream) => Some((target_id, stream)),
                        ProbedRepairStream::RootOnly(_) | ProbedRepairStream::Empty => None,
                    });
            }
            if let Some(target_hash) = preferred_hash {
                for &policy in policies {
                    if !policy.has_canonical_hash(model_id, tree_kind, target_hash) {
                        continue;
                    }
                    if let Some(stream) = policy.open_repair_stream(model_id, tree_kind) {
                        if let ProbedRepairStream::Populated(stream) = probe_repair_stream(stream) {
                            return Some((policy.instance_id(), stream));
                        }
                    }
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
            if page.tree_kind == TreeKind::Token {
                if let Some(min_block_size) = policies.iter().map(|p| p.block_size()).min() {
                    let generation = policy_set_generation(policies);
                    for entry in &page.entries {
                        if let RepairEntry::Token { tokens, .. } = entry {
                            if !tokens.is_empty()
                                && CacheNamespace::realign_keyed_tokens(tokens, min_block_size)
                                    .is_none()
                            {
                                let hash = kv_index::hash_token_path(tokens);
                                let prompt_len = CacheNamespace::prompt_token_len(tokens);
                                self.record_token_prompt_len(
                                    &page.model_id,
                                    generation,
                                    hash,
                                    prompt_len,
                                );
                            }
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
        });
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
    match stream.next() {
        None => ProbedRepairStream::Empty,
        Some(first) if !is_root_repair_entry(&first) => {
            ProbedRepairStream::Populated(Box::new(std::iter::once(first).chain(stream)))
        }
        Some(root_entry) => {
            // `EntriesIter` always emits at most one root entry (`""` / `[]`)
            // first (e.g. from `add_worker` on string trees or after evicting
            // all token paths). Peek one further item to check for real paths.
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

fn is_root_repair_entry(entry: &RepairEntry) -> bool {
    match entry {
        RepairEntry::String { path, .. } => path.is_empty(),
        RepairEntry::Token { tokens, .. } => tokens.is_empty(),
    }
}

fn merge_repair_tenants(dst: &mut Vec<(Arc<str>, u64)>, mut src: Vec<(Arc<str>, u64)>) {
    if src.is_empty() {
        return;
    }
    if !dst.is_sorted_by(|a, b| a.0 <= b.0) {
        dst.sort_by(|a, b| a.0.cmp(&b.0));
    }
    if !src.is_sorted_by(|a, b| a.0 <= b.0) {
        src.sort_by(|a, b| a.0.cmp(&b.0));
    }
    let mut merged = Vec::with_capacity(dst.len() + src.len());
    let mut left = std::mem::take(dst).into_iter();
    let mut right = src.into_iter();
    let mut next_l = left.next();
    let mut next_r = right.next();
    loop {
        match (next_l, next_r) {
            (Some((lt, le)), Some((rt, re))) => match lt.cmp(&rt) {
                std::cmp::Ordering::Less => {
                    merged.push((lt, le));
                    next_l = left.next();
                    next_r = Some((rt, re));
                }
                std::cmp::Ordering::Greater => {
                    merged.push((rt, re));
                    next_l = Some((lt, le));
                    next_r = right.next();
                }
                std::cmp::Ordering::Equal => {
                    merged.push((lt, le.max(re)));
                    next_l = left.next();
                    next_r = right.next();
                }
            },
            (Some(item), None) => {
                merged.push(item);
                merged.extend(left);
                break;
            }
            (None, Some(item)) => {
                merged.push(item);
                merged.extend(right);
                break;
            }
            (None, None) => break,
        }
    }
    *dst = merged;
}

fn repair_entry_tenants_mut(entry: &mut RepairEntry) -> &mut Vec<(Arc<str>, u64)> {
    match entry {
        RepairEntry::String { tenants, .. } | RepairEntry::Token { tenants, .. } => tenants,
    }
}

#[cfg(test)]
#[path = "../../tests/unit/mesh/wiring/tests.rs"]
mod tests;
