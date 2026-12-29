//! Composition root for the gateway's mesh sync adapters.
//!
//! [`MeshAdapters::start`] is the single call server startup makes to bring
//! the CRDT bridge online: it registers each adapter's namespace with the
//! right merge strategy, constructs the adapters against the gateway's
//! registries, and starts their inbound sync loops. It must run before the
//! mesh server's gossip starts so every remote op merges through its
//! registered engine.

use std::{fmt, sync::Arc};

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
    policies::{as_cache_aware, CacheAwarePolicy, PolicyRegistry, TreeHandle, TreeKind},
    routers::common::snapshot::WorkerRegistry,
};

/// Undersized buffers FIFO-evict pending deltas before drain, and the receiver then repairs through
/// the much more expensive `tree:req:`/`tree:page:` path.
const TD_BUFFER_BYTES: usize = 4 * 1024 * 1024;

const REPAIR_REQ_BUFFER_BYTES: usize = 256 * 1024;

/// Cold-start replay pages can span megabytes per session; keep this generous so a slow peer
/// draining pages doesn't drop earlier ones.
const REPAIR_PAGE_BUFFER_BYTES: usize = 32 * 1024 * 1024;

/// Owns the started mesh sync adapters.
#[derive(Debug)]
pub struct MeshAdapters {
    worker: Arc<WorkerSyncAdapter>,
    tree: Arc<TreeSyncAdapter>,
}

impl MeshAdapters {
    /// Must run before `MeshServer::start` spawns gossip: a remote op for an unregistered prefix
    /// merges with the wrong semantics, and an early tenant delta is dropped.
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
        // Only after the adapter subscribes to `td:` may policies write to it; otherwise the first
        // delta races the subscription setup and is dropped.
        policy_registry.set_mesh_tree_sync(Some(tree.clone()));
        Arc::new(Self { worker, tree })
    }

    pub fn worker(&self) -> &Arc<WorkerSyncAdapter> {
        &self.worker
    }

    /// Returns the adapter that shares cache-aware tenant tree deltas with peers and repairs them.
    pub fn tree(&self) -> &Arc<TreeSyncAdapter> {
        &self.tree
    }
}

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
            .filter(|node| {
                node.status == NodeStatus::Alive as i32
                    && node.name != self.self_name
                    && !smg_mesh::is_discovered(node)
            })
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

    fn for_each_cache_aware(&self, model_id: &str, mut f: impl FnMut(&CacheAwarePolicy)) {
        let policies = self.registry.policies_for_model(model_id);
        let mut hit = false;
        for policy in &policies {
            if let Some(cache_aware) = as_cache_aware(policy.as_ref()) {
                hit = true;
                f(cache_aware);
            }
        }
        if !hit {
            debug!(
                model_id,
                candidate_policies = policies.len(),
                "tree-sync bridge: no cache-aware policy for model on this node",
            );
        }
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
        // First cache-aware policy in the chain that knows this
        // hash wins; further policies are skipped because the delta
        // has already been applied where it belongs.
        let mut applied = false;
        self.for_each_cache_aware(model_id, |policy| {
            if applied {
                return;
            }
            if policy.apply_known_remote_insert(model_id, tree_kind, node_hash, worker_url) {
                applied = true;
            }
        });
        applied
    }

    fn accepts_repair(&self, model_id: &str) -> bool {
        self.registry
            .policies_for_model(model_id)
            .iter()
            .any(|p| as_cache_aware(p.as_ref()).is_some())
    }

    fn replay_remote_insert(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        node_hash: u64,
        worker_url: &str,
    ) -> bool {
        // Repair pages seed every distinct role, not just the first policy
        // to know the hash. Restore the missing worker in each of them.
        let mut restored = None;
        self.for_each_cache_aware(model_id, |policy| {
            let applied = policy.replay_remote_insert(model_id, tree_kind, node_hash, worker_url);
            restored = Some(applied && restored.unwrap_or(true));
        });
        restored.unwrap_or(false)
    }

    fn repair_entry_by_hash(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        node_hash: u64,
    ) -> Option<RepairEntry> {
        let mut entry = None;
        self.for_each_cache_aware(model_id, |policy| {
            if entry.is_none() {
                entry = policy.repair_entry_by_hash(model_id, tree_kind, node_hash);
            }
        });
        entry
    }

    fn open_repair_stream(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
    ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>> {
        // Return the first non-empty stream in the chain: the
        // returned iterator is self-contained (underlying tree is
        // Arc-shared) so the policy borrow can end when the closure
        // returns.
        let mut stream: Option<Box<dyn Iterator<Item = RepairEntry> + Send>> = None;
        self.for_each_cache_aware(model_id, |policy| {
            if stream.is_some() {
                return;
            }
            stream = policy.open_repair_stream(model_id, tree_kind);
        });
        stream
    }

    fn apply_repair_page(&self, page: &TreeRepairPage) -> usize {
        // Seed every cache-aware policy in the chain from the same
        // page: in PD/EPD deployments both the prefill role and the
        // decode role maintain their own routing tree and each needs
        // the peer's state; delivering the page once per role is
        // cheap (per-entry `insert_text` / `insert_tokens`).
        let mut total: usize = 0;
        self.for_each_cache_aware(&page.model_id, |policy| {
            total = total.saturating_add(policy.apply_repair_page(page));
        });
        total
    }
}

#[cfg(test)]
#[path = "../../tests/unit/mesh/wiring/tests.rs"]
mod tests;
