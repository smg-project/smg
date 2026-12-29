//! Shares over the mesh the string trees of sent prompts that Grand Central is lent.

use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::Arc,
};

use kv_index::{StringTree, TenantId};
use smg_worker::{identity::basic::WorkerType, periodic_task::PeriodicTask};
use tracing::{error, warn};

use super::adapters::tree_sync::{RepairEntry, TreeDelta, TreeRepairPage, TreeSyncAdapter};
use crate::{
    policies::{LentTrees, PolicyRegistry, TreeHandle, TreeKind},
    routers::common::snapshot::WorkerRegistry,
};

const SHARE_EVERY_SECS: u64 = 1;

/// Starts the thread that hands `adapter` what this gateway sent, once a second and off every
/// request's path. A spec that first reads sent prefixes later fills the cell then.
pub(super) fn share_sent(
    policies: &PolicyRegistry,
    adapter: &Arc<TreeSyncAdapter>,
) -> Option<PeriodicTask> {
    policies.engine()?;
    let (cell, adapter) = (policies.lent_cell(), Arc::downgrade(adapter));
    let share = move || {
        if let Some((trees, adapter)) = cell.get().zip(adapter.upgrade()) {
            outlived(|| pass(trees, |model, delta| adapter.on_local_insert(model, delta)));
        }
    };
    // The trees of the start's spec keep what is sent from the first request on.
    share();
    Some(PeriodicTask::spawn(SHARE_EVERY_SECS, "PrefixShare", share))
}

fn pass(trees: &LentTrees, publish: impl Fn(&str, TreeDelta)) {
    if trees.keep_sent() {
        warn!(
            "The mesh shares which worker was sent a prompt only for prompts routed by their text \
             to single workers, where the cache index is a tree. Not shared yet: requests routed \
             by token ids (gRPC workers, `input_ids`, the routing-tokens header) and \
             prefill-decode pairs. For those, each gateway knows only what it sent itself and the \
             cache events it hears"
        );
    }
    let left_out = trees.take_sent(|model, node_hash, worker| {
        let delta = TreeDelta {
            tree_kind: TreeKind::String,
            node_hash,
            worker_url: worker.to_string(),
            epoch: 0,
        };
        publish(model, delta);
    });
    if left_out > 0 {
        warn!(
            left_out,
            "More prompts were sent within a second than are kept for the mesh: the other \
             gateways hear of those left out when they are sent again"
        );
    }
}

/// The thread outlives a pass that panics. The prompt it failed on is out of the log by then, so
/// the next pass goes on behind it.
fn outlived(pass: impl FnOnce()) {
    if catch_unwind(AssertUnwindSafe(pass)).is_err() {
        error!("Sharing sent prompts with the mesh panicked: one prompt is not shared");
    }
}

/// `None` where the classic policies place requests: they keep trees of their own.
pub(super) fn handle(
    policies: &Arc<PolicyRegistry>,
    workers: &Arc<WorkerRegistry>,
) -> Option<Arc<dyn TreeHandle>> {
    policies.engine()?;
    Some(Arc::new(LentTreeHandle {
        policies: Arc::clone(policies),
        workers: Arc::clone(workers),
    }))
}

/// The lent string trees as the mesh reads and writes them.
#[derive(Debug)]
struct LentTreeHandle {
    policies: Arc<PolicyRegistry>,
    workers: Arc<WorkerRegistry>,
}

impl LentTreeHandle {
    /// `None` where no decision under the spec in force reads one.
    fn tree(&self, model_id: &str, kind: TreeKind) -> Option<Arc<StringTree>> {
        let reads = self.policies.engine()?.spec().needs().sent_prefixes;
        let lent = self.policies.lent_cell();
        let trees = lent.get().filter(|_| reads && kind == TreeKind::String)?;
        trees.text_tree(model_id)
    }

    /// Whether `worker` is one this gateway sends single requests to. A tree that named another
    /// at a prompt's end would hide the workers known to hold the prompt's start.
    fn sends_to(&self, worker: &str) -> bool {
        let worker = self.workers.get_by_url(worker);
        worker.is_some_and(|worker| *worker.worker_type() == WorkerType::Regular)
    }

    /// Runs `write` for `worker`, and takes the worker out again where it left meanwhile: the
    /// purge of a worker that left may have run ahead of the write, and none follows it.
    fn write<T>(&self, tree: &StringTree, worker: &str, write: impl FnOnce() -> T) -> T {
        let written = write();
        if !self.sends_to(worker) {
            tree.remove_tenant_all(&TenantId::from(worker));
        }
        written
    }
}

impl TreeHandle for LentTreeHandle {
    /// `true` also where this gateway has no use for the prompt: a repair would bring nothing.
    fn apply_known_remote_insert(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        node_hash: u64,
        worker_url: &str,
    ) -> bool {
        if !self.sends_to(worker_url) {
            return true;
        }
        self.tree(model_id, tree_kind).is_none_or(|tree| {
            let insert = || tree.insert_tenant_by_hash(node_hash, worker_url);
            self.write(&tree, worker_url, insert)
        })
    }

    fn open_repair_stream(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
    ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>> {
        let entries = self.tree(model_id, tree_kind)?.iter_entries();
        Some(Box::new(entries.map(|(path, tenants)| {
            RepairEntry::String { path, tenants }
        })))
    }

    fn apply_repair_page(&self, page: &TreeRepairPage) -> usize {
        let Some(tree) = self.tree(&page.model_id, page.tree_kind) else {
            return 0;
        };
        let mut applied = 0;
        for entry in &page.entries {
            let RepairEntry::String { path, tenants } = entry else {
                continue;
            };
            let workers = tenants.iter().map(|(worker, _)| worker);
            let mut known = workers.filter(|worker| self.sends_to(worker)).peekable();
            if known.peek().is_none() {
                continue;
            }
            let path_hash = kv_index::hash_node_path(path);
            for worker in known {
                self.write(&tree, worker, || {
                    tree.insert_text_with_hash_unless_named(path, worker, path_hash);
                });
            }
            applied += 1;
        }
        applied
    }
}

#[cfg(test)]
#[path = "../../tests/unit/mesh/lent_trees/tests.rs"]
mod tests;
