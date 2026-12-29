//! Shares over the mesh the string trees of sent prompts that Grand Central is lent.

use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{Arc, Once},
    time::Instant,
};

use kv_index::StampKind;
use smg_grand_central::{
    document::PolicySpec,
    engine::{InProcess, Phase},
};
use smg_worker::{
    identity::basic::{Worker, WorkerType},
    periodic_task::PeriodicTask,
    registry::Generation,
};
use tracing::{error, warn};

use super::adapters::tree_sync::{
    AgedRepairEntry, RepairEntry, TreeDelta, TreeRepairPage, TreeSyncAdapter,
};
use crate::{
    policies::{LentTrees, PolicyRegistry, TreeHandle, TreeKind},
    routers::common::snapshot::WorkerRegistry,
};

const SHARE_EVERY_SECS: u64 = 1;

fn pass(trees: &LentTrees, publish: impl Fn(&str, TreeDelta)) {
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
    policies: &PolicyRegistry,
    workers: &Arc<WorkerRegistry>,
) -> Option<Arc<LentTreeHandle>> {
    let engine = policies.engine()?;
    // Made ahead of a spec that reads sent prefixes, so its first request is kept too.
    let unread = PolicySpec::preset("round_robin").ok()?;
    let trees = policies.lend_trees(&unread, engine.spec().block_size(), workers);
    trees.keep_sent();
    Some(Arc::new(LentTreeHandle {
        engine,
        trees,
        workers: Arc::clone(workers),
    }))
}

/// The lent string trees as the mesh reads and writes them.
#[derive(Debug)]
pub(super) struct LentTreeHandle {
    engine: &'static InProcess,
    trees: Arc<LentTrees>,
    workers: Arc<WorkerRegistry>,
}

impl LentTreeHandle {
    /// Starts the thread that hands `adapter` what this gateway sent, once a second and off every
    /// request's path.
    pub(super) fn share_sent(&self, adapter: &Arc<TreeSyncAdapter>) -> PeriodicTask {
        let (engine, trees) = (self.engine, Arc::clone(&self.trees));
        let (adapter, said) = (Arc::downgrade(adapter), Once::new());
        let share = move || {
            let Some(adapter) = adapter.upgrade() else {
                return;
            };
            if engine.spec().needs().sent_prefixes {
                said.call_once(|| {
                    warn!(
                        "The mesh shares which worker was sent a prompt only for prompts routed by \
                         their text to single workers, where the cache index is a tree. Requests \
                         routed by token ids (gRPC workers, `input_ids`, the routing-tokens \
                         header) and prefill-decode pairs are not shared yet"
                    );
                });
            }
            outlived(|| pass(&trees, |model, delta| adapter.on_local_insert(model, delta)));
        };
        share();
        PeriodicTask::spawn(SHARE_EVERY_SECS, "PrefixShare", share)
    }

    /// Whether `worker` is sent single requests for the model that its tree is kept under, and
    /// their decisions read it: by the model's id, an alias, or any name where the worker lists none.
    fn reads(&self, worker: &dyn Worker, model_id: &str) -> bool {
        let spec = self.engine.spec();
        let reads = |name: &str| spec.engine().needs_for(name, Phase::Single).sent_prefixes;
        let mut lists = false;
        let named = worker.any_model(&mut |card| {
            lists = true;
            card.id == model_id && (reads(model_id) || card.aliases.iter().any(|name| reads(name)))
        });
        let unlisted = !lists && worker.model_id() == model_id && spec.needs().sent_prefixes;
        *worker.worker_type() == WorkerType::Regular && (named || unlisted)
    }

    /// Another worker than one this gateway sends the model's requests to is never named: at a
    /// prompt's end it would hide the workers known to hold the prompt's start.
    fn takes(&self, model_id: &str, worker: &str) -> bool {
        let found = self.workers.get_by_url(worker);
        found.is_some_and(|worker| self.reads(worker.as_ref(), model_id))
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
        let takes = || tree_kind == TreeKind::String && self.takes(model_id, worker_url);
        self.trees.credit((model_id, node_hash), worker_url, takes)
    }

    fn open_repair_stream(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
    ) -> Option<Box<dyn Iterator<Item = AgedRepairEntry> + Send>> {
        let served = self.workers.generation(model_id);
        let mut workers = served.members().iter();
        if tree_kind != TreeKind::String || !workers.any(|w| self.reads(w.as_ref(), model_id)) {
            return None;
        }
        let (clock, tree) = self.trees.dated_text_tree(model_id)?;
        Some(Box::new(tree.iter_entries().map(move |(path, tenants)| {
            let now = Instant::now();
            let age = |(_, stamp): &(_, u64)| clock.idle_secs(StampKind::String, *stamp, now);
            let idle = tenants.iter().map(age).collect();
            (RepairEntry::String { path, tenants }, idle)
        })))
    }

    /// The page's workers are what the peer knew at any time: a flush or a restart of a worker
    /// since is not in it. So the page brings text alone, for the workers its deltas named.
    fn apply_repair_page(&self, page: &TreeRepairPage) -> usize {
        let takes = |model: &str, worker: &str| self.takes(model, worker);
        let came = |entry: &&RepairEntry| match entry {
            RepairEntry::String { path, .. } => self.trees.text_came(path, takes),
            RepairEntry::Token { .. } => false,
        };
        page.entries.iter().filter(came).count()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/mesh/lent_trees/tests.rs"]
mod tests;
