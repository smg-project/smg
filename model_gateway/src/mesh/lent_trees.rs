//! Shares over the mesh the string trees of sent prompts that Grand Central is lent.

use std::{
    sync::{Arc, Once},
    time::Instant,
};

use smg_grand_central::{
    document::PolicySpec,
    engine::{InProcess, Phase},
};
use smg_worker::{
    identity::basic::{ConnectionMode, Worker, WorkerType},
    periodic_task::PeriodicTask,
    registry::Generation,
};
use tracing::{error, warn};

use super::adapters::tree_sync::{
    AgedRepairEntry, RepairEntry, TreeDelta, TreeRepairPage, TreeSyncAdapter,
};
use crate::{
    policies::{normalize_model_key, LentTrees, PolicyRegistry, TreeHandle, TreeKind},
    routers::common::snapshot::WorkerRegistry,
};

fn pass(trees: &LentTrees, takes: impl Fn(&str, &str) -> bool, publish: impl Fn(&str, TreeDelta)) {
    let left_out = trees.take_sent(|model, node_hash, worker| {
        if !model.is_empty() && takes(model, worker) {
            let delta = TreeDelta {
                tree_kind: TreeKind::String,
                node_hash,
                worker_url: worker.to_string(),
                epoch: 0,
            };
            publish(model, delta);
        }
    });
    if left_out > 0 {
        warn!(left_out, "More prompts than are kept for the mesh");
    }
}

/// The batch that a pass panics on is out of the log by then, so the next pass goes on behind it.
fn outlived(pass: impl FnOnce()) {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(pass)).is_err() {
        error!("Sharing sent prompts with the mesh panicked: one batch is not shared");
    }
}

/// `None` where the classic policies place requests: they keep trees of their own.
pub(super) fn handle(
    policies: &PolicyRegistry,
    workers: &Arc<WorkerRegistry>,
) -> Option<Arc<LentTreeHandle>> {
    let (engine, workers) = (policies.engine()?, Arc::clone(workers));
    let unread = PolicySpec::preset("round_robin").ok()?;
    let trees = policies.lend_trees(&unread, engine.spec().block_size(), &workers);
    trees.keep_sent();
    Some(Arc::new(LentTreeHandle {
        engine,
        trees,
        workers,
    }))
}

/// The lent string trees as the mesh reads and writes them.
#[derive(Clone, Debug)]
pub(super) struct LentTreeHandle {
    engine: &'static InProcess,
    trees: Arc<LentTrees>,
    workers: Arc<WorkerRegistry>,
}

impl LentTreeHandle {
    /// Spawns the 1s off-path task handing `adapter` what this gateway sent.
    pub(super) fn share_sent(self: &Arc<Self>, adapter: &Arc<TreeSyncAdapter>) -> PeriodicTask {
        let (h, a, said) = (Arc::downgrade(self), Arc::downgrade(adapter), Once::new());
        let share = move || {
            if let (Some(h), Some(a)) = (h.upgrade(), a.upgrade()) {
                if h.engine.spec().needs().sent_prefixes {
                    said.call_once(|| warn!(
                        "The mesh shares which worker was sent a prompt only for text-routed single workers"
                    ));
                }
                let ok = |m: &str, w: &str| h.takes(m, w);
                outlived(|| pass(&h.trees, ok, |m, d| a.on_local_insert(m, d)));
            }
        };
        share();
        PeriodicTask::spawn(1, "PrefixShare", share)
    }

    /// Shareable regular worker for `model_id` whose decisions read its tree; host-local ZMQ and
    /// InferencePool workers stay local.
    fn reads(&self, worker: &dyn Worker, model_id: &str) -> bool {
        if *worker.worker_type() != WorkerType::Regular
            || *worker.connection_mode() == ConnectionMode::Zmq
            || smg_worker::inference_pool::is_inference_pool_spec(&worker.metadata().spec)
        {
            return false;
        }
        let spec = self.engine.spec();
        let reads = |name: &str| spec.engine().needs_for(name, Phase::Single).sent_prefixes;
        let mut lists = false;
        let named = worker.any_model(&mut |card| {
            lists = true;
            card.id == model_id && (reads(model_id) || card.aliases.iter().any(|n| reads(n)))
        });
        let same = worker.model_id() == model_id
            || (model_id.is_empty() && worker.model_id() == openai_protocol::UNKNOWN_MODEL_ID);
        named || (!lists && same && spec.needs().sent_prefixes)
    }

    fn takes(&self, model_id: &str, worker: &str) -> bool {
        self.workers
            .get_by_url(worker)
            .is_some_and(|w| self.reads(w.as_ref(), model_id))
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
        let served = self.workers.generation(normalize_model_key(model_id));
        let reads = |w: &Arc<dyn Worker>| self.reads(w.as_ref(), model_id);
        if tree_kind != TreeKind::String || !served.members().iter().any(reads) {
            return None;
        }
        let (clock, tree) = self.trees.dated_text_tree(model_id)?;
        let (h, m) = (self.clone(), model_id.to_owned());
        let entries = tree.iter_entries().filter_map(move |(path, mut tenants)| {
            tenants.retain(|(w, _)| h.takes(&m, w));
            (!tenants.is_empty() || path.is_empty()).then(|| {
                let now = Instant::now();
                let age = |(_, s): &(_, _)| clock.idle_secs(kv_index::StampKind::String, *s, now);
                let idle = tenants.iter().map(age).collect();
                (RepairEntry::String { path, tenants }, idle)
            })
        });
        Some(Box::new(entries))
    }

    fn apply_repair_page(&self, page: &TreeRepairPage) -> usize {
        if page.tree_kind != TreeKind::String {
            return 0;
        }
        let entries = page.entries.iter().enumerate().filter_map(|(i, entry)| {
            let RepairEntry::String { path, tenants } = entry else {
                return None;
            };
            let ages = page.idle_secs.get(i).map(Vec::as_slice);
            let holders = tenants
                .iter()
                .enumerate()
                .map(move |(j, (w, _))| (w.as_ref(), ages.and_then(|v| v.get(j).copied())));
            Some((path.as_str(), holders))
        });
        self.trees
            .apply_repair(&page.model_id, entries, |w| self.takes(&page.model_id, w))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/mesh/lent_trees/tests.rs"]
mod tests;
