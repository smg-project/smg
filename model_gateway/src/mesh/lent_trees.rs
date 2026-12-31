//! Shares over the mesh the string trees of sent prompts that Grand Central is lent.

use std::{
    sync::{Arc, Once, OnceLock},
    time::Instant,
};

use smg_grand_central::engine::{InProcess, Phase};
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
    let engine = policies.engine()?;
    policies.keep_lent_sent();
    Some(Arc::new(LentTreeHandle {
        engine,
        trees: policies.lent_cell(),
        workers: Arc::clone(workers),
    }))
}

#[derive(Clone, Debug)]
pub(super) struct LentTreeHandle {
    engine: &'static InProcess,
    trees: Arc<OnceLock<Arc<LentTrees>>>,
    workers: Arc<WorkerRegistry>,
}

impl LentTreeHandle {
    pub(super) fn share_sent(self: &Arc<Self>, adapter: &Arc<TreeSyncAdapter>) -> PeriodicTask {
        let (h, a, said) = (Arc::downgrade(self), Arc::downgrade(adapter), Once::new());
        let share = move || {
            let _ = h.upgrade().zip(a.upgrade()).map(|(h, a)| h.step(&a, &said));
        };
        share();
        PeriodicTask::spawn(1, "PrefixShare", share)
    }

    fn step(&self, adapter: &TreeSyncAdapter, said: &Once) {
        if self.engine.spec().needs().sent_prefixes {
            said.call_once(|| {
                warn!("The mesh shares which worker was sent a prompt only for text-routed single workers");
            });
        }
        if let Some(trees) = self.trees.get() {
            let ok = |m: &str, w: &str| self.takes(m, w);
            outlived(|| pass(trees, ok, |m, d| adapter.on_local_insert(m, d)));
        }
    }

    /// Shareable regular worker reading `m`'s tree; host-local ZMQ and InferencePool stay local.
    fn reads(&self, w: &dyn Worker, m: &str) -> bool {
        if *w.worker_type() != WorkerType::Regular
            || *w.connection_mode() == ConnectionMode::Zmq
            || smg_worker::inference_pool::is_inference_pool_spec(&w.metadata().spec)
        {
            return false;
        }
        let spec = self.engine.spec();
        let reads = |n: &str| spec.engine().needs_for(n, Phase::Single).sent_prefixes;
        let mut lists = false;
        let named = w.any_model(&mut |c| {
            lists = true;
            c.id == m && (reads(m) || c.aliases.iter().any(|a| reads(a)))
        });
        let label = w.model_id();
        let same = label == m || (m.is_empty() && label == openai_protocol::UNKNOWN_MODEL_ID);
        named || (!lists && same && (reads(label) || (m.is_empty() && reads(""))))
    }

    fn takes(&self, m: &str, w: &str) -> bool {
        self.workers
            .get_by_url(w)
            .is_some_and(|w| self.reads(w.as_ref(), m))
    }
}

impl TreeHandle for LentTreeHandle {
    /// `true` also where this gateway has no use for the prompt: a repair would bring nothing.
    fn apply_known_remote_insert(&self, m: &str, kind: TreeKind, hash: u64, w: &str) -> bool {
        let takes = || kind == TreeKind::String && self.takes(m, w);
        self.trees
            .get()
            .is_none_or(|t| t.credit((m, hash), w, takes))
    }

    fn open_repair_stream(
        &self,
        m: &str,
        kind: TreeKind,
    ) -> Option<Box<dyn Iterator<Item = AgedRepairEntry> + Send>> {
        let served = self.workers.generation(normalize_model_key(m));
        let ok =
            kind == TreeKind::String && served.members().iter().any(|w| self.reads(w.as_ref(), m));
        let (clock, tree) = ok.then(|| self.trees.get()?.dated_text_tree(m)).flatten()?;
        let (h, m) = (self.clone(), m.to_owned());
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
        let is_str = page.tree_kind == TreeKind::String;
        let Some(trees) = is_str.then(|| self.trees.get()).flatten() else {
            return 0;
        };
        let entries =
            page.entries
                .iter()
                .enumerate()
                .filter_map(|(i, e)| match e {
                    RepairEntry::String { path, tenants } => {
                        let ages = page.idle_secs.get(i);
                        let h = tenants.iter().enumerate().map(move |(j, (w, _))| {
                            (w.as_ref(), ages.and_then(|v| v.get(j)).copied())
                        });
                        Some((path.as_str(), h))
                    }
                    RepairEntry::Token { .. } => None,
                });
        trees.apply_repair(&page.model_id, entries, |w| self.takes(&page.model_id, w))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/mesh/lent_trees/tests.rs"]
mod tests;
