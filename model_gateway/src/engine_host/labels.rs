use std::{
    collections::BTreeMap,
    fmt,
    sync::{
        atomic::{fence, AtomicBool, Ordering},
        Arc, OnceLock,
    },
};

use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{PolicyLabelHost, PolicyLabels},
};
use tracing::{debug, info, warn};

use super::lent_trees::LentTrees;
use crate::routers::common::snapshot::WorkerRegistry;

/// `labels` maps exact model IDs to policy preset names; the second argument is the generation.
pub(crate) type Respec = Box<
    dyn Fn(&BTreeMap<String, String>, u64) -> Result<(PolicySpec, AppliedSpec), String>
        + Send
        + Sync,
>;

pub(crate) type Labels = PolicyLabels<Host>;

struct Maker {
    respec: Respec,
    workers: Arc<WorkerRegistry>,
    trees: Arc<OnceLock<Arc<LentTrees>>>,
    keep_sent: Arc<AtomicBool>,
}

#[derive(Default)]
pub(crate) struct Host(OnceLock<Maker>);

impl Host {
    /// A second installation leaves the first in place.
    pub(crate) fn set_respec(
        &self,
        respec: Respec,
        workers: Arc<WorkerRegistry>,
        trees: Arc<OnceLock<Arc<LentTrees>>>,
        keep_sent: Arc<AtomicBool>,
    ) {
        let maker = Maker {
            respec,
            workers,
            trees,
            keep_sent,
        };
        if self.0.set(maker).is_err() {
            warn!("a maker of policy specs is already set: the second one is not taken");
        }
    }
}

impl PolicyLabelHost for Host {
    /// A refused build leaves the active spec in force and logs one warning with the reason.
    fn respec(
        &self,
        labels: &BTreeMap<String, String>,
        generation: u64,
        added: Option<(&str, &str)>,
    ) -> Option<(PolicySpec, AppliedSpec)> {
        let Some(maker) = self.0.get() else {
            debug!("No maker of policy specs is set: a worker's policy label is not applied");
            return None;
        };
        let refused = match (maker.respec)(labels, generation) {
            Ok(made) => return Some(made),
            Err(refused) => refused,
        };
        match added {
            Some((model, preset)) => {
                let cut = cut_mark(model);
                warn!(
                    "Worker label policy = {preset} of model {model:.64}{cut} is not \
                     applied, and the policy spec in force stays: {refused}"
                );
            }
            None => warn!(
                "The policy spec is not built again behind a model's last worker, and \
                 the spec in force stays: {refused}"
            ),
        }
        None
    }

    fn before_apply(&self, document: PolicySpec, spec: &AppliedSpec) -> Option<PolicySpec> {
        let m = self.0.get()?;
        #[cfg(test)]
        tests::run_before_apply();
        trees_under(&m.trees, &m.workers, document, spec, &m.keep_sent)
    }

    fn applied(&self, generation: u64, labels: usize) {
        if let Some(maker) = self.0.get() {
            maker.workers.publish_again();
        }
        info!(
            generation,
            labels, "A policy spec is in force with the policies the workers' labels name"
        );
    }

    fn stale(&self, followed: Option<PolicySpec>, refusal: &dyn fmt::Display) {
        if let Some(maker) = self.0.get() {
            trees_back(&maker.trees, followed);
        }
        warn!("A policy spec built for a worker's policy label is not applied: {refusal}");
    }
}

/// Before applying `spec`, pass its `document` here; if the engine refuses, pass the result to
/// [`trees_back`], and on success call `WorkerRegistry::publish_again`, then
/// `EngineHost::read_spec_again`.
pub(crate) fn trees_under(
    trees: &OnceLock<Arc<LentTrees>>,
    workers: &WorkerRegistry,
    document: PolicySpec,
    spec: &AppliedSpec,
    keep_sent: &AtomicBool,
) -> Option<PolicySpec> {
    let reads = spec.needs().sent_prefixes;
    let out = LentTrees::under(trees, document, reads, spec.block_size(), workers);
    fence(Ordering::SeqCst);
    let _ = keep_sent
        .load(Ordering::SeqCst)
        .then(|| trees.get().map(|t| t.keep_sent()));
    out
}

pub(crate) fn trees_back(trees: &OnceLock<Arc<LentTrees>>, followed: Option<PolicySpec>) {
    if let (Some(document), Some(owner)) = (followed, trees.get()) {
        owner.follow(document);
    }
}

/// Pair with `{model:.64}` in logs to mark truncation of worker-supplied IDs of arbitrary length.
pub(crate) fn cut_mark(model: &str) -> &'static str {
    if model.chars().nth(64).is_some() {
        "..."
    } else {
        ""
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine_host/labels/tests.rs"]
pub(crate) mod tests;
