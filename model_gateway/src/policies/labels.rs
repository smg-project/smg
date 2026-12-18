//! Grand Central's [`PolicyLabels`] tracks policy decisions by model and applies the specs
//! the gateway builds. The gateway logs refusals and spec changes. With a supplied spec,
//! it reads no worker `policy` labels.

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, OnceLock},
};

use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{InProcess, PolicyLabelHost, PolicyLabels},
};
use tracing::{debug, info, warn};

use super::lent_trees::LentTrees;
use crate::routers::common::snapshot::WorkerRegistry;

/// Rebuilds the routing settings' spec for the given generation (second argument).
/// `labels` maps exact model IDs to policy preset names. Startup supplies the settings and
/// the stage table for validation. The result pairs the checked spec with the document that
/// sizes the lent trees, or gives the refusal message alone.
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
    engine: Arc<OnceLock<&'static InProcess>>,
}

#[derive(Default)]
pub(crate) struct Host(OnceLock<Maker>);

impl Host {
    /// Install the maker at startup with the engine's worker registry and lent trees cell.
    /// Without a maker the host builds no spec. A second installation leaves the first in place.
    pub(crate) fn set_respec(
        &self,
        respec: Respec,
        workers: Arc<WorkerRegistry>,
        trees: Arc<OnceLock<Arc<LentTrees>>>,
        engine: Arc<OnceLock<&'static InProcess>>,
    ) {
        let maker = Maker {
            respec,
            workers,
            trees,
            engine,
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

    /// A label's spec may be the first to read sent prefixes. [`trees_under`] can then create
    /// the owner, much as the classic registry builds the model's trees at registration.
    fn before_apply(&self, document: PolicySpec, spec: &AppliedSpec) -> Option<PolicySpec> {
        let Maker { workers, trees, .. } = self.0.get()?;
        trees_under(trees, workers, document, spec)
    }

    fn applied(&self, generation: u64, labels: usize) {
        if let Some(maker) = self.0.get() {
            if let Some(&engine) = maker.engine.get() {
                super::registry::publish_again_for(&maker.workers, engine);
            } else {
                maker.workers.publish_again();
            }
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

/// Label updates and `PolicyRegistry::put_pushed` share this order after startup.
///
/// 1. Before applying `spec`, pass its `document` here. An existing owner follows it and
///    returns the previous document. If there is no owner, this creates one over `workers`
///    only if `spec` reads sent prefixes. If the engine refuses the apply, pass the result
///    to [`trees_back`].
/// 2. On success, call `WorkerRegistry::publish_again` so new snapshots don't retain cached
///    values from the previous spec.
/// 3. Refresh the registry's cached answers with `PolicyRegistry::read_spec_again`.
pub(crate) fn trees_under(
    trees: &OnceLock<Arc<LentTrees>>,
    workers: &WorkerRegistry,
    document: PolicySpec,
    spec: &AppliedSpec,
) -> Option<PolicySpec> {
    let reads = spec.needs().sent_prefixes;
    LentTrees::under(trees, document, reads, spec.block_size(), workers)
}

/// Restore the document returned by [`trees_under`]. If there was no prior owner, do nothing.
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
#[path = "../../tests/unit/policies/labels/tests.rs"]
mod tests;
