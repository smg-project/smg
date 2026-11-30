//! A worker's `policy` label under Grand Central: this gateway's side.
//!
//! The Grand Central crate keeps who decided a model's policy, builds the
//! spec of the labels that stand and puts it in force ([`PolicyLabels`]).
//! This module is what that table asks of the gateway ([`Host`]): the
//! maker of the settings' spec with a set of labels ([`Respec`]), the
//! trees the engine is lent, and the worker lists. The table writes no log
//! line: a refusal and a spec in force are said here. Beside a supplied
//! spec no label is read at all.

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, OnceLock},
};

use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{PolicyLabelHost, PolicyLabels},
};
use tracing::{debug, info, warn};

use super::lent_trees::LentTrees;
use crate::routers::common::snapshot::WorkerRegistry;

/// Makes the checked spec this gateway runs with a set of labels. The
/// labels map a model's exact id to the name of a policy's preset. The
/// spec is the one the routing settings mean with a model's own policy
/// for each label
/// ([`RouterConfig::policy_document_with_labels`](crate::config::RouterConfig::policy_document_with_labels)).
/// It is numbered as the second argument says and checked over the table
/// of stages the start was handed.
///
/// The spec's document is answered with its checked form: the lent trees
/// are sized by it. A refusal is answered in its own words, and no spec.
///
/// The start makes it, since the start holds the settings and that table,
/// and hands it to the registry with the engine.
pub(crate) type Respec = Box<
    dyn Fn(&BTreeMap<String, String>, u64) -> Result<(PolicySpec, AppliedSpec), String>
        + Send
        + Sync,
>;

/// The models a registration decided by its `policy` label, over this
/// gateway's side of the specs those labels put in force.
pub(crate) type Labels = PolicyLabels<Host>;

/// What a spec is made and put in force with: the maker, the registry of
/// the lent worker lists, and the cell of the lent trees.
struct Maker {
    respec: Respec,
    workers: Arc<WorkerRegistry>,
    trees: Arc<OnceLock<Arc<LentTrees>>>,
}

/// This gateway's side of a label's spec: the maker the start hands, once
/// ([`Self::set_respec`]). A host that was handed none makes no spec.
#[derive(Default)]
pub(crate) struct Host(OnceLock<Maker>);

impl Host {
    /// Hands the maker of every later spec, once: the start hands it with
    /// the engine. `workers` is the registry of the worker lists the engine
    /// is lent, and `trees` the cell of the trees it is lent. A second one
    /// is not taken.
    pub(crate) fn set_respec(
        &self,
        respec: Respec,
        workers: Arc<WorkerRegistry>,
        trees: Arc<OnceLock<Arc<LentTrees>>>,
    ) {
        let maker = Maker {
            respec,
            workers,
            trees,
        };
        if self.0.set(maker).is_err() {
            warn!("a maker of policy specs is already set: the second one is not taken");
        }
    }
}

impl PolicyLabelHost for Host {
    /// The settings' spec with `labels`. A refusal fails alone: one
    /// warning names the reason here, and the spec in force stays.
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

    /// The lent trees are put under the spec's document
    /// ([`LentTrees::under`]). A label whose spec is the first to read the
    /// prefixes sent to each worker gets the trees made there, as a
    /// classic registry builds that model's trees at its registration.
    fn before_apply(&self, document: PolicySpec, spec: &AppliedSpec) -> Option<PolicySpec> {
        let Maker { workers, trees, .. } = self.0.get()?;
        let reads = spec.needs().sent_prefixes;
        LentTrees::under(trees, document, reads, spec.block_size(), workers)
    }

    /// The worker lists are published again
    /// (`WorkerRegistry::publish_again`): no list keeps a value for each
    /// label that came and went.
    fn applied(&self, generation: u64, labels: usize) {
        if let Some(maker) = self.0.get() {
            maker.workers.publish_again();
        }
        info!(
            generation,
            labels, "A policy spec is in force with the policies the workers' labels name"
        );
    }

    /// The lent trees go back under the document they followed.
    fn stale(&self, followed: Option<PolicySpec>, refusal: &dyn fmt::Display) {
        let owner = self.0.get().and_then(|maker| maker.trees.get());
        if let (Some(document), Some(owner)) = (followed, owner) {
            owner.follow(document);
        }
        warn!("A policy spec built for a worker's policy label is not applied: {refusal}");
    }
}

/// The mark of a cut behind a model's id in a log line that writes its
/// first 64 characters (`{model:.64}`): a worker names its model, so the id
/// is free text of unknown length.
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
