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

    /// The lent trees are put under the spec's document ([`trees_under`]).
    /// A label whose spec is the first to read the prefixes sent to each
    /// worker gets the trees made there, as a classic registry builds that
    /// model's trees at its registration.
    fn before_apply(&self, document: PolicySpec, spec: &AppliedSpec) -> Option<PolicySpec> {
        let Maker { workers, trees, .. } = self.0.get()?;
        trees_under(trees, workers, document, spec)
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

    /// The lent trees go back under the document they followed
    /// ([`trees_back`]).
    fn stale(&self, followed: Option<PolicySpec>, refusal: &dyn fmt::Display) {
        if let Some(maker) = self.0.get() {
            trees_back(&maker.trees, followed);
        }
        warn!("A policy spec built for a worker's policy label is not applied: {refusal}");
    }
}

/// Puts the lent trees of `trees` under `document`, the document of `spec`,
/// ahead of the spec's apply, and answers the document they followed
/// before, where an owner of the trees stood ([`LentTrees::under`]). Where
/// none stands and the spec reads the prefixes sent to each worker, the
/// owner is made under the document, over `workers`.
///
/// It is the first of the three steps a spec takes with it where this
/// gateway puts it in force behind its start, whoever made the spec: a
/// worker's label, whose steps the table calls ([`Host`]), or the
/// gateway's controller, whose pushed spec the registry puts in force
/// (`PolicyRegistry::put_pushed`). The three steps:
///
/// 1. The lent trees go under the spec's document ahead of the apply,
///    here, and back under the one they followed where the engine refuses
///    the apply ([`trees_back`]).
/// 2. The worker lists are published again behind the apply
///    (`WorkerRegistry::publish_again`): each list that stands holds a
///    value of the spec before in its cell.
/// 3. The registry stores again the answers it keeps of the spec in force
///    (`PolicyRegistry::read_spec_again`).
pub(crate) fn trees_under(
    trees: &OnceLock<Arc<LentTrees>>,
    workers: &WorkerRegistry,
    document: PolicySpec,
    spec: &AppliedSpec,
) -> Option<PolicySpec> {
    let reads = spec.needs().sent_prefixes;
    LentTrees::under(trees, document, reads, spec.block_size(), workers)
}

/// Puts the lent trees of `trees` back under `followed`, the document they
/// followed ahead of an apply the engine refused ([`trees_under`]'s
/// answer). Nothing is done where no owner stood ahead of that apply.
pub(crate) fn trees_back(trees: &OnceLock<Arc<LentTrees>>, followed: Option<PolicySpec>) {
    if let (Some(document), Some(owner)) = (followed, trees.get()) {
        owner.follow(document);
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
