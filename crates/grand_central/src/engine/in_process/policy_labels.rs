//! A worker's `policy` label at a host that decides in its own process.
//!
//! A host's classic registry builds a policy object of its own for a model
//! whose first worker names one by its `policy` label. Where the engine
//! places every request no policy object is built. The label names the
//! policy that places the model's single requests in the policy spec in
//! force, and this table puts that spec in force ([`PolicyLabels`]).
//!
//! The registration that finds a model undecided decides it, whatever the
//! worker's role, as a classic registry's first registration does. Its
//! word stands until no worker of the host serves the model: a later
//! registration's label changes nothing. A registration that carries no
//! label decides too, and so does one whose label names no policy.
//!
//! A decided label that names a policy is handed to the host's maker of
//! specs, with every label that stands ([`PolicyLabelHost::respec`]). Its model
//! then runs a profile of its own, as a classic registry builds it an
//! object of its own. A label that names the settings' own policy is
//! handed too: its model's profile holds the settings' options.
//!
//! The spec the host makes is put in force on the running engine
//! ([`InProcess::apply`]). A label that is refused fails alone: the
//! standing spec stays and the registration goes on. It is not built again
//! while the model is served: the model's next first registration decides
//! anew.
//!
//! The table writes no log line, as nothing of the engine in a host's
//! process does. The host says a refusal and a spec in force in its own
//! words, where the table calls it ([`PolicyLabelHost`]).

use std::{collections::BTreeMap, fmt};

use parking_lot::Mutex;

use super::InProcess;
use crate::{
    document::{
        spec::{AppliedSpec, PolicySpec, PRESETS},
        RoutingSettings,
    },
    engine::view::Phase,
};

/// What the table of the workers' labels asks of its host
/// ([`PolicyLabels`]): the maker of the specs, and the host's own steps
/// around an apply. Every call is made under the table's lock.
pub trait PolicyLabelHost {
    /// The checked spec the host runs with `labels`, numbered
    /// `generation`: the spec's document with its checked form. The labels
    /// map a model's exact id to the name of a policy's preset. `added` is
    /// the model and the preset of the registration that brings a label,
    /// and `None` for a build behind a model's last worker.
    ///
    /// `None` where the host makes no spec: it holds no maker, or its
    /// builder or its check refused the labels. The host says which.
    fn respec(
        &self,
        labels: &BTreeMap<String, String>,
        generation: u64,
        added: Option<(&str, &str)>,
    ) -> Option<(PolicySpec, AppliedSpec)>;

    /// Called ahead of the apply of `spec`, the checked form of
    /// `document`: the host puts what it lends the engine under the
    /// document. It answers the document that stood there before, where
    /// one did: a refused apply hands it back ([`Self::stale`]).
    fn before_apply(&self, document: PolicySpec, spec: &AppliedSpec) -> Option<PolicySpec>;

    /// The engine took the spec numbered `generation`, built of `labels`
    /// labels. The host publishes its worker lists again here: each list
    /// that stands holds a value of the spec before in its cell, and one
    /// published again stands beside an empty cell.
    fn applied(&self, generation: u64, labels: usize);

    /// The engine refused the apply, in the words of `refusal`. `followed`
    /// is what [`Self::before_apply`] answered: the host puts what it
    /// lends back under it.
    fn stale(&self, followed: Option<PolicySpec>, refusal: &dyn fmt::Display);
}

/// What the deciding registration of a model said.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Decided {
    /// The preset its label named, the settings' own policy's too. `None`
    /// for no label and for a name that is no policy's.
    preset: Option<&'static str>,
    /// Whether the label is in the spec in force: it is handed again with
    /// every later build. False for a registration that named no policy,
    /// for a label the host made no spec of, and for one whose apply the
    /// engine refused.
    stands: bool,
}

/// The models a registration decided, over the host the specs of their
/// labels are made and put in force through.
///
/// One lock holds the decisions, and it is held across a build and an
/// apply: two registrations of one model decide in turn, and the second
/// finds the model decided. The lock's order is this lock first, then the
/// engine's own lock of an apply. Nothing takes them the other way round:
/// the engine calls no code of its host under its lock but the host's
/// reads of its workers. The host's calls are made under this lock too
/// ([`PolicyLabelHost`]), so no caller of the table holds a guard the host takes
/// in one of them.
#[derive(Debug, Default)]
pub struct PolicyLabels<H> {
    decided: Mutex<BTreeMap<String, Decided>>,
    host: H,
}

impl<H> PolicyLabels<H> {
    /// A table with no model decided, over `host`.
    #[must_use]
    pub fn new(host: H) -> Self {
        Self {
            decided: Mutex::default(),
            host,
        }
    }
}

impl<H: PolicyLabelHost> PolicyLabels<H> {
    /// The table's host.
    #[inline]
    pub fn host(&self) -> &H {
        &self.host
    }

    /// A worker of `model` registered, with `hint` as its `policy` label.
    /// Where the model is undecided this registration decides it, and a
    /// label that names a policy is built into the spec and put in force
    /// on `engine`. The settings' own policy is one: its label gives the
    /// model a profile of its own too.
    ///
    /// Answers whether a spec was put in force: the caller then reads again
    /// what it keeps of the spec.
    pub fn registered(&self, engine: &InProcess, model: &str, hint: Option<&str>) -> bool {
        let mut decided = self.decided.lock();
        if decided.contains_key(model) {
            return false;
        }
        let preset = hint.and_then(policy_named);
        let (stands, applied) = match preset {
            Some(preset) => self.put_in_force(engine, &decided, Some((model, preset))),
            None => (false, false),
        };
        decided.insert(model.to_owned(), Decided { preset, stands });
        applied
    }

    /// No worker of the host serves `model` any more: its decision goes
    /// with its last worker, and where its label stood in the spec, the
    /// spec is built without it and put in force on `engine`.
    ///
    /// Answers whether a spec was put in force.
    pub fn unserved(&self, engine: &InProcess, model: &str) -> bool {
        let mut decided = self.decided.lock();
        match decided.remove(model) {
            Some(was) if was.stands => self.put_in_force(engine, &decided, None).1,
            _ => false,
        }
    }

    /// Whether `hint`, a worker's `policy` label, names what places
    /// `model`'s single requests under the spec in force on `engine`.
    ///
    /// Under the spec the settings mean, a model whose label stands is
    /// placed by a profile of its own, named for the label's policy and
    /// the model ([`RoutingSettings::label_profile`]). Every other model
    /// is placed by the settings' own policy, `own`.
    ///
    /// One label stands with no profile of its own: `own` for a model
    /// whose id no binding names alone. The main profile places that
    /// model, under the policy its label names.
    ///
    /// So a label names what places its model where it names the policy
    /// that stands for the model, or `own` for a model none stands for.
    /// Beside a `supplied` spec the profile's name alone is read: the
    /// label names what places the model where the profile that places it
    /// bears the policy's name. False for a name that is no policy's, and
    /// where the spec binds no single request of the model.
    pub fn places(
        &self,
        engine: &InProcess,
        model: &str,
        hint: &str,
        own: &str,
        supplied: bool,
    ) -> bool {
        let Some(named) = policy_named(hint) else {
            return false;
        };
        // Held across the read of the spec: no label's spec is put in force
        // between the two reads.
        let decided = self.decided.lock();
        let Some(placing) = engine.placing_profile(model) else {
            return false;
        };
        if supplied {
            return placing == named;
        }
        match decided.get(model) {
            Some(Decided {
                preset: Some(preset),
                stands: true,
            }) => {
                let own_profile = RoutingSettings::label_profile(preset, model);
                named == *preset && (*preset == own || placing == own_profile)
            }
            _ => named == own,
        }
    }

    /// Builds the spec of the labels that stand in `decided`, with `added`
    /// (a model and the preset its label named) where a registration brings
    /// one, and puts it in force on `engine`. The spec takes the number
    /// behind the standing one.
    ///
    /// Answers two words: whether the labels stand in the spec in force
    /// behind the call, and whether a spec was put in force. Neither where
    /// the host makes no spec, nor where the engine refuses the apply. A
    /// spec that says what the standing one says is not put in force: a
    /// label that binds nothing there costs no stage its state.
    ///
    /// The host is called ahead of the apply
    /// ([`PolicyLabelHost::before_apply`]), so what it lends stands under the
    /// spec's document when a request builds a table behind the apply.
    /// Behind a refused apply the host puts it back
    /// ([`PolicyLabelHost::stale`]). A table built between the two reads what
    /// the host lends under that document ahead of its force, and behind
    /// a refused apply it keeps it until its next build.
    fn put_in_force(
        &self,
        engine: &InProcess,
        decided: &BTreeMap<String, Decided>,
        added: Option<(&str, &'static str)>,
    ) -> (bool, bool) {
        let mut labels: BTreeMap<String, String> = decided
            .iter()
            .filter(|(_, decided)| decided.stands)
            .filter_map(|(model, decided)| Some((model.clone(), decided.preset?.to_owned())))
            .collect();
        if let Some((model, preset)) = added {
            labels.insert(model.to_owned(), preset.to_owned());
        }
        let standing = engine.spec();
        let next = standing.generation().saturating_add(1);
        let Some((document, spec)) = self.host.respec(&labels, next, added) else {
            return (false, false);
        };
        if spec.digest() == standing.digest() {
            return (true, false);
        }
        let followed = self.host.before_apply(document, &spec);
        match engine.apply(spec) {
            Ok(()) => {
                self.host.applied(next, labels.len());
                (true, true)
            }
            Err(refusal) => {
                self.host.stale(followed, &refusal);
                (false, false)
            }
        }
    }
}

impl InProcess {
    /// The name of the profile that places `model`'s single requests under
    /// the spec in force. `None` where that spec binds no single request
    /// of the model.
    pub fn placing_profile(&self, model: &str) -> Option<String> {
        let spec = self.spec();
        let (_, profile) = spec.engine().profile_for(model, Phase::Single)?;
        Some(profile.name.clone())
    }
}

/// The policy `hint` names, as the name of its preset. The name is read
/// in lower case, equal to a preset's name or to it without its
/// underscores, as a classic registry reads a label's spelling. `None` for
/// a name that is no policy's.
fn policy_named(hint: &str) -> Option<&'static str> {
    let hint = hint.to_lowercase();
    PRESETS
        .into_iter()
        .find(|name| hint == *name || hint == name.replace('_', ""))
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/policy_labels/tests.rs"]
mod tests;
