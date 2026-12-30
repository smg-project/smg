//! A binding's `shadow`: sets of workers of their own that each get a copy of the binding's requests.

#[cfg(feature = "in-process")]
use std::sync::Arc;

use super::{check_unique, selector, At, Deferred};
#[cfg(feature = "in-process")]
use crate::document::spec::{BindingSpec, Digest, ExplainSpec, ProfileNames};
use crate::document::spec::{Match, Override, PlanName, PolicySpec, SpecError};

const NOT_SENT_HERE: &str = "sending a request's copy to other workers";
const PAIRED: &str = "a `shadow` under a plan of several sides";
const BESIDE_A_CANARY: &str = "a canary beside a `shadow`";
const BESIDE_A_NAME: &str = "a request that names its profile beside a `shadow`";
const BESIDE_A_MATCH: &str = "a match by more than the model in a document with a `shadow`";
const APART: &str = "a set of workers apart from that set's: the two lists must give one key two different values, as `lane=live` and `lane=trial` do";
const ONE_VALUE: &str = "a list that a worker can carry whole: it has one value of a key";

/// Whether no worker carries both sets: it holds one value of a key, and they ask for two.
fn apart(one: &[String], other: &[String]) -> bool {
    let valued = |label| match selector(label) {
        (key, Some(value)) => Some((key, value)),
        (_, None) => None,
    };
    let mut one = one.iter().filter_map(|label| valued(label));
    one.any(|(key, value)| {
        let mut other = other.iter().filter_map(|label| valued(label));
        other.any(|(named, asked)| named == key && asked != value)
    })
}

pub(super) fn check_shadows(
    spec: &PolicySpec,
    sent_here: bool,
    deferred: &mut Deferred,
) -> Result<(), SpecError> {
    let at = |index: usize| At::new(format!("bindings[{index}]"));
    let bindings = || spec.bindings.iter().enumerate();
    for (index, binding) in bindings() {
        if binding.shadow.is_empty() {
            continue;
        }
        let own = at(index);
        if !sent_here {
            deferred.note(own.field("shadow"), NOT_SENT_HERE);
        }
        if binding.plan.unwrap_or_default() != PlanName::Single {
            deferred.note(own.field("shadow"), PAIRED);
        }
        if binding.canary.is_some() {
            deferred.note(own.field("canary"), BESIDE_A_CANARY);
        }
        if binding.profile_override == Override::Allowed {
            deferred.note(own.field("override"), BESIDE_A_NAME);
        }
        for (set, shadow) in binding.shadow.iter().enumerate() {
            let own = own.sub(&format!("shadow[{set}]"));
            if !(1..=100).contains(&shadow.percent) {
                return Err(own.bad("percent", shadow.percent, "between 1 and 100"));
            }
            if shadow.labels.is_empty() {
                return Err(own.bad("labels", "[]", "a list of one label or more"));
            }
            let path = own.field("labels");
            check_unique(&shadow.labels, &path)?;
            for (entry, label) in shadow.labels.iter().enumerate() {
                if !spec.view.labels.contains(label) {
                    let (path, name) = (format!("{path}[{entry}]"), label.clone());
                    return Err(SpecError::LabelNotListed { path, name });
                }
            }
            if apart(&shadow.labels, &shadow.labels) {
                return Err(own.bad("labels", format!("{:?}", shadow.labels), ONE_VALUE));
            }
            let live = bindings().map(|(index, live)| (at(index), &live.labels));
            let earlier = binding.shadow[..set].iter().enumerate();
            let earlier = earlier.map(|(set, other)| {
                let other_at = at(index).sub(&format!("shadow[{set}]"));
                (other_at, &other.labels)
            });
            for (other_at, labels) in live.chain(earlier) {
                if !apart(labels, &shadow.labels) {
                    let labels = format!("{labels:?} beside {path} = {:?}", shadow.labels);
                    return Err(other_at.bad("labels", labels, APART));
                }
            }
        }
    }
    let shadowed = spec
        .bindings
        .iter()
        .any(|binding| !binding.shadow.is_empty());
    for (index, live) in bindings().filter(|_| shadowed) {
        let mut by_model = Match::default();
        by_model.model.clone_from(&live.matcher.model);
        if live.matcher != by_model {
            deferred.note(at(index).field("match"), BESIDE_A_MATCH);
        }
    }
    Ok(())
}

#[cfg(feature = "in-process")]
impl PolicySpec {
    /// The documents of the engines that place the copies: one for each place in the longest
    /// `shadow`, over the sets at that place. None holds a live binding or an admission: its engine
    /// can pick no live worker, and a copy waits nowhere and is charged to nobody. Validate each as
    /// it is: written out and read again, it no longer says whose it is.
    pub fn for_copies(&self) -> impl Iterator<Item = Self> + '_ {
        let sets = self.copied_sets();
        (0..).map_while(move |set| self.for_copies_at(set, &sets))
    }

    fn for_copies_at(&self, set: usize, sets: &Arc<[Vec<String>]>) -> Option<Self> {
        let copied = |binding: &BindingSpec| {
            let labels = binding.shadow.get(set)?.labels.clone();
            Some(BindingSpec {
                labels,
                shadow: Vec::new(),
                compare: None,
                admission: None,
                ..binding.clone()
            })
        };
        let bindings: Vec<_> = self.bindings.iter().filter_map(copied).collect();
        // What no copy is placed by is left out, so an edit of it leaves this document as it is.
        let mut read = (!bindings.is_empty()).then(|| self.clone())?;
        read.profiles.retain(|name, _| {
            let names = bindings.iter().flat_map(|binding| &binding.profile);
            names.flat_map(ProfileNames::names).any(|own| own == name)
        });
        read.sessions.retain(|name, _| {
            bindings
                .iter()
                .any(|own| own.sessions.as_ref() == Some(name))
        });
        read.plugins.retain(|name, _| {
            read.profiles.values().any(|profile| {
                profile.filter.iter().any(|stage| stage.name() == name)
                    || profile.score.iter().any(|stage| stage.name() == name)
                    || profile.pick.name() == name
            })
        });
        Some(Self {
            for_copies: Arc::clone(sets),
            bindings,
            admissions: Default::default(),
            tenants: Default::default(),
            explain: ExplainSpec::default(),
            ..read
        })
    }

    /// The labels of each set in a `shadow`, once where several bindings name it.
    fn copied_sets(&self) -> Arc<[Vec<String>]> {
        let sets = self.bindings.iter().flat_map(|binding| &binding.shadow);
        let mut sets: Vec<_> = sets.map(|set| set.labels.clone()).collect();
        sets.sort_unstable();
        sets.dedup();
        sets.into()
    }
}

/// What an engine reads of the `shadow`s of its document.
#[cfg(feature = "in-process")]
#[derive(Debug, Default)]
pub(crate) struct Copied {
    /// The bindings with a `shadow`, each by its place, with the share of each of its sets.
    pub(crate) shares: Vec<(u32, Vec<u8>)>,
    /// The labels of each set of the operator's document, each once.
    pub(crate) sets: Arc<[Vec<String>]>,
    /// Of `sets`, where there are any.
    pub(crate) digest: Option<Digest>,
}

#[cfg(feature = "in-process")]
impl Copied {
    /// A document for the copies names the sets of the one it is made from, and copies no request
    /// again.
    pub(crate) fn by(document: &PolicySpec) -> Self {
        let shares = (0..).zip(&document.bindings).filter_map(|(at, binding)| {
            let shares: Vec<_> = binding.shadow.iter().map(|set| set.percent).collect();
            (!shares.is_empty()).then_some((at, shares))
        });
        let sets = if document.for_copies.is_empty() {
            document.copied_sets()
        } else {
            Arc::clone(&document.for_copies)
        };
        Self {
            shares: shares.collect(),
            digest: (!sets.is_empty()).then(|| Digest::of(format!("{sets:?}").as_bytes())),
            sets,
        }
    }
}

#[cfg(test)]
#[cfg(feature = "in-process")]
#[path = "../../../../tests/unit/document/spec/validate/copies/tests.rs"]
mod tests;
