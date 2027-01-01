//! A binding's `shadow`: a set of workers of its own that gets a copy of the binding's requests.

use super::{check_unique, selector, At, Deferred};
#[cfg(feature = "in-process")]
use crate::document::spec::{BindingSpec, CopySpec, Digest, ExplainSpec, ProfileNames};
use crate::document::spec::{Match, Override, PlanName, PolicySpec, SpecError};

const NOT_SENT_HERE: &str = "sending a request's copy to other workers";
const PAIRED: &str = "a `shadow` under a plan of several sides";
const BESIDE_A_CANARY: &str = "a canary beside a `shadow`";
const BESIDE_A_NAME: &str = "a request that names its profile beside a `shadow`";
const BESIDE_A_MATCH: &str = "a match by more than the model in a document with a `shadow`";
const APART: &str = "a set of workers apart from that `shadow`'s: the two lists must give one key two different values, as `lane=live` and `lane=trial` do";
const SHARE: &str =
    "a share from 1 to 100: a `shadow` with no `labels` writes this, or `live_workers` where its binding has none either";
const ONE_AMOUNT: &str = "written alone: a `shadow` has a `percent` or `live_workers`";
const LIVE_BY_LABELS: &str = "a `shadow` with `live_workers` on a binding with `labels`";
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
    (sent_here, asks_controller): (bool, bool),
    deferred: &mut Deferred,
) -> Result<(), SpecError> {
    let at = |index: usize| At::new(format!("bindings[{index}]"));
    let bindings = || spec.bindings.iter().enumerate();
    for (index, binding) in bindings() {
        let Some(shadow) = &binding.shadow else {
            continue;
        };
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
        let own = own.sub("shadow");
        if let Some(percent) = shadow.percent.filter(|share| !(1..=100).contains(share)) {
            return Err(own.bad("percent", percent, "between 1 and 100"));
        }
        if let Some(count) = shadow.live_workers {
            if shadow.percent.is_some() {
                return Err(own.bad("live_workers", count, ONE_AMOUNT));
            }
            if count == 0 {
                return Err(own.bad("live_workers", count, "1 or more"));
            }
            if !binding.labels.is_empty() {
                deferred.note(own.field("live_workers"), LIVE_BY_LABELS);
            }
        }
        if shadow.labels.is_empty() {
            if shadow.percent.is_none() && shadow.live_workers.is_none() {
                return Err(own.bad("percent", "null", SHARE));
            }
            if asks_controller {
                deferred.note(at(index).field("shadow"), "a `shadow` with no `labels`");
            }
            continue;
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
        for (index, live) in bindings() {
            if !apart(&live.labels, &shadow.labels) {
                let labels = format!("{:?} beside {path} = {:?}", live.labels, shadow.labels);
                return Err(at(index).bad("labels", labels, APART));
            }
        }
    }
    let shadowed = spec.bindings.iter().any(|binding| binding.shadow.is_some());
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
    /// The document of the engine that places the copies, or `None` where no binding has a
    /// `shadow`. It holds no live binding, and no admission, so a copy waits nowhere and is charged
    /// to nobody. Validate it as it is: written out and read again, it no longer says whose it is.
    #[must_use]
    pub fn for_copies(&self) -> Option<Self> {
        let copied = |binding: &BindingSpec| {
            let labels = binding.shadow.as_ref()?.labels.clone();
            Some(BindingSpec {
                labels,
                shadow: None,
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
            for_copies: true,
            bindings,
            admissions: Default::default(),
            tenants: Default::default(),
            explain: ExplainSpec::default(),
            ..read
        })
    }

    /// The bindings with a `shadow`, each by its place, and a digest of the sets of workers named
    /// by `labels`. The copies' own document names the same sets by its bindings' `labels`, and
    /// copies no request again: its share is 0.
    pub(crate) fn copied_bindings(&self) -> (Vec<(u32, CopySpec)>, Option<Digest>) {
        let own = |binding: &BindingSpec| CopySpec {
            labels: binding.labels.clone(),
            percent: Some(0),
            live_workers: None,
        };
        let copied = |(at, binding): (u32, &BindingSpec)| {
            let own = self.for_copies.then(|| own(binding));
            Some((at, own.or_else(|| binding.shadow.clone())?))
        };
        let copied: Vec<_> = (0..).zip(&self.bindings).filter_map(copied).collect();
        let sets = copied.iter().map(|(_, shadow)| &shadow.labels);
        let sets: Vec<_> = sets.filter(|labels| !labels.is_empty()).collect();
        let sets = (!sets.is_empty()).then(|| Digest::of(format!("{sets:?}").as_bytes()));
        (copied, sets)
    }
}

#[cfg(test)]
#[cfg(feature = "in-process")]
#[path = "../../../../tests/unit/document/spec/validate/copies/tests.rs"]
mod tests;
