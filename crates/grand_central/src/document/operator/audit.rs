//! An audit leaves live decisions to the standing spec. In a successful audit, [`composed`]
//! adds a shadow where a binding's profile or its name differs. Pairs get shadows only on
//! the sides that differ. Shadow decisions count per binding.
//! Each audit starts from [`base`] so it replaces any previous audit.

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
};

use serde_json::{Map, Value};

use super::{reader::over_bound, SpecRejected};
use crate::document::spec::{
    BindingSpec, Digest, PolicySpec, ProfileNames, ProfileSpec, ShadowSpec, SpecError, AUDIT_PREFIX,
};

const BLOCK: &str =
    "an audit runs beside the standing spec's own blocks: write this one as the standing spec states it";
const PLACES: &str =
    "an audit writes one binding for each binding of the standing spec, in its order";
const TWIN: &str =
    "an audit's binding differs from the standing spec's binding at its place in its profiles alone";
const OWN_SHADOW: &str =
    "the standing binding names a shadow of its own, and a binding takes one: an audit adds none beside it";
const ENCODE: &str =
    "the encode side takes no shadow: an audit runs the standing encode profile under its name";
const PLUGIN: &str = "an audit names a plugin of the standing spec as the standing spec states it";
const NOTHING: &str = "an audit whose profiles are the standing spec's shadows nothing";
const BESIDE: &str =
    "a canary or a shadow of the standing spec names this profile, and an audit runs no other in their place: write it as the standing spec states it";
const UNRUN: &str =
    "no binding names this profile for its live decisions, so an audit runs it nowhere: write it as the standing spec states it, or leave it out";

fn refused(path: impl Into<String>, reason: &'static str) -> SpecRejected {
    SpecRejected::Audit {
        path: path.into(),
        reason,
    }
}

fn of_an_audit(shadow: &ShadowSpec) -> bool {
    match shadow {
        ShadowSpec::Profile(name) => name.starts_with(AUDIT_PREFIX),
        ShadowSpec::Sides(sides) => sides.values().any(|name| name.starts_with(AUDIT_PREFIX)),
    }
}

/// A binding shadow under [`AUDIT_PREFIX`] marks an audit. [`PolicySpec::writes_no_audit_profile`]
/// bars such profile names in operator input. An older store record may contain such a shadow.
/// It counts as an audit from startup until another spec is enforced. The next audit replaces it.
pub(super) fn marked(spec: &PolicySpec) -> bool {
    let mut shadows = spec.bindings.iter().filter_map(|b| b.shadow.as_ref());
    shadows.any(of_an_audit)
}

fn names(profile: &ProfileSpec, stage: &str) -> bool {
    profile.filter.iter().any(|filter| filter.name() == stage)
        || profile.score.iter().any(|scorer| scorer.name() == stage)
        || profile.pick.name() == stage
}

/// Remove audit shadows, all profiles under the audit prefix and any plugins left unused.
/// Validation rejects unused plugins, so pruning plugins leaves an unaudited spec intact.
fn base(standing: &PolicySpec) -> PolicySpec {
    let mut base = standing.clone();
    for binding in &mut base.bindings {
        if binding.shadow.as_ref().is_some_and(of_an_audit) {
            binding.shadow = None;
        }
    }
    base.profiles
        .retain(|name, _| !name.starts_with(AUDIT_PREFIX));
    let profiles = &base.profiles;
    base.plugins
        .retain(|plugin, _| profiles.values().any(|profile| names(profile, plugin)));
    base
}

/// For a spec with one profile and no bindings, match the validator's implicit binding
/// to every single-worker request.
fn built(spec: &PolicySpec) -> BindingSpec {
    BindingSpec {
        profile: spec.profiles.keys().next().cloned().map(ProfileNames::One),
        ..BindingSpec::default()
    }
}

fn bindings(spec: &PolicySpec) -> Cow<'_, [BindingSpec]> {
    if !spec.bindings.is_empty() {
        return Cow::Borrowed(&spec.bindings);
    }
    Cow::Owned(vec![built(spec)])
}

/// The controller checks its file against the base with explicit bindings (`written`).
/// If the base has one profile and only the binding from [`built`], omitting it (`bare`)
/// yields the same composition, so either digest matches.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "Only a controller's door holds a file to an audit's base."
    )
)]
pub(crate) struct Base {
    written: Digest,
    bare: Option<Digest>,
}

impl Base {
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn is(&self, digest: Digest) -> bool {
        self.written == digest || self.bare == Some(digest)
    }
}

/// Only a [`marked`] spec has audit base digests ([`Base`]).
pub(super) fn based(spec: &PolicySpec) -> Result<Option<Base>, SpecError> {
    if !marked(spec) {
        return Ok(None);
    }
    let mut stripped = base(spec);
    let written = stripped.digest()?;
    let mut bare = None;
    if stripped.profiles.len() == 1 && stripped.bindings == [built(&stripped)] {
        stripped.bindings.clear();
        bare = Some(stripped.digest()?);
    }
    Ok(Some(Base { written, bare }))
}

/// The document manager checks generation separately. [`composed`] sets the rules for
/// shared plugins, profiles and bindings.
const READ_APART: [&str; 4] = ["generation", "plugins", "profiles", "bindings"];

/// Treat an omitted block as an empty map when locating a differing key.
fn keyed<'a>(
    block: Option<&'a Value>,
    none: &'a Map<String, Value>,
) -> Option<&'a Map<String, Value>> {
    match block {
        Some(Value::Object(keys)) => Some(keys),
        Some(_) => None,
        None => Some(none),
    }
}

/// Compare serialized blocks in document order so new blocks must also match unless listed
/// in [`READ_APART`]. Report the first mismatch by block and, if a key differs, by key.
fn blocks_alike(stands: &PolicySpec, audited: &PolicySpec) -> Result<(), SpecRejected> {
    let written = |spec: &PolicySpec| match serde_json::to_value(spec) {
        Ok(Value::Object(blocks)) => Ok(blocks),
        Ok(_) => Err(SpecRejected::Faulted("a spec writes no blocks".to_owned())),
        Err(unwritten) => Err(SpecRejected::Faulted(unwritten.to_string())),
    };
    let (standing, twin) = (written(stands)?, written(audited)?);
    let none = Map::new();
    let mut blocks = standing.keys().chain(twin.keys());
    let unlike = blocks.find_map(|block| {
        let (here, there) = (standing.get(block), twin.get(block));
        if here == there || READ_APART.contains(&block.as_str()) {
            return None;
        }
        let keys = keyed(here, &none).zip(keyed(there, &none));
        let key = keys.and_then(|(here, there)| {
            let mut keys = here.keys().chain(there.keys());
            keys.find(|key| here.get(*key) != there.get(*key))
        });
        Some(key.map_or_else(|| block.clone(), |key| format!("{block}.{key}")))
    });
    if let Some(path) = unlike {
        return Err(refused(path, BLOCK));
    }
    // A plugin runs under one entry, whichever profile names it.
    for (name, entry) in &audited.plugins {
        if stands
            .plugins
            .get(name)
            .is_some_and(|stated| stated != entry)
        {
            return Err(refused(format!("plugins.{name}"), PLUGIN));
        }
    }
    Ok(())
}

/// Report the first differing field outside `profile` by its document name.
/// An omitted plan means `single`.
fn differs(stands: &BindingSpec, twin: &BindingSpec) -> Option<&'static str> {
    // Keep this exhaustive so every new field requires an explicit comparison or exclusion.
    let BindingSpec {
        matcher,
        profile: _,
        plan,
        labels,
        overload,
        sessions,
        shadow,
        canary,
        profile_override,
        admission,
    } = stands;
    let fields = [
        ("match", *matcher != twin.matcher),
        (
            "plan",
            plan.unwrap_or_default() != twin.plan.unwrap_or_default(),
        ),
        ("labels", *labels != twin.labels),
        ("overload", *overload != twin.overload),
        ("sessions", *sessions != twin.sessions),
        ("shadow", *shadow != twin.shadow),
        ("canary", *canary != twin.canary),
        ("override", *profile_override != twin.profile_override),
        ("admission", *admission != twin.admission),
    ];
    let mut fields = fields.into_iter();
    fields.find_map(|(field, differs)| differs.then_some(field))
}

fn sides(binding: &BindingSpec) -> BTreeMap<&str, &str> {
    match &binding.profile {
        Some(ProfileNames::One(name)) => BTreeMap::from([("single", name.as_str())]),
        Some(named @ ProfileNames::Sides(_)) => named.sides().collect(),
        None => BTreeMap::new(),
    }
}

fn beside(binding: &BindingSpec) -> impl Iterator<Item = &str> {
    let canary = binding.canary.iter();
    let canary = canary.flat_map(|canary| canary.profile.names());
    let shadow = binding.shadow.iter().flat_map(|shadow| match shadow {
        ShadowSpec::Profile(name) => vec![name.as_str()],
        ShadowSpec::Sides(sides) => sides.values().map(String::as_str).collect(),
    });
    canary.chain(shadow)
}

/// Both inputs must pass validation. Validate the result on write to catch unsupported shadows.
/// Bindings share one prefixed copy per shadowed profile name. Add missing plugins it names.
///
/// # Errors
///
/// [`SpecRejected::Audit`] names the first path that prevents composition with the base.
/// - A block outside [`READ_APART`] differs or the specs disagree on a shared plugin.
/// - Binding counts differ or bindings at the same position differ outside `profile`.
/// - A binding needing an audit shadow already has one of its own, or the encode side changes.
/// - A new or changed profile in `audited` has no live binding or a canary or shadow names it.
///   Report the profile by name so the audit cannot silently skip it.
/// - No binding changes a profile or its name.
pub(super) fn composed(
    standing: &PolicySpec,
    audited: &PolicySpec,
) -> Result<PolicySpec, SpecRejected> {
    use crate::document::Override;

    let mut composed = base(standing);
    blocks_alike(&composed, audited)?;
    let mut written = bindings(&composed).into_owned();
    let twins = bindings(audited);
    if written.len() != twins.len() {
        return Err(refused("bindings", PLACES));
    }
    let mut live = BTreeSet::new();
    let mut retained = BTreeSet::new();
    let mut shadowed = false;
    for (index, (stands, twin)) in written.iter_mut().zip(twins.iter()).enumerate() {
        let at = |field: &str| format!("bindings[{index}].{field}");
        if let Some(field) = differs(stands, twin) {
            return Err(refused(at(field), TWIN));
        }
        let before = sides(stands);
        let mut due = BTreeMap::new();
        for (side, name) in sides(twin) {
            live.insert(name);
            let prior = before.get(side).copied();
            if prior == Some(name) {
                retained.insert(name);
            }
            let stood = prior.and_then(|prior| composed.profiles.get(prior));
            // A renamed side too, so this document promoted names each side as the audit does.
            if prior != Some(name) || stood != audited.profiles.get(name) {
                due.insert(side, name);
            }
        }
        if due.is_empty() {
            continue;
        }
        if stands.shadow.is_some() {
            return Err(refused(at("shadow"), OWN_SHADOW));
        }
        if due.contains_key("encode") {
            return Err(refused(at("profile.encode"), ENCODE));
        }
        let mut shadow = BTreeMap::new();
        for (side, name) in due {
            let Some(profile) = audited.profiles.get(name) else {
                continue;
            };
            for (plugin, entry) in &audited.plugins {
                if names(profile, plugin) {
                    let stated = composed.plugins.entry(plugin.clone());
                    stated.or_insert_with(|| entry.clone());
                }
            }
            let copy = format!("{AUDIT_PREFIX}{name}");
            composed.profiles.insert(copy.clone(), profile.clone());
            shadow.insert(side.to_owned(), copy);
        }
        stands.shadow = match shadow.remove("single") {
            Some(single) => Some(ShadowSpec::Profile(single)),
            None => Some(ShadowSpec::Sides(shadow)),
        };
        shadowed = true;
    }
    let aside: BTreeSet<_> = twins.iter().flat_map(beside).collect();
    let overrides = written.iter().any(|binding| {
        binding.profile_override == Override::Allowed
            && binding.shadow.as_ref().is_some_and(of_an_audit)
    });
    for (name, profile) in &audited.profiles {
        if composed.profiles.get(name) != Some(profile) {
            if aside.contains(name.as_str()) {
                return Err(refused(format!("profiles.{name}"), BESIDE));
            }
            if !live.contains(name.as_str()) {
                return Err(refused(format!("profiles.{name}"), UNRUN));
            }
        }
        // A name no binding keeps in place can be an override.
        if overrides && !retained.contains(name.as_str()) && !aside.contains(name.as_str()) {
            composed
                .profiles
                .entry(format!("{AUDIT_PREFIX}{name}"))
                .or_insert_with(|| profile.clone());
        }
    }
    if !shadowed {
        return Err(refused("bindings", NOTHING));
    }
    composed.bindings = written;
    Ok(composed)
}

/// Only here does the crate serialize a spec as text. The write must read the YAML back
/// with the same digest and assign the generation again. `number` makes no generation claim.
///
/// # Errors
///
/// [`SpecRejected::AuditTooLarge`] if the composed YAML exceeds the source document size limit.
pub(super) fn written(
    mut composed: PolicySpec,
    number: u64,
) -> Result<(Vec<u8>, Digest), SpecRejected> {
    composed.generation = number;
    let digest = composed.digest()?;
    let text = serde_yaml::to_string(&composed)
        .map_err(|unwritten| SpecRejected::Faulted(unwritten.to_string()))?;
    match over_bound(text.as_bytes()) {
        Some(len) => Err(SpecRejected::AuditTooLarge(len)),
        None => Ok((text.into_bytes(), digest)),
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/document/operator/audit/tests.rs"]
mod tests;
