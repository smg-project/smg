//! An audit's document: the standing spec with another spec's profiles
//! beside its bindings as shadows.
//!
//! An apply in audit mode hands over a spec that is to serve no request
//! yet. The door composes it into the standing one ([`composed`]): the
//! standing spec as it stands, and beside each binding whose twin in the
//! audited spec names another profile, that profile copied in under a name
//! of the audit's own ([`AUDIT_PREFIX`]) and named as the binding's shadow.
//! The live decisions stay the standing spec's, and each shadow's word
//! beside them is counted by its binding.
//!
//! A twin is the binding at the same place. It states the standing
//! binding's fields as they stand and differs in its profiles alone. The
//! two specs state every other block alike (`view`, `index`, `signals`,
//! `admissions`, `plans`, `explain`), and each `plugins` entry both name:
//! an audit changes nothing of the live decisions. A `plugins` entry is
//! the one thing an audit adds beside its profiles, where a copied profile
//! names it.
//!
//! A profile the audited spec states for itself runs as the shadow of a
//! binding that names it for its live decisions, and nowhere else. One
//! that no binding names so, or that a canary or a binding's own shadow
//! names, refuses the audit by its name: an audit leaves no change out in
//! silence.
//!
//! The composed document is its own mark ([`marked`]): it is an audit's
//! where a binding's shadow names a profile under the audit's prefix. No
//! document an operator hands this build writes a profile under that
//! prefix ([`kept_names`]). A record of an older build may: a spec store's
//! file whose binding names such a profile as its shadow bears the mark
//! from this build's start on, until another spec is enforced, and the
//! next audit replaces that shadow. An audit over a standing audit starts
//! from the standing spec less the first audit ([`base`]): its shadows,
//! its profiles, and the `plugins` entries they alone named.
//!
//! That base is the document a file holds where an audit runs beside the
//! file's own. Every pass of a composed document takes the base by its
//! digests ([`based`]), and a controller under a file holds its file to
//! them ([`Base`]).
//!
//! The door writes the composed spec out as YAML ([`written`]): the one
//! place this crate writes a spec as text. What it writes reads back to the
//! digest of what was composed, which the door holds its write to.

use std::{borrow::Cow, collections::BTreeMap};

use serde_json::{Map, Value};

use super::{reader::over_bound, SpecRejected};
use crate::document::spec::{BindingSpec, Digest, PolicySpec, ProfileSpec, ShadowSpec, SpecError};

/// What the name of each profile an audit adds begins with: `audit/` and
/// then the profile's name in the audited spec.
const AUDIT_PREFIX: &str = "audit/";

const KEPT_NAME: &str =
    "a profile name under `audit/` is kept for the profiles an audit adds: write another name";
const BLOCK: &str =
    "an audit runs beside the standing spec's own blocks: write this one as the standing spec states it";
const PLACES: &str =
    "an audit writes one binding for each binding of the standing spec, in its order";
const TWIN: &str =
    "an audit's binding differs from the standing spec's binding at its place in its profiles alone";
const OWN_SHADOW: &str =
    "the standing binding names a shadow of its own, and a binding takes one: an audit adds none beside it";
const ENCODE: &str = "the encode side takes no shadow: an audit runs no other encode profile";
const PLUGIN: &str = "an audit names a plugin of the standing spec as the standing spec states it";
const NOTHING: &str = "an audit whose profiles are the standing spec's shadows nothing";
const BESIDE: &str =
    "a canary or a shadow of the standing spec names this profile, and an audit runs no other in their place: write it as the standing spec states it";
const UNRUN: &str =
    "no binding names this profile for its live decisions, so an audit runs it nowhere: write it as the standing spec states it, or leave it out";

/// An audit's refusal at `path`.
fn refused(path: impl Into<String>, reason: &'static str) -> SpecRejected {
    SpecRejected::Audit {
        path: path.into(),
        reason,
    }
}

/// Refuses `spec` by the first profile it writes under the audit's prefix
/// ([`AUDIT_PREFIX`]). Every document an operator hands over passes here:
/// a file's, an apply's in each mode and a dry run's. A document this door
/// composed does not, nor one a record states: a start's, a rollback's, a
/// followed generation's and a pushed one's.
pub(super) fn kept_names(spec: &PolicySpec) -> Result<(), SpecError> {
    let kept = spec
        .profiles
        .keys()
        .find(|name| name.starts_with(AUDIT_PREFIX));
    match kept {
        Some(name) => Err(SpecError::Reserved {
            path: format!("profiles.{name}"),
            reason: KEPT_NAME,
        }),
        None => Ok(()),
    }
}

/// Whether `shadow` names a profile an audit added.
fn of_an_audit(shadow: &ShadowSpec) -> bool {
    match shadow {
        ShadowSpec::Profile(name) => name.starts_with(AUDIT_PREFIX),
        ShadowSpec::Sides(sides) => sides.values().any(|name| name.starts_with(AUDIT_PREFIX)),
    }
}

/// Whether `spec` is an audit's composed document: a binding's shadow
/// names a profile under the audit's prefix.
pub(super) fn marked(spec: &PolicySpec) -> bool {
    let mut shadows = spec.bindings.iter().filter_map(|b| b.shadow.as_ref());
    shadows.any(of_an_audit)
}

/// Whether `profile` names `stage` under `filter`, `score` or `pick`.
fn names(profile: &ProfileSpec, stage: &str) -> bool {
    profile.filter.iter().any(|filter| filter.name() == stage)
        || profile.score.iter().any(|scorer| scorer.name() == stage)
        || profile.pick.name() == stage
}

/// `standing` less the audit it holds: the shadows that name an audit's
/// profiles, those profiles, and the `plugins` entries no profile left
/// names. A spec that holds no audit is itself: its validator refuses an
/// entry no profile names.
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

/// The binding a spec of one profile decides by where it writes none: that
/// profile bound to every request, as its validator builds it.
fn built(spec: &PolicySpec) -> BindingSpec {
    BindingSpec {
        profile: spec.profiles.keys().next().cloned(),
        ..BindingSpec::default()
    }
}

/// The bindings `spec` decides by: the ones it writes, or where it writes
/// none the one its validator builds ([`built`]).
fn bindings(spec: &PolicySpec) -> Cow<'_, [BindingSpec]> {
    if !spec.bindings.is_empty() {
        return Cow::Borrowed(&spec.bindings);
    }
    Cow::Owned(vec![built(spec)])
}

/// An audit's base by its digests: the document a file holds where the
/// audit runs beside the file's own.
///
/// A composed spec writes its bindings out ([`bindings`]). A spec of one
/// profile that writes no binding, and that spec with the binding its
/// validator builds written out ([`built`]), compose into one spec. So
/// where the base's one binding is that binding, a file may hold either
/// spec, and the base has two digests.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "Only a controller's door holds a file to an audit's base."
    )
)]
pub(crate) struct Base {
    /// The base as the composed spec writes its bindings.
    written: Digest,
    /// The base with no binding written, where a spec of one profile may
    /// write none.
    bare: Option<Digest>,
}

impl Base {
    /// Whether a document of `digest` is this base.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn is(&self, digest: Digest) -> bool {
        self.written == digest || self.bare == Some(digest)
    }
}

/// The base of `spec` by its digests ([`Base`]) where `spec` is an audit's
/// composed document ([`marked`]), and none for any other spec.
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

/// The blocks an audit reads for itself: the generation, which the door
/// reads, the plugins, which are held alike entry by entry, and the
/// profiles and the bindings, which an audit is read for.
const READ_APART: [&str; 4] = ["generation", "plugins", "profiles", "bindings"];

/// The keys under a block as a spec writes it, where the block is keyed.
/// A block the spec leaves out is read as one with no key, `none`.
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

/// Refuses an audited spec by the first block it states unlike the
/// standing one, as a document names the block, with the key under it
/// that differs where the block is keyed. Every block is the standing
/// spec's alone to state but the ones an audit reads for itself
/// ([`READ_APART`]), and a `plugins` entry both specs name is stated
/// alike.
///
/// The two specs are compared as they write themselves, block by block
/// in a document's order. So a block the spec gains later is held here
/// by its name, with no line of this function changed.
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

/// The first field of `twin`, beside its profiles, that differs from the
/// standing binding's, as a document names the field. A plan left out is
/// the plan of one profile.
fn differs(stands: &BindingSpec, twin: &BindingSpec) -> Option<&'static str> {
    // Every field by its name and no rest: a field added later does not
    // build until an audit compares it or leaves it out by name.
    let BindingSpec {
        matcher,
        profile: _,
        plan,
        profiles: _,
        overload,
        routing_key,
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
        ("overload", *overload != twin.overload),
        ("routing_key", *routing_key != twin.routing_key),
        ("sessions", *sessions != twin.sessions),
        ("shadow", *shadow != twin.shadow),
        ("canary", *canary != twin.canary),
        ("override", *profile_override != twin.profile_override),
        ("admission", *admission != twin.admission),
    ];
    let mut fields = fields.into_iter();
    fields.find_map(|(field, differs)| differs.then_some(field))
}

/// The profiles a binding names for its live decisions, by side: `single`
/// for a binding of one profile, however it writes it.
fn sides(binding: &BindingSpec) -> BTreeMap<&str, &str> {
    match &binding.profile {
        Some(name) => BTreeMap::from([("single", name.as_str())]),
        None => {
            let sides = binding.profiles.iter();
            sides
                .map(|(side, name)| (side.as_str(), name.as_str()))
                .collect()
        }
    }
}

/// The profiles a binding names beside the ones of its live decisions:
/// its canary's and its own shadow's.
fn beside(binding: &BindingSpec) -> impl Iterator<Item = &String> {
    let canary = binding.canary.iter().flat_map(|canary| {
        let one = Some(&canary.profile);
        one.into_iter().chain(canary.profiles.values())
    });
    let shadow = binding.shadow.iter().flat_map(|shadow| match shadow {
        ShadowSpec::Profile(name) => vec![name],
        ShadowSpec::Sides(sides) => sides.values().collect(),
    });
    canary.chain(shadow)
}

/// The sides of `twin` whose profile is another than the standing
/// binding's, by what the two profiles state: each side with its
/// profile's name in the audited spec.
fn due(
    stands: (&BindingSpec, &BTreeMap<String, ProfileSpec>),
    twin: (&BindingSpec, &BTreeMap<String, ProfileSpec>),
) -> Vec<(String, String)> {
    let live = sides(stands.0);
    let tried = sides(twin.0).into_iter().filter(|(side, name)| {
        let was = live.get(side).and_then(|name| stands.1.get(*name));
        was != twin.1.get(*name)
    });
    tried
        .map(|(side, name)| (side.to_owned(), name.to_owned()))
        .collect()
}

/// The spec an audit of `audited` writes over `standing`: the standing
/// spec, less an audit it holds, with a shadow beside each binding whose
/// twin names another profile. Both specs passed their validator. The
/// result did not: its write does, and refuses what a shadow cannot do in
/// this build.
///
/// A copied profile stands under the audit's prefix and its own name in
/// the audited spec, once, however many bindings it shadows. A binding of
/// one profile names it as its `shadow`. A pair names its shadows by side,
/// for the sides that differ.
///
/// # Errors
///
/// [`SpecRejected::Audit`], by the first path that keeps the audit from
/// running beside the standing spec: a block beside the profiles and the
/// bindings that the two state unlike, a plugin both name and state unlike,
/// bindings that are not the standing ones place by place, a binding that
/// differs in more than its profiles, a standing binding that names a
/// shadow of its own where the audit's is due, an encode side that
/// differs, a profile of the audit's own that no binding names for its
/// live decisions or that a canary or a shadow names, and an audit that
/// differs in no profile.
pub(super) fn composed(
    standing: &PolicySpec,
    audited: &PolicySpec,
) -> Result<PolicySpec, SpecRejected> {
    let mut composed = base(standing);
    blocks_alike(&composed, audited)?;
    let mut written = bindings(&composed).into_owned();
    let twins = bindings(audited);
    if written.len() != twins.len() {
        return Err(refused("bindings", PLACES));
    }
    let mut shadowed = false;
    for (index, (stands, twin)) in written.iter_mut().zip(twins.iter()).enumerate() {
        let at = |field: &str| format!("bindings[{index}].{field}");
        if let Some(field) = differs(stands, twin) {
            return Err(refused(at(field), TWIN));
        }
        let due = due((stands, &composed.profiles), (twin, &audited.profiles));
        if due.is_empty() {
            continue;
        }
        if stands.shadow.is_some() {
            return Err(refused(at("shadow"), OWN_SHADOW));
        }
        if due.iter().any(|(side, _)| side == "encode") {
            return Err(refused(at("profiles.encode"), ENCODE));
        }
        let mut shadow = BTreeMap::new();
        for (side, name) in due {
            let Some(profile) = audited.profiles.get(&name) else {
                continue;
            };
            // An entry both specs name is stated alike: the one this
            // profile names is added where the standing spec has none.
            for (plugin, entry) in &audited.plugins {
                if names(profile, plugin) {
                    let stated = composed.plugins.entry(plugin.clone());
                    stated.or_insert_with(|| entry.clone());
                }
            }
            let copy = format!("{AUDIT_PREFIX}{name}");
            composed.profiles.insert(copy.clone(), profile.clone());
            shadow.insert(side, copy);
        }
        stands.shadow = match shadow.remove("single") {
            Some(single) => Some(ShadowSpec::Profile(single)),
            None => Some(ShadowSpec::Sides(shadow)),
        };
        shadowed = true;
    }
    // A profile the audit states for itself runs as the shadow of a
    // binding that names it for its live decisions, and nowhere else. One
    // under a new name that states what the standing side states is the
    // standing profile again, and runs as it ran.
    let live: Vec<&str> = twins
        .iter()
        .flat_map(|twin| sides(twin).into_values())
        .collect();
    let aside: Vec<&String> = twins.iter().flat_map(beside).collect();
    for (name, profile) in &audited.profiles {
        if composed.profiles.get(name) == Some(profile) {
            continue;
        }
        if aside.contains(&name) {
            return Err(refused(format!("profiles.{name}"), BESIDE));
        }
        if !live.contains(&name.as_str()) {
            return Err(refused(format!("profiles.{name}"), UNRUN));
        }
    }
    if !shadowed {
        return Err(refused("bindings", NOTHING));
    }
    composed.bindings = written;
    Ok(composed)
}

/// `composed` as the document an audit writes: YAML, under the line
/// `number`, the generation its write mints, with the digest of what was
/// composed. The line is no claim: the write reads the document as its own
/// and mints the number again.
///
/// # Errors
///
/// [`SpecRejected::AuditTooLarge`] where the text is over the bound a
/// source hands over: the standing spec and the audit's profiles are one
/// document.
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
