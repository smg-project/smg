//! Validation of a [`PolicySpec`]: the checks of the view, the index map,
//! the signals, the plugins, the sessions rules and each binding with its
//! rules, and the document's four
//! functions that run them and build the engine: [`PolicySpec::validate`],
//! [`PolicySpec::validate_with`], [`PolicySpec::validate_in`] and
//! [`PolicySpec::built`]. The checks of one profile's stages are in
//! [`profile`].

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::Arc,
};

use self::{
    admission::{check_admissions, check_admissions_alike, check_binding_admission, Host},
    overload::check_overload_filters,
    profile::{accounting_of, check_own_rings, check_profile},
};
use super::{
    selector, Admission, Assignment, BindingSpec, Bounds, CanarySpec, HashDepth, HashDepths,
    HeaderMatch, IndexKind, IndexSpec, KeySourceSpec, NamedPlugin, Needs, OverloadSpec, Override,
    PlanName, PluginFailure, PolicySpec, PrioritySpec, ProfileNames, ProfileSpec, RoutingKeySpec,
    SessionsSpec, ShadowSpec, SignalSpec, SpecError, ViewSpec, API_VERSION, DENIED_HEADERS,
    DENIED_KEY_HEADERS, KEY_BYTES, MAX_BLOCK_HASHES, MAX_CLIENT_SOURCES, MAX_ENGINES, MAX_HEADERS,
    MAX_KEY_BYTES, MAX_KEY_SOURCES, MAX_LABELS, MAX_PRIORITY_VALUES, MAX_SIGNALS, MAX_SIGNAL_NAME,
    MAX_SIGNAL_UNIT, MAX_ZONES, SIDES, STOCK,
};
use crate::{
    document::spec::routing_key::{BindingSources, KeySources, ISSUED_BYTES},
    engine::{
        decision::KEPT,
        framework::{
            BesideAPair, Binding, CanaryBy, CountedRings, Engine, HeaderAsked, HoldersNamed, Plan,
            RequestMatch, RingRead, Tenant,
        },
        sticky_sessions::{SessionRule, SessionSides},
        view::MAX_LOAD_REPORT_AGE_MS,
    },
    load::{
        load_report_reader::LoadReportReader,
        signals::{column_named, SignalColumn},
    },
    stages::{
        cost_terms::{signal_named, CostTerm},
        registry::{Callers, PluginHold, StageKind, StageRegistry},
    },
};

mod admission;
#[cfg(feature = "in-process")]
mod load_limits;
mod overload;
mod profile;
mod refusal;

/// A field path under construction, for the messages.
struct At(String);

impl At {
    fn new(path: impl Into<String>) -> Self {
        Self(path.into())
    }

    fn field(&self, name: &str) -> String {
        format!("{}.{name}", self.0)
    }

    fn sub(&self, name: &str) -> Self {
        Self(self.field(name))
    }

    fn bad(&self, name: &str, value: impl fmt::Display, reason: &'static str) -> SpecError {
        SpecError::BadField {
            path: self.field(name),
            value: value.to_string(),
            reason,
        }
    }

    /// A written number passes `ok`, or is refused for `reason`.
    fn number<T: Copy + fmt::Display>(
        &self,
        name: &str,
        value: Option<T>,
        ok: fn(T) -> bool,
        reason: &'static str,
    ) -> Result<(), SpecError> {
        match value {
            Some(v) if !ok(v) => Err(self.bad(name, v, reason)),
            _ => Ok(()),
        }
    }

    /// A written count is above zero.
    fn nonzero<T>(&self, name: &str, value: Option<T>) -> Result<(), SpecError>
    where
        T: Copy + Default + PartialEq + fmt::Display,
    {
        match value {
            Some(v) if v == T::default() => Err(self.bad(name, v, "above zero")),
            _ => Ok(()),
        }
    }
}

fn above_zero(v: f32) -> bool {
    v.is_finite() && v > 0.0
}

fn at_or_above_zero(v: f32) -> bool {
    v.is_finite() && v >= 0.0
}

fn unit_interval(v: f32) -> bool {
    v.is_finite() && (0.0..=1.0).contains(&v)
}

fn at_least_one<T: Into<f64>>(v: T) -> bool {
    let v: f64 = v.into();
    v.is_finite() && v >= 1.0
}

/// The matcher understands an id, `prefix*`, `*suffix` and `*`; any other
/// star would match only its literal self.
fn glob_ok(model: &str) -> bool {
    let stars = model.matches('*').count();
    !model.is_empty()
        && (stars == 0 || (stars == 1 && (model.starts_with('*') || model.ends_with('*'))))
}

/// A lowercase header name outside the deny-lists.
fn check_header_name(name: &str, path: String, denied: &[&str]) -> Result<(), SpecError> {
    check_header_outside(name, path, &DENIED_HEADERS, denied)
}

/// A lowercase header name outside `stock` and the host's own `denied`.
fn check_header_outside(
    name: &str,
    path: String,
    stock: &[&str],
    denied: &[&str],
) -> Result<(), SpecError> {
    let token =
        |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b"!#$%&'*+-.^_`|~".contains(&b);
    if name.is_empty() || !name.bytes().all(token) {
        return Err(SpecError::BadField {
            path,
            value: name.to_string(),
            reason: "a lowercase header name",
        });
    }
    if stock.contains(&name) || denied.iter().any(|d| d.eq_ignore_ascii_case(name)) {
        return Err(SpecError::DeniedHeader {
            path,
            name: name.to_string(),
        });
    }
    Ok(())
}

/// Each name once.
fn check_unique<'a>(
    names: impl IntoIterator<Item = &'a String>,
    path: &str,
) -> Result<(), SpecError> {
    let mut seen = BTreeSet::new();
    for name in names {
        if !seen.insert(name.as_str()) {
            return Err(SpecError::Duplicate {
                path: path.to_string(),
                name: name.clone(),
            });
        }
    }
    Ok(())
}

fn check_view(view: &ViewSpec, denied: &[&str]) -> Result<(), SpecError> {
    let at = At::new("view");
    if view.headers.len() > MAX_HEADERS {
        return Err(SpecError::TooManyHeaders {
            count: view.headers.len(),
            max: MAX_HEADERS,
        });
    }
    for (i, header) in view.headers.iter().enumerate() {
        check_header_name(header, format!("view.headers[{i}]"), denied)?;
    }
    check_unique(&view.headers, "view.headers")?;
    check_priority(&view.priority)?;
    at.nonzero("block_size", view.block_size)?;
    at.number(
        "max_report_age_ms",
        view.max_report_age_ms,
        |ms| (1..=u64::from(MAX_LOAD_REPORT_AGE_MS)).contains(&ms),
        "a whole number from 1 to 3599999",
    )?;
    if view.boundaries.first() == Some(&0) {
        return Err(SpecError::BadField {
            path: "view.boundaries[0]".to_string(),
            value: "0".to_string(),
            reason: "above zero",
        });
    }
    for (i, pair) in view.boundaries.windows(2).enumerate() {
        if let [low, high] = pair {
            if low >= high {
                return Err(SpecError::BadField {
                    path: format!("view.boundaries[{}]", i + 1),
                    value: high.to_string(),
                    reason: "above the boundary before it",
                });
            }
        }
    }
    at.nonzero("max_block_hashes", Some(view.max_block_hashes))?;
    if view.max_block_hashes > MAX_BLOCK_HASHES {
        return Err(at.bad(
            "max_block_hashes",
            view.max_block_hashes,
            "at most 8190, the hashes one Decide frame carries",
        ));
    }
    check_list(&view.labels, "view.labels", MAX_LABELS)?;
    for (i, label) in view.labels.iter().enumerate() {
        let (key, value) = selector(label);
        if key.is_empty() || value == Some("") {
            return Err(SpecError::BadField {
                path: format!("view.labels[{i}]"),
                value: format!("{label:?}"),
                reason: "a label key or `key=value` with no empty side",
            });
        }
    }
    check_list(&view.zones, "view.zones", MAX_ZONES)?;
    // The list's key in a document: a document that wrote the key's first
    // name, `engines`, is refused by the key that took its place.
    check_list(&view.engines, "view.runtimes", MAX_ENGINES)?;
    match &view.routing_key {
        Some(block) => check_routing_key(block, denied, &at.sub("routing_key")),
        None => Ok(()),
    }
}

/// The checks of `view.priority`: a header name by the rules of
/// `view.headers`, and at most [`MAX_PRIORITY_VALUES`] values, none empty
/// and each once. A value is taken as a request's header is read: trimmed,
/// and with no regard to ASCII case.
///
/// The names that a host keeps to itself are asked of the header where a
/// document reads it ([`PolicySpec::built`]): the unwritten name stands in
/// every document, and one that reads no priority reads no header.
fn check_priority(priority: &PrioritySpec) -> Result<(), SpecError> {
    check_header_name(&priority.header, "view.priority.header".to_owned(), &[])?;
    let path = "view.priority.values";
    if priority.values.len() > MAX_PRIORITY_VALUES {
        return Err(SpecError::TooManyListed {
            path,
            count: priority.values.len(),
            max: MAX_PRIORITY_VALUES,
        });
    }
    let mut read = BTreeSet::new();
    for value in priority.values.keys() {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            return Err(SpecError::BadField {
                path: path.to_owned(),
                value: format!("{value:?}"),
                reason: "a value of the header, of one character or more once trimmed",
            });
        }
        if !read.insert(trimmed.to_ascii_lowercase()) {
            return Err(SpecError::Duplicate {
                path: path.to_owned(),
                name: value.clone(),
            });
        }
    }
    Ok(())
}

/// A list the view declares: at most `max` entries, none empty, each once.
fn check_list(list: &[String], path: &'static str, max: usize) -> Result<(), SpecError> {
    if list.len() > max {
        return Err(SpecError::TooManyListed {
            path,
            count: list.len(),
            max,
        });
    }
    if let Some(i) = list.iter().position(String::is_empty) {
        return Err(SpecError::BadField {
            path: format!("{path}[{i}]"),
            value: "\"\"".to_string(),
            reason: "a name",
        });
    }
    check_unique(list, path)
}

fn check_index(index: &BTreeMap<String, IndexSpec>, view: &ViewSpec) -> Result<(), SpecError> {
    for (model, spec) in index {
        // The key's path is built at a refusal alone: a key that passes
        // formats nothing.
        let at = || At::new(format!("index.{model}"));
        if !glob_ok(model) {
            return Err(SpecError::BadField {
                path: at().0,
                value: model.clone(),
                reason: "an id, `prefix*`, `*suffix` or `*`",
            });
        }
        let counts = [
            ("ttl_s", u64::from(spec.ttl_s)),
            ("max_size", spec.max_size),
            ("sweep_s", u64::from(spec.sweep_s)),
        ];
        if let Some((name, zero)) = counts.into_iter().find(|(_, count)| *count == 0) {
            return Err(at().bad(name, zero, "above zero"));
        }
        if spec.kind == IndexKind::Hash && view.boundaries.is_empty() {
            return Err(SpecError::HashIndexNeedsBoundaries {
                model: model.clone(),
            });
        }
    }
    match overlap(index.keys()) {
        Some((first, second)) => Err(SpecError::IndexOverlap {
            first: first.clone(),
            second: second.clone(),
        }),
        None => Ok(()),
    }
}

/// The form of a signal's name, which an admission's name takes too.
const SIGNAL_NAME_FORM: &str =
    "a lower-case name of letters, digits and underscores, at most 63 bytes";

/// Whether `name` is written as a signal's name is ([`SIGNAL_NAME_FORM`]).
fn named_as_a_signal(name: &str) -> bool {
    let mut bytes = name.bytes();
    name.len() <= MAX_SIGNAL_NAME
        && bytes.next().is_some_and(|first| first.is_ascii_lowercase())
        && bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// The `signals` section's checks, each refused by its path: at most
/// [`MAX_SIGNALS`] names, each a lower-case identifier of at most 63
/// bytes, a unit of 1 to 31 ASCII characters with no space, and a maximum
/// age of 1 to 3,599,999 where one is written. A signal no stage reads is allowed: a host's own
/// stage may read it.
fn check_signals(signals: &BTreeMap<String, SignalSpec>) -> Result<(), SpecError> {
    if signals.len() > MAX_SIGNALS {
        return Err(SpecError::TooManyListed {
            path: "signals",
            count: signals.len(),
            max: MAX_SIGNALS,
        });
    }
    for (name, spec) in signals {
        if !named_as_a_signal(name) {
            return Err(SpecError::BadField {
                path: "signals".to_owned(),
                value: name.clone(),
                reason: SIGNAL_NAME_FORM,
            });
        }
        // The key's path is built at a refusal alone.
        let at = || At::new(format!("signals.{name}"));
        let visible = spec.unit.bytes().all(|b| b.is_ascii_graphic());
        if spec.unit.is_empty() || spec.unit.len() > MAX_SIGNAL_UNIT || !visible {
            return Err(at().bad(
                "unit",
                format!("{:?}", spec.unit),
                "a unit of 1 to 31 ASCII characters with no space",
            ));
        }
        match spec.max_age_ms {
            Some(0) => return Err(at().bad("max_age_ms", 0, "above zero")),
            Some(ms) if ms > MAX_LOAD_REPORT_AGE_MS => {
                return Err(at().bad("max_age_ms", ms, "a whole number from 1 to 3599999"));
            }
            _ => {}
        }
    }
    Ok(())
}

/// The document's signals, resolved once: one column a name, in name
/// order, so a name's place in the list is its column's number.
fn resolve_signals(signals: &BTreeMap<String, SignalSpec>) -> Arc<[SignalColumn]> {
    signals
        .iter()
        .zip(0u16..)
        .map(|((name, spec), column)| {
            SignalColumn::new(name, &spec.unit, column, spec.max_age_ms).across(spec.across_ranks)
        })
        .collect()
}

/// The `tenants` section's checks. Two are refused by the path `tenants`:
/// an id of at least one character, and at most [`super::MAX_TENANTS`] ids
/// beside the key `"*"`. An entry's `priority` above its cap is refused by
/// its own path ([`super::TenantSpec::cap`]). The priority that an entry reads
/// from the `"*"` entry is held to the cap of `"*"` alone: above the
/// entry's own cap it is cut, as a header's value is, so that a tenant
/// with a low cap need not restate it.
///
/// `told` says that the host states each request's tenant ([`Stated`]). A
/// section in which a named tenant's entry states a priority, its own or
/// its cap, is noted in `deferred` under any other host: there the engine
/// would read a fact it is not told. The entry of the key `"*"` reads no
/// tenant, and stands under every host. A section in which an entry
/// states a priority is noted in a build without the engine over worker
/// lists: that engine is the one that makes a request's priority. So is
/// a written `view.priority` there: no engine of that build reads a
/// request's header through the table, and none could hold a request to
/// the table's `default`. An entry that states none only lists its tenant
/// ([`check_tenants_listed`]), and every host takes it.
fn check_tenants(spec: &PolicySpec, told: bool, deferred: &mut Deferred) -> Result<(), SpecError> {
    let tenants = &spec.tenants;
    if tenants.contains_key("") {
        return Err(SpecError::BadField {
            path: "tenants".to_owned(),
            value: "\"\"".to_owned(),
            reason: "a tenant id",
        });
    }
    let every_other = tenants.get(super::EVERY_OTHER_TENANT);
    let named = tenants.len() - usize::from(every_other.is_some());
    if named > super::MAX_TENANTS {
        return Err(SpecError::TooManyListed {
            path: "tenants",
            count: named,
            max: super::MAX_TENANTS,
        });
    }
    let every_other = every_other.copied().unwrap_or_default();
    for (id, tenant) in tenants {
        let cap = tenant.cap(&every_other, spec.view.priority.default);
        if let Some(priority) = tenant.priority.filter(|priority| *priority > cap) {
            return Err(At::new(format!("tenants.{id}")).bad(
                "priority",
                priority,
                "at most the tenant's cap: the first written of its `max_priority`, that of `\"*\"` and `view.priority.default`",
            ));
        }
    }
    let stating = || {
        tenants
            .iter()
            .filter(|(_, tenant)| tenant.states_priority())
    };
    let of_a_tenant = stating().any(|(id, _)| id != super::EVERY_OTHER_TENANT);
    let read = cfg!(feature = "in-process") && (told || !of_a_tenant);
    if stating().next().is_some() && !read {
        deferred.note("tenants".to_owned(), "a tenant's priority");
    }
    if !cfg!(feature = "in-process") && !super::is_default(&spec.view.priority) {
        deferred.note("view.priority".to_owned(), "a request's priority");
    }
    Ok(())
}

/// Holds each tenant that a binding names to the document's `tenants`: the
/// one its `match` names, and each one its canary lists. The first that
/// the section does not list by its own id is refused by its path
/// ([`SpecError::TenantNotListed`]). The key `"*"` lists nobody: it stands
/// for the requests that no id of the section names. An empty id is left
/// to the field's own check.
fn check_tenants_listed(spec: &PolicySpec) -> Result<(), SpecError> {
    let listed = |id: &str| id != super::EVERY_OTHER_TENANT && spec.tenants.contains_key(id);
    for (index, binding) in spec.bindings.iter().enumerate() {
        let matched = binding.matcher.tenant.iter();
        let matched = matched.map(|id| (format!("bindings[{index}].match.tenant"), id));
        let canary = binding.canary.iter().flat_map(|canary| &canary.tenants);
        let canary = canary.enumerate();
        let canary = canary.map(|(at, id)| (format!("bindings[{index}].canary.tenants[{at}]"), id));
        for (path, id) in matched.chain(canary) {
            if !id.is_empty() && !listed(id) {
                let name = id.clone();
                return Err(SpecError::TenantNotListed { path, name });
            }
        }
    }
    Ok(())
}

/// What a term's written name reads: a field of this build, or a signal
/// the document declares.
enum Named {
    Field(CostTerm),
    Signal(SignalColumn),
}

/// The term `name` in the map `terms` of the stage at `at`. A name of the
/// signal family (`signal.<name>`) reads a signal the document declares,
/// and any other name a field of this build. A name that reads neither is
/// refused at the map, by the name as written.
fn named_term(
    signals: &[SignalColumn],
    at: &At,
    terms: &str,
    name: &str,
) -> Result<Named, SpecError> {
    match signal_named(name) {
        Some(signal) => column_named(signals, signal)
            .map(|column| Named::Signal(column.clone()))
            .ok_or_else(|| at.bad(terms, name, "a signal the document declares")),
        None => CostTerm::named(name)
            .map(Named::Field)
            .ok_or_else(|| at.bad(terms, name, "a field this build reads")),
    }
}

/// The first two keys that overlap, in the keys' order: the first key with
/// a partner after it, and the first such partner. A `prefix*` and a
/// `*suffix` of one literal length overlap: they match a common model and
/// neither is the more specific, so the pair is refused.
///
/// Each key is read once, whatever their number. Only the first `prefix*`
/// and the first `*suffix` of a literal length can be that pair, so those
/// are what the pass keeps.
fn overlap<K: AsRef<str>>(keys: impl IntoIterator<Item = K>) -> Option<(K, K)> {
    // By literal length: the first key of each side, with its place.
    let mut firsts: BTreeMap<usize, [Option<(usize, K)>; 2]> = BTreeMap::new();
    for (place, key) in keys.into_iter().enumerate() {
        let Some((which, literal)) = side(key.as_ref()) else {
            continue;
        };
        let first = &mut firsts.entry(literal).or_insert([None, None])[which];
        if first.is_none() {
            *first = Some((place, key));
        }
    }
    firsts
        .into_values()
        .filter_map(|sides| match sides {
            [Some(prefix), Some(suffix)] if prefix.0 < suffix.0 => Some((prefix, suffix)),
            [Some(prefix), Some(suffix)] => Some((suffix, prefix)),
            _ => None,
        })
        .min_by_key(|(first, _)| first.0)
        .map(|((_, first), (_, second))| (first, second))
}

/// The side of a model a glob holds, 0 for `prefix*` and 1 for `*suffix`,
/// with its literal length. An id and `*` hold none.
fn side(glob: &str) -> Option<(usize, usize)> {
    match (glob.strip_suffix('*'), glob.strip_prefix('*')) {
        _ if glob == "*" => None,
        (Some(prefix), _) => Some((0, prefix.len())),
        (_, Some(suffix)) => Some((1, suffix.len())),
        _ => None,
    }
}

/// The first thing this build lacks on the validator's walk (profiles in
/// name order, then bindings in their order), kept until the whole
/// document's shape has been read: a shape error outranks it.
#[derive(Default)]
struct Deferred(Option<SpecError>);

impl Deferred {
    fn note(&mut self, path: String, what: &'static str) {
        if self.0.is_none() {
            self.0 = Some(SpecError::NotInBuild { path, what });
        }
    }
}

/// A plugin the document names, as its profiles' stages are built: the
/// failure word its entry writes, and this build's one hold on the plugin.
struct NamedHold {
    failure: PluginFailure,
    hold: Box<dyn PluginHold>,
}

/// The `plugins` block's checks, each refused by its path, and this build's
/// hold on each plugin the block names. A name is one the catalog holds a
/// loaded plugin under, and none the engine refuses requests under. A
/// profile names a plugin at one place, and some profile names each entry.
/// `closed` is refused for a plugin that a profile names as a scorer: a
/// scorer scores flat under either word, so the word would close nothing.
/// A plugin whose row lists lifecycle events is refused where the document
/// names it under `filter` alone: a filter's stage is told no event, so the
/// plugin would hear none of what its row lists. A plugin is refused at a
/// place of a kind it said it does not serve when it was loaded: every
/// decision there would take the failure word.
fn check_plugins<'a>(
    plugins: &'a BTreeMap<String, NamedPlugin>,
    profiles: &BTreeMap<String, ProfileSpec>,
    catalog: &StageRegistry,
) -> Result<BTreeMap<&'a str, NamedHold>, SpecError> {
    let mut holds = BTreeMap::new();
    for (name, entry) in plugins {
        let refused = |field, reason| SpecError::Plugin {
            name: name.clone(),
            field,
            reason,
        };
        let Some(hold) = catalog.plugin_hold(name) else {
            let reason = "no plugin of that name is loaded in this process";
            return Err(refused("", reason));
        };
        if KEPT.contains(&name.as_str()) {
            let reason =
                "a name the engine refuses requests under: load the plugin under another name";
            return Err(refused("", reason));
        }
        let (mut named, mut keeps, mut scores, mut picks) = (false, false, false, false);
        for (profile, p) in profiles {
            let at = |list: &str, i: usize| format!("profiles.{profile}.{list}[{i}]");
            let filters = p.filter.iter().enumerate();
            let filters = filters.filter(|(_, stage)| stage.name() == name);
            let scorers = p.score.iter().enumerate();
            let scorers = scorers.filter(|(_, stage)| stage.name() == name);
            let pick = (p.pick.name() == name).then(|| format!("profiles.{profile}.pick"));
            let mut places = filters
                .map(|(i, _)| at("filter", i))
                .chain(scorers.map(|(i, _)| at("score", i)))
                .chain(pick);
            named |= places.next().is_some();
            if let Some(path) = places.next() {
                let what = "a plugin at two places of one profile";
                return Err(SpecError::NotInBuild { path, what });
            }
            keeps |= p.filter.iter().any(|stage| stage.name() == name);
            scores |= p.score.iter().any(|stage| stage.name() == name);
            picks |= p.pick.name() == name;
        }
        if !named {
            return Err(refused("", "no profile names this plugin"));
        }
        if scores && entry.failure == PluginFailure::Closed {
            let reason = "a scorer's plugin scores flat when it fails; `closed` holds for a filter or a picker";
            return Err(refused(".failure", reason));
        }
        if hold.listens() && !(scores || picks) {
            let reason = "the plugin hears lifecycle events, and this spec names it under `filter` alone, where it is told none";
            return Err(refused("", reason));
        }
        // The plugin's own word at its load. A place of a kind it does not
        // serve would take the failure word at every decision.
        let places = [
            (
                keeps,
                StageKind::Filter,
                "the plugin said when it was loaded that it serves no filter, and this spec names it under `filter`",
            ),
            (
                scores,
                StageKind::Scorer,
                "the plugin said when it was loaded that it serves no scorer, and this spec names it under `score`",
            ),
            (
                picks,
                StageKind::Picker,
                "the plugin said when it was loaded that it serves no picker, and this spec names it under `pick`",
            ),
        ];
        for (named_there, kind, reason) in places {
            if named_there && !hold.serves(kind) {
                return Err(refused("", reason));
            }
        }
        let failure = entry.failure;
        holds.insert(name.as_str(), NamedHold { failure, hold });
    }
    Ok(holds)
}

/// What a document's stages are built from: the catalog that makes them,
/// the view's reading of a report, which a factory's build context hands
/// out, the document's signals, resolved, which it answers from, and the
/// plugins the document names.
#[derive(Clone, Copy)]
struct StageInputs<'a> {
    catalog: &'a StageRegistry,
    reports: LoadReportReader,
    signals: &'a [SignalColumn],
    plugins: &'a BTreeMap<&'a str, NamedHold>,
}

/// What a binding's checks read beside the binding.
struct BindingContext<'a> {
    index: usize,
    view: &'a ViewSpec,
    denied: &'a [&'a str],
    /// Profile name to its position in the document's map.
    profiles: &'a BTreeMap<&'a str, u16>,
    live_profiles: &'a BTreeSet<&'a str>,
    /// The profiles whose built picker leaves the placement to a sessions
    /// rule ([`Picker::by_assignment`](crate::engine::Picker::by_assignment)), by name.
    by_assignment: &'a [&'a str],
    /// What the host states of each request ([`Stated::by`]).
    stated: Stated,
    /// Whether a binding of the document matches by a fact of the request
    /// ([`matches_requests`]).
    matches_requests: bool,
    /// Whether the host hands the engine the profile a request names
    /// (`StageRegistry::naming_profiles`).
    names_profiles: bool,
    /// Whether the host issues session ids
    /// (`StageRegistry::issuing_session_ids`).
    issues_session_ids: bool,
    /// Whether the host holds a labelled binding's requests to the workers
    /// that carry its labels (`StageRegistry::holding_labels`).
    holds_labels: bool,
    /// What a host names the rows of each profile that reads who holds a
    /// prompt by, by the profile's place, in a document a binding of which
    /// matches by a fact of the request. No word in every other document.
    holders: &'a [Option<HoldersNamed>],
    /// How each profile that reads a hash ring reads it, by the profile's
    /// place, in a document a binding of which matches by a fact of the
    /// request. No word in every other document.
    rings: &'a [Option<RingRead>],
    /// Whether the host's requests state, on a lent ring, the places of
    /// the profile that decides them ([`states_deciding_places`]). One that
    /// does not states a request the places of its model's first profile
    /// that reads a ring. A host whose requests are made of frames does,
    /// among bindings: a frame's one list is the deciding profile's, its
    /// own binding's or the one its request names.
    states_deciding_places: bool,
    /// Whether the host hands a pair's decode decided again the pair's
    /// first decision ([`StageRegistry::following_first_decisions`]).
    follows_first_decisions: bool,
    /// The admissions the document lists, by name.
    admissions: &'a BTreeMap<String, Admission>,
    /// The sticky rules the document lists under `sessions`, by name.
    sessions: &'a BTreeMap<String, SessionsSpec>,
}

fn check_bounds<T>(bounds: &Bounds<T>, at: &At) -> Result<(), SpecError>
where
    T: Copy + PartialOrd + fmt::Display,
{
    match (bounds.min, bounds.max) {
        (None, None) => Err(SpecError::BadField {
            path: at.0.clone(),
            value: "{}".to_string(),
            reason: "a range with min, max or both",
        }),
        (Some(min), Some(max)) if min > max => Err(at.bad("min", min, "at or below max")),
        _ => Ok(()),
    }
}

/// A header match names an allow-listed header, and each of its values
/// once. The answer is the header's place in the view's list, as a
/// request's facts name it: a view lists [`MAX_HEADERS`] at the most.
fn check_header_match(
    header: &HeaderMatch,
    cx: &BindingContext<'_>,
    at: &At,
) -> Result<u8, SpecError> {
    check_header_name(&header.name, at.field("name"), cx.denied)?;
    check_unique(&header.values, &at.field("values"))?;
    header_place(cx.view, &header.name).ok_or_else(|| SpecError::HeaderNotAllowed {
        path: at.field("name"),
        name: header.name.clone(),
    })
}

/// The place of the header `name` in the view's list, where the view
/// lists it.
fn header_place(view: &ViewSpec, name: &str) -> Option<u8> {
    let mut listed = view.headers.iter().zip(0..=u8::MAX);
    listed.find_map(|(listed, place)| (listed.as_str() == name).then_some(place))
}

/// Checks the `match` of the binding `b`. The answer is what the binding
/// asks of a request beside its model, as the engine asks it
/// ([`Engine::match_requests`]). A range's bound left out stands at the end
/// of its numbers. A field this build does not hold is noted by its path
/// and asks nothing: the tenant under a host that states none, the
/// estimate under a host that takes none of a request of the binding's
/// plan ([`Stated::estimates_under`]), and the band in a build without the
/// `in-process` feature, which holds no table to cut it by.
fn check_matcher(
    b: &BindingSpec,
    cx: &BindingContext<'_>,
    at: &At,
    deferred: &mut Deferred,
) -> Result<RequestMatch, SpecError> {
    let m = &b.matcher;
    if !glob_ok(&m.model) {
        return Err(SpecError::BadModelGlob {
            index: cx.index,
            model: m.model.clone(),
        });
    }
    let at = at.sub("match");
    let mut asked = RequestMatch::default();
    if let Some(tenant) = &m.tenant {
        if tenant.is_empty() {
            return Err(at.bad("tenant", "\"\"", "a tenant id"));
        }
        if cx.stated.tenants {
            asked.tenant = Some(Tenant::of(tenant));
        } else {
            deferred.note(at.field("tenant"), "the tenant matcher");
        }
    }
    if let Some(priority) = &m.priority {
        check_bounds(priority, &at.sub("priority"))?;
        let least = priority.min.unwrap_or(i32::MIN);
        asked.priority = Some((least, priority.max.unwrap_or(i32::MAX)));
        // The engine over worker lists makes a request's priority and
        // cuts it to its tenant's cap. A build without it holds no table:
        // the match would read a number that no cap had cut.
        if !cfg!(feature = "in-process") {
            deferred.note(at.field("priority"), "the priority matcher");
        }
    }
    if let Some(header) = &m.header {
        let place = check_header_match(header, cx, &at.sub("header"))?;
        asked.header = Some(HeaderAsked::of(place, &header.values));
    }
    if let Some(prompt_tokens) = &m.prompt_tokens {
        check_bounds(prompt_tokens, &at.sub("prompt_tokens"))?;
        let least = prompt_tokens.min.unwrap_or(0);
        asked.prompt_size = Some((least, prompt_tokens.max.unwrap_or(u32::MAX)));
    }
    if let Some(uncached) = &m.uncached_tokens {
        check_bounds(uncached, &at.sub("uncached_tokens"))?;
        // The engine's own placing calls take the estimate, of a request
        // over any lists, and their catalog says so
        // (`StageRegistry::asking_by_placing_calls`). A host whose requests
        // are made of frames takes it of a single request's frame alone.
        // Under any other host no request states one: the field is
        // refused under every plan.
        if cx.stated.estimates_under(b.plan.unwrap_or_default()) {
            let least = uncached.min.unwrap_or(0);
            asked.uncached = Some((least, uncached.max.unwrap_or(u32::MAX)));
        } else {
            deferred.note(at.field("uncached_tokens"), "the uncached-tokens matcher");
        }
    }
    Ok(asked)
}

/// Checks the labels of the binding `b` (`labels`). The answer is the mask
/// the binding holds its workers to, as the engine keeps it
/// ([`Engine::hold_to_labels`]): for each entry, the bit of the selector
/// of the document's view that the entry writes to the letter. An entry
/// the view does not list is refused by its own path. Zero where the
/// binding lists none, and where this build does not hold the field
/// ([`labels_lack`]), which is noted by the field's path.
fn check_labels(
    b: &BindingSpec,
    cx: &BindingContext<'_>,
    at: &At,
    deferred: &mut Deferred,
) -> Result<u64, SpecError> {
    let labels = &b.labels;
    if labels.is_empty() {
        return Ok(0);
    }
    let path = at.field("labels");
    check_unique(labels, &path)?;
    if let Some(lacks) = labels_lack(cx.holds_labels) {
        deferred.note(path, lacks);
        return Ok(0);
    }
    let mut mask = 0_u64;
    for (entry, label) in labels.iter().enumerate() {
        // A view lists `MAX_LABELS` selectors at the most, a bit each.
        let listed = cx.view.labels.iter().position(|listed| listed == label);
        let Some(bit) = listed else {
            return Err(SpecError::LabelNotListed {
                path: format!("{path}[{entry}]"),
                name: label.clone(),
            });
        };
        mask |= 1 << bit;
    }
    Ok(mask)
}

/// What this build lacks for a binding that lists labels, as the refusal
/// prints it ahead of "is not in this build". `None` where the build holds
/// the field.
///
/// A host says on its catalog that it holds such a binding's requests to
/// the workers that carry the labels (`holds`). One that does not refuses
/// the field under every plan: it would place the binding's requests on
/// workers the binding leaves out.
///
/// The labels hold a list's workers, by that list's own places. A pair's
/// request is decided over two lists and an encode request's over three,
/// and the engine over worker lists holds each of them a list at a time.
/// So the field is every plan's.
fn labels_lack(holds: bool) -> Option<&'static str> {
    (!holds).then_some("holding a binding's workers to labels")
}

/// What a host states of each request, by the word of its catalog: a
/// binding matches by such a fact under a host that states it, and the
/// field is not in any other build.
#[derive(Clone, Copy)]
struct Stated {
    /// Each request's tenant ([`StageRegistry::stating_tenants`]).
    tenants: bool,
    /// Each request's estimated uncached tokens, which the engine's own
    /// placing calls take themselves
    /// (`StageRegistry::estimating_uncached_tokens`).
    estimates: bool,
    /// Whether the host's requests are made of frames
    /// ([`StageRegistry::states_places_by_frames`]). Such a host takes the
    /// estimate where it decides a frame, and of a single request's frame
    /// alone ([`Self::estimates_under`]).
    by_frames: bool,
}

impl Stated {
    /// What the host of `catalog` states.
    fn by(catalog: &StageRegistry) -> Self {
        Self {
            tenants: catalog.states_tenants(),
            estimates: catalog.estimates_uncached_tokens(),
            by_frames: catalog.states_places_by_frames(),
        }
    }

    /// Whether the host takes the estimate of a request that a binding of
    /// `plan` takes. The placing calls take it of a request over any
    /// lists. A host whose requests are made of frames takes it of a
    /// single request alone: no pair's frame and no encode request's is
    /// estimated where it is decided.
    fn estimates_under(self, plan: PlanName) -> bool {
        self.estimates && (!self.by_frames || plan == PlanName::Single)
    }
}

/// Asks a host's word on each caller the document names
/// ([`StageRegistry::resolving_callers`]): the bindings, binding by
/// binding in the document's order, then the ids of its `tenants` in
/// their order. The first one the host has no request of is refused, by
/// the field's path, its value and the host's reason. The key `"*"` of
/// `tenants` names no tenant, and is not asked.
///
/// A binding's tenants are asked: its match's, then each one its canary
/// lists. A binding of any plan is asked alike: a pair's request states
/// its caller as a single one does. A binding names a tenant that the
/// section lists, so the section's walk refuses a tenant that no binding
/// names.
///
/// Nothing of the document is checked yet where this is asked. It reads
/// the section's keys and two fields of a binding, and takes each as the
/// document wrote it.
fn check_callers(spec: &PolicySpec, callers: &dyn Callers) -> Result<(), SpecError> {
    let refused = |index: usize, field: &str, value: String, reason| SpecError::BadField {
        path: format!("bindings[{index}].{field}"),
        value,
        reason,
    };
    for (index, binding) in spec.bindings.iter().enumerate() {
        let matcher = &binding.matcher;
        let matched = matcher.tenant.iter().map(|id| ("match.tenant", id));
        let listed = binding.canary.iter().flat_map(|canary| &canary.tenants);
        for (field, tenant) in matched.chain(listed.map(|id| ("canary.tenants", id))) {
            if let Some(reason) = callers.tenant(tenant) {
                return Err(refused(index, field, tenant.clone(), reason));
            }
        }
    }
    let listed = spec.tenants.keys();
    for id in listed.filter(|id| *id != super::EVERY_OTHER_TENANT) {
        if let Some(reason) = callers.tenant(id) {
            return Err(SpecError::BadField {
                path: "tenants".to_owned(),
                value: id.clone(),
                reason,
            });
        }
    }
    Ok(())
}

/// Whether a binding of `bindings` matches by a fact of the request beside
/// its model and its phase: it states one of the five request fields
/// (`match.prompt_tokens`, `match.header`, `match.priority`, and under a
/// host that states the fact `match.tenant` and `match.uncached_tokens`).
/// A field its host does not state is refused by its own name
/// ([`check_matcher`]), ahead of what stands beside a match: a document
/// whose one such field is refused reads that refusal, not one of what
/// stands beside a match on an earlier binding.
fn matches_requests(bindings: &[BindingSpec], stated: Stated) -> bool {
    bindings.iter().any(|binding| {
        let m = &binding.matcher;
        let tenant = stated.tenants && m.tenant.is_some();
        let estimate = matches_estimate(binding, stated);
        m.prompt_tokens.is_some()
            || m.header.is_some()
            || m.priority.is_some()
            || tenant
            || estimate
    })
}

/// Whether `binding` matches by a request's estimated uncached tokens
/// (`match.uncached_tokens`), under a host that states the estimate for the
/// binding's plan ([`Stated::estimates_under`]): the one fact of
/// [`matches_requests`] that a request's decision takes for itself.
fn matches_estimate(binding: &BindingSpec, stated: Stated) -> bool {
    let plan = binding.plan.unwrap_or_default();
    stated.estimates_under(plan) && binding.matcher.uncached_tokens.is_some()
}

/// What this build lacks beside a binding that matches by a fact of the
/// request, as a refusal prints it behind the path of what the document
/// states: [`note_beside_request_match`] for a binding, and the profiles'
/// walk for a profile.
const SHADOW_BESIDE_A_REQUEST_MATCH: &str =
    "a shadow in a document that matches by a fact of the request";
const SHADOW_HOLDERS_BESIDE_A_REQUEST_MATCH: &str =
    "a shadow that reads who holds a prompt in a document that matches by a fact of the request";
const SECOND_RING_BESIDE_A_REQUEST_MATCH: &str =
    "a second profile that reads a hash ring in a document that matches by a fact of the request";
const SECOND_RING_RULE_BESIDE_A_REQUEST_MATCH: &str =
    "a second profile that reads a hash ring by a rule of its own for one model's requests in a document that matches by a fact of the request";
const SECOND_HOLDERS_BESIDE_A_REQUEST_MATCH: &str =
    "a second profile that reads who holds a prompt by rows of its own for one model's requests in a document that matches by a fact of the request (both must read the same rows: where a `sample` parts them, write `pick: best` on both profiles, or one `sample` on both)";

/// What this build lacks on a binding of a plan of several sides in a
/// document that matches by a fact of the request, as a refusal prints it
/// behind the field's path ([`note_beside_request_match`]), with the words
/// of an overload block that differs ([`check_pairs_alike`]). Each names
/// the plan the binding states. A canary has none: a binding of either
/// plan takes one, under a host that takes a pair's canary. A shadow has
/// none: a binding of either plan names one by side, and a side's shadow
/// has the two words of what its profile may not read. The spec's routing
/// key has none: every binding reads it. A profile a request names has none:
/// a binding of either plan takes a name. A side that reads a hash ring
/// by another rule than a side ahead of it has a word under each plan,
/// said where the host's requests state the places of the profile that
/// decides them: one request has one list.
struct UnderAPlan {
    holders: &'static str,
    ring: &'static str,
    ring_rule: &'static str,
    shadow_holders: &'static str,
    shadow_ring: &'static str,
    overload: &'static str,
}

impl UnderAPlan {
    const PD_PAIR: Self = Self {
        holders: "a pair's side whose profile reads who holds a prompt in a document that matches by a fact of the request",
        ring: "a pair's side whose profile reads a hash ring on a binding that names a canary in a document that matches by a fact of the request",
        ring_rule: "a pair's side whose profile reads a hash ring by another rule than its other side's in a document that matches by a fact of the request",
        shadow_holders: "a pair's side whose shadow reads who holds a prompt in a document that matches by a fact of the request",
        shadow_ring: "a pair's side whose shadow reads a hash ring in a document that matches by a fact of the request",
        overload: "an overload block chosen by a fact of the request under the pd-pair plan",
    };
    const EPD: Self = Self {
        holders: "a side of the epd plan whose profile reads who holds a prompt in a document that matches by a fact of the request",
        ring: "a side of the epd plan whose profile reads a hash ring on a binding that names a canary in a document that matches by a fact of the request",
        ring_rule: "a side of the epd plan whose profile reads a hash ring by another rule than another side's in a document that matches by a fact of the request",
        shadow_holders: "a side of the epd plan whose shadow reads who holds a prompt in a document that matches by a fact of the request",
        shadow_ring: "a side of the epd plan whose shadow reads a hash ring in a document that matches by a fact of the request",
        overload: "an overload block chosen by a fact of the request under the epd plan",
    };

    /// The words for a binding of `plan`: none for the plan of one profile.
    const fn of(plan: PlanName) -> Option<&'static Self> {
        match plan {
            PlanName::Single => None,
            PlanName::PdPair => Some(&Self::PD_PAIR),
            PlanName::Epd => Some(&Self::EPD),
        }
    }
}

/// What this build lacks where the bindings one model's requests can take
/// differ in a field beside a pair's plan ([`check_pairs_alike`]), as a
/// refusal prints it behind the field's path. The words of an overload
/// block name their plan ([`UnderAPlan`]).
const PLAN_BY_REQUEST: &str = "a plan chosen by a fact of the request";

/// What this build lacks where the bindings one request can be taken by
/// read different sources through their rules, under a host that may key a
/// request by its model alone ([`check_keys_alike`]), as a refusal prints
/// it behind the path of the later binding's rule.
const SESSIONS_KEY_BY_REQUEST: &str = "a sessions key chosen by a fact of the request";

/// Notes what this build lacks in the binding `b` of a document one of
/// whose bindings matches by a fact of the request. Such a document's
/// engine finds a request's binding by the request where it decides, under
/// every plan: a pair's first decision and an encode request's pass find
/// it as a single request's decision does, in every host. No plan is
/// refused there. A canary is taken: the
/// engine asks it of a request where the decision finds the request's
/// binding. The binding a named profile stands in is found by the request
/// too, where a call that takes a name places it
/// (`InProcess::place_overriding`, `InProcess::place_asked_overriding`)
/// and where a controller decides its frame. So a binding of one profile
/// may let a request name its profile beside a match.
///
/// A sessions rule is taken. The engine reads the rule's pin where the
/// decision finds the request's binding, on a binding of the `pd-pair`
/// plan too: a pair's first decision and a decode decided after its
/// prefill each find the request's own binding, and read that binding's
/// rule. It stands on a binding of the `epd` plan alike: an encode
/// request's pass decides its pair by the pair's own decision, under the
/// binding its request takes, with an item and with none.
/// A host that says it keys a request by the request's own binding
/// ([`StageRegistry::keying_by_binding`]) reads the sources of the
/// request's key off that binding (`AppliedSpec::key_sources_of`). A host
/// that does not say the word may key a request by its model alone
/// (`AppliedSpec::key_sources_for`): there a check of the whole document
/// holds the bindings one request can be taken by to one key
/// ([`check_keys_alike`]).
///
/// The spec's routing key (`view.routing_key`) is taken beside a match
/// under every host: its sources are the same for every binding, so a
/// host that keys a request by its model alone reads the block that the
/// request's own binding reads. Two bindings differ in their sources by
/// their rules alone, and that check holds them.
///
/// The block's target source is taken with it. The number a request
/// names its worker by is read off the key of the binding that takes the
/// request: under a model whose first binding asks a fact, the engine
/// finds that binding by the request ahead of its count. In a document a
/// binding of which matches by a request's estimated uncached tokens
/// ([`matches_estimate`]) that binding is the one the request's whole
/// prompt finds: the number is read ahead of the call's one estimate, and
/// a request that names its worker by it takes none. A source that the
/// estimate could choose where the whole prompt finds a binding that
/// reads no number, or no binding, stays refused, by its own path and in
/// words of its own ([`check_estimated_targets`]).
///
/// The shadow of a binding of one profile is taken: the engine asks it of
/// a request behind the decision that finds the request's binding. One
/// whose profile reads who holds a prompt (`holders` of the context) is
/// refused by the shadow's path. A list keeps its tables of holders for
/// the profiles that decide its model's requests: one table
/// ([`check_holders_alike`]), or one for each set of rows under a host
/// that reads holders by the profile (`BesideAPair::rows_apart`). Such a
/// shadow is owed rows named for itself, which no caller builds.
///
/// A binding of a plan of several sides is decided there, by the request's
/// own binding: a pair's at each of its decisions, and an encode request's
/// at its pass, which decides its pair inside. Two things stand refused
/// on it under either plan, each in words that name the plan
/// ([`UnderAPlan`]). A side whose profile reads who holds a prompt
/// (`holders` of the context), the encode side among them: a host asks a
/// pair's holders of its model alone. And, on a binding that names a
/// canary, a side whose profile reads a hash ring (`ring` of the
/// context), the binding's own and its canary's: no case of this build
/// holds a ring side on such a binding. On a binding that names no canary
/// such a side is taken, beside another binding's canary too: what
/// answers for the model's place on a lent ring names the model's first
/// such profile on a side too ([`Engine::ring_profiles`]), and the side
/// walks the ring from the place its request states. A pair that other
/// canary took walks it so too, where its decode is decided again under
/// the binding. Two sides that read the ring read it alike: one request
/// has one list of places. Under a host that states a request its
/// model's first profile's places they are held as any two profiles one
/// model's requests reach ([`check_rings_alike`]). Under a host whose
/// requests state the deciding profile's places, the later side is
/// refused here by its own path, in the plan's words
/// ([`states_deciding_places`]). The sides stand in their names' order,
/// `decode`, `encode`, `prefill`: so the later side of a pair is its
/// `prefill`. A profile a request names is
/// taken on a binding of either plan: the document held for a name
/// writes it on that one binding's two sides, and the bindings one
/// model's requests can take may name a decode profile each. Beside a
/// canary it is taken too, under either plan: the document held for a
/// name writes no canary on its binding, so no canary draws a request
/// that names another profile, and those bindings may name a decode
/// profile each there too ([`check_pairs_alike`]).
///
/// The spec's routing key reaches a binding of either plan too. Each of
/// a pair's calls reads the key off the sources of the binding its own
/// request takes: the first decision, and a decode decided after its
/// prefill. An encode request's calls read it so too: its pass decides
/// its pair by the pair's own decision, under the key of the request's
/// own binding. The key places the pair's sides alone: an item's encoder
/// is picked by the item's own key.
///
/// A shadow is taken on a binding of either plan, by side. Beside each of
/// a pair's decisions a side asks the shadow of the binding that decision
/// ran under, its request's own ([`Engine::decide_pair`]): an encode
/// request's pair asks as a pair's own request does. Two stay refused
/// there, each by the side's own path under the shadow and in words that
/// name the binding's plan. One is a side's shadow whose profile reads who
/// holds a prompt: a host asks a pair's holders of its model alone. The
/// other is a side's shadow whose profile reads a hash ring: what answers
/// for the model's place on a lent ring names no side's shadow.
///
/// A binding of a plan of several sides matches by a tenant or a priority
/// band as a binding of one profile does. A tenant is matched under a host
/// that states tenants: the host's word is said of each request, a pair's
/// and an encode request's too. A priority band is matched under every
/// host.
///
/// A canary is taken on a binding of either plan. The pair's first
/// decision asks the canary of the request's own binding, and a decode
/// decided again follows what the pair says. Its own request may find
/// another binding than that first decision did: the pair then runs the
/// decode profile of that binding's canary, and its own where it names
/// none ([`check_pairs_alike`]). An `epd` binding's canary is its pair's:
/// an encode request's pass decides its pair by the pair's own decision,
/// and asks the canary of the request's own binding for the profile of
/// its encode side too. Under a host that takes no pair's canary the
/// canary's own check refuses it ([`canary_lacks`]).
fn note_beside_request_match(
    b: &BindingSpec,
    cx: &BindingContext<'_>,
    at: &At,
    deferred: &mut Deferred,
) {
    let plan = b.plan.unwrap_or_default();
    // The words of a plan of several sides: none for a binding of one
    // profile.
    let under = UnderAPlan::of(plan);
    // Whether the profile of a name reads who holds a prompt.
    let holds = |name: &str| {
        let place = cx.profiles.get(name).copied();
        let named = place.and_then(|place| cx.holders.get(usize::from(place)));
        named.is_some_and(Option::is_some)
    };
    let shadow = b.shadow.as_ref().and_then(|shadow| match (under, shadow) {
        // A binding of a plan of several sides names its shadows by
        // side: each is judged by the side's own path, below.
        (Some(_), _) => None,
        (None, ShadowSpec::Profile(name)) => {
            holds(name).then_some(SHADOW_HOLDERS_BESIDE_A_REQUEST_MATCH)
        }
        (None, ShadowSpec::Sides(_)) => Some(SHADOW_BESIDE_A_REQUEST_MATCH),
    });
    if let Some(what) = shadow {
        deferred.note(at.field("shadow"), what);
    }
    let Some(under) = under else {
        return;
    };
    // How the profile of a name reads a hash ring, where it reads one.
    let ring_of = |name: &str| {
        let place = cx.profiles.get(name).copied();
        let read = place.and_then(|place| cx.rings.get(usize::from(place)));
        read.and_then(Option::as_ref)
    };
    let rings = |name: &str| ring_of(name).is_some();
    // A side that reads the ring stands where the binding names no
    // canary. Under a host whose requests state the deciding profile's
    // places one request has one list: a side that reads the ring by
    // another rule than a side ahead of it is refused by its own path. A
    // host that states the model's first profile's places is asked of
    // every profile the model's requests reach, behind the bindings'
    // build ([`check_rings_alike`]). A side that names the profile of the
    // side ahead reads the ring as that side does, whatever the profile's
    // word: one of two depths states no one list, and is stated none on
    // either side.
    let canary = b.canary.is_some();
    let mut ahead: Option<(&str, &RingRead)> = None;
    for (side, profile) in b.profile.iter().flat_map(ProfileNames::sides) {
        let read = ring_of(profile);
        let ruled = |(named, first): (&str, &RingRead)| {
            named != profile && read.is_some_and(|own| !own.alike(first))
        };
        let apart = cx.states_deciding_places && ahead.is_some_and(ruled);
        ahead = ahead.or_else(|| read.map(|read| (profile, read)));
        let lacks = if holds(profile) {
            Some(under.holders)
        } else if canary && read.is_some() {
            Some(under.ring)
        } else {
            apart.then_some(under.ring_rule)
        };
        if let Some(what) = lacks {
            deferred.note(at.sub("profile").field(side), what);
        }
    }
    // A side's shadow: one whose profile reads who holds a prompt or the
    // ring is refused by the side's own path under the shadow, in the
    // plan's words.
    let shadows = match &b.shadow {
        Some(ShadowSpec::Sides(sides)) => Some(sides),
        _ => None,
    };
    for (side, profile) in shadows.into_iter().flatten() {
        let lacks = if holds(profile) {
            Some(under.shadow_holders)
        } else {
            rings(profile).then_some(under.shadow_ring)
        };
        if let Some(what) = lacks {
            deferred.note(at.sub("shadow").field(side), what);
        }
    }
    // A canary's side that reads the ring is refused by the side's own
    // path. The canary itself is taken, under either plan.
    for (side, profile) in b.canary.iter().flat_map(|canary| canary.profile.sides()) {
        if rings(profile) {
            let path = at.sub("canary").sub("profile").field(side);
            deferred.note(path, under.ring);
        }
    }
}

/// The profiles a request of a document can be decided or asked by, by
/// name: each binding's own, its shadow's and its canary's
/// ([`own_names`], [`canary_names`]). Every profile of the document, where
/// a binding lets a request name the profile that decides it.
struct Reached<'a> {
    every: bool,
    named: BTreeSet<&'a str>,
}

impl<'a> Reached<'a> {
    /// What the requests of `bindings` reach.
    fn by(bindings: &'a [BindingSpec]) -> Self {
        let names = |binding: &'a BindingSpec| {
            let mut names = own_names(binding);
            names.extend(canary_names(binding));
            names
        };
        let names_any = |binding: &BindingSpec| binding.profile_override == Override::Allowed;
        Self {
            every: bindings.iter().any(names_any),
            named: bindings.iter().flat_map(names).collect(),
        }
    }

    /// Whether a request can be decided or asked by the profile of `name`.
    fn takes(&self, name: &str) -> bool {
        self.every || self.named.contains(name)
    }
}

/// The profiles a request of `binding` is decided or asked by beside its
/// canary's, by name: the binding's own, by one name or by side, and its
/// shadow's.
fn own_names(binding: &BindingSpec) -> Vec<&str> {
    let own = binding.profile.iter().flat_map(ProfileNames::names);
    let mut names: Vec<&str> = own.collect();
    match &binding.shadow {
        Some(ShadowSpec::Profile(name)) => names.push(name),
        Some(ShadowSpec::Sides(sides)) => names.extend(sides.values().map(String::as_str)),
        None => {}
    }
    names
}

/// The profiles of `binding`'s canary, by name: its one profile, or its
/// profiles by side.
fn canary_names(binding: &BindingSpec) -> Vec<&str> {
    let canary = binding.canary.iter();
    canary.flat_map(|canary| canary.profile.names()).collect()
}

/// Whether the requests of a host of `catalog` state, on a lent ring, the
/// places of the profile that decides them. Either the host lends no ring,
/// and each ring stage places by its own ring. Or what makes the host's
/// requests states the deciding profile's places: the placing calls do,
/// and their sum says so (`StageRegistry::stating_deciding_places`). A
/// lender with a maker of its own states a request one list of places: by
/// the word of its binding's own profile, or of its model's first profile
/// that reads a ring where a fact of the request chooses among bindings.
///
/// A host whose requests are made of frames answers here as one that
/// lends no ring, which its catalog says. A frame states one list, by the
/// word of the profile that decides its request: its own binding's, or
/// the one the request names. That binding is found by the frame's own
/// facts: so two bindings may read by two rules through it.
/// No frame states a canary profile's places, and the canary's check
/// holds such a host apart (`StageRegistry::states_places_by_frames`).
fn states_deciding_places(catalog: &StageRegistry) -> bool {
    !catalog.lends_rings() || catalog.states_deciding_places()
}

/// Holds the profiles one model's requests can be decided or asked by to
/// read a hash ring alike ([`second_ring_of`]): by a request's heads cut
/// under one rule, or by the routing key's own text. It is the rule of a
/// host that states a request's places on a lent ring by what it asks of
/// the request's model alone. A request that a second profile of another
/// rule decided would read the first one's places. So the later of two
/// such profiles in the names' order is refused, by its own path.
///
/// A host whose requests state the places of the profile that decides
/// them is not asked this ([`states_deciding_places`]). Two bindings, a
/// shadow and a profile a request names may each read by a rule of their
/// own there, and the engine is told so behind its build
/// (`Engine::rings_by_request`). The sides of one binding are held alike
/// there where the bindings are walked, by the side's own path
/// ([`note_beside_request_match`]).
///
/// The validator asks it ahead of the other rules behind the bindings'
/// build ([`check_holders_alike`], [`check_pairs_alike`]). A document that
/// states this fault and one of theirs is refused for its ring profiles,
/// as it was when the profiles' walk refused every second one.
fn check_rings_alike(
    document: &PolicySpec,
    positions: &BTreeMap<&str, u16>,
    beside: &BesideAPair<'_>,
    rings: &[Option<RingRead>],
) -> Result<(), SpecError> {
    let Some(later) = second_ring_of(document, positions, beside, rings) else {
        return Ok(());
    };
    let name = document.profiles.keys().nth(usize::from(later));
    Err(SpecError::NotInBuild {
        path: format!("profiles.{}", name.map_or("", String::as_str)),
        what: SECOND_RING_RULE_BESIDE_A_REQUEST_MATCH,
    })
}

/// The later of two profiles that read a hash ring by two rules and that
/// one model's requests can be decided or asked by, in the names' order
/// ([`BesideAPair::second_ring`]): its place among the document's
/// profiles, and none where every such model's profiles read alike.
///
/// A binding's requests reach its own profile, its shadow's and its
/// canary's, and every profile of the document where the binding lets a
/// request name one. `rings` holds how each profile reads a ring, by its
/// place, and `positions` each profile's place by its name. A document
/// that holds no two profiles that read a ring is asked nothing here.
fn second_ring_of(
    document: &PolicySpec,
    positions: &BTreeMap<&str, u16>,
    beside: &BesideAPair<'_>,
    rings: &[Option<RingRead>],
) -> Option<u16> {
    let reads = |at: &u16| rings.get(usize::from(*at)).is_some_and(Option::is_some);
    if positions.values().copied().filter(reads).count() < 2 {
        return None;
    }
    let places = |names: Vec<&str>| -> Vec<u16> {
        let named = names.into_iter();
        let placed = named.filter_map(|name| positions.get(name).copied());
        placed.filter(reads).collect()
    };
    let counted = |binding: &BindingSpec| {
        if binding.profile_override == Override::Allowed {
            CountedRings::Every
        } else {
            CountedRings::Named(places(own_names(binding)))
        }
    };
    let counted: Vec<CountedRings> = document.bindings.iter().map(counted).collect();
    let canary = |binding: &BindingSpec| places(canary_names(binding));
    let canary: Vec<Vec<u16>> = document.bindings.iter().map(canary).collect();
    beside.second_ring(rings, &counted, &canary)
}

/// Holds the bindings one request can be taken by to name one profile that
/// reads who holds a prompt, or profiles that are named alike
/// ([`BesideAPair::second_holders`]). A host keeps one table of a list's
/// holders, read by one profile's cap, record, ruling and test of a row.
/// Where two read rows of their own, the later binding is refused by the
/// field the document names its profile in (`profile`). A host that reads
/// holders by the profile is not held to it: the validator asks which
/// profiles read rows of their own instead (`BesideAPair::rows_apart`).
/// `holders` are the words of each such profile by its place.
///
/// The validator asks it ahead of what a model's pair bindings are held
/// to ([`check_pairs_alike`]): a document that states both faults is
/// refused as not in this build.
fn check_holders_alike(
    beside: &BesideAPair<'_>,
    holders: &[Option<HoldersNamed>],
) -> Result<(), SpecError> {
    let Some(at) = beside.second_holders(holders) else {
        return Ok(());
    };
    Err(SpecError::NotInBuild {
        path: format!("bindings[{at}].profile"),
        what: SECOND_HOLDERS_BESIDE_A_REQUEST_MATCH,
    })
}

/// Holds the bindings one request can be taken by to state alike what a
/// host asks of a pair ahead of a request's facts, where a pair's plan
/// stands among them ([`BesideAPair`]): one plan, and under a plan of
/// several sides one overload block. Their decode profiles and their
/// labels may differ under either plan, and their encode profiles under
/// `epd`. A model's pair bindings then differ in what their `match` asks
/// of a request, in their profiles, in their sessions rule and in their
/// canaries, and the first of them answers for each question they state
/// alike. The encode profile is no such question: what a host feeds a
/// model's encoders ahead of a request is answered for each of them.
///
/// Under either plan the decode profile is no such question: two such
/// bindings may name one each, beside a canary too. Each of a pair's
/// decisions runs the decode profile of its request's own binding, and
/// what a host asks of a model's decode side ahead of a request is
/// answered for every binding its requests can take
/// (`Engine::needs_for`).
///
/// The labels (`labels`) are no such question under either plan,
/// and two such bindings may list labels of their own. Each of a pair's
/// decisions holds its sides to the labels of its request's own binding,
/// and an encode request's holds its three lists to them
/// (`Engine::pair_labels_lent`). The bindings of one admission that is on
/// list them alike all the same, by the admission's own check
/// (`check_admissions_alike`).
///
/// Where one of two such bindings names a canary, the two may still name a
/// decode profile each of their own, and so may their canaries. A
/// decode decided again follows its pair for the canary's word, whatever
/// its own request states, and that request may find another of those
/// bindings than the pair's first decision did. A pair a canary took is
/// decided there by that binding's canary, and by its own decode profile
/// where it names none or its canary leaves its decode side out. So a call
/// that states the facts its pair's first decision read runs the decode
/// profile of the canary that took the pair. The label of such a pair is
/// asked of its request where two of those bindings name a profile each
/// for it (`BesideAPair::canary_decodes_apart`, `Engine::canary_decode`).
/// A binding of the `epd` plan names a canary there as a pair's does: its
/// canary is its pair's, and the canaries of two such bindings may name an
/// encode profile each too.
///
/// A field that differs is refused by its path on the later binding, with
/// the place of the earlier one. `specs` are the document's bindings,
/// place for place with the built ones `beside` asks.
///
/// Each binding's two words get one number, so one compare tells two
/// bindings that state them alike. Two that differ are asked whether one
/// request can be taken by both, and no list of them is kept. So a
/// document of many bindings that ask is checked in little time.
fn check_pairs_alike(specs: &[BindingSpec], beside: &BesideAPair<'_>) -> Result<(), SpecError> {
    let overload = |b: &BindingSpec| b.overload.clone().unwrap_or_default();
    let mut stated = Vec::new();
    let mut numbers = Vec::with_capacity(specs.len());
    for b in specs {
        let plan = b.plan.unwrap_or_default();
        let words = (plan, overload(b));
        let known = stated.iter().position(|kept| *kept == words);
        numbers.push(known.unwrap_or_else(|| {
            stated.push(words);
            stated.len() - 1
        }));
    }
    for (first, earlier) in specs.iter().enumerate() {
        if !beside.asks(first) {
            continue;
        }
        // No binding behind `last` shares a request with this one.
        let last = beside.reach(first).min(specs.len() - 1);
        for second in first + 1..=last {
            if numbers[first] == numbers[second] || !beside.share(first, second) {
                continue;
            }
            let later = &specs[second];
            let at = At::new(format!("bindings[{second}]"));
            let differs = |path, what| {
                let other = first;
                Err(SpecError::NotAlikeInBuild { path, what, other })
            };
            let plan = later.plan.unwrap_or_default();
            if earlier.plan.unwrap_or_default() != plan {
                // The earlier one asks a fact, and its plan is another. A
                // later one of the single plan is refused in words of its
                // own, which say the cure.
                let what = if plan == PlanName::Single {
                    super::SINGLE_BEHIND_A_PLAN_BY_REQUEST
                } else {
                    PLAN_BY_REQUEST
                };
                return differs(at.field("plan"), what);
            }
            // The two state one plan, of several sides: two bindings of
            // one profile are asked nothing here ([`BesideAPair::share`]).
            // A decode profile each stands under either plan, beside a
            // canary too, and so does an encode profile each.
            if let Some(under) = UnderAPlan::of(plan) {
                if overload(earlier) != overload(later) {
                    return differs(at.field("overload"), under.overload);
                }
            }
        }
    }
    Ok(())
}

/// The decode profile that a pair a canary took runs under `b`, by name:
/// its canary's, and the binding's own where the canary leaves its decode
/// side out or the binding names no canary. Two bindings one request can
/// be taken by may name one each: the engine is told
/// ([`BesideAPair::canary_decodes_apart`]).
#[cfg(feature = "in-process")]
fn canary_decode_profile(b: &BindingSpec) -> Option<&str> {
    let canary = b.canary.as_ref();
    let named = canary.and_then(|canary| canary.profile.of("decode"));
    named.or_else(|| b.profile.as_ref()?.of("decode"))
}

/// Requires the same key sources for bindings that can take the same
/// request, under a host that leaves out
/// [`StageRegistry::keying_by_binding`]. Such a host may ask by model
/// (`AppliedSpec::key_sources_for`). If the bindings read different
/// sources, that lookup answers none and a rule among them would pin no
/// request. Bindings that share a request
/// ([`BesideAPair::share_a_request`]) therefore read the same sources.
/// Those come from `view.routing_key` or the headers of the sessions
/// rules, in order. A rule that issues an id adds one source, even
/// where the headers agree.
///
/// Two bindings are asked only where one of them names a rule. No
/// binding names another source: the spec's block is every binding's, so
/// two bindings differ by their rules alone. Two that differ are refused
/// by the later binding's rule, with the place of the earlier one, as a
/// pair's field that differs is ([`check_pairs_alike`]). The later binding
/// may name no rule of its own: the path then names where one is owed.
/// The bindings of `document` stand place for place with the built ones
/// `beside` asks.
fn check_keys_alike(document: &PolicySpec, beside: &BesideAPair<'_>) -> Result<(), SpecError> {
    let specs = document.bindings.as_slice();
    if specs.iter().all(|b| b.sessions.is_none()) {
        return Ok(());
    }
    let sources = KeySources::of_bindings(document);
    for (first, earlier) in specs.iter().enumerate() {
        if !beside.asks(first) {
            continue;
        }
        // No binding behind `last` shares a request with this one.
        let last = beside.reach_of_a_request(first).min(specs.len() - 1);
        for second in first + 1..=last {
            if earlier.sessions.is_none() && specs[second].sessions.is_none() {
                continue;
            }
            if sources[first] != sources[second] && beside.share_a_request(first, second) {
                let path = At::new(format!("bindings[{second}]")).field("sessions");
                let what = SESSIONS_KEY_BY_REQUEST;
                let other = first;
                return Err(SpecError::NotAlikeInBuild { path, what, other });
            }
        }
    }
    Ok(())
}

/// What this build lacks where two bindings that a request's estimated
/// uncached tokens tell apart differ, under a host whose requests are made
/// of frames ([`check_estimated_alike`]): as a refusal prints it behind
/// the path of the later binding's field. The last is said of one binding,
/// behind the path of its `override`.
const KEY_BY_ESTIMATE: &str = "a key chosen by a request's estimated uncached tokens";
const RING_BY_ESTIMATE: &str =
    "a reading of a hash ring chosen by a request's estimated uncached tokens";
const NAME_BESIDE_AN_ESTIMATE: &str =
    "a profile that a request names where its estimated uncached tokens choose its binding";

/// Holds the bindings that a request's estimated uncached tokens tell
/// apart to what a frame states of its request, under a host whose
/// requests are made of frames
/// ([`StageRegistry::states_places_by_frames`]). No frame carries an
/// estimate: such a host takes it where it decides the frame. The frame
/// was made where none was taken, or another one. Its key, its places on
/// the ring and the profile it names were read there, off the binding that
/// the request's whole prompt finds.
///
/// Two bindings stand so where the earlier matches by the estimate and one
/// request can be taken by both ([`BesideAPair::share_a_request`]): a
/// request that the earlier takes at one end goes on to the later at the
/// other. The two read the same key sources ([`KeySources::of_binding`]).
/// Only their sessions rules can give them different sources. Their
/// profiles read a hash ring alike or not at all ([`RingRead::alike`]).
/// A refusal names the later binding's field and the place of the
/// earlier one, as for a pair ([`check_pairs_alike`]).
///
/// Neither lets a request name its profile (`override: allowed`). The
/// document held for a name is found by the binding that the whole prompt
/// finds, and the request would be decided by the profile of another. The
/// binding that says the word is refused by the word's own path.
///
/// A request's whole prompt may find no binding at all, where the earlier
/// one states an upper end of the estimate and no binding takes what it
/// leaves. That end is held alike too ([`check_estimated_alone`]).
///
/// `document`'s bindings stand place for place with the built ones
/// `beside` asks and with `asked`, what each asks of a request. `rings`
/// holds how each profile reads a ring, by its place, and `positions` each
/// profile's place by its name.
///
/// Each two such bindings name one profile each: the earlier is of the
/// plan `single`, the one plan whose match by the estimate such a host
/// takes ([`Stated::estimates_under`]), and two bindings that share a
/// request state one plan ([`check_pairs_alike`]).
fn check_estimated_alike(
    document: &PolicySpec,
    positions: &BTreeMap<&str, u16>,
    beside: &BesideAPair<'_>,
    asked: &[RequestMatch],
    rings: &[Option<RingRead>],
) -> Result<(), SpecError> {
    let specs = &document.bindings;
    let named = |at: usize, binding: &BindingSpec| {
        let allowed = binding.profile_override == Override::Allowed;
        allowed.then(|| SpecError::NotInBuild {
            path: format!("bindings[{at}].override"),
            what: NAME_BESIDE_AN_ESTIMATE,
        })
    };
    // How the profile of a name reads a ring, where it reads one.
    let ring = |name: &str| {
        let place = positions.get(name).copied();
        place.and_then(|place| rings.get(usize::from(place))?.as_ref())
    };
    // A binding's sources are built where it is compared, a rule's own list
    // once: a refusal keeps no name of a binding that it did not reach.
    let mut sources = BindingSources::of(document);
    for (first, earlier) in specs.iter().enumerate() {
        let Some((_, most)) = asked.get(first).and_then(|asks| asks.uncached) else {
            continue;
        };
        if let Some(refused) = named(first, earlier) {
            return Err(refused);
        }
        let own = sources.of_binding(earlier);
        // The end where no binding takes the request states no key and no
        // place on a ring.
        if most != u32::MAX && beside.leaves_to_none(first) {
            let reads_ring = |name: &str| ring(name).is_some();
            // What the binding's requests read their key from: the spec's
            // one block, or the rule the binding names where the spec has none.
            let key = own.as_ref().map(|_| match document.view.routing_key {
                Some(_) => "view.routing_key".to_owned(),
                None => format!("bindings[{first}].sessions"),
            });
            check_estimated_alone(first, earlier, key, reads_ring)?;
        }
        // No binding behind `last` shares a request with this one.
        let last = beside.reach_of_a_request(first).min(specs.len() - 1);
        let behind = specs.iter().enumerate().take(last + 1).skip(first + 1);
        for (second, later) in behind {
            if !beside.share_a_request(first, second) {
                continue;
            }
            if let Some(refused) = named(second, later) {
                return Err(refused);
            }
            let at = At::new(format!("bindings[{second}]"));
            let differs = |path, what| {
                let other = first;
                Err(SpecError::NotAlikeInBuild { path, what, other })
            };
            // The spec's block is both bindings': two that differ differ by
            // their rules.
            if own != sources.of_binding(later) {
                return differs(at.field("sessions"), KEY_BY_ESTIMATE);
            }
            let (Some(one), Some(other)) = (own_profile(earlier), own_profile(later)) else {
                continue;
            };
            let alike = match (ring(one), ring(other)) {
                (None, None) => true,
                (Some(one), Some(other)) => one.alike(other),
                _ => false,
            };
            if one != other && !alike {
                return differs(at.field("profile"), RING_BY_ESTIMATE);
            }
        }
    }
    Ok(())
}

/// [`check_estimated_alike`] at the end where no binding takes the
/// request. The binding at `first` states an upper end of the estimate
/// (`max`), and no binding takes every request that it leaves
/// ([`BesideAPair::leaves_to_none`]). A request whose whole prompt lies
/// over that end takes no binding where its frame is made, so the frame
/// states no key and no place on a ring. The estimate may still give the
/// request to this binding. So such a binding's requests read no source of
/// a key, and its profile reads no hash ring (`reads_ring`). `key` is the
/// path of the source they read, where they read one: the spec's block or
/// the binding's own rule. A key is refused by that path, and a ring by
/// the binding's own field.
fn check_estimated_alone(
    first: usize,
    binding: &BindingSpec,
    key: Option<String>,
    reads_ring: impl Fn(&str) -> bool,
) -> Result<(), SpecError> {
    let at = At::new(format!("bindings[{first}]"));
    let lost = |path, what| Err(SpecError::NotInBuild { path, what });
    if let Some(path) = key {
        return lost(path, KEY_BY_ESTIMATE);
    }
    match own_profile(binding) {
        Some(name) if reads_ring(name) => lost(at.field("profile"), RING_BY_ESTIMATE),
        _ => Ok(()),
    }
}

/// What this build lacks where a request's estimated uncached tokens can
/// choose a binding that reads the spec's target source while the
/// request's whole prompt finds one that reads none, or no binding
/// ([`check_estimated_targets`]): as a refusal prints it behind the
/// source's own path.
const TARGET_BY_ESTIMATE: &str = "a target source chosen by a request's estimated uncached tokens";

/// The target source of the spec's routing key: its place among the key's
/// sources. `None` for a spec that names none.
fn target_of(view: &ViewSpec) -> Option<usize> {
    let sources = &view.routing_key.as_ref()?.sources;
    sources.iter().position(|source| source.target)
}

/// Whether the spec's target source holds a request of `binding` to the
/// worker it names: a profile of the binding is the hash ring keyed by no
/// prefix (`plain`, by the profiles' places). That is the binding's one
/// profile, or a side of its pair, as the engine says it of a request
/// (`Engine::names_worker_alone_at`, `Engine::names_worker_at`). A
/// canary's profile adds nothing here: beside a match by a fact of the
/// request it reads a ring as the binding's own profile does
/// ([`Engine::decides_a_share`]).
fn reads_number(binding: &Binding, plain: &[bool]) -> bool {
    let is_plain = |profile: u16| plain.get(usize::from(profile)).copied().unwrap_or(false);
    let decode = binding
        .decode_profile
        .filter(|_| binding.plan != Plan::Single);
    is_plain(binding.profile) || decode.is_some_and(is_plain)
}

/// Holds the spec's target source to the binding that a request's whole
/// prompt finds, in a document a binding of which matches by a request's
/// estimated uncached tokens. The number a request names its worker by is
/// read ahead of the call's one estimate, off the binding that the
/// request's whole prompt finds, where that binding reads the number
/// (`reads`, by a binding's place: [`reads_number`]). A request that
/// names its worker so takes no estimate, and that binding decides it. A
/// request whose number that binding does not read is decided by its
/// estimate, which may give it to another binding. Were that binding to
/// read the number, its hash ring would place a request that carries a
/// number nobody read.
///
/// So a binding that the estimate can give a request reads the number
/// only where the binding that the request's whole prompt finds reads it.
/// Two bindings stand so where the earlier matches by the estimate and one
/// request can be taken by both ([`BesideAPair::share_a_request`]). Two
/// whose matches no one request holds for share none, whatever its
/// estimate: the estimate changes no prompt's size, no tenant, no band
/// and no header ([`RequestMatch::apart_from`]). Where the earlier states
/// an upper end, the estimate gives it a request whose whole prompt goes
/// on to the later. Where it states a lower end, the whole prompt finds it
/// and the estimate goes on to the later. And where the earlier states an
/// upper end and no binding takes what it leaves
/// ([`BesideAPair::leaves_to_none`]), a whole prompt may find no binding
/// at all: the earlier reads no number.
///
/// The source is refused by its own path, under every host that states
/// the estimate. `asked` holds what each binding asks of a request, place
/// for place with the document's bindings and with the built ones `beside`
/// asks.
fn check_estimated_targets(
    document: &PolicySpec,
    beside: &BesideAPair<'_>,
    asked: &[RequestMatch],
    reads: impl Fn(usize) -> bool,
) -> Result<(), SpecError> {
    let Some(source) = target_of(&document.view) else {
        return Ok(());
    };
    // Whether the binding at `given` reads a number that the one at
    // `found` does not read.
    let unfound = |given: usize, found: Option<usize>| reads(given) && !found.is_some_and(&reads);
    let refused = || SpecError::NotInBuild {
        path: format!("view.routing_key.sources[{source}].target"),
        what: TARGET_BY_ESTIMATE,
    };
    let count = document.bindings.len();
    for first in 0..count {
        let Some(own) = asked.get(first) else {
            continue;
        };
        let Some((least, most)) = own.uncached else {
            continue;
        };
        let (lower, upper) = (least > 0, most != u32::MAX);
        if upper && beside.leaves_to_none(first) && unfound(first, None) {
            return Err(refused());
        }
        // No binding behind `last` shares a request with this one.
        let last = beside.reach_of_a_request(first).min(count - 1);
        for second in first + 1..=last {
            // The binding that the estimate gives a request, then the one
            // that the request's whole prompt finds: at each end stated.
            let ends = [(upper, first, second), (lower, second, first)];
            let lost = |&(arises, given, found): &(bool, usize, usize)| {
                arises && unfound(given, Some(found))
            };
            // Whether one request holds for both matches, by the facts
            // that its estimate leaves as they are.
            let meet = || {
                asked
                    .get(second)
                    .is_some_and(|later| !own.apart_from(later))
            };
            if ends.iter().any(lost) && beside.share_a_request(first, second) && meet() {
                return Err(refused());
            }
        }
    }
    Ok(())
}

/// The profile of a binding of one profile, by its name (`profile`).
/// `None` for a binding of a plan of several sides.
fn own_profile(b: &BindingSpec) -> Option<&str> {
    b.profile.as_ref().and_then(ProfileNames::one)
}

/// A binding's overload block names no number, with its switch on or off:
/// a block that names one is refused by the number's path. One set of
/// thresholds stands for each worker, its registration's own over its
/// program's default, and a worker is judged by that set alone.
fn check_overload(overload: &OverloadSpec, at: &At) -> Result<(), SpecError> {
    const STATED: &str =
        "left out: a worker's registration states this threshold, or its program's default does";
    if let Some(waiting) = overload.waiting_requests {
        return Err(at.bad("waiting_requests", waiting, STATED));
    }
    match overload.token_usage {
        Some(usage) => Err(at.bad("token_usage", usage, STATED)),
        None => Ok(()),
    }
}

/// Checks the sticky rules `spec` lists under `sessions`: each name, which
/// is written as a signal's, and each rule's own shape by its path. A rule
/// that no binding names is checked for that shape too, and pins nothing.
/// A spec names its key's sources once: under `view.routing_key` no rule
/// spells them itself, a binding's rule or not. What a rule owes the binding
/// that names it under no such block is checked at that binding
/// ([`check_sessions`]).
fn check_session_rules(spec: &PolicySpec, denied: &[&str]) -> Result<(), SpecError> {
    for (name, rule) in &spec.sessions {
        if !named_as_a_signal(name) {
            return Err(SpecError::BadField {
                path: "sessions".to_owned(),
                value: name.clone(),
                reason: SIGNAL_NAME_FORM,
            });
        }
        let at = At::new(format!("sessions.{name}"));
        // Under `view.routing_key` the rule's own spelling is refused by
        // name: its sticky header, with which its `headers` stand or fall
        // ([`check_session_headers`]).
        if spec.view.routing_key.is_some() && !rule.sticky_header.is_empty() {
            let reason = "left out while the spec names view.routing_key";
            return Err(at.bad("sticky_header", &rule.sticky_header, reason));
        }
        check_session_headers(rule, &spec.view, denied, &at)?;
        at.nonzero("ttl_s", Some(rule.ttl_s))?;
        at.nonzero("sweep_s", Some(rule.sweep_s))?;
        at.nonzero("inflight_cap", Some(rule.inflight_cap))?;
        // A sweep for ever under a finite idle time would forget no key.
        if rule.sweep_s == u32::MAX && rule.ttl_s != u32::MAX {
            return Err(at.bad("sweep_s", rule.sweep_s, "finite while ttl_s is"));
        }
        if let Err(reason) = sides_named(rule) {
            let named = rule.sides.as_deref().unwrap_or_default();
            return Err(at.bad("sides", format!("{named:?}"), reason));
        }
    }
    Ok(())
}

/// What the sticky rule `name` owes a binding that names it under a spec
/// that writes no `view.routing_key`: its sticky header, the one source of
/// the binding's key. Under the view's block no listed rule writes one
/// ([`check_session_rules`]).
fn check_sessions(
    sessions: &SessionsSpec,
    name: &str,
    cx: &BindingContext<'_>,
) -> Result<(), SpecError> {
    if cx.view.routing_key.is_none() && sessions.sticky_header.is_empty() {
        return Err(SpecError::BadSessions {
            index: cx.index,
            rule: name.to_owned(),
            name: "sticky_header",
            reason: "named while the spec names no view.routing_key",
        });
    }
    Ok(())
}

/// The headers a sessions rule names itself: each a header name on the
/// view's allow-list, the sticky header among the listed ones.
fn check_session_headers(
    sessions: &SessionsSpec,
    view: &ViewSpec,
    denied: &[&str],
    at: &At,
) -> Result<(), SpecError> {
    // A rule may write no sticky header: under the spec's
    // `view.routing_key` a binding owes the rule none.
    let sticky = Some(&sessions.sticky_header).filter(|name| !name.is_empty());
    if let Some(sticky) = sticky {
        check_header_name(sticky, at.field("sticky_header"), denied)?;
    }
    for (i, header) in sessions.headers.iter().enumerate() {
        check_header_name(header, format!("{}.headers[{i}]", at.0), denied)?;
    }
    check_unique(&sessions.headers, &at.field("headers"))?;
    let Some(sticky) = sticky else {
        // No binding can follow a rule that lists `headers` and names no
        // sticky header: under `view.routing_key` a binding owes the rule
        // no header at all, and under no block it owes a sticky header.
        if !sessions.headers.is_empty() {
            let listed = format!("{:?}", sessions.headers);
            let reason = "left out while the rule names no sticky_header";
            return Err(at.bad("headers", listed, reason));
        }
        return Ok(());
    };
    if !sessions.headers.is_empty() && !sessions.headers.contains(sticky) {
        return Err(at.bad("sticky_header", sticky, "one of the rule's `headers`"));
    }
    if !view.headers.contains(sticky) {
        return Err(SpecError::HeaderNotAllowed {
            path: at.field("sticky_header"),
            name: sticky.clone(),
        });
    }
    for header in &sessions.headers {
        if !view.headers.contains(header) {
            return Err(SpecError::HeaderNotAllowed {
                path: at.field("headers"),
                name: header.clone(),
            });
        }
    }
    Ok(())
}

/// The spec's routing key sources (`view.routing_key`): one to eight
/// entries, with up to four client entries and one target entry beside
/// them, never those with none of the eight, each a header outside the
/// credential names or the request's own id, each named once as a
/// session's source, once as a client's and once as the target's, with a
/// byte cap inside the schema's. `denied` holds the host's own names.
fn check_routing_key(block: &RoutingKeySpec, denied: &[&str], at: &At) -> Result<(), SpecError> {
    let targets = block.sources.iter().filter(|source| source.target).count();
    let clients = block
        .sources
        .iter()
        .filter(|source| source.client && !source.target);
    let clients = clients.count();
    let listed = block.sources.len() - clients - targets;
    if block.sources.is_empty() || listed > MAX_KEY_SOURCES {
        return Err(at.bad(
            "sources",
            format_args!("{listed} entries"),
            "a list of one to eight sources",
        ));
    }
    if clients > MAX_CLIENT_SOURCES {
        return Err(at.bad(
            "sources",
            format_args!("{clients} client entries"),
            "a list of four client sources at most",
        ));
    }
    if targets > 1 {
        return Err(at.bad(
            "sources",
            format_args!("{targets} target entries"),
            "a list of one target source at most",
        ));
    }
    let mut seen = BTreeSet::new();
    for (i, source) in block.sources.iter().enumerate() {
        let at = At::new(format!("{}.sources[{i}]", at.0));
        let name = match (&source.header, source.rid) {
            (Some(name), false) => {
                check_header_outside(name, at.field("header"), &DENIED_KEY_HEADERS, denied)?;
                name.as_str()
            }
            (None, true) => "rid",
            (written, _) => {
                return Err(SpecError::BadField {
                    path: at.0,
                    value: written.as_ref().map_or("neither", |_| "both").to_string(),
                    reason: "one of header and rid",
                });
            }
        };
        if source.client && (source.rid || source.max_bytes.is_some()) {
            return Err(SpecError::BadField {
                path: at.field("client"),
                value: "true".to_string(),
                reason: "a header read whole, with no rid and no max_bytes beside it",
            });
        }
        if source.target && (source.rid || source.max_bytes.is_some() || source.client) {
            return Err(SpecError::BadField {
                path: at.field("target"),
                value: "true".to_string(),
                reason: "a header alone, with no rid, no max_bytes and no client beside it",
            });
        }
        if !seen.insert((source.rid, source.client, source.target, name)) {
            return Err(SpecError::Duplicate {
                path: at.0,
                name: name.to_string(),
            });
        }
        at.number(
            "max_bytes",
            source.max_bytes,
            |bytes| (1..=MAX_KEY_BYTES).contains(&bytes),
            "between 1 and 8192",
        )?;
    }
    if listed == 0 {
        // Neither hands a session's key: a sessions rule beside the block
        // would have no source of one.
        let alone = match targets {
            0 => "client entries alone",
            _ => "a target entry and no source of a key",
        };
        return Err(at.bad("sources", alone, "a list of one to eight sources"));
    }
    Ok(())
}

/// The profile a canary names for each side of its binding's plan, with
/// the path that names it: the one side of the `single` plan first, else
/// the prefill's, the decode's and, under `epd`, the encode's. A side left
/// out of a plan of several sides is `None`: the binding's own profile
/// decides it.
type CanarySides<'a> = [Option<(&'a str, String)>; 3];

/// The canary's profiles by side, read by the rule of its binding's own
/// ([`resolve_plan`]): one name under the `single` plan, and a map by side
/// under a plan of several sides. A form the plan does not take is refused
/// in the sentence the binding's own profile gets for it, behind the
/// canary's path ([`SpecError::CanaryProfiles`]), and so is a map that
/// names no side.
fn canary_sides<'a>(
    canary: &'a CanarySpec,
    plan: PlanName,
    index: usize,
    at: &At,
) -> Result<CanarySides<'a>, SpecError> {
    let fault = |fault| SpecError::CanaryProfiles {
        path: at.0.clone(),
        fault: Box::new(fault),
    };
    let sides = match (&canary.profile, plan) {
        (ProfileNames::One(name), PlanName::Single) => {
            return Ok([Some((name.as_str(), at.field("profile"))), None, None]);
        }
        (ProfileNames::One(_), _) | (ProfileNames::Sides(_), PlanName::Single) => {
            let plan = plan.name();
            return Err(fault(SpecError::ProfileUnderPlan { index, plan }));
        }
        (ProfileNames::Sides(sides), _) => sides,
    };
    if sides.is_empty() {
        return Err(fault(SpecError::NoProfile { index }));
    }
    for side in sides.keys() {
        let side = side.clone();
        if !SIDES.contains(&side.as_str()) {
            return Err(fault(SpecError::UnknownSide { index, side }));
        }
        if !plan.sides().contains(&side.as_str()) {
            let plan = plan.name();
            return Err(fault(SpecError::SideNotInPlan { index, plan, side }));
        }
    }
    let named = |side: &str| {
        let profile = sides.get(side)?;
        Some((profile.as_str(), at.sub("profile").field(side)))
    };
    // The key `encode` stands under `epd` alone: the walk above refused
    // it under every other plan.
    Ok([named("prefill"), named("decode"), named("encode")])
}

fn check_canary(
    canary: &CanarySpec,
    plan: PlanName,
    cx: &BindingContext<'_>,
    at: &At,
) -> Result<(), SpecError> {
    for (name, path) in canary_sides(canary, plan, cx.index, at)?
        .into_iter()
        .flatten()
    {
        if !cx.profiles.contains_key(name) {
            let name = name.to_owned();
            return Err(SpecError::UnknownProfileAt { path, name });
        }
    }
    let forms = usize::from(canary.percent.is_some())
        + usize::from(!canary.tenants.is_empty())
        + usize::from(canary.header.is_some());
    if forms != 1 {
        return Err(SpecError::CanaryForm {
            path: at.0.clone(),
            count: forms,
        });
    }
    if let Some(percent) = canary.percent.filter(|p| *p == 0 || *p > 100) {
        return Err(at.bad("percent", percent, "between 1 and 100"));
    }
    check_unique(&canary.tenants, &at.field("tenants"))?;
    if canary.tenants.iter().any(String::is_empty) {
        return Err(at.bad("tenants", "\"\"", "a tenant id"));
    }
    if let Some(header) = &canary.header {
        check_header_match(header, cx, &at.sub("header"))?;
    }
    Ok(())
}

/// The requests the checked canary `canary` decides, as the engine asks
/// them ([`check_canary`]): it writes one form, and a header of the view's
/// list.
fn canary_by(canary: &CanarySpec, view: &ViewSpec) -> Option<CanaryBy> {
    if let Some(percent) = canary.percent {
        return Some(CanaryBy::Share(percent));
    }
    let Some(header) = &canary.header else {
        let tenants = canary.tenants.iter().map(|id| Tenant::of(id));
        return Some(CanaryBy::Tenants(tenants.collect()));
    };
    let place = header_place(view, &header.name)?;
    Some(CanaryBy::Header(HeaderAsked::of(place, &header.values)))
}

/// Why a canary of a hundred in a hundred is refused beside a shadow.
const EVERY_REQUEST_BESIDE_A_SHADOW: &str =
    "under 100 beside a shadow: the canary would decide every request and the shadow none";

/// What this build lacks for the canary of the binding `b`, by the path
/// that asks it: `None` for the canary of a binding of one profile, in
/// any host, and for the canary of a binding of a plan of several sides
/// in a host that hands a decode decided again its pair's first decision.
/// A canary by tenants is taken
/// under a host that states each request's tenant
/// ([`StageRegistry::stating_tenants`]), as a binding's `match.tenant` is.
/// The engine takes a canary where its profiles decide over what the
/// binding's own are handed ([`Engine::decides_a_share`],
/// [`Engine::decides_a_pairs_share`]).
///
/// A pair's canary is asked once, at the pair's first decision, and
/// decides both of the pair's decisions. So a decode decided again follows
/// its first decision: what the pair says, where its caller holds the
/// pair. A host says that it hands that decode the first decision
/// ([`StageRegistry::following_first_decisions`]). Under any other, the
/// stock table's among them, a pair's canary is not in the build.
///
/// An `epd` binding's canary is its pair's, under the same word of the
/// host: it decides the pair of an encode request at both decisions. It
/// names a profile for the prefill side, for the decode side, for the
/// encode side, or for several of them. The one it names for the encode
/// side decides each item's encoder of a request the canary takes. The
/// encode pass asks the canary for it at its start, by the facts the
/// pair's first decision asks by: such a request is asked twice, by one
/// test. Where it names none, each item's encoder runs the binding's own
/// encode profile whichever profile decides the pair. Such a canary by
/// tenants takes the encode requests of its tenants, under a host that
/// states each request's tenant: that word is said of an encode request
/// too.
fn canary_lacks(
    b: &BindingSpec,
    canary: &CanarySpec,
    cx: &BindingContext<'_>,
    at: &At,
) -> Option<(String, &'static str)> {
    if !canary.tenants.is_empty() && !cx.stated.tenants {
        return Some((at.field("tenants"), "a canary by tenants"));
    }
    let lacks = match b.plan.unwrap_or_default() {
        PlanName::Single => return None,
        PlanName::PdPair | PlanName::Epd if cx.follows_first_decisions => {
            // Such a host takes the canary of a plan of several sides.
            return None;
        }
        PlanName::PdPair => "a canary under the pd-pair plan",
        PlanName::Epd => "a canary under the epd plan",
    };
    Some((at.0.clone(), lacks))
}

/// The position of the shadow profile `name`, written at `at`: a
/// single's, or that of a side of a pair. Either may hold a plugin stage:
/// the engine opens a shadow's scope for its run.
fn resolve_shadow_profile(name: &str, at: At, cx: &BindingContext<'_>) -> Result<u16, SpecError> {
    let Some(&position) = cx.profiles.get(name) else {
        return Err(SpecError::UnknownProfileAt {
            path: at.0,
            name: name.to_owned(),
        });
    };
    // Stages may change their state when asked to decide. A live profile
    // must have its own stages.
    if cx.live_profiles.contains(name) {
        return Err(SpecError::BadField {
            path: at.0,
            value: name.to_owned(),
            reason: "a profile unused by live decisions",
        });
    }
    Ok(position)
}

/// The binding's shadow profiles by position: a single's, or the prefill
/// side's of a pair, then the decode side's of a pair. A pair names its
/// shadows by side, and a side the map leaves out is not shadowed. The
/// encode side takes none.
fn check_shadow(
    shadow: &ShadowSpec,
    plan: PlanName,
    cx: &BindingContext<'_>,
    at: &At,
) -> Result<[Option<u16>; 2], SpecError> {
    let shadow_at = at.sub("shadow");
    match shadow {
        ShadowSpec::Profile(name) if plan == PlanName::Single => {
            let single = resolve_shadow_profile(name, shadow_at, cx)?;
            Ok([Some(single), None])
        }
        ShadowSpec::Profile(name) => {
            Err(at.bad("shadow", name, "a map of shadow profiles by side"))
        }
        // A binding of one profile names its shadow by a profile's
        // name, and a map that names no side names no shadow: either
        // loads as a document that shadows nothing, where its writer
        // meant one.
        ShadowSpec::Sides(_) if plan == PlanName::Single => {
            Err(at.bad("shadow", "a map", "one shadow profile's name"))
        }
        ShadowSpec::Sides(sides) if sides.is_empty() => {
            let sides = "a profile on the prefill or the decode side of a pair";
            Err(at.bad("shadow", "{}", sides))
        }
        ShadowSpec::Sides(sides) => {
            let mut by_side = [None; 2];
            for (side, name) in sides {
                let place = match side.as_str() {
                    "prefill" => 0,
                    "decode" => 1,
                    _ => {
                        let sides = "a profile on the prefill or the decode side of a pair";
                        return Err(shadow_at.bad(side, name, sides));
                    }
                };
                let side_at = shadow_at.sub(side);
                let profile = resolve_shadow_profile(name, side_at, cx)?;
                by_side[place] = Some(profile);
            }
            Ok(by_side)
        }
    }
}

/// The binding's rules around the decision, in shape; the ones this build
/// does not evaluate are noted as deferred. Returns the shadows' positions
/// ([`check_shadow`]).
fn check_binding_rules(
    b: &BindingSpec,
    cx: &BindingContext<'_>,
    at: &At,
    deferred: &mut Deferred,
) -> Result<[Option<u16>; 2], SpecError> {
    if let Some(overload) = &b.overload {
        check_overload(overload, &at.sub("overload"))?;
    }
    if let Some(name) = &b.sessions {
        // The rule's own shape was checked where the document lists it
        // ([`check_session_rules`]).
        let Some(sessions) = cx.sessions.get(name) else {
            let reason = "a rule the document lists under `sessions`";
            return Err(at.bad("sessions", format!("{name:?}"), reason));
        };
        check_sessions(sessions, name, cx)?;
        if sessions.issue_session_id {
            check_issued_id(sessions, name, cx, deferred)?;
        }
    }
    let shadow = match &b.shadow {
        Some(shadow) => check_shadow(shadow, b.plan.unwrap_or_default(), cx, at)?,
        None => [None; 2],
    };
    if let Some(canary) = &b.canary {
        let at = at.sub("canary");
        check_canary(canary, b.plan.unwrap_or_default(), cx, &at)?;
        // A shadow is asked beside the requests the binding's own profile
        // decides: a canary of every request would leave it none.
        if b.shadow.is_some() && canary.percent == Some(100) {
            return Err(at.bad("percent", 100, EVERY_REQUEST_BESIDE_A_SHADOW));
        }
        if let Some((path, what)) = canary_lacks(b, canary, cx, &at) {
            deferred.note(path, what);
        }
    }
    // The name reaches the engine through a host's call that takes one
    // (`InProcess::place_overriding`, `InProcess::place_asked_overriding`),
    // or in the frame a controller decides. Such a host says on its catalog
    // that it hands names. One that hands none refuses the word under every
    // plan: it would take a word that does nothing there. One name speaks
    // for both sides of a pair.
    if b.profile_override == Override::Allowed && !cx.names_profiles {
        deferred.note(at.field("override"), "the profile override header");
    }
    check_binding_admission(b, cx.admissions, at)?;
    Ok(shadow)
}

/// A sessions rule that issues a session id to a request that brings no
/// key (`issue_session_id`).
///
/// A host says on its catalog that it issues ids. One that issues none
/// refuses the word in the words it always did, whatever else the rule
/// says: it would take a word that does nothing there.
///
/// The id comes back in a request header. So a source of the spec's key
/// is a header that takes an id's bytes, as a rule's own headers do. The
/// target's header takes none where it is a session's source too: a request
/// names a worker by the number under it, and an id is no number.
///
/// A client that never sends its id back leaves one pin a request. A rule
/// that never expires sweeps none of them, so its table would fill and
/// then pin no new session: such a rule takes no issued id.
fn check_issued_id(
    sessions: &SessionsSpec,
    name: &str,
    cx: &BindingContext<'_>,
    deferred: &mut Deferred,
) -> Result<(), SpecError> {
    if !cx.issues_session_ids {
        let at = At::new(format!("sessions.{name}"));
        deferred.note(at.field("issue_session_id"), "issuing a session id");
        return Ok(());
    }
    let refused = |reason| SpecError::BadSessions {
        index: cx.index,
        rule: name.to_owned(),
        name: "issue_session_id",
        reason,
    };
    if sessions.ttl_s == u32::MAX {
        let reason = "left out while ttl_s is 4294967295: an issued id's pin would never leave";
        return Err(refused(reason));
    }
    let Some(block) = cx.view.routing_key.as_ref() else {
        return Ok(());
    };
    let target = block.sources.iter().find(|source| source.target);
    let target = target.and_then(|source| source.header.as_ref());
    let takes = |source: &KeySourceSpec| {
        let cap = usize::try_from(source.max_bytes.unwrap_or(KEY_BYTES));
        let session = source.header.is_some() && !source.client && !source.target;
        session && source.header.as_ref() != target && cap.is_ok_and(|cap| cap >= ISSUED_BYTES)
    };
    if !block.sources.iter().any(takes) {
        return Err(refused(
            "left out while no header of the key takes an id's 32 bytes",
        ));
    }
    Ok(())
}

/// The binding's plan and sides, resolved to profile positions. The plan
/// says the form its `profile` takes: one name under the `single` plan,
/// and a map by side under a plan of several sides, which names every
/// side of the plan. The other form is refused by the plan.
fn resolve_plan(
    b: &BindingSpec,
    cx: &BindingContext<'_>,
    [shadow, decode_shadow]: [Option<u16>; 2],
) -> Result<Option<Binding>, SpecError> {
    let index = cx.index;
    let plan = b.plan.unwrap_or_default();
    let resolve = |name: &str| {
        cx.profiles
            .get(name)
            .copied()
            .ok_or_else(|| SpecError::UnknownProfile {
                index,
                name: name.to_string(),
            })
    };
    let binding = |plan: Plan, profile: u16, decode_profile: Option<u16>| Binding {
        model: b.matcher.model.clone(),
        plan,
        profile,
        decode_profile,
        shadow,
        decode_shadow,
        sessions: None,
    };
    let sides = match (&b.profile, plan) {
        (None, PlanName::Single) => return Err(SpecError::NoProfile { index }),
        (Some(ProfileNames::One(name)), PlanName::Single) => {
            return Ok(Some(binding(Plan::Single, resolve(name)?, None)));
        }
        (Some(ProfileNames::Sides(_)), PlanName::Single) | (Some(ProfileNames::One(_)), _) => {
            let plan = plan.name();
            return Err(SpecError::ProfileUnderPlan { index, plan });
        }
        (Some(ProfileNames::Sides(sides)), _) => Some(sides),
        (None, _) => None,
    };
    for key in sides.into_iter().flat_map(BTreeMap::keys) {
        if !SIDES.contains(&key.as_str()) {
            return Err(SpecError::UnknownSide {
                index,
                side: key.clone(),
            });
        }
        if !plan.sides().contains(&key.as_str()) {
            return Err(SpecError::SideNotInPlan {
                index,
                plan: plan.name(),
                side: key.clone(),
            });
        }
    }
    let mut resolved = Vec::with_capacity(plan.sides().len());
    for name in plan.sides() {
        let named = sides.and_then(|sides| sides.get(*name));
        let profile = named.ok_or_else(|| SpecError::SideUnnamed {
            index,
            plan: plan.name(),
            side: name,
        })?;
        resolved.push(resolve(profile)?);
    }
    Ok(match (plan, resolved.as_slice()) {
        (PlanName::PdPair, &[prefill, decode]) => {
            Some(binding(Plan::PdPair, prefill, Some(decode)))
        }
        (PlanName::Epd, &[encode, prefill, decode]) => {
            Some(binding(Plan::Epd { encode }, prefill, Some(decode)))
        }
        _ => None,
    })
}

/// Checks the binding `b` and builds it. What it asks of a request beside
/// its model and its phase is added to `asked`, and the mask of the labels
/// it holds its workers to is added to `held`: each holds one for each
/// binding in the document's order.
fn check_binding(
    b: &BindingSpec,
    cx: &BindingContext<'_>,
    needs: &mut Needs,
    (asked, held): (&mut Vec<RequestMatch>, &mut Vec<u64>),
    deferred: &mut Deferred,
) -> Result<Option<Binding>, SpecError> {
    let at = At::new(format!("bindings[{}]", cx.index));
    asked.push(check_matcher(b, cx, &at, deferred)?);
    held.push(check_labels(b, cx, &at, deferred)?);
    let shadow = check_binding_rules(b, cx, &at, deferred)?;
    if cx.matches_requests {
        note_beside_request_match(b, cx, &at, deferred);
    }
    let mut built = resolve_plan(b, cx, shadow)?;
    // A picker that leaves the placement to a sessions rule places a side
    // of a pair, under `pd-pair` and on the pair's two sides of `epd`: by
    // the rule, or by its assignment where the binding names none. No rule
    // places an item, so on the encode side nothing would place its
    // requests. The built picker answers, as it answers the engine.
    let by_rule = |name: &str| cx.by_assignment.contains(&name);
    let own = |side: &str| b.profile.as_ref().and_then(|named| named.of(side));
    let canary = |side: &str| b.canary.as_ref().and_then(|canary| canary.profile.of(side));
    if b.plan.unwrap_or_default() == PlanName::Epd {
        if own("encode").is_some_and(by_rule) {
            deferred.note(
                at.sub("profile").field("encode"),
                BY_RULE_ON_THE_ENCODE_SIDE,
            );
        }
        // A canary's profile of the encode side is held to the same.
        if canary("encode").is_some_and(by_rule) {
            let at = at.sub("canary").sub("profile");
            deferred.note(at.field("encode"), BY_RULE_ON_THE_ENCODE_SIDE);
        }
    }
    // The rule the binding names: the document lists it, or the binding
    // was refused above ([`check_binding_rules`]).
    let named = b.sessions.as_ref();
    let named = named.and_then(|name| Some((name, cx.sessions.get(name)?)));
    if let (Some(binding), Some((name, sessions))) = (built.as_mut(), named) {
        let rule = session_rule(sessions, name, cx.index, binding.plan)?;
        // A picker that leaves the placement to the rule places nothing
        // itself: on a side the rule's `sides` leaves out no rule would
        // place its requests. The built picker answers, as under the plan
        // with an encode side above.
        // A canary's profile of the side is held to the same.
        for (decode, side) in [(false, "prefill"), (true, "decode")] {
            if rule.sides.covers(decode) {
                continue;
            }
            if own(side).is_some_and(by_rule) {
                deferred.note(at.sub("profile").field(side), BY_RULE_ON_A_SIDE_LEFT_OUT);
            }
            if canary(side).is_some_and(by_rule) {
                let at = at.sub("canary").sub("profile");
                deferred.note(at.field(side), BY_RULE_ON_A_SIDE_LEFT_OUT);
            }
        }
        needs.active_sessions |= rule.assignment == Assignment::MinGroup;
        needs.session_in_flight |= rule.inflight_cap > 0;
        binding.sessions = Some(rule);
    }
    Ok(built)
}

/// What the build lacks where a profile of the encode side holds a picker
/// that leaves the placement to the sessions rule: no rule places an item.
/// The binding's own encode profile and its canary's are held to it.
const BY_RULE_ON_THE_ENCODE_SIDE: &str =
    "a picker that places by the sessions rule on the encode side";

/// What the build lacks where a rule's `sides` leaves out a side whose
/// picker leaves the placement to the rule. The binding names one rule, and
/// no second one places that side.
const BY_RULE_ON_A_SIDE_LEFT_OUT: &str =
    "a picker that places by the sessions rule on a side the rule's `sides` leaves out";

/// The sides of a pair a sessions rule covers (`sides`): both where the
/// document names none. The field is a pair's: the `pd-pair` plan's, and
/// the `epd` plan's for its pair. A single request has one side and takes
/// no list. A list names `prefill`, `decode` or both, each once. The rule
/// covers no encode side: a gateway's sticky map keeps no pin of one.
fn session_sides(
    sessions: &SessionsSpec,
    rule: &str,
    index: usize,
    plan: Plan,
) -> Result<SessionSides, SpecError> {
    let refused = |reason| SpecError::BadSessions {
        index,
        rule: rule.to_owned(),
        name: "sides",
        reason,
    };
    if sessions.sides.is_some() && matches!(plan, Plan::Single) {
        return Err(refused(
            "left out under the single plan: a single request has one side",
        ));
    }
    sides_named(sessions).map_err(refused)
}

/// The sides that a rule's `sides` names, or what the list is not: a list
/// of the two words, each once and one at least. It is the rule's own
/// shape, whatever the plan of a binding that names the rule
/// ([`check_session_rules`]).
fn sides_named(sessions: &SessionsSpec) -> Result<SessionSides, &'static str> {
    let Some(named) = &sessions.sides else {
        return Ok(SessionSides::Any);
    };
    let mut covered = [false; 2];
    for side in named {
        let at = match side.as_str() {
            "prefill" => 0,
            "decode" => 1,
            _ => return Err("`prefill`, `decode` or both: a rule covers no other side"),
        };
        if std::mem::replace(&mut covered[at], true) {
            return Err("a list that names each side once");
        }
    }
    match covered {
        [true, true] => Ok(SessionSides::Any),
        [true, false] => Ok(SessionSides::Prefill),
        [false, true] => Ok(SessionSides::Decode),
        [false, false] => Err("a list of one side at least: leave it out for both"),
    }
}

/// The sessions rule as the engine runs it: the schema's largest cap is no
/// cap, its largest idle time or sweep is for ever (a sweep for ever under a
/// finite idle time is refused, as nothing would forget the keys; an idle
/// time for ever sweeps nothing). The rule runs under the `single` plan, and
/// on the sides of a `pd-pair` plan it covers: each side of a pair's pick states
/// its own word for whether its stages hear of it. A rule that keeps what
/// it places from the profile runs in the build of either host. A host
/// that makes the lifecycle's calls by the decision in its own hand tells
/// each side by the pick it holds. One that tells a lease's words off a
/// file of leases, as the standalone controller does, tells each side by
/// the word its file keeps for that side.
/// Under a cap each side's records carry the count of its key's requests
/// in flight, as a single's do.
///
/// Under the `epd` plan the rule runs on the pair's two sides, or on the
/// one its `sides` names, each by its own session. It places no item: an
/// item goes by its side's policy.
/// The rule is in both builds, whichever word it states of what it places:
/// an encode request's pair is filed as a pair's is. Under a cap each
/// side's records carry the count as a pair's do.
fn session_rule(
    sessions: &SessionsSpec,
    rule: &str,
    index: usize,
    plan: Plan,
) -> Result<SessionRule, SpecError> {
    let forever = |secs: u32| secs == u32::MAX;
    Ok(SessionRule {
        assignment: sessions.assignment,
        inflight_cap: if sessions.inflight_cap == u16::MAX {
            0
        } else {
            sessions.inflight_cap
        },
        ttl_micros: (!forever(sessions.ttl_s)).then(|| u64::from(sessions.ttl_s) * 1_000_000),
        sweep_micros: if forever(sessions.ttl_s) {
            0
        } else {
            u64::from(sessions.sweep_s) * 1_000_000
        },
        recovery: sessions.recovery,
        rule_placed: sessions.rule_placed,
        sides: session_sides(sessions, rule, index, plan)?,
    })
}

impl PolicySpec {
    /// Validate the document and build the engine; the needs summary comes
    /// with it. The built-in header deny-list applies; a host with a tenant
    /// header of its own uses [`PolicySpec::validate_with`].
    pub fn validate(&self) -> Result<Engine, SpecError> {
        self.validate_with(&[])
    }

    /// [`PolicySpec::validate`] with the host's own denied header names
    /// (the configured tenant header) added to the built-in deny-list.
    pub fn validate_with(&self, denied_headers: &[&str]) -> Result<Engine, SpecError> {
        self.validate_in(&STOCK, denied_headers)
    }

    /// [`PolicySpec::validate_with`] over the stages `catalog` holds: the
    /// stock build's and the ones a host added in code, each named in the
    /// document as a built-in is. Every stage name is resolved here, once;
    /// a factory builds its stage for this engine alone.
    ///
    /// Every field is checked in shape first; a field this build cannot
    /// honour (a stage, a plan, a matcher or a binding rule of a later step)
    /// is then refused by name as [`SpecError::NotInBuild`]. A stage that
    /// needs the lifecycle's calls
    /// ([`crate::stages::Lifecycle::needs_lifecycle`]) is in every host's
    /// build: that word's note names the ones the standalone controller
    /// makes.
    ///
    /// A catalog whose host handed it a judge ([`StageRegistry::judged_by`])
    /// asks the judge first: its refusal is answered here, ahead of every
    /// check of the document's content.
    ///
    /// Behind the judge, and still ahead of the content, the validator
    /// asks one word a host's catalog may say: what a caller of the host's
    /// requests can be ([`StageRegistry::resolving_callers`]). A catalog
    /// that does not say it is asked nothing there.
    pub fn validate_in(
        &self,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<Engine, SpecError> {
        let (engine, _, _) = self.built(catalog, denied_headers)?;
        Ok(engine)
    }

    /// [`PolicySpec::validate_in`], and beside the engine how deep its
    /// stages read a request's block hashes and the document's signals,
    /// resolved.
    pub(in crate::document) fn built(
        &self,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<(Engine, HashDepths, Arc<[SignalColumn]>), SpecError> {
        let built = self.built_but_the_overload_rule(catalog, denied_headers)?;
        // A request may name a profile the binding would load under.
        check_overload_filters(&self.bindings, &self.profiles, |at, name| {
            self.can_name(at, name, catalog, denied_headers)
        })?;
        Ok(built)
    }

    /// [`PolicySpec::built`] by every rule but [`check_overload_filters`],
    /// which builds the documents an override turns the bindings into.
    fn built_but_the_overload_rule(
        &self,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<(Engine, HashDepths, Arc<[SignalColumn]>), SpecError> {
        // The host's own judge, ahead of every check of the content.
        catalog.judged(self)?;
        // Then what the host's catalog says of its own requests: the
        // callers the document names.
        if let Some(callers) = catalog.callers() {
            check_callers(self, callers)?;
        }
        if let Some(kind) = &self.kind {
            return Err(SpecError::Kind(kind.clone()));
        }
        if self.api_version != API_VERSION {
            return Err(SpecError::ApiVersion(self.api_version.clone()));
        }
        if self.profiles.is_empty() {
            return Err(SpecError::Empty);
        }
        if self.profiles.len() > usize::from(u16::MAX) {
            return Err(SpecError::TooManyProfiles {
                count: self.profiles.len(),
                max: u16::MAX,
            });
        }
        if self.bindings.is_empty() && self.profiles.len() > 1 {
            return Err(SpecError::NoBindings {
                profiles: self.profiles.len(),
            });
        }
        check_view(&self.view, denied_headers)?;
        check_index(&self.index, &self.view)?;
        check_signals(&self.signals)?;
        let plugins = check_plugins(&self.plugins, &self.profiles, catalog)?;
        let signal_columns = resolve_signals(&self.signals);
        let mut deferred = Deferred::default();
        let mut depth = HashDepths::default();
        // What no stage declares: the sessions rules' counts and the view's
        // headers. The engine folds every profile's stages in.
        let mut needs = Needs::default();
        // The build's age limit of load reports and its stage table's
        // number, stated once: the engine takes both where it is made.
        let mut build = Engine::builder(self.view.max_report_age_ms, catalog.own);
        let has_shadows = self.bindings.iter().any(|binding| binding.shadow.is_some());
        let stated = Stated::by(catalog);
        let matches_requests = matches_requests(&self.bindings, stated);
        // Noted by name: the built vector lines up with the document's
        // positions only once nothing is deferred.
        let mut by_assignment = Vec::new();
        // The built profiles the plain ring alone places by a request's
        // session key, by their place among the built ones.
        let mut keyed = Vec::new();
        // The built profiles a `prefix-affinity` stage of which writes an
        // accounting time, each with its longest, by the same place.
        let mut accounted = Vec::new();
        // A registered stage reads a report through this reading, made of
        // the build's limit. A built-in stage that reads a report is made
        // under the limit it holds, and the build's engine checks a
        // report's age by the same one. A registered stage resolves a
        // signal's column from the document's, resolved once.
        let from = StageInputs {
            catalog,
            reports: LoadReportReader::new(build.max_report_age_ms()),
            signals: &signal_columns,
            plugins: &plugins,
        };
        // What a host names the rows of each profile that reads who holds
        // a prompt by, by the profile's place, kept where a binding matches
        // by a fact of the request. And how each profile that reads a hash
        // ring reads it there, by the same place.
        let mut holders = Vec::new();
        let mut rings = Vec::new();
        // Whether each profile is the hash ring keyed by no prefix, by the
        // same place and kept there too: the spec's target source holds a
        // request to its worker under such a profile alone.
        let mut plain = Vec::new();
        // The profiles a request of the document can be decided or asked
        // by, by name: asked of a profile that reads a ring beside such a
        // match, and read off the bindings there alone.
        let reached = matches_requests.then(|| Reached::by(&self.bindings));
        // Whether a profile that reads a ring stands ahead in the names'
        // order, and whether one of those is reached by no request.
        let (mut ring_ahead, mut lone_ahead) = (false, false);
        for (name, profile) in &self.profiles {
            let (built, by_key, asked) =
                check_profile(name, profile, &self.view, from, &mut depth, |settings| {
                    build.sent_under(settings)
                })?;
            let within = accounting_of(profile);
            // A host with a maker of its own states a request's place on a
            // lent ring by what it asks of the request's model alone. For
            // a model whose first binding asks a fact, the answer is the
            // first of its bindings whose profile reads a ring, on a pair's
            // side too ([`Engine::ring_profiles`]). So under such a host,
            // beside a binding that matches by a fact of the request the
            // profiles one model's requests can be decided or asked by
            // read the ring alike: by a request's heads cut under one
            // rule, or by the routing key's own text. That check stands
            // behind the bindings' build ([`check_rings_alike`]), and a
            // host whose requests state the deciding profile's places is
            // not asked it ([`states_deciding_places`]). A key
            // is read off the binding that takes the request, or is the
            // one key the bindings of a request name alike: the place
            // stated is that key's, whichever profile decides. A profile
            // that no request can be decided or asked by counts for no
            // model. So a second profile that reads a ring is refused
            // here, where it or one ahead of it in the names' order is
            // such a profile. A profile that reads who holds a prompt is
            // kept there with the words the engine names its rows by, the
            // two it is told behind its build among them: a pair's side
            // names none, and the bindings one request can be taken by
            // name one, or several that are named alike.
            let reads = built.needs();
            let read = (matches_requests && reads.ring).then(|| RingRead::of(&built));
            if read.is_some() {
                let lone = reached.as_ref().is_some_and(|reached| !reached.takes(name));
                if ring_ahead && (lone || lone_ahead) {
                    let path = format!("profiles.{name}");
                    deferred.note(path, SECOND_RING_BESIDE_A_REQUEST_MATCH);
                }
                ring_ahead = true;
                lone_ahead |= lone;
            }
            if matches_requests {
                rings.push(read);
                plain.push(built.places_by_key_text());
                let named = || HoldersNamed::of(&built, within, by_key);
                holders.push(reads.affinity.then(named));
            }
            if built.picker.by_assignment() {
                by_assignment.push(name.as_str());
            }
            if by_key {
                keyed.push(build.len());
            }
            if within != 0 {
                accounted.push((build.len(), within));
            }
            build.push(built, asked);
        }
        // The admissions, behind the profiles and ahead of the bindings
        // that name them. One that is on asks three words of the host: the
        // band it holds by is the engine's own to make.
        // The engine over worker lists sizes a held request by its
        // estimate wherever a build has it: in a host's own process, and
        // in the standalone controller by its own index of cache events.
        // The catalog's word of an admission's share says nothing of it.
        let host = Host {
            holds_requests: catalog.holds_requests(),
            states_tenants: stated.tenants,
            sizes_by_estimate: cfg!(feature = "in-process"),
            asks_by_frames: catalog.states_places_by_frames(),
            answers_refusal_blocks: catalog.answers_refusal_blocks(),
        };
        check_admissions(self, &signal_columns, host, &mut deferred)?;
        // The tenants' own priorities and their caps, beside the admissions
        // that hold by a band; then each tenant that a binding names, held
        // to the section's ids.
        check_tenants(self, stated.tenants, &mut deferred)?;
        check_tenants_listed(self)?;
        // The sticky rules, each by its own shape, ahead of the bindings
        // that name them.
        check_session_rules(self, denied_headers)?;
        // A binding addresses its profile by position in the built vector,
        // which holds every document profile once the deferred check below
        // has passed; the bound above keeps the position in a u16.
        let mut positions: BTreeMap<&str, u16> = BTreeMap::new();
        for (i, name) in self.profiles.keys().enumerate() {
            let position = u16::try_from(i).map_err(|_| SpecError::TooManyProfiles {
                count: self.profiles.len(),
                max: u16::MAX,
            })?;
            positions.insert(name.as_str(), position);
        }
        // The load limits of the admissions that are on, each with the
        // count of sends its side's profiles keep: built while the build
        // still lists its counts, and handed to the engine behind it.
        #[cfg(feature = "in-process")]
        let admitted = {
            let sent = |settings| build.count_sent(settings);
            let share = load_limits::HostShare::of(catalog.reads_share(), catalog.states_hosts());
            load_limits::admitted_of(self, &signal_columns, sent, share, &mut deferred)?
        };
        #[cfg(feature = "in-process")]
        if let Some((loads, sizes)) = admitted.as_ref().map(|admitted| admitted.needs()) {
            needs.loads |= loads;
            needs.prompt_size |= sizes;
        }
        let mut bindings = Vec::with_capacity(self.bindings.len());
        let mut live_profiles = BTreeSet::new();
        if has_shadows {
            live_profiles.extend(self.bindings.iter().flat_map(|binding| {
                // The binding's own profile and its canary's, each one name
                // or its names by side.
                let canary = binding.canary.iter().map(|canary| &canary.profile);
                let named = binding.profile.iter().chain(canary);
                named.flat_map(ProfileNames::names)
            }));
        }
        // The built bindings whose document sheds a pool the overload veto
        // empties, and those whose request may name its profile, by their
        // place in `bindings`.
        let (mut sheds, mut overridden) = (Vec::new(), Vec::new());
        let mut asked = Vec::with_capacity(self.bindings.len());
        // The mask of labels each binding holds its workers to, by its
        // place in the document.
        let mut held = Vec::with_capacity(self.bindings.len());
        for (index, binding) in self.bindings.iter().enumerate() {
            let cx = BindingContext {
                index,
                view: &self.view,
                denied: denied_headers,
                profiles: &positions,
                live_profiles: &live_profiles,
                by_assignment: &by_assignment,
                stated,
                matches_requests,
                names_profiles: catalog.names_profiles(),
                issues_session_ids: catalog.issues_session_ids(),
                holds_labels: catalog.holds_labels(),
                holders: &holders,
                rings: &rings,
                states_deciding_places: states_deciding_places(catalog),
                follows_first_decisions: catalog.follows_first_decisions(),
                admissions: &self.admissions,
                sessions: &self.sessions,
            };
            let matched = (&mut asked, &mut held);
            let built = check_binding(binding, &cx, &mut needs, matched, &mut deferred)?;
            if let Some(built) = built {
                if binding
                    .overload
                    .as_ref()
                    .is_some_and(|overload| overload.shed_when_all_vetoed)
                {
                    sheds.push(bindings.len());
                }
                if binding.profile_override == Override::Allowed {
                    overridden.push(bindings.len());
                }
                bindings.push(built);
            }
        }
        if let Some(missing) = deferred.0 {
            return Err(missing);
        }
        debug_assert_eq!(
            build.len(),
            self.profiles.len(),
            "every profile is built once the deferred check has passed"
        );
        // A binding's routing key sources are kept by its place in the
        // document and found by its place in the engine
        // ([`AppliedSpec::key_sources_for`]): the two are one place.
        debug_assert_eq!(
            bindings.len(),
            self.bindings.len(),
            "every binding is built once the deferred check has passed"
        );
        // A match by the estimate reads a request's block hashes whole, as
        // far as the view's cap carries them, and reads them itself: the
        // placing call hashes each prompt at its making and takes the
        // estimate of that list, ahead of the request's binding.
        if asked.iter().any(|asks| asks.uncached.is_some()) {
            depth.deepen(HashDepth::Whole, true);
        }
        // Each built binding stands at its place in the document, so each
        // rule reads a binding's fields off the document by that place.
        // Each asks which two bindings one request can be taken by: the
        // profiles that read a hash ring first, then those that read who
        // holds a prompt. A host that reads holders by the profile keeps a
        // table for each set of rows: no second such profile is refused,
        // and the engine is told each profile's set behind its build.
        let mut apart = Vec::new();
        // Whether a fact of the request chooses a pair's decode profile:
        // the engine is told behind its build, and asks a pair's request
        // for the profile that picked its decode side. First of the
        // bindings' own profiles, then of the one a canary's pair runs.
        #[cfg(feature = "in-process")]
        let mut decodes_apart = [false; 2];
        // Whether two profiles one model's requests reach read a hash ring
        // by two rules, under a host whose requests state the places of
        // the profile that decides them: the engine is told behind its
        // build, and what makes a request asks its place on a lent ring of
        // the request's own binding.
        #[cfg(feature = "in-process")]
        let mut rings_apart = false;
        if matches_requests {
            let beside = BesideAPair::of(&bindings, &asked);
            // A catalog of frames passes here, where a canary's own ring
            // place does not pass it: a frame's one list is the deciding
            // profile's, its request's own binding's or a named one's,
            // where the frame is made and where it is decided, and no
            // canary profile's.
            let by_request = states_deciding_places(catalog);
            // Read ahead of the checks: the words refuse nothing.
            #[cfg(feature = "in-process")]
            {
                // Whether a binding names a canary, and the decode profile
                // a canary's pair runs under it.
                let canarys = |at: usize| {
                    let binding = &self.bindings[at];
                    (binding.canary.is_some(), canary_decode_profile(binding))
                };
                decodes_apart = [beside.decodes_apart(), beside.canary_decodes_apart(canarys)];
                let second = || second_ring_of(self, &positions, &beside, &rings);
                rings_apart = by_request && second().is_some();
            }
            // Refuse the spec's target source first if the estimate can
            // give a request to a binding that reads its number where the
            // whole prompt finds one that reads none, or no binding.
            let reads = |at: usize| {
                let binding = bindings.get(at);
                binding.is_some_and(|binding| reads_number(binding, &plain))
            };
            check_estimated_targets(self, &beside, &asked, reads)?;
            // The profiles that read a ring are asked first, ahead of the
            // rules below: a second such profile was refused where the
            // profiles are walked, ahead of them all. A host that states a
            // request the places of its own deciding profile is not asked:
            // the sides of one binding were held alike where the bindings
            // were walked.
            if !by_request {
                check_rings_alike(self, &positions, &beside, &rings)?;
            }
            if catalog.reads_holders_by_profile() {
                apart = beside.rows_apart(&holders);
            } else {
                check_holders_alike(&beside, &holders)?;
            }
            check_pairs_alike(&self.bindings, &beside)?;
            // A host that keys by the request's binding can read different
            // sources when the bindings' sessions rules differ.
            if !catalog.keys_by_binding() {
                check_keys_alike(self, &beside)?;
            }
            // A host whose requests are made of frames takes the estimate
            // where it decides a frame, and the frame was made where none
            // was taken. So the bindings that the estimate tells apart
            // state alike what a frame states of its request.
            if catalog.states_places_by_frames() {
                check_estimated_alike(self, &positions, &beside, &asked, &rings)?;
            }
        }
        check_admissions_alike(
            &self.bindings,
            &bindings,
            &asked,
            &held,
            &self.profiles,
            &self.admissions,
        )?;
        if self.bindings.is_empty() {
            // One profile, refused above when there are more.
            bindings.push(Binding {
                model: "*".into(),
                plan: Plan::Single,
                profile: 0,
                decode_profile: None,
                shadow: None,
                decode_shadow: None,
                sessions: None,
            });
        }
        needs.headers |= !self.view.headers.is_empty();
        let mut engine = Engine::built(build, bindings, self.generation, needs);
        #[cfg(feature = "in-process")]
        if let Some(admitted) = admitted {
            engine.admit(admitted);
        }
        // The table of priorities and each tenant's words, for the engine
        // that makes a request's band by them: under a document that
        // states a priority (an entry of `tenants`, `view.priority`) or reads one (a
        // binding's match, an admission that is on and states a load limit:
        // its queues take a request by its band). Under any other document
        // nothing reads a band: the engine holds no table, and a request
        // pays one test for it. An admission of rate limits alone reads
        // none.
        #[cfg(feature = "in-process")]
        {
            let states = self.tenants.values().any(|tenant| tenant.states_priority());
            let states = states || !super::is_default(&self.view.priority);
            let matched = |binding: &BindingSpec| binding.matcher.priority.is_some();
            let holds = engine.admitted().is_some_and(|on| on.has_load_limits());
            if states || holds || self.bindings.iter().any(matched) {
                // The table's header is read from here on: a name that the
                // host keeps to itself is refused where a document reads
                // it, and under no other document.
                let path = "view.priority.header".to_owned();
                check_header_name(&self.view.priority.header, path, denied_headers)?;
                engine.bound_tenants(&self.tenants, &self.view.priority);
            }
        }
        // The word of a host that holds requests, for the call such a host
        // makes under a controller: its own document may name no
        // admission.
        #[cfg(feature = "follower")]
        if catalog.holds_requests() {
            engine.host_holds_requests();
        }
        // Under a host that lends its ring `check_profile` held no prefix
        // depth to the view's blocks. The lent ring reads no block, and the
        // engine says which profiles it places. Every other profile keys by
        // its own blocks, and its depths are held to them here.
        if catalog.lends_rings() {
            for (at, (name, profile)) in self.profiles.iter().enumerate() {
                if !engine.placed_by_a_lent_ring(at) {
                    check_own_rings(name, profile, &self.view)?;
                }
            }
        }
        engine.set_explain_sample(self.explain.sample);
        for at in sheds {
            engine.shed_when_all_vetoed(at);
        }
        for at in keyed {
            engine.places_by_key(at);
        }
        for at in overridden {
            engine.allow_override(at);
        }
        for (at, within) in accounted {
            engine.accounts_within(at, within);
        }
        engine.rows_apart(&apart);
        // Each built binding stands at its place in the document: the
        // deferred check above passed.
        if matches_requests {
            engine.match_requests(asked);
        }
        // Behind what each binding asks: the engine turns those that ask.
        #[cfg(feature = "in-process")]
        {
            if decodes_apart[0] {
                engine.decode_by_request();
            }
            if decodes_apart[1] {
                engine.canary_decode_by_request();
            }
            if rings_apart {
                engine.rings_by_request();
            }
        }
        // A binding that lists labels holds its workers to them.
        for (at, mask) in held.into_iter().enumerate() {
            if mask != 0 {
                engine.hold_to_labels(at, mask);
            }
        }
        // A canary this build takes is one of a binding of one profile or
        // of a binding of a plan of several sides, which names its pair's
        // two sides and, under `epd`, its encode side: the deferred check
        // above passed every
        // other. The engine takes it where its profiles decide over what
        // the binding's own are handed, and says what it lacks where they
        // do not, by the side that lacks it.
        //
        // A canary profile of a binding of one profile may read a hash ring
        // by a place of its own. It is placed by that word where no ring
        // is lent, and where what makes the host's requests states the
        // canary profile's places for the requests the canary takes: the
        // placing calls do, and their sum says so. A lender with a maker
        // of its own states one list of places for both profiles. So does
        // a host whose requests are made of frames, which lends its ring
        // to the requests whose frames state a place: its one list is the
        // deciding profile's, the binding's own or a named one's, and no
        // canary profile's.
        //
        // A stated limit of such a canary beside a target source of the
        // view: by `percent` it holds every single request of its binding
        // to the request's number, also those that the binding's own
        // profile decides, since a share is drawn inside the decision. By
        // `tenants` and by `header` the number holds the canary's requests
        // alone (`Engine::names_worker_alone_at`).
        let places_apart = !catalog.states_places_by_frames() && states_deciding_places(catalog);
        for (at, binding) in self.bindings.iter().enumerate() {
            let Some(canary) = &binding.canary else {
                continue;
            };
            let plan = binding.plan.unwrap_or_default();
            let path = At::new(format!("bindings[{at}].canary"));
            let (Ok(sides), Some(by)) = (
                canary_sides(canary, plan, at, &path),
                canary_by(canary, &self.view),
            ) else {
                continue;
            };
            let place = |side: usize| {
                let (name, _) = sides[side].as_ref()?;
                positions.get(name).copied()
            };
            let taken = if plan == PlanName::Single {
                place(0).map_or(Ok(()), |profile| {
                    engine
                        .decides_a_share(at, profile, by, places_apart)
                        .map_err(|what| (0, what))
                })
            } else {
                engine.decides_a_pairs_share(at, [place(0), place(1), place(2)], by)
            };
            taken.map_err(|(side, what)| SpecError::NotInBuild {
                path: sides[side]
                    .as_ref()
                    .map_or(path.0, |(_, path)| path.clone()),
                what,
            })?;
        }
        Ok((engine, depth, signal_columns))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/document/spec/validate/tests.rs"]
mod tests;
