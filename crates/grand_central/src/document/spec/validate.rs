use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::Arc,
};

use self::{
    admission::{
        check_admissions, check_admissions_alike, check_binding_admission, load_limit_reads_sent,
        Host,
    },
    canary::{canary_by, canary_lacks, canary_sides, check_canary, check_shadow},
    profile::{accounting_of, check_own_rings, check_profile},
    refusal::{capacity_written_at, BLOCK_WITH_NO_ANSWER},
    sessions::{check_issued_id, check_session_rules, check_sessions, session_rule},
};
use super::{
    routing_key::{BindingSources, KeySources},
    selector, Admission, Assignment, BindingSpec, Bounds, HashDepth, HashDepths, HeaderMatch,
    IndexKind, IndexSpec, NamedPlugin, Needs, OverloadSpec, Override, PlanName, PlansSpec,
    PluginFailure, PolicySpec, PrioritySpec, ProfileNames, ProfileSpec, RoutingKeySpec,
    SessionsSpec, ShadowSpec, SignalSpec, SpecError, ViewSpec, API_VERSION, DENIED_HEADERS,
    DENIED_KEY_HEADERS, MAX_BLOCK_HASHES, MAX_CLIENT_SOURCES, MAX_ENGINES, MAX_HEADERS,
    MAX_KEY_BYTES, MAX_KEY_SOURCES, MAX_LABELS, MAX_PRIORITY_VALUES, MAX_SIGNALS, MAX_SIGNAL_NAME,
    MAX_SIGNAL_UNIT, MAX_ZONES, SIDES, STOCK,
};
#[cfg(feature = "in-process")]
use super::{FilterSpec, PickSpec, ScoreSpec, FILTERS, PICKERS, SCORERS};
use crate::{
    document::{Build, BuildFor},
    engine::{
        decision::KEPT,
        framework::{
            BesideAPair, Binding, CountedRings, Engine, HeaderAsked, HoldersNamed, Plan,
            RequestMatch, RingRead, Tenant,
        },
        view::MAX_LOAD_REPORT_AGE_MS,
    },
    load::signals::{column_named, SignalColumn},
    stages::{
        cost_terms::{signal_named, CostTerm},
        registry::{Callers, PluginHold, StageKind, StageRegistry},
    },
};

mod admission;
mod canary;
mod copies;
#[cfg(feature = "in-process")]
mod load_limits;
mod overload;
mod profile;
mod refusal;
mod sessions;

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

fn check_plans(plans: &PlansSpec, catalog: &StageRegistry) -> Result<(), SpecError> {
    if let Some(overflow) = plans.pd_pair.overflow.as_deref() {
        let at = At::new("plans.pd-pair.overflow");
        #[cfg(feature = "in-process")]
        if catalog.asks_controller() {
            return Err(SpecError::BadField {
                path: "plans.pd-pair.overflow".to_owned(),
                value: "set".to_owned(),
                reason: "supported only for in-process routing, not controller-backed policies",
            });
        }
        #[cfg(not(feature = "in-process"))]
        let _ = catalog;
        at.nonzero(
            "prefill_load_threshold",
            Some(overflow.prefill_load_threshold),
        )?;
        at.nonzero(
            "max_overflow_prompt_tokens",
            Some(overflow.max_overflow_prompt_tokens),
        )?;
        if overflow.decode_kv_ceiling_permille > 1000 {
            return Err(at.bad(
                "decode_kv_ceiling_permille",
                overflow.decode_kv_ceiling_permille,
                "between 0 and 1000",
            ));
        }
        if overflow.decode_surge_kv_threshold_permille == 0
            || overflow.decode_surge_kv_threshold_permille > 1000
        {
            return Err(at.bad(
                "decode_surge_kv_threshold_permille",
                overflow.decode_surge_kv_threshold_permille,
                "between 1 and 1000",
            ));
        }
        if overflow.prefill_kv_ceiling_permille > 1000 {
            return Err(at.bad(
                "prefill_kv_ceiling_permille",
                overflow.prefill_kv_ceiling_permille,
                "between 0 and 1000",
            ));
        }
        if overflow.decode_kv_ceiling_permille >= overflow.decode_surge_kv_threshold_permille {
            return Err(at.bad(
                "decode_kv_ceiling_permille",
                overflow.decode_kv_ceiling_permille,
                "below decode_surge_kv_threshold_permille",
            ));
        }
    }
    Ok(())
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

fn check_header_name(name: &str, path: String, denied: &[&str]) -> Result<(), SpecError> {
    check_header_outside(name, path, &DENIED_HEADERS, denied)
}

fn check_header_outside(
    name: &str,
    path: String,
    stock: &[&str],
    denied: &[&str],
) -> Result<(), SpecError> {
    if !super::RefusalSpec::is_header_name(name) {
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
    if !view.priority.is_default() {
        check_priority(&view.priority)?;
    }
    at.nonzero("block_size", view.block_size)?;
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
    // A refusal names the list's key, `runtimes`, even where the document wrote its first name,
    // `engines`, which is still read for one release (`ViewSpec::engines`).
    check_list(&view.engines, "view.runtimes", MAX_ENGINES)?;
    match &view.routing_key {
        Some(block) => check_routing_key(block, denied, &at.sub("routing_key")),
        None => Ok(()),
    }
}

/// A host's denied names are checked where a document reads the header ([`PolicySpec::built`]): the
/// unwritten name stands in every document.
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
        let at = || At::new(format!("index.{model}"));
        if !glob_ok(model) {
            return Err(SpecError::BadField {
                path: at().0,
                value: model.clone(),
                reason: "an id, `prefix*`, `*suffix` or `*`",
            });
        }
        let counts = [
            ("ttl_s", u64::from(spec.ttl_seconds())),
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
        if let Some(reads) = &spec.peer_reads {
            if reads.min_tokens == 0 {
                return Err(at().bad("peer_reads.min_tokens", 0, "above zero"));
            }
            if reads.domain_label.as_deref() == Some("") {
                return Err(at().bad("peer_reads.domain_label", "", "a label's key"));
            }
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

const SIGNAL_NAME_FORM: &str =
    "a lower-case name of letters, digits and underscores, at most 63 bytes";

fn named_as_a_signal(name: &str) -> bool {
    let mut bytes = name.bytes();
    name.len() <= MAX_SIGNAL_NAME
        && bytes.next().is_some_and(|first| first.is_ascii_lowercase())
        && bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// A signal no stage reads is allowed: a host's own stage may read it.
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

/// One column a name, in name order, so a name's place in the list is its column's number.
fn resolve_signals(signals: &BTreeMap<String, SignalSpec>) -> Arc<[SignalColumn]> {
    signals
        .iter()
        .zip(0u16..)
        .map(|((name, spec), column)| {
            SignalColumn::new(name, &spec.unit, column, spec.max_age_ms).across(spec.across_ranks)
        })
        .collect()
}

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
        let cap = tenant.cap(&every_other);
        if let Some(priority) = tenant
            .priority
            .filter(|priority| cap.is_some_and(|cap| *priority > cap))
        {
            return Err(At::new(format!("tenants.{id}")).bad(
                "priority",
                priority,
                "at most the tenant's cap: its `max_priority`, or that of `\"*\"`",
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
    if !cfg!(feature = "in-process") && !spec.view.priority.is_default() {
        deferred.note("view.priority".to_owned(), "a request's priority");
    }
    Ok(())
}

/// Holds each tenant named by a binding (`match` or `canary`) or a rate limit's `tenants`
/// map to the document's `tenants` section, refusing the first unlisted id by its path, or a
/// map's by the map's path ([`SpecError::TenantNotListed`]). `"*"` lists nobody (it stands for
/// requests no id names). A binding's empty id is left to the field's own check; a map's empty
/// id is refused here, since the section lists none ([`check_tenants`]).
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
    for (admission, written) in &spec.admissions {
        for (index, limit) in written.rate_limits.iter().enumerate() {
            if let Some(id) = limit.tenants.keys().find(|id| !listed(id)) {
                let path = format!("admissions.{admission}.rate_limits[{index}].tenants");
                let name = id.clone();
                return Err(SpecError::TenantNotListed { path, name });
            }
        }
    }
    Ok(())
}

enum Named {
    Field(CostTerm),
    Signal(SignalColumn),
}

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

/// A `prefix*` and a `*suffix` of one literal length match a common model and neither is the more
/// specific, so the pair is refused.
fn overlap<K: AsRef<str>>(keys: impl IntoIterator<Item = K>) -> Option<(K, K)> {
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

fn side(glob: &str) -> Option<(usize, usize)> {
    match (glob.strip_suffix('*'), glob.strip_prefix('*')) {
        _ if glob == "*" => None,
        (Some(prefix), _) => Some((0, prefix.len())),
        (_, Some(suffix)) => Some((1, suffix.len())),
        _ => None,
    }
}

/// The first thing this build lacks on the validator's walk, kept until the whole document's shape
/// has been read: a shape error outranks it.
#[derive(Default)]
struct Deferred(Option<SpecError>);

impl Deferred {
    fn note(&mut self, path: String, what: &'static str) {
        if self.0.is_none() {
            self.0 = Some(SpecError::NotInBuild { path, what });
        }
    }
}

struct NamedHold {
    failure: PluginFailure,
    hold: Box<dyn PluginHold>,
}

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

#[derive(Clone, Copy)]
struct StageInputs<'a> {
    catalog: &'a StageRegistry,
    signals: &'a [SignalColumn],
    plugins: &'a BTreeMap<&'a str, NamedHold>,
}

struct BindingContext<'a> {
    index: usize,
    view: &'a ViewSpec,
    denied: &'a [&'a str],
    profiles: &'a BTreeMap<&'a str, u16>,
    live_profiles: &'a BTreeSet<&'a str>,
    by_assignment: &'a [&'a str],
    stated: Stated,
    matches_requests: bool,
    names_profiles: bool,
    issues_session_ids: bool,
    holds_labels: bool,
    holders: &'a [Option<HoldersNamed>],
    rings: &'a [Option<RingRead>],
    states_deciding_places: bool,
    follows_first_decisions: bool,
    admissions: &'a BTreeMap<String, Admission>,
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

fn check_header_match(
    header: &HeaderMatch,
    view: &ViewSpec,
    denied: &[&str],
    at: &At,
) -> Result<u8, SpecError> {
    check_header_name(&header.name, at.field("name"), denied)?;
    check_unique(&header.values, &at.field("values"))?;
    header_place(view, &header.name).ok_or_else(|| SpecError::HeaderNotAllowed {
        path: at.field("name"),
        name: header.name.clone(),
    })
}

pub(super) fn header_place(view: &ViewSpec, name: &str) -> Option<u8> {
    let mut listed = view.headers.iter().zip(0..=u8::MAX);
    listed.find_map(|(listed, place)| (listed.as_str() == name).then_some(place))
}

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
        if !cfg!(feature = "in-process") {
            deferred.note(at.field("priority"), "the priority matcher");
        }
    }
    if let Some(header) = &m.header {
        let place = check_header_match(header, cx.view, cx.denied, &at.sub("header"))?;
        asked.header = Some(HeaderAsked::of(place, &header.values));
    }
    if let Some(prompt_tokens) = &m.prompt_tokens {
        check_bounds(prompt_tokens, &at.sub("prompt_tokens"))?;
        let least = prompt_tokens.min.unwrap_or(0);
        asked.prompt_size = Some((least, prompt_tokens.max.unwrap_or(u32::MAX)));
    }
    if let Some(uncached) = &m.uncached_tokens {
        check_bounds(uncached, &at.sub("uncached_tokens"))?;
        if cx.stated.estimates {
            let least = uncached.min.unwrap_or(0);
            asked.uncached = Some((least, uncached.max.unwrap_or(u32::MAX)));
        } else {
            deferred.note(at.field("uncached_tokens"), "the uncached-tokens matcher");
        }
    }
    Ok(asked)
}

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

fn labels_lack(holds: bool) -> Option<&'static str> {
    (!holds).then_some("holding a binding's workers to labels")
}

#[derive(Clone, Copy)]
struct Stated {
    tenants: bool,
    estimates: bool,
}

impl Stated {
    fn by(catalog: &StageRegistry) -> Self {
        Self {
            tenants: catalog.states_tenants(),
            estimates: catalog.estimates_uncached_tokens(),
        }
    }
}

/// Asked before any other check of the document: it reads the section's keys and two fields of a
/// binding, as written.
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

fn matches_estimate(binding: &BindingSpec, stated: Stated) -> bool {
    stated.estimates && binding.matcher.uncached_tokens.is_some()
}

const SHADOW_BESIDE_A_REQUEST_MATCH: &str =
    "a compare profile in a document that matches by a fact of the request";
const SHADOW_HOLDERS_BESIDE_A_REQUEST_MATCH: &str =
    "a compare profile that reads who holds a prompt in a document that matches by a fact of the request";
const SECOND_RING_BESIDE_A_REQUEST_MATCH: &str =
    "a second profile that reads a hash ring in a document that matches by a fact of the request";
const SECOND_RING_RULE_BESIDE_A_REQUEST_MATCH: &str =
    "a second profile that reads a hash ring by a rule of its own for one model's requests in a document that matches by a fact of the request";
const SECOND_HOLDERS_BESIDE_A_REQUEST_MATCH: &str =
    "a second profile that reads who holds a prompt by rows of its own for one model's requests in a document that matches by a fact of the request (both must read the same rows: where a `sample` parts them, write `pick: best` on both profiles, or one `sample` on both)";

struct UnderAPlan {
    holders: Option<&'static str>,
    ring: &'static str,
    ring_rule: &'static str,
    shadow_holders: &'static str,
    shadow_ring: &'static str,
    overload: &'static str,
}

impl UnderAPlan {
    const PD_PAIR: Self = Self {
        holders: None,
        ring: "a pair's side whose profile reads a hash ring on a binding that names a canary in a document that matches by a fact of the request",
        ring_rule: "a pair's side whose profile reads a hash ring by another rule than its other side's in a document that matches by a fact of the request",
        shadow_holders: "a pair's side whose compare profile reads who holds a prompt in a document that matches by a fact of the request",
        shadow_ring: "a pair's side whose compare profile reads a hash ring in a document that matches by a fact of the request",
        overload: "an overload block chosen by a fact of the request under the pd-pair plan",
    };
    const EPD: Self = Self {
        holders: Some("a side of the epd plan whose profile reads who holds a prompt in a document that matches by a fact of the request"),
        ring: "a side of the epd plan whose profile reads a hash ring on a binding that names a canary in a document that matches by a fact of the request",
        ring_rule: "a side of the epd plan whose profile reads a hash ring by another rule than another side's in a document that matches by a fact of the request",
        shadow_holders: "a side of the epd plan whose compare profile reads who holds a prompt in a document that matches by a fact of the request",
        shadow_ring: "a side of the epd plan whose compare profile reads a hash ring in a document that matches by a fact of the request",
        overload: "an overload block chosen by a fact of the request under the epd plan",
    };

    const fn of(plan: PlanName) -> Option<&'static Self> {
        match plan {
            PlanName::Single => None,
            PlanName::PdPair => Some(&Self::PD_PAIR),
            PlanName::Epd => Some(&Self::EPD),
        }
    }
}

const PLAN_BY_REQUEST: &str = "a plan chosen by a fact of the request";

const SESSIONS_KEY_BY_REQUEST: &str = "a sessions key chosen by a fact of the request";

fn note_beside_request_match(
    b: &BindingSpec,
    cx: &BindingContext<'_>,
    at: &At,
    deferred: &mut Deferred,
) {
    let plan = b.plan.unwrap_or_default();
    let under = UnderAPlan::of(plan);
    let holds = |name: &str| {
        let place = cx.profiles.get(name).copied();
        let named = place.and_then(|place| cx.holders.get(usize::from(place)));
        named.is_some_and(Option::is_some)
    };
    let shadow = b.compare.as_ref().and_then(|shadow| match (under, shadow) {
        (Some(_), _) => None,
        (None, ShadowSpec::Profile(name)) => {
            holds(name).then_some(SHADOW_HOLDERS_BESIDE_A_REQUEST_MATCH)
        }
        (None, ShadowSpec::Sides(_)) => Some(SHADOW_BESIDE_A_REQUEST_MATCH),
    });
    if let Some(what) = shadow {
        deferred.note(at.field("compare"), what);
    }
    let Some(under) = under else {
        return;
    };
    let ring_of = |name: &str| {
        let place = cx.profiles.get(name).copied();
        let read = place.and_then(|place| cx.rings.get(usize::from(place)));
        read.and_then(Option::as_ref)
    };
    let rings = |name: &str| ring_of(name).is_some();
    let canary = b.canary.is_some();
    let mut ahead: Option<(&str, &RingRead)> = None;
    for (side, profile) in b.profile.iter().flat_map(ProfileNames::sides) {
        let read = ring_of(profile);
        let ruled = |(named, first): (&str, &RingRead)| {
            named != profile && read.is_some_and(|own| !own.alike(first))
        };
        let apart = cx.states_deciding_places && ahead.is_some_and(ruled);
        ahead = ahead.or_else(|| read.map(|read| (profile, read)));
        let lacks = match under.holders {
            Some(what) if holds(profile) => Some(what),
            _ if canary && read.is_some() => Some(under.ring),
            _ => apart.then_some(under.ring_rule),
        };
        if let Some(what) = lacks {
            deferred.note(at.sub("profile").field(side), what);
        }
    }
    let shadows = match &b.compare {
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
            deferred.note(at.sub("compare").field(side), what);
        }
    }
    for (side, profile) in b.canary.iter().flat_map(|canary| canary.profile.sides()) {
        if rings(profile) {
            let path = at.sub("canary").sub("profile").field(side);
            deferred.note(path, under.ring);
        }
    }
}

struct Reached<'a> {
    every: bool,
    named: BTreeSet<&'a str>,
}

impl<'a> Reached<'a> {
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

    fn takes(&self, name: &str) -> bool {
        self.every || self.named.contains(name)
    }
}

fn own_names(binding: &BindingSpec) -> Vec<&str> {
    let own = binding.profile.iter().flat_map(ProfileNames::names);
    let mut names: Vec<&str> = own.collect();
    match &binding.compare {
        Some(ShadowSpec::Profile(name)) => names.push(name),
        Some(ShadowSpec::Sides(sides)) => names.extend(sides.values().map(String::as_str)),
        None => {}
    }
    names
}

fn canary_names(binding: &BindingSpec) -> Vec<&str> {
    let canary = binding.canary.iter();
    canary.flat_map(|canary| canary.profile.names()).collect()
}

fn states_deciding_places(catalog: &StageRegistry) -> bool {
    !catalog.lends_rings() || catalog.states_deciding_places()
}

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

fn check_holders_alike(
    bindings: &[BindingSpec],
    beside: &BesideAPair<'_>,
    holders: &[Option<HoldersNamed>],
    by_profile: bool,
) -> Result<(), SpecError> {
    let Some((at, phase)) = beside.second_holders(holders, by_profile) else {
        return Ok(());
    };
    let path = match bindings[at].plan.unwrap_or_default() {
        PlanName::Single => format!("bindings[{at}].profile"),
        PlanName::PdPair | PlanName::Epd => format!("bindings[{at}].profile.{}", phase.name()),
    };
    Err(SpecError::NotInBuild {
        path,
        what: SECOND_HOLDERS_BESIDE_A_REQUEST_MATCH,
    })
}

/// A later decode can match another binding, and the host can ask the first for the plan, overload
/// block and refusal rule before it knows the request, so these must agree.
fn check_pairs_alike(
    specs: &[BindingSpec],
    beside: &BesideAPair<'_>,
    refuses: impl Fn(usize) -> bool,
) -> Result<(), SpecError> {
    let overload = |b: &BindingSpec| b.overload.clone().unwrap_or_default();
    let mut stated = Vec::new();
    let mut numbers = Vec::with_capacity(specs.len());
    for (at, b) in specs.iter().enumerate() {
        let words = (b.plan.unwrap_or_default(), overload(b), refuses(at));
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
                let what = if plan == PlanName::Single {
                    super::SINGLE_BEHIND_A_PLAN_BY_REQUEST
                } else {
                    PLAN_BY_REQUEST
                };
                return differs(at.field("plan"), what);
            }
            if let Some(under) = UnderAPlan::of(plan) {
                if overload(earlier) != overload(later) {
                    return differs(at.field("overload"), under.overload);
                }
                return differs(
                    at.field("profile"),
                    "an overload refusal chosen by a fact of the request",
                );
            }
        }
    }
    Ok(())
}

#[cfg(feature = "in-process")]
fn canary_decode_profile(b: &BindingSpec) -> Option<&str> {
    let canary = b.canary.as_ref();
    let named = canary.and_then(|canary| canary.profile.of("decode"));
    named.or_else(|| b.profile.as_ref()?.of("decode"))
}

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

const KEY_BY_ESTIMATE: &str = "a key chosen by a request's estimated uncached tokens";
const RING_BY_ESTIMATE: &str =
    "a reading of a hash ring chosen by a request's estimated uncached tokens";

fn check_estimated_alike(
    document: &PolicySpec,
    positions: &BTreeMap<&str, u16>,
    beside: &BesideAPair<'_>,
    asked: &[RequestMatch],
    rings: &[Option<RingRead>],
    overriding: bool,
) -> Result<(), SpecError> {
    let specs = &document.bindings;
    let ring = |name: &str| {
        let place = positions.get(name).copied()?;
        Some((place, rings.get(usize::from(place))?.as_ref()?))
    };
    let binding_ring = |b: &BindingSpec| {
        let p = b.profile.as_ref()?;
        p.one()
            .and_then(ring)
            .or_else(|| p.of("prefill").and_then(ring))
            .or_else(|| p.of("decode").and_then(ring))
    };
    let encode_ring = |b: &BindingSpec| b.profile.as_ref()?.of("encode").and_then(ring);
    let rings_alike = |a: Option<(u16, &RingRead)>, b: Option<(u16, &RingRead)>| {
        matches!((a, b), (None, None))
            || matches!((a, b), (Some((i, r1)), Some((j, r2))) if i == j || r1.alike(r2))
    };
    let canary_ring = |b: &BindingSpec| {
        let name = (!overriding).then(|| b.canary.as_ref()?.profile.one())??;
        let second = ring(name)?;
        (*second.1 != RingRead::Apart && !rings_alike(binding_ring(b), Some(second)))
            .then_some(second)
    };
    let mut sources = BindingSources::of(document);
    for (first, earlier) in specs.iter().enumerate() {
        let Some((_, most)) = asked.get(first).and_then(|asks| asks.uncached) else {
            continue;
        };
        let own = sources.of_binding(earlier);
        let (first_ring, first_encode) = (binding_ring(earlier), encode_ring(earlier));
        let first_canary = canary_ring(earlier);
        if most != u32::MAX && beside.leaves_to_none(first) {
            let key = own.as_ref().map(|_| "view.routing_key".to_owned());
            check_estimated_alone(first, key, first_ring.is_some() || first_encode.is_some())?;
            if first_canary.is_some() {
                let path = format!("bindings[{first}].canary.profile");
                return Err(SpecError::NotInBuild {
                    path,
                    what: RING_BY_ESTIMATE,
                });
            }
        }
        let last = beside.reach_of_a_request(first).min(specs.len() - 1);
        let behind = specs.iter().enumerate().take(last + 1).skip(first + 1);
        for (second, later) in behind {
            if !beside.share_a_request(first, second) {
                continue;
            }
            let at = At::new(format!("bindings[{second}]"));
            let differs = |path, what| {
                let other = first;
                Err(SpecError::NotAlikeInBuild { path, what, other })
            };
            if own != sources.of_binding(later) {
                return differs(at.field("sessions"), KEY_BY_ESTIMATE);
            }
            if !rings_alike(first_ring, binding_ring(later))
                || !rings_alike(first_encode, encode_ring(later))
            {
                return differs(at.field("profile"), RING_BY_ESTIMATE);
            }
            if !rings_alike(first_canary, canary_ring(later)) {
                let field = if later.canary.is_some() {
                    "canary.profile"
                } else {
                    "profile"
                };
                return differs(at.field(field), RING_BY_ESTIMATE);
            }
        }
    }
    Ok(())
}

fn check_estimated_alone(
    first: usize,
    key: Option<String>,
    reads_ring: bool,
) -> Result<(), SpecError> {
    let at = At::new(format!("bindings[{first}]"));
    let lost = |path, what| Err(SpecError::NotInBuild { path, what });
    if let Some(path) = key {
        return lost(path, KEY_BY_ESTIMATE);
    }
    if reads_ring {
        return lost(at.field("profile"), RING_BY_ESTIMATE);
    }
    Ok(())
}

const TARGET_BY_ESTIMATE: &str = "a target source chosen by a request's estimated uncached tokens";

fn target_of(view: &ViewSpec) -> Option<usize> {
    let sources = &view.routing_key.as_ref()?.sources;
    sources.iter().position(|source| source.target)
}

enum TargetRead<'a> {
    No,
    Every,
    Tenants(Vec<&'a str>),
    Header(&'a str, Vec<&'a str>),
}

type Side<'a> = (&'a super::Match, Option<&'a HeaderAsked>);

/// True when `found` reads the number for every request `given` reads it for, among the requests
/// that both bindings' `header` and `tenant` matches admit. In the closures, a `None` given side
/// reads every request, and a `None` found side reads none.
fn target_covered(given: &TargetRead<'_>, found: &TargetRead<'_>, pair: [Side<'_>; 2]) -> bool {
    let has = |s: &[&str], v: &str| s.binary_search(&v).is_ok();
    let ten = pair[0].0.tenant.as_ref().or(pair[1].0.tenant.as_ref());
    let tenants = |[g, f]: [Option<&[&str]>; 2]| match ten {
        Some(t) => !g.is_none_or(|g| has(g, t)) || f.is_some_and(|f| has(f, t)),
        None => g.zip(f).is_some_and(|(g, f)| g.iter().all(|v| has(f, v))),
    };
    let headers = |name: &str, [g, f]: [Option<&[&str]>; 2]| {
        let [h0, h1] = pair.map(|(m, a)| m.header.as_ref().filter(|h| h.name == name).and(a));
        let [b0, b1] = [h0, h1].map(|h| h.map(HeaderAsked::values).filter(|v| !v.is_empty()));
        if let Some((base, other)) = match (b0, b1) {
            (Some(a), Some(b)) if a.len() > b.len() => Some((b, Some(a))),
            (Some(a), b) | (b, Some(a)) => Some((a, b)),
            (None, None) => None,
        } {
            let ok = |s: Option<&[&str]>, v: &str| s.is_none_or(|s| s.is_empty() || has(s, v));
            let mut vals = base
                .iter()
                .filter(|v| other.is_none_or(|o| o.binary_search(v).is_ok()));
            return vals.all(|v| !ok(g, v) || (f.is_some() && ok(f, v)));
        }
        match (g, f) {
            (_, Some([])) => h0.is_some() || h1.is_some() || g.is_some(),
            (Some(g), Some(f)) => !g.is_empty() && g.iter().all(|v| has(f, v)),
            _ => false,
        }
    };
    use TargetRead as R;
    let one = |r: &R<'_>, w: bool| match r {
        R::Tenants(t) => tenants([(!w).then_some(t.as_slice()), w.then_some(t.as_slice())]),
        R::Header(n, v) => headers(n, [(!w).then_some(v.as_slice()), w.then_some(v.as_slice())]),
        _ => false,
    };
    match (given, found) {
        (R::No, _) | (_, R::Every) => true,
        (R::Tenants(g), R::Tenants(f)) => tenants([Some(g), Some(f)]),
        (R::Header(a, g), R::Header(b, f)) if a == b => headers(a, [Some(g), Some(f)]),
        (g, f) => one(g, false) || one(f, true),
    }
}

fn reads_number<'a>(
    binding: &Binding,
    spec: &'a BindingSpec,
    positions: &BTreeMap<&str, u16>,
    plain: &[bool],
) -> TargetRead<'a> {
    let is_plain = |p: u16| plain.get(usize::from(p)).copied().unwrap_or(false);
    let decode = binding
        .decode_profile
        .filter(|_| binding.plan != Plan::Single);
    if is_plain(binding.profile) || decode.is_some_and(is_plain) {
        return TargetRead::Every;
    }
    let named = |n: &str| positions.get(n).copied().is_some_and(is_plain);
    let Some(c) = spec
        .canary
        .as_ref()
        .filter(|c| binding.plan == Plan::Single && c.profile.one().is_some_and(named))
    else {
        return TargetRead::No;
    };
    let sorted = |vals: &'a [String]| {
        let mut out: Vec<&str> = vals.iter().map(String::as_str).collect();
        out.sort_unstable();
        out
    };
    match (&c.header, c.tenants.as_slice()) {
        (Some(header), _) => TargetRead::Header(&header.name, sorted(&header.values)),
        (None, []) => TargetRead::Every,
        (None, tenants) => TargetRead::Tenants(sorted(tenants)),
    }
}

fn check_estimated_targets<'a>(
    document: &PolicySpec,
    beside: &BesideAPair<'_>,
    asked: &[RequestMatch],
    override_at: Option<usize>,
    reads: impl Fn(usize) -> TargetRead<'a>,
) -> Result<(), SpecError> {
    let Some(source) = target_of(&document.view) else {
        return Ok(());
    };
    let mut cache = Vec::new();
    cache.resize_with(document.bindings.len(), std::cell::OnceCell::new);
    let read = |i: usize| cache[i].get_or_init(|| reads(i));
    let unfound = |given: usize, found: Option<usize>| {
        let side = |i: usize| (&document.bindings[i].matcher, asked[i].header.as_ref());
        let first = side(given);
        let pair = [first, found.map_or((first.0, None), side)];
        override_at.is_none_or(|at| at == given)
            && !target_covered(read(given), found.map_or(&TargetRead::No, read), pair)
    };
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
        let last = beside.reach_of_a_request(first).min(count - 1);
        for second in first + 1..=last {
            let ends = [(upper, first, second), (lower, second, first)];
            let lost = |&(arises, given, found): &(bool, usize, usize)| {
                arises && unfound(given, Some(found))
            };
            let meet = || {
                asked
                    .get(second)
                    .is_some_and(|later| !own.apart_from(later))
            };
            if beside.share_a_request(first, second) && meet() && ends.iter().any(lost) {
                return Err(refused());
            }
        }
    }
    Ok(())
}

/// One set of thresholds stands for each worker, its registration's own over its program's default,
/// so a block that names a number is refused.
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
        let alone = match targets {
            0 => "client entries alone",
            _ => "a target entry and no source of a key",
        };
        return Err(at.bad("sources", alone, "a list of one to eight sources"));
    }
    Ok(())
}

const EVERY_REQUEST_BESIDE_A_SHADOW: &str =
    "under 100 beside `compare`: the canary would decide every request and the compare profile none";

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
        let Some(sessions) = cx.sessions.get(name) else {
            let reason = "a rule the document lists under `sessions`";
            return Err(at.bad("sessions", format!("{name:?}"), reason));
        };
        let routing_key = check_sessions(name, cx.view, at)?;
        if sessions.issue_session_id {
            let issued =
                check_issued_id(sessions, name, cx.index, cx.issues_session_ids, routing_key);
            if let Some((path, what)) = issued? {
                deferred.note(path, what);
            }
        }
    }
    let plan = b.plan.unwrap_or_default();
    let shadow = match &b.compare {
        Some(shadow) => check_shadow(shadow, plan, cx.profiles, cx.live_profiles, at)?,
        None => [None; 2],
    };
    if let Some(canary) = &b.canary {
        let at = at.sub("canary");
        check_canary(canary, plan, cx.index, cx.profiles, cx.view, cx.denied, &at)?;
        if b.compare.is_some() && canary.percent == Some(100) {
            return Err(at.bad("percent", 100, EVERY_REQUEST_BESIDE_A_SHADOW));
        }
        let lacks = canary_lacks(
            b,
            canary,
            cx.stated.tenants,
            cx.follows_first_decisions,
            &at,
        );
        if let Some((path, what)) = lacks {
            deferred.note(path, what);
        }
    }
    if b.profile_override == Override::Allowed && !cx.names_profiles {
        deferred.note(at.field("override"), "the profile override header");
    }
    check_binding_admission(b, cx.admissions, at)?;
    Ok(shadow)
}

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
    // No sessions rule places an item, so a by-assignment picker on the encode side would leave its
    // requests unplaced.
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
        if canary("encode").is_some_and(by_rule) {
            let at = at.sub("canary").sub("profile");
            deferred.note(at.field("encode"), BY_RULE_ON_THE_ENCODE_SIDE);
        }
    }
    let named = b.sessions.as_ref();
    let named = named.and_then(|name| Some((name, cx.sessions.get(name)?)));
    if let (Some(binding), Some((name, sessions))) = (built.as_mut(), named) {
        let rule = session_rule(sessions, name, cx.index, binding.plan)?;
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

const BY_RULE_ON_THE_ENCODE_SIDE: &str =
    "a picker that places by the sessions rule on the encode side";

const BY_RULE_ON_A_SIDE_LEFT_OUT: &str =
    "a picker that places by the sessions rule on a side the rule's `sides` leaves out";

impl PolicySpec {
    /// Predicate for whether any binding can reach a profile name, directly, as a shadow or
    /// canary, or through `override: allowed`; an empty bindings list reaches every profile.
    pub fn reached_profiles(&self) -> impl Fn(&str) -> bool + '_ {
        let reached = (!self.bindings.is_empty()).then(|| Reached::by(&self.bindings));
        move |name| reached.as_ref().is_none_or(|r| r.takes(name))
    }

    /// Validate the document and build the engine; the needs summary comes with it.
    pub fn validate(&self) -> Result<Engine, SpecError> {
        self.validate_with(&[])
    }

    /// [`PolicySpec::validate`] with the host's own denied header names (the configured tenant
    /// header) added to the built-in deny-list.
    pub fn validate_with(&self, denied_headers: &[&str]) -> Result<Engine, SpecError> {
        self.validate_in(&STOCK, denied_headers)
    }

    /// [`PolicySpec::validate_with`] over the stages `catalog` holds: the stock build's and the
    /// ones a host added in code, each named in the document as a built-in is.
    pub fn validate_in(
        &self,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<Engine, SpecError> {
        let (engine, _, _) = self.built(catalog, denied_headers)?;
        Ok(engine)
    }

    pub(in crate::document) fn built(
        &self,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<Build<Engine>, SpecError> {
        self.build_for(catalog, denied_headers, BuildFor::Validation)
    }

    pub(in crate::document) fn build_for(
        &self,
        catalog: &StageRegistry,
        denied_headers: &[&str],
        purpose: BuildFor<'_, Engine>,
    ) -> Result<Build<Engine>, SpecError> {
        // The host's judge, then its word on the document's callers, ahead of every check of the
        // content.
        catalog.judged(self)?;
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
        check_plans(&self.plans, catalog)?;
        let plugins = check_plugins(&self.plugins, &self.profiles, catalog)?;
        let signal_columns = resolve_signals(&self.signals);
        let mut deferred = Deferred::default();
        let reads = self.index.iter().find(|(_, at)| at.peer_reads.is_some());
        if let Some((model, _)) = reads.filter(|_| !catalog.names_peers()) {
            deferred.note(format!("index.{model}.peer_reads"), "naming a peer");
        }
        copies::check_shadows(self, catalog.sends_copies(), &mut deferred)?;
        let mut depth = HashDepths::default();
        let mut needs = Needs::default();
        let mut build = Engine::builder(catalog.own);
        let has_shadows = self
            .bindings
            .iter()
            .any(|binding| binding.compare.is_some());
        let stated = Stated::by(catalog);
        let matches_requests = matches_requests(&self.bindings, stated);
        // Noted by name: the built vector lines up with the document's
        // positions only once nothing is deferred.
        let mut by_assignment = Vec::new();
        let mut keyed = Vec::new();
        let mut accounted = Vec::new();
        let from = StageInputs {
            catalog,
            signals: &signal_columns,
            plugins: &plugins,
        };
        let mut holders = Vec::new();
        let mut rings = Vec::new();
        let mut plain = Vec::new();
        let mut reached = matches_requests.then(|| Reached::by(&self.bindings));
        let (mut ring_ahead, mut lone_ahead) = (false, false);
        // Override variants displace a binding's profile, and the copies' document leaves the
        // admissions out, after the base document checked the sent timing.
        let override_at = match &purpose {
            BuildFor::Override(at) => Some(*at),
            _ => None,
        };
        let overriding = override_at.is_some();
        let sent_checked = overriding || self.for_copies;
        for (name, profile) in &self.profiles {
            let (built, by_key, asked, sizes_sends) = check_profile(
                name,
                profile,
                &self.view,
                from,
                &mut depth,
                sent_checked || load_limit_reads_sent(self, name),
                |settings| build.sent_under(settings),
            )?;
            let within = accounting_of(profile);
            // A host with a maker of its own states a lent ring's place by the request's model
            // alone, so the profiles one model's requests reach must read the ring alike.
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
            build.push(built, asked, sizes_sends);
        }
        let host = Host {
            holds_requests: catalog.holds_requests(),
            states_tenants: stated.tenants,
            sizes_by_estimate: cfg!(feature = "in-process"),
            answers_refusal_blocks: catalog.answers_refusal_blocks(),
            counts_worker_load: catalog.counts_worker_load(),
        };
        check_admissions(self, &signal_columns, host, &mut deferred)?;
        if !host.answers_refusal_blocks {
            let b = &self.bindings;
            for (name, profile) in &self.profiles {
                if let Some(path) = capacity_written_at(profile, name) {
                    if b.is_empty() || reached.get_or_insert_with(|| Reached::by(b)).takes(name) {
                        deferred.note(path, BLOCK_WITH_NO_ANSWER);
                    }
                }
            }
        }
        check_tenants(self, stated.tenants, &mut deferred)?;
        check_tenants_listed(self)?;
        // The sticky rules, each by its own shape, ahead of the bindings that name them.
        check_session_rules(&self.sessions)?;
        // A binding addresses its profile by position in the built vector, which holds every
        // profile only once the deferred check has passed; the bound keeps the position in a u16.
        let mut positions: BTreeMap<&str, u16> = BTreeMap::new();
        for (i, name) in self.profiles.keys().enumerate() {
            let position = u16::try_from(i).map_err(|_| SpecError::TooManyProfiles {
                count: self.profiles.len(),
                max: u16::MAX,
            })?;
            positions.insert(name.as_str(), position);
        }
        #[cfg(feature = "in-process")]
        let admitted = {
            let sent = |settings| build.count_sent(settings);
            let share = load_limits::HostShare::of(catalog.reads_share(), catalog.states_hosts());
            load_limits::admitted_of(self, &signal_columns, sent, share, &mut deferred)?
        };
        let mut bindings = Vec::with_capacity(self.bindings.len());
        let mut live_profiles = BTreeSet::new();
        if has_shadows {
            live_profiles.extend(self.bindings.iter().flat_map(|binding| {
                let canary = binding.canary.iter().map(|canary| &canary.profile);
                let named = binding.profile.iter().chain(canary);
                named.flat_map(ProfileNames::names)
            }));
        }
        let mut overridden = Vec::new();
        let mut asked = Vec::with_capacity(self.bindings.len());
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
        debug_assert_eq!(
            bindings.len(),
            self.bindings.len(),
            "every binding is built once the deferred check has passed"
        );
        // A match by the estimate reads a request's block hashes whole: the placing call hashes
        // each prompt and takes the estimate ahead of the request's binding.
        if asked.iter().any(|asks| asks.uncached.is_some()) {
            depth.deepen(HashDepth::Whole, true);
        }
        let rules = self.resolve_overload(catalog, denied_headers, purpose)?;
        let mut apart = Vec::new();
        #[cfg(feature = "in-process")]
        let mut decodes_apart = [false; 2];
        #[cfg(feature = "in-process")]
        let mut rings_apart = false;
        if matches_requests {
            let beside = BesideAPair::of(&bindings, &asked);
            let by_request = states_deciding_places(catalog);
            #[cfg(feature = "in-process")]
            {
                let canarys = |at: usize| {
                    let binding = &self.bindings[at];
                    (binding.canary.is_some(), canary_decode_profile(binding))
                };
                decodes_apart = [beside.decodes_apart(), beside.canary_decodes_apart(canarys)];
                let second = || second_ring_of(self, &positions, &beside, &rings);
                rings_apart = by_request && second().is_some();
            }
            let reads = |i| reads_number(&bindings[i], &self.bindings[i], &positions, &plain);
            check_estimated_targets(self, &beside, &asked, override_at, reads)?;
            // The ring profiles are checked ahead of the rules below; a host that states the
            // deciding profile's places is not asked here.
            if !by_request {
                check_rings_alike(self, &positions, &beside, &rings)?;
            }
            let by_profile = catalog.reads_holders_by_profile();
            check_holders_alike(&self.bindings, &beside, &holders, by_profile)?;
            if by_profile {
                apart = beside.rows_apart(&holders);
            }
            let refuses = |at: usize| rules.as_ref().is_some_and(|rules| rules[at].0);
            check_pairs_alike(&self.bindings, &beside, refuses)?;
            if !catalog.keys_by_binding() {
                check_keys_alike(self, &beside)?;
            }
            if catalog.states_places_by_frames() {
                check_estimated_alike(self, &positions, &beside, &asked, &rings, overriding)?;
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
        if self.plans.pd_pair.overflow.is_some() {
            needs.loads = true;
            needs.prompt_size = true;
        }
        let mut engine = Engine::built(build, bindings, self.generation, needs);
        engine.set_pd_overflow(self.plans.pd_pair.overflow.as_deref().copied());
        #[cfg(feature = "in-process")]
        {
            let states = self.tenants.values().any(|tenant| tenant.states_priority());
            let states = states || !self.view.priority.is_default();
            let matched = |binding: &BindingSpec| binding.matcher.priority.is_some();
            let holds = admitted.as_ref().is_some_and(|on| {
                on.queues_requests()
                    || (on.has_load_limits()
                        && (uses_added_stage(&self.profiles) || catalog.asks_controller()))
            });
            if states || holds || self.bindings.iter().any(matched) {
                // The table's header is read from here on: a name the host keeps to itself is
                // refused where a document reads it, and under no other document.
                let path = "view.priority.header".to_owned();
                check_header_name(&self.view.priority.header, path, denied_headers)?;
                engine.bound_tenants(&self.tenants, &self.view.priority);
            }
        }
        #[cfg(feature = "follower")]
        if catalog.holds_requests() {
            engine.host_holds_requests();
        }
        // Under a host that lends its ring, `check_profile` held no prefix depth to the view's
        // blocks; profiles the lent ring does not place are checked here.
        if catalog.lends_rings() {
            for (at, (name, profile)) in self.profiles.iter().enumerate() {
                if !engine.placed_by_a_lent_ring(at) {
                    check_own_rings(name, profile, &self.view)?;
                }
            }
        }
        engine.set_explain_sample(self.explain.sample);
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
        if matches_requests {
            engine.match_requests(asked);
        }
        #[cfg(feature = "in-process")]
        if let Some(admitted) = admitted {
            engine.admit(admitted);
        }
        #[cfg(feature = "in-process")]
        {
            engine.finds_share = !self.for_copies
                && catalog.reads_share()
                && !catalog.states_hosts()
                && catalog.finds_share();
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
        for (at, mask) in held.into_iter().enumerate() {
            if mask != 0 {
                engine.hold_to_labels(at, mask);
            }
        }
        let places_apart = states_deciding_places(catalog);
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
        if let Some(rules) = rules {
            self.check_overload_filters(catalog, denied_headers)?;
            for (at, (live, shadow)) in rules.into_iter().enumerate() {
                engine.set_overload_refusal(at, live, shadow);
            }
        }
        Ok((engine, depth, signal_columns))
    }
}

#[cfg(feature = "in-process")]
fn uses_added_stage(profiles: &BTreeMap<String, ProfileSpec>) -> bool {
    profiles.values().any(|profile| {
        profile.filter.iter().any(|stage| match stage {
            FilterSpec::Name(name) => !FILTERS.contains(&name.as_str()),
            FilterSpec::Params(_) => false,
            FilterSpec::Added { .. } => true,
        }) || profile.score.iter().any(|stage| match stage {
            ScoreSpec::Name(name) => !SCORERS.contains(&name.as_str()),
            ScoreSpec::Params(_) => false,
            ScoreSpec::Added { .. } => true,
        }) || match &profile.pick {
            PickSpec::Name(name) => !PICKERS.contains(&name.as_str()),
            PickSpec::Params(_) => false,
            PickSpec::Added { .. } => true,
        }
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/document/spec/validate/tests.rs"]
mod tests;
