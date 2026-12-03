//! The checks of a document's `admissions` and of the bindings that name
//! one: an admission's name and each of its fields by the field's path, the
//! name a binding writes, a line's side against the plan of each binding
//! that names its admission, and the words the bindings of one model state
//! alike. An admission that is off, and one that no binding names, is
//! checked for its shape as any other is. No build runs an admission yet:
//! one that is on is refused by name, behind every check of shape.

use std::collections::BTreeMap;

use super::{
    check_bounds, named_as_a_signal, named_term, profile::capacity_of, At, Deferred, Named,
    SIGNAL_NAME_FORM,
};
use crate::{
    document::spec::{
        Admission, AdmissionLine, AdmissionMode, BindingAdmission, BindingSpec, Bounds, Capacity,
        PlanName, PolicySpec, ProfileSpec, SpecError, COST_PARAMETER_LIMIT, MAX_ADMISSIONS,
        MAX_ADMISSION_LINES, MAX_ADMISSION_WAIT_MS, SIDES,
    },
    engine::framework::{Binding, OfOneModel, RequestMatch},
    load::signals::SignalColumn,
    stages::cost_terms::signal_named,
};

/// What this build lacks under an admission that is on: no engine holds a
/// request yet.
const ADMISSION_ON: &str = "an admission that is on";

/// What this build lacks under a host that states no priority band: every
/// request there is in band 0, so an admission that is on would hold none
/// or all.
const ON_WITH_NO_BANDS: &str = "an admission that is on, under a host that states no priority band";

/// What this build lacks under a host that does not hold requests: a held
/// request would be refused where the document says that it waits.
const ENFORCE_WITH_NO_HOLD: &str = "an admission in `enforce`, under a host that holds no request";

/// Why a binding's reserved block that is switched on is refused: the
/// block v1 reserved stays off, and a binding names an admission of the
/// document's `admissions` instead.
const RESERVED_ADMISSION_ON: &str =
    "the block is reserved and stays off: name an admission of `admissions` instead";

/// What a refusal shows where a field with no default is left out.
const UNSET: &str = "unset";

/// What the retry range is held to: both of its ends are written.
const BOTH_ENDS: &str = "a range with both min and max";

/// Why a list of `limits` that holds a rule is refused.
const RESERVED_LIMITS: &str = "the list is reserved for a rate limit: write no rule in it";

/// The one word two bindings of one plan state apart: each names another
/// admission. Two names would keep two orders over one pool.
const SECOND_ADMISSION: &str = "a second admission among a model's bindings of one plan";

/// The second word: two bindings of one admission state other labels, so
/// they read other workers.
const OTHER_LABELS: &str = "an admission whose bindings of one model state other `match.labels`";

/// The third word: the profiles of one side keep two tallies of sends.
const OTHER_TALLY: &str =
    "an admission whose profiles of one side state another `sent_ttl_ms` or `sent_report_delay_ms`";

/// What a host says on its catalog that an admission asks of it.
#[derive(Clone, Copy)]
pub(super) struct Host {
    /// Whether the host states each request's priority band.
    pub(super) states_bands: bool,
    /// Whether the host holds a request on a ticket until its turn.
    pub(super) holds_requests: bool,
}

/// Checks the admissions `spec` lists: their count, each name, which is
/// written as a signal's, and each field by its path. `signals` are the
/// document's, resolved. An admission that is on is noted in `deferred`,
/// by what `host` says first and by this build's own lack last.
pub(super) fn check_admissions(
    spec: &PolicySpec,
    signals: &[SignalColumn],
    host: Host,
    deferred: &mut Deferred,
) -> Result<(), SpecError> {
    if spec.admissions.len() > MAX_ADMISSIONS {
        return Err(SpecError::TooManyListed {
            path: "admissions",
            count: spec.admissions.len(),
            max: MAX_ADMISSIONS,
        });
    }
    for (name, admission) in &spec.admissions {
        if !named_as_a_signal(name) {
            return Err(SpecError::BadField {
                path: "admissions".to_owned(),
                value: name.clone(),
                reason: SIGNAL_NAME_FORM,
            });
        }
        let at = At::new(format!("admissions.{name}"));
        check_admission(admission, spec, signals, &at)?;
        if !admission.enabled {
            continue;
        }
        if !host.states_bands {
            deferred.note(at.field("enabled"), ON_WITH_NO_BANDS);
        }
        if admission.mode == AdmissionMode::Enforce && !host.holds_requests {
            deferred.note(at.field("mode"), ENFORCE_WITH_NO_HOLD);
        }
        deferred.note(at.field("enabled"), ADMISSION_ON);
    }
    Ok(())
}

/// One admission's fields, in the order the policy spec page lists them.
fn check_admission(
    admission: &Admission,
    spec: &PolicySpec,
    signals: &[SignalColumn],
    at: &At,
) -> Result<(), SpecError> {
    check_bounds(&admission.priority, &at.sub("priority"))?;
    let lines = admission.lines.len();
    if lines == 0 {
        return Err(at.bad("lines", "[]", "a list of 1 to 4 lines"));
    }
    if lines > MAX_ADMISSION_LINES {
        return Err(at.bad("lines", format!("{lines} lines"), "a list of 1 to 4 lines"));
    }
    let mut counts_sends = false;
    for (index, line) in admission.lines.iter().enumerate() {
        let at = At::new(format!("{}.lines[{index}]", at.0));
        counts_sends |= check_line(line, spec, signals, &at)?;
    }
    // A report states a send late. A line that counts the engine's own
    // sends holds the room a send takes until a report states it.
    if !counts_sends {
        return Err(at.bad(
            "lines",
            "no `sent.` term",
            "a list with a line that names a `sent.` term: a line counts the engine's own sends",
        ));
    }
    // The longest wait, the cap and the retry range have no default: each
    // is an operator's promise, and one left out is refused by its path.
    let reason = "a whole number from 1 to 3599999";
    match admission.queue_timeout_ms {
        Some(ms) if (1..=MAX_ADMISSION_WAIT_MS).contains(&ms) => {}
        Some(ms) => return Err(at.bad("queue_timeout_ms", ms, reason)),
        None => return Err(at.bad("queue_timeout_ms", UNSET, reason)),
    }
    let reason = "a whole number from 1 to 65535";
    match admission.queue_size {
        Some(0) => return Err(at.bad("queue_size", 0, reason)),
        Some(_) => {}
        None => return Err(at.bad("queue_size", UNSET, reason)),
    }
    let range_at = at.sub("retry_after_s");
    match &admission.retry_after_s {
        Some(range) => check_retry_range(range, &range_at)?,
        None => {
            return Err(SpecError::BadField {
                path: range_at.0,
                value: UNSET.to_owned(),
                reason: BOTH_ENDS,
            });
        }
    }
    if !(admission.share > 0.0 && admission.share <= 1.0) {
        return Err(at.bad("share", admission.share, "a number above 0, at most 1"));
    }
    // An empty list holds no rule and reads as the key left out.
    if admission
        .limits
        .as_ref()
        .is_some_and(|rules| !rules.is_empty())
    {
        return Err(SpecError::Reserved {
            path: at.field("limits"),
            reason: RESERVED_LIMITS,
        });
    }
    Ok(())
}

/// The range a refusal's retry hint is drawn from: both ends written, each
/// a second or more, the least at or under the most.
fn check_retry_range(range: &Bounds<u16>, at: &At) -> Result<(), SpecError> {
    let (Some(min), Some(max)) = (range.min, range.max) else {
        let written = match (range.min, range.max) {
            (Some(min), _) => format!("{{ min: {min} }}"),
            (_, Some(max)) => format!("{{ max: {max} }}"),
            _ => "{}".to_owned(),
        };
        return Err(SpecError::BadField {
            path: at.0.clone(),
            value: written,
            reason: BOTH_ENDS,
        });
    };
    for (name, seconds) in [("min", min), ("max", max)] {
        if seconds == 0 {
            return Err(at.bad(name, 0, "a whole number of seconds from 1 to 65535"));
        }
    }
    check_bounds(range, at)
}

/// One pressure line under `at`: its side, its sum, its capacity and its
/// two shares. The answer is whether the line counts the engine's own
/// sends: whether its sum names a `sent.` term.
///
/// A line reads the workers of a pool and nothing of one request, so a
/// name of a request's own value or of a candidate's is refused. A report
/// that grew stale closes the line's gate, so a line that reads a load
/// report needs the view's age limit, and one that reads a signal needs
/// that signal's.
fn check_line(
    line: &AdmissionLine,
    spec: &PolicySpec,
    signals: &[SignalColumn],
    at: &At,
) -> Result<bool, SpecError> {
    if let Some(side) = &line.pool {
        if !SIDES.contains(&side.as_str()) {
            let reason = "a side: single, prefill, decode or encode";
            return Err(at.bad("pool", side, reason));
        }
    }
    if line.used.is_empty() {
        return Err(at.bad("used", "{}", "at least one field with its coefficient"));
    }
    let mut counts_sends = false;
    for (name, &coefficient) in &line.used {
        if name.starts_with("request.") || name.starts_with("candidate.") {
            let reason =
                "a value of the pool's workers: a line reads none of a request or of a candidate";
            return Err(at.bad("used", name, reason));
        }
        let term = named_term(signals, at, "used", name)?;
        let sends = matches!(&term, Named::Field(field) if field.reads_sent());
        let limit = COST_PARAMETER_LIMIT;
        if coefficient == 0.0 || !(-limit..=limit).contains(&coefficient) {
            let reason = "a finite number other than zero, of magnitude at most 1e15";
            return Err(at.sub("used").bad(name, coefficient, reason));
        }
        if sends && coefficient < 0.0 {
            let reason = "a number above zero: a `sent.` term counts sends";
            return Err(at.sub("used").bad(name, coefficient, reason));
        }
        match term {
            Named::Field(field) if field.reads_load() => needs_view_age(spec)?,
            Named::Field(_) => {}
            Named::Signal(_) => needs_signal_age(spec, name)?,
        }
        counts_sends |= sends;
    }
    capacity_of(&line.capacity, signals, at)?;
    if let Capacity::Field(name) = &line.capacity {
        needs_signal_age(spec, name)?;
    }
    if !(0.0..1.0).contains(&line.headroom) {
        return Err(at.bad("headroom", line.headroom, "a number from 0 to under 1"));
    }
    if !(line.reopen > 0.0 && line.reopen <= 1.0) {
        return Err(at.bad("reopen", line.reopen, "a number above 0, at most 1"));
    }
    Ok(counts_sends)
}

/// A line that reads a load report needs the view's age limit of reports.
fn needs_view_age(spec: &PolicySpec) -> Result<(), SpecError> {
    if spec.view.max_report_age_ms.is_some() {
        return Ok(());
    }
    Err(SpecError::BadField {
        path: "view.max_report_age_ms".to_owned(),
        value: UNSET.to_owned(),
        reason:
            "an age limit: an admission's line reads a load report, and a stale one closes its gate",
    })
}

/// A line that reads the signal `written` names (`signal.<name>`) needs
/// that signal's age limit. A name that is no declared signal's was
/// refused where the line names it.
fn needs_signal_age(spec: &PolicySpec, written: &str) -> Result<(), SpecError> {
    let Some(name) = signal_named(written) else {
        return Ok(());
    };
    match spec.signals.get(name) {
        Some(signal) if signal.max_age_ms.is_none() => Err(SpecError::BadField {
            path: format!("signals.{name}.max_age_ms"),
            value: UNSET.to_owned(),
            reason: "an age limit: an admission's line reads the signal, and a stale value closes its gate",
        }),
        _ => Ok(()),
    }
}

/// A binding's `admission` under `at`, the binding's own path. The block
/// v1 reserved stays off. A name is an admission the document lists, and
/// each line of that admission reads a side of the binding's plan: a line
/// that names no pool reads the one side of `single`.
pub(super) fn check_binding_admission(
    binding: &BindingSpec,
    admissions: &BTreeMap<String, Admission>,
    at: &At,
) -> Result<(), SpecError> {
    let name = match &binding.admission {
        Some(BindingAdmission::Named(name)) => name,
        Some(BindingAdmission::Reserved(block)) if block.enabled => {
            return Err(SpecError::Reserved {
                path: at.sub("admission").field("enabled"),
                reason: RESERVED_ADMISSION_ON,
            });
        }
        Some(BindingAdmission::Reserved(_)) | None => return Ok(()),
    };
    let Some(admission) = admissions.get(name) else {
        let reason = "an admission the document lists under `admissions`";
        return Err(at.bad("admission", format!("{name:?}"), reason));
    };
    let plan = binding.plan.unwrap_or_default();
    let reason = "an admission whose every line reads a side of the binding's plan";
    for (index, line) in admission.lines.iter().enumerate() {
        let side = match (&line.pool, plan) {
            (Some(side), _) => side.as_str(),
            (None, PlanName::Single) => "single",
            (None, _) => {
                let written = format!("{name:?}, whose lines[{index}] names no pool");
                return Err(at.bad("admission", written, reason));
            }
        };
        if !plan.sides().contains(&side) {
            let written = format!("{name:?}, whose lines[{index}] reads the {side} pool");
            return Err(at.bad("admission", written, reason));
        }
    }
    Ok(())
}

/// The profile a binding names for `side`: its one profile, or the side's
/// own under `profiles`.
fn profile_of<'a>(binding: &'a BindingSpec, side: &str) -> Option<&'a str> {
    let one = binding.profile.as_deref().filter(|_| side == "single");
    one.or_else(|| binding.profiles.get(side).map(String::as_str))
}

/// Whether the profiles `earlier` and `later` name for one side keep one
/// tally of sends, on each side both name: the same `sent_ttl_ms` and the
/// same `sent_report_delay_ms`.
fn keep_one_tally(
    earlier: &BindingSpec,
    later: &BindingSpec,
    profiles: &BTreeMap<String, ProfileSpec>,
) -> bool {
    let tally = |binding: &BindingSpec, side: &str| {
        let profile = profiles.get(profile_of(binding, side)?)?;
        Some((profile.sent_ttl_ms, profile.sent_report_delay_ms))
    };
    SIDES.iter().all(|side| {
        let (first, second) = (tally(earlier, side), tally(later, side));
        first.is_none() || second.is_none() || first == second
    })
}

/// Holds the bindings that take requests of one model to state an
/// admission's three words alike ([`OfOneModel`]). Those of one plan name
/// one admission among them: each names it, or names none. The bindings of
/// one admission state the same `match.labels`, and their profiles of one
/// side keep one tally of sends.
///
/// A word that differs is refused at the later binding's `admission`, with
/// the place of the earlier one. `specs` and `bindings` are the document's
/// bindings and the built ones, place for place, `asked` what each asks of
/// a request, and `profiles` the document's.
///
/// Two bindings that name an admission are read against each other, and
/// whether they take requests of one model is asked of the two that state
/// a word apart alone.
pub(super) fn check_admissions_alike(
    specs: &[BindingSpec],
    bindings: &[Binding],
    asked: &[RequestMatch],
    profiles: &BTreeMap<String, ProfileSpec>,
) -> Result<(), SpecError> {
    // The bindings that name an admission, each by its place and the name.
    let mut named = Vec::new();
    for (at, binding) in specs.iter().enumerate() {
        if let Some(BindingAdmission::Named(name)) = &binding.admission {
            named.push((at, name.as_str()));
        }
    }
    if named.len() < 2 {
        return Ok(());
    }
    let of_one_model = OfOneModel::of(bindings, asked);
    for (place, &(first, name)) in named.iter().enumerate() {
        for &(second, other) in &named[place + 1..] {
            let (earlier, later) = (&specs[first], &specs[second]);
            let one_plan = earlier.plan.unwrap_or_default() == later.plan.unwrap_or_default();
            let what = if name != other {
                one_plan.then_some(SECOND_ADMISSION)
            } else if earlier.matcher.labels != later.matcher.labels {
                Some(OTHER_LABELS)
            } else if keep_one_tally(earlier, later, profiles) {
                None
            } else {
                Some(OTHER_TALLY)
            };
            let Some(what) = what else {
                continue;
            };
            if of_one_model.share(first, second) {
                return Err(SpecError::NotAlikeInBuild {
                    path: format!("bindings[{second}].admission"),
                    what,
                    other: first,
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../../../tests/unit/document/spec/validate/admission/tests.rs"]
mod tests;
