//! The pressure lines of the admissions that are on, and their limits,
//! built for the engine that keeps them.
//!
//! An admission under `log-only` judges each request of a band it holds
//! and counts what it would hold. It holds no request. Its lines are the
//! document's: each line's sum by the names of `has-room`, its capacity
//! less the headroom, its reopen mark, the pool of its side and that
//! side's count of sends.
//!
//! An admission under `enforce` holds requests, under a host that says it
//! holds them: the engine keeps the words of its hold beside its lines
//! ([`Hold`]).
//!
//! What this build does not run is noted by its path, behind the checks
//! of the admissions' shape and of what they ask of a host
//! ([`check_admissions`](super::admission::check_admissions)): a `share`
//! under 1 beside `log-only`, a line that reads a signal, an admission
//! under the plan `epd`, one on a binding that lists labels, one whose
//! bindings keep two counts of sends on one side, and one beside a
//! sessions rule that keeps its picks from the profile.
//!
//! An admission's limits are built here too, each with its budget by the
//! admission's `share` and in its own mode. The words of a line are asked
//! of an admission that states one: an admission with no line holds no
//! request, reads no pool, and keeps no count of sends.

use std::sync::Arc;

use super::{
    admission::{keep_one_tally, profile_of},
    named_term, At, Deferred, Named,
};
use crate::{
    document::spec::{
        AdmissionLimit, AdmissionMode, BindingAdmission, BindingSpec, PlanName, PolicySpec,
        RulePlaced, SpecError,
    },
    engine::framework::{
        admission::{Admitted, Hold, LineRule},
        limits::Limit,
    },
    load::signals::SignalColumn,
    stages::cost_terms::Coefficients,
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

/// What this build lacks under the plan `epd`: no line reads its pools
/// yet.
const ON_UNDER_EPD: &str = "an admission that is on, under the plan `epd`";

/// What this build lacks where two bindings of one admission keep two
/// counts of sends on one side: an admission's line reads one count.
const SECOND_TALLY: &str = "an admission that is on, whose bindings' profiles of one side state \
                            another `sent_ttl_ms` or `sent_report_delay_ms`";

/// What this build lacks beside a sessions rule that keeps its picks from
/// the profile: no count of sends takes such a pick's send, and an
/// admission's lines count sends. They would read none of them.
const ON_BESIDE_UNTOLD: &str =
    "an admission that is on, beside a `sessions.rule_placed` of `untold`";

/// What this build lacks under a `share` below 1 beside `log-only`: the
/// judge of that mode reads no share. The step that holds requests reads
/// it (`mode: enforce`): it keeps what this host added to a line apart
/// from what the reports state, and a share is a part of the room
/// between the two.
const SHARE_UNDER_ONE: &str = "an admission that is on under `log-only`, whose `share` is under 1";

/// Whether `binding` names the admission `name`.
fn names(binding: &BindingSpec, name: &str) -> bool {
    matches!(&binding.admission, Some(BindingAdmission::Named(named)) if named == name)
}

/// What the engine keeps of the admissions `spec` turns on, each with the
/// bindings that name it: `None` where it turns none on. An admission that
/// no binding names does nothing. One that states lines is turned on with
/// them, and one that states limits with those: an admission of both is
/// both. `signals` are the document's, resolved.
/// `sent` hands out the count of sends under a profile's two settings: a
/// line with a `sent.` term makes the profiles of its side keep that
/// count, as a `least-cost` with such a term does. A line that names a
/// signal, in its sum or as its capacity, has the engine keep the
/// document's signals ([`Admitted::name_signals`]).
///
/// # Errors
///
/// A name of a line's sum that reads neither a field of this build nor a
/// signal the document declares, and a capacity that is neither a finite
/// number above zero nor such a signal.
pub(super) fn admitted_of(
    spec: &PolicySpec,
    signals: &[SignalColumn],
    mut sent: impl FnMut(SentSettings) -> Arc<DispatchCredit>,
    deferred: &mut Deferred,
) -> Result<Option<Admitted>, SpecError> {
    let max_age = spec.view.max_report_age_ms;
    let max_age_micros = max_age.map_or(u64::MAX, |ms| ms.saturating_mul(1000));
    let mut admitted = Admitted::new(spec.bindings.len(), max_age_micros);
    let (mut any, mut reads) = (false, false);
    for (name, admission) in &spec.admissions {
        let bindings = spec.bindings.iter().enumerate();
        let named: Vec<_> = bindings
            .filter(|(_, binding)| names(binding, name))
            .collect();
        let Some((_, first)) = named.first().filter(|_| admission.enabled) else {
            continue;
        };
        let at = At::new(format!("admissions.{name}"));
        let lined = !admission.lines.is_empty();
        let enforce = admission.mode == AdmissionMode::Enforce;
        // A limit's budget is its amount by the share: the lack is a line's.
        if lined && !enforce && admission.share < 1.0 {
            deferred.note(at.field("share"), SHARE_UNDER_ONE);
        }
        for (place, binding) in &named {
            let path = || format!("bindings[{place}].admission");
            if binding.plan == Some(PlanName::Epd) {
                deferred.note(path(), ON_UNDER_EPD);
            }
            // A line reads one count of sends a side: the first binding's.
            if lined && !keep_one_tally(first, binding, &spec.profiles) {
                deferred.note(path(), SECOND_TALLY);
            }
        }
        // No count takes the send of a pick that a sessions rule keeps from
        // its profile, whichever binding states the rule: its workers may be
        // a line's, and an admission's lines count sends. A limit counts
        // no send: an admission with no line stands beside such a rule.
        for (place, binding) in spec.bindings.iter().enumerate() {
            let rule = binding.sessions.as_ref();
            if lined && rule.is_some_and(|rule| rule.rule_placed == RulePlaced::Untold) {
                let path = format!("bindings[{place}].sessions.rule_placed");
                deferred.note(path, ON_BESIDE_UNTOLD);
            }
        }
        let mut rules = Vec::with_capacity(admission.lines.len());
        for (index, line) in admission.lines.iter().enumerate() {
            let at = At::new(format!("{}.lines[{index}]", at.0));
            let mut terms = Vec::with_capacity(line.used.len());
            let mut signal_terms = Vec::new();
            for (written, &coefficient) in &line.used {
                match named_term(signals, &at, "used", written)? {
                    Named::Field(term) => terms.push((term, coefficient)),
                    Named::Signal(signal) => signal_terms.push((signal, coefficient)),
                }
            }
            // Under a signal the capacity is one: each worker's value scales
            // the line's bound.
            let (capacity, by_signal) = super::profile::capacity_of(&line.capacity, signals, &at)?;
            reads |= !signal_terms.is_empty() || by_signal.is_some();
            let side = line.pool.as_deref().unwrap_or("single");
            // The side's count of sends, under the two settings of the
            // profile the first binding names for the side: whole sends.
            let profile = profile_of(first, side).and_then(|name| spec.profiles.get(name));
            let settings = profile.map(|profile| SentSettings {
                ttl_ms: profile.sent_ttl_ms,
                report_delay_ms: profile.sent_report_delay_ms,
                uncached_floor: None,
            });
            let counts = terms.iter().any(|(term, _)| term.reads_sent());
            rules.push(LineRule {
                pool: usize::from(side == "decode"),
                loads: terms.iter().any(|(term, _)| term.reads_load()),
                terms: Coefficients::of(&terms),
                bound: (1.0 - line.headroom) * capacity,
                reopen: line.reopen,
                sent: settings.filter(|_| counts).map(&mut sent),
                signals: signal_terms.into(),
                capacity: by_signal,
            });
        }
        let places = || named.iter().map(|(place, _)| *place);
        if !admission.limits.is_empty() {
            let built = |limit: &AdmissionLimit| {
                let (requests, tokens) = (limit.requests_per_minute, limit.tokens_per_minute);
                let enforces = limit.mode == AdmissionMode::Enforce;
                Limit::new(limit.by, requests, tokens, admission.share).enforcing(enforces)
            };
            admitted.limit(name, admission.limits.iter().map(built).collect(), places());
        }
        if lined {
            let bands = &admission.priority;
            let bands = (bands.min.unwrap_or(i32::MIN), bands.max.unwrap_or(i32::MAX));
            // The shape's check refused an admission with a line that leaves
            // one of the three out: each is read with a word that holds
            // nothing. An admission with no line states none, and builds no
            // hold.
            let retry = admission.retry_after_s.as_ref();
            let least = retry.and_then(|retry| retry.min).unwrap_or(1);
            let most = retry.and_then(|retry| retry.max).unwrap_or(least);
            let hold = Hold {
                enforce,
                share: admission.share,
                queue_timeout_ms: admission.queue_timeout_ms.unwrap_or(0),
                queue_size: admission.queue_size.unwrap_or(0),
                retry_after_s: (least, most.max(least)),
            };
            admitted.admit(name, bands, rules, hold, places());
        }
        any = true;
    }
    // A line that names a signal reads each worker's named values, which
    // are made under the document's whole list of signals.
    if reads {
        admitted.name_signals(signals);
    }
    Ok(any.then_some(admitted))
}

#[cfg(test)]
#[path = "../../../../tests/unit/document/spec/validate/lines/tests.rs"]
mod tests;
