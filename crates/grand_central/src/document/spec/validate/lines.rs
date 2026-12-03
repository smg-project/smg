//! The pressure lines of the admissions that are on, built for the engine
//! that keeps them.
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

use std::sync::Arc;

use super::{
    admission::{keep_one_tally, profile_of},
    named_term, At, Deferred, Named,
};
use crate::{
    document::spec::{
        AdmissionMode, BindingAdmission, BindingSpec, Capacity, PlanName, PolicySpec, RulePlaced,
        SpecError,
    },
    engine::framework::admission::{Admitted, Hold, LineRule},
    load::signals::SignalColumn,
    stages::cost_terms::Coefficients,
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

/// What this build lacks under a line that reads a signal, in its sum or
/// as its capacity.
const SIGNAL_IN_A_LINE: &str = "an admission that is on, whose line reads a signal";

/// What this build lacks under the plan `epd`: no line reads its pools
/// yet.
const ON_UNDER_EPD: &str = "an admission that is on, under the plan `epd`";

/// What this build lacks under a binding that lists labels: a line counts
/// its model's whole list, and such a binding reads a part of it.
const ON_BESIDE_LABELS: &str = "an admission that is on, on a binding that lists `match.labels`";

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
/// no binding names does nothing. `signals` are the document's, resolved.
/// `sent` hands out the count of sends under a profile's two settings: a
/// line with a `sent.` term makes the profiles of its side keep that
/// count, as a `least-cost` with such a term does.
///
/// # Errors
///
/// A name of a line's sum that reads neither a field of this build nor a
/// signal the document declares.
pub(super) fn admitted_of(
    spec: &PolicySpec,
    signals: &[SignalColumn],
    mut sent: impl FnMut(SentSettings) -> Arc<DispatchCredit>,
    deferred: &mut Deferred,
) -> Result<Option<Admitted>, SpecError> {
    let max_age = spec.view.max_report_age_ms;
    let max_age_micros = max_age.map_or(u64::MAX, |ms| ms.saturating_mul(1000));
    let mut admitted = Admitted::new(spec.bindings.len(), max_age_micros);
    let mut any = false;
    for (name, admission) in &spec.admissions {
        let bindings = spec.bindings.iter().enumerate();
        let named: Vec<_> = bindings
            .filter(|(_, binding)| names(binding, name))
            .collect();
        let Some((_, first)) = named.first().filter(|_| admission.enabled) else {
            continue;
        };
        let at = At::new(format!("admissions.{name}"));
        let enforce = admission.mode == AdmissionMode::Enforce;
        if !enforce && admission.share < 1.0 {
            deferred.note(at.field("share"), SHARE_UNDER_ONE);
        }
        for (place, binding) in &named {
            let path = || format!("bindings[{place}].admission");
            if binding.plan == Some(PlanName::Epd) {
                deferred.note(path(), ON_UNDER_EPD);
            }
            if !binding.matcher.labels.is_empty() {
                deferred.note(path(), ON_BESIDE_LABELS);
            }
            // A line reads one count of sends a side: the first binding's.
            if !keep_one_tally(first, binding, &spec.profiles) {
                deferred.note(path(), SECOND_TALLY);
            }
        }
        // No count takes the send of a pick that a sessions rule keeps from
        // its profile, whichever binding states the rule: its workers may be
        // a line's, and an admission's lines count sends.
        for (place, binding) in spec.bindings.iter().enumerate() {
            let rule = binding.sessions.as_ref();
            if rule.is_some_and(|rule| rule.rule_placed == RulePlaced::Untold) {
                let path = format!("bindings[{place}].sessions.rule_placed");
                deferred.note(path, ON_BESIDE_UNTOLD);
            }
        }
        let mut rules = Vec::with_capacity(admission.lines.len());
        for (index, line) in admission.lines.iter().enumerate() {
            let at = At::new(format!("{}.lines[{index}]", at.0));
            let mut terms = Vec::with_capacity(line.used.len());
            for (written, &coefficient) in &line.used {
                match named_term(signals, &at, "used", written)? {
                    Named::Field(term) => terms.push((term, coefficient)),
                    Named::Signal(_) => deferred.note(at.field("used"), SIGNAL_IN_A_LINE),
                }
            }
            let Capacity::Fixed(capacity) = line.capacity else {
                deferred.note(at.field("capacity"), SIGNAL_IN_A_LINE);
                continue;
            };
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
            });
        }
        let bands = &admission.priority;
        let bands = (bands.min.unwrap_or(i32::MIN), bands.max.unwrap_or(i32::MAX));
        // The shape's check refused an admission that leaves one of the
        // three out: each is read with a word that holds nothing.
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
        let places = named.iter().map(|(place, _)| *place);
        admitted.admit(name, bands, rules, hold, places);
        any = true;
    }
    Ok(any.then_some(admitted))
}

#[cfg(test)]
#[path = "../../../../tests/unit/document/spec/validate/lines/tests.rs"]
mod tests;
