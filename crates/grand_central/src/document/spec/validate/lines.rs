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
//! ([`check_admissions`](super::admission::check_admissions)): an
//! admission under `enforce` with a line under the plan `epd` where the
//! host's requests are frames, a line of the `encode` pool whose sum
//! names a `sent.` term, and an admission whose bindings keep two counts
//! of sends on one side.
//!
//! An admission's limits are built here too, each with its budget by the
//! admission's `share` and in its own mode. The words of a line are asked
//! of an admission that states one: an admission with no line holds no
//! request, reads no pool, and keeps no count of sends.

use std::sync::Arc;

use super::{
    admission::{keep_one_tally, profile_of},
    named_term,
    profile::mean_prefill,
    At, Deferred, Named,
};
use crate::{
    document::spec::{
        AdmissionLimit, AdmissionLine, AdmissionMode, BindingAdmission, BindingSpec, PlanName,
        PolicySpec, SpecError,
    },
    engine::framework::{
        admission::{Admitted, Hold, LineRule},
        limits::Limit,
    },
    load::signals::SignalColumn,
    stages::cost_terms::Coefficients,
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

/// What this build lacks under the plan `epd`, under a host whose
/// requests are made of frames: an admission that holds requests. Such a
/// host decides a frame with an item at the entry that issues no lease,
/// which takes no step and issues no ticket: the request would be neither
/// held nor counted. Under `log-only` such a binding's requests are judged
/// and counted, and a limit charges them in either mode.
const ON_UNDER_EPD: &str = "an admission under `enforce`, under the plan `epd`";

/// What this build lacks under a line of the `encode` side whose sum
/// names a `sent.` term: no count takes an encoder's send. A line of the
/// encoders reads what they report, and only gates.
const ENCODE_LINE_COUNTS_SENDS: &str =
    "an admission that is on, whose line of the `encode` pool names a `sent.` term";

/// What this build lacks where two bindings of one admission keep two
/// counts of sends on one side: an admission's line reads one count.
const SECOND_TALLY: &str = "an admission that is on, whose bindings' profiles of one side state \
                            another `sent_ttl_ms` or `sent_report_delay_ms`";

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
/// `reads_share` is the host's word of an admission's `share`: for a
/// host that reads none each hold is built at the whole share, and each
/// limit's budget with the limit's whole amount, whatever the document
/// states. Such a host counts for every gateway at once.
/// `frames` says that the host's requests are made of frames. Such a host
/// holds no request that states an item, so an admission under `enforce`
/// with a line is noted on each binding of the plan `epd` that names it.
/// A host's own process holds such a request, and takes the admission.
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
    reads_share: bool,
    frames: bool,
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
        for (place, binding) in &named {
            let path = || format!("bindings[{place}].admission");
            // A line under `enforce` holds requests: a limit holds none.
            // A host whose requests are frames holds none with an item.
            if frames && lined && enforce && binding.plan == Some(PlanName::Epd) {
                deferred.note(path(), ON_UNDER_EPD);
            }
            // A line reads one count of sends a side: the first binding's.
            if lined && !keep_one_tally(first, binding, &spec.profiles) {
                deferred.note(path(), SECOND_TALLY);
            }
        }
        let mut rules = Vec::with_capacity(admission.lines.len());
        for (index, line) in admission.lines.iter().enumerate() {
            let at = At::new(format!("{}.lines[{index}]", at.0));
            let mut terms = Vec::with_capacity(line.used.len());
            let mut signal_terms = Vec::new();
            // The coefficient of the line's own term, which the names'
            // one resolver does not know: the shape's check took the name
            // for this line, or refused it.
            let mut uncached = 0.0;
            for (written, &coefficient) in &line.used {
                if written == AdmissionLine::UNCACHED_TOKENS {
                    uncached = coefficient;
                    continue;
                }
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
            let counts = terms.iter().any(|(term, _)| term.reads_sent());
            if side == "encode" && counts {
                deferred.note(at.field("used"), ENCODE_LINE_COUNTS_SENDS);
                continue;
            }
            // The side's count of sends, under the two settings of the
            // profile the first binding names for the side: whole sends.
            let profile = profile_of(first, side).and_then(|name| spec.profiles.get(name));
            let settings = profile.map(|profile| SentSettings {
                ttl_ms: profile.sent_ttl_ms,
                report_delay_ms: profile.sent_report_delay_ms,
                uncached_floor: None,
            });
            let pool = LineRule::pool_of(side);
            let tally = settings.filter(|_| counts).map(&mut sent);
            // The side's count for the line's own term: the same two
            // settings, under the floor of that profile's mean prefill.
            // A send stands there at the tokens left to prefill.
            let left = profile.filter(|_| uncached != 0.0).map(|profile| {
                sent(SentSettings {
                    ttl_ms: profile.sent_ttl_ms,
                    report_delay_ms: profile.sent_report_delay_ms,
                    uncached_floor: Some(mean_prefill(profile)),
                })
            });
            // The admissions' own count beside the side's, under the same
            // two settings: it takes the send of a pick that a sessions
            // rule keeps from the profile, which the side's count does not.
            // It stands whatever the bindings say of such a rule. So a spec
            // that drops the rule keeps the sends counted under it, and a
            // pick kept under an earlier spec is counted at its send.
            let beside = tally.as_ref().or(left.as_ref());
            rules.push(LineRule {
                pool,
                loads: terms.iter().any(|(term, _)| term.reads_load()),
                terms: Coefficients::of(&terms),
                bound: (1.0 - line.headroom) * capacity,
                reopen: line.reopen,
                untold: beside.map(|count| admitted.untold_count(pool, count)),
                sent: tally,
                uncached,
                left,
                signals: signal_terms.into(),
                capacity: by_signal,
            });
        }
        let places = || named.iter().map(|(place, _)| *place);
        if !admission.limits.is_empty() {
            // A host that counts for every gateway at once reads no share:
            // each budget there is the limit's whole amount.
            let share = if reads_share { admission.share } else { 1.0 };
            let built = |limit: &AdmissionLimit| {
                let (requests, tokens) = (limit.requests_per_minute, limit.tokens_per_minute);
                let enforces = limit.mode == AdmissionMode::Enforce;
                Limit::new(limit.by, requests, tokens, share).enforcing(enforces)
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
                share: if reads_share { admission.share } else { 1.0 },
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
