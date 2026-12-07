//! The load limits of the admissions that are on, and their rate limits,
//! built for the engine that keeps them.
//!
//! An admission under `count-only` judges each request of a band it holds
//! and counts what it would hold. It holds no request. Its load limits are the
//! document's: each load limit's sum by the names of `has-room`, its capacity
//! less the headroom, its reopen mark, the pool of its side and that
//! side's count of sends.
//!
//! An admission under `enforce` holds requests, under a host that says it
//! holds them: the engine keeps the words of its hold beside its load limits
//! ([`Hold`]).
//!
//! What this build does not run is noted by its path, behind the checks
//! of the admissions' shape and of what they ask of a host
//! ([`check_admissions`](super::admission::check_admissions)): a load limit of
//! the `encode` pool whose sum names a `sent.` term, and an admission
//! whose bindings keep two counts of sends on one side.
//!
//! An admission's limits are built here too, each with its budget by the
//! admission's `share` and in its own mode. The words of a load limit are asked
//! of an admission that states one: an admission with no load limit holds no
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
        AdmissionBand, AdmissionLoadLimit, AdmissionMode, AdmissionRateLimit, BindingAdmission,
        BindingSpec, PolicySpec, QueueOrder, SpecError, MAX_ADMISSION_BANDS,
    },
    engine::framework::{
        admission::{Admitted, BandEntries, BandTerms, Hold, LoadLimitRule},
        limits::Limit,
    },
    load::signals::SignalColumn,
    stages::cost_terms::{Coefficients, CostTerm},
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

/// What this build lacks under a load limit of the `encode` side whose sum
/// names a `sent.` term: no count takes an encoder's send. A load limit of the
/// encoders reads what they report, and only gates.
const ENCODE_LOAD_LIMIT_COUNTS_SENDS: &str =
    "an admission that is on, whose load limit of the `encode` pool names a `sent.` term";

/// What this build lacks where two bindings of one admission keep two
/// counts of sends on one side: an admission's load limit reads one count.
const SECOND_TALLY: &str = "an admission that is on, whose bindings' profiles of one side state \
                            another `sent_ttl_ms` or `sent_report_delay_ms`";

// The engine keeps as many entries as a document may list: a list that
// the shape's check takes is held whole, and no entry of it is dropped.
const _: () = assert!(BandEntries::MOST >= MAX_ADMISSION_BANDS);

/// Whether `binding` names the admission `name`.
fn names(binding: &BindingSpec, name: &str) -> bool {
    matches!(&binding.admission, Some(BindingAdmission::Named(named)) if named == name)
}

/// What the engine keeps of the admissions `spec` turns on, each with the
/// bindings that name it: `None` where it turns none on. An admission that
/// no binding names does nothing. One that states load limits is turned on with
/// them, and one that states rate limits with those: an admission of both is
/// both. `signals` are the document's, resolved.
/// `sent` hands out the count of sends under a profile's two settings: a
/// load limit with a `sent.` term makes the profiles of its side keep that
/// count, as a `least-cost` with such a term does. A load limit that names a
/// signal, in its sum or as its capacity, has the engine keep the
/// document's signals ([`Admitted::name_signals`]).
/// `reads_share` is the host's word of an admission's `share`: for a
/// host that reads none each hold is built at the whole share, and each
/// limit's budget with the limit's whole amount, whatever the document
/// states. Such a host counts for every gateway at once.
///
/// # Errors
///
/// A name of a load limit's sum that reads neither a field of this build nor a
/// signal the document declares, and a capacity that is neither a finite
/// number above zero nor such a signal.
pub(super) fn admitted_of(
    spec: &PolicySpec,
    signals: &[SignalColumn],
    mut sent: impl FnMut(SentSettings) -> Arc<DispatchCredit>,
    reads_share: bool,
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
        let load_limited = !admission.load_limits.is_empty();
        let enforce = admission.mode == AdmissionMode::Enforce;
        for (place, binding) in &named {
            let path = || format!("bindings[{place}].admission");
            // A load limit reads one count of sends a side: the first
            // binding's.
            if load_limited && !keep_one_tally(first, binding, &spec.profiles) {
                deferred.note(path(), SECOND_TALLY);
            }
        }
        let mut rules = Vec::with_capacity(admission.load_limits.len());
        for (index, load_limit) in admission.load_limits.iter().enumerate() {
            let at = At::new(format!("{}.load_limits[{index}]", at.0));
            let mut terms = Vec::with_capacity(load_limit.used.len());
            let mut signal_terms = Vec::new();
            // The coefficient of the load limit's own term, which the names'
            // one resolver does not know: the shape's check took the name
            // for this load limit, or refused it.
            let mut uncached = 0.0;
            for (written, &coefficient) in &load_limit.used {
                if written == AdmissionLoadLimit::UNCACHED_TOKENS {
                    uncached = coefficient;
                    continue;
                }
                match named_term(signals, &at, "used", written)? {
                    Named::Field(term) => terms.push((term, coefficient)),
                    Named::Signal(signal) => signal_terms.push((signal, coefficient)),
                }
            }
            // Under a signal the capacity is one: each worker's value scales
            // the load limit's bound.
            let (capacity, by_signal) =
                super::profile::capacity_of(&load_limit.capacity, signals, &at)?;
            reads |= !signal_terms.is_empty() || by_signal.is_some();
            let side = load_limit.pool.as_deref().unwrap_or("single");
            // A decode worker prefills nothing: a request is sized whole on
            // a load limit of the decodes, and a decode's send counts whole.
            // The load limit's own term reads the side's whole tokens there,
            // one count with `sent.tokens`, and the first pool alone keeps
            // the tokens left to prefill.
            if side == "decode" && uncached != 0.0 {
                let whole = terms
                    .iter_mut()
                    .find(|(term, _)| matches!(term, CostTerm::SentTokens));
                match whole {
                    Some((_, coefficient)) => *coefficient += uncached,
                    None => terms.push((CostTerm::SentTokens, uncached)),
                }
                uncached = 0.0;
            }
            let counts = terms.iter().any(|(term, _)| term.reads_sent());
            if side == "encode" && counts {
                deferred.note(at.field("used"), ENCODE_LOAD_LIMIT_COUNTS_SENDS);
                continue;
            }
            // The side's count of sends, under the two settings of the
            // profile the first binding names for the side: whole sends.
            let profile = profile_of(first, side).and_then(|name| spec.profiles.get(name));
            let settings = profile.map(|profile| SentSettings {
                ttl_ms: profile.sent_ttl_ms,
                report_delay_ms: profile.sent_report_delay_ms,
                uncached_floor: None,
                credits_text: false,
            });
            let pool = LoadLimitRule::pool_of(side);
            let tally = settings.filter(|_| counts).map(&mut sent);
            // The side's count for the load limit's own term: the same two
            // settings, under the floor of that profile's mean prefill.
            // A send stands there at the tokens left to prefill, a send of
            // text too. So it is no profile's count: one that credits
            // under the same floor leaves a send of text whole.
            let left = profile.filter(|_| uncached != 0.0).map(|profile| {
                sent(SentSettings {
                    ttl_ms: profile.sent_ttl_ms,
                    report_delay_ms: profile.sent_report_delay_ms,
                    uncached_floor: Some(mean_prefill(profile)),
                    credits_text: true,
                })
            });
            // The admissions' own count beside the side's, under the same
            // two settings: it takes the send of a pick that a sessions
            // rule keeps from the profile, which the side's count does not.
            // It stands whatever the bindings say of such a rule. So a spec
            // that drops the rule keeps the sends counted under it, and a
            // pick kept under an earlier spec is counted at its send.
            let beside = tally.as_ref().or(left.as_ref());
            rules.push(LoadLimitRule {
                pool,
                loads: terms.iter().any(|(term, _)| term.reads_load()),
                terms: Coefficients::of(&terms),
                bound: (1.0 - load_limit.headroom) * capacity,
                reopen: load_limit.reopen,
                untold: beside.map(|count| admitted.untold_count(pool, count)),
                sent: tally,
                uncached,
                left,
                signals: signal_terms.into(),
                capacity: by_signal,
            });
        }
        let places = || named.iter().map(|(place, _)| *place);
        if !admission.rate_limits.is_empty() {
            // A host that counts for every gateway at once reads no share:
            // each budget there is the limit's whole amount.
            let share = if reads_share { admission.share } else { 1.0 };
            let built = |limit: &AdmissionRateLimit| {
                let [(_, requests), (_, tokens), kinds @ ..] = limit.amounts();
                let kinds = kinds.map(|(_, amount)| amount);
                let enforces = limit.mode == AdmissionMode::Enforce;
                let limit = Limit::new(limit.by, requests, tokens, share);
                limit.with_kinds(kinds, share).enforcing(enforces)
            };
            admitted.limit(
                name,
                admission.rate_limits.iter().map(built).collect(),
                places(),
            );
        }
        if load_limited {
            let bands = &admission.priority;
            let bands = (bands.min.unwrap_or(i32::MIN), bands.max.unwrap_or(i32::MAX));
            // The shape's check refused an admission with a load limit that
            // leaves one of the three out: each is read with a word that
            // holds nothing. An admission with no load limit states none,
            // and builds no hold.
            let retry = admission.retry_after_s.as_ref();
            let least = retry.and_then(|retry| retry.min).unwrap_or(1);
            let most = retry.and_then(|retry| retry.max).unwrap_or(least);
            let queue_timeout_ms = admission.queue_timeout_ms.unwrap_or(0);
            let queue_size = admission.queue_size.unwrap_or(0);
            // An entry of `bands` reads the admission's word where it
            // states none of its own. The admission states no age and no
            // order: an entry that states none does not age, and is `fifo`.
            let entry = |entry: &AdmissionBand| BandTerms {
                bands: (
                    entry.priority.min.unwrap_or(i32::MIN),
                    entry.priority.max.unwrap_or(i32::MAX),
                ),
                queue_timeout_ms: entry.queue_timeout_ms.unwrap_or(queue_timeout_ms),
                starvation_threshold_ms: entry.starvation_threshold_ms.unwrap_or(0),
                queue_size: entry.queue_size.unwrap_or(queue_size),
                reserved_share: entry.reserved_share,
            };
            let entries = BandEntries::of(admission.bands.iter().map(entry));
            let orders = admission.bands.iter().map(|entry| entry.queue_order);
            let orders = orders.map(|order| order == Some(QueueOrder::FirstFit));
            let hold = Hold {
                enforce,
                share: if reads_share { admission.share } else { 1.0 },
                queue_timeout_ms,
                queue_size,
                retry_after_s: (least, most.max(least)),
                entries: entries.choosing(orders),
            };
            admitted.admit(name, bands, rules, hold, places());
        }
        any = true;
    }
    // A load limit that names a signal reads each worker's named values, which
    // are made under the document's whole list of signals.
    if reads {
        admitted.name_signals(signals);
    }
    Ok(any.then_some(admitted))
}

#[cfg(test)]
#[path = "../../../../tests/unit/document/spec/validate/load_limits/tests.rs"]
mod tests;
