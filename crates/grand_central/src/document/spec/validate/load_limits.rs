//! The load limits of the admissions that are on, and their rate limits,
//! built for the engine that keeps them.
//!
//! An admission under `count-only` judges each request of a band it holds
//! and counts what it would hold. It holds no request. Its load limits are the
//! document's: each load limit's metrics by the names of `has-room`, its limit
//! less the headroom, its reopen mark, the pool of its role and that
//! role's count of sends.
//!
//! An admission under `enforce` holds requests, under a host that says it
//! holds them: the engine keeps the words of its hold beside its load limits
//! ([`Hold`]).
//!
//! What this build does not run is noted by its path, behind the checks
//! of the admissions' shape and of what they ask of a host
//! ([`check_admissions`](super::admission::check_admissions)): a load limit of
//! the `encode` role that names a `sent.` metric, and an admission
//! whose bindings keep two counts of sends on one side.
//!
//! An admission's limits are built here too, each with its budget by the
//! admission's `share` and in its own mode. The words of a load limit are asked
//! of an admission that states one: an admission with no load limit holds no
//! request, reads no pool, and keeps no count of sends.

use std::sync::Arc;

use super::{
    admission::{
        bands_of, keep_one_tally, limit_of, profile_of, reached, whole_percent, LIMIT_FORMS, UNSET,
        WHOLE_HEADROOM, WHOLE_REOPEN,
    },
    named_term,
    profile::mean_prefill,
    At, Deferred, Named,
};
use crate::{
    document::spec::{
        AdmissionLoadLimit, AdmissionMode, AdmissionQueue, AdmissionRateLimit, AdmissionScheduler,
        BindingSpec, PolicySpec, QueueOrder, QueuePreemptible, SpecError,
        MAX_ADMISSION_LOAD_LIMITS, MAX_ADMISSION_QUEUES,
    },
    engine::framework::{
        admission::{
            percent_of, put_out, Admitted, BandEntries, BandTerms, Hold, LoadLimitRule, OwnLimit,
        },
        limits::Limit,
    },
    load::signals::SignalColumn,
    stages::cost_terms::{Coefficients, CostTerm},
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

/// What this build lacks under a load limit of the `encode` role that names
/// a `sent.` metric: no count takes an encoder's send. A load limit of the
/// encoders reads what they report, and only gates.
const ENCODE_LOAD_LIMIT_COUNTS_SENDS: &str =
    "an admission that a binding names, whose load limit of the `encode` role names a `sent.` metric";

/// What this build lacks where two bindings of one admission keep two
/// counts of sends on one side: an admission's load limit reads one count.
const SECOND_TALLY: &str = "an admission that a binding names, whose bindings' profiles of one \
                            side state another `sent_ttl_ms` or `sent_report_delay_ms`";

// The engine keeps as many entries as a scheduler may list queues: a list
// that the shape's check takes is held whole, and no queue of it is
// dropped.
const _: () = assert!(BandEntries::MOST >= MAX_ADMISSION_QUEUES);

// An arrival that may put a request out keeps what it lacks on each load
// limit of its admission: as many as a document may list.
const _: () = assert!(put_out::RULES >= MAX_ADMISSION_LOAD_LIMITS);

/// Whether `binding` names the admission `name`.
fn names(binding: &BindingSpec, name: &str) -> bool {
    binding.admission.as_deref() == Some(name)
}

/// How a host reads an admission's `share`, by its catalog's two words
/// of it ([`StageRegistry`](crate::stages::StageRegistry)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HostShare {
    /// The host reads none: it counts for every gateway at once. Each
    /// hold is built at the whole share, and each limit's budget with the
    /// limit's whole amount, whatever the document states.
    Unread,
    /// The host reads it and states no count of hosts: it is one host
    /// alone. A number is its part, and `auto` is the whole.
    Alone,
    /// The host reads it and states its count of hosts: a number is its
    /// part, and under `auto` the part follows the count.
    Counted,
}

impl HostShare {
    /// The word of a host that reads a share or none (`reads`), and that
    /// states its count of hosts or none (`states`).
    pub(super) const fn of(reads: bool, states: bool) -> Self {
        match (reads, states) {
            (false, _) => Self::Unread,
            (true, false) => Self::Alone,
            (true, true) => Self::Counted,
        }
    }
}

/// What the engine keeps of the admissions `spec` turns on, each with the
/// bindings that name it: `None` where it turns none on. An admission that
/// no binding names does nothing. One that states load limits is turned on with
/// them, and one that states rate limits with those: an admission of both is
/// both. `signals` are the document's, resolved.
/// `sent` hands out the count of sends under a profile's two settings: a
/// load limit with a `sent.` metric makes the profiles of its role keep that
/// count, as a `least-cost` with such a term does. A load limit that names a
/// signal, among its metrics or as its limit, has the engine keep the
/// document's signals ([`Admitted::name_signals`]).
/// `host` is how the host reads an admission's `share` ([`HostShare`]).
///
/// # Errors
///
/// A name of a load limit's metrics that reads neither a field of this build
/// nor a signal the document declares, and a limit that is neither a finite
/// number above zero, nor such a signal, nor the running window's name.
pub(super) fn admitted_of(
    spec: &PolicySpec,
    signals: &[SignalColumn],
    mut sent: impl FnMut(SentSettings) -> Arc<DispatchCredit>,
    host: HostShare,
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
        // An admission that a binding names is on.
        let Some((_, first)) = named.first() else {
            continue;
        };
        let at = At::new(format!("admissions.{name}"));
        let load_limited = !admission.load_limits.is_empty();
        for (place, binding) in &named {
            let path = || format!("bindings[{place}].admission");
            // A load limit reads one count of sends a side: the first
            // binding's.
            if admission.scheduler.is_some() && !keep_one_tally(first, binding, &spec.profiles) {
                deferred.note(path(), SECOND_TALLY);
            }
        }
        let listed = admission.load_limits.values().map(Vec::len).sum();
        let mut rules = Vec::with_capacity(listed);
        for (side, index, load_limit) in admission.load_limits_listed() {
            let at = At::new(format!("{}.load_limits.{side}[{index}]", at.0));
            let mut terms = Vec::with_capacity(load_limit.metrics.len());
            let mut signal_terms = Vec::new();
            // The multiplier of the load limit's own metric, which the names'
            // one resolver does not know: the shape's check took the name
            // for this load limit, or refused it.
            let mut uncached = 0.0;
            for (place, metric) in load_limit.metrics.iter().enumerate() {
                let (written, multiplier) = (metric.name.as_str(), metric.multiplier);
                if written == AdmissionLoadLimit::UNCACHED_TOKENS {
                    uncached = multiplier;
                    continue;
                }
                if written == AdmissionLoadLimit::IN_FLIGHT {
                    terms.push((CostTerm::InFlight, multiplier));
                    continue;
                }
                let at = At::new(format!("{}.metrics[{place}]", at.0));
                match named_term(signals, &at, "name", written)? {
                    Named::Field(term) => terms.push((term, multiplier)),
                    Named::Signal(signal) => signal_terms.push((written, signal, multiplier)),
                }
            }
            // The signals add up in the order of their names, as the map of
            // `has-room` hands them, whatever order the list writes. The
            // same terms added in another order can end a step apart, on
            // the other side of a ceiling.
            signal_terms.sort_unstable_by_key(|&(written, ..)| written);
            // The shape's check refused a load limit that leaves its limit
            // out. Under a value that each worker states of its own, a
            // signal's or its running window, the limit is one: the
            // worker's value scales the load limit's bound.
            let limit = load_limit.limit.as_ref();
            let limit = limit.ok_or_else(|| at.bad("limit", UNSET, LIMIT_FORMS))?;
            let (capacity, own) = match limit_of(limit, signals, &at)? {
                Some((capacity, signal)) => (capacity, signal.map(OwnLimit::Signal)),
                None => (1.0, Some(OwnLimit::RunningWindow)),
            };
            let by_signal = matches!(own, Some(OwnLimit::Signal(_)));
            reads |= !signal_terms.is_empty() || by_signal;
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
            let reads_in_flight = terms
                .iter()
                .any(|(term, _)| matches!(term, CostTerm::InFlight));
            if side == "encode" && (counts || reads_in_flight) {
                deferred.note(at.field("metrics"), ENCODE_LOAD_LIMIT_COUNTS_SENDS);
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
            // The shape's check holds each percent to a whole number. A
            // worker's ceiling is its limit at the percent that the
            // headroom leaves of it.
            let headroom = load_limit.headroom_percent;
            let headroom = whole_percent(headroom, 0..=99)
                .ok_or_else(|| at.bad("headroom_percent", headroom, WHOLE_HEADROOM))?;
            let reopen = load_limit.reopen_at_percent;
            let reopen = whole_percent(reopen, 1..=100)
                .ok_or_else(|| at.bad("reopen_at_percent", reopen, WHOLE_REOPEN))?;
            let rest = 100 - headroom;
            rules.push(LoadLimitRule {
                role: side,
                index,
                pool,
                loads: terms.iter().any(|(term, _)| term.reads_load()),
                terms: Coefficients::of(&terms),
                bound: percent_of(capacity, rest),
                rest,
                reopen,
                untold: beside.map(|count| admitted.untold_count(pool, count)),
                sent: tally,
                uncached,
                left,
                signals: signal_terms
                    .into_iter()
                    .map(|(_, signal, multiplier)| (signal, multiplier))
                    .collect(),
                capacity: own,
            });
        }
        let places = || named.iter().map(|(place, _)| *place);
        // The part that this host builds the admission at. A number is
        // the host's part. Under `auto`, written or left out, a host that
        // states its count of hosts follows it: the engine states the
        // admission's amounts at that count, and hands out nothing of
        // them until the first. A limit is then built at the whole: it
        // states the amounts that a count divides. A host that states no
        // count is one host alone, and its part is the whole: the engine
        // says so at the document's start. A host that counts for every
        // gateway at once reads no share, and builds at the whole
        // whatever the document states.
        let stated = if admission.scheduler.is_none() && admission.rate_limits.is_empty() {
            Some(1.0)
        } else {
            admission.share_stated()
        };
        let follows = stated.is_none() && host == HostShare::Counted;
        if stated.is_none() && host == HostShare::Alone {
            admitted.stand_alone();
        }
        let share = match host {
            HostShare::Unread => 1.0,
            HostShare::Alone | HostShare::Counted => stated.unwrap_or(1.0),
        };
        if !admission.rate_limits.is_empty() {
            let built = |limit: &AdmissionRateLimit| {
                let [(_, requests), (_, tokens), kinds @ ..] = limit.amounts();
                let kinds = kinds.map(|(_, amount)| amount);
                let enforces = limit.mode == AdmissionMode::Enforce;
                let seconds = limit.burst_s;
                let limit = Limit::new(limit.by, requests, tokens, share);
                let limit = limit.with_kinds(kinds, share).bursting(seconds);
                let limit = if follows { limit.following() } else { limit };
                limit.enforcing(enforces)
            };
            admitted.limit(
                name,
                admission.rate_limits.iter().map(built).collect(),
                places(),
            );
        }
        if load_limited {
            let (bands, hold) = match &admission.scheduler {
                Some(scheduler) => hold_of(scheduler, if follows { Hold::FOLLOWS } else { share }),
                None => ((i32::MAX, i32::MIN), Hold::NONE),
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

/// What the engine keeps of the scheduler of an admission's hold: the
/// range of bands the admission holds, and the hold's words at `share`.
///
/// The held range runs from the least band there is to the highest queue's
/// own priority ([`bands_of`]). The engine is told each queue's own
/// priority too ([`BandEntries::over`]). The cap over all queues is the
/// scheduler's own, or the sum of the queues' sizes, which the shape's
/// check holds to the cap's kind of number.
///
/// The hold keeps one size and one wait of its own, which a held band
/// reads where no entry names it. A queue that says nothing more than
/// those two gives no entry: it reserves nothing, does not age, is `fifo`,
/// states no right to put a request out and no put-out reaches its own
/// requests, its size is the cap and its wait is the hold's own, the
/// longest among such queues. So a scheduler of one such queue is kept in
/// the forms of a hold with no entry, and a ticket of its bands reads none.
/// Every other queue gives one entry, with its own words.
///
/// A queue's right to put a request out (`can_preempt`) acts where the
/// admission holds: under `count-only` every request is placed, and nobody
/// is put out. A queue's word of its own requests (`preemptible`) is kept
/// where a put-out can reach them: a queue over it states the right
/// ([`reached`]), under `enforce`. Elsewhere the queue is built as one that
/// writes no such word, so the word alone gives no entry.
///
/// The shape's check refused a scheduler that leaves a word with no
/// default out: each such word is read here with one that holds nothing.
fn hold_of(scheduler: &AdmissionScheduler, share: f64) -> ((i32, i32), Hold) {
    let queues = &scheduler.queues;
    let ends = queues.iter().map(|queue| bands_of(queues, queue));
    let bands = ends.fold((i32::MAX, i32::MIN), |(least, most), (min, max)| {
        (least.min(min), most.max(max))
    });
    let retry = scheduler.retry_after_s.as_ref();
    let least = retry.and_then(|retry| retry.min).unwrap_or(1);
    let most = retry.and_then(|retry| retry.max).unwrap_or(least);
    let queue_size = u16::try_from(scheduler.cap()).unwrap_or(u16::MAX);
    let enforce = scheduler.mode == AdmissionMode::Enforce;
    // How far a put-out reaches into a queue's requests: the queue's own
    // word, where a queue over it puts requests out, which it does under
    // `enforce` alone. Where none does, nothing reaches the queue, and its
    // word keeps nothing here.
    let reach = |queue: &AdmissionQueue| {
        if enforce && reached(queues, queue) {
            queue.preemptible
        } else {
            QueuePreemptible::Never
        }
    };
    let plain = |queue: &&AdmissionQueue| {
        queue.reserved_share == 0.0
            && queue.starvation_threshold_ms.is_none()
            && queue.order.unwrap_or_default() == QueueOrder::Fifo
            && queue.size == Some(queue_size)
            && !queue.can_preempt
            && reach(queue) == QueuePreemptible::Never
    };
    let waits = |queue: &AdmissionQueue| queue.timeout_ms;
    let own = queues.iter().filter(plain).filter_map(waits).max();
    let longest = queues.iter().filter_map(waits).max();
    let entry = |queue: &AdmissionQueue| BandTerms {
        bands: bands_of(queues, queue),
        queue_timeout_ms: queue.timeout_ms.unwrap_or(0),
        starvation_threshold_ms: queue.starvation_threshold_ms.unwrap_or(0),
        queue_size: queue.size.unwrap_or(0),
        queue_order: queue.order.unwrap_or_default(),
        reserved_share: queue.reserved_share,
    };
    let gives_entry = |queue: &&AdmissionQueue| !(plain(queue) && queue.timeout_ms == own);
    let entries = BandEntries::of(queues.iter().filter(gives_entry).map(entry));
    // Every queue's own priority: a queue's highest band.
    let entries = entries.over(queues.iter().map(|queue| bands_of(queues, queue).1));
    let rights = queues.iter().filter(gives_entry);
    let rights = rights.map(|queue| (queue.can_preempt && enforce, reach(queue)));
    let hold = Hold {
        enforce,
        share,
        queue_timeout_ms: own.or(longest).unwrap_or(0),
        queue_size,
        retry_after_s: (least, most.max(least)),
        entries: entries.putting_out(rights),
    };
    (bands, hold)
}

#[cfg(test)]
#[path = "../../../../tests/unit/document/spec/validate/load_limits/queues.rs"]
mod queues;

#[cfg(test)]
#[path = "../../../../tests/unit/document/spec/validate/load_limits/tests.rs"]
mod tests;
