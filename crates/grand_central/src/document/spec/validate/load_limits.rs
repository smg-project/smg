//! The load limits of the admissions that are on, and their rate limits, built for the engine
//! that keeps them.
//!
//! An admission under `count-only` judges each request of a band it holds and counts what it
//! would hold. It holds no request. Its load limits are the spec's: each load limit's metrics by
//! the names of `has-room`, its limit less the headroom, its reopen mark, the pool of its role
//! and that role's count of sends.
//!
//! An admission under `enforce` holds requests, under a host that says it holds them: the engine
//! keeps the words of its hold beside its load limits ([`Hold`]).
//!
//! What this build does not run is noted by its path, behind the checks of the admissions' shape
//! and of what they ask of a host ([`check_admissions`](super::admission::check_admissions)): a
//! load limit of the `encode` role that names a `sent.` metric, and an admission whose bindings
//! keep two counts of sends on one side.
//!
//! An admission's limits are built here too, each with its budget by the admission's `share` and
//! in its own mode. The words of a load limit are asked of an admission that states one: an
//! admission with no load limit holds no request, reads no pool, and keeps no count of sends.

use std::{array, sync::Arc};

use super::{
    admission::{
        bands_of, keep_one_tally, limit_of, profile_of, reached, reads_sent_tally, whole_percent,
        LIMIT_FORMS, UNSET, WHOLE_HEADROOM, WHOLE_REOPEN,
    },
    named_term,
    profile::mean_prefill,
    At, Deferred, Named,
};
use crate::{
    document::spec::{
        AdmissionLoadLimit, AdmissionMode, AdmissionQueue, AdmissionRateLimit, AdmissionScheduler,
        BindingSpec, PolicySpec, QueueOrder, QueuePreemptible, SpecError, ViewLists,
        MAX_ADMISSION_LOAD_LIMITS, MAX_ADMISSION_QUEUES,
    },
    engine::{
        framework::{
            admission::{
                percent_of, put_out, Admitted, BandEntries, BandTerms, Hold, LoadLimitRule,
                OwnLimit, RequestTerms,
            },
            limits::Limit,
        },
        view::fingerprint,
    },
    load::signals::SignalColumn,
    stages::cost_terms::{Coefficients, CostTerm},
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

const ENCODE_LOAD_LIMIT_COUNTS_SENDS: &str =
    "an admission that a binding names, whose load limit of the `encode` role names a `sent.` metric";

const SECOND_TALLY: &str = "an admission that a binding names, whose bindings' profiles of one \
                            side state another `sent_ttl_ms` or `sent_report_delay_ms`";

const _: () = assert!(BandEntries::MOST >= MAX_ADMISSION_QUEUES);

const _: () = assert!(put_out::RULES >= MAX_ADMISSION_LOAD_LIMITS);

fn names(binding: &BindingSpec, name: &str) -> bool {
    binding.admission.as_deref() == Some(name)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HostShare {
    Unread,
    Alone,
    Counted,
}

impl HostShare {
    pub(super) const fn of(reads: bool, states: bool) -> Self {
        match (reads, states) {
            (false, _) => Self::Unread,
            (true, false) => Self::Alone,
            (true, true) => Self::Counted,
        }
    }
}

/// `None` where `spec` turns no admission on; an admission no binding names does nothing.
pub(super) fn admitted_of(
    spec: &PolicySpec,
    signals: &[SignalColumn],
    mut sent: impl FnMut(SentSettings) -> Arc<DispatchCredit>,
    host: HostShare,
    deferred: &mut Deferred,
) -> Result<Option<Admitted>, SpecError> {
    let mut admitted = Admitted::new(spec.bindings.len());
    admitted.set_generation(spec.generation);
    let (mut any, mut reads) = (false, false);
    for (name, admission) in &spec.admissions {
        let bindings = spec.bindings.iter().enumerate();
        let named: Vec<_> = bindings
            .filter(|(_, binding)| names(binding, name))
            .collect();
        let Some((_, first)) = named.first() else {
            continue;
        };
        let at = At::new(format!("admissions.{name}"));
        let load_limited = !admission.load_limits.is_empty();
        for (place, binding) in &named {
            let path = || format!("bindings[{place}].admission");
            // A load limit reads one count of sends a side: the first binding's.
            if reads_sent_tally(admission) && !keep_one_tally(first, binding, &spec.profiles) {
                deferred.note(path(), SECOND_TALLY);
            }
        }
        let listed = admission.load_limits.values().map(Vec::len).sum();
        let mut rules = Vec::with_capacity(listed);
        for (side, index, load_limit) in admission.load_limits_listed() {
            let at = At::new(format!("{}.load_limits.{side}[{index}]", at.0));
            let mut terms = Vec::with_capacity(load_limit.metrics.len());
            let mut signal_terms = Vec::new();
            let mut uncached = 0.0;
            let mut request_terms = RequestTerms::default();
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
                if written == AdmissionLoadLimit::REQUEST_PROMPT_TOKENS {
                    request_terms.prompt = multiplier;
                    continue;
                }
                if written == AdmissionLoadLimit::REQUEST_MAX_OUTPUT_TOKENS {
                    request_terms.output = multiplier;
                    continue;
                }
                let at = At::new(format!("{}.metrics[{place}]", at.0));
                match named_term(signals, &at, "name", written)? {
                    Named::Field(term) => terms.push((term, multiplier)),
                    Named::Signal(signal) => signal_terms.push((written, signal, multiplier)),
                }
            }
            // Signals add up in name order, whatever order the list writes: the same terms added in
            // another order can end a step apart, on the other side of a ceiling.
            signal_terms.sort_unstable_by_key(|&(written, ..)| written);
            // Under a value each worker states of its own, a signal's or its running window, the
            // limit is one: the worker's value scales the load limit's bound.
            let limit = load_limit.limit.as_ref();
            let limit = limit.ok_or_else(|| at.bad("limit", UNSET, LIMIT_FORMS))?;
            let (capacity, own) = match limit_of(limit, signals, &at)? {
                Some((capacity, signal)) => (capacity, signal.map(OwnLimit::Signal)),
                None => (1.0, Some(OwnLimit::RunningWindow)),
            };
            let by_signal = matches!(own, Some(OwnLimit::Signal(_)));
            reads |= !signal_terms.is_empty() || by_signal;
            // A decode worker prefills nothing, so the load limit's own term reads the side's whole
            // tokens there, one count with `sent.tokens`.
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
            let profile = profile_of(first, side).and_then(|name| spec.profiles.get(name));
            let settings = profile.map(|profile| SentSettings {
                ttl_ms: profile.sent_ttl_ms,
                report_delay_ms: profile.sent_report_delay_ms,
                uncached_floor: None,
                credits_text: false,
            });
            let pool = LoadLimitRule::pool_of(side);
            let tally = settings.filter(|_| counts).map(&mut sent);
            // A send is counted here at the tokens left to prefill, a send of text too, so it is no
            // profile's count.
            let left = profile.filter(|_| uncached != 0.0).map(|profile| {
                sent(SentSettings {
                    ttl_ms: profile.sent_ttl_ms,
                    report_delay_ms: profile.sent_report_delay_ms,
                    uncached_floor: Some(mean_prefill(profile)),
                    credits_text: true,
                })
            });
            // This count applies whatever the bindings say of a sessions rule, so a spec that drops
            // the rule keeps the sends counted under it.
            let beside = tally.as_ref().or(left.as_ref());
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
                request_terms,
            });
        }
        let places = || named.iter().map(|(place, _)| *place);
        let reads_sends = rules.iter().any(LoadLimitRule::reads_sends);
        // Under `auto`, a host that states its count of hosts follows it; a host that states no
        // count is one host alone.
        let stated = if !reads_sends && admission.rate_limits.is_empty() {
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
                let stated = limit.amounts().map(|(_, amount)| amount);
                let [requests, tokens, kinds @ ..] = stated;
                let named = limit.tenants.iter().map(|(id, entry)| {
                    let own = entry.amounts();
                    let amounts = array::from_fn(|at| own[at].or(stated[at]));
                    (fingerprint(id.as_bytes()), amounts)
                });
                let enforces = limit.mode == AdmissionMode::Enforce;
                let seconds = limit.burst_s;
                let limit = Limit::new(limit.by, requests, tokens, share);
                let limit = limit.with_kinds(kinds, share).bursting(seconds);
                let limit = if follows { limit.following() } else { limit };
                limit.naming(named, share).enforcing(enforces)
            };
            admitted.limit(
                name,
                admission.rate_limits.iter().map(built).collect(),
                places(),
            );
        }
        if load_limited {
            let load_share = if reads_sends {
                if follows {
                    Hold::FOLLOWS
                } else {
                    share
                }
            } else {
                1.0
            };
            let (bands, hold) = match &admission.scheduler {
                Some(scheduler) => hold_of(scheduler, load_share),
                None => (
                    (i32::MAX, i32::MIN),
                    Hold {
                        share: load_share,
                        ..Hold::NONE
                    },
                ),
            };
            admitted.admit(name, bands, rules, hold, places());
        }
        any = true;
    }
    if !any {
        return Ok(None);
    }
    admitted.set_view_lists(ViewLists::of(&spec.view));
    if reads {
        admitted.name_signals(signals);
    }
    Ok(Some(admitted))
}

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
    let reach = |queue: &AdmissionQueue| {
        if enforce && reached(queues, queue) {
            queue.preemptible
        } else {
            QueuePreemptible::Never
        }
    };
    let plain = |queue: &&AdmissionQueue| {
        queue.starvation_threshold_ms.is_none()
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
        limit_percent: queue.limit_percent,
    };
    let gives_entry = |queue: &&AdmissionQueue| !(plain(queue) && queue.timeout_ms == own);
    let entries = BandEntries::of(queues.iter().filter(gives_entry).map(entry));
    let ceilings = queues
        .iter()
        .map(|queue| (bands_of(queues, queue), queue.limit_percent));
    let entries = entries
        .over(queues.iter().map(|queue| bands_of(queues, queue).1))
        .lowering(ceilings);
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
