use std::{collections::BTreeMap, fmt, ops::RangeInclusive};

use super::{
    check_bounds, named_as_a_signal, named_term,
    profile::capacity_of,
    refusal::{check_one_block_an_amount, check_refusal, written_at, BLOCK_WITH_NO_ANSWER},
    At, Deferred, Named, SIGNAL_NAME_FORM,
};
use crate::{
    document::spec::{
        Admission, AdmissionLoadLimit, AdmissionMode, AdmissionQueue, AdmissionRateLimit,
        AdmissionScheduler, BindingSpec, Bounds, Capacity, PlanName, PolicySpec, ProfileSpec,
        QueueOrder, QueuePreemptible, RateLimitBy, SpecError, Written, COST_PARAMETER_LIMIT,
        EVERY_OTHER_TENANT, LOAD_LIMIT_MAX, LOAD_LIMIT_MIN, MAX_ADMISSIONS, MAX_ADMISSION_LIMITS,
        MAX_ADMISSION_LOAD_LIMITS, MAX_ADMISSION_QUEUES, MAX_ADMISSION_WAIT_MS, MAX_TENANTS, SIDES,
    },
    engine::framework::{Binding, OfOneModel, RequestMatch},
    load::signals::SignalColumn,
    stages::cost_terms::{signal_named, CostTerm},
};

const ADMISSION_ON: &str = "an admission that a binding names";

const ENFORCE_WITH_NO_HOLD: &str = "an admission in `enforce`, under a host that holds no request";

/// A host that counts no worker load would read `candidate.in_flight` as zero without load guards.
const IN_FLIGHT_WITHOUT_WORKER_LOAD: &str =
    "`candidate.in_flight`, under a host that does not count worker load";

const IN_FLIGHT_ELSEWHERE: &str =
    "a name this load limit takes: a load limit of the `single` or `prefill` role reads it";

const OLD_IN_FLIGHT: &str = "sent.in_flight";

const SENT_IN_FLIGHT_LEFT: &str =
    "a name this load limit takes: requests in flight are written `candidate.in_flight`";

const BOTH_ENDS: &str = "a range with both min and max";

/// The standalone service takes `sent.uncached_tokens` too, so the reason names the build and
/// no host.
const UNCACHED_ELSEWHERE: &str =
    "a name this load limit takes: a load limit of the `single` role reads it, in a build with the engine over worker lists";

pub(super) const LIMIT_BOUNDS: &str =
    "a number from 1e-12 to 1e12: a role's ceiling adds it up over its \
     workers, in fixed steps too fine to move a limit of 1e-12 or more";

pub(super) const ABOVE_ZERO: &str =
    "a number above zero, at most 1e15: each metric adds to a load limit's use, and none takes from it";

const LIMIT_ON: &str = "a rate limit of an admission that a binding names";

const ENFORCED_UNDER_ONE: &str = "a rate limit in `enforce` whose amount times `share` is under 1";

const SHARE_FORM: &str = "a number above 0, at most 1, or `auto`";

const BY_TENANT_WITH_NO_TENANT: &str = "a rate limit by tenant, under a host that states no tenant";

const TENANT_FAIR_WITH_NO_TENANT: &str = "an order by tenant, under a host that states no tenant";

const SCHEDULER_WITH_NO_LOAD_LIMIT: &str =
    "left out: a scheduler holds requests for a load limit, and the admission states none";

const QUEUES_LISTED: &str = "a list of 1 to 8 queues: this build holds eight at the most";

const SHARED_PRIORITY: &str = "a priority that no earlier queue states";

const NO_PRIORITY_TWICE: &str =
    "a priority: one queue at most leaves it out, the top one, which holds every number above the others";

const SIZES_OVER_A_CAP: &str =
    "a cap for queues whose sizes sum over 65535: write one from 1 to 65535";

const OVER_THE_QUEUE_ABOVE: &str = "a number at most the `limit_percent` of the queue above it";

const RESERVED_SHARE_LEFT: &str = "left out: a queue states its own ceiling as `limit_percent`, which is not the same number: `reserved_share` was the part of each load limit that the bands under the queue left free, and `limit_percent` is the percent of it under which the queue's own requests pass";

/// Refused in this order, ahead of every check of the new layout.
const OLD_WORDS: [(&str, &str); 6] = [
    ("mode", "left out: the word is written `scheduler.mode`"),
    (
        "priority",
        "left out: each queue states its own priority, `scheduler.queues[N].priority`",
    ),
    (
        "queue_size",
        "left out: a queue under `scheduler.queues` states its `size` and holds its `priority` and every number under it, every priority where it states none; an admission of the old layout that wrote no `priority` held the bands under 0, and its queue writes `priority: -1`; the cap over all queues is `scheduler.size`",
    ),
    (
        "queue_timeout_ms",
        "left out: a queue states its `timeout_ms` under `scheduler.queues`",
    ),
    (
        "retry_after_s",
        "left out: the word is written `scheduler.retry_after_s`",
    ),
    (
        "bands",
        "left out: the list is written `scheduler.queues`, and an entry's `queue_size`, `queue_timeout_ms` and `queue_order` are a queue's `size`, `timeout_ms` and `order`",
    ),
];

const OLD_LOAD_LIMIT_WORDS: [(&str, &str); 6] = [
    (
        "pool",
        "left out: a load limit stands under its role's key, `load_limits.<role>`",
    ),
    (
        "used",
        "left out: the values are written `metrics`, each a `name` and a `multiplier` above 0",
    ),
    ("capacity_per_worker", "left out: the word is written `limit`"),
    ("capacity", "left out: the word is written `limit`"),
    (
        "headroom",
        "left out: the word is written `headroom_percent`, a whole percent: a headroom of 0.1 is 10",
    ),
    (
        "reopen",
        "left out: the word is written `reopen_at_percent`, a whole percent: a reopen of 0.9 is 90",
    ),
];

pub(super) const CAPACITY_LEFT: &str = "left out: the word is written `capacity_per_worker`";

pub(super) const WINDOW_ELSEWHERE: &str = "a capacity of this rule: the worker's running window is written as the `limit` of an admission's load limit";

pub(super) const NO_CAPACITY: &str =
    "a finite number above zero, or a declared signal written signal.<name>";

pub(super) const LIMIT_FORMS: &str = "a finite number above zero, a declared signal written signal.<name>, or the worker's running window written load.max_running";

pub(super) const UNSET: &str = "unset";

const LIMIT_AMOUNT: &str = "a whole number from 1 to 4294967295";

const LIMIT_BURST: &str = "a whole number of seconds from 1 to 60";

const NO_AMOUNT: &str =
    "a rate limit that states `requests_per_minute`, `tokens_per_minute` or a kind's `_tokens_per_minute`";

const NAMED_UNDER_SHARED: &str =
    "left out: a limit with `shared: true` is one budget for all tenants";

const NAMED_COUNT: &str = "a map of at most 65536 tenants";

const NAMED_EVERY_OTHER: &str =
    "a tenant's id: the limit's own amounts stand for every tenant that it does not name";

const NO_AMOUNT_OF_ITS_OWN: &str =
    "an entry that states `requests_per_minute`, `tokens_per_minute` or a kind's `_tokens_per_minute`";

const NAMED_UNSTATED: &str =
    "left out while the limit leaves it out: state that amount on the limit itself";

/// What two bindings of one plan state apart: each names another admission. Two names would
/// keep two orders over one pool.
const SECOND_ADMISSION: &str = "a second admission among a model's bindings of one plan";

const OTHER_LABELS: &str = "an admission whose bindings of one model state other `labels`";

const OTHER_TALLY: &str =
    "an admission whose profiles of one side state another `sent_ttl_ms` or `sent_report_delay_ms`";

const CAN_PREEMPT: &str = "can_preempt";

const NOBODY_TO_PUT_OUT: &str =
    "`true` only where a queue under it writes `preemptible: before_first_byte` or `always`: `can_preempt` alone evicts nobody";

#[derive(Clone, Copy)]
enum Sizing {
    Nowhere,
    Single,
    Sides,
}

impl Sizing {
    fn takes(self, side: &str) -> bool {
        match self {
            Self::Nowhere => false,
            Self::Single => side == SIDES[0],
            Self::Sides => side != SIDES[3],
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Host {
    pub(super) holds_requests: bool,
    pub(super) states_tenants: bool,
    /// The build's flag, not a stage registry's: a build without the engine over worker lists sizes
    /// none.
    pub(super) sizes_by_estimate: bool,
    pub(super) answers_refusal_blocks: bool,
    pub(super) counts_worker_load: bool,
}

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
        let sides = named_by_sided_plans_alone(spec, name);
        let sizing = match (host.sizes_by_estimate, sides) {
            (false, _) => Sizing::Nowhere,
            (true, false) => Sizing::Single,
            (true, true) => Sizing::Sides,
        };
        // An admission that no binding names is off: checked for its shape, it asks nothing of
        // a host.
        let named = spec.names_admission(name);
        check_admission(admission, spec, signals, &at, sizing, named)?;
        if !named {
            continue;
        }
        if admission.holds() && !host.holds_requests {
            deferred.note(at.sub("scheduler").field("mode"), ENFORCE_WITH_NO_HOLD);
        }
        if let Some(path) = written_at(admission, &at).filter(|_| !host.answers_refusal_blocks) {
            deferred.note(path, BLOCK_WITH_NO_ANSWER);
        }
        if let Some(path) = in_flight_at(admission, &at).filter(|_| !host.counts_worker_load) {
            deferred.note(path, IN_FLIGHT_WITHOUT_WORKER_LOAD);
        }
        let unstated =
            |limit: &AdmissionRateLimit| !host.states_tenants && limit.by == RateLimitBy::Tenant;
        if let Some(index) = admission.rate_limits.iter().position(unstated) {
            let path = format!("{}.rate_limits[{index}].shared", at.0);
            deferred.note(path, BY_TENANT_WITH_NO_TENANT);
        }
        // The same rule for a queue's order by tenant: the first queue of the list that says it.
        let fair = |queue: &AdmissionQueue| queue.order == Some(QueueOrder::TenantFair);
        let mut queues = admission.scheduler.iter().flat_map(|held| &held.queues);
        if let Some(index) = queues.position(fair).filter(|_| !host.states_tenants) {
            let path = format!("{}.scheduler.queues[{index}].order", at.0);
            deferred.note(path, TENANT_FAIR_WITH_NO_TENANT);
        }
        let follows = admission.share_is_auto();
        // A budget under one request or token has room only on a full counter and keeps each
        // request behind it out over a minute of refill; under `auto` no count is known here.
        let under_one = |amount: Option<u32>| {
            amount.is_some_and(|amount| f64::from(amount) * admission.share < 1.0)
        };
        let starved = |limit: &AdmissionRateLimit| {
            let amounts = limit.amounts().map(|(_, amount)| amount);
            let named = limit.tenants.values().map(|entry| entry.amounts());
            !follows
                && limit.mode == AdmissionMode::Enforce
                && named.chain([amounts]).flatten().any(under_one)
        };
        if let Some(index) = admission.rate_limits.iter().position(starved) {
            let path = format!("{}.rate_limits[{index}].mode", at.0);
            deferred.note(path, ENFORCED_UNDER_ONE);
        }
        if !admission.rate_limits.is_empty() && cfg!(not(feature = "in-process")) {
            deferred.note(at.field("rate_limits"), LIMIT_ON);
        }
        if cfg!(not(feature = "in-process")) {
            deferred.note(at.0.clone(), ADMISSION_ON);
        }
    }
    Ok(())
}

fn named_by_sided_plans_alone(spec: &PolicySpec, name: &str) -> bool {
    let mut plans = spec.bindings.iter().filter_map(|binding| {
        let names = binding.admission.as_deref() == Some(name);
        names.then(|| binding.plan.unwrap_or_default())
    });
    let sided = |plan| matches!(plan, PlanName::PdPair | PlanName::Epd);
    plans.next().is_some_and(sided) && plans.all(sided)
}

fn check_admission(
    admission: &Admission,
    spec: &PolicySpec,
    signals: &[SignalColumn],
    at: &At,
    sizing: Sizing,
    named: bool,
) -> Result<(), SpecError> {
    check_old_words(admission, at)?;
    for (role, listed) in &admission.load_limits {
        if !SIDES.contains(&role.as_str()) {
            let reason = "a role: single, prefill, decode or encode";
            return Err(at.bad("load_limits", role, reason));
        }
        if listed.is_empty() {
            let reason = "a list of one load limit or more: a role with none is left out";
            return Err(at.sub("load_limits").bad(role, "[]", reason));
        }
    }
    let load_limits: usize = admission.load_limits.values().map(Vec::len).sum();
    if load_limits > MAX_ADMISSION_LOAD_LIMITS {
        let written = format!("{load_limits} load limits");
        let reason = "at most 6 load limits over all roles";
        return Err(at.bad("load_limits", written, reason));
    }
    if load_limits != 0 {
        check_hold(admission, spec, signals, at, sizing)?;
    } else if admission.scheduler.is_some() {
        return Err(at.bad("scheduler", "written", SCHEDULER_WITH_NO_LOAD_LIMIT));
    }
    // The read of the key took no word but `auto` beside a number, and no written 0.
    let part_of_one = |share: f64| share > 0.0 && share <= 1.0;
    if admission
        .share_stated()
        .is_some_and(|share| !part_of_one(share))
    {
        return Err(at.bad("share", admission.share, SHARE_FORM));
    }
    check_limits(&admission.rate_limits, at)?;
    if named && load_limits == 0 && admission.rate_limits.is_empty() {
        return Err(SpecError::BadField {
            path: at.0.clone(),
            value: "on, with no load limit and no rate limit".to_owned(),
            reason: "an admission that states a load limit, a rate limit or both",
        });
    }
    Ok(())
}

fn check_old_words(admission: &Admission, at: &At) -> Result<(), SpecError> {
    let written = [
        &admission.mode,
        &admission.priority,
        &admission.queue_size,
        &admission.queue_timeout_ms,
        &admission.retry_after_s,
        &admission.bands,
    ];
    for ((word, reason), written) in OLD_WORDS.into_iter().zip(written) {
        if let Some(Written(written)) = written {
            return Err(at.bad(word, written, reason));
        }
    }
    let queues = admission.scheduler.iter().flat_map(|held| &held.queues);
    for (index, queue) in queues.enumerate() {
        if let Some(Written(written)) = &queue.reserved_share {
            let at = At::new(format!("{}.scheduler.queues[{index}]", at.0));
            return Err(at.bad("reserved_share", written, RESERVED_SHARE_LEFT));
        }
    }
    Ok(())
}

fn entries(count: usize) -> String {
    if count == 1 {
        "1 entry".to_owned()
    } else {
        format!("{count} entries")
    }
}

fn written<T: fmt::Display>(range: &Bounds<T>) -> String {
    match (&range.min, &range.max) {
        (Some(min), Some(max)) => format!("{{ min: {min}, max: {max} }}"),
        (Some(min), None) => format!("{{ min: {min} }}"),
        (None, Some(max)) => format!("{{ max: {max} }}"),
        (None, None) => "{}".to_owned(),
    }
}

fn check_limits(limits: &[AdmissionRateLimit], at: &At) -> Result<(), SpecError> {
    if limits.len() > MAX_ADMISSION_LIMITS {
        let written = format!("{} rate limits", limits.len());
        return Err(at.bad("rate_limits", written, "a list of at most 4 rate limits"));
    }
    for (index, limit) in limits.iter().enumerate() {
        let at = At::new(format!("{}.rate_limits[{index}]", at.0));
        let amounts = limit.amounts();
        if amounts.iter().all(|(_, amount)| amount.is_none()) {
            return Err(SpecError::BadField {
                path: at.0,
                value: "no amount".to_owned(),
                reason: NO_AMOUNT,
            });
        }
        for (name, amount) in amounts {
            if amount == Some(0) {
                return Err(at.bad(name, 0, LIMIT_AMOUNT));
            }
        }
        let seconds = limit.burst_s;
        if !(1..=AdmissionRateLimit::MOST_BURST_SECONDS).contains(&seconds) {
            return Err(at.bad(AdmissionRateLimit::BURST_SECONDS, seconds, LIMIT_BURST));
        }
        check_named(limit, &at)?;
        check_refusal(&limit.refusal, &at)?;
    }
    check_one_block_an_amount(limits, at)
}

/// The entries of a limit's `tenants`. `check_tenants_listed` holds each id to the document's.
fn check_named(limit: &AdmissionRateLimit, at: &At) -> Result<(), SpecError> {
    let named = limit.tenants.len();
    if named != 0 && limit.by == RateLimitBy::Admission {
        return Err(at.bad("tenants", entries(named), NAMED_UNDER_SHARED));
    }
    if named > MAX_TENANTS {
        return Err(at.bad("tenants", entries(named), NAMED_COUNT));
    }
    let within = at.sub("tenants");
    for (id, entry) in &limit.tenants {
        if id == EVERY_OTHER_TENANT {
            return Err(at.bad("tenants", format!("{id:?}"), NAMED_EVERY_OTHER));
        }
        let amounts = entry.amounts();
        if amounts.iter().all(Option::is_none) {
            return Err(within.bad(id, "no amount", NO_AMOUNT_OF_ITS_OWN));
        }
        for ((name, own), amount) in limit.amounts().into_iter().zip(amounts) {
            let Some(amount) = amount else { continue };
            if own.is_none() {
                return Err(within.sub(id).bad(name, amount, NAMED_UNSTATED));
            }
            if amount == 0 {
                return Err(within.sub(id).bad(name, 0, LIMIT_AMOUNT));
            }
        }
    }
    Ok(())
}

fn check_hold(
    admission: &Admission,
    spec: &PolicySpec,
    signals: &[SignalColumn],
    at: &At,
    sizing: Sizing,
) -> Result<(), SpecError> {
    let mut any_counts_sends = false;
    let mut missing_send_role = None;
    for role in SIDES {
        let Some(listed) = admission.load_limits.get(role) else {
            continue;
        };
        let mut role_counts_sends = false;
        for (index, load_limit) in listed.iter().enumerate() {
            let at = At::new(format!("{}.load_limits.{role}[{index}]", at.0));
            role_counts_sends |= check_load_limit(load_limit, role, spec, signals, &at, sizing)?;
        }
        any_counts_sends |= role_counts_sends;
        if role != "encode" && !role_counts_sends && missing_send_role.is_none() {
            missing_send_role = Some(role);
        }
    }
    let Some(scheduler) = &admission.scheduler else {
        return Ok(());
    };
    if let Some(role) = missing_send_role {
        let (value, reason) = if SIDES[..2].contains(&role) {
            (
                "no `sent.` or `candidate.in_flight` metric",
                "valid with a scheduler: a `single` or `prefill` role needs a `sent.` metric or `candidate.in_flight`",
            )
        } else {
            (
                "no `sent.` metric",
                "valid with a scheduler: a `decode` role needs a `sent.` metric",
            )
        };
        return Err(at.sub("load_limits").bad(role, value, reason));
    }
    if !any_counts_sends {
        return Err(at.bad(
            "load_limits",
            "no `sent.` or `candidate.in_flight` metric",
            "a scheduler needs a load limit with a `sent.` metric, or `candidate.in_flight` on `single` or `prefill`",
        ));
    }
    let at = at.sub("scheduler");
    let range_at = at.sub("retry_after_s");
    match &scheduler.retry_after_s {
        Some(range) => check_retry_range(range, &range_at)?,
        None => {
            return Err(SpecError::BadField {
                path: range_at.0,
                value: UNSET.to_owned(),
                reason: BOTH_ENDS,
            });
        }
    }
    if scheduler.size == Some(0) {
        return Err(at.bad("size", 0, "a whole number from 1 to 65535"));
    }
    check_refusal(&scheduler.refusal, &at)?;
    if admission.load_limits.get(SIDES[1]).is_some_and(|limits| {
        limits
            .iter()
            .flat_map(|limit| &limit.metrics)
            .any(|metric| metric.name == AdmissionLoadLimit::IN_FLIGHT)
    }) {
        for (index, queue) in scheduler.queues.iter().enumerate() {
            let name = match queue.order {
                Some(QueueOrder::FirstFit) => "first-fit",
                Some(QueueOrder::BestFit) => "best-fit",
                _ => continue,
            };
            let path = at.sub(&format!("queues[{index}]"));
            return Err(path.bad(
                "order",
                name,
                "an order supported with `prefill` `candidate.in_flight` (not `first-fit` or `best-fit`)",
            ));
        }
    }
    check_queues(scheduler, &at)
}

pub(super) fn bands_of(queues: &[AdmissionQueue], queue: &AdmissionQueue) -> (i32, i32) {
    let stated = queues.iter().filter_map(|other| other.priority);
    let Some(own) = queue.priority else {
        return (
            stated.max().map_or(i32::MIN, |top| top.saturating_add(1)),
            i32::MAX,
        );
    };
    let next = stated.filter(|&other| other < own).max();
    (next.map_or(i32::MIN, |next| next.saturating_add(1)), own)
}

#[cfg(feature = "in-process")]
pub(super) fn reached(queues: &[AdmissionQueue], queue: &AdmissionQueue) -> bool {
    let most = bands_of(queues, queue).1;
    let over = |over: &AdmissionQueue| over.can_preempt && bands_of(queues, over).0 > most;
    queue.preemptible != QueuePreemptible::Never && queues.iter().any(over)
}

#[cfg(feature = "in-process")]
impl PolicySpec {
    pub(in crate::document) fn unreached_preemptible(&self) -> Box<[Box<str>]> {
        let mut paths = Vec::new();
        let on = |(name, _): &(&String, &Admission)| self.names_admission(name);
        for (name, admission) in self.admissions.iter().filter(on) {
            let scheduler = admission.scheduler.as_ref();
            let queues = scheduler.map_or(&[][..], |scheduler| scheduler.queues.as_slice());
            for (index, queue) in queues.iter().enumerate() {
                let written = queue.preemptible != QueuePreemptible::Never;
                if written && !reached(queues, queue) {
                    let path = format!("admissions.{name}.scheduler.queues[{index}].preemptible");
                    paths.push(path.into_boxed_str());
                }
            }
        }
        paths.into()
    }
}

fn check_queues(scheduler: &AdmissionScheduler, at: &At) -> Result<(), SpecError> {
    let queues = &scheduler.queues;
    let listed = queues.len();
    if listed == 0 || listed > MAX_ADMISSION_QUEUES {
        return Err(at.bad("queues", entries(listed), QUEUES_LISTED));
    }
    for (index, queue) in queues.iter().enumerate() {
        let at = At::new(format!("{}.queues[{index}]", at.0));
        match queue.priority {
            Some(own) => {
                let mut earlier = queues.iter().take(index);
                if earlier.any(|other| other.priority == Some(own)) {
                    return Err(at.bad("priority", own, SHARED_PRIORITY));
                }
            }
            None if queues
                .iter()
                .take(index)
                .any(|other| other.priority.is_none()) =>
            {
                return Err(at.bad("priority", UNSET, NO_PRIORITY_TWICE));
            }
            None if queues.iter().any(|other| other.priority == Some(i32::MAX)) => {
                return Err(at.bad("priority", UNSET, "a priority: a queue states 2147483647"));
            }
            None => {}
        }
        let (least, _) = bands_of(queues, queue);
        match (queue.size, scheduler.size) {
            (None, _) => return Err(at.bad("size", UNSET, "a whole number from 1 to 65535")),
            (Some(0), None) => return Err(at.bad("size", 0, "a whole number from 1 to 65535")),
            (Some(size), Some(cap)) if size == 0 || size > cap => {
                let reason = "a whole number from 1 to the scheduler's `size`";
                return Err(at.bad("size", size, reason));
            }
            (Some(_), _) => {}
        }
        let reason = "a whole number from 1 to 3599999";
        let wait = match queue.timeout_ms {
            Some(ms) if (1..=MAX_ADMISSION_WAIT_MS).contains(&ms) => ms,
            Some(ms) => return Err(at.bad("timeout_ms", ms, reason)),
            None => return Err(at.bad("timeout_ms", UNSET, reason)),
        };
        let percent = queue.limit_percent;
        if !(1..=AdmissionQueue::WHOLE_LIMIT).contains(&percent) {
            let reason = "a whole number from 1 to 100";
            return Err(at.bad(AdmissionQueue::LIMIT_PERCENT, percent, reason));
        }
        let yields = |under: &AdmissionQueue| {
            bands_of(queues, under).1 < least && under.preemptible != QueuePreemptible::Never
        };
        if queue.can_preempt && !queues.iter().any(yields) {
            return Err(at.bad(CAN_PREEMPT, queue.can_preempt, NOBODY_TO_PUT_OUT));
        }
        let never = |ms: &u32| *ms == 0 || *ms >= wait;
        if let Some(ms) = queue.starvation_threshold_ms.filter(never) {
            let reason = "a whole number from 1 to under the queue's `timeout_ms`";
            return Err(at.bad("starvation_threshold_ms", ms, reason));
        }
        let ages = queue.starvation_threshold_ms.is_some();
        let refused = queue.order.and_then(|order| refused_order(order, ages));
        if let Some((written, reason)) = refused {
            return Err(at.bad("order", written, reason));
        }
    }
    if scheduler.size.is_none() && scheduler.cap() > u32::from(u16::MAX) {
        return Err(at.bad("size", UNSET, SIZES_OVER_A_CAP));
    }
    let mut order = [(0_usize, 0_i32); MAX_ADMISSION_QUEUES];
    let Some(ordered) = order.get_mut(..listed) else {
        return Ok(());
    };
    for (slot, (index, queue)) in ordered.iter_mut().zip(queues.iter().enumerate()) {
        *slot = (index, queue.priority.unwrap_or(i32::MAX));
    }
    ordered.sort_unstable_by_key(|&(_, top)| top);
    for pair in ordered.windows(2) {
        let [(under, _), (over, _)] = *pair else {
            continue;
        };
        let (Some(own), Some(above)) = (
            queues.get(under).map(|q| q.limit_percent),
            queues.get(over).map(|q| q.limit_percent),
        ) else {
            continue;
        };
        if own > above {
            let at = At::new(format!("{}.queues[{under}]", at.0));
            return Err(at.bad(AdmissionQueue::LIMIT_PERCENT, own, OVER_THE_QUEUE_ABOVE));
        }
    }
    Ok(())
}

const fn refused_order(order: QueueOrder, ages: bool) -> Option<(&'static str, &'static str)> {
    match order {
        QueueOrder::Fifo => None,
        QueueOrder::FirstFit | QueueOrder::BestFit | QueueOrder::SmallestFirst if ages => None,
        QueueOrder::FirstFit => Some((
            "first-fit",
            "an order of a queue with no `starvation_threshold_ms`: state one, or write `fifo`",
        )),
        QueueOrder::BestFit => Some((
            "best-fit",
            "an order of a queue with no `starvation_threshold_ms`: state one, or write `fifo`",
        )),
        QueueOrder::SmallestFirst => Some((
            "smallest-first",
            "an order of a queue with no `starvation_threshold_ms`: state one, or write `fifo`",
        )),
        QueueOrder::TenantFair if ages => None,
        QueueOrder::TenantFair => Some((
            "tenant-fair",
            "an order of a queue with no `starvation_threshold_ms`: state one, or write `fifo`",
        )),
    }
}

fn check_retry_range(range: &Bounds<u16>, at: &At) -> Result<(), SpecError> {
    let (Some(min), Some(max)) = (range.min, range.max) else {
        return Err(SpecError::BadField {
            path: at.0.clone(),
            value: written(range),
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

/// Returns whether the limit counts sends.
fn check_load_limit(
    load_limit: &AdmissionLoadLimit,
    role: &str,
    spec: &PolicySpec,
    signals: &[SignalColumn],
    at: &At,
    sizing: Sizing,
) -> Result<bool, SpecError> {
    let old = [
        &load_limit.pool,
        &load_limit.used,
        &load_limit.capacity_per_worker,
        &load_limit.capacity,
        &load_limit.headroom,
        &load_limit.reopen,
    ];
    for ((word, reason), written) in OLD_LOAD_LIMIT_WORDS.into_iter().zip(old) {
        if let Some(Written(written)) = written {
            return Err(at.bad(word, written, reason));
        }
    }
    if load_limit.metrics.is_empty() {
        return Err(at.bad("metrics", "[]", "at least one metric with its name"));
    }
    let own = sizing.takes(role);
    let mut counts_sends = false;
    let mut reads_worker = false;
    for (index, metric) in load_limit.metrics.iter().enumerate() {
        let (name, multiplier) = (metric.name.as_str(), metric.multiplier);
        let at = At::new(format!("{}.metrics[{index}]", at.0));
        let earlier = &load_limit.metrics[..index];
        if earlier.iter().any(|earlier| earlier.name == name) {
            let reason = "a name that the load limit's metrics state once";
            return Err(at.bad("name", name, reason));
        }
        let is_request = name == AdmissionLoadLimit::REQUEST_PROMPT_TOKENS
            || name == AdmissionLoadLimit::REQUEST_MAX_OUTPUT_TOKENS;
        let term = if is_request {
            None
        } else if name == AdmissionLoadLimit::UNCACHED_TOKENS {
            if own {
                None
            } else {
                return Err(at.bad("name", name, UNCACHED_ELSEWHERE));
            }
        } else if name == AdmissionLoadLimit::IN_FLIGHT {
            if SIDES[..2].contains(&role) {
                None
            } else {
                return Err(at.bad("name", name, IN_FLIGHT_ELSEWHERE));
            }
        } else if name == OLD_IN_FLIGHT {
            return Err(at.bad("name", name, SENT_IN_FLIGHT_LEFT));
        } else if name.starts_with("request.") {
            let reason =
                "a value of the role's workers, `request.prompt_tokens` or `request.max_output_tokens`";
            return Err(at.bad("name", name, reason));
        } else if name.starts_with("candidate.") {
            let reason = "a value of the role's workers: a load limit reads no `candidate.` name other than `candidate.in_flight`";
            return Err(at.bad("name", name, reason));
        } else {
            Some(named_term(signals, &at, "name", name)?)
        };
        reads_worker |= !is_request;
        let sends = match &term {
            None => !is_request,
            Some(Named::Field(field)) => field.reads_sent(),
            Some(Named::Signal(_)) => false,
        };
        if !(multiplier > 0.0 && multiplier <= COST_PARAMETER_LIMIT) {
            return Err(at.bad("multiplier", multiplier, ABOVE_ZERO));
        }
        if let Some(Named::Signal(_)) = term {
            needs_signal_age(spec, name)?;
        }
        counts_sends |= sends;
    }
    let Some(limit) = &load_limit.limit else {
        return Err(at.bad("limit", UNSET, LIMIT_FORMS));
    };
    limit_of(limit, signals, at)?;
    let by_signal = matches!(limit, Capacity::Field(name) if signal_named(name).is_some());
    if !reads_worker && !by_signal {
        let reason = "at least one field or signal of the worker beside the request's own values";
        return Err(at.bad("metrics", &load_limit.metrics[0].name, reason));
    }
    if let Capacity::Fixed(limit) = limit {
        if !(LOAD_LIMIT_MIN..=LOAD_LIMIT_MAX).contains(limit) {
            return Err(at.bad("limit", limit, LIMIT_BOUNDS));
        }
    }
    if let Capacity::Field(name) = limit {
        needs_signal_age(spec, name)?;
    }
    let headroom = load_limit.headroom_percent;
    if whole_percent(headroom, 0..=99).is_none() {
        return Err(at.bad("headroom_percent", headroom, WHOLE_HEADROOM));
    }
    let reopen = load_limit.reopen_at_percent;
    if whole_percent(reopen, 1..=100).is_none() {
        return Err(at.bad("reopen_at_percent", reopen, WHOLE_REOPEN));
    }
    Ok(counts_sends)
}

fn in_flight_at(admission: &Admission, at: &At) -> Option<String> {
    for (role, index, load_limit) in admission.load_limits_listed() {
        if let Some(metric) = load_limit
            .metrics
            .iter()
            .position(|metric| metric.name == AdmissionLoadLimit::IN_FLIGHT)
        {
            return Some(format!(
                "{}.load_limits.{role}[{index}].metrics[{metric}].name",
                at.0
            ));
        }
    }
    None
}

/// `None` for the running window ([`AdmissionLoadLimit::RUNNING_WINDOW`]), which needs no
/// declaration.
pub(super) fn limit_of(
    limit: &Capacity,
    signals: &[SignalColumn],
    at: &At,
) -> Result<Option<(f64, Option<SignalColumn>)>, SpecError> {
    match limit {
        Capacity::Field(name) if name == AdmissionLoadLimit::RUNNING_WINDOW => Ok(None),
        Capacity::Field(name) if signal_named(name).is_none() => {
            Err(at.bad("limit", name, LIMIT_FORMS))
        }
        _ => capacity_of(limit, signals, at, "limit").map(Some),
    }
}

pub(super) const WHOLE_HEADROOM: &str = "a whole number from 0 to 99";

pub(super) const WHOLE_REOPEN: &str = "a whole number from 1 to 100";

pub(super) fn whole_percent(percent: f64, mut range: RangeInclusive<u8>) -> Option<u8> {
    // A zero written with a sign is zero.
    let percent = percent + 0.0;
    range.find(|&whole| f64::from(whole).to_bits() == percent.to_bits())
}

fn needs_signal_age(spec: &PolicySpec, written: &str) -> Result<(), SpecError> {
    let Some(name) = signal_named(written) else {
        return Ok(());
    };
    match spec.signals.get(name) {
        Some(signal) if signal.max_age_ms.is_none() => Err(SpecError::BadField {
            path: format!("signals.{name}.max_age_ms"),
            value: UNSET.to_owned(),
            reason: "an age limit: an admission's load limit reads the signal, and a stale value closes its gate",
        }),
        _ => Ok(()),
    }
}

pub(super) fn check_binding_admission(
    binding: &BindingSpec,
    admissions: &BTreeMap<String, Admission>,
    at: &At,
) -> Result<(), SpecError> {
    let Some(name) = &binding.admission else {
        return Ok(());
    };
    let Some(admission) = admissions.get(name) else {
        let reason = "an admission the document lists under `admissions`";
        return Err(at.bad("admission", format!("{name:?}"), reason));
    };
    let plan = binding.plan.unwrap_or_default();
    let reason = "an admission whose every load limit reads a role of the binding's plan";
    for role in admission.load_limits.keys() {
        if !plan.sides().contains(&role.as_str()) {
            let written = format!("{name:?}, whose load_limits.{role} reads the {role} workers");
            return Err(at.bad("admission", written, reason));
        }
    }
    Ok(())
}

pub(super) fn profile_of<'a>(binding: &'a BindingSpec, side: &str) -> Option<&'a str> {
    binding.profile.as_ref()?.of(side)
}

fn metric_reads_sent_tally(name: &str) -> bool {
    name == AdmissionLoadLimit::UNCACHED_TOKENS
        || CostTerm::named(name).is_some_and(CostTerm::reads_sent)
}

pub(super) fn reads_sent_tally(admission: &Admission) -> bool {
    admission.load_limits_listed().any(|(role, _, limit)| {
        role != "encode"
            && limit
                .metrics
                .iter()
                .any(|metric| metric_reads_sent_tally(&metric.name))
    })
}

pub(super) fn load_limit_reads_sent(spec: &PolicySpec, profile: &str) -> bool {
    spec.bindings.iter().any(|binding| {
        let Some(admission) = binding
            .admission
            .as_deref()
            .and_then(|name| spec.admissions.get(name))
        else {
            return false;
        };
        let plan = binding.plan.unwrap_or_default();
        plan.sides().iter().any(|&side| {
            side != "encode"
                && profile_of(binding, side) == Some(profile)
                && admission.load_limits.get(side).is_some_and(|limits| {
                    limits.iter().any(|limit| {
                        limit
                            .metrics
                            .iter()
                            .any(|metric| metric_reads_sent_tally(&metric.name))
                    })
                })
        })
    })
}

pub(super) fn keep_one_tally(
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

pub(super) fn check_admissions_alike(
    specs: &[BindingSpec],
    bindings: &[Binding],
    asked: &[RequestMatch],
    held: &[u64],
    profiles: &BTreeMap<String, ProfileSpec>,
    admissions: &BTreeMap<String, Admission>,
) -> Result<(), SpecError> {
    let keeps_order = |name: &String| {
        admissions
            .get(name)
            .is_some_and(|admission| !admission.load_limits.is_empty())
    };
    let mut named = Vec::new();
    for (at, binding) in specs.iter().enumerate() {
        if let Some(name) = binding.admission.as_ref().filter(|name| keeps_order(name)) {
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
            } else if held[first] != held[second] {
                Some(OTHER_LABELS)
            } else if !reads_sent_tally(&admissions[name])
                || keep_one_tally(earlier, later, profiles)
            {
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
