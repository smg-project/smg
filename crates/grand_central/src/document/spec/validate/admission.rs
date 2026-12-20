//! The checks of a spec's `admissions` and of the bindings that name one: an admission's name and
//! each of its fields by the field's path, its rate limits, the name a binding writes, a load
//! limit's role against the plan of each binding that names its admission, and the words the
//! bindings of one model state alike.
//!
//! - A word that left the layout is refused first, by its old path, with a message that names
//!   its new place ([`check_old_words`]).
//! - An admission that a binding names is on. One that no binding names is off, and is checked
//!   for its shape as any other is.
//! - The engine over worker lists runs an admission that is on, and says what of it this build
//!   lacks where it builds the load limits (`admitted_of`). A build without that engine runs
//!   none: one that is on is refused there by name, behind every check of shape.
//! - That engine counts a limit of an admission that is on, in every host that runs it. Without
//!   it the limit is refused at its `rate_limits`.
//! - Every build refuses a limit in `enforce` whose amount times a `share` written as a number
//!   is under 1, at its `mode`, and seconds of burst outside 1 to 60, at that word.
//! - A `share` that is a number is a part of one, above 0 and at most 1. No host refuses `auto`,
//!   written or left out.

use std::{collections::BTreeMap, fmt, ops::RangeInclusive};

use super::{
    check_bounds, named_as_a_signal, named_term,
    profile::capacity_of,
    refusal::{check_one_block_an_amount, check_refusal, written_at},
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

/// What a build without the engine over worker lists lacks under an admission that a binding
/// names: no engine keeps its load limits.
const ADMISSION_ON: &str = "an admission that a binding names";

/// What this build lacks under a host that does not hold requests: a held request would be
/// refused where the spec says that it waits.
const ENFORCE_WITH_NO_HOLD: &str = "an admission in `enforce`, under a host that holds no request";

/// What this build lacks under a host that does not answer by a `refusal` block: the answer
/// would keep the host's own status and drop the block's headers.
const BLOCK_WITH_NO_ANSWER: &str = "a `refusal` block, under a host that does not answer by it";

/// What this build lacks under a host that does not count in-flight requests on its worker
/// objects: `sent.in_flight` would read zero across requests that hold no load guard.
const IN_FLIGHT_WITHOUT_WORKER_LOAD: &str =
    "`sent.in_flight`, under a host that does not count worker load";

/// What a load limit of another role than `single` is told when it names
/// [`AdmissionLoadLimit::IN_FLIGHT`].
const IN_FLIGHT_ELSEWHERE: &str =
    "a name this load limit takes: a load limit of the `single` role reads it";

/// What the retry range is held to: both of its ends are written.
const BOTH_ENDS: &str = "a range with both min and max";

/// What a load limit refused its own term ([`AdmissionLoadLimit::UNCACHED_TOKENS`]) is told. The
/// standalone service takes it too, so the reason names the build and no host.
const UNCACHED_ELSEWHERE: &str =
    "a name this load limit takes: a load limit of the `single` role reads it, in a build with the engine over worker lists";

const LIMIT_BOUNDS: &str = "a number from 1e-12 to 1e12: a role's ceiling adds it up over its \
     workers, in fixed steps too fine to move a limit of 1e-12 or more";

const ABOVE_ZERO: &str =
    "a number above zero, at most 1e15: each metric adds to a load limit's use, and none takes from it";

/// What a build lacks under an admission that a binding names and that states a limit: without
/// the engine over worker lists no engine counts a limit.
const LIMIT_ON: &str = "a rate limit of an admission that a binding names";

/// What no build runs: a limit in `enforce` with an amount that the admission's `share`, written
/// as a number, brings under 1. Its budget holds less than one request or one token: a request
/// has room on a full counter alone, and each one behind it waits more than a minute of refill.
const ENFORCED_UNDER_ONE: &str = "a rate limit in `enforce` whose amount times `share` is under 1";

const SHARE_FORM: &str = "a number above 0, at most 1, or `auto`";

/// What this build lacks under a host that states no request's tenant: a limit by tenant would
/// count nobody there.
const BY_TENANT_WITH_NO_TENANT: &str = "a rate limit by tenant, under a host that states no tenant";

/// What this build lacks under a host that states no request's tenant: an order by tenant would
/// find every ticket in the one line there.
const TENANT_FAIR_WITH_NO_TENANT: &str = "an order by tenant, under a host that states no tenant";

const NO_SCHEDULER: &str =
    "a scheduler with one queue or more: an admission with a `sent.` metric states one";

/// What a scheduler is held to in an admission with no load limit: such an admission holds no
/// request.
const SCHEDULER_WITH_NO_LOAD_LIMIT: &str =
    "left out: a scheduler holds requests for a load limit, and the admission states none";

const QUEUES_LISTED: &str = "a list of 1 to 8 queues: this build holds eight at the most";

const SHARED_PRIORITY: &str = "a priority that no earlier queue states";

const NO_PRIORITY_TWICE: &str =
    "a priority: one queue at most leaves it out, the top one, which holds every number above the others";

/// What a scheduler that writes no cap is held to: its queues' sizes sum to a cap that one host
/// keeps.
const SIZES_OVER_A_CAP: &str =
    "a cap for queues whose sizes sum over 65535: write one from 1 to 65535";

/// The words that left an admission's layout, each with the message for a spec that still writes
/// it. They are refused in this order, ahead of every check of the new layout.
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

/// The words of a load limit in the list form, each with the message for a load limit that still
/// writes it.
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

/// What a rule of `has-room` that still writes the old word of its capacity is told.
pub(super) const CAPACITY_LEFT: &str = "left out: the word is written `capacity_per_worker`";

/// What a rule of `has-room` that writes the running window as its capacity is told: the name
/// is a load limit's own.
pub(super) const WINDOW_ELSEWHERE: &str = "a capacity of this rule: the worker's running window is written as the `limit` of an admission's load limit";

/// What a rule of `has-room` that leaves its capacity out is held to: the word has no default.
pub(super) const NO_CAPACITY: &str =
    "a finite number above zero, or a declared signal written signal.<name>";

/// What a load limit's `limit` is held to: the word has no default.
pub(super) const LIMIT_FORMS: &str = "a finite number above zero, a declared signal written signal.<name>, or the worker's running window written load.max_running";

/// What a refusal shows where a field with no default is left out.
pub(super) const UNSET: &str = "unset";

const LIMIT_AMOUNT: &str = "a whole number from 1 to 4294967295";

const LIMIT_BURST: &str = "a whole number of seconds from 1 to 60";

/// What a limit is held to: one of its six amounts is written.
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

/// The standalone controller copies a limit's spending to its standby by the limit's own amounts.
const NAMED_BY_FRAMES: &str =
    "a rate limit's `tenants`, under a host whose requests are made of frames";

/// What two bindings of one plan state apart: each names another admission. Two names would
/// keep two orders over one pool.
const SECOND_ADMISSION: &str = "a second admission among a model's bindings of one plan";

/// What two bindings of one admission state apart: other labels, so they read other workers.
const OTHER_LABELS: &str = "an admission whose bindings of one model state other `labels`";

/// What the profiles of one side state apart: two tallies of sends.
const OTHER_TALLY: &str =
    "an admission whose profiles of one side state another `sent_ttl_ms` or `sent_report_delay_ms`";

/// The word that gives a queue's bands the right to put a placed request of a lower queue out
/// ([`AdmissionQueue::can_preempt`](crate::document::spec::AdmissionQueue::can_preempt)). The
/// lower queue says how far that reaches
/// ([`AdmissionQueue::preemptible`](crate::document::spec::AdmissionQueue::preemptible)).
const CAN_PREEMPT: &str = "can_preempt";

/// What is asked of a queue that writes [`CAN_PREEMPT`] where no queue under it lets its
/// requests be put out. A queue's `preemptible` is `never` where it is left out.
const NOBODY_TO_PUT_OUT: &str =
    "`true` only where a queue under it writes `preemptible: before_first_byte` or `always`: `can_preempt` alone evicts nobody";

/// Which load limits of an admission take the load limit's own term
/// ([`AdmissionLoadLimit::UNCACHED_TOKENS`]), by its host and by the plans
/// of the bindings that name it.
#[derive(Clone, Copy)]
enum Sizing {
    /// None: the host's engine sizes no request by its estimate.
    Nowhere,
    /// A load limit of the `single` side alone: a binding of the plan `single` names the
    /// admission, or none names it, or the host's requests are made of frames. A load limit of
    /// a pair's side is no side of the plan `single`, and a host of frames sizes no pair and no
    /// request with an item to encode: it judges each ahead of its decision, at its whole prompt.
    Single,
    /// A load limit of the `single` side, and of a pair's two sides: the prefills by the
    /// estimate, the decodes at the whole prompt. Bindings of the plans `pd-pair` and `epd`
    /// alone name the admission, and the host's requests are not made of frames. A request with
    /// an item to encode is sized as its pair is, and no count takes an encoder's send: a load
    /// limit of the encoders' pool takes no such name.
    Sides,
}

impl Sizing {
    /// Whether a load limit of `side` takes the name.
    fn takes(self, side: &str) -> bool {
        match self {
            Self::Nowhere => false,
            Self::Single => side == SIDES[0],
            Self::Sides => side != SIDES[3],
        }
    }
}

/// What a host says on its stage registry that an admission asks of it.
#[derive(Clone, Copy)]
pub(super) struct Host {
    /// Whether the host holds a request on a ticket until its turn.
    pub(super) holds_requests: bool,
    /// Whether the host states each request's tenant.
    pub(super) states_tenants: bool,
    /// Whether the host's engine sizes a held request by its estimate of the prompt left to
    /// prefill: the engine over worker lists does, in a host's own process and in the
    /// standalone service. It is the build's flag, no stage registry's: a build without that
    /// engine sizes none. A load limit of such a host takes the name of the load limit's own
    /// term ([`AdmissionLoadLimit::UNCACHED_TOKENS`]), on the sides the host sizes ([`Sizing`]).
    pub(super) sizes_by_estimate: bool,
    /// Whether the host's requests are made of frames. Such a host trues up each request at its
    /// end, as a host's own process does: a single request, a pair and a request with an item
    /// to encode. Its engine sizes no pair by an estimate ([`Sizing`]).
    pub(super) asks_by_frames: bool,
    /// Whether the host answers a refused request by the `refusal` block of the place that
    /// refused it (`StageRegistry::answering_refusal_blocks`).
    pub(super) answers_refusal_blocks: bool,
    /// Whether the host counts every in-flight request on its worker object
    /// (`StageRegistry::counting_worker_load`).
    pub(super) counts_worker_load: bool,
}

/// Checks the admissions `spec` lists: their count, each name, written as a signal's, and each
/// field by its path. `signals` are the spec's, resolved. An admission that is on is noted in
/// `deferred` by what `host` says, then by a limit in `enforce` whose budget is under one
/// request or one token, then by a limit where the build counts none, and last by the lack of a
/// build without the engine over worker lists. No host is refused a kind's budget: one that
/// counts a limit trues up each request at its end, which corrects each kind.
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
        let sides = !host.asks_by_frames && named_by_sided_plans_alone(spec, name);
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
        // A written block is its host's to answer by; the path is the first place of the
        // admission that writes one.
        if let Some(path) = written_at(admission, &at).filter(|_| !host.answers_refusal_blocks) {
            deferred.note(path, BLOCK_WITH_NO_ANSWER);
        }
        // `sent.in_flight` reads each worker object's live load counter; the path is the first
        // metric of the admission that names it.
        if let Some(path) = in_flight_at(admission, &at).filter(|_| !host.counts_worker_load) {
            deferred.note(path, IN_FLIGHT_WITHOUT_WORKER_LOAD);
        }
        let unstated =
            |limit: &AdmissionRateLimit| !host.states_tenants && limit.by == RateLimitBy::Tenant;
        if let Some(index) = admission.rate_limits.iter().position(unstated) {
            let path = format!("{}.rate_limits[{index}].shared", at.0);
            deferred.note(path, BY_TENANT_WITH_NO_TENANT);
        }
        let names = |limit: &AdmissionRateLimit| host.asks_by_frames && !limit.tenants.is_empty();
        if let Some(index) = admission.rate_limits.iter().position(names) {
            let path = format!("{}.rate_limits[{index}].tenants", at.0);
            deferred.note(path, NAMED_BY_FRAMES);
        }
        // The same rule for a queue's order by tenant: the first queue of the list that says it.
        let fair = |queue: &AdmissionQueue| queue.order == Some(QueueOrder::TenantFair);
        let mut queues = admission.scheduler.iter().flat_map(|held| &held.queues);
        if let Some(index) = queues.position(fair).filter(|_| !host.states_tenants) {
            let path = format!("{}.scheduler.queues[{index}].order", at.0);
            deferred.note(path, TENANT_FAIR_WITH_NO_TENANT);
        }
        let follows = admission.share_is_auto();
        // A limit in `enforce` refuses the request it has no room for. One whose budget in this
        // host is under one request, or under one token, has room for a request on a full
        // counter alone, and keeps each one behind it out for more than a minute of refill: the
        // spec stays refused. The check reads a number alone: under `auto` no count is known
        // here, and a part that falls under one request as the count grows passes one request on
        // each full counter.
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

/// Whether bindings of the plans `pd-pair` and `epd` alone name the admission `name`, and one
/// does: its load limits then read a pair's two sides, an encode request's pair among them, and
/// no side of the plan `single`.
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
        // No load limit, no hold: a scheduler would say nothing.
        return Err(at.bad("scheduler", "written", SCHEDULER_WITH_NO_LOAD_LIMIT));
    }
    // A number at `share` is a part of one. The read of the key took no word but `auto` beside a
    // number, and no written 0.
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

/// The words that left the layout, in an admission that still writes one ([`OLD_WORDS`]): the
/// first is refused by its old path, with the value as the spec writes it, with a message that
/// names the word's new place. It is refused wherever it is written, at its old default too. The
/// check runs ahead of every check of the new layout: a spec in the old layout is told where its
/// word went, never that a word of the new layout is unset.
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
    Ok(())
}

/// A count of a list's entries, for a refusal's message.
fn entries(count: usize) -> String {
    if count == 1 {
        "1 entry".to_owned()
    } else {
        format!("{count} entries")
    }
}

/// A range as a spec writes it, for a refusal's message.
fn written<T: fmt::Display>(range: &Bounds<T>) -> String {
    match (&range.min, &range.max) {
        (Some(min), Some(max)) => format!("{{ min: {min}, max: {max} }}"),
        (Some(min), None) => format!("{{ min: {min} }}"),
        (None, Some(max)) => format!("{{ max: {max} }}"),
        (None, None) => "{}".to_owned(),
    }
}

/// An admission's limits under `at`: four at the most, each with an amount, each amount a whole
/// number from 1, and its seconds of burst from 1 to 60.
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
    let mut counts_sends = false;
    for (role, index, load_limit) in admission.load_limits_listed() {
        let at = At::new(format!("{}.load_limits.{role}[{index}]", at.0));
        counts_sends |= check_load_limit(load_limit, role, spec, signals, &at, sizing)?;
    }
    let Some(scheduler) = &admission.scheduler else {
        return if counts_sends {
            Err(at.bad("scheduler", UNSET, NO_SCHEDULER))
        } else {
            Ok(())
        };
    };
    if !counts_sends {
        return Err(at.bad(
            "load_limits",
            "no `sent.` metric",
            "a scheduler needs a load limit with a `sent.` metric",
        ));
    }
    let at = at.sub("scheduler");
    // The retry range has no default: it is an operator's promise, and one left out is refused
    // by its path.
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
    check_queues(scheduler, &at)
}

/// The bands that `queue` holds among `queues`, both inclusive: its own
/// priority and every number under it, down to the next queue. A queue of
/// no `priority` holds every band above the other queues.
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

/// Whether a put-out can reach the requests of `queue`, one of `queues`: it lets them be put
/// out (`preemptible`), and a queue wholly over it states the right (`can_preempt`). A queue's
/// word of its own requests is a permission and no act: a spec may write it ahead of the queue
/// that takes the right. Where none takes it, the word has no effect, and the spec loads all the
/// same.
#[cfg(feature = "in-process")]
pub(super) fn reached(queues: &[AdmissionQueue], queue: &AdmissionQueue) -> bool {
    let most = bands_of(queues, queue).1;
    let over = |over: &AdmissionQueue| over.can_preempt && bands_of(queues, over).0 > most;
    queue.preemptible != QueuePreemptible::Never && queues.iter().any(over)
}

#[cfg(feature = "in-process")]
impl PolicySpec {
    /// The paths of the queues whose `preemptible` has no effect, in the admissions that a
    /// binding names: each lets its requests be put out, and no queue over it states the right
    /// ([`reached`]). The engine warns of each where it takes the spec
    /// ([`AppliedSpec::unreached_preemptible`](crate::document::AppliedSpec::unreached_preemptible)).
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

/// The queues of a scheduler, under `at`:
/// - from one to eight, each of one priority that no other queue states, one at most stating
///   none (the top);
/// - each of a queue's words in its range, and an order that the queue may state
///   ([`refused_order`]);
/// - bands follow from priorities ([`bands_of`]): no band lies in two queues, and none between
///   two;
/// - a queue states its size and its longest wait, neither with a default; a written cap bounds
///   each queue's size, and where none is written the sizes sum to one that a host keeps;
/// - the reserves sum under 1, and a queue reserves only where another queue's band lies under it;
/// - a queue takes the right to put a request out only where a queue under it lets its requests
///   be put out ([`CAN_PREEMPT`]).
fn check_queues(scheduler: &AdmissionScheduler, at: &At) -> Result<(), SpecError> {
    let queues = &scheduler.queues;
    let listed = queues.len();
    if listed == 0 || listed > MAX_ADMISSION_QUEUES {
        return Err(at.bad("queues", entries(listed), QUEUES_LISTED));
    }
    let lowest = queues.iter().map(|queue| bands_of(queues, queue).0);
    let lowest = lowest.min().unwrap_or(i32::MIN);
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
        // A queue's size and its longest wait have no default: each is an operator's promise,
        // and one left out is refused by its path.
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
        if !(0.0..1.0).contains(&queue.reserved_share) {
            let reason = "a number from 0 to under 1";
            return Err(at.bad("reserved_share", queue.reserved_share, reason));
        }
        // A reserve keeps room from the held bands under its queue: where
        // none lies under it, no request would read it.
        if queue.reserved_share > 0.0 && least == lowest {
            let reason = "above 0 only where a held band lies under the queue";
            return Err(at.bad("reserved_share", queue.reserved_share, reason));
        }
        // The right puts a request of a queue under its own out, as far
        // as that queue's own word reaches (`preemptible`): where no queue
        // under it states one but `never`, there is nobody to put out.
        let yields = |under: &AdmissionQueue| {
            bands_of(queues, under).1 < least && under.preemptible != QueuePreemptible::Never
        };
        if queue.can_preempt && !queues.iter().any(yields) {
            return Err(at.bad(CAN_PREEMPT, queue.can_preempt, NOBODY_TO_PUT_OUT));
        }
        // A ticket ends at its longest wait: a threshold at or over the
        // queue's wait is an age that no ticket reaches.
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
    // Where no cap is written, the cap is the sum of the queues' sizes:
    // a host keeps it in the cap's own kind of number.
    if scheduler.size.is_none() && scheduler.cap() > u32::from(u16::MAX) {
        return Err(at.bad("size", UNSET, SIZES_OVER_A_CAP));
    }
    // The lowest band keeps a part of every load limit: the reserves
    // together stay under the whole of it. They are summed as the hold sums
    // them, the highest queue first, so the part it keeps is above zero.
    let shares = queues.iter();
    let mut shares: Vec<_> = shares
        .map(|queue| (bands_of(queues, queue).0, queue.reserved_share))
        .collect();
    shares.sort_unstable_by_key(|&(least, _)| core::cmp::Reverse(least));
    let reserved: f64 = shares.iter().map(|&(_, share)| share).sum();
    if reserved >= 1.0 {
        let reason = "queues whose `reserved_share` sum under 1";
        return Err(at.bad("queues", reserved, reason));
    }
    Ok(())
}

/// Why a queue may not state `order`, with the word as it is written: `None` for an order the
/// queue may state. Every order but `fifo` lets a ticket pass an earlier one of its band, and
/// only a starved ticket ends that, so such an order needs the queue's threshold (`ages`). Every
/// order that the word lists is built.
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

/// The range a refusal's retry hint is drawn from: both ends written, each a second or more, the
/// least at or under the most.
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

/// Returns whether the limit counts sends. It reads a role's workers, so request and candidate
/// fields are invalid. Only signals require an age bound. The running window comes from
/// registration.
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
    for (index, metric) in load_limit.metrics.iter().enumerate() {
        let (name, multiplier) = (metric.name.as_str(), metric.multiplier);
        let at = At::new(format!("{}.metrics[{index}]", at.0));
        let earlier = &load_limit.metrics[..index];
        if earlier.iter().any(|earlier| earlier.name == name) {
            let reason = "a name that the load limit's metrics state once";
            return Err(at.bad("name", name, reason));
        }
        if name.starts_with("request.") || name.starts_with("candidate.") {
            let reason =
                "a value of the role's workers: a load limit reads none of a request or of a candidate";
            return Err(at.bad("name", name, reason));
        }
        // The load limit's own metrics are `sent.` ones that no stage's rule takes, so the
        // names' resolver does not know them. A load limit of the `single` role takes
        // `sent.uncached_tokens` where the host's engine sizes a request by its estimate, and so
        // does one of a pair's role where bindings of the plans `pd-pair` and `epd` alone name
        // its admission and the host's requests are not made of frames ([`Sizing`]). A load
        // limit of the `single` role takes `sent.in_flight`, and a named admission that writes
        // it asks its host for `counting_worker_load`. Any other load limit is refused the name
        // at the path with the error of a name the resolver does not know, and a reason that
        // says which load limit takes it.
        let term = if name == AdmissionLoadLimit::UNCACHED_TOKENS {
            if own {
                None
            } else {
                return Err(at.bad("name", name, UNCACHED_ELSEWHERE));
            }
        } else if name == AdmissionLoadLimit::IN_FLIGHT {
            if role == SIDES[0] {
                None
            } else {
                return Err(at.bad("name", name, IN_FLIGHT_ELSEWHERE));
            }
        } else {
            Some(named_term(signals, &at, "name", name)?)
        };
        let sends = match &term {
            None => true,
            Some(Named::Field(field)) => field.reads_sent(),
            Some(Named::Signal(_)) => false,
        };
        // A load is a sum of parts that are not negative.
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

/// The path of the first `sent.in_flight` metric of `admission`, if any.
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

/// One worker's limit as the load limit under `at` writes it, by
/// [`capacity_of`]; `None` for the running window
/// ([`AdmissionLoadLimit::RUNNING_WINDOW`]), which needs no declaration.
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

/// A percent as a spec writes one: a whole number of `range`, else `None`.
/// The engine works a percent in whole numbers, so a whole ceiling stands exactly.
pub(super) fn whole_percent(percent: f64, mut range: RangeInclusive<u8>) -> Option<u8> {
    // A zero written with a sign is zero.
    let percent = percent + 0.0;
    range.find(|&whole| f64::from(whole).to_bits() == percent.to_bits())
}

/// A load limit that reads the signal `written` names (`signal.<name>`) needs
/// that signal's age limit. A name that is no declared signal's was
/// refused where the load limit names it.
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

/// A binding's `admission` under `at`, the binding's own path. The name is
/// an admission the document lists, and each role that the admission
/// writes load limits for is a role of the binding's plan.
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

/// The profile a binding names for `side`: its one profile for the side
/// `single`, or the side's own in its map by side.
pub(super) fn profile_of<'a>(binding: &'a BindingSpec, side: &str) -> Option<&'a str> {
    binding.profile.as_ref()?.of(side)
}

/// Whether a bound admission load limit reads the send tally of `profile` on
/// any side of its binding's plan (`sent.requests`, `sent.tokens`, or
/// `sent.uncached_tokens`; `sent.in_flight` reads worker load guards directly,
/// and `encode` builds no send tally).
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
                        limit.metrics.iter().any(|metric| {
                            metric.name == AdmissionLoadLimit::UNCACHED_TOKENS
                                || CostTerm::named(&metric.name).is_some_and(CostTerm::reads_sent)
                        })
                    })
                })
        })
    })
}

/// Whether the profiles `earlier` and `later` name for one side keep one
/// tally of sends, on each side both name: the same `sent_ttl_ms` and the
/// same `sent_report_delay_ms`.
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

/// Holds the bindings that take requests of one model to state an admission's three words alike
/// ([`OfOneModel`]):
/// - those of one plan name one admission among them: each names it, or names none;
/// - those of one admission state the same `labels`, read by the mask the engine keeps, so the
///   same labels in another order state the same;
/// - their profiles of one side keep one tally of sends.
///
/// An admission with no load limit keeps no order: a binding that names one counts as naming
/// none here.
///
/// A word that differs is refused at the later binding's `admission`, with the place of the
/// earlier one. Two bindings that name an admission are read against each other, and whether
/// they take requests of one model is asked of the two that state a word apart alone.
/// `specs` and `bindings` are the spec's bindings and the built ones, place for place, `asked`
/// what each asks of a request, `held` the mask of labels each holds its workers to, and
/// `profiles` the spec's.
pub(super) fn check_admissions_alike(
    specs: &[BindingSpec],
    bindings: &[Binding],
    asked: &[RequestMatch],
    held: &[u64],
    profiles: &BTreeMap<String, ProfileSpec>,
    admissions: &BTreeMap<String, Admission>,
) -> Result<(), SpecError> {
    // The bindings that name an admission with a load limit, each by its place
    // and the name.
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
            } else if admissions[name].scheduler.is_none()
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
