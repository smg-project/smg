//! The checks of a document's `admissions` and of the bindings that name
//! one: an admission's name and each of its fields by the field's path, its
//! rate limits, the name a binding writes, a load limit's side against the
//! plan of each binding that names its admission, and the words the
//! bindings of one model state alike. An admission that is off, and one
//! that no binding names, is checked for its shape as any other is. The
//! engine over worker lists runs one that is on, and says what of it this
//! build lacks where it builds the load limits
//! ([`admitted_of`](super::load_limits::admitted_of)). A build without that
//! engine runs none: one that is on is refused there by name, behind every
//! check of shape. That engine counts a limit of one that is on, in every
//! host that runs it. Without it the limit is refused at its `rate_limits`.
//! Every build refuses a limit in `enforce` whose amount times `share` is
//! under 1, at its `mode`.

use std::{collections::BTreeMap, fmt};

use super::{
    check_bounds, named_as_a_signal, named_term, profile::capacity_of, At, Deferred, Named,
    SIGNAL_NAME_FORM,
};
use crate::{
    document::spec::{
        Admission, AdmissionLoadLimit, AdmissionMode, AdmissionRateLimit, BindingAdmission,
        BindingSpec, Bounds, Capacity, PlanName, PolicySpec, ProfileSpec, QueueOrder, RateLimitBy,
        SpecError, COST_PARAMETER_LIMIT, MAX_ADMISSIONS, MAX_ADMISSION_BANDS, MAX_ADMISSION_LIMITS,
        MAX_ADMISSION_LOAD_LIMITS, MAX_ADMISSION_WAIT_MS, SIDES,
    },
    engine::framework::{Binding, OfOneModel, RequestMatch},
    load::signals::SignalColumn,
    stages::cost_terms::signal_named,
};

/// What a build without the engine over worker lists lacks under an
/// admission that is on: no engine keeps its load limits.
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

/// What a load limit that is refused its own term is told
/// ([`AdmissionLoadLimit::UNCACHED_TOKENS`]): which load limit takes the name.
/// The standalone service takes it there too, so the reason names the
/// build and no host.
const UNCACHED_ELSEWHERE: &str =
    "a name this load limit takes: a load limit of the `single` side reads it, in a build with the engine over worker lists";

/// What a build lacks under an admission that is on and states a limit:
/// without the engine over worker lists no engine counts a limit.
const LIMIT_ON: &str = "a rate limit of an admission that is on";

/// What no build runs: a limit in `enforce` with an amount that the
/// admission's `share` brings under 1. Its budget in this host has no room
/// for one request, or for one token, so it would refuse every request.
const ENFORCED_UNDER_ONE: &str = "a rate limit in `enforce` whose amount times `share` is under 1";

/// What this build lacks under a host that states no request's tenant: a
/// limit by tenant would count nobody there.
const BY_TENANT_WITH_NO_TENANT: &str = "a rate limit by tenant, under a host that states no tenant";

/// What this build lacks under a host whose requests are made of frames,
/// for an admission that a binding of the plan `epd` names. Such a host
/// trues a request with an item to encode up at the end of its pair's
/// decode, as a pair, and its budgets by kind are not built there yet: no
/// case holds one for such a request.
const KIND_ON_EPD_BY_FRAMES: &str =
    "a rate limit's budget of one kind of token, in an admission that a binding of the plan `epd` names, under a host whose requests are made of frames";

/// What a word of the hold that has no default is held to in an admission
/// with no load limit: such an admission holds no request.
const HOLD_WORD_WITH_NO_LOAD_LIMIT: &str =
    "left out: the word is the hold's, and an admission with no load limit holds no request";

/// What a word of the hold that has a default is held to in an admission
/// with no load limit.
const HOLD_DEFAULT_WITH_NO_LOAD_LIMIT: &str =
    "its default: the word is the hold's, and an admission with no load limit holds no request";

/// What an amount of a limit is held to.
const LIMIT_AMOUNT: &str = "a whole number from 1 to 4294967295";

/// What a limit is held to: one of its five amounts is written.
const NO_AMOUNT: &str =
    "a rate limit that states `requests_per_minute`, `tokens_per_minute` or a kind's `_tokens_per_minute`";

/// The one word two bindings of one plan state apart: each names another
/// admission. Two names would keep two orders over one pool.
const SECOND_ADMISSION: &str = "a second admission among a model's bindings of one plan";

/// The second word: two bindings of one admission state other labels, so
/// they read other workers.
const OTHER_LABELS: &str = "an admission whose bindings of one model state other `match.labels`";

/// The third word: the profiles of one side keep two tallies of sends.
const OTHER_TALLY: &str =
    "an admission whose profiles of one side state another `sent_ttl_ms` or `sent_report_delay_ms`";

/// Which load limits of an admission take the load limit's own term
/// ([`AdmissionLoadLimit::UNCACHED_TOKENS`]), by its host and by the plans
/// of the bindings that name it.
#[derive(Clone, Copy)]
enum Sizing {
    /// None: the host's engine sizes no request by its estimate.
    Nowhere,
    /// A load limit of the `single` side alone: a binding of another plan
    /// than `pd-pair` names the admission, or none names it, or the host's
    /// requests are made of frames. No build sizes a request with an item
    /// to encode by its estimate, a load limit of a pair's side is no side
    /// of the plan `single`, and a host of frames sizes no pair: it judges
    /// a pair ahead of its decision, at its whole prompt.
    Single,
    /// A load limit of the `single` side, and of a pair's two sides: the
    /// prefills by the estimate, the decodes at the whole prompt. Bindings
    /// of the plan `pd-pair` alone name the admission, and the host's
    /// requests are not made of frames.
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

/// What a host says on its catalog that an admission asks of it.
#[derive(Clone, Copy)]
pub(super) struct Host {
    /// Whether the host states each request's priority band.
    pub(super) states_bands: bool,
    /// Whether the host holds a request on a ticket until its turn.
    pub(super) holds_requests: bool,
    /// Whether the host states each request's tenant.
    pub(super) states_tenants: bool,
    /// Whether the host's engine sizes a held request by its estimate of
    /// the prompt left to prefill: the engine over worker lists does, in a
    /// host's own process and in the standalone service. It is the build's
    /// word, and no catalog's: a build without that engine sizes none. A
    /// load limit of such a host takes the name of the load limit's own
    /// term ([`AdmissionLoadLimit::UNCACHED_TOKENS`]), on the sides that
    /// the host sizes ([`Sizing`]).
    pub(super) sizes_by_estimate: bool,
    /// Whether the host's requests are made of frames: such a host trues
    /// up a single request and a pair, and no request with an item to
    /// encode.
    /// Its engine sizes no pair by an estimate either ([`Sizing`]).
    pub(super) asks_by_frames: bool,
}

/// Checks the admissions `spec` lists: their count, each name, which is
/// written as a signal's, and each field by its path. `signals` are the
/// document's, resolved. An admission that is on is noted in `deferred`
/// by what `host` says, by a kind's budget that no end corrects, then by a
/// limit in `enforce` whose budget is under one request or one token,
/// then by a limit where the build counts none, and last by the lack of a
/// build without the engine over worker lists.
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
        // A host of frames sizes no pair: it judges a pair ahead of its
        // decision, at its whole prompt.
        let pairs = !host.asks_by_frames && named_by_pairs_alone(spec, name);
        let sizing = match (host.sizes_by_estimate, pairs) {
            (false, _) => Sizing::Nowhere,
            (true, false) => Sizing::Single,
            (true, true) => Sizing::Sides,
        };
        check_admission(admission, spec, signals, &at, sizing)?;
        if !admission.enabled {
            continue;
        }
        // The band is the hold's word: an admission with no load limit asks
        // none.
        if !admission.load_limits.is_empty() && !host.states_bands {
            deferred.note(at.field("enabled"), ON_WITH_NO_BANDS);
        }
        if admission.mode == AdmissionMode::Enforce && !host.holds_requests {
            deferred.note(at.field("mode"), ENFORCE_WITH_NO_HOLD);
        }
        let unstated =
            |limit: &AdmissionRateLimit| !host.states_tenants && limit.by == RateLimitBy::Tenant;
        if let Some(index) = admission.rate_limits.iter().position(unstated) {
            let path = format!("{}.rate_limits[{index}].by", at.0);
            deferred.note(path, BY_TENANT_WITH_NO_TENANT);
        }
        // A kind's budget is corrected at each request's end. A host's own
        // process trues up each request. A host of frames trues up a
        // request with an item to encode too, which a binding of the plan
        // `epd` takes, and its budgets by kind are not built there yet: the
        // refusal stands, and the first such word is named.
        let kinds = admission
            .rate_limits
            .iter()
            .map(AdmissionRateLimit::first_kind);
        let unheard = kinds
            .enumerate()
            .find_map(|(index, kind)| Some((index, kind?)));
        let unbuilt = || host.asks_by_frames && named_by(spec, name, PlanName::Epd);
        if let Some((index, kind)) = unheard.filter(|_| unbuilt()) {
            let path = format!("{}.rate_limits[{index}].{kind}", at.0);
            deferred.note(path, KIND_ON_EPD_BY_FRAMES);
        }
        // A limit in `enforce` refuses the request it has no room for. One
        // whose budget in this host is under one request, or under one
        // token, would refuse them all: an outage written in a spec.
        let under_one = |amount: Option<u32>| {
            amount.is_some_and(|amount| f64::from(amount) * admission.share < 1.0)
        };
        let starved = |limit: &AdmissionRateLimit| {
            let amounts = limit.amounts();
            limit.mode == AdmissionMode::Enforce
                && amounts.iter().any(|(_, amount)| under_one(*amount))
        };
        if let Some(index) = admission.rate_limits.iter().position(starved) {
            let path = format!("{}.rate_limits[{index}].mode", at.0);
            deferred.note(path, ENFORCED_UNDER_ONE);
        }
        if !admission.rate_limits.is_empty() && cfg!(not(feature = "in-process")) {
            deferred.note(at.field("rate_limits"), LIMIT_ON);
        }
        if cfg!(not(feature = "in-process")) {
            deferred.note(at.field("enabled"), ADMISSION_ON);
        }
    }
    Ok(())
}

/// Whether a binding of the plan `plan` names the admission `name`. A
/// binding of the plan `epd` takes the requests with an item to encode,
/// and one of the plan `pd-pair` takes pairs.
fn named_by(spec: &PolicySpec, name: &str, plan: PlanName) -> bool {
    spec.bindings.iter().any(|binding| {
        let names = matches!(
            &binding.admission,
            Some(BindingAdmission::Named(named)) if named == name
        );
        names && binding.plan == Some(plan)
    })
}

/// Whether bindings of the plan `pd-pair` alone name the admission `name`,
/// and one does: its load limits then read a pair's two sides, and no
/// side of another plan.
fn named_by_pairs_alone(spec: &PolicySpec, name: &str) -> bool {
    let mut plans = spec.bindings.iter().filter_map(|binding| {
        let names = matches!(
            &binding.admission,
            Some(BindingAdmission::Named(named)) if named == name
        );
        names.then(|| binding.plan.unwrap_or_default())
    });
    plans.next() == Some(PlanName::PdPair) && plans.all(|plan| plan == PlanName::PdPair)
}

/// One admission's fields, in the order the policy spec page lists them.
/// The words of the hold are held to their ranges where the admission has
/// a load limit, and are refused where it has none. An admission that is on
/// states a load limit, a rate limit or both.
fn check_admission(
    admission: &Admission,
    spec: &PolicySpec,
    signals: &[SignalColumn],
    at: &At,
    sizing: Sizing,
) -> Result<(), SpecError> {
    check_bounds(&admission.priority, &at.sub("priority"))?;
    let load_limits = admission.load_limits.len();
    if load_limits > MAX_ADMISSION_LOAD_LIMITS {
        let written = format!("{load_limits} load limits");
        return Err(at.bad("load_limits", written, "a list of at most 4 load limits"));
    }
    if load_limits == 0 {
        check_no_hold(admission, at)?;
    } else {
        check_hold(admission, spec, signals, at, sizing)?;
    }
    if !(admission.share > 0.0 && admission.share <= 1.0) {
        return Err(at.bad("share", admission.share, "a number above 0, at most 1"));
    }
    check_limits(&admission.rate_limits, at)?;
    if admission.enabled && load_limits == 0 && admission.rate_limits.is_empty() {
        return Err(SpecError::BadField {
            path: at.0.clone(),
            value: "on, with no load limit and no rate limit".to_owned(),
            reason: "an admission that states a load limit, a rate limit or both",
        });
    }
    Ok(())
}

/// The words of the hold in an admission with no load limit: each is refused
/// where it is written, or where it is not at its default. Such an
/// admission holds no request, so a word of the hold would say nothing.
fn check_no_hold(admission: &Admission, at: &At) -> Result<(), SpecError> {
    if admission.mode == AdmissionMode::Enforce {
        return Err(at.bad("mode", "enforce", HOLD_DEFAULT_WITH_NO_LOAD_LIMIT));
    }
    if admission.priority != Admission::default_bands() {
        let bands = written(&admission.priority);
        return Err(at.bad("priority", bands, HOLD_DEFAULT_WITH_NO_LOAD_LIMIT));
    }
    if let Some(ms) = admission.queue_timeout_ms {
        return Err(at.bad("queue_timeout_ms", ms, HOLD_WORD_WITH_NO_LOAD_LIMIT));
    }
    if let Some(held) = admission.queue_size {
        return Err(at.bad("queue_size", held, HOLD_WORD_WITH_NO_LOAD_LIMIT));
    }
    if let Some(range) = &admission.retry_after_s {
        return Err(at.bad(
            "retry_after_s",
            written(range),
            HOLD_WORD_WITH_NO_LOAD_LIMIT,
        ));
    }
    if !admission.bands.is_empty() {
        let listed = entries(admission.bands.len());
        return Err(at.bad("bands", listed, HOLD_WORD_WITH_NO_LOAD_LIMIT));
    }
    Ok(())
}

/// A count of the entries of `bands`, for a refusal's words.
fn entries(count: usize) -> String {
    if count == 1 {
        "1 entry".to_owned()
    } else {
        format!("{count} entries")
    }
}

/// A range as a document writes it, for a refusal's words.
fn written<T: fmt::Display>(range: &Bounds<T>) -> String {
    match (&range.min, &range.max) {
        (Some(min), Some(max)) => format!("{{ min: {min}, max: {max} }}"),
        (Some(min), None) => format!("{{ min: {min} }}"),
        (None, Some(max)) => format!("{{ max: {max} }}"),
        (None, None) => "{}".to_owned(),
    }
}

/// An admission's limits under `at`: four at the most, each with an amount,
/// and each amount a whole number from 1.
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
    }
    Ok(())
}

/// The words of the hold in an admission with a load limit: its load
/// limits, of which one counts the engine's own sends, then the longest
/// wait, the cap, the retry range and the entries of `bands`.
fn check_hold(
    admission: &Admission,
    spec: &PolicySpec,
    signals: &[SignalColumn],
    at: &At,
    sizing: Sizing,
) -> Result<(), SpecError> {
    let mut counts_sends = false;
    for (index, load_limit) in admission.load_limits.iter().enumerate() {
        let at = At::new(format!("{}.load_limits[{index}]", at.0));
        counts_sends |= check_load_limit(load_limit, spec, signals, &at, sizing)?;
    }
    // A report states a send late. A load limit that counts the engine's own
    // sends holds the room a send takes until a report states it.
    if !counts_sends {
        return Err(at.bad(
            "load_limits",
            "no `sent.` term",
            "a list with a load limit that names a `sent.` term: a load limit counts the engine's own sends",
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
    check_bands(admission, at)
}

/// The entries of an admission's `bands`, under `at`: four at the most,
/// each a range of bands inside the admission's own, with no band in two
/// of them, each of an entry's words in its range, and an order that the
/// entry may state ([`refused_order`]). An entry that states `priority`
/// alone reads the admission's two and reserves nothing. The entries'
/// reserves sum under 1, and an entry reserves only where a held band lies
/// under it. The admission's own range and its cap passed their checks
/// ahead of this.
fn check_bands(admission: &Admission, at: &At) -> Result<(), SpecError> {
    let listed = admission.bands.len();
    if listed > MAX_ADMISSION_BANDS {
        let reason = "a list of at most 4 entries";
        return Err(at.bad("bands", entries(listed), reason));
    }
    let ends = |range: &Bounds<i32>| {
        let least = range.min.unwrap_or(i32::MIN);
        (least, range.max.unwrap_or(i32::MAX))
    };
    let held = ends(&admission.priority);
    let cap = admission.queue_size.unwrap_or(u16::MAX);
    for (index, entry) in admission.bands.iter().enumerate() {
        let at = At::new(format!("{}.bands[{index}]", at.0));
        check_bounds(&entry.priority, &at.sub("priority"))?;
        let (least, most) = ends(&entry.priority);
        if least < held.0 || most > held.1 {
            let reason = "a range inside the admission's `priority`";
            return Err(at.bad("priority", written(&entry.priority), reason));
        }
        let earlier = admission.bands.iter().take(index);
        let mut earlier = earlier.map(|other| ends(&other.priority));
        if earlier.any(|(min, max)| least <= max && min <= most) {
            let reason = "a range that shares no band with an earlier entry";
            return Err(at.bad("priority", written(&entry.priority), reason));
        }
        if let Some(size) = entry.queue_size.filter(|size| *size == 0 || *size > cap) {
            let reason = "a whole number from 1 to the admission's `queue_size`";
            return Err(at.bad("queue_size", size, reason));
        }
        let waits = |ms: &u32| !(1..=MAX_ADMISSION_WAIT_MS).contains(ms);
        if let Some(ms) = entry.queue_timeout_ms.filter(waits) {
            return Err(at.bad("queue_timeout_ms", ms, "a whole number from 1 to 3599999"));
        }
        if !(0.0..1.0).contains(&entry.reserved_share) {
            let reason = "a number from 0 to under 1";
            return Err(at.bad("reserved_share", entry.reserved_share, reason));
        }
        // A reserve keeps room from the held bands under its entry: where
        // none lies under it, no request would read it.
        if entry.reserved_share > 0.0 && least == held.0 {
            let reason = "above 0 only where a held band lies under the entry";
            return Err(at.bad("reserved_share", entry.reserved_share, reason));
        }
        // A ticket ends at its longest wait: a threshold at or over the
        // wait of the entry's bands, its own or the admission's, is an age
        // that no ticket reaches.
        let wait = entry.queue_timeout_ms.or(admission.queue_timeout_ms);
        let never = |ms: &u32| *ms == 0 || wait.is_some_and(|wait| *ms >= wait);
        if let Some(ms) = entry.starvation_threshold_ms.filter(never) {
            let reason = "a whole number from 1 to under the longest wait of the entry's bands";
            return Err(at.bad("starvation_threshold_ms", ms, reason));
        }
        let ages = entry.starvation_threshold_ms.is_some();
        let refused = entry
            .queue_order
            .and_then(|order| refused_order(order, ages));
        if let Some((written, reason)) = refused {
            return Err(at.bad("queue_order", written, reason));
        }
    }
    // The lowest band keeps a part of every load limit: the reserves
    // together stay under the whole of it. They are summed as the hold sums
    // them, the highest entry first, so the part it keeps is above zero.
    let shares = admission.bands.iter();
    let mut shares: Vec<_> = shares
        .map(|entry| (ends(&entry.priority).0, entry.reserved_share))
        .collect();
    shares.sort_unstable_by_key(|&(least, _)| core::cmp::Reverse(least));
    let reserved: f64 = shares.iter().map(|&(_, share)| share).sum();
    if reserved >= 1.0 {
        let reason = "entries whose `reserved_share` sum under 1";
        return Err(at.bad("bands", reserved, reason));
    }
    Ok(())
}

/// Why an entry of `bands` may not state `order`, with the word as it is
/// written: `None` for an order the entry may state. Every order but
/// `fifo` lets a ticket pass an earlier one of its band, and only a starved
/// ticket ends that, so such an order needs the entry's threshold (`ages`).
/// An order that is listed and that no build has is refused in its own
/// words, whatever else the entry states.
const fn refused_order(order: QueueOrder, ages: bool) -> Option<(&'static str, &'static str)> {
    match order {
        QueueOrder::Fifo => None,
        QueueOrder::FirstFit if ages => None,
        QueueOrder::FirstFit => Some((
            "first-fit",
            "an order of an entry with no `starvation_threshold_ms`: state one, or write `fifo`",
        )),
        QueueOrder::BestFit => Some((
            "best-fit",
            "a built order: no build has `best-fit` yet, write `fifo` or `first-fit`",
        )),
        QueueOrder::SmallestFirst => Some((
            "smallest-first",
            "a built order: no build has `smallest-first` yet, write `fifo` or `first-fit`",
        )),
        QueueOrder::TenantFair => Some((
            "tenant-fair",
            "a built order: no build has `tenant-fair` yet, write `fifo` or `first-fit`",
        )),
    }
}

/// The range a refusal's retry hint is drawn from: both ends written, each
/// a second or more, the least at or under the most.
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

/// One load limit under `at`: its side, its sum, its capacity and its
/// two shares. The answer is whether the load limit counts the engine's own
/// sends: whether its sum names a `sent.` term.
///
/// A load limit reads the workers of a pool and nothing of one request, so
/// a name of a request's own value or of a candidate's is refused. A report
/// that grew stale closes the load limit's gate, so a load limit that reads
/// a load report needs the view's age limit, and one that reads a signal
/// needs that signal's.
fn check_load_limit(
    load_limit: &AdmissionLoadLimit,
    spec: &PolicySpec,
    signals: &[SignalColumn],
    at: &At,
    sizing: Sizing,
) -> Result<bool, SpecError> {
    if let Some(side) = &load_limit.pool {
        if !SIDES.contains(&side.as_str()) {
            let reason = "a side: single, prefill, decode or encode";
            return Err(at.bad("pool", side, reason));
        }
    }
    if load_limit.used.is_empty() {
        return Err(at.bad("used", "{}", "at least one field with its coefficient"));
    }
    let own = sizing.takes(load_limit.pool.as_deref().unwrap_or(SIDES[0]));
    let mut counts_sends = false;
    for (name, &coefficient) in &load_limit.used {
        if name.starts_with("request.") || name.starts_with("candidate.") {
            let reason =
                "a value of the pool's workers: a load limit reads none of a request or of a candidate";
            return Err(at.bad("used", name, reason));
        }
        // The load limit's own term is a `sent.` term that no stage's rule
        // takes, so the names' one resolver does not know it. A load limit of
        // the `single` side takes it where the host's engine sizes a request
        // by its estimate, and so does one of a pair's side where bindings of
        // the plan `pd-pair` alone name its admission and the host's requests
        // are not made of frames ([`Sizing`]). Any other load limit is refused
        // the name at the path and by the fault of a name the resolver does
        // not know, with a reason that says which load limit takes it.
        let term = if name != AdmissionLoadLimit::UNCACHED_TOKENS {
            Some(named_term(signals, at, "used", name)?)
        } else if own {
            None
        } else {
            return Err(at.bad("used", name, UNCACHED_ELSEWHERE));
        };
        let sends = match &term {
            None => true,
            Some(Named::Field(field)) => field.reads_sent(),
            Some(Named::Signal(_)) => false,
        };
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
            Some(Named::Field(field)) if field.reads_load() => needs_view_age(spec)?,
            Some(Named::Field(_)) | None => {}
            Some(Named::Signal(_)) => needs_signal_age(spec, name)?,
        }
        counts_sends |= sends;
    }
    capacity_of(&load_limit.capacity, signals, at)?;
    if let Capacity::Field(name) = &load_limit.capacity {
        needs_signal_age(spec, name)?;
    }
    if !(0.0..1.0).contains(&load_limit.headroom) {
        return Err(at.bad(
            "headroom",
            load_limit.headroom,
            "a number from 0 to under 1",
        ));
    }
    if !(load_limit.reopen > 0.0 && load_limit.reopen <= 1.0) {
        return Err(at.bad("reopen", load_limit.reopen, "a number above 0, at most 1"));
    }
    Ok(counts_sends)
}

/// A load limit that reads a load report needs the view's age limit of reports.
fn needs_view_age(spec: &PolicySpec) -> Result<(), SpecError> {
    if spec.view.max_report_age_ms.is_some() {
        return Ok(());
    }
    Err(SpecError::BadField {
        path: "view.max_report_age_ms".to_owned(),
        value: UNSET.to_owned(),
        reason:
            "an age limit: an admission's load limit reads a load report, and a stale one closes its gate",
    })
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

/// A binding's `admission` under `at`, the binding's own path. The block v1
/// reserved stays off. A name is an admission the document lists, and each
/// load limit of that admission reads a side of the binding's plan: a load
/// limit that names no pool reads the one side of `single`.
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
    let reason = "an admission whose every load limit reads a side of the binding's plan";
    for (index, load_limit) in admission.load_limits.iter().enumerate() {
        let side = match (&load_limit.pool, plan) {
            (Some(side), _) => side.as_str(),
            (None, PlanName::Single) => "single",
            (None, _) => {
                let written = format!("{name:?}, whose load_limits[{index}] names no pool");
                return Err(at.bad("admission", written, reason));
            }
        };
        if !plan.sides().contains(&side) {
            let written = format!("{name:?}, whose load_limits[{index}] reads the {side} pool");
            return Err(at.bad("admission", written, reason));
        }
    }
    Ok(())
}

/// The profile a binding names for `side`: its one profile, or the side's
/// own under `profiles`.
pub(super) fn profile_of<'a>(binding: &'a BindingSpec, side: &str) -> Option<&'a str> {
    let one = binding.profile.as_deref().filter(|_| side == "single");
    one.or_else(|| binding.profiles.get(side).map(String::as_str))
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

/// Holds the bindings that take requests of one model to state an
/// admission's three words alike ([`OfOneModel`]). Those of one plan name
/// one admission among them: each names it, or names none. The bindings of
/// one admission state the same `match.labels`, and their profiles of one
/// side keep one tally of sends. An admission with no load limit keeps no
/// order: a binding that names one counts as naming none here.
///
/// A word that differs is refused at the later binding's `admission`, with
/// the place of the earlier one. `specs` and `bindings` are the document's
/// bindings and the built ones, place for place, `asked` what each asks of
/// a request, `held` the mask of labels each holds its workers to, and
/// `profiles` the document's.
///
/// The labels are read by that mask, as the engine keeps them: two
/// bindings that list the same labels in another order state the same.
///
/// Two bindings that name an admission are read against each other, and
/// whether they take requests of one model is asked of the two that state
/// a word apart alone.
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
        match &binding.admission {
            Some(BindingAdmission::Named(name)) if keeps_order(name) => {
                named.push((at, name.as_str()));
            }
            _ => {}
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
