//! Progress-based liveness beside the health check.
//!
//! The health checker needs `failure_threshold * check_interval` to exclude a
//! worker, tens of seconds with the defaults. The transport often knows
//! sooner: a worker that dies or restarts resets its connection and fails its
//! KV event stream, its load poll and its in-flight streams at once; one that
//! falls silent fails them at the keepalive timeout or the poll deadline.
//! This module turns those failures into a routing veto and clears it on the
//! first successful contact.
//!
//! [`on_request_transport_failure`] takes a worker out for a fixed time. Two vetoes end by a rule.
//! Routing reads all three through [`Worker::stall_reason`] (the second veto reached by two rules):
//!
//! - **unreachable**: a connection failure (load poll, KV event stream) while
//!   nothing has been heard from the worker for the stall threshold. A contact on the connection
//!   that failed clears it. Health probes count as contact when they pass; a failed probe is left
//!   to the health state machine, because probe timeouts on a slow but streaming worker are not
//!   unreachability.
//! - **wedged**: the worker still answers polls but has produced no token or
//!   completion for the wedge bound while it holds in-flight requests and
//!   its waiting queue grows. Progress clears it; so does an empty pile (the
//!   sweep lifts the veto once nothing is in flight, and a stuck engine
//!   re-arms it within the bound on the next requests: steering, never a
//!   refusal); and a transport failure followed by silence turns it into an
//!   unreachable veto, which contact clears, so a wedged worker whose
//!   connection the keepalive tears down is not left waiting for progress
//!   from streams that no longer exist. A paused engine that keeps
//!   answering health looks exactly like this. The servicer's pushed load
//!   record carries the engine's own silence as well
//!   (`EngineLoad.engine_silence_ms`: how long the engine has produced
//!   nothing while the servicer holds requests on it that the engine
//!   reports every step; a generation the engine reports at intervals, one
//!   that does not stream or one streamed every so many tokens, is quiet
//!   while healthy and counts none); past the bound that
//!   is the same veto without a pile, so a frozen engine with one request on
//!   it, or with requests from another gateway, leaves routing within the
//!   bound instead of once a pile forms. The bound is the threshold or, if
//!   longer, the allowance for the prefill the servicer reports in hand
//!   (`prefill_pending_tokens`: the prompt tokens of every client's requests
//!   the engine has produced nothing for yet, so a gateway with nothing of
//!   its own on the worker allows for the same prefill): twice that prefill
//!   at the prefill rate this gateway has measured on the worker (twice,
//!   the rate being an estimate), under the wedge bound's cap. Which rate,
//!   and whether a verdict comes without the figure, depends on the wire.
//!   A wire that carries token batches only is silent through a whole
//!   prefill, so it is judged only once the worker has shown a rate (the
//!   cold prior behind the bound is a guess, not evidence against an engine
//!   that prefills slower than it) and only with the figure. An engine
//!   whose wire reports every scheduler step (`engine_reports_steps`: it
//!   has shown a stats-only step batch, or its launcher told the servicer
//!   that its statistics are on) is silent for one step at most while it
//!   serves, and the step that starts a long multimodal prompt is long (an
//!   encoder runs inside it over a clip's frames, with nothing on the wire
//!   until it ends; a kernel the engine builds for a new shape within a
//!   length it has run is silent in the same way), so its silence is judged
//!   against the allowance too, from the cold prior until the worker shows
//!   a rate (one step rides on the guess, and the bare threshold is what
//!   judged it before), and against the bare threshold while the servicer
//!   reports nothing pending (an engine frozen in decode) or no figure at
//!   all (an older servicer). Like the grace, the allowance arms no veto
//!   and lifts none: a vetoed worker is judged at the bare threshold on
//!   either wire until its engine produces, however long a prompt reaches
//!   it meanwhile. The figure is a sum over every request pending
//!   at the engine, so a frozen engine with a deep queue of short prompts
//!   is caught at twice that queue's prefill time rather than the
//!   threshold: the bound the gateway's own pile rule already applies to
//!   its in-flight prompts; the record carries no per-request figure to be
//!   sharper with. That veto ends with
//!   progress, a record showing output resumed without a local silent pile, or
//!   stream/backend retirement (polls preserve it while a stream retries). The requests counted are the
//!   tracked ones, streaming generations to the worker over gRPC, whose
//!   responses the gateway sees one by one ([`WorkerRuntime::tracked_load`]): an
//!   HTTP worker, a PD side or a non-streaming generation gives no signal
//!   between dispatch and completion, so it never forms a pile and is never
//!   judged by one; a non-streaming generation's one answer is progress all
//!   the same, and its prompt counts in the prefill backlog (but times no
//!   prefill: the gateway never sees its first token). The clock starts at
//!   the first dispatch of a run of
//!   tracked requests, never at registration, and the bound is the
//!   configured threshold or, if longer, the time the engine may still need
//!   to prefill what is in flight ([`WorkerRuntime::prefill_backlog`]): a batch that
//!   is all in prefill streams nothing and is not wedged. The bound is the
//!   cap outright (`COLD_SHAPE_GRACE`) while the worker is on a prompt
//!   longer than any it has answered, once it has answered one
//!   ([`WorkerRuntime::prefill_cold_shape`]): an engine meeting a shape it has not
//!   run may build a kernel for it first, a minute of silence on the engines
//!   we know, with nothing on any wire to tell it from a freeze (the
//!   servicer's record flows through both, its health answers through
//!   both), and the gateway's own books are the one evidence there is. The
//!   grace arms no veto and lifts none: a worker vetoed before the longer
//!   prompt reached it is judged as before until it produces; a real wedge
//!   met on such a prompt is caught at the cap instead of the threshold,
//!   once per new longest prompt; a worker that has answered nothing is
//!   judged as before. A zero threshold
//!   turns the rule off. The same bound, read per request with twice the
//!   prefill time in it (the engine-reported rule's margin on an estimated
//!   rate), caps how long a disaggregated prefill side may stay silent
//!   ([`prefill_side_bound`]): a side is not part of any pile, so its
//!   request is what fails, over to another prefill worker when one is
//!   available. A side past its bound is
//!   given up on only while its worker has answered nothing within the
//!   bound ([`prefill_side_reprieve`]): a worker that keeps answering other
//!   sides is backed up (on the parallel dispatch shape a side's first
//!   response also waits for the decode side), not frozen, and its side
//!   waits on; on that shape a decode side's first output counts as an
//!   answer of its prefill worker's too (the decode engine produces it from
//!   the KV the worker handed off, and the prefill engine may answer only an
//!   engine step later: a prefill worker that polls the transfer's success
//!   answers after its next forward), for at most a
//!   bound past where its answers leave the side, and not for one that has
//!   never answered; a side in flight when the longest prompt yet lands behind
//!   it is given what is left of the cold-shape grace since its dispatch;
//!   and a worker whose current run of pending prompts has not answered
//!   yet (a burst after an idle spell, or before its first answer ever) has
//!   shown no silence before the run began, so its side waits until the
//!   run has gone unanswered for the time the backlog the worker held then
//!   takes, as the pile rule gives a worker its backlog.
//!
//! - **stale records** (an unreachable veto by another rule): a worker whose
//!   KV-event stream pushes load records is heard from every few seconds while
//!   reachable (sparse stamps ride event batches; omitted `load` is no new
//!   sample, not zero load, and heartbeats fill silence), so no contact for the
//!   stale threshold is a dead or one-way link that the transport has not
//!   reported yet: a one-way cut leaves the connection open until the
//!   keepalive verdict, tens of seconds later, and a failed poll deadline
//!   is deliberately not a transport failure. The veto is `unreachable`,
//!   cleared by the first contact like any other. Workers that never pushed
//!   a record (HTTP workers, older servicers, a stream still connecting)
//!   are not judged by their silence: a poll every ten seconds and a probe
//!   every minute is all that is expected of them. Nor is a worker whose
//!   load monitor stopped, until its stream's next record: the stop takes
//!   the mark of a stream that pushes off its workers, since a stopped
//!   monitor polls nothing and may be handed no record. Tokens are contact too,
//!   so a worker that still streams is never stale. A zero threshold turns
//!   the rule off.
//!
//! No veto touches the worker's health status: the health checker keeps
//! its own state machine, and the veto is simply gone once the worker talks.

use std::{
    sync::{atomic::Ordering, Arc, OnceLock},
    time::{Duration, Instant},
};

use tokio::runtime::Handle;
use tracing::{info, warn};

use crate::{
    identity::basic::{BasicWorker, StallReason, Worker, COLD_PREFILL_TOKENS_PER_SEC},
    metrics::writers::Metrics,
    runtime::{EngineActivity, WorkerRuntime},
    worker::WorkerStatus,
};

const DEFAULT_STALL: Duration = Duration::from_secs(2);
const DEFAULT_WEDGE: Duration = Duration::from_secs(3);
/// Three idle heartbeats of a servicer's stream, and past the ten-second load-poll interval, so a
/// stopped stream is never judged by its silence alone while the poll still answers.
const DEFAULT_STALE: Duration = Duration::from_secs(15);
const DEFAULT_UNREACHABLE_TRIAL: Duration = Duration::from_secs(30);
const TRIAL_CAUSE: &str = "unreachable trial";

pub(crate) const SWEEP_INTERVAL: Duration = Duration::from_millis(250);

/// Past [`DEFAULT_STALL`] and a sweep: by default, a dead worker is vetoed before this ends.
pub(crate) const COOLDOWN_MS: u64 = 2_500;

/// This many in flight with no token for the wedge threshold is a wedge even when nothing new
/// arrives; fewer could be a long prefill.
const WEDGE_PILE: usize = 4;

/// A leak in the prefill books must not blind the rule for good.
const WEDGE_BOUND_CAP: Duration = Duration::from_secs(120);

/// An engine meeting a shape it has not run may build a kernel first, a minute of silence with
/// nothing on the wire to tell it from a freeze.
const COLD_SHAPE_GRACE: Duration = WEDGE_BOUND_CAP;

fn wedge_bound(state: Option<&WorkerRuntime>, wedge: Duration) -> Duration {
    wedge_bound_given(state, wedge, cold_shape_grace(state, 0))
}

fn wedge_bound_given(state: Option<&WorkerRuntime>, wedge: Duration, grace: Duration) -> Duration {
    #[cfg(test)]
    tests::fire_liveness_hook(tests::LivenessHook::AfterSilenceSample);
    bound_over(
        wedge,
        state
            .map_or(Duration::ZERO, WorkerRuntime::prefill_backlog)
            .max(grace),
    )
}

fn cold_shape_grace(state: Option<&WorkerRuntime>, extra: u64) -> Duration {
    if state.is_some_and(|state| state.prefill_cold_shape(extra)) {
        COLD_SHAPE_GRACE
    } else {
        Duration::ZERO
    }
}

fn bound_over(wedge: Duration, eta: Duration) -> Duration {
    wedge.max(eta).min(wedge.max(WEDGE_BOUND_CAP))
}

/// Twice the ETA because the rate is an estimate and the answer can come an engine step after the
/// prefill. `None` when the rule is off (a zero threshold).
pub fn prefill_side_bound(worker: &Arc<dyn Worker>, prompt_tokens: u64) -> Option<Duration> {
    let (_, wedge, _) = thresholds();
    prefill_side_bound_with(worker, prompt_tokens, wedge)
}

fn prefill_side_bound_with(
    worker: &Arc<dyn Worker>,
    prompt_tokens: u64,
    wedge: Duration,
) -> Option<Duration> {
    side_bound_with(worker, prompt_tokens, wedge, 2)
}

/// [`prefill_side_bound_behind_encoders`] with no per-encoder list.
pub fn prefill_side_bound_behind_encode(
    worker: &Arc<dyn Worker>,
    prompt_tokens: u64,
) -> Option<Duration> {
    prefill_side_bound_behind_encoders(worker, std::iter::empty(), prompt_tokens)
}

/// [`prefill_side_bound`] behind encode workers: waits on encoder forward and transfer before
/// prefill, keeping cold-shape grace across plain answers until prefill and every assigned encoder
/// answer an encoded prefill. Before prefill answers anything, grace deducts the max of plain and
/// encoded unanswered time; after plain answers, prefill and each encoder spend once independently
/// on their own engine-generation clock so a dead encoder cannot burn a cold peer's grace.
pub fn prefill_side_bound_behind_encoders<'a>(
    worker: &Arc<dyn Worker>,
    encoders: impl IntoIterator<Item = &'a Arc<dyn Worker>>,
    prompt_tokens: u64,
) -> Option<Duration> {
    let (_, wedge, _) = thresholds();
    prefill_side_bound_behind_encoders_with(worker, encoders, prompt_tokens, wedge)
}

/// Ordinary prefill reprieve window for [`prefill_side_reprieve_within`]: `wedge.max(2 * eta)`
/// capped at the wedge bound cap without cold-start grace, so a side behind encode workers does
/// not let unrelated plain answers renew its initial behind-encode grace.
pub fn prefill_side_reprieve_bound(
    worker: &Arc<dyn Worker>,
    prompt_tokens: u64,
) -> Option<Duration> {
    let (_, wedge, _) = thresholds();
    prefill_side_reprieve_bound_with(worker, prompt_tokens, wedge)
}

fn prefill_side_reprieve_bound_with(
    worker: &Arc<dyn Worker>,
    prompt_tokens: u64,
    wedge: Duration,
) -> Option<Duration> {
    let activity = worker.engine_activity();
    side_bound_given(activity.as_deref(), prompt_tokens, wedge, 2, Duration::ZERO)
}

fn remaining_encoded_cold_grace(activity: Option<&EngineActivity>) -> Duration {
    activity
        .and_then(EngineActivity::encoded_cold_start_unanswered_total)
        .map_or(Duration::ZERO, |spent| {
            COLD_SHAPE_GRACE.saturating_sub(spent)
        })
}

#[cfg(test)]
fn prefill_side_bound_behind_encode_with(
    worker: &Arc<dyn Worker>,
    prompt_tokens: u64,
    wedge: Duration,
) -> Option<Duration> {
    prefill_side_bound_behind_encoders_with(worker, std::iter::empty(), prompt_tokens, wedge)
}

fn prefill_side_bound_behind_encoders_with<'a>(
    worker: &Arc<dyn Worker>,
    encoders: impl IntoIterator<Item = &'a Arc<dyn Worker>>,
    prompt_tokens: u64,
    wedge: Duration,
) -> Option<Duration> {
    let activity = worker.engine_activity();
    let activity = activity.as_deref();
    let grace = match worker.prefill_answered_ago() {
        None => {
            // Cap by the prefill worker's own spend-once budget until it proves alive.
            let plain_spent =
                activity.map_or(Duration::ZERO, EngineActivity::prefill_unanswered_total);
            let encoded_spent = activity
                .and_then(EngineActivity::encoded_cold_start_unanswered_total)
                .unwrap_or(Duration::ZERO);
            COLD_SHAPE_GRACE.saturating_sub(plain_spent.max(encoded_spent))
        }
        Some(_) => {
            let prefill_grace = remaining_encoded_cold_grace(activity);
            let encoder_grace = encoders
                .into_iter()
                .map(|encoder| remaining_encoded_cold_grace(encoder.engine_activity().as_deref()))
                .max()
                .unwrap_or(Duration::ZERO);
            prefill_grace
                .max(encoder_grace)
                .max(cold_shape_grace_on(activity, prompt_tokens))
        }
    };
    side_bound_given(activity, prompt_tokens, wedge, 2, grace)
}

fn cold_shape_grace_on(activity: Option<&EngineActivity>, extra: u64) -> Duration {
    if activity.is_some_and(|activity| activity.prefill_cold_shape(extra)) {
        COLD_SHAPE_GRACE
    } else {
        Duration::ZERO
    }
}

fn side_bound_with(
    worker: &Arc<dyn Worker>,
    prompt_tokens: u64,
    wedge: Duration,
    times: u32,
) -> Option<Duration> {
    let activity = worker.engine_activity();
    let activity = activity.as_deref();
    side_bound_given(
        activity,
        prompt_tokens,
        wedge,
        times,
        cold_shape_grace_on(activity, prompt_tokens),
    )
}

fn side_bound_given(
    activity: Option<&EngineActivity>,
    prompt_tokens: u64,
    wedge: Duration,
    times: u32,
    grace: Duration,
) -> Option<Duration> {
    (!wedge.is_zero()).then(|| {
        let eta = activity
            .map_or(Duration::ZERO, |activity| {
                activity.prefill_eta(prompt_tokens)
            })
            .saturating_mul(times);
        bound_over(wedge, eta.max(grace))
    })
}

/// `prefills` is the worker whose prefill stands before the side's first token: the prefill worker
/// when the side was handed its KV, the decode worker when it recomputes the prompt.
pub fn decode_side_bound(prefills: &Arc<dyn Worker>, prompt_tokens: u64) -> Option<Duration> {
    let (_, wedge, _) = thresholds();
    decode_side_bound_with(prefills, prompt_tokens, wedge)
}

fn decode_side_bound_with(
    prefills: &Arc<dyn Worker>,
    prompt_tokens: u64,
    wedge: Duration,
) -> Option<Duration> {
    side_bound_with(prefills, prompt_tokens, wedge, 1)
}

/// Where a prefill side past its own bound stands (see [`prefill_side_reprieve`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SideReprieve {
    WithinBound(Duration),
    FirstAnswerDue(Duration),
    /// `silent` is `None` when the worker never answered.
    Silent {
        silent: Option<Duration>,
        window: Duration,
    },
}

impl SideReprieve {
    /// Whether the side is no longer within its bound: every case but `WithinBound`.
    pub fn past_bound(self) -> bool {
        !matches!(self, Self::WithinBound(_))
    }
}

/// `backlog` is read once, the first time the side is given up on, so prompts that go on arriving
/// at a frozen worker do not extend the wait.
pub fn prefill_side_reprieve(
    worker: &Arc<dyn Worker>,
    bound: Duration,
    dispatched_ago: Duration,
    backlog: &OnceLock<Duration>,
) -> SideReprieve {
    prefill_side_reprieve_within(worker, bound, bound, dispatched_ago, backlog)
}

/// [`prefill_side_reprieve`] separating a side's initial deadline (`initial_bound`) from the
/// ordinary reprieve window (`reprieve_bound`) so decode handoffs near `initial_bound` remain
/// eligible while extensions stay bounded by `reprieve_bound`.
pub fn prefill_side_reprieve_within(
    worker: &Arc<dyn Worker>,
    initial_bound: Duration,
    reprieve_bound: Duration,
    dispatched_ago: Duration,
    backlog: &OnceLock<Duration>,
) -> SideReprieve {
    let activity = worker.engine_activity();
    let activity = activity.as_deref();
    side_reprieve(
        cold_shape_grace_on(activity, 0),
        answered_or_handed_off(
            worker.prefill_answered_ago(),
            worker.prefill_handed_off_ago(),
            initial_bound,
            reprieve_bound,
            dispatched_ago,
        ),
        activity.and_then(EngineActivity::prefill_unanswered_run),
        reprieve_bound,
        || *backlog.get_or_init(|| backlog_bound_on(activity)),
        dispatched_ago,
    )
}

/// `answered` is `None` when the worker never answered, whatever was handed off.
fn answered_or_handed_off(
    answered: Option<Duration>,
    handed_off: Option<Duration>,
    initial_bound: Duration,
    reprieve_bound: Duration,
    dispatched_ago: Duration,
) -> Option<Duration> {
    let answered = answered?;
    // How far the side is past the later of its deadlines: the initial bound after its dispatch,
    // or one reprieve window after the worker's last answer.
    let past = answered
        .saturating_sub(reprieve_bound)
        .min(dispatched_ago.saturating_sub(initial_bound));
    Some(match handed_off {
        Some(handed_off)
            if handed_off < answered && handed_off < reprieve_bound && past < reprieve_bound =>
        {
            handed_off.max(past)
        }
        _ => answered,
    })
}

fn backlog_bound_on(activity: Option<&EngineActivity>) -> Duration {
    activity
        .map_or(Duration::ZERO, EngineActivity::prefill_backlog)
        .min(WEDGE_BOUND_CAP)
}

/// `answered_ago` `None`: never answered; `unanswered_run` `None`: nothing pending, or the run has
/// answered; `backlog` is read only once the rule of the bound gives up on the side.
fn side_reprieve(
    grace: Duration,
    answered_ago: Option<Duration>,
    unanswered_run: Option<Duration>,
    bound: Duration,
    backlog: impl FnOnce() -> Duration,
    dispatched_ago: Duration,
) -> SideReprieve {
    if grace > bound {
        if let Some(left) = grace
            .checked_sub(dispatched_ago)
            .filter(|left| !left.is_zero())
        {
            return SideReprieve::WithinBound(left.min(bound));
        }
    }
    if let Some(left) = reprieve(answered_ago, bound) {
        return SideReprieve::WithinBound(left);
    }
    let Some(silent) = unanswered_run else {
        return SideReprieve::Silent {
            silent: answered_ago,
            window: bound,
        };
    };
    let window = bound.max(backlog());
    match reprieve(Some(silent), window) {
        Some(left) => SideReprieve::FirstAnswerDue(left.min(bound)),
        None => SideReprieve::Silent {
            silent: Some(silent),
            window,
        },
    }
}

/// `silent` is `None` when the worker never answered; returns `None` once the bound has all passed.
fn reprieve(silent: Option<Duration>, bound: Duration) -> Option<Duration> {
    bound.checked_sub(silent?).filter(|left| !left.is_zero())
}

static THRESHOLDS: OnceLock<(Duration, Duration, Duration)> = OnceLock::new();
static WARMUP: OnceLock<Warmup> = OnceLock::new();
static EPOCH: OnceLock<Instant> = OnceLock::new();

/// `share == 0` disables; `thin_ratio == 0` keeps the age rule alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Warmup {
    pub secs: Duration,
    pub share: f32,
    pub blocks: usize,
    pub thin_ratio: f32,
    /// 0 disables.
    pub divert_every: u64,
}

impl Warmup {
    /// `growth` is `None` when the index has never seen the worker; the baseline restarts when the
    /// count drops.
    pub fn applies(
        &self,
        age: Duration,
        growth: Option<usize>,
        indexed: usize,
        fleet_level: usize,
    ) -> bool {
        self.share > 0.0
            && (self.is_thin(indexed, fleet_level)
                || (age < self.secs && growth.is_none_or(|blocks| blocks < self.blocks)))
    }

    /// Whether an index of `indexed` blocks is empty or below `thin_ratio` of `fleet_level`, once
    /// `fleet_level` reaches `blocks`; never when `thin_ratio` is zero.
    pub fn is_thin(&self, indexed: usize, fleet_level: usize) -> bool {
        self.thin_ratio > 0.0
            && fleet_level >= self.blocks
            && (indexed == 0 || (indexed as f64) < fleet_level as f64 * f64::from(self.thin_ratio))
    }

    /// One miss in every `period` goes to a warming worker; `u64::MAX` when `share` is not above 0.
    pub fn period(&self) -> u64 {
        if self.share <= 0.0 {
            return u64::MAX;
        }
        ((1.0 / f64::from(self.share)).round() as u64).max(1)
    }
}

const DEFAULT_WARMUP: Warmup = Warmup {
    secs: Duration::from_secs(60),
    share: 0.25,
    blocks: 1024,
    thin_ratio: 0.5,
    divert_every: 8,
};

pub(crate) fn configure_warmup(warmup: Warmup) {
    let _ = WARMUP.set(warmup);
}

pub fn warmup() -> Warmup {
    WARMUP.get().copied().unwrap_or(DEFAULT_WARMUP)
}

/// The first call wins.
pub(crate) fn configure(stall: Duration, wedge: Duration, stale: Duration) {
    let _ = THRESHOLDS.set((stall, wedge, stale));
}

/// Set this process's liveness budgets, the stall, wedge and stale thresholds and the warm-up
/// slice; the first call wins.
pub fn configure_from(budgets: Budgets) {
    configure(budgets.stall, budgets.wedge, budgets.stale);
    configure_warmup(Warmup {
        secs: budgets.warmup_secs,
        share: budgets.warmup_share,
        blocks: budgets.warmup_blocks,
        thin_ratio: budgets.warmup_thin_ratio,
        divert_every: budgets.warmup_divert_every,
    });
}

fn thresholds() -> (Duration, Duration, Duration) {
    THRESHOLDS
        .get()
        .copied()
        .unwrap_or((DEFAULT_STALL, DEFAULT_WEDGE, DEFAULT_STALE))
}

/// A set of liveness budgets: what a host hands `configure_from`, and what `budgets()` reports as
/// in force in this process (the first set configured, or the defaults).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Budgets {
    pub stall: Duration,
    pub wedge: Duration,
    pub stale: Duration,
    pub warmup_secs: Duration,
    pub warmup_share: f32,
    pub warmup_blocks: usize,
    pub warmup_thin_ratio: f32,
    pub warmup_divert_every: u64,
}

/// The liveness budgets in force in this process: the first set configured, or the defaults.
pub fn budgets() -> Budgets {
    let (stall, wedge, stale) = thresholds();
    let warmup = warmup();
    Budgets {
        stall,
        wedge,
        stale,
        warmup_secs: warmup.secs,
        warmup_share: warmup.share,
        warmup_blocks: warmup.blocks,
        warmup_thin_ratio: warmup.thin_ratio,
        warmup_divert_every: warmup.divert_every,
    }
}

/// Offset so instants captured before `EPOCH` keep exact millisecond differences.
const EPOCH_ORIGIN_MS: u64 = 3_600_000;

fn epoch_for(at: Instant, now: Instant) -> Instant {
    at.min(now)
}

fn ms_since(epoch: Instant, at: Instant) -> u64 {
    match at.checked_duration_since(epoch) {
        Some(after) => {
            EPOCH_ORIGIN_MS.saturating_add(u64::try_from(after.as_millis()).unwrap_or(u64::MAX))
        }
        None => {
            let before_ms = u64::try_from(
                epoch
                    .saturating_duration_since(at)
                    .as_nanos()
                    .div_ceil(1_000_000),
            )
            .unwrap_or(u64::MAX);
            EPOCH_ORIGIN_MS.saturating_sub(before_ms)
        }
    }
}

/// Monotonic millisecond timestamp on Tokio's clock (virtual when paused, system clock otherwise).
pub fn now_ms() -> u64 {
    ms_at(tokio::time::Instant::now().into_std())
}

/// `at` in milliseconds on Tokio's clock (virtual when paused, system clock otherwise), for a stamp
/// shared across notes; callers must stamp `at` via [`tokio::time::Instant`].
pub fn ms_at(at: Instant) -> u64 {
    ms_since(*EPOCH.get_or_init(|| epoch_for(at, Instant::now())), at)
}

/// A deadline or engine-side error means slow or wrong, not gone; this is not interchangeable with
/// `smg_grpc_client::is_transport_failure`, which reads the status's source chain.
pub fn is_connection_code(code: tonic::Code) -> bool {
    matches!(
        code,
        tonic::Code::Unavailable
            | tonic::Code::Unknown
            | tonic::Code::Cancelled
            | tonic::Code::Aborted
    )
}

fn stall_reason_of(worker: &Arc<dyn Worker>, state: Option<&WorkerRuntime>) -> Option<StallReason> {
    state.map_or_else(|| worker.stall_reason(), WorkerRuntime::liveness_veto)
}

fn is_superseded(worker: &Arc<dyn Worker>) -> bool {
    worker
        .as_any()
        .downcast_ref::<BasicWorker>()
        .is_some_and(|worker| worker.superseded.load(Ordering::Acquire))
}

/// Whether the registry has let go of `worker`. One whose replacement has another breaker config is
/// superseded ahead of that, while its stream still speaks for the engine of both.
fn is_retired(worker: &Arc<dyn Worker>) -> bool {
    worker
        .as_any()
        .downcast_ref::<BasicWorker>()
        .is_some_and(|worker| worker.liveness_retired.load(Ordering::Acquire))
}

/// A reachable transport is not health: a draining engine answering 503 on `/health` still relays
/// KV batches and answers `GetLoads`, so only an outage demotion is signalled for promotion.
pub fn on_contact(worker: &Arc<dyn Worker>) {
    match worker.runtime_state() {
        Some(rt) => {
            let contact = (rt.contact_failure_seq(), now_ms());
            with_live_worker(&rt, worker, true, |target| {
                let live = || BasicWorker::slot_live(worker, &rt);
                on_primary_transport(target, &rt, Some(contact), live);
            });
        }
        None => clear_unreachable_on_contact(worker, None, || true),
    }
}

pub(crate) fn on_primary_transport(
    worker: &Arc<dyn Worker>,
    rt: &WorkerRuntime,
    contact: Option<(u64, u64)>,
    live: impl Fn() -> bool,
) {
    let Some((seq, ms)) = contact else {
        return on_contact_failed_on(worker, Some(rt), "primary transport", thresholds().0, live);
    };
    let ok = rt.note_contact_if_failure_seq(seq, ms, &live);
    let _ = ok.then(|| clear_unreachable_on_contact(worker, Some(rt), live));
}

fn signal_if_demoted(worker: &Arc<dyn Worker>, rev: Option<u64>) {
    if matches!(
        worker.status(),
        WorkerStatus::NotReady | WorkerStatus::Failed
    ) {
        match (worker.as_any().downcast_ref::<BasicWorker>(), rev) {
            (Some(b), Some(revision)) => b.signal_connected_at(revision),
            _ => worker.signal_connected(),
        }
    }
}

pub(crate) fn clear_deferred_wedged(w: &Arc<dyn Worker>, st: Option<&WorkerRuntime>, force: bool) {
    let ok = st.is_some_and(|s| s.take_deferred_wedged(thresholds().0, force));
    let _ = ok.then(|| set(w, st, None, "progress"));
}

fn clear_unreachable_on_contact(
    worker: &Arc<dyn Worker>,
    state: Option<&WorkerRuntime>,
    live: impl FnOnce() -> bool,
) {
    if !state.map_or_else(
        || worker.stall_reason() == Some(StallReason::Unreachable),
        |s| {
            s.unreachable_or_provisional()
                || s.has_deferred_wedged_clear()
                || s.needs_reconnect_signal()
        },
    ) {
        return;
    }
    #[cfg(test)]
    tests::fire_liveness_hook(tests::LivenessHook::ContactBeforeLivenessLock);
    let liveness = state.map(WorkerRuntime::liveness_lock);
    if state.is_some_and(|s| !is_of_same_engine(worker, s) || !live()) {
        return;
    }
    let fail = state.is_some_and(WorkerRuntime::contact_failure_active);
    let unreachable = stall_reason_of(worker, state) == Some(StallReason::Unreachable) && !fail;
    let rev = if unreachable {
        let rev = state.map(WorkerRuntime::revision);
        set(worker, state, None, "contact");
        if let Some((s, r)) = state.zip(rev) {
            let _ = s.mark_reconnect_signal(r);
        }
        rev
    } else {
        clear_deferred_wedged(worker, state, false);
        state
            .filter(|s| !fail && stall_reason_of(worker, Some(s)).is_none())
            .and_then(WorkerRuntime::take_reconnect_signal)
    };
    drop(liveness);
    if unreachable || rev.is_some() {
        signal_if_demoted(worker, rev);
    }
}

/// Record freshness from a sibling transport without clearing primary transport failures or vetoes.
pub fn on_sibling_contact(worker: &Arc<dyn Worker>) {
    if let Some(state) = worker.runtime_state() {
        with_live_worker(&state, worker, false, |_| {
            state.note_sibling_if_live(now_ms(), || BasicWorker::slot_live(worker, &state));
        });
    }
}

/// A record of the worker's came over a sibling's connection: it is fresh, and an `Unreachable`
/// veto ends unless a failure of its own transport holds it.
pub(crate) fn on_sibling_record(worker: &Arc<dyn Worker>) {
    if let Some(state) = worker.runtime_state() {
        with_live_worker(&state, worker, true, |target| {
            let live = || BasicWorker::slot_live(worker, &state);
            let ok = state.note_sibling_if_live(now_ms(), live);
            let _ = ok.then(|| clear_unreachable_on_contact(target, Some(&state), live));
        });
    }
}

std::thread_local! {
    static LOAD_REPORT_GEN: std::cell::Cell<(usize, u64)> = const { std::cell::Cell::new((0, 0)) };
}

struct LoadGuard<'a>(&'a Arc<dyn Worker>, Arc<WorkerRuntime>, u64, (usize, u64));

impl Drop for LoadGuard<'_> {
    fn drop(&mut self) {
        let _ = LOAD_REPORT_GEN.try_with(|s| s.set(self.3));
        if let m @ 1.. = self.1.leave_load_record(self.2) {
            with_live_worker(&self.1, self.0, true, |t| {
                let (s, _l, (stall, _, stale)) = (&self.1, self.1.liveness_lock(), thresholds());
                let live = is_of_same_engine(t, s) && BasicWorker::slot_live(self.0, s);
                clear_deferred_wedged(t, (live && m & 1 != 0).then_some(s), false);
                let stop = records_stopped(s.pushes_load_records(), s.latest_contact_age(), stale);
                let d = live && m & 2 != 0 && s.liveness_veto() == Some(StallReason::Wedged);
                let d = d && !s.silent_since_failure(stall) && !stop && s.defer_wedged(None, stall);
                let _ = d.then(|| set(t, Some(s), None, "drained"));
            });
        }
    }
}

pub(crate) fn on_load_contact(w: &Arc<dyn Worker>, primary: bool) -> Option<impl Drop + '_> {
    let Some(rt) = w.runtime_state() else {
        let _ = primary.then(|| clear_unreachable_on_contact(w, None, || true));
        return None;
    };
    let (mut guard, contact) = (None, primary.then(|| (rt.contact_failure_seq(), now_ms())));
    with_live_worker(&rt, w, true, |target| {
        let live = || BasicWorker::slot_live(w, &rt);
        if let Some((gen, slot)) = rt.enter_load_record(live) {
            let prev = LOAD_REPORT_GEN.with(|s| s.replace((Arc::as_ptr(&rt).addr(), gen)));
            let g = LoadGuard(w, Arc::clone(&rt), slot, prev);
            let sib = || rt.note_sibling_if_live(now_ms(), live);
            let ok = contact.map_or_else(sib, |(q, m)| rt.note_contact_if_failure_seq(q, m, live));
            let _ = ok.then(|| clear_unreachable_on_contact(target, Some(&rt), live));
            guard = (ok || live()).then_some(g);
        }
    });
    guard
}

/// The engine refused the sibling's stream that the worker's records come on: the sweep vetoes the
/// worker once it is silent, until the next record or contact.
pub(crate) fn on_sibling_refused(worker: &Arc<dyn Worker>) {
    if let Some(state) = worker.runtime_state() {
        with_live_worker(&state, worker, false, |_| state.note_stream_refused());
    }
}

/// Whether the worker has an unresolved primary transport failure or `Unreachable` veto.
pub(crate) fn needs_recovery(worker: &Arc<dyn Worker>) -> bool {
    stall_reason_of(worker, worker.runtime_state().as_deref()) == Some(StallReason::Unreachable)
        || worker
            .runtime_state()
            .is_some_and(|state| state.transport_failure_pending())
}

fn with_live_worker(
    runtime: &WorkerRuntime,
    worker: &Arc<dyn Worker>,
    need_target: bool,
    f: impl FnOnce(&Arc<dyn Worker>),
) -> bool {
    match worker.as_any().downcast_ref::<BasicWorker>() {
        Some(basic) => basic.with_liveness_target(runtime, worker, need_target, true, f),
        None => {
            f(worker);
            true
        }
    }
}

/// Asked under `liveness_lock`, which a replacement by another engine holds as it takes over the
/// runtime: past that, `worker` says nothing of the veto on it.
fn is_of_same_engine(worker: &Arc<dyn Worker>, runtime: &WorkerRuntime) -> bool {
    let activity = worker.engine_activity();
    activity.is_none_or(|own| Arc::ptr_eq(&own, &runtime.engine_activity()))
}

/// Confirm primary-transport contact for a decoded reply, honoring any active liveness guard.
pub fn on_decoded_contact(worker: &Arc<dyn Worker>) {
    on_contact(worker);
}

pub(crate) fn contact_failure_seq(worker: &Arc<dyn Worker>) -> Option<u64> {
    worker
        .runtime_state()
        .map(|state| state.contact_failure_seq())
}

/// A health probe passed: contact, and the end of an unreachable veto, but
/// no promotion. The health state machine promotes a pending worker on its
/// first passing probe and a demoted worker on its success threshold (reads a
/// probe timeout apart, or an interval if that is shorter, once one passes); a
/// probe that short-circuited it would make one passing probe out of a
/// flapping engine's run a return to service.
#[cfg(test)]
pub(crate) fn on_probe_passed(worker: &Arc<dyn Worker>) {
    on_probe_passed_if_seq(worker, None);
}

pub(crate) fn on_probe_passed_if_seq(worker: &Arc<dyn Worker>, expected: Option<(u64, u64)>) {
    let state = worker.runtime_state();
    let state = state.as_deref();
    let live = |s| BasicWorker::slot_live(worker, s);
    if let Some(state) = state {
        let recorded = match expected {
            Some((seq, ms)) => state.note_contact_if_failure_seq(seq, ms, || live(state)),
            None => {
                state.note_contact();
                true
            }
        };
        if !recorded {
            return;
        }
    }
    if state.map_or_else(
        || worker.stall_reason() == Some(StallReason::Unreachable),
        |s| s.unreachable_or_provisional() || s.has_deferred_wedged_clear(),
    ) {
        #[cfg(test)]
        tests::fire_liveness_hook(tests::LivenessHook::ProbeBeforeLivenessLock);
        let _liveness = state.map(WorkerRuntime::liveness_lock);
        if state.is_some_and(|s| !is_of_same_engine(worker, s) || !live(s)) {
            return;
        }
        if stall_reason_of(worker, state) != Some(StallReason::Unreachable)
            || state.is_some_and(WorkerRuntime::contact_failure_active)
        {
            clear_deferred_wedged(worker, state, false);
            return;
        }
        set(worker, state, None, "probe");
    }
}

/// Once nothing is heard for the stall threshold, a wedged veto becomes `Unreachable` here: the
/// failure took the connection its pile was on, so only a contact can say the worker is back.
pub fn on_contact_failed(worker: &Arc<dyn Worker>, what: &'static str) {
    on_contact_failed_with(worker, what, thresholds().0);
}

fn on_contact_failed_with(worker: &Arc<dyn Worker>, what: &'static str, stall: Duration) {
    match worker.runtime_state() {
        Some(rt) => {
            with_live_worker(&rt, worker, true, |target| {
                let live = || BasicWorker::slot_live(worker, &rt);
                on_contact_failed_on(target, Some(&rt), what, stall, live);
            });
        }
        None => on_contact_failed_on(worker, None, what, stall, || true),
    }
}

fn on_contact_failed_on(
    worker: &Arc<dyn Worker>,
    state: Option<&WorkerRuntime>,
    what: &'static str,
    stall: Duration,
    still_live: impl Fn() -> bool,
) {
    if let Some(state) = state {
        #[cfg(test)]
        tests::fire_liveness_hook(tests::LivenessHook::FailureBeforeQueue);
        let Some(observed) = state.queue_contact_failure_if_live(&still_live) else {
            return;
        };
        #[cfg(test)]
        tests::fire_liveness_hook(tests::LivenessHook::FailureBeforeLivenessLock);
        let _liveness = state.liveness_lock();
        if !still_live() {
            state.cancel_queued_contact_failure(observed);
            let ok = is_of_same_engine(worker, state) && state.has_deferred_wedged_clear();
            let clear = |t: &Arc<dyn Worker>| clear_deferred_wedged(t, Some(state), false);
            let b = worker.as_any().downcast_ref::<BasicWorker>().filter(|_| ok);
            let _ = b.map(|b| b.with_liveness_target(state, worker, true, false, clear));
            return;
        }
        if let Some(prev) = state.note_contact_failure(stall, observed) {
            let u = Some(StallReason::Unreachable);
            finish_stall(worker, Some(state), (prev, u), what, true);
        } else {
            clear_deferred_wedged(worker, Some(state), false);
        }
        return;
    }
    if worker.stall_reason() == Some(StallReason::Unreachable) {
        return;
    }
    if stalled(Duration::ZERO, stall) {
        set(worker, None, Some(StallReason::Unreachable), what);
    }
}

/// Takes `worker` out of routing after a request failed with its transport, whatever was last heard
/// from it. A timer brings it back 2.5 seconds later, with its breaker and its stall veto as they
/// were; without a Tokio runtime to run one, the worker stays in. Call it while the request still
/// counts on the worker, or a request that waits for that place is sent to a dead one.
pub fn on_request_transport_failure(worker: &Arc<dyn Worker>, cause: &'static str) {
    let (Some(basic), Some(rt), Ok(tokio)) = (
        worker.as_any().downcast_ref::<BasicWorker>(),
        worker.runtime_state(),
        Handle::try_current(),
    ) else {
        return;
    };
    let _defer = WorkerRuntime::defer_readiness_notifications();
    let mut timer = CooldownTimer(None);
    {
        let _liveness = rt.liveness_lock();
        basic.with_liveness_target(&rt, worker, true, true, |target| {
            let _in_flight = rt.begin_routing_mutation();
            if rt.extend_transport_cooldown() {
                timer.0 = Some((Arc::clone(worker), Arc::clone(&rt)));
                if let Some(basic) = target.as_any().downcast_ref::<BasicWorker>() {
                    basic.notify_stall_changed();
                }
            }
        });
    }
    if timer.0.is_some() {
        // Outside the lock: a runtime that is shut down drops the timer at once, which takes it.
        tokio.spawn(timer.run());
        warn!(
            worker_url = %worker.redacted_url(),
            cause,
            "Worker out of routing after a request failed with its transport"
        );
    }
}

/// The timer of a cooldown, empty once it has no more work. Dropped with its Tokio runtime, it ends
/// the cooldown early: nobody else would.
struct CooldownTimer(Option<(Arc<dyn Worker>, Arc<WorkerRuntime>)>);

impl CooldownTimer {
    async fn run(mut self) {
        while let Some(left) = self.end(false) {
            tokio::time::sleep(left).await;
        }
    }

    fn end(&mut self, cut: bool) -> Option<Duration> {
        let _defer = WorkerRuntime::defer_readiness_notifications();
        let (worker, rt) = self.0.take()?;
        let _liveness = rt.liveness_lock();
        let _in_flight = rt.begin_routing_mutation();
        if let Some(left) = rt.end_transport_cooldown(cut) {
            drop((_in_flight, _liveness));
            self.0 = Some((worker, rt));
            return Some(left);
        }
        if let Some(basic) = worker.as_any().downcast_ref::<BasicWorker>() {
            basic.with_liveness_target(&rt, &worker, true, false, |target| {
                if let Some(basic) = target.as_any().downcast_ref::<BasicWorker>() {
                    basic.notify_stall_changed();
                }
            });
        }
        None
    }
}

impl Drop for CooldownTimer {
    fn drop(&mut self) {
        self.end(true);
    }
}

pub(crate) fn sweep(worker: &Arc<dyn Worker>) {
    let (stall, wedge, stale) = thresholds();
    sweep_with(worker, stall, wedge, stale);
}

pub(crate) fn sweep_with(
    worker: &Arc<dyn Worker>,
    stall: Duration,
    wedge: Duration,
    stale: Duration,
) {
    sweep_trial(worker, (stall, wedge, stale), DEFAULT_UNREACHABLE_TRIAL);
}

fn sweep_trial(worker: &Arc<dyn Worker>, b: (Duration, Duration, Duration), trial: Duration) {
    let (stall, wedge, stale) = b;
    let state = worker.runtime_state();
    let state = state.as_deref();
    let _liveness = state.map(WorkerRuntime::liveness_lock);
    let load = state.map_or(0, WorkerRuntime::tracked_load);
    let previous_load = state.map_or(0, |state| state.swap_load_sample(load));
    let silent_after_failure = state.is_some_and(|state| state.silent_since_failure(stall));
    let records_stopped = records_stopped(
        state.is_some_and(WorkerRuntime::pushes_load_records),
        state.map_or(Duration::ZERO, WorkerRuntime::latest_contact_age),
        stale,
    );
    let gen = state.map(|s| s.load_report_seq.fetch_add(1, Ordering::SeqCst) + 1);
    let ref_ms = state.map(WorkerRuntime::progress_reference_ms);
    match stall_reason_of(worker, state) {
        Some(u @ StallReason::Unreachable) => {
            if let Some(s) = state.filter(|s| {
                worker.metadata().health_config.disable_health_check
                    && !records_stopped
                    && s.try_release_unreachable_trial(trial)
            }) {
                finish_stall(worker, Some(s), (Some(u), None), TRIAL_CAUSE, true);
            }
            return;
        }
        Some(StallReason::Wedged) => {
            if silent_after_failure {
                #[cfg(test)]
                tests::fire_liveness_hook(tests::LivenessHook::SweepSelectedUnreachable);
                set(
                    worker,
                    state,
                    Some(StallReason::Unreachable),
                    "silent since a transport failure",
                );
            } else if records_stopped {
                set(
                    worker,
                    state,
                    Some(StallReason::Unreachable),
                    "load records stopped",
                );
            } else if load == 0 && state.is_none_or(|s| s.defer_wedged(None, stall)) {
                set(worker, state, None, "drained");
            } else if let Some(s) = state.filter(|_| !wedge.is_zero()).filter(|_| {
                let a = ref_ms.map_or(Duration::ZERO, WorkerRuntime::age_of);
                let b = wedge_bound_given(state, wedge, Duration::ZERO);
                wedged_by_pile(load, previous_load, a, b)
            }) {
                s.commit_local_stall(gen, ref_ms);
            } else {
                clear_deferred_wedged(worker, state, false);
            }
            return;
        }
        None => {}
    }
    if silent_after_failure {
        set(
            worker,
            state,
            Some(StallReason::Unreachable),
            "silent since a transport failure",
        );
        return;
    }
    if records_stopped {
        set(
            worker,
            state,
            Some(StallReason::Unreachable),
            "load records stopped",
        );
        return;
    }
    if !wedge.is_zero()
        && wedged_by_pile(
            load,
            previous_load,
            ref_ms.map_or(Duration::ZERO, WorkerRuntime::age_of),
            wedge_bound(state, wedge),
        )
        && state.is_none_or(|s| s.commit_provisional_local_stall(gen, ref_ms))
    {
        set(
            worker,
            state,
            Some(StallReason::Wedged),
            "in-flight requests pile up without progress",
        );
    }
}

/// `now_ms` is on the gateway clock (`now_ms`'s), a stamp the caller read once for this note and
/// the others of the same message.
pub fn on_token_progress_at(worker: &Arc<dyn Worker>, now_ms: u64) {
    if let Some(rt) = worker.runtime_state() {
        return on_token_progress_on(&rt, worker, now_ms);
    }
    if let Some(activity) = worker.engine_activity() {
        activity.note_engine_progress_at(now_ms);
    }
    if worker.stall_reason().is_some() {
        set(worker, None, None, "progress");
    }
}

/// Note token progress on the `runtime` a stream captured from `worker` at its start, and clear a
/// stall veto through `worker` when one stands.
pub fn on_token_progress_on(runtime: &WorkerRuntime, worker: &Arc<dyn Worker>, now_ms: u64) {
    if let Some(activity) = worker.engine_activity() {
        activity.note_engine_progress_at(now_ms);
    }
    on_token_contact_on(runtime, worker, now_ms);
}

/// Record primary-transport contact and stall recovery for a stream whose own [`EngineActivity`]
/// was already stamped at `now_ms`.
pub fn on_token_contact_on(runtime: &WorkerRuntime, worker: &Arc<dyn Worker>, now_ms: u64) {
    let tok = Some((runtime.load_report_seq.load(Ordering::SeqCst), now_ms));
    let (seq, mut ok) = (runtime.contact_failure_seq(), false);
    if !with_live_worker(runtime, worker, false, |_| {
        ok = runtime.note_token_seq(seq, now_ms, || BasicWorker::slot_live(worker, runtime));
    }) {
        return;
    }
    if !runtime.has_stall_or_provisional() && !runtime.needs_reconnect_signal() {
        return;
    }
    with_live_worker(runtime, worker, true, |target| {
        #[cfg(test)]
        tests::fire_liveness_hook(tests::LivenessHook::TokenBeforeLivenessLock);
        let liveness = runtime.liveness_lock();
        if !is_of_same_engine(target, runtime) || !BasicWorker::slot_live(worker, runtime) {
            return;
        }
        let can = ok && !runtime.contact_failure_active();
        let mut rev = None;
        match runtime.liveness_veto() {
            Some(StallReason::Unreachable) if can => {
                let r = runtime.revision();
                set(target, Some(runtime), None, "contact");
                let _ = runtime.mark_reconnect_signal(r);
                rev = Some(r);
            }
            Some(StallReason::Wedged) if runtime.defer_wedged(tok, thresholds().0) => {
                set(target, Some(runtime), None, "progress");
            }
            Some(StallReason::Wedged | StallReason::Unreachable) | None => {}
        }
        if rev.is_none() && can && runtime.liveness_veto().is_none() {
            rev = runtime.take_reconnect_signal();
        }
        if rev.is_some() {
            drop(liveness);
            signal_if_demoted(target, rev);
        }
    });
}

pub(crate) fn retire_engine_stall(worker: &Arc<dyn Worker>, cause: &'static str) {
    retire_engine_stall_if(worker, None, false, cause);
}

pub(crate) fn retire_engine_stall_if(
    worker: &Arc<dyn Worker>,
    expected_seq: Option<u64>,
    clear_pushed: bool,
    cause: &'static str,
) -> bool {
    let Some(state) = worker.runtime_state() else {
        return expected_seq.is_none_or(|seq| seq == 0);
    };
    let _liveness = state.liveness_lock();
    if is_superseded(worker) {
        return false;
    }
    if expected_seq.is_some_and(|seq| state.load_record_seq() != seq) {
        return false;
    }
    if clear_pushed {
        state.forget_load_records();
    }
    if state.engine_stalled() {
        state.note_engine_stall(false);
        if state.liveness_veto() == Some(StallReason::Wedged) && state.tracked_load() == 0 {
            set(worker, Some(&state), None, cause);
        }
    }
    true
}

pub(crate) fn retire_stream_stalls(workers: &[Arc<dyn Worker>]) {
    for worker in workers {
        retire_engine_stall(worker, "load stream disabled");
    }
}

#[derive(Clone, Copy)]
enum Silence {
    Poll,
    Reported(Option<Duration>),
}

pub(crate) fn on_load_poll(worker: &Arc<dyn Worker>, state: Option<&WorkerRuntime>, waiting: i64) {
    let (_, wedge, _) = thresholds();
    on_load_report_on(worker, state, waiting, Silence::Poll, false, None, wedge);
}

/// From its first load record on, `worker` is judged by its stream's cadence. A record that comes
/// in behind the worker's replacement says nothing of the stream of the runtime's new owner.
pub(crate) fn on_load_record(worker: &Arc<dyn Worker>, state: &WorkerRuntime) {
    if state.pushes_load_records() {
        return;
    }
    let _liveness = state.liveness_lock();
    let activity = worker.engine_activity();
    let same_engine = activity.is_none_or(|own| Arc::ptr_eq(&own, &state.engine_activity()));
    if same_engine && !is_retired(worker) {
        state.note_load_record();
    }
}

pub(crate) fn on_load_report(
    worker: &Arc<dyn Worker>,
    state: Option<&WorkerRuntime>,
    waiting: i64,
    engine_silence: Option<Duration>,
    engine_reports_steps: bool,
    engine_prefill_pending: Option<u64>,
) {
    let (_, wedge, _) = thresholds();
    on_load_report_on(
        worker,
        state,
        waiting,
        Silence::Reported(engine_silence),
        engine_reports_steps,
        engine_prefill_pending,
        wedge,
    );
}

#[cfg(test)]
fn on_load_report_with(
    worker: &Arc<dyn Worker>,
    waiting: i64,
    engine_silence: Option<Duration>,
    engine_reports_steps: bool,
    engine_prefill_pending: Option<u64>,
    wedge: Duration,
) {
    let state = worker.runtime_state();
    on_load_report_on(
        worker,
        state.as_deref(),
        waiting,
        Silence::Reported(engine_silence),
        engine_reports_steps,
        engine_prefill_pending,
        wedge,
    );
}

fn on_load_report_on(
    worker: &Arc<dyn Worker>,
    state: Option<&WorkerRuntime>,
    waiting: i64,
    engine_silence: Silence,
    engine_reports_steps: bool,
    engine_prefill_pending: Option<u64>,
    wedge: Duration,
) {
    let _liveness = state.map(WorkerRuntime::liveness_lock);
    if is_superseded(worker) || state.is_some_and(|s| !BasicWorker::slot_live(worker, s)) {
        return;
    }
    let activity = worker.engine_activity();
    if let (Some(state), Some(activity)) = (state, activity.as_ref()) {
        if !Arc::ptr_eq(activity, &state.engine_activity()) {
            return;
        }
    }
    let g = LOAD_REPORT_GEN.with(std::cell::Cell::get);
    let q_gen = state.map(|s| s.load_report_seq.fetch_add(1, Ordering::SeqCst) + 1);
    let tracked_load = activity.as_deref().map_or(0, EngineActivity::tracked_load);
    let ref_ms = activity
        .as_deref()
        .map(EngineActivity::progress_reference_ms);
    let token_age = ref_ms.map_or(Duration::ZERO, WorkerRuntime::age_of);
    let previous = state.map_or(0, |state| state.swap_waiting_reqs(waiting));
    // The cold-shape grace arms no veto and lifts none: a worker vetoed before the longer prompt
    // reached it is judged as before until it produces.
    let veto = stall_reason_of(worker, state);
    let standing = veto.is_some();
    let grace = if standing {
        Duration::ZERO
    } else {
        cold_shape_grace(state, 0)
    };
    let bound = wedge_bound_given(state, wedge, grace);
    // Nor does the prefill allowance lift one: a long prompt reaching a vetoed worker stretches the
    // servicer's pending figure and must not read as the engine producing.
    let allowance = if standing {
        Some(wedge)
    } else {
        silence_allowance(state, wedge, engine_prefill_pending, engine_reports_steps)
    };
    let (pushed, engine_stalled) = match engine_silence {
        Silence::Reported(s) => (
            true,
            engine_stalled(s, engine_reports_steps, wedge, allowance, grace),
        ),
        Silence::Poll => (false, state.is_some_and(WorkerRuntime::engine_stalled)),
    };
    let q = !wedge.is_zero() && wedged_by_queue(tracked_load, waiting, previous, token_age, bound);
    if pushed {
        if let Some(state) = state {
            state.note_pushed_load_report();
            if veto != Some(StallReason::Unreachable) {
                let pg = (g.0 == std::ptr::from_ref(state).addr()).then_some(g.1);
                state.commit_engine_stall(engine_stalled, pg.or(q_gen).unwrap_or(0), true);
            }
        }
    }
    let eng = pushed && engine_stalled && state.is_none_or(WorkerRuntime::engine_stalled);
    let engine_stalled = engine_stalled || state.is_some_and(WorkerRuntime::engine_stalled);
    match veto {
        Some(StallReason::Wedged) => {
            if let Some(s) = state.filter(|_| q) {
                s.commit_local_stall(q_gen, ref_ms);
            }
            // A clock that restarted with this gateway's first dispatch is not progress while the
            // engine still reports silence.
            if !engine_stalled && token_age < wedge {
                set(worker, state, None, "progress");
            } else if pushed && !engine_stalled && (tracked_load == 0 || token_age < bound) {
                set(worker, state, None, "engine output resumed");
            }
        }
        Some(StallReason::Unreachable) => {}
        None => {
            if eng {
                if let Some(s) = state.filter(|_| q) {
                    let _ = s.commit_provisional_local_stall(q_gen, ref_ms);
                }
                set(
                    worker,
                    state,
                    Some(StallReason::Wedged),
                    "the engine reports no output for its in-flight requests",
                );
            } else if q && state.is_none_or(|s| s.commit_provisional_local_stall(q_gen, ref_ms)) {
                set(
                    worker,
                    state,
                    Some(StallReason::Wedged),
                    "no progress with a waiting queue",
                );
            }
        }
    }
}

/// A token-batch wire without an allowance gets no verdict: a whole prefill is silence there, and
/// nothing sizes it.
fn engine_stalled(
    silence: Option<Duration>,
    reports_steps: bool,
    wedge: Duration,
    allowance: Option<Duration>,
    grace: Duration,
) -> bool {
    let allowed = match allowance {
        Some(allowance) => allowance,
        None if reports_steps => wedge,
        None => return false,
    };
    !wedge.is_zero() && silence.is_some_and(|silence| silence >= allowed.max(grace))
}

/// Twice the prefill time, the rate being an estimate. `None` without the pending figure, or on a
/// token-batch wire while the worker has shown no rate.
fn silence_allowance(
    state: Option<&WorkerRuntime>,
    wedge: Duration,
    engine_prefill_pending: Option<u64>,
    reports_steps: bool,
) -> Option<Duration> {
    let pending = engine_prefill_pending?;
    let rate = match state.map_or(0, WorkerRuntime::prefill_rate_tps) {
        0 if reports_steps => COLD_PREFILL_TOKENS_PER_SEC,
        0 => return None,
        rate => rate,
    };
    let prefill = Duration::from_millis(pending.saturating_mul(2_000) / rate);
    Some(wedge.max(prefill).min(wedge.max(WEDGE_BOUND_CAP)))
}

fn stalled(contact_age: Duration, stall: Duration) -> bool {
    contact_age >= stall
}

fn records_stopped(pushes_load_records: bool, contact_age: Duration, stale: Duration) -> bool {
    pushes_load_records && !stale.is_zero() && contact_age >= stale
}

fn wedged_by_queue(
    in_flight: usize,
    waiting: i64,
    previous: i64,
    token_age: Duration,
    wedge: Duration,
) -> bool {
    in_flight > 0 && (waiting > 0 || waiting > previous) && token_age >= wedge
}

fn wedged_by_pile(
    in_flight: usize,
    previous_in_flight: usize,
    token_age: Duration,
    wedge: Duration,
) -> bool {
    token_age >= wedge
        && in_flight > 0
        && (in_flight > previous_in_flight || in_flight >= WEDGE_PILE)
}

fn set(
    worker: &Arc<dyn Worker>,
    state: Option<&WorkerRuntime>,
    reason: Option<StallReason>,
    cause: &'static str,
) {
    let previous = stall_reason_of(worker, state);
    if !worker.set_stall(reason) {
        return;
    }
    finish_stall(worker, state, (previous, reason), cause, false);
}

fn finish_stall(
    worker: &Arc<dyn Worker>,
    state: Option<&WorkerRuntime>,
    (previous, reason): (Option<StallReason>, Option<StallReason>),
    cause: &'static str,
    notify: bool,
) {
    if let (true, Some(b)) = (notify, worker.as_any().downcast_ref::<BasicWorker>()) {
        b.notify_stall_changed();
    }
    match reason {
        Some(reason) => {
            warn!(
                worker_url = %worker.redacted_url(),
                reason = reason.as_str(),
                cause,
                contact_age_ms = u64::try_from(state.map_or(Duration::ZERO, WorkerRuntime::contact_age).as_millis()).unwrap_or(u64::MAX),
                "Worker vetoed by liveness"
            );
            if let Some(previous) = previous.filter(|previous| *previous != reason) {
                Metrics::set_worker_stalled(worker.url(), previous.as_str(), false);
            }
            // The channel the engine's silence came on is gone with the
            // transport; the next record speaks for the engine again.
            if reason == StallReason::Unreachable {
                if let Some(state) = state {
                    state.note_engine_stall(false);
                }
            }
            Metrics::set_worker_stalled(worker.url(), reason.as_str(), true);
        }
        None => {
            info!(worker_url = %worker.redacted_url(), cause, "Worker re-admitted by liveness");
            if let Some(state) = state {
                state.note_engine_stall(false);
                state.note_admitted();
            }
            if let Some(previous) = previous {
                // The outage's connection failures also opened the circuit breaker, which would
                // hold the worker out for its timeout and reopen on one error from a stale channel.
                if previous == StallReason::Unreachable && cause != TRIAL_CAUSE {
                    worker.reset_circuit_breaker();
                }
                Metrics::set_worker_stalled(worker.url(), previous.as_str(), false);
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::{sync::mpsc as std_mpsc, thread};

    use tokio::sync::mpsc;

    use super::*;
    use crate::{
        health::circuit_breaker::CircuitBreakerConfig,
        identity::basic::tests::transport_hook_of,
        registry::event::{WorkerConnected, WorkerSignal},
        runtime::STALE_BIT,
        test_support::{no_health_check, BasicWorkerBuilder},
        worker::{ConnectionMode, TransportState, WorkerSpec},
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(crate) enum LivenessHook {
        SweepSelectedUnreachable,
        ContactBeforeLivenessLock,
        FailureBeforeQueue,
        FailureBeforeLivenessLock,
        ProbeBeforeLivenessLock,
        TokenBeforeLivenessLock,
        AfterSilenceSample,
    }

    type LivenessHookFn = Box<dyn FnMut(LivenessHook)>;

    std::thread_local! {
        pub(crate) static LIVENESS_HOOK: std::cell::RefCell<Option<LivenessHookFn>> =
            const { std::cell::RefCell::new(None) };
    }

    pub(super) fn fire_liveness_hook(point: LivenessHook) {
        let hook = LIVENESS_HOOK.with(|slot| slot.borrow_mut().take());
        if let Some(mut f) = hook {
            f(point);
            LIVENESS_HOOK.with(|slot| {
                if slot.borrow().is_none() {
                    *slot.borrow_mut() = Some(f);
                }
            });
        }
    }

    fn worker() -> Arc<dyn Worker> {
        Arc::new(BasicWorkerBuilder::new("http://w1:8000").build())
    }

    fn on_load_poll_with(worker: &Arc<dyn Worker>, waiting: i64, wedge: Duration) {
        let state = worker.runtime_state();
        on_load_report_on(
            worker,
            state.as_deref(),
            waiting,
            Silence::Poll,
            false,
            None,
            wedge,
        );
    }

    /// The clock is read here after the caller's age read, so a scheduling stall only widens the
    /// bound; a fixed margin would race it.
    fn noted_since(since: u64, age: Duration) -> bool {
        age <= Duration::from_millis(now_ms() - since)
    }

    #[test]
    fn a_worker_given_up_on_is_judged_by_its_own_rate_once_it_answers() {
        let w = worker();
        let t0 = now_ms().max(1);
        w.runtime_state()
            .unwrap()
            .note_prefill_started_at(95, true, t0);
        w.runtime_state()
            .unwrap()
            .note_prefill_ended_at(95, true, None, t0 + 120_000);
        w.runtime_state()
            .unwrap()
            .note_prefill_started_at(95, true, t0 + 120_000);
        w.runtime_state()
            .unwrap()
            .note_prefill_ended_at(95, true, Some(0), t0 + 121_000);
        assert_eq!(
            w.runtime_state().unwrap().prefill_rate_tps(),
            95,
            "the answer's own rate"
        );
        assert_eq!(
            prefill_side_bound_with(&w, 95, DEFAULT_WEDGE),
            Some(DEFAULT_WEDGE),
            "a worker that has answered a prompt this long: the threshold"
        );
    }

    fn on_token_progress(worker: &Arc<dyn Worker>) {
        on_token_progress_at(worker, now_ms());
    }

    /// A `match` with no wildcard arm: a code added to tonic is a build error here until it has its
    /// row.
    fn expectation(code: tonic::Code) -> (bool, &'static str) {
        use tonic::Code;
        match code {
            Code::Ok => (false, "a clean end is not a failure"),
            Code::Cancelled => (true, "a reset stream: the peer or the link went away"),
            Code::Unknown => (
                true,
                "an error with no gRPC code: a closed or broken connection",
            ),
            Code::InvalidArgument => (false, "the request was wrong, the worker is there"),
            Code::DeadlineExceeded => (false, "our own deadline: slow, not gone"),
            Code::NotFound => (false, "the request's"),
            Code::AlreadyExists => (false, "the request's"),
            Code::PermissionDenied => (false, "the request's"),
            Code::ResourceExhausted => (false, "the worker's capacity pushback: busy, not gone"),
            Code::FailedPrecondition => (false, "the request's"),
            Code::Aborted => (true, "the worker aborted the stream under us"),
            Code::OutOfRange => (
                false,
                "the KV subscription resyncs on it before asking; never a contact failure",
            ),
            Code::Unimplemented => (false, "the request's"),
            Code::Internal => (
                false,
                "the worker's own failure on a request: wrong, not gone",
            ),
            Code::Unavailable => (
                true,
                "a dead peer, a refused stream or a worker that says it is unavailable",
            ),
            Code::DataLoss => (
                false,
                "the KV stream resyncs on it before asking; never a contact failure",
            ),
            Code::Unauthenticated => (false, "the request's"),
        }
    }

    /// `from_i32` answers `Unknown` for a number tonic has no code for, so the numbers must map
    /// back to themselves and the 17th must not.
    #[test]
    fn a_connection_code_is_one_of_four_and_every_other_code_is_the_requests() {
        use tonic::Code;
        let codes: Vec<Code> = (0..=16).map(Code::from_i32).collect();
        assert_eq!(
            codes
                .iter()
                .map(|&code| i32::from(code))
                .collect::<Vec<_>>(),
            (0..=16).collect::<Vec<_>>()
        );
        assert_eq!(
            Code::from_i32(17),
            Code::Unknown,
            "tonic numbers a 17th code: give it a row"
        );
        for &code in &codes {
            let (expected, why) = expectation(code);
            assert_eq!(is_connection_code(code), expected, "{code:?}: {why}");
        }
        assert_eq!(codes.iter().filter(|&&code| expectation(code).0).count(), 4);
    }

    #[test]
    fn unreachable_needs_a_stall_not_just_a_failure() {
        assert!(!stalled(Duration::from_millis(500), DEFAULT_STALL));
        assert!(stalled(Duration::from_secs(2), DEFAULT_STALL));
    }

    #[test]
    fn wedged_by_queue_needs_in_flight_work_a_queue_and_silence() {
        let wedge = DEFAULT_WEDGE;
        assert!(wedged_by_queue(3, 5, 2, Duration::from_secs(4), wedge));
        assert!(
            wedged_by_queue(3, 5, 5, Duration::from_secs(4), wedge),
            "a standing queue counts once the client stops adding to it"
        );
        assert!(
            !wedged_by_queue(0, 5, 2, Duration::from_secs(4), wedge),
            "nothing in flight"
        );
        assert!(
            !wedged_by_queue(3, 0, 0, Duration::from_secs(4), wedge),
            "no queue: a long prefill, not a wedge"
        );
        assert!(
            !wedged_by_queue(3, 5, 2, Duration::from_secs(1), wedge),
            "tokens still flowing"
        );
    }

    #[test]
    fn wedged_by_pile_needs_growth_or_depth_and_silence() {
        let wedge = DEFAULT_WEDGE;
        assert!(
            wedged_by_pile(2, 1, Duration::from_secs(4), wedge),
            "growing"
        );
        assert!(wedged_by_pile(4, 4, Duration::from_secs(4), wedge), "deep");
        assert!(
            !wedged_by_pile(1, 1, Duration::from_secs(4), wedge),
            "one quiet request could be prefilling"
        );
        assert!(
            !wedged_by_pile(8, 4, Duration::from_secs(1), wedge),
            "tokens still flowing"
        );
    }

    #[test]
    fn the_first_requests_after_registration_are_not_a_wedge() {
        let w = worker();
        thread::sleep(Duration::from_millis(15));
        let dispatched_at = now_ms();
        for _ in 0..3 {
            w.increment_load();
            w.runtime_state().unwrap().note_tracked_started();
        }
        let age = w.runtime_state().unwrap().token_progress_age();
        assert!(
            noted_since(dispatched_at, age),
            "clock started at the dispatch"
        );
        sweep(&w);
        assert!(w.stall_reason().is_none());
        on_load_report(&w, w.runtime_state().as_deref(), 3, None, false, None);
        assert!(w.stall_reason().is_none());
        assert!(wedged_by_pile(
            3,
            0,
            Duration::from_millis(3_500),
            DEFAULT_WEDGE
        ));
        assert!(!wedged_by_pile(3, 0, age, DEFAULT_WEDGE));
    }

    #[test]
    fn a_batch_still_in_prefill_is_not_a_wedge() {
        let w = worker();
        for _ in 0..128 {
            w.increment_load();
        }
        w.runtime_state()
            .unwrap()
            .note_prefill_started(128 * 1_152, true);
        let bound = wedge_bound(w.runtime_state().as_deref(), DEFAULT_WEDGE);
        assert_eq!(
            bound,
            Duration::from_millis(14_745),
            "cold prior: 10k tokens/s"
        );
        let silent = Duration::from_millis(5_300);
        assert!(!wedged_by_pile(128, 0, silent, bound));
        assert!(!wedged_by_queue(128, 16, 0, silent, bound));
        assert!(
            wedged_by_pile(128, 0, silent, DEFAULT_WEDGE),
            "the bare threshold would have fired"
        );
        w.runtime_state()
            .unwrap()
            .note_prefill_ended(128 * 1_152, true, Some(0));
        assert_eq!(
            wedge_bound(w.runtime_state().as_deref(), DEFAULT_WEDGE),
            DEFAULT_WEDGE
        );
        w.runtime_state()
            .unwrap()
            .note_prefill_started(100_000_000, true);
        assert_eq!(
            wedge_bound(w.runtime_state().as_deref(), DEFAULT_WEDGE),
            WEDGE_BOUND_CAP
        );
        assert_eq!(
            wedge_bound(w.runtime_state().as_deref(), Duration::from_secs(600)),
            Duration::from_secs(600),
            "a longer configured threshold stands"
        );
    }

    #[test]
    fn a_paused_engine_with_short_prompts_is_still_a_wedge() {
        let w = worker();
        for _ in 0..8 {
            w.increment_load();
        }
        w.runtime_state()
            .unwrap()
            .note_prefill_started(8 * 150, true);
        let bound = wedge_bound(w.runtime_state().as_deref(), DEFAULT_WEDGE);
        assert_eq!(
            bound, DEFAULT_WEDGE,
            "0.12 s of prefill is inside the threshold"
        );
        let silent = Duration::from_millis(3_200);
        assert!(wedged_by_queue(8, 8, 8, silent, bound), "standing queue");
        assert!(wedged_by_pile(8, 8, silent, bound), "deep pile");
        assert!(!wedged_by_pile(8, 8, Duration::from_millis(2_900), bound));
    }

    #[test]
    fn a_prefill_sides_bound_follows_its_prompt_the_workers_rate_and_the_cap() {
        let w = worker();
        assert_eq!(
            prefill_side_bound_with(&w, 256, DEFAULT_WEDGE),
            Some(DEFAULT_WEDGE),
            "twice 26 ms of prefill is inside the threshold"
        );
        assert_eq!(
            prefill_side_bound_with(&w, 32_768, DEFAULT_WEDGE),
            Some(Duration::from_millis(6_552)),
            "a 32k prompt on a cold worker"
        );
        w.runtime_state()
            .unwrap()
            .note_prefill_started(8 * 32_768, true);
        assert_eq!(
            prefill_side_bound_with(&w, 32_768, DEFAULT_WEDGE),
            Some(Duration::from_millis(58_982)),
            "behind eight pending 32k prompts"
        );
        w.runtime_state()
            .unwrap()
            .note_prefill_ended(8 * 32_768, true, Some(0));
        assert_eq!(
            prefill_side_bound_with(&w, 100_000_000, DEFAULT_WEDGE),
            Some(WEDGE_BOUND_CAP),
            "capped"
        );
        assert_eq!(
            prefill_side_bound_with(&w, 100_000_000, Duration::from_secs(600)),
            Some(Duration::from_secs(600)),
            "a longer configured threshold stands"
        );
        assert_eq!(
            prefill_side_bound_with(&w, 32_768, Duration::ZERO),
            None,
            "a zero threshold turns the bound off"
        );
    }

    #[test]
    fn a_decode_sides_bound_counts_the_prefill_time_once() {
        let w = worker();
        assert_eq!(
            decode_side_bound_with(&w, 256, DEFAULT_WEDGE),
            Some(DEFAULT_WEDGE)
        );
        assert_eq!(
            decode_side_bound_with(&w, 32_768, DEFAULT_WEDGE),
            Some(Duration::from_millis(3_276)),
            "a 32k prompt on a cold worker, where its prefill side has 6.552 s"
        );
        w.runtime_state()
            .unwrap()
            .note_prefill_started(8 * 32_768, true);
        assert_eq!(
            decode_side_bound_with(&w, 32_768, DEFAULT_WEDGE),
            Some(Duration::from_millis(29_491)),
            "behind eight pending 32k prompts, where its prefill side has 58.982 s"
        );
    }

    #[test]
    fn a_long_uncached_side_waits_out_twice_its_eta_and_a_frozen_worker_is_given_up_on_there() {
        let w = BasicWorkerBuilder::new("http://w1:8000").build();
        let runtime = w.runtime.load_full();
        runtime.note_prefill_started_at(90_000, true, 1_000);
        runtime.note_prefill_started_at(90_000, true, 1_000);
        for second in 0..11 {
            let at = 1_000 + second * 1_000;
            if at == 11_000 {
                runtime.note_prefill_ended_at(90_000, true, Some(0), at);
                runtime.note_prefill_ended_at(90_000, true, Some(0), at);
            }
            runtime.note_prefill_started_at(2_000, true, at);
            runtime.note_prefill_ended_at(2_000, true, Some(0), at + 100);
        }
        assert_eq!(runtime.prefill_rate_tps(), 20_000);
        let w: Arc<dyn Worker> = Arc::new(w);
        let bound = prefill_side_bound_with(&w, 90_000, DEFAULT_WEDGE).unwrap();
        assert_eq!(bound, Duration::from_secs(9), "twice the 4.5 s of prefill");
        let dispatched = 11_100;
        runtime.note_prefill_started_at(90_000, true, dispatched);
        let judge = |waited: u64| {
            let at = dispatched + waited;
            let waited = Duration::from_millis(waited);
            side_reprieve(
                cold_shape_grace(w.runtime_state().as_deref(), 0),
                answered_or_handed_off(
                    runtime.prefill_answered_ago_at(at),
                    runtime.prefill_handed_off_ago_at(at),
                    bound,
                    bound,
                    waited,
                ),
                runtime.prefill_unanswered_run_at(at),
                bound,
                || backlog_bound_on(w.engine_activity().as_deref()),
                waited,
            )
        };
        for waited in [3_000, 4_500, 6_000, 8_999] {
            let standing = judge(waited);
            assert!(
                !matches!(standing, SideReprieve::Silent { .. }),
                "{waited} ms into the prefill: {standing:?}"
            );
        }
        assert_eq!(
            judge(9_000),
            SideReprieve::Silent {
                silent: Some(Duration::from_secs(9)),
                window: Duration::from_secs(9)
            },
            "frozen: given up on at twice its ETA"
        );
    }

    #[test]
    fn a_prefill_side_past_its_bound_waits_on_while_its_worker_answers_other_sides() {
        let bound = DEFAULT_WEDGE;
        assert_eq!(reprieve(None, bound), None, "never answered: silent");
        assert_eq!(
            reprieve(Some(Duration::from_millis(600)), bound),
            Some(Duration::from_millis(2_400)),
            "answered 0.6 s ago: the side waits the rest of a bound"
        );
        assert_eq!(
            reprieve(Some(bound), bound),
            None,
            "a bound has passed since the latest answer"
        );
        assert_eq!(reprieve(Some(Duration::from_secs(10)), bound), None);
        let w = worker();
        assert_eq!(
            prefill_side_reprieve(&w, bound, Duration::ZERO, &OnceLock::new()),
            SideReprieve::Silent {
                silent: None,
                window: bound
            },
            "a fresh worker has answered nothing"
        );
        w.runtime_state().unwrap().note_prefill_started(256, true);
        w.runtime_state()
            .unwrap()
            .note_prefill_ended(256, true, Some(0));
        let standing = prefill_side_reprieve(&w, bound, Duration::ZERO, &OnceLock::new());
        assert!(
            matches!(standing, SideReprieve::WithinBound(left) if left > Duration::from_secs(2)),
            "answered just now: a bound's reprieve, less the moment since: {standing:?}"
        );
        assert!(!standing.past_bound());
    }

    #[test]
    fn a_handoff_stands_in_for_an_answer_for_one_bound_past_the_answers() {
        const NEVER: u64 = u64::MAX;
        let (bound, zero, ms) = (DEFAULT_WEDGE, Duration::ZERO, Duration::from_millis);
        let opt = |ago: u64| (ago != NEVER).then(|| ms(ago));
        for [answered, handed_off, dispatched, silent] in [
            [2_416, 514, 3_000, 514],      // four of its decodes had answered
            [3_001, 1_099, 3_585, 1_099],  // the instant of the verdict
            [5_000, 500, 5_000, 2_000],    // a bound past the answers, at most
            [6_000, 500, 6_000, 6_000],    // two bounds on: the answers alone
            [33_000, 1_000, 3_000, 1_000], // an idle spell before the dispatch
            [1_000, 2_000, 3_000, 1_000],  // an older handoff adds nothing
            [4_000, 3_500, 4_000, 4_000],  // nor one a bound old
            [NEVER, 1_000, 3_000, NEVER],  // never answered: no credit
            [2_000, NEVER, 3_000, 2_000],  // no handoff
        ] {
            let seen = answered_or_handed_off(
                opt(answered),
                opt(handed_off),
                bound,
                bound,
                ms(dispatched),
            );
            assert_eq!(seen, opt(silent), "{answered} {handed_off} {dispatched}");
        }
        let judge = |silent: u64, run: u64, dispatched: u64| {
            side_reprieve(zero, opt(silent), opt(run), bound, || ms(5), ms(dispatched))
        };
        let within = |left: u64| SideReprieve::WithinBound(ms(left));
        let silent = |silent: u64| SideReprieve::Silent {
            silent: opt(silent),
            window: bound,
        };
        for (silence, run, dispatched, standing) in [
            (514, NEVER, 3_000, within(2_486)),
            (1_099, NEVER, 3_585, within(1_901)),
            (3_001, NEVER, 3_585, silent(3_001)), // the verdict, without the handoff
            (2_000, NEVER, 5_000, within(1_000)),
            (6_000, NEVER, 6_000, silent(6_000)),
            (1_000, 3_000, 3_000, within(2_000)),
            (NEVER, 3_002, 3_000, silent(3_002)), // the startup probe, as before
        ] {
            assert_eq!(judge(silence, run, dispatched), standing);
        }
    }

    #[test]
    fn a_prefill_side_waits_on_while_its_workers_run_awaits_its_first_answer() {
        let bound = DEFAULT_WEDGE;
        let never = None;
        let backlog = Duration::from_secs(10);
        let at_bound = Duration::from_secs(3);
        assert_eq!(
            side_reprieve(
                Duration::ZERO,
                never,
                Some(at_bound),
                bound,
                || backlog,
                at_bound
            ),
            SideReprieve::FirstAnswerDue(bound),
            "a burst on a worker that never answered: the backlog's time, a bound at a time"
        );
        assert_eq!(
            side_reprieve(
                Duration::ZERO,
                Some(Duration::from_secs(61)),
                Some(Duration::from_secs(9)),
                bound,
                || backlog,
                Duration::from_secs(9)
            ),
            SideReprieve::FirstAnswerDue(Duration::from_secs(1)),
            "after an idle minute: what is left of the backlog's time since the run began"
        );
        let verdict = side_reprieve(
            Duration::ZERO,
            Some(Duration::from_secs(61)),
            Some(backlog),
            bound,
            || backlog,
            backlog,
        );
        assert_eq!(
            verdict,
            SideReprieve::Silent {
                silent: Some(backlog),
                window: backlog
            },
            "unanswered for the backlog's time: the verdict"
        );
        assert!(verdict.past_bound());
        assert_eq!(
            side_reprieve(
                Duration::ZERO,
                never,
                Some(Duration::from_secs(4)),
                bound,
                || Duration::from_secs(1),
                Duration::from_secs(4)
            ),
            SideReprieve::Silent {
                silent: Some(Duration::from_secs(4)),
                window: bound
            },
            "a backlog shorter than the bound adds nothing"
        );
        let backlog_read = std::cell::Cell::new(false);
        assert_eq!(
            side_reprieve(
                Duration::ZERO,
                Some(Duration::from_secs(5)),
                None,
                bound,
                || {
                    backlog_read.set(true);
                    backlog
                },
                Duration::from_secs(10)
            ),
            SideReprieve::Silent {
                silent: Some(Duration::from_secs(5)),
                window: bound
            },
            "a run that has answered, silent for a bound since: the verdict, as before"
        );
        assert!(
            !backlog_read.get(),
            "a run that has answered reads no backlog"
        );
        let w = worker();
        for _ in 0..40 {
            w.runtime_state()
                .unwrap()
                .note_prefill_started(100_000, true);
        }
        let read = OnceLock::new();
        assert_eq!(
            prefill_side_reprieve(&w, bound, bound, &read),
            SideReprieve::FirstAnswerDue(bound),
            "forty 100k prompts pending: the side waits on"
        );
        assert_eq!(read.get(), Some(&WEDGE_BOUND_CAP), "read once, capped");
        let w = worker();
        for _ in 0..2 {
            w.runtime_state()
                .unwrap()
                .note_prefill_started(10_000, true);
        }
        let read = OnceLock::new();
        assert!(prefill_side_reprieve(&w, Duration::from_secs(1), bound, &read).past_bound());
        assert_eq!(
            read.get(),
            Some(&Duration::from_secs(2)),
            "20k at the cold prior"
        );
        for _ in 0..40 {
            w.runtime_state()
                .unwrap()
                .note_prefill_started(10_000, true);
        }
        assert!(prefill_side_reprieve(&w, Duration::from_secs(1), bound, &read).past_bound());
        assert_eq!(
            read.get(),
            Some(&Duration::from_secs(2)),
            "the prompts booked since do not extend it"
        );
    }

    #[test]
    fn a_prefill_side_in_flight_before_a_longer_prompt_waits_through_the_build() {
        let bound = DEFAULT_WEDGE;
        let silent = Some(Duration::from_secs(10));
        let verdict = SideReprieve::Silent {
            silent,
            window: bound,
        };
        let no_backlog = || Duration::ZERO;
        assert_eq!(
            reprieve(silent, bound),
            None,
            "silent for a bound: the verdict"
        );
        assert_eq!(
            side_reprieve(
                COLD_SHAPE_GRACE,
                silent,
                None,
                bound,
                no_backlog,
                Duration::from_secs(10)
            ),
            SideReprieve::WithinBound(bound),
            "on a cold shape: the grace since the dispatch, a bound at a time"
        );
        assert_eq!(
            side_reprieve(
                COLD_SHAPE_GRACE,
                silent,
                None,
                bound,
                no_backlog,
                COLD_SHAPE_GRACE - Duration::from_secs(1)
            ),
            SideReprieve::WithinBound(Duration::from_secs(1)),
            "what is left of it"
        );
        assert_eq!(
            side_reprieve(
                COLD_SHAPE_GRACE,
                silent,
                None,
                bound,
                no_backlog,
                COLD_SHAPE_GRACE
            ),
            verdict,
            "the grace has passed: the verdict"
        );
        assert_eq!(
            side_reprieve(
                Duration::ZERO,
                silent,
                None,
                bound,
                no_backlog,
                Duration::from_secs(10)
            ),
            verdict,
            "on no cold shape: the rule above"
        );
        let long = Duration::from_secs(600);
        assert_eq!(
            side_reprieve(
                COLD_SHAPE_GRACE,
                silent,
                None,
                long,
                no_backlog,
                Duration::from_secs(10)
            ),
            SideReprieve::WithinBound(long - Duration::from_secs(10)),
            "a longer configured threshold already covers the grace: the rule above alone"
        );
        let unanswered = Some(COLD_SHAPE_GRACE + Duration::from_secs(1));
        assert_eq!(
            side_reprieve(
                COLD_SHAPE_GRACE,
                None,
                unanswered,
                bound,
                || WEDGE_BOUND_CAP,
                Duration::from_secs(10)
            ),
            SideReprieve::WithinBound(bound),
            "a backlog at the cap leaves the grace as it was"
        );
        assert_eq!(
            side_reprieve(
                COLD_SHAPE_GRACE,
                None,
                unanswered,
                bound,
                || WEDGE_BOUND_CAP,
                COLD_SHAPE_GRACE
            ),
            SideReprieve::Silent {
                silent: unanswered,
                window: WEDGE_BOUND_CAP
            },
            "unanswered past the backlog's time once the grace has passed: the verdict"
        );
        let w = worker();
        w.runtime_state().unwrap().note_prefill_started(1_024, true);
        w.runtime_state()
            .unwrap()
            .note_prefill_ended(1_024, true, Some(0));
        w.runtime_state().unwrap().note_prefill_started(512, true);
        assert!(!w.runtime_state().unwrap().prefill_cold_shape(0));
        w.runtime_state().unwrap().note_prefill_started(8_192, true);
        assert!(w.runtime_state().unwrap().prefill_cold_shape(0));
        let late = COLD_SHAPE_GRACE - Duration::from_secs(1);
        assert_eq!(
            prefill_side_reprieve(&w, bound, late, &OnceLock::new()),
            SideReprieve::WithinBound(Duration::from_secs(1)),
            "the short side, dispatched before the longer prompt, waits out the grace"
        );
        w.runtime_state()
            .unwrap()
            .note_prefill_ended(8_192, true, Some(0));
        assert!(!w.runtime_state().unwrap().prefill_cold_shape(0));
        let standing = prefill_side_reprieve(&w, bound, late, &OnceLock::new());
        assert!(
            matches!(standing, SideReprieve::WithinBound(left) if left > Duration::from_secs(2)),
            "answered just now: a bound's reprieve: {standing:?}"
        );
    }

    #[test]
    fn records_stopped_needs_a_pushing_worker_silent_for_the_threshold() {
        let stale = DEFAULT_STALE;
        assert!(records_stopped(true, Duration::from_secs(15), stale));
        assert!(
            !records_stopped(true, Duration::from_secs(14), stale),
            "inside the threshold"
        );
        assert!(
            !records_stopped(false, Duration::from_secs(60), stale),
            "a worker that never pushed a record is polled and probed, not judged by silence"
        );
        assert!(
            !records_stopped(true, Duration::from_secs(60), Duration::ZERO),
            "zero turns the rule off"
        );
    }

    #[test]
    fn a_pushing_worker_whose_records_stop_is_vetoed_and_the_next_contact_restores_it() {
        let stale = Duration::from_millis(20);
        let w = worker();
        thread::sleep(Duration::from_millis(30));
        sweep_with(&w, DEFAULT_STALL, DEFAULT_WEDGE, stale);
        assert!(w.stall_reason().is_none(), "never pushed");
        w.runtime_state().unwrap().note_load_record();
        let heard_at = now_ms();
        on_contact(&w);
        assert!(
            noted_since(heard_at, w.runtime_state().unwrap().contact_age()),
            "just heard from"
        );
        thread::sleep(Duration::from_millis(30));
        sweep_with(&w, DEFAULT_STALL, DEFAULT_WEDGE, stale);
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(!w.routing_state().eligible());
        on_contact(&w);
        assert!(w.stall_reason().is_none());
        assert!(!w.routing_state().stalled);
        thread::sleep(Duration::from_millis(30));
        let streamed_at = now_ms();
        on_token_progress(&w);
        assert!(
            noted_since(streamed_at, w.runtime_state().unwrap().contact_age()),
            "tokens are contact"
        );
        thread::sleep(Duration::from_millis(30));
        sweep_with(&w, DEFAULT_STALL, DEFAULT_WEDGE, Duration::ZERO);
        assert!(w.stall_reason().is_none(), "rule off");
    }

    #[test]
    fn a_wedged_worker_whose_records_stop_becomes_unreachable() {
        let stale = Duration::from_millis(20);
        let w = worker();
        w.runtime_state().unwrap().note_load_record();
        w.increment_load();
        w.runtime_state().unwrap().note_tracked_started();
        set(
            &w,
            w.runtime_state().as_deref(),
            Some(StallReason::Wedged),
            "test",
        );
        sweep_with(&w, DEFAULT_STALL, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "still heard from"
        );
        thread::sleep(Duration::from_millis(30));
        sweep_with(&w, DEFAULT_STALL, DEFAULT_WEDGE, stale);
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        on_contact(&w);
        assert!(w.stall_reason().is_none());
    }

    #[test]
    fn a_veto_removes_the_worker_from_routing_and_contact_restores_it() {
        let w = worker();
        assert!(w.stall_reason().is_none());
        set(
            &w,
            w.runtime_state().as_deref(),
            Some(StallReason::Unreachable),
            "test",
        );
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(w.routing_state().stalled);
        assert!(!w.routing_state().eligible());
        assert!(!w.is_healthy_and_eligible());
        on_contact(&w);
        assert!(w.stall_reason().is_none());
        assert!(!w.routing_state().stalled);
    }

    #[test]
    fn a_contact_that_clears_the_unreachable_veto_closes_the_breaker() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .circuit_breaker_config(CircuitBreakerConfig::default())
                .build(),
        );
        for _ in 0..CircuitBreakerConfig::DEFAULT.failure_threshold {
            w.record_circuit_breaker_outcome(false);
        }
        assert!(
            !w.circuit_breaker_can_execute(),
            "the outage's failures opened the breaker"
        );
        set(
            &w,
            w.runtime_state().as_deref(),
            Some(StallReason::Unreachable),
            "test",
        );
        on_contact(&w);
        assert!(w.stall_reason().is_none());
        assert!(
            w.circuit_breaker_can_execute(),
            "back in routing at once, breaker closed"
        );
    }

    #[test]
    fn clearing_an_unreachable_veto_publishes_available_after_closing_the_breaker() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig::default())
                .build(),
        );
        for _ in 0..CircuitBreakerConfig::DEFAULT.failure_threshold {
            w.record_circuit_breaker_outcome(false);
        }
        assert!(!w.published_available());
        set(
            &w,
            w.runtime_state().as_deref(),
            Some(StallReason::Unreachable),
            "test",
        );
        on_contact(&w);
        assert!(w.stall_reason().is_none());
        assert!(
            w.published_available(),
            "resetting the breaker republishes smg_worker_state without waiting for a routing read"
        );
    }

    #[test]
    fn sibling_contact_prevents_records_stopped_without_masking_primary_failure_or_veto() {
        let stall = Duration::from_millis(20);
        let stale = Duration::from_millis(25);
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig::default())
                .build(),
        );
        let rt = w.runtime_state().unwrap();
        rt.note_load_record();

        thread::sleep(Duration::from_millis(35));
        on_sibling_contact(&w);
        assert!(
            rt.contact_age() >= stale,
            "sibling contact must not refresh primary contact_age"
        );
        assert!(
            rt.latest_contact_age() < stale,
            "sibling contact refreshes latest_contact_age"
        );
        sweep_with(&w, stall, DEFAULT_WEDGE, stale);
        assert_eq!(
            w.stall_reason(),
            None,
            "fresh sibling contact prevents false records_stopped veto on idle worker"
        );

        thread::sleep(Duration::from_millis(35));
        sweep_with(&w, stall, DEFAULT_WEDGE, stale);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "once sibling records also stop, records_stopped still vetoes"
        );

        on_contact(&w);
        assert_eq!(w.stall_reason(), None);

        on_contact_failed_with(&w, "primary transport", Duration::from_secs(600));
        assert!(rt.transport_failure_pending());
        thread::sleep(Duration::from_millis(30));
        on_sibling_contact(&w);
        assert!(
            rt.transport_failure_pending(),
            "sibling contact must not clear primary transport_failure_pending"
        );
        sweep_with(&w, stall, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "silent_after_failure reads primary contact_age even while sibling heartbeats arrive"
        );

        for _ in 0..CircuitBreakerConfig::DEFAULT.failure_threshold {
            w.record_circuit_breaker_outcome(false);
        }
        assert!(!w.circuit_breaker_can_execute());
        on_sibling_contact(&w);
        assert!(rt.transport_failure_pending());
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(
            !w.circuit_breaker_can_execute(),
            "sibling contact must not lift Unreachable or reset the circuit breaker"
        );

        on_contact(&w);
        assert!(!rt.transport_failure_pending());
        assert_eq!(w.stall_reason(), None);
        assert!(
            w.circuit_breaker_can_execute(),
            "primary contact clears failure, lifts Unreachable, and resets the breaker"
        );

        {
            use crate::worker::RuntimeType;
            let replacement: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("http://w1:8000")
                    .runtime_type(RuntimeType::Sglang)
                    .health_config(no_health_check())
                    .circuit_breaker_config(CircuitBreakerConfig::default())
                    .build(),
            );
            assert!(replacement.inherit_shared_state_from(w.as_ref()));
            let shared_rt = replacement.runtime_state().unwrap();
            shared_rt.note_load_record();
            thread::sleep(Duration::from_millis(35));
            on_sibling_contact(&w);
            assert!(
                shared_rt.latest_contact_age() >= stale,
                "retired worker sibling contact must not refresh replacement liveness"
            );
            sweep_with(&replacement, stall, DEFAULT_WEDGE, stale);
            assert_eq!(
                replacement.stall_reason(),
                Some(StallReason::Unreachable),
                "silent replacement still vetoes despite late retired sibling reply"
            );
        }
    }

    #[test]
    fn unreachable_trial_readmits_unprobed_worker_without_resetting_breaker_or_masking_active_failures(
    ) {
        let stall = Duration::from_millis(15);
        let trial = Duration::from_millis(30);
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://mlx-1:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig::default())
                .build(),
        );
        let rt = w.runtime_state().unwrap();
        thread::sleep(Duration::from_millis(25));
        for _ in 0..CircuitBreakerConfig::DEFAULT.failure_threshold {
            w.record_circuit_breaker_outcome(false);
        }
        assert!(!w.circuit_breaker_can_execute());

        on_contact_failed_with(&w, "primary transport", stall);
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(rt.transport_failure_pending());

        sweep_trial(&w, (stall, DEFAULT_WEDGE, DEFAULT_STALE), trial);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "before trial window elapses, Unreachable stands"
        );

        thread::sleep(Duration::from_millis(40));
        sweep_trial(&w, (stall, DEFAULT_WEDGE, DEFAULT_STALE), trial);
        assert_eq!(
            w.stall_reason(),
            None,
            "after trial window, unprobed worker is released for a trial attempt"
        );
        assert!(!rt.transport_failure_pending());
        assert!(
            !w.circuit_breaker_can_execute(),
            "timed trial must not reset an open circuit breaker"
        );
        assert!(
            rt.contact_age() >= stall,
            "timed trial must not refresh primary contact_age"
        );

        sweep_trial(&w, (stall, DEFAULT_WEDGE, DEFAULT_STALE), trial);
        assert_eq!(
            w.stall_reason(),
            None,
            "worker stays eligible until a trial request runs"
        );

        on_contact_failed_with(&w, "primary transport", stall);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "a failed trial immediately re-arms Unreachable"
        );

        thread::sleep(Duration::from_millis(20));
        let refreshed_from = now_ms();
        on_contact_failed_with(&w, "load poll", stall);
        assert!(
            noted_since(
                refreshed_from,
                rt.unreachable_age().expect("still Unreachable")
            ),
            "active background failures refresh the trial cooldown"
        );

        let probed: Arc<dyn Worker> =
            Arc::new(BasicWorkerBuilder::new("grpc://probed:8000").build());
        thread::sleep(Duration::from_millis(25));
        on_contact_failed_with(&probed, "primary transport", stall);
        assert_eq!(probed.stall_reason(), Some(StallReason::Unreachable));
        thread::sleep(Duration::from_millis(40));
        sweep_trial(&probed, (stall, DEFAULT_WEDGE, DEFAULT_STALE), trial);
        assert_eq!(
            probed.stall_reason(),
            Some(StallReason::Unreachable),
            "health-checked worker relies on health probes, not sweep trial release"
        );
    }

    #[test]
    fn incompatible_runtime_replacement_clears_pushed_loads_for_unreachable_trial() {
        use crate::worker::{ConnectionMode, RuntimeType};

        let stall = Duration::from_millis(15);
        let stale = Duration::from_millis(20);
        let trial = Duration::from_millis(30);
        let old: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-swap:8000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .build(),
        );
        old.runtime_state().unwrap().note_load_record();
        assert!(old.runtime_state().unwrap().pushes_load_records());

        let same: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-swap:8000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .build(),
        );
        assert!(same.inherit_shared_state_from(old.as_ref()));
        assert!(
            same.runtime_state().unwrap().pushes_load_records(),
            "compatible replacement keeps pushed_loads expectation"
        );

        let mlx: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-swap:8000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Mlx)
                .health_config(no_health_check())
                .build(),
        );
        assert!(mlx.inherit_shared_state_from(same.as_ref()));
        let rt = mlx.runtime_state().unwrap();
        assert!(
            !rt.pushes_load_records(),
            "incompatible runtime_type replacement clears obsolete pushed_loads expectation"
        );

        thread::sleep(Duration::from_millis(25));
        on_contact_failed_with(&mlx, "primary transport", stall);
        assert_eq!(mlx.stall_reason(), Some(StallReason::Unreachable));
        thread::sleep(Duration::from_millis(40));
        sweep_trial(&mlx, (stall, DEFAULT_WEDGE, stale), trial);
        assert_eq!(
            mlx.stall_reason(),
            None,
            "stale threshold must not disable recovery trials after replacing with MLX"
        );

        rt.note_load_record();
        let http: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-swap:8000")
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::External)
                .health_config(no_health_check())
                .build(),
        );
        assert!(http.inherit_shared_state_from(mlx.as_ref()));
        assert!(!http.runtime_state().unwrap().pushes_load_records());
    }

    #[test]
    fn incompatible_runtime_replacement_clears_engine_stall_for_drained_wedged_worker() {
        use crate::worker::{ConnectionMode, RuntimeType};

        let stall = Duration::from_millis(15);
        let stale = Duration::from_millis(20);
        let trial = Duration::from_millis(30);
        let old: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-wedge-swap:8000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .build(),
        );
        let old_rt = old.runtime_state().unwrap();
        old_rt.note_load_record();
        on_load_report_with(&old, 0, Some(DEFAULT_WEDGE), true, None, DEFAULT_WEDGE);
        assert_eq!(old.stall_reason(), Some(StallReason::Wedged));
        assert!(old_rt.engine_stalled());
        assert_eq!(old_rt.tracked_load(), 0);

        let same: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-wedge-swap:8000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .build(),
        );
        assert!(same.inherit_shared_state_from(old.as_ref()));
        assert!(
            same.runtime_state().unwrap().engine_stalled(),
            "compatible replacement preserves engine_stalled evidence"
        );
        sweep_trial(&same, (stall, DEFAULT_WEDGE, DEFAULT_STALE), trial);
        assert_eq!(same.stall_reason(), Some(StallReason::Wedged));

        let mlx: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-wedge-swap:8000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Mlx)
                .health_config(no_health_check())
                .build(),
        );
        assert!(mlx.inherit_shared_state_from(same.as_ref()));
        let rt = mlx.runtime_state().unwrap();
        assert!(
            !rt.engine_stalled(),
            "incompatible runtime_type replacement clears predecessor engine_stalled evidence"
        );
        assert!(!rt.pushes_load_records());

        thread::sleep(Duration::from_millis(25));
        sweep_trial(&mlx, (stall, DEFAULT_WEDGE, stale), trial);
        assert_eq!(
            mlx.stall_reason(),
            None,
            "drained MLX replacement must clear inherited Wedged veto on sweep"
        );
    }

    #[test]
    fn unreachable_trial_sweep_is_atomic_with_concurrent_failures_and_rearm() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let trial = Duration::from_secs(1);
        let elapsed = Duration::from_millis(now_ms());
        thread::sleep((trial + Duration::from_millis(10)).saturating_sub(elapsed));
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://mlx-race:8000")
                .health_config(no_health_check())
                .build(),
        );
        let rt = w.runtime_state().unwrap();

        let rounds = 20_000;
        let phase = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicUsize::new(0));
        let (r1, p1, d1) = (Arc::clone(&rt), Arc::clone(&phase), Arc::clone(&done));
        let clearer = thread::spawn(move || {
            for r in 1..=rounds {
                while p1.load(Ordering::Acquire) != r {
                    std::hint::spin_loop();
                }
                let _ = r1.set_stall(None);
                d1.fetch_add(1, Ordering::Release);
            }
        });
        let (r2, p2, d2) = (Arc::clone(&rt), Arc::clone(&phase), Arc::clone(&done));
        let armer = thread::spawn(move || {
            for r in 1..=rounds {
                while p2.load(Ordering::Acquire) != r {
                    std::hint::spin_loop();
                }
                for _ in 0..(r % 8) {
                    std::hint::spin_loop();
                }
                let _ = r2.set_stall(Some(StallReason::Unreachable));
                d2.fetch_add(1, Ordering::Release);
            }
        });
        for round in 1..=rounds {
            rt.set_stall(Some(StallReason::Unreachable));
            done.store(0, Ordering::Release);
            phase.store(round, Ordering::Release);
            while done.load(Ordering::Acquire) != 2 {
                std::hint::spin_loop();
            }
            assert_eq!(
                rt.stall_reason() == Some(StallReason::Unreachable),
                rt.unreachable_age().is_some(),
                "round {round}: Unreachable and unreachable_since_ms diverged"
            );
        }
        clearer.join().unwrap();
        armer.join().unwrap();

        let phase = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicUsize::new(0));
        let (w1, p1, d1) = (Arc::clone(&w), Arc::clone(&phase), Arc::clone(&done));
        let sweeper = thread::spawn(move || {
            for r in 1..=rounds {
                while p1.load(Ordering::Acquire) != r {
                    std::hint::spin_loop();
                }
                sweep_trial(&w1, (Duration::ZERO, DEFAULT_WEDGE, DEFAULT_STALE), trial);
                d1.fetch_add(1, Ordering::Release);
            }
        });
        let (w2, p2, d2) = (Arc::clone(&w), Arc::clone(&phase), Arc::clone(&done));
        let failure_thread = thread::spawn(move || {
            for r in 1..=rounds {
                while p2.load(Ordering::Acquire) != r {
                    std::hint::spin_loop();
                }
                for _ in 0..(r % 64) {
                    std::hint::spin_loop();
                }
                on_contact_failed_with(&w2, "load poll", Duration::ZERO);
                d2.fetch_add(1, Ordering::Release);
            }
        });
        let mut checked = 0usize;
        for round in 1..=rounds {
            w.set_stall(Some(StallReason::Unreachable));
            rt.note_transport_failure();
            rt.set_unreachable_since_for_test(0);
            let round_start = now_ms();
            done.store(0, Ordering::Release);
            phase.store(round, Ordering::Release);
            while done.load(Ordering::Acquire) != 2 {
                std::hint::spin_loop();
            }
            let round_elapsed = Duration::from_millis(now_ms().saturating_sub(round_start));
            assert_eq!(
                w.stall_reason() == Some(StallReason::Unreachable),
                rt.unreachable_age().is_some(),
                "round {round}: Unreachable and unreachable_since_ms diverged"
            );
            if round_elapsed < trial {
                checked += 1;
                assert!(
                    rt.transport_failure_pending(),
                    "round {round}: trial sweep wiped concurrent transport failure"
                );
                assert_eq!(
                    w.stall_reason(),
                    Some(StallReason::Unreachable),
                    "round {round}: trial sweep wiped concurrent failure veto"
                );
                assert!(
                    noted_since(
                        round_start,
                        rt.unreachable_age().expect("still Unreachable")
                    ),
                    "round {round}: concurrent failure lost its trial deadline"
                );
            }
        }
        assert!(
            checked >= rounds / 2,
            "too few rounds completed within the {trial:?} window ({checked}/{rounds})"
        );
        sweeper.join().unwrap();
        failure_thread.join().unwrap();

        let (tx, mut rx) = mpsc::unbounded_channel();
        let signalled: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://mlx-lock:8000")
                .health_config(no_health_check())
                .connect_signal_tx(tx)
                .build(),
        );
        let srt = signalled.runtime_state().unwrap();
        on_contact_failed_with(&signalled, "primary transport", Duration::ZERO);
        assert_eq!(signalled.stall_reason(), Some(StallReason::Unreachable));
        assert!(matches!(
            rx.try_recv(),
            Ok(WorkerSignal::LivenessMoved { .. })
        ));
        srt.liveness_signal_taken();

        srt.set_unreachable_since_for_test(0);
        let mut guard = srt.lock_stall_for_test();
        let sweep_done = Arc::new(AtomicBool::new(false));
        let fail_done = Arc::new(AtomicBool::new(false));
        let (ws, sd) = (Arc::clone(&signalled), Arc::clone(&sweep_done));
        let t_sweep = thread::spawn(move || {
            sweep_trial(&ws, (Duration::ZERO, DEFAULT_WEDGE, DEFAULT_STALE), trial);
            sd.store(true, Ordering::Release);
        });
        let (wf, fd) = (Arc::clone(&signalled), Arc::clone(&fail_done));
        let t_fail = thread::spawn(move || {
            on_contact_failed_with(&wf, "load poll", Duration::ZERO);
            fd.store(true, Ordering::Release);
        });
        thread::sleep(Duration::from_millis(15));
        assert!(
            !sweep_done.load(Ordering::Acquire) && !fail_done.load(Ordering::Acquire),
            "trial sweep and on_contact_failed serialize on unreachable_since_ms lock"
        );
        let refreshed_from = now_ms();
        *guard = refreshed_from;
        drop(guard);
        t_sweep.join().unwrap();
        t_fail.join().unwrap();
        assert_eq!(signalled.stall_reason(), Some(StallReason::Unreachable));
        assert!(srt.transport_failure_pending());
        assert!(noted_since(
            refreshed_from,
            srt.unreachable_age().expect("still Unreachable")
        ));

        srt.set_unreachable_since_for_test(0);
        sweep_trial(
            &signalled,
            (Duration::ZERO, DEFAULT_WEDGE, DEFAULT_STALE),
            trial,
        );
        assert_eq!(signalled.stall_reason(), None);
        assert!(!srt.transport_failure_pending());
        assert!(srt.unreachable_age().is_none());
        assert!(matches!(
            rx.try_recv(),
            Ok(WorkerSignal::LivenessMoved { .. })
        ));
    }

    #[test]
    fn unadopted_replacement_keeps_old_streams_token_progress_without_clearing_transport_failure() {
        use crate::worker::{ConnectionMode, RuntimeType};

        let wedge = Duration::from_secs(1);
        let elapsed = Duration::from_millis(now_ms());
        thread::sleep((wedge + Duration::from_millis(10)).saturating_sub(elapsed));

        let old: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-key-rotate:8000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .api_key("key-a")
                .health_config(no_health_check())
                .build(),
        );
        tracked_pile(&old, 4);

        let replacement: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-key-rotate:8000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .api_key("key-b")
                .health_config(no_health_check())
                .build(),
        );
        assert!(replacement.inherit_shared_state_from(old.as_ref()));
        old.abort_background_tasks();

        let rt = replacement.runtime_state().unwrap();
        assert_eq!(rt.tracked_load(), 4);
        rt.set_progress_stamps_for_test(1);
        rt.set_last_contact_for_test(1);

        let progressed_at = now_ms();
        on_token_progress_on(&rt, &old, progressed_at);
        sweep_with(&replacement, DEFAULT_STALL, wedge, DEFAULT_STALE);
        assert_eq!(
            replacement.stall_reason(),
            None,
            "producing streams on an unadopted predecessor must keep replacement from wedging"
        );
        assert!(
            noted_since(progressed_at, rt.token_progress_age()),
            "unadopted predecessor tokens must advance token_progress_age"
        );
        assert!(
            rt.contact_age() >= wedge,
            "unadopted predecessor tokens must not refresh replacement contact_age"
        );

        on_contact_failed_with(&replacement, "primary transport", wedge);
        assert_eq!(replacement.stall_reason(), Some(StallReason::Unreachable));
        assert!(rt.transport_failure_pending());
        on_token_progress_on(&rt, &old, now_ms());
        assert_eq!(
            replacement.stall_reason(),
            Some(StallReason::Unreachable),
            "unadopted predecessor tokens must not lift replacement Unreachable"
        );
        assert!(
            rt.transport_failure_pending(),
            "unadopted predecessor tokens must not clear replacement transport_failed"
        );

        on_contact(&replacement);
        assert_eq!(replacement.stall_reason(), None);
        rt.set_last_contact_for_test(1);
        let same_ms = now_ms();
        on_token_progress_on(&rt, &old, same_ms);
        on_token_progress_on(&rt, &replacement, same_ms);
        assert!(
            noted_since(same_ms, rt.contact_age()),
            "live replacement token in the same millisecond must still refresh contact_age"
        );

        rt.set_progress_stamps_for_test(1);
        sweep_with(&replacement, DEFAULT_STALL, wedge, DEFAULT_STALE);
        assert_eq!(
            replacement.stall_reason(),
            Some(StallReason::Wedged),
            "once old streams actually stall, sweep still marks replacement Wedged"
        );
    }

    #[test]
    fn queued_transport_failure_superseded_by_passing_probe_does_not_overwrite_recovery() {
        use std::sync::atomic::AtomicUsize;

        let stall = Duration::from_secs(1);
        let elapsed = Duration::from_millis(now_ms());
        thread::sleep((stall + Duration::from_millis(10)).saturating_sub(elapsed));

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-lock-order:8000")
                .health_config(no_health_check())
                .build(),
        );
        let rt = w.runtime_state().unwrap();

        let wait_until = |cond: &dyn Fn() -> bool, what: &str| {
            let deadline = Instant::now() + Duration::from_secs(2);
            while !cond() {
                assert!(Instant::now() < deadline, "timed out waiting for {what}");
                thread::yield_now();
            }
        };

        let liveness = rt.liveness_lock();
        let w_fail = Arc::clone(&w);
        let fail_thread = thread::spawn(move || {
            on_contact_failed_with(&w_fail, "load poll", stall);
        });
        wait_until(&|| rt.failure_queued_for_test(), "queued contact failure");

        on_probe_passed(&w);
        assert!(!rt.transport_failure_pending());
        drop(liveness);
        fail_thread.join().unwrap();

        assert!(
            !rt.transport_failure_pending(),
            "superseded failure queued behind liveness_lock must not re-set transport_failed"
        );
        assert_eq!(w.stall_reason(), None);

        rt.set_last_contact_for_test(1);
        sweep_with(&w, stall, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            None,
            "idle sweep after superseded failure must not mark worker Unreachable"
        );

        rt.set_last_contact_for_test(1);
        let liveness = rt.liveness_lock();
        let w_fail = Arc::clone(&w);
        let fail_thread = thread::spawn(move || {
            on_contact_failed_with(&w_fail, "load poll", stall);
        });
        wait_until(
            &|| rt.failure_queued_for_test(),
            "queued stale-contact failure",
        );
        on_probe_passed(&w);
        drop(liveness);
        fail_thread.join().unwrap();
        assert!(!rt.transport_failure_pending());
        assert_eq!(w.stall_reason(), None);

        let same_ms = now_ms();
        on_token_progress_on(&rt, &w, same_ms);
        let liveness = rt.liveness_lock();
        let w_fail = Arc::clone(&w);
        let fail_thread = thread::spawn(move || {
            on_contact_failed_with(&w_fail, "load poll", stall);
        });
        wait_until(
            &|| rt.failure_queued_for_test(),
            "queued failure before same-ms token",
        );
        on_token_progress_on(&rt, &w, same_ms);
        drop(liveness);
        fail_thread.join().unwrap();
        assert!(
            !rt.transport_failure_pending(),
            "same-millisecond token progress must supersede a queued contact failure"
        );

        rt.set_last_contact_for_test(1);
        on_contact_failed_with(&w, "load poll", stall);
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(rt.transport_failure_pending());
        let liveness = rt.liveness_lock();
        let w_fail = Arc::clone(&w);
        let fail_thread = thread::spawn(move || {
            on_contact_failed_with(&w_fail, "load poll", stall);
        });
        wait_until(
            &|| rt.failure_queued_for_test(),
            "queued failure on Unreachable worker",
        );
        let w_probe = Arc::clone(&w);
        let probe_thread = thread::spawn(move || {
            on_probe_passed(&w_probe);
        });
        wait_until(
            &|| !rt.transport_failure_pending(),
            "passing probe note_contact before lock release",
        );
        drop(liveness);
        fail_thread.join().unwrap();
        probe_thread.join().unwrap();
        assert_eq!(w.stall_reason(), None);
        assert!(!rt.transport_failure_pending());

        on_probe_passed(&w);
        on_contact_failed_with(&w, "load poll", stall);
        assert!(
            rt.transport_failure_pending(),
            "a newer failure after a passing probe must still arm transport_failed"
        );
        rt.set_last_contact_for_test(1);
        sweep_with(&w, stall, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "idle sweep after a non-superseded failure must still mark Unreachable"
        );
        on_probe_passed(&w);
        assert_eq!(w.stall_reason(), None);

        let rounds = 2_000;
        let phase = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicUsize::new(0));
        let (wf, pf, df) = (Arc::clone(&w), Arc::clone(&phase), Arc::clone(&done));
        let fail_worker = thread::spawn(move || {
            for r in 1..=rounds {
                while pf.load(Ordering::Acquire) != r {
                    std::hint::spin_loop();
                }
                for _ in 0..(r % 16) {
                    std::hint::spin_loop();
                }
                on_contact_failed_with(&wf, "load poll", stall);
                df.fetch_add(1, Ordering::Release);
            }
        });
        let (wp, pp, dp) = (Arc::clone(&w), Arc::clone(&phase), Arc::clone(&done));
        let prober = thread::spawn(move || {
            for r in 1..=rounds {
                while pp.load(Ordering::Acquire) != r {
                    std::hint::spin_loop();
                }
                for _ in 0..((rounds - r) % 16) {
                    std::hint::spin_loop();
                }
                on_probe_passed(&wp);
                dp.fetch_add(1, Ordering::Release);
            }
        });
        let mut checked = 0usize;
        for round in 1..=rounds {
            on_probe_passed(&w);
            rt.set_last_contact_for_test(1);
            let round_start = now_ms();
            done.store(0, Ordering::Release);
            phase.store(round, Ordering::Release);
            while done.load(Ordering::Acquire) != 2 {
                std::hint::spin_loop();
            }
            if Duration::from_millis(now_ms().saturating_sub(round_start)) < stall {
                checked += 1;
                assert_eq!(
                    w.stall_reason(),
                    None,
                    "round {round}: concurrent contact failure must not strand Unreachable past passing probe"
                );
            }
        }
        assert!(
            checked >= rounds / 2,
            "too few rounds completed within the {stall:?} window ({checked}/{rounds})"
        );
        fail_worker.join().unwrap();
        prober.join().unwrap();
    }

    #[test]
    fn different_engine_replacement_ignores_old_streams_token_progress_for_wedge_detection() {
        use crate::worker::{ConnectionMode, RuntimeType, WorkerSpec};

        let wedge = Duration::from_secs(1);
        let elapsed = Duration::from_millis(now_ms());
        thread::sleep((wedge + Duration::from_millis(10)).saturating_sub(elapsed));

        let build = |url: &str, engine: &str, runtime_type: RuntimeType, key: &str| {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = runtime_type;
            spec.dp_base_url = Some(engine.to_string());
            spec.api_key = Some(key.to_string());
            Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            ) as Arc<dyn Worker>
        };

        // Same engine identity (API-key rotation): preserves activity, output tickets, and progress.
        let old_key = build(
            "grpc://w-id-key:8000",
            "grpc://eng-a:8000",
            RuntimeType::Sglang,
            "k1",
        );
        tracked_pile(&old_key, 4);
        old_key.runtime_state().unwrap().note_output_started();
        let rotated = build(
            "grpc://w-id-key:8000",
            "grpc://eng-a:8000",
            RuntimeType::Sglang,
            "k2",
        );
        assert!(rotated.inherit_shared_state_from(old_key.as_ref()));
        old_key.abort_background_tasks();
        let rt_key = rotated.runtime_state().unwrap();
        assert_eq!(rt_key.tracked_load(), 4);
        assert!(rotated.output_silence().is_some());
        rt_key.set_progress_stamps_for_test(1);
        rt_key.set_last_contact_for_test(1);
        let key_at = now_ms();
        on_token_progress_on(&rt_key, &old_key, key_at);
        sweep_with(&rotated, DEFAULT_STALL, wedge, DEFAULT_STALE);
        assert_eq!(
            rotated.stall_reason(),
            None,
            "same-engine key rotation must keep predecessor token progress"
        );
        assert!(noted_since(key_at, rt_key.token_progress_age()));
        assert!(rt_key.contact_age() >= wedge);
        rt_key.note_output_ended();
        assert!(rotated.output_silence().is_none());

        // Different backend address: old streams never wedge or implicate an idle replacement.
        let old_addr = build(
            "grpc://w-id-addr:8000",
            "grpc://eng-a:8000",
            RuntimeType::Sglang,
            "k1",
        );
        tracked_pile(&old_addr, 4);
        old_addr.runtime_state().unwrap().note_output_started();
        let moved = build(
            "grpc://w-id-addr:8000",
            "grpc://eng-b:8000",
            RuntimeType::Sglang,
            "k1",
        );
        assert!(moved.inherit_shared_state_from(old_addr.as_ref()));
        old_addr.abort_background_tasks();
        let rt_moved = moved.runtime_state().unwrap();
        assert_eq!(
            rt_moved.tracked_load(),
            0,
            "different-engine replacement must not inherit predecessor tracked pile"
        );
        assert!(
            moved.output_silence().is_none(),
            "different-engine replacement must not inherit predecessor output ticket"
        );
        rt_moved.set_progress_stamps_for_test(1);
        rt_moved.set_last_contact_for_test(1);
        on_token_progress_on(&rt_moved, &old_addr, now_ms());
        assert!(
            rt_moved.token_progress_age() >= wedge,
            "tokens from a different backend address must not refresh replacement token_progress_age"
        );
        sweep_with(&moved, DEFAULT_STALL, wedge, DEFAULT_STALE);
        assert_eq!(
            moved.stall_reason(),
            None,
            "productive streams on a retired different-engine worker must never wedge an idle replacement"
        );

        let first_at = now_ms();
        tracked_pile(&moved, 1);
        moved.engine_activity().unwrap().note_output_started();
        assert_eq!(rt_moved.tracked_load(), 1);
        assert!(moved.output_silence().is_some());
        assert!(
            noted_since(first_at, rt_moved.token_progress_age()),
            "replacement first stream must restart the busy clock"
        );
        for _ in 0..4 {
            old_addr.engine_activity().unwrap().note_tracked_ended();
            old_addr.decrement_load();
        }
        old_addr.engine_activity().unwrap().note_output_ended();
        assert_eq!(
            rt_moved.tracked_load(),
            1,
            "old engine completions must not disturb replacement tracked load"
        );
        assert!(
            moved.output_silence().is_some(),
            "old engine output drop must not disturb replacement output ticket"
        );
        assert!(
            noted_since(first_at, rt_moved.token_progress_age()),
            "old engine completions must not clear replacement busy clock"
        );
        moved.engine_activity().unwrap().note_output_ended();

        tracked_pile(&moved, 3);
        rt_moved.set_progress_stamps_for_test(1);
        on_token_progress_on(&rt_moved, &old_addr, now_ms());
        assert!(rt_moved.token_progress_age() >= wedge);
        sweep_with(&moved, DEFAULT_STALL, wedge, DEFAULT_STALE);
        assert_eq!(
            moved.stall_reason(),
            Some(StallReason::Wedged),
            "frozen replacement with its own pile must still be detected as Wedged"
        );
        on_token_progress_on(&rt_moved, &moved, now_ms());
        assert_eq!(moved.stall_reason(), None);

        // Different runtime type: old streams neither wedge an idle replacement nor mask its own wedge.
        let old_rt = build(
            "grpc://w-id-rt:8000",
            "grpc://eng-c:8000",
            RuntimeType::Sglang,
            "k1",
        );
        tracked_pile(&old_rt, 4);
        old_rt.runtime_state().unwrap().note_output_started();
        let retyped = build(
            "grpc://w-id-rt:8000",
            "grpc://eng-c:8000",
            RuntimeType::Vllm,
            "k1",
        );
        assert!(retyped.inherit_shared_state_from(old_rt.as_ref()));
        old_rt.abort_background_tasks();
        let rt_retyped = retyped.runtime_state().unwrap();
        assert_eq!(rt_retyped.tracked_load(), 0);
        assert!(retyped.output_silence().is_none());
        rt_retyped.set_progress_stamps_for_test(1);
        rt_retyped.set_last_contact_for_test(1);
        on_token_progress_on(&rt_retyped, &old_rt, now_ms());
        assert!(
            rt_retyped.token_progress_age() >= wedge,
            "tokens from a different runtime type must not refresh replacement token_progress_age"
        );
        sweep_with(&retyped, DEFAULT_STALL, wedge, DEFAULT_STALE);
        assert_eq!(retyped.stall_reason(), None);

        tracked_pile(&retyped, 4);
        rt_retyped.set_progress_stamps_for_test(1);
        on_token_progress_on(&rt_retyped, &old_rt, now_ms());
        sweep_with(&retyped, DEFAULT_STALL, wedge, DEFAULT_STALE);
        assert_eq!(
            retyped.stall_reason(),
            Some(StallReason::Wedged),
            "frozen replacement with a new runtime type must be detected as Wedged"
        );
    }

    #[test]
    fn recovery_token_recovers_unreachable_after_concurrent_sweep_flips_wedged() {
        use std::sync::mpsc as std_mpsc;

        use crate::health::circuit_breaker::CircuitState;

        let stall = Duration::from_secs(1);
        let elapsed = Duration::from_millis(now_ms());
        thread::sleep((stall + Duration::from_millis(10)).saturating_sub(elapsed));

        let (tx, mut rx) = mpsc::unbounded_channel();
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-token-sweep-flip:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..Default::default()
                })
                .connect_signal_tx(tx)
                .build(),
        );
        let rt = w.runtime_state().unwrap();
        let wait_until = |cond: &dyn Fn() -> bool, what: &str| {
            let deadline = Instant::now() + Duration::from_secs(2);
            while !cond() {
                assert!(Instant::now() < deadline, "timed out waiting for {what}");
                thread::yield_now();
            }
        };

        // Sweep selects Unreachable under liveness_lock before token records contact and blocks on lock.
        w.set_status(WorkerStatus::NotReady);
        w.record_circuit_breaker_outcome(false);
        assert_eq!(w.circuit_breaker_state(), CircuitState::Open);
        w.set_stall(Some(StallReason::Wedged));
        rt.note_transport_failure();
        rt.set_last_contact_for_test(1);
        while rx.try_recv().is_ok() {}

        let (selected_tx, selected_rx) = std_mpsc::channel();
        let (resume_tx, resume_rx) = std_mpsc::channel();
        let w_sweep = Arc::clone(&w);
        let sweep_thread = thread::spawn(move || {
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |point| {
                    if point == LivenessHook::SweepSelectedUnreachable {
                        selected_tx.send(()).unwrap();
                        resume_rx.recv().unwrap();
                    }
                }));
            });
            sweep_with(&w_sweep, stall, DEFAULT_WEDGE, DEFAULT_STALE);
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        selected_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("sweep selected Unreachable before flipping Wedged");
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));

        let (token_at_lock_tx, token_at_lock_rx) = std_mpsc::channel();
        let (rt_tok, w_tok) = (Arc::clone(&rt), Arc::clone(&w));
        let token_thread = thread::spawn(move || {
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |point| {
                    if point == LivenessHook::TokenBeforeLivenessLock {
                        token_at_lock_tx.send(()).unwrap();
                    }
                }));
            });
            on_token_progress_on(&rt_tok, &w_tok, now_ms());
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        token_at_lock_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("token recorded contact and reached liveness_lock while still Wedged");
        assert!(!rt.transport_failure_pending());
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));

        resume_tx.send(()).unwrap();
        sweep_thread.join().unwrap();
        token_thread.join().unwrap();

        assert_eq!(
            w.stall_reason(),
            None,
            "token must still recover Unreachable when a concurrent sweep flips Wedged -> Unreachable"
        );
        assert!(!rt.transport_failure_pending());
        assert_eq!(
            w.circuit_breaker_state(),
            CircuitState::Closed,
            "Unreachable recovery must reset open breaker"
        );
        let mut saw_connected = false;
        while let Ok(sig) = rx.try_recv() {
            if matches!(sig, WorkerSignal::Connected(_)) {
                saw_connected = true;
            }
        }
        assert!(
            saw_connected,
            "Unreachable recovery for a demoted worker must signal Connected"
        );

        // If a newer disconnect queues after token contact during the same sweep, keep Unreachable.
        w.record_circuit_breaker_outcome(false);
        assert_eq!(w.circuit_breaker_state(), CircuitState::Open);
        w.set_stall(Some(StallReason::Wedged));
        rt.note_transport_failure();
        rt.set_last_contact_for_test(1);

        let (selected_tx, selected_rx) = std_mpsc::channel();
        let (resume_tx, resume_rx) = std_mpsc::channel();
        let w_sweep = Arc::clone(&w);
        let sweep_thread = thread::spawn(move || {
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |point| {
                    if point == LivenessHook::SweepSelectedUnreachable {
                        selected_tx.send(()).unwrap();
                        resume_rx.recv().unwrap();
                    }
                }));
            });
            sweep_with(&w_sweep, stall, DEFAULT_WEDGE, DEFAULT_STALE);
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        selected_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("sweep selected Unreachable on second flip");

        let (token_at_lock_tx, token_at_lock_rx) = std_mpsc::channel();
        let (rt_tok, w_tok) = (Arc::clone(&rt), Arc::clone(&w));
        let token_thread = thread::spawn(move || {
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |point| {
                    if point == LivenessHook::TokenBeforeLivenessLock {
                        token_at_lock_tx.send(()).unwrap();
                    }
                }));
            });
            on_token_progress_on(&rt_tok, &w_tok, now_ms());
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        token_at_lock_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("token recorded contact and reached liveness_lock before newer disconnect");
        assert!(!rt.transport_failure_pending());

        let w_fail = Arc::clone(&w);
        let fail_thread = thread::spawn(move || {
            on_contact_failed_with(&w_fail, "primary transport", stall);
        });
        wait_until(
            &|| rt.failure_queued_for_test(),
            "newer disconnect queued after token contact",
        );

        resume_tx.send(()).unwrap();
        sweep_thread.join().unwrap();
        token_thread.join().unwrap();
        fail_thread.join().unwrap();

        assert!(
            rt.transport_failure_pending(),
            "newer disconnect queued during Wedged -> Unreachable flip must remain pending"
        );
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "token must not clear Unreachable when a newer disconnect is pending"
        );
        assert_eq!(w.circuit_breaker_state(), CircuitState::Open);
    }

    #[test]
    fn recovery_token_does_not_discard_disconnect_queued_during_locked_recovery() {
        let stall = Duration::from_secs(1);
        let elapsed = Duration::from_millis(now_ms());
        thread::sleep((stall + Duration::from_millis(10)).saturating_sub(elapsed));

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-token-recover-disconnect:8000")
                .health_config(no_health_check())
                .build(),
        );
        let rt = w.runtime_state().unwrap();

        let wait_until = |cond: &dyn Fn() -> bool, what: &str| {
            let deadline = Instant::now() + Duration::from_secs(2);
            while !cond() {
                assert!(Instant::now() < deadline, "timed out waiting for {what}");
                thread::yield_now();
            }
        };

        // Disconnect queued while locked recovery holds `liveness_lock` (paused on `publish_lock`).
        rt.set_last_contact_for_test(1);
        on_contact_failed_with(&w, "primary transport", stall);
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(rt.transport_failure_pending());

        let publish = rt.publish_lock();
        let (rt_tok, w_tok) = (Arc::clone(&rt), Arc::clone(&w));
        let token_thread = thread::spawn(move || {
            on_token_progress_on(&rt_tok, &w_tok, now_ms());
        });
        wait_until(
            &|| rt.stall_reason().is_none(),
            "recovery token clearing stall under liveness_lock",
        );

        let w_fail = Arc::clone(&w);
        let fail_thread = thread::spawn(move || {
            on_contact_failed_with(&w_fail, "primary transport", stall);
        });
        wait_until(
            &|| rt.failure_queued_for_test(),
            "disconnect queued behind locked recovery",
        );

        drop(publish);
        token_thread.join().unwrap();
        fail_thread.join().unwrap();

        assert!(
            rt.transport_failure_pending(),
            "a single recovery token must not advance contact epoch twice and discard a disconnect queued during recovery"
        );
        rt.set_last_contact_for_test(1);
        sweep_with(&w, stall, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "idle sweep after a disconnect queued during recovery must re-arm Unreachable"
        );

        // Disconnect queued right after token contact while both wait for `liveness_lock`.
        assert!(rt.transport_failure_pending());
        let liveness = rt.liveness_lock();
        let (rt_tok, w_tok) = (Arc::clone(&rt), Arc::clone(&w));
        let token_thread = thread::spawn(move || {
            on_token_progress_on(&rt_tok, &w_tok, now_ms());
        });
        wait_until(
            &|| !rt.transport_failure_pending(),
            "recovery token recording contact once",
        );
        let w_fail = Arc::clone(&w);
        let fail_thread = thread::spawn(move || {
            on_contact_failed_with(&w_fail, "primary transport", stall);
        });
        wait_until(
            &|| rt.failure_queued_for_test(),
            "disconnect queued behind token recovery",
        );
        drop(liveness);
        token_thread.join().unwrap();
        fail_thread.join().unwrap();

        assert!(
            rt.transport_failure_pending(),
            "disconnect observed after token contact must remain pending"
        );
        rt.set_last_contact_for_test(1);
        sweep_with(&w, stall, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
    }

    #[test]
    fn superseded_provisional_unreachable_serializes_with_publish_lock() {
        use crate::runtime::PublishedRouting;

        let stall = Duration::from_secs(1);
        let elapsed = Duration::from_millis(now_ms());
        thread::sleep((stall + Duration::from_millis(10)).saturating_sub(elapsed));

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-provisional-publish:8000")
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let rt = w.runtime_state().unwrap();
        assert_eq!(rt.published_routing(), PublishedRouting::Available);

        rt.set_last_contact_for_test(1);
        let publish = rt.publish_lock();
        let w_fail = Arc::clone(&w);
        let fail_thread = thread::spawn(move || {
            on_contact_failed_with(&w_fail, "load poll", stall);
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while !rt.transport_failure_pending() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for failure to commit pending bit"
            );
            thread::yield_now();
        }
        let mut saw_under_publish = None;
        for _ in 0..1_000 {
            if let Some(reason) = rt.stall_reason() {
                saw_under_publish = Some(reason);
                break;
            }
            thread::yield_now();
        }
        if saw_under_publish.is_none() {
            on_probe_passed(&w);
        }
        drop(publish);
        fail_thread.join().unwrap();

        assert_eq!(
            saw_under_publish, None,
            "provisional Unreachable store must serialize with publish_lock so no concurrent publisher observes it"
        );
        assert_eq!(w.stall_reason(), None);
        assert!(!rt.transport_failure_pending());
        assert_eq!(rt.published_routing(), PublishedRouting::Available);
    }

    fn tracked_pile(w: &Arc<dyn Worker>, n: usize) {
        for _ in 0..n {
            w.increment_load();
            w.engine_activity().unwrap().note_tracked_started();
        }
    }

    #[test]
    fn an_untracked_pile_is_never_a_wedge() {
        let w = worker();
        for _ in 0..4 {
            w.increment_load();
        }
        thread::sleep(Duration::from_millis(5));
        sweep_with(&w, DEFAULT_STALL, Duration::from_millis(1), DEFAULT_STALE);
        assert!(w.stall_reason().is_none(), "no signal, no pile, no veto");
        on_load_report_with(&w, 8, None, false, None, Duration::from_millis(1));
        assert!(
            w.stall_reason().is_none(),
            "a waiting queue without tracked requests is not a wedge either"
        );
        assert_eq!(w.runtime_state().unwrap().tracked_load(), 0);
    }

    #[test]
    fn a_tracked_pile_without_progress_is_a_wedge_until_a_response() {
        let w = worker();
        tracked_pile(&w, 4);
        thread::sleep(Duration::from_millis(5));
        sweep_with(&w, DEFAULT_STALL, Duration::from_millis(1), DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "four streams and no response past the bound"
        );
        on_token_progress(&w);
        assert!(w.stall_reason().is_none(), "a response clears it");
        for _ in 0..4 {
            w.runtime_state().unwrap().note_tracked_ended();
            w.decrement_load();
        }
        assert_eq!(w.runtime_state().unwrap().tracked_load(), 0);
    }

    #[test]
    fn a_silent_pile_is_a_wedge_while_the_worker_still_answers_its_probes() {
        let w = worker();
        tracked_pile(&w, 4);
        thread::sleep(Duration::from_millis(30));
        on_probe_passed(&w);
        sweep_with(&w, DEFAULT_STALL, Duration::from_millis(20), DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "a probe that passed is contact, not progress: the pile's silence stands"
        );
    }

    #[test]
    fn a_completion_inside_the_bound_keeps_a_waiting_pile_routable() {
        let w = worker();
        tracked_pile(&w, 4);
        thread::sleep(Duration::from_millis(5));
        let progressed_at = now_ms();
        on_token_progress(&w);
        sweep_with(&w, DEFAULT_STALL, DEFAULT_WEDGE, DEFAULT_STALE);
        assert!(
            noted_since(
                progressed_at,
                w.runtime_state().unwrap().token_progress_age()
            ),
            "finishing work is progress, whatever the request's shape"
        );
        assert!(w.stall_reason().is_none(), "and the pile stays routable");
        thread::sleep(Duration::from_millis(55));
        sweep_with(&w, DEFAULT_STALL, Duration::from_millis(50), DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "and without a completion inside the bound the pile is a wedge"
        );
    }

    #[test]
    fn the_wedged_clock_starts_with_the_first_tracked_request() {
        // The clock's first millisecond is `busy_since`'s idle marker (a zero stamp reads as "never
        // busy"), so let the clock tick before building the worker.
        let _ = now_ms();
        thread::sleep(Duration::from_millis(2));
        let w = worker();
        w.increment_load();
        thread::sleep(Duration::from_millis(15));
        assert!(w.runtime_state().unwrap().token_progress_age() >= Duration::from_millis(15));
        let tracked_at = now_ms();
        w.increment_load();
        w.runtime_state().unwrap().note_tracked_started();
        assert!(
            noted_since(tracked_at, w.runtime_state().unwrap().token_progress_age()),
            "the clock restarted with the tracked run"
        );
    }

    #[test]
    fn a_zero_wedge_threshold_turns_the_rule_off() {
        let w = worker();
        tracked_pile(&w, 4);
        thread::sleep(Duration::from_millis(5));
        sweep_with(&w, DEFAULT_STALL, Duration::ZERO, DEFAULT_STALE);
        assert!(w.stall_reason().is_none(), "--worker-wedge-secs 0");
        on_load_report_with(&w, 8, None, false, None, Duration::ZERO);
        assert!(w.stall_reason().is_none());
        assert!(
            wedged_by_pile(4, 4, Duration::from_millis(5), Duration::ZERO),
            "the bare predicate would fire at once: the guard is in the callers"
        );
    }

    #[test]
    fn a_transport_failure_turns_a_silent_wedged_worker_unreachable_and_contact_clears_it() {
        let w = worker();
        tracked_pile(&w, 4);
        set(
            &w,
            w.runtime_state().as_deref(),
            Some(StallReason::Wedged),
            "test",
        );
        on_contact_failed_with(&w, "kv stream", Duration::from_secs(600));
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "heard from within the threshold: remembered, the wedge stands"
        );
        assert!(w.runtime_state().unwrap().transport_failure_pending());
        thread::sleep(Duration::from_millis(5));
        on_contact_failed_with(&w, "kv stream", Duration::from_millis(1));
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "silent past the threshold: the pile's connection is gone"
        );
        on_contact(&w);
        assert!(
            w.stall_reason().is_none(),
            "the first contact is the return"
        );
        assert!(w.circuit_breaker_can_execute(), "with the breaker closed");
    }

    #[test]
    fn the_sweep_turns_a_wedged_worker_unreachable_once_silent_after_a_failure() {
        let w = worker();
        tracked_pile(&w, 4);
        set(
            &w,
            w.runtime_state().as_deref(),
            Some(StallReason::Wedged),
            "test",
        );
        on_contact_failed_with(&w, "load poll", Duration::from_secs(600));
        sweep_with(&w, Duration::from_secs(600), DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "not silent for the threshold yet"
        );
        thread::sleep(Duration::from_millis(5));
        sweep_with(&w, Duration::from_millis(1), DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        on_contact(&w);
        assert!(w.stall_reason().is_none());
    }

    #[test]
    fn the_sweep_clears_a_wedged_veto_once_the_pile_is_gone_and_a_new_pile_re_arms_it() {
        let w = worker();
        tracked_pile(&w, 4);
        set(
            &w,
            w.runtime_state().as_deref(),
            Some(StallReason::Wedged),
            "test",
        );
        sweep(&w);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged), "still piled");
        for _ in 0..4 {
            w.runtime_state().unwrap().note_tracked_ended();
            w.decrement_load();
        }
        assert!(!w.runtime_state().unwrap().transport_failure_pending());
        sweep(&w);
        assert!(
            w.stall_reason().is_none(),
            "nothing in flight: the evidence is gone"
        );
        tracked_pile(&w, 4);
        thread::sleep(Duration::from_millis(5));
        sweep_with(&w, DEFAULT_STALL, Duration::from_millis(1), DEFAULT_STALE);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged), "re-armed");
    }

    #[test]
    fn a_wedged_veto_survives_polls_and_ends_with_progress() {
        let w = worker();
        set(
            &w,
            w.runtime_state().as_deref(),
            Some(StallReason::Wedged),
            "test",
        );
        on_contact(&w);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "answering a poll is not progress"
        );
        on_token_progress(&w);
        assert!(w.stall_reason().is_none());
    }

    #[test]
    fn warm_up_ends_with_time_or_blocks_and_slices_by_share() {
        let warmup = DEFAULT_WARMUP;
        let s = Duration::from_secs;
        assert!(warmup.applies(s(10), None, 0, 0), "never indexed");
        assert!(warmup.applies(s(10), Some(100), 100, 100));
        assert!(!warmup.applies(s(61), Some(100), 100, 100), "too old");
        assert!(
            !warmup.applies(s(10), Some(2048), 2048, 2048),
            "warm already"
        );
        assert_eq!(warmup.period(), 4);
        let off = Warmup {
            share: 0.0,
            ..warmup
        };
        assert!(!off.applies(Duration::ZERO, None, 0, 0));
        assert_eq!(off.period(), u64::MAX);
    }

    #[test]
    fn a_worker_emptied_by_a_resync_is_thin_until_it_regrows() {
        let warmup = DEFAULT_WARMUP;
        let old = Duration::from_secs(3_600);
        assert!(warmup.is_thin(180, 30_000));
        assert!(
            warmup.applies(old, Some(180), 180, 30_000),
            "emptied: thin, 180 blocks regrown"
        );
        assert!(warmup.applies(old, Some(0), 0, 30_000), "empty outright");
        assert!(
            warmup.applies(old, Some(1_765), 1_765, 32_767),
            "regrown past the warm-up blocks but still thin: served on"
        );
        assert!(
            warmup.applies(old, Some(16_383), 16_383, 32_767),
            "thin until the ratio"
        );
        assert!(
            !warmup.applies(old, Some(16_384), 16_384, 32_767),
            "at the ratio it is back to affinity"
        );
        assert!(
            !warmup.applies(old, Some(0), 20_000, 30_000),
            "two thirds of the fleet's level is not thin at a half"
        );
        assert!(
            warmup.applies(Duration::from_secs(10), Some(2_000), 2_000, 30_000),
            "a young worker in an old fleet is served past its first blocks while thin"
        );
        assert!(
            !warmup.applies(Duration::from_secs(10), Some(2_000), 2_000, 2_000),
            "the cap bounds the age rule: warm at the fleet's level"
        );
        assert!(
            !warmup.applies(old, None, 0, 0),
            "an empty fleet has no level: the age rule alone, and this worker is old"
        );
        assert!(
            !warmup.applies(old, Some(0), 0, 100),
            "a fleet holding less than the warm-up blocks is not worth catching up to"
        );
        assert!(
            warmup.applies(old, Some(0), 0, 1_024),
            "at the warm-up blocks it is"
        );
        let age_only = Warmup {
            thin_ratio: 0.0,
            ..warmup
        };
        assert!(
            !age_only.applies(old, Some(0), 0, 30_000),
            "thin_ratio 0 keeps the age rule alone"
        );
    }

    #[test]
    fn re_admission_restarts_the_warm_up_clock() {
        let w = worker();
        thread::sleep(Duration::from_millis(20));
        set(
            &w,
            w.runtime_state().as_deref(),
            Some(StallReason::Unreachable),
            "test",
        );
        let cleared_at = now_ms();
        on_contact(&w);
        assert!(
            noted_since(cleared_at, w.admitted_age()),
            "cleared veto counts as an admission"
        );
    }

    fn connected(rx: &mut mpsc::UnboundedReceiver<WorkerSignal>) -> Option<WorkerConnected> {
        loop {
            match rx.try_recv().ok()? {
                WorkerSignal::Connected(connected) => return Some(connected),
                WorkerSignal::LivenessMoved { .. } => {}
            }
        }
    }

    #[test]
    fn a_move_of_the_veto_is_signalled_once_until_the_loop_takes_the_mark() {
        let (w, mut rx) = signalling_worker();
        let runtime = w.runtime_state().expect("a running state");
        let moves = |rx: &mut mpsc::UnboundedReceiver<WorkerSignal>| {
            let mut moves = 0;
            while let Ok(signal) = rx.try_recv() {
                assert!(
                    matches!(&signal, WorkerSignal::LivenessMoved { url } if url == "http://w1:8000"),
                    "{signal:?}"
                );
                moves += 1;
            }
            moves
        };

        set(
            &w,
            Some(runtime.as_ref()),
            Some(StallReason::Unreachable),
            "test",
        );
        set(&w, Some(runtime.as_ref()), None, "test");
        set(
            &w,
            Some(runtime.as_ref()),
            Some(StallReason::Wedged),
            "test",
        );
        assert_eq!(moves(&mut rx), 1, "three moves, one signal waiting");

        runtime.liveness_signal_taken();
        set(
            &w,
            Some(runtime.as_ref()),
            Some(StallReason::Wedged),
            "test",
        );
        assert_eq!(moves(&mut rx), 0);
        set(&w, Some(runtime.as_ref()), None, "test");
        assert_eq!(moves(&mut rx), 1);

        let alone = worker();
        set(
            &alone,
            alone.runtime_state().as_deref(),
            Some(StallReason::Unreachable),
            "test",
        );
        assert!(alone.stall_reason().is_some());
    }

    fn signalling_worker() -> (Arc<dyn Worker>, mpsc::UnboundedReceiver<WorkerSignal>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .connect_signal_tx(tx)
                .build(),
        );
        (w, rx)
    }

    #[test]
    fn contact_asks_for_promotion_only_of_a_worker_that_was_unreachable() {
        let (w, mut rx) = signalling_worker();
        on_contact(&w);
        assert!(
            connected(&mut rx).is_none(),
            "a Ready worker needs no promotion"
        );
        set(
            &w,
            w.runtime_state().as_deref(),
            Some(StallReason::Unreachable),
            "test",
        );
        w.set_status(WorkerStatus::NotReady);
        on_contact(&w);
        assert!(w.stall_reason().is_none());
        let signal =
            connected(&mut rx).expect("a demoted worker back from a transport outage is signalled");
        assert_eq!(signal.url, "http://w1:8000");
        w.set_status(WorkerStatus::NotReady);
        on_contact(&w);
        on_contact(&w);
        assert!(
            connected(&mut rx).is_none(),
            "a reachable transport does not lift a health demotion"
        );
        w.set_status(WorkerStatus::Failed);
        on_contact(&w);
        assert!(connected(&mut rx).is_none(), "nor a Failed one");
    }

    #[test]
    fn a_passing_probe_is_contact_but_never_a_promotion() {
        let (w, mut rx) = signalling_worker();
        set(
            &w,
            w.runtime_state().as_deref(),
            Some(StallReason::Unreachable),
            "test",
        );
        w.set_status(WorkerStatus::NotReady);
        // The proof bounds the age by the time elapsed on the same clock
        // since just before the probe: a contact stamps at or after that
        // read, so the age cannot exceed the elapsed time whatever the
        // scheduling stall between the probe and the read; without a
        // contact the age is the sleep on top of it.
        thread::sleep(Duration::from_millis(15));
        let probed_at = now_ms();
        on_probe_passed(&w);
        // Age first, elapsed second: a stall between the two reads only
        // widens the bound; the other way round it would shrink it.
        let age = w.runtime_state().unwrap().contact_age();
        let elapsed = Duration::from_millis(now_ms() - probed_at);
        assert!(age <= elapsed, "a passing probe is a contact");
        assert!(w.stall_reason().is_none(), "and ends an unreachable veto");
        assert!(
            connected(&mut rx).is_none(),
            "the health state machine promotes at its success threshold, not the probe"
        );
    }

    #[test]
    fn a_failure_right_after_contact_is_a_blip() {
        let w = worker();
        w.runtime_state().unwrap().note_contact();
        on_contact_failed(&w, "test");
        assert!(w.stall_reason().is_none());
        assert!(
            w.runtime_state().unwrap().transport_failure_pending(),
            "but it is remembered for the sweep"
        );
        sweep(&w);
        assert!(
            w.stall_reason().is_none(),
            "the sweep waits for the threshold"
        );
        w.runtime_state().unwrap().note_contact();
        assert!(
            !w.runtime_state().unwrap().transport_failure_pending(),
            "a contact forgets it"
        );
    }

    #[test]
    fn an_engine_that_reports_its_own_silence_is_a_wedge_without_a_pile() {
        let w = worker();
        tracked_pile(&w, 1);
        thread::sleep(Duration::from_millis(5));
        let wedge = Duration::from_millis(1);
        on_load_report_with(&w, 0, None, true, None, wedge);
        assert!(
            w.stall_reason().is_none(),
            "one quiet request alone is not a wedge"
        );
        on_load_report_with(&w, 0, Some(Duration::from_millis(1)), true, None, wedge);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        assert!(w.runtime_state().unwrap().engine_stalled());
        on_load_report_with(&w, 0, Some(Duration::from_millis(2)), true, None, wedge);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged), "no flap");
        on_token_progress(&w);
        assert!(w.stall_reason().is_none(), "progress clears it");
    }

    #[test]
    fn a_cold_worker_on_a_step_reporting_wire_is_judged_from_the_cold_prior() {
        let w = worker();
        tracked_pile(&w, 1);
        assert_eq!(
            w.runtime_state().unwrap().prefill_rate_tps(),
            0,
            "no rate shown yet"
        );
        assert_eq!(
            silence_allowance(
                w.runtime_state().as_deref(),
                DEFAULT_WEDGE,
                Some(2_048),
                true
            ),
            Some(DEFAULT_WEDGE),
            "0.4 s of prefill at the prior is inside the threshold"
        );
        on_load_report_with(
            &w,
            0,
            Some(Duration::from_secs(3)),
            true,
            Some(2_048),
            DEFAULT_WEDGE,
        );
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        let long = worker();
        tracked_pile(&long, 1);
        assert_eq!(
            silence_allowance(
                long.runtime_state().as_deref(),
                DEFAULT_WEDGE,
                Some(150_000),
                true
            ),
            Some(Duration::from_secs(30))
        );
        on_load_report_with(
            &long,
            0,
            Some(Duration::from_secs(3)),
            true,
            Some(150_000),
            DEFAULT_WEDGE,
        );
        assert!(
            long.stall_reason().is_none(),
            "the first step of a long prompt"
        );
        on_load_report_with(
            &long,
            0,
            Some(Duration::from_secs(30)),
            true,
            Some(150_000),
            DEFAULT_WEDGE,
        );
        assert_eq!(long.stall_reason(), Some(StallReason::Wedged));
        let batch_only = worker();
        tracked_pile(&batch_only, 1);
        on_load_report_with(
            &batch_only,
            0,
            Some(Duration::from_secs(3)),
            false,
            Some(2_048),
            DEFAULT_WEDGE,
        );
        assert!(
            batch_only.stall_reason().is_none(),
            "a token-batch wire without a rate gets no verdict"
        );
    }

    #[test]
    fn a_step_reporting_engines_silence_without_a_pending_figure_is_judged_against_the_bare_threshold(
    ) {
        let w = worker();
        tracked_pile(&w, 1);
        w.runtime_state()
            .unwrap()
            .note_prefill_started(128 * 1_152, true);
        assert!(wedge_bound(w.runtime_state().as_deref(), DEFAULT_WEDGE) > Duration::from_secs(10));
        on_load_report_with(
            &w,
            0,
            Some(Duration::from_millis(2_900)),
            true,
            None,
            DEFAULT_WEDGE,
        );
        assert!(w.stall_reason().is_none(), "under the threshold");
        on_load_report_with(
            &w,
            0,
            Some(Duration::from_secs(3)),
            true,
            None,
            DEFAULT_WEDGE,
        );
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        let off = worker();
        tracked_pile(&off, 1);
        on_load_report_with(
            &off,
            0,
            Some(Duration::from_secs(600)),
            true,
            None,
            Duration::ZERO,
        );
        assert!(off.stall_reason().is_none());
        assert!(!engine_stalled(
            Some(Duration::from_secs(600)),
            true,
            Duration::ZERO,
            Some(Duration::ZERO),
            Duration::ZERO
        ));
        assert!(!engine_stalled(
            None,
            true,
            DEFAULT_WEDGE,
            Some(DEFAULT_WEDGE),
            Duration::ZERO
        ));
    }

    #[test]
    fn a_step_reporting_engines_silence_is_judged_against_the_servicers_pending_prefill() {
        let w = worker();
        w.runtime_state()
            .unwrap()
            .note_prefill_started(156_752, false);
        w.runtime_state()
            .unwrap()
            .note_prefill_ended(156_752, false, Some(0));
        assert_eq!(
            w.runtime_state().unwrap().prefill_rate_tps(),
            0,
            "a non-streaming generation times no prefill"
        );
        w.runtime_state()
            .unwrap()
            .note_prefill_started(156_752, false);
        assert!(!w.runtime_state().unwrap().prefill_cold_shape(0));
        let pending = Some(156_752);
        assert_eq!(
            silence_allowance(w.runtime_state().as_deref(), DEFAULT_WEDGE, pending, true),
            Some(Duration::from_millis(31_350))
        );
        for secs in [3, 10, 31] {
            on_load_report_with(
                &w,
                0,
                Some(Duration::from_secs(secs)),
                true,
                pending,
                DEFAULT_WEDGE,
            );
            assert!(
                w.stall_reason().is_none(),
                "{secs} s into the first step of a long prompt"
            );
        }
        on_load_report_with(
            &w,
            0,
            Some(Duration::from_secs(32)),
            true,
            pending,
            DEFAULT_WEDGE,
        );
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "silent past twice the prefill"
        );
        on_load_report_with(&w, 0, Some(Duration::ZERO), true, Some(0), DEFAULT_WEDGE);
        assert!(w.stall_reason().is_none());
        let measured = BasicWorkerBuilder::new("http://w1:8000").build();
        {
            let runtime = measured.runtime.load_full();
            runtime.note_prefill_started_at(20_000, true, 1_000);
            runtime.note_prefill_ended_at(20_000, true, Some(0), 2_000);
            assert_eq!(runtime.prefill_rate_tps(), 20_000);
        }
        let measured: Arc<dyn Worker> = Arc::new(measured);
        assert_eq!(
            silence_allowance(
                measured.runtime_state().as_deref(),
                DEFAULT_WEDGE,
                pending,
                true
            ),
            Some(Duration::from_millis(15_675))
        );
        let frozen = worker();
        frozen
            .runtime_state()
            .unwrap()
            .note_prefill_started(200, false);
        assert_eq!(
            silence_allowance(
                frozen.runtime_state().as_deref(),
                DEFAULT_WEDGE,
                Some(200),
                true
            ),
            Some(DEFAULT_WEDGE)
        );
        on_load_report_with(
            &frozen,
            0,
            Some(Duration::from_millis(2_900)),
            true,
            Some(200),
            DEFAULT_WEDGE,
        );
        assert!(frozen.stall_reason().is_none());
        on_load_report_with(
            &frozen,
            0,
            Some(DEFAULT_WEDGE),
            true,
            Some(200),
            DEFAULT_WEDGE,
        );
        assert_eq!(frozen.stall_reason(), Some(StallReason::Wedged));
        let decoding = worker();
        on_load_report_with(
            &decoding,
            0,
            Some(DEFAULT_WEDGE),
            true,
            Some(0),
            DEFAULT_WEDGE,
        );
        assert_eq!(decoding.stall_reason(), Some(StallReason::Wedged));
        assert_eq!(
            silence_allowance(
                w.runtime_state().as_deref(),
                DEFAULT_WEDGE,
                Some(100_000_000),
                true
            ),
            Some(WEDGE_BOUND_CAP)
        );
    }

    #[test]
    fn a_token_batch_wires_silence_is_judged_against_the_servicers_pending_prefill() {
        let with_backlog = BasicWorkerBuilder::new("http://w1:8000").build();
        let idle = BasicWorkerBuilder::new("http://w1:8000").build();
        for basic in [&with_backlog, &idle] {
            // 2,304 tokens in 1.5 s of busy time: 1,536 tokens/s.
            let runtime = basic.runtime.load_full();
            runtime.note_prefill_started_at(1_152, true, 1_000);
            runtime.note_prefill_ended_at(1_152, true, Some(0), 1_750);
            runtime.note_prefill_started_at(1_152, true, 1_750);
            runtime.note_prefill_ended_at(1_152, true, Some(0), 2_500);
            assert_eq!(runtime.prefill_rate_tps(), 1_536);
        }
        let with_backlog: Arc<dyn Worker> = Arc::new(with_backlog);
        let idle: Arc<dyn Worker> = Arc::new(idle);
        tracked_pile(&with_backlog, 1);
        for _ in 0..16 {
            with_backlog
                .runtime_state()
                .unwrap()
                .note_prefill_started(1_152, true);
        }
        let pending = Some(16 * 1_152);
        assert_eq!(
            silence_allowance(
                idle.runtime_state().as_deref(),
                DEFAULT_WEDGE,
                pending,
                false
            ),
            Some(Duration::from_secs(24))
        );
        for w in [&with_backlog, &idle] {
            on_load_report_with(
                w,
                0,
                Some(Duration::from_secs(3)),
                false,
                pending,
                DEFAULT_WEDGE,
            );
            assert!(w.stall_reason().is_none(), "3 s into a 12 s prefill");
            on_load_report_with(
                w,
                0,
                Some(Duration::from_secs(20)),
                false,
                pending,
                DEFAULT_WEDGE,
            );
            assert!(w.stall_reason().is_none(), "a slow prefill is not a stall");
            on_load_report_with(
                w,
                0,
                Some(Duration::from_secs(24)),
                false,
                pending,
                DEFAULT_WEDGE,
            );
            assert_eq!(
                w.stall_reason(),
                Some(StallReason::Wedged),
                "silent past twice what the prefill could need"
            );
        }
        for _ in 0..16 {
            with_backlog
                .runtime_state()
                .unwrap()
                .note_prefill_ended(1_152, true, Some(0));
        }
        for w in [&with_backlog, &idle] {
            on_token_progress(w);
            assert!(w.stall_reason().is_none());
            on_load_report_with(
                w,
                0,
                Some(Duration::from_millis(2_900)),
                false,
                Some(0),
                DEFAULT_WEDGE,
            );
            assert!(w.stall_reason().is_none());
            on_load_report_with(
                w,
                0,
                Some(Duration::from_secs(3)),
                false,
                Some(0),
                DEFAULT_WEDGE,
            );
            assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        }
        let cold = worker();
        assert_eq!(
            silence_allowance(
                cold.runtime_state().as_deref(),
                DEFAULT_WEDGE,
                pending,
                false
            ),
            None
        );
        on_load_report_with(
            &cold,
            0,
            Some(Duration::from_secs(60)),
            false,
            pending,
            DEFAULT_WEDGE,
        );
        assert!(
            cold.stall_reason().is_none(),
            "no rate shown yet: no verdict"
        );
        let unstreamed = BasicWorkerBuilder::new("http://w1:8000").build();
        {
            let runtime = unstreamed.runtime.load_full();
            runtime.note_prefill_started_at(4_000, false, 1_000);
            runtime.note_prefill_ended_at(4_000, false, Some(0), 31_000);
            assert_eq!(runtime.prefill_rate_tps(), 0);
        }
        let unstreamed: Arc<dyn Worker> = Arc::new(unstreamed);
        assert_eq!(
            silence_allowance(
                unstreamed.runtime_state().as_deref(),
                DEFAULT_WEDGE,
                pending,
                false
            ),
            None
        );
        assert_eq!(
            silence_allowance(idle.runtime_state().as_deref(), DEFAULT_WEDGE, None, false),
            None
        );
        assert!(!engine_stalled(
            Some(Duration::from_secs(60)),
            false,
            DEFAULT_WEDGE,
            None,
            Duration::ZERO
        ));
        assert_eq!(
            silence_allowance(
                idle.runtime_state().as_deref(),
                DEFAULT_WEDGE,
                Some(100_000_000),
                false
            ),
            Some(WEDGE_BOUND_CAP)
        );
    }

    #[test]
    fn a_prompt_longer_than_any_answered_is_given_the_cap_once() {
        let w = worker();
        w.runtime_state().unwrap().note_prefill_started(1_024, true);
        w.runtime_state()
            .unwrap()
            .note_prefill_ended(1_024, true, Some(0));
        assert_eq!(
            wedge_bound(w.runtime_state().as_deref(), DEFAULT_WEDGE),
            DEFAULT_WEDGE,
            "nothing pending"
        );
        tracked_pile(&w, 1);
        w.runtime_state().unwrap().note_prefill_started(8_192, true);
        assert!(w.runtime_state().unwrap().prefill_cold_shape(0));
        assert_eq!(
            wedge_bound(w.runtime_state().as_deref(), DEFAULT_WEDGE),
            COLD_SHAPE_GRACE
        );
        assert_eq!(
            prefill_side_bound_with(&w, 8_192, DEFAULT_WEDGE),
            Some(COLD_SHAPE_GRACE),
            "a prefill side of the new shape"
        );
        assert_eq!(
            prefill_side_bound_with(&w, 512, DEFAULT_WEDGE),
            Some(COLD_SHAPE_GRACE),
            "any side while the worker is on the new shape"
        );
        for secs in [3, 60, 119] {
            on_load_report_with(
                &w,
                0,
                Some(Duration::from_secs(secs)),
                true,
                None,
                DEFAULT_WEDGE,
            );
            assert!(w.stall_reason().is_none(), "{secs} s of silence: building");
        }
        let bound = wedge_bound(w.runtime_state().as_deref(), DEFAULT_WEDGE);
        assert!(!wedged_by_pile(9, 1, Duration::from_secs(119), bound));
        assert!(!wedged_by_queue(9, 4, 0, Duration::from_secs(119), bound));
        assert!(wedged_by_pile(9, 1, COLD_SHAPE_GRACE, bound), "at the cap");
        on_load_report_with(&w, 0, Some(COLD_SHAPE_GRACE), true, None, DEFAULT_WEDGE);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        on_token_progress(&w);
        w.runtime_state()
            .unwrap()
            .note_prefill_ended(8_192, true, Some(0));
        assert!(w.stall_reason().is_none());
        w.runtime_state().unwrap().note_prefill_started(8_192, true);
        assert!(!w.runtime_state().unwrap().prefill_cold_shape(0));
        assert_eq!(
            wedge_bound(w.runtime_state().as_deref(), DEFAULT_WEDGE),
            DEFAULT_WEDGE
        );
        on_load_report_with(&w, 0, Some(DEFAULT_WEDGE), true, None, DEFAULT_WEDGE);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged), "once");
        let allowance = Some(Duration::from_secs(24));
        assert!(!engine_stalled(
            Some(Duration::from_secs(60)),
            false,
            DEFAULT_WEDGE,
            allowance,
            COLD_SHAPE_GRACE
        ));
        assert!(engine_stalled(
            Some(COLD_SHAPE_GRACE),
            false,
            DEFAULT_WEDGE,
            allowance,
            COLD_SHAPE_GRACE
        ));
        assert!(!engine_stalled(
            Some(Duration::from_secs(600)),
            false,
            DEFAULT_WEDGE,
            None,
            COLD_SHAPE_GRACE
        ));
        let long = worker();
        long.runtime_state()
            .unwrap()
            .note_prefill_started(1_024, true);
        long.runtime_state()
            .unwrap()
            .note_prefill_ended(1_024, true, Some(0));
        long.runtime_state()
            .unwrap()
            .note_prefill_started(8_192, true);
        assert_eq!(
            wedge_bound(long.runtime_state().as_deref(), Duration::from_secs(600)),
            Duration::from_secs(600)
        );
    }

    #[test]
    fn a_worker_that_has_answered_nothing_gets_no_grace() {
        let w = worker();
        tracked_pile(&w, 1);
        w.runtime_state().unwrap().note_prefill_started(8_192, true);
        assert!(!w.runtime_state().unwrap().prefill_cold_shape(0));
        assert_eq!(
            wedge_bound(w.runtime_state().as_deref(), DEFAULT_WEDGE),
            DEFAULT_WEDGE
        );
        assert_eq!(
            prefill_side_bound_with(&w, 8_192, DEFAULT_WEDGE),
            Some(Duration::from_millis(3_276)),
            "no grace: twice the 1.6 s its prompt takes behind the pending one at the cold prior"
        );
        on_load_report_with(&w, 0, Some(DEFAULT_WEDGE), true, None, DEFAULT_WEDGE);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
    }

    /// The prefill side of a request whose embeddings come from an encode
    /// worker has the encoder's forward and the transfer in front of its
    /// first response, work the worker's plain books never see; its first
    /// encoded prompt (e.g., 95 tokens) keeps the cold-shape grace even after
    /// plain text answers, until an encoded prefill answers, after which it is
    /// judged as a plain side is (including the cold-shape grace for a longer
    /// prompt such as the first video prompt, 1,162 tokens).
    #[test]
    fn a_prefill_side_behind_an_encode_worker_gets_the_grace_until_its_worker_has_answered() {
        let w = worker();
        assert_eq!(
            prefill_side_bound_with(&w, 95, DEFAULT_WEDGE),
            Some(DEFAULT_WEDGE),
            "a plain side on a worker that has answered nothing: the threshold"
        );
        assert_eq!(
            prefill_side_bound_behind_encode_with(&w, 95, DEFAULT_WEDGE),
            Some(COLD_SHAPE_GRACE),
            "behind an encode worker: the grace"
        );
        assert_eq!(
            prefill_side_bound_behind_encode_with(&w, 95, Duration::from_secs(600)),
            Some(Duration::from_secs(600)),
            "a longer configured threshold stands"
        );
        assert_eq!(
            prefill_side_bound_behind_encode_with(&w, 95, Duration::ZERO),
            None,
            "a zero threshold turns the bound off"
        );
        // Stamped forward because the gateway clock is young in a test, and untimed so the rate
        // window stays out of it.
        let t0 = now_ms().max(1);
        w.runtime_state()
            .unwrap()
            .note_prefill_started_at(95, false, t0);
        w.runtime_state()
            .unwrap()
            .note_prefill_ended_at(95, false, None, t0 + 100_000);
        assert_eq!(
            prefill_side_bound_behind_encode_with(&w, 95, DEFAULT_WEDGE),
            Some(Duration::from_secs(20)),
            "what is left of the grace after a run that went 100 s unanswered"
        );
        w.runtime_state()
            .unwrap()
            .note_prefill_started_at(95, false, t0 + 100_000);
        w.runtime_state()
            .unwrap()
            .note_prefill_ended_at(95, false, None, t0 + 120_000);
        assert_eq!(
            prefill_side_bound_behind_encode_with(&w, 95, DEFAULT_WEDGE),
            Some(DEFAULT_WEDGE),
            "given up on without an answer for the whole grace: the threshold until the worker answers"
        );
        w.runtime_state().unwrap().note_prefill_started(95, true);
        w.runtime_state()
            .unwrap()
            .note_prefill_ended(95, true, Some(0));
        assert_eq!(
            prefill_side_bound_behind_encode_with(&w, 95, DEFAULT_WEDGE),
            Some(COLD_SHAPE_GRACE),
            "plain text answers alone keep behind-encode cold-start grace"
        );
        w.engine_activity()
            .unwrap()
            .note_encoded_cold_start_started();
        w.engine_activity()
            .unwrap()
            .note_encoded_cold_start_ended(true);
        assert_eq!(
            prefill_side_bound_behind_encode_with(&w, 95, DEFAULT_WEDGE),
            Some(DEFAULT_WEDGE),
            "after an encoded answer: the threshold, as a plain side"
        );
        assert_eq!(
            prefill_side_bound_behind_encode_with(&w, 1_162, DEFAULT_WEDGE),
            Some(COLD_SHAPE_GRACE),
            "a prompt longer than any answered: the cold-shape grace"
        );
        for prompt_tokens in [95, 1_162, 32_768, 100_000_000] {
            assert_eq!(
                prefill_side_bound_behind_encode_with(&w, prompt_tokens, DEFAULT_WEDGE),
                prefill_side_bound_with(&w, prompt_tokens, DEFAULT_WEDGE),
                "a worker that has answered an encoded side is judged as a plain side is ({prompt_tokens} tokens)"
            );
        }
        w.runtime_state()
            .unwrap()
            .note_prefill_started(8 * 32_768, true);
        assert_eq!(
            prefill_side_bound_behind_encode_with(&w, 32_768, DEFAULT_WEDGE),
            prefill_side_bound_with(&w, 32_768, DEFAULT_WEDGE),
            "behind a backlog too"
        );
    }

    #[test]
    fn behind_encoders_keeps_cold_grace_for_text_then_media_and_cold_peer_encoder_with_spend_once_cap(
    ) {
        let prefill = worker();
        let e1 = worker();
        let e2 = worker();
        let t0 = now_ms().max(1);

        // Plain text answers warm prefill's text path, not its behind-encode path.
        let p_rt = prefill.runtime_state().unwrap();
        p_rt.note_prefill_started_at(42, true, t0);
        p_rt.note_prefill_ended_at(42, true, Some(0), t0 + 100);
        assert_eq!(
            prefill_side_bound_behind_encoders_with(&prefill, [&e1], 35, DEFAULT_WEDGE),
            Some(COLD_SHAPE_GRACE),
            "first media prompt shorter than longest text prompt still gets grace"
        );

        // First encoded answer warms both prefill and e1.
        let p_act = prefill.engine_activity().unwrap();
        let e1_act = e1.engine_activity().unwrap();
        p_act.note_encoded_cold_start_started_at(t0 + 100);
        e1_act.note_encoded_cold_start_started_at(t0 + 100);
        p_act.note_encoded_cold_start_ended_at(true, t0 + 5_000);
        e1_act.note_encoded_cold_start_ended_at(true, t0 + 5_000);
        assert_eq!(
            prefill_side_bound_behind_encoders_with(&prefill, [&e1], 35, DEFAULT_WEDGE),
            Some(DEFAULT_WEDGE),
            "warm prefill + warm e1 returns to threshold"
        );
        assert_eq!(
            prefill_side_bound_behind_encoders_with(&prefill, [&e1], 512, DEFAULT_WEDGE),
            Some(COLD_SHAPE_GRACE),
            "warm prefill + warm e1 still gets cold-shape grace for a longer prompt"
        );

        // Cold e2 in a 2E pool gets its own spend-once grace even after e1 warmed prefill.
        assert_eq!(
            prefill_side_bound_behind_encoders_with(&prefill, [&e2], 35, DEFAULT_WEDGE),
            Some(COLD_SHAPE_GRACE),
            "cold e2 gets grace after e1 answered"
        );
        let e2_act = e2.engine_activity().unwrap();
        e2_act.note_encoded_cold_start_started_at(t0 + 5_000);
        e2_act.note_encoded_cold_start_ended_at(false, t0 + 125_000);
        assert_eq!(
            prefill_side_bound_behind_encoders_with(&prefill, [&e2], 35, DEFAULT_WEDGE),
            Some(DEFAULT_WEDGE),
            "dead e2 spends grace once then drops to threshold"
        );

        // A dead prefill worker never gets a second grace across plain, encoded, or another encoder.
        let dead_p = worker();
        let fresh_e = worker();
        let dead_act = dead_p.engine_activity().unwrap();
        dead_act.note_prefill_started_at(30, false, t0);
        dead_act.note_prefill_ended_at(30, false, None, t0 + 3_000);
        assert_eq!(
            prefill_side_bound_behind_encoders_with(&dead_p, [&fresh_e], 30, DEFAULT_WEDGE),
            Some(Duration::from_secs(117)),
            "plain silence deducts from dead prefill worker's budget"
        );
        dead_act.note_encoded_cold_start_started_at(t0 + 3_000);
        dead_act.note_encoded_cold_start_ended_at(false, t0 + 123_000);
        assert_eq!(
            prefill_side_bound_behind_encoders_with(&dead_p, [&fresh_e], 30, DEFAULT_WEDGE),
            Some(DEFAULT_WEDGE),
            "dead prefill worker never gets another grace from a fresh encoder"
        );
    }

    #[test]
    fn behind_encoders_resets_encoded_grace_only_for_different_engine_replacement() {
        use crate::worker::{ConnectionMode, RuntimeType, WorkerSpec, WorkerType};

        let build = |url: &str, engine: &str, role: WorkerType| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.worker_type = role;
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            )
        };

        // Warm prefill and warm e1 on engine generation A.
        let old_p = build(
            "grpc://p-rep:30000",
            "grpc://eng-p-a:30000",
            WorkerType::Prefill,
        );
        let old_e = build(
            "grpc://e-rep:30020",
            "grpc://eng-e-a:30020",
            WorkerType::Encode,
        );
        let t0 = now_ms().max(1);
        old_p
            .runtime_state()
            .unwrap()
            .note_prefill_started_at(64, true, t0);
        old_p
            .runtime_state()
            .unwrap()
            .note_prefill_ended_at(64, true, Some(0), t0 + 100);
        old_p
            .engine_activity()
            .unwrap()
            .note_encoded_cold_start_started_at(t0 + 100);
        old_p
            .engine_activity()
            .unwrap()
            .note_encoded_cold_start_ended_at(true, t0 + 500);
        old_e
            .engine_activity()
            .unwrap()
            .note_encoded_cold_start_started_at(t0 + 100);
        old_e
            .engine_activity()
            .unwrap()
            .note_encoded_cold_start_ended_at(true, t0 + 500);
        assert_eq!(
            prefill_side_bound_behind_encoders_with(&old_p, [&old_e], 35, DEFAULT_WEDGE),
            Some(DEFAULT_WEDGE),
            "warm prefill + warm encoder start at threshold"
        );

        // Same-engine metadata replacement preserves encoded warm state.
        let same_p = build(
            "grpc://p-rep:30000",
            "grpc://eng-p-a:30000",
            WorkerType::Prefill,
        );
        let same_e = build(
            "grpc://e-rep:30020",
            "grpc://eng-e-a:30020",
            WorkerType::Encode,
        );
        assert!(same_p.inherit_shared_state_from(old_p.as_ref()));
        assert!(same_e.inherit_shared_state_from(old_e.as_ref()));
        assert_eq!(
            prefill_side_bound_behind_encoders_with(&same_p, [&same_e], 35, DEFAULT_WEDGE),
            Some(DEFAULT_WEDGE),
            "same-engine replacement preserves encoded warm flag"
        );

        // Different-engine replacement resets encoded grace and isolates from old activity.
        let old_e_act = same_e.engine_activity().unwrap();
        let new_e = build(
            "grpc://e-rep:30020",
            "grpc://eng-e-b:30020",
            WorkerType::Encode,
        );
        assert!(new_e.inherit_shared_state_from(same_e.as_ref()));
        assert_eq!(
            prefill_side_bound_behind_encoders_with(&same_p, [&new_e], 35, DEFAULT_WEDGE),
            Some(COLD_SHAPE_GRACE),
            "different-engine encoder replacement starts cold with full grace"
        );
        old_e_act.note_encoded_cold_start_ended_at(true, t0 + 1_000);
        assert_eq!(
            prefill_side_bound_behind_encoders_with(&same_p, [&new_e], 35, DEFAULT_WEDGE),
            Some(COLD_SHAPE_GRACE),
            "settling predecessor engine activity cannot warm replacement"
        );

        let new_p = build(
            "grpc://p-rep:30000",
            "grpc://eng-p-b:30000",
            WorkerType::Prefill,
        );
        assert!(new_p.inherit_shared_state_from(same_p.as_ref()));
        assert_eq!(
            prefill_side_bound_behind_encoders_with(&new_p, [&same_e], 35, DEFAULT_WEDGE),
            Some(COLD_SHAPE_GRACE),
            "different-engine prefill replacement starts cold with full grace"
        );

        // Different-engine replacement of a never-answered prefill that spent 120 s plain silence
        // must not inherit the predecessor's plain_spent or lose its cold-shape grace.
        let dead_p = build(
            "grpc://p-dead-rep:30000",
            "grpc://eng-dead-a:30000",
            WorkerType::Prefill,
        );
        let dead_act = dead_p.engine_activity().unwrap();
        dead_act.note_prefill_started_at(35, false, t0);
        dead_act.note_prefill_ended_at(35, false, None, t0 + 120_000);
        assert_eq!(
            prefill_side_bound_behind_encoders_with(&dead_p, [&same_e], 35, DEFAULT_WEDGE),
            Some(DEFAULT_WEDGE),
            "predecessor exhausted its own plain spend-once budget"
        );
        let fresh_p = build(
            "grpc://p-dead-rep:30000",
            "grpc://eng-dead-b:30000",
            WorkerType::Prefill,
        );
        assert!(fresh_p.inherit_shared_state_from(dead_p.as_ref()));
        assert_eq!(
            prefill_side_bound_behind_encoders_with(&fresh_p, [&same_e], 35, DEFAULT_WEDGE),
            Some(COLD_SHAPE_GRACE),
            "different-engine replacement starts with a fresh prefill book and full grace"
        );

        // Reprieve bound excludes cold-shape grace so plain answers cannot renew it.
        assert_eq!(
            prefill_side_reprieve_bound_with(&old_p, 128, DEFAULT_WEDGE),
            Some(DEFAULT_WEDGE),
            "reprieve bound ignores cold-shape grace even when prompt exceeds longest_answered"
        );

        // Handoff near the 120 s initial bound stays eligible and caps extension to 3 s.
        let initial = COLD_SHAPE_GRACE;
        let reprieve = DEFAULT_WEDGE;
        assert_eq!(
            answered_or_handed_off(
                Some(Duration::from_secs(130)),
                Some(Duration::from_secs(1)),
                initial,
                reprieve,
                Duration::from_secs(120),
            ),
            Some(Duration::from_secs(1)),
            "decode handoff at 119 s stays eligible at the 120 s initial deadline"
        );
        assert_eq!(
            answered_or_handed_off(
                Some(Duration::from_secs(133)),
                Some(Duration::from_millis(500)),
                initial,
                reprieve,
                Duration::from_secs(123),
            ),
            Some(Duration::from_secs(133)),
            "handoff extension stops once reprieve_bound past initial_bound has elapsed"
        );
        assert_eq!(
            answered_or_handed_off(
                Some(Duration::from_secs(73)),
                Some(Duration::from_millis(500)),
                initial,
                reprieve,
                Duration::from_secs(123),
            ),
            Some(Duration::from_secs(73)),
            "an unrelated text answer at 50 s does not extend handoff eligibility past 123 s"
        );
    }

    #[test]
    fn the_grace_lifts_no_standing_veto() {
        let w = worker();
        w.runtime_state().unwrap().note_prefill_started(1_024, true);
        w.runtime_state()
            .unwrap()
            .note_prefill_ended(1_024, true, Some(0));
        tracked_pile(&w, 1);
        w.runtime_state().unwrap().note_prefill_started(1_024, true);
        on_load_report_with(&w, 0, Some(DEFAULT_WEDGE), true, None, DEFAULT_WEDGE);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        tracked_pile(&w, 1);
        w.runtime_state().unwrap().note_prefill_started(8_192, true);
        assert!(w.runtime_state().unwrap().prefill_cold_shape(0));
        on_load_report_with(
            &w,
            0,
            Some(Duration::from_secs(4)),
            true,
            None,
            DEFAULT_WEDGE,
        );
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "the grace is no engine output"
        );
        assert!(w.runtime_state().unwrap().engine_stalled());
        sweep_with(&w, DEFAULT_STALL, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        on_token_progress(&w);
        assert!(w.stall_reason().is_none(), "progress clears it");
    }

    #[test]
    fn the_allowance_lifts_no_standing_veto() {
        let w = worker();
        w.runtime_state()
            .unwrap()
            .note_prefill_started(1_024, false);
        w.runtime_state()
            .unwrap()
            .note_prefill_ended(1_024, false, Some(0));
        on_load_report_with(&w, 0, Some(DEFAULT_WEDGE), true, Some(0), DEFAULT_WEDGE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "frozen in decode"
        );
        let pending = Some(156_752);
        assert_eq!(
            silence_allowance(w.runtime_state().as_deref(), DEFAULT_WEDGE, pending, true),
            Some(Duration::from_millis(31_350)),
            "the allowance a fresh record would get"
        );
        on_load_report_with(
            &w,
            0,
            Some(Duration::from_secs(5)),
            true,
            pending,
            DEFAULT_WEDGE,
        );
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "more work queued behind a frozen engine is no output"
        );
        assert!(w.runtime_state().unwrap().engine_stalled());
        tracked_pile(&w, 1);
        w.runtime_state()
            .unwrap()
            .note_prefill_started(156_752, true);
        on_load_report_with(
            &w,
            0,
            Some(Duration::from_secs(6)),
            true,
            pending,
            DEFAULT_WEDGE,
        );
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        sweep_with(&w, DEFAULT_STALL, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        on_load_report_with(&w, 0, Some(Duration::ZERO), true, pending, DEFAULT_WEDGE);
        assert!(w.stall_reason().is_none(), "the engine produces again");
        let batch = BasicWorkerBuilder::new("http://w1:8000").build();
        {
            let runtime = batch.runtime.load_full();
            runtime.note_prefill_started_at(20_000, true, 1_000);
            runtime.note_prefill_ended_at(20_000, true, Some(0), 2_000);
        }
        let batch: Arc<dyn Worker> = Arc::new(batch);
        on_load_report_with(
            &batch,
            0,
            Some(DEFAULT_WEDGE),
            false,
            Some(0),
            DEFAULT_WEDGE,
        );
        assert_eq!(batch.stall_reason(), Some(StallReason::Wedged));
        assert_eq!(
            silence_allowance(
                batch.runtime_state().as_deref(),
                DEFAULT_WEDGE,
                pending,
                false
            ),
            Some(Duration::from_millis(15_675)),
            "the allowance a fresh record would get at the measured rate"
        );
        on_load_report_with(
            &batch,
            0,
            Some(Duration::from_secs(5)),
            false,
            pending,
            DEFAULT_WEDGE,
        );
        assert_eq!(
            batch.stall_reason(),
            Some(StallReason::Wedged),
            "more work queued behind a frozen token-batch engine is no output"
        );
        on_load_report_with(
            &batch,
            0,
            Some(Duration::ZERO),
            false,
            pending,
            DEFAULT_WEDGE,
        );
        assert!(batch.stall_reason().is_none(), "the engine produces again");
        let cold = worker();
        tracked_pile(&cold, 1);
        on_load_report_with(&cold, 0, Some(DEFAULT_WEDGE), false, Some(0), DEFAULT_WEDGE);
        assert_eq!(cold.stall_reason(), None, "no rate, no verdict: not armed");
        set(
            &cold,
            cold.runtime_state().as_deref(),
            Some(StallReason::Wedged),
            "test",
        );
        on_load_report_with(
            &cold,
            0,
            Some(Duration::from_secs(5)),
            false,
            pending,
            DEFAULT_WEDGE,
        );
        assert_eq!(
            cold.stall_reason(),
            Some(StallReason::Wedged),
            "a pile's veto is not lifted by a record with no allowance to judge by"
        );
        on_load_report_with(&cold, 0, None, false, pending, DEFAULT_WEDGE);
        assert!(
            cold.stall_reason().is_none(),
            "an engine that reports no silence (nothing in flight on it) is no wedge"
        );
    }

    #[test]
    fn an_engine_reported_wedge_outlives_an_empty_pile_and_ends_with_the_engines_output() {
        let w = worker();
        thread::sleep(Duration::from_millis(5));
        let wedge = Duration::from_millis(1);
        on_load_report_with(&w, 0, Some(Duration::from_secs(4)), true, None, wedge);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        sweep_with(&w, DEFAULT_STALL, wedge, DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "not drained while the engine says it is stuck"
        );
        on_load_report_with(&w, 0, Some(Duration::ZERO), true, None, wedge);
        assert!(w.stall_reason().is_none(), "the engine produces again");
        assert!(!w.runtime_state().unwrap().engine_stalled());
        let busy = worker();
        tracked_pile(&busy, 2);
        thread::sleep(Duration::from_millis(5));
        on_load_report_with(&busy, 0, Some(Duration::from_secs(4)), true, None, wedge);
        assert_eq!(busy.stall_reason(), Some(StallReason::Wedged));
        on_load_report_with(&busy, 0, None, true, None, wedge);
        assert_eq!(
            busy.stall_reason(),
            Some(StallReason::Wedged),
            "this gateway's pile is still silent"
        );
        on_token_progress(&busy);
        assert!(busy.stall_reason().is_none());
        on_load_report_with(&w, 0, Some(Duration::from_secs(4)), true, None, wedge);
        assert!(w.runtime_state().unwrap().engine_stalled());
        set(
            &w,
            w.runtime_state().as_deref(),
            Some(StallReason::Unreachable),
            "test",
        );
        assert!(!w.runtime_state().unwrap().engine_stalled());
    }

    #[test]
    fn a_load_poll_preserves_an_engine_reported_wedge_and_still_detects_a_waiting_queue() {
        let w = worker();
        on_load_report_with(
            &w,
            0,
            Some(Duration::from_secs(4)),
            true,
            None,
            DEFAULT_WEDGE,
        );
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        assert!(w.runtime_state().unwrap().engine_stalled());

        on_load_poll_with(&w, 0, DEFAULT_WEDGE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "a poll carries no engine silence signal when tracked_load is 0"
        );
        assert!(w.runtime_state().unwrap().engine_stalled());
        sweep_with(&w, DEFAULT_STALL, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "sweep must not drain while engine_stalled stands"
        );

        tracked_pile(&w, 1);
        on_load_poll_with(&w, 0, DEFAULT_WEDGE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "a fresh dispatch is not progress while engine_stalled stands"
        );
        assert!(w.runtime_state().unwrap().engine_stalled());

        on_token_progress(&w);
        assert!(w.stall_reason().is_none());
        assert!(!w.runtime_state().unwrap().engine_stalled());

        let wedge = Duration::from_millis(5);
        let queued = worker();
        tracked_pile(&queued, 1);
        thread::sleep(Duration::from_millis(10));
        on_load_poll_with(&queued, 4, wedge);
        assert_eq!(
            queued.stall_reason(),
            Some(StallReason::Wedged),
            "a poll still arms wedged_by_queue"
        );
        queued
            .runtime_state()
            .unwrap()
            .note_prefill_started(128 * 1_152, true);
        assert!(wedge_bound(queued.runtime_state().as_deref(), wedge) > Duration::from_secs(10));
        on_load_poll_with(&queued, 4, wedge);
        assert_eq!(
            queued.stall_reason(),
            Some(StallReason::Wedged),
            "a poll never lifts a pile veto as engine output resumed"
        );
    }

    #[test]
    fn re_admission_does_not_erase_a_concurrent_engine_stall() {
        use std::{any::Any, sync::mpsc as std_mpsc};

        use async_trait::async_trait;

        use crate::{
            connection::engine::EngineConnection,
            health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
            identity::{
                basic::{ConnectionMode, WorkerType},
                error::WorkerResult,
                metadata::WorkerMetadata,
            },
        };

        struct PauseAfterClear {
            inner: Arc<dyn Worker>,
            cleared: std_mpsc::Sender<()>,
            push_ready: parking_lot::Mutex<Option<std_mpsc::Receiver<()>>>,
            push_done: parking_lot::Mutex<Option<std_mpsc::Receiver<()>>>,
        }

        impl std::fmt::Debug for PauseAfterClear {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct("PauseAfterClear").finish()
            }
        }

        #[async_trait]
        impl Worker for PauseAfterClear {
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn url(&self) -> &str {
                self.inner.url()
            }
            fn api_key(&self) -> Option<&String> {
                self.inner.api_key()
            }
            fn worker_type(&self) -> &WorkerType {
                self.inner.worker_type()
            }
            fn connection_mode(&self) -> &ConnectionMode {
                self.inner.connection_mode()
            }
            fn status(&self) -> WorkerStatus {
                self.inner.status()
            }
            fn set_status(&self, status: WorkerStatus) {
                self.inner.set_status(status);
            }
            fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
                self.inner.runtime_state()
            }
            fn stall_reason(&self) -> Option<StallReason> {
                self.inner.stall_reason()
            }
            fn set_stall(&self, reason: Option<StallReason>) -> bool {
                let changed = self.inner.set_stall(reason);
                if changed && reason.is_none() {
                    let _ = self.cleared.send(());
                    if let Some(ready) = self.push_ready.lock().take() {
                        let _ = ready.recv_timeout(Duration::from_secs(2));
                    }
                    if let Some(done) = self.push_done.lock().take() {
                        let _ = done.recv_timeout(Duration::from_millis(50));
                    }
                }
                changed
            }
            fn load(&self) -> usize {
                self.inner.load()
            }
            fn increment_load(&self) {
                self.inner.increment_load();
            }
            fn decrement_load(&self) {
                self.inner.decrement_load();
            }
            fn routing_key_load(&self) -> usize {
                self.inner.routing_key_load()
            }
            fn routing_key_inflight(&self, routing_key: &str) -> usize {
                self.inner.routing_key_inflight(routing_key)
            }
            fn increment_routing_key_load(&self, routing_key: &str) {
                self.inner.increment_routing_key_load(routing_key);
            }
            fn decrement_routing_key_load(&self, routing_key: &str) {
                self.inner.decrement_routing_key_load(routing_key);
            }
            fn processed_requests(&self) -> usize {
                self.inner.processed_requests()
            }
            fn increment_processed(&self) {
                self.inner.increment_processed();
            }
            fn metadata(&self) -> &WorkerMetadata {
                self.inner.metadata()
            }
            fn circuit_breaker_state(&self) -> CircuitState {
                self.inner.circuit_breaker_state()
            }
            fn circuit_breaker_can_execute(&self) -> bool {
                self.inner.circuit_breaker_can_execute()
            }
            fn record_circuit_breaker_outcome(&self, success: bool) {
                self.inner.record_circuit_breaker_outcome(success);
            }
            fn resilience(&self) -> &ResolvedResilience {
                self.inner.resilience()
            }
            fn http_client(&self) -> Arc<reqwest::Client> {
                self.inner.http_client()
            }
            fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
                self.inner.http_client_handle_if_initialized()
            }
            async fn check_health_async(&self) -> WorkerResult<()> {
                self.inner.check_health_async().await
            }
            async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
                self.inner.engine_connection().await
            }
        }

        let inner = worker();
        set(
            &inner,
            inner.runtime_state().as_deref(),
            Some(StallReason::Wedged),
            "pile",
        );
        assert!(!inner.runtime_state().unwrap().engine_stalled());

        let (cleared_tx, cleared_rx) = std_mpsc::channel();
        let (ready_tx, ready_rx) = std_mpsc::channel();
        let (done_tx, done_rx) = std_mpsc::channel();
        let wrapped: Arc<dyn Worker> = Arc::new(PauseAfterClear {
            inner: Arc::clone(&inner),
            cleared: cleared_tx,
            push_ready: parking_lot::Mutex::new(Some(ready_rx)),
            push_done: parking_lot::Mutex::new(Some(done_rx)),
        });

        let pusher = Arc::clone(&inner);
        let push_thread = thread::spawn(move || {
            cleared_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("sweep cleared stall");
            let _ = ready_tx.send(());
            on_load_report_with(
                &pusher,
                0,
                Some(Duration::from_secs(4)),
                true,
                None,
                DEFAULT_WEDGE,
            );
            let _ = done_tx.send(());
        });

        sweep_with(&wrapped, DEFAULT_STALL, DEFAULT_WEDGE, DEFAULT_STALE);
        push_thread.join().expect("push thread finished");

        assert_eq!(inner.stall_reason(), Some(StallReason::Wedged));
        assert!(
            inner.runtime_state().unwrap().engine_stalled(),
            "sweep re-admission must not clear a newer concurrent engine_stalled verdict"
        );
        sweep_with(&inner, DEFAULT_STALL, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(
            inner.stall_reason(),
            Some(StallReason::Wedged),
            "next empty-pile sweep must keep the still-silent engine vetoed"
        );
    }

    #[test]
    fn removed_worker_draining_stream_tokens_keep_output_silence_fresh() {
        let wedge = Duration::from_secs(1);
        let elapsed = Duration::from_millis(now_ms());
        thread::sleep((wedge + Duration::from_millis(10)).saturating_sub(elapsed));

        let initial: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-removed-drain:8000")
                .health_config(no_health_check())
                .build(),
        );
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-removed-drain:8000")
                .health_config(no_health_check())
                .build(),
        );
        assert!(worker.inherit_shared_state_from(initial.as_ref()));
        initial.abort_background_tasks();
        worker.abort_background_tasks();

        let rt = worker.runtime_state().unwrap();
        let activity = worker.engine_activity().unwrap();
        activity.note_output_started();
        rt.set_progress_stamps_for_test(1);
        rt.set_last_contact_for_test(1);

        let partner_bound = decode_side_bound_with(&worker, 0, wedge).unwrap();
        assert!(worker.output_silence().unwrap() >= partner_bound);

        let progressed_at = now_ms();
        on_token_progress_on(&rt, &worker, progressed_at);

        let silence = worker.output_silence().unwrap();
        assert!(
            silence < partner_bound && noted_since(progressed_at, silence),
            "draining streams on a removed worker must keep stamping output_silence ({silence:?} vs {partner_bound:?})"
        );
        assert!(
            rt.contact_age() >= partner_bound,
            "removed worker tokens must still not refresh transport contact_age"
        );
        activity.note_output_ended();
    }

    #[test]
    fn disconnect_after_probe_epoch_advance_respects_stall_grace_period() {
        use std::sync::mpsc as std_mpsc;

        use crate::runtime::tests::PROBE_EPOCH_HOOK;

        let stall = Duration::from_secs(1);
        let elapsed = Duration::from_millis(now_ms());
        thread::sleep((stall + Duration::from_millis(10)).saturating_sub(elapsed));

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-probe-epoch-grace:8000")
                .health_config(no_health_check())
                .build(),
        );
        let rt = w.runtime_state().unwrap();
        rt.set_last_contact_for_test(1);
        let seq = rt.contact_failure_seq();
        let contact_ms = now_ms();

        let (after_cas_tx, after_cas_rx) = std_mpsc::channel();
        let (resume_tx, resume_rx) = std_mpsc::channel();
        let w_probe = Arc::clone(&w);
        let probe_thread = thread::spawn(move || {
            PROBE_EPOCH_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    after_cas_tx.send(()).unwrap();
                    resume_rx.recv().unwrap();
                }));
            });
            on_probe_passed_if_seq(&w_probe, Some((seq, contact_ms)));
        });

        after_cas_rx.recv().unwrap();
        on_contact_failed_with(&w, "primary transport", stall);
        assert_eq!(
            w.stall_reason(),
            None,
            "disconnect immediately after probe epoch advance must observe updated contact stamp and honor stall grace period"
        );
        assert!(rt.transport_failure_pending());

        resume_tx.send(()).unwrap();
        probe_thread.join().unwrap();
    }

    #[test]
    fn token_racing_incompatible_replacement_stamps_own_activity_only() {
        use std::sync::mpsc as std_mpsc;

        use crate::{
            identity::basic::tests::LIVENESS_GUARD_HOOK,
            worker::{ConnectionMode, RuntimeType, WorkerSpec},
        };

        let wedge = Duration::from_secs(1);
        let elapsed = Duration::from_millis(now_ms());
        thread::sleep((wedge + Duration::from_millis(10)).saturating_sub(elapsed));

        let build = |engine: &str| {
            let mut spec = WorkerSpec::new("grpc://w-token-race-replace:8000");
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            ) as Arc<dyn Worker>
        };

        let old_addr = build("grpc://eng-a:8000");
        let moved = build("grpc://eng-b:8000");
        let rt = old_addr.runtime_state().unwrap();
        let old_activity = old_addr.engine_activity().unwrap();
        old_activity.note_output_started();
        rt.set_progress_stamps_for_test(1);

        let (entered_tx, entered_rx) = std_mpsc::channel();
        let (resume_tx, resume_rx) = std_mpsc::channel();
        let (rt_tok, old_tok) = (Arc::clone(&rt), Arc::clone(&old_addr));
        let token_ms = now_ms();
        let token_thread = thread::spawn(move || {
            LIVENESS_GUARD_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    entered_tx.send(()).unwrap();
                    resume_rx.recv().unwrap();
                }));
            });
            on_token_progress_on(&rt_tok, &old_tok, token_ms);
        });

        entered_rx.recv().unwrap();
        assert!(moved.inherit_shared_state_from(old_addr.as_ref()));
        rt.set_progress_stamps_for_test(1);
        resume_tx.send(()).unwrap();
        token_thread.join().unwrap();

        let old_silence = old_addr.output_silence().unwrap();
        assert!(
            noted_since(token_ms, old_silence),
            "old stream token racing incompatible replacement must still stamp its own activity ({old_silence:?})"
        );
        assert!(
            rt.token_progress_age() >= wedge,
            "old stream token racing incompatible replacement must not stamp replacement's activity ({:?})",
            rt.token_progress_age()
        );
        old_activity.note_output_ended();
    }

    type Recover = fn(&Arc<dyn Worker>, &WorkerRuntime);

    const RECOVERIES: [(&str, LivenessHook, Recover); 3] = [
        (
            "contact",
            LivenessHook::ContactBeforeLivenessLock,
            |w, _| {
                on_contact(w);
            },
        ),
        ("token", LivenessHook::TokenBeforeLivenessLock, |w, rt| {
            on_token_contact_on(rt, w, now_ms());
        }),
        (
            "transport",
            LivenessHook::ContactBeforeLivenessLock,
            |w, _| {
                transport_hook_of(w.as_ref())(TransportState::Connected);
            },
        ),
    ];

    /// Runs `recover` on `old` and `between` at the moment it has found its target and asks for the
    /// liveness lock.
    fn recover_around(
        (point, recover): (LivenessHook, Recover),
        old: &Arc<dyn Worker>,
        between: impl Fn() + 'static,
    ) {
        use std::sync::atomic::AtomicBool;

        let reached = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&reached);
        LIVENESS_HOOK.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move |at| {
                if at == point && !seen.swap(true, Ordering::AcqRel) {
                    between();
                }
            }));
        });
        recover(old, &old.runtime_state().unwrap());
        LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        assert!(reached.load(Ordering::Acquire));
    }

    #[test]
    fn a_recovery_overtaken_by_a_replacement_lets_no_request_past_its_open_breaker() {
        use metrics_exporter_prometheus::PrometheusBuilder;

        use crate::health::circuit_breaker::CircuitState;

        let build = |failure_threshold| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new("grpc://w-breaker-swap:8000")
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold,
                        ..CircuitBreakerConfig::default()
                    })
                    .build(),
            )
        };
        for ((name, point, recover), opens) in
            RECOVERIES.into_iter().flat_map(|r| [(r, true), (r, false)])
        {
            let recorder = PrometheusBuilder::new().build_recorder();
            let handle = recorder.handle();
            let third = metrics::with_local_recorder(&recorder, || {
                let old = build(3);
                old.set_stall(Some(StallReason::Unreachable));
                let second = build(2);
                assert!(second.inherit_shared_state_from(old.as_ref()));
                let third = build(1);
                let next = Arc::clone(&third);
                recover_around((point, recover), &old, move || {
                    assert!(next.inherit_shared_state_from(second.as_ref()));
                    let published = next.runtime_state().unwrap().published_state();
                    assert_eq!(published & STALE_BIT, 0, "it speaks for itself at once");
                    if opens {
                        next.record_circuit_breaker_outcome(false);
                    }
                });
                third
            });

            assert_eq!(third.stall_reason(), None, "{name}: the engine was heard");
            let reason = if opens { "circuit_open" } else { "none" };
            let shown = handle.render();
            let shown: Vec<_> = shown
                .lines()
                .filter(|line| line.starts_with("smg_worker_state{") && line.ends_with(" 1"))
                .collect();
            assert!(
                shown.len() == 1 && shown[0].contains(&format!("reason=\"{reason}\"")),
                "{name}: ahead of any read, with its breaker open: {opens}: {shown:?}"
            );
            assert_eq!(third.published_available(), !opens, "{name}");
            let open = third.circuit_breaker_state() == CircuitState::Open;
            assert_eq!(open, opens, "{name}");
            assert_eq!(third.is_available(), !opens, "{name}: open: {opens}");
            assert_eq!(third.routing_state().can_execute, !opens, "{name}");
            third.reset_circuit_breaker();
            assert!(third.published_available(), "{name}: its own publish holds");
        }
    }

    #[test]
    fn a_recovery_overtaken_by_a_replacement_keeps_the_veto_of_another_engine() {
        let build = |engine: &str| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new("grpc://w-veto-swap:8000");
            spec.connection_mode = ConnectionMode::Grpc;
            spec.dp_base_url = Some(engine.to_string());
            Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            )
        };
        let unreachable = Some(StallReason::Unreachable);
        for (name, point, recover) in RECOVERIES {
            for (engine, left) in [
                ("grpc://eng-b:8000", unreachable),
                ("grpc://eng-a:8000", None),
            ] {
                let old = build("grpc://eng-a:8000");
                old.set_stall(unreachable);
                let new = build(engine);
                let (next, previous) = (Arc::clone(&new), Arc::clone(&old));
                recover_around((point, recover), &old, move || {
                    assert!(next.inherit_shared_state_from(previous.as_ref()));
                });
                assert_eq!(new.stall_reason(), left, "{name}: {engine}");
            }
        }
    }

    #[test]
    fn different_engine_replacement_before_handle_swap_cannot_clear_predecessor_wedged() {
        use crate::worker::{ConnectionMode, RuntimeType, WorkerSpec};

        let wedge = Duration::from_secs(1);
        let elapsed = Duration::from_millis(now_ms());
        thread::sleep((wedge + Duration::from_millis(10)).saturating_sub(elapsed));

        let build = |url: &str, engine: &str| {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            ) as Arc<dyn Worker>
        };

        // Pile-wedged predecessor: poll before abort_background_tasks must not read replacement's fresh clock.
        let old_pile = build("grpc://w-wedged-poll-race:8000", "grpc://eng-a:8000");
        tracked_pile(&old_pile, 4);
        let rt_pile = old_pile.runtime_state().unwrap();
        rt_pile.set_progress_stamps_for_test(1);
        sweep_with(&old_pile, DEFAULT_STALL, wedge, DEFAULT_STALE);
        assert_eq!(old_pile.stall_reason(), Some(StallReason::Wedged));

        let moved_pile = build("grpc://w-wedged-poll-race:8000", "grpc://eng-b:8000");
        assert!(moved_pile.inherit_shared_state_from(old_pile.as_ref()));
        on_load_poll_with(&old_pile, 0, wedge);
        assert_eq!(
            old_pile.stall_reason(),
            Some(StallReason::Wedged),
            "concurrent poll on still-current predecessor must not clear Wedged using replacement's fresh clock"
        );

        // Engine-stalled predecessor: poll before abort_background_tasks must not clear Wedged either.
        let old_push = build("grpc://w-wedged-push-race:8000", "grpc://eng-a:8000");
        on_load_report_with(&old_push, 0, Some(wedge), true, None, wedge);
        assert_eq!(old_push.stall_reason(), Some(StallReason::Wedged));

        let moved_push = build("grpc://w-wedged-push-race:8000", "grpc://eng-b:8000");
        assert!(moved_push.inherit_shared_state_from(old_push.as_ref()));
        on_load_poll_with(&old_push, 0, wedge);
        assert_eq!(
            old_push.stall_reason(),
            Some(StallReason::Wedged),
            "concurrent poll on engine-stalled predecessor must not clear Wedged before deindexing"
        );
    }

    #[test]
    fn overloaded_readiness_observer_does_not_retain_rolled_back_provisional_unreachable() {
        use std::sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering},
            mpsc::{self as sync_mpsc, Receiver, Sender},
            Mutex,
        };

        use crate::runtime::{
            tests::{ProvisionalStallPoint, PROVISIONAL_STALL_HOOK},
            WorkerReadinessObserver,
        };

        #[derive(Debug)]
        struct PausedObserver {
            worker: Arc<dyn Worker>,
            armed: AtomicBool,
            entered: Mutex<Option<Sender<()>>>,
            proceed: Mutex<Option<Receiver<()>>>,
            done: Mutex<Option<Sender<()>>>,
            last_stalled: AtomicBool,
            last_eligible: AtomicBool,
            calls: AtomicUsize,
        }

        impl WorkerReadinessObserver for PausedObserver {
            fn on_readiness_changed(&self) {
                if self.armed.swap(false, Ordering::AcqRel) {
                    if let Some(tx) = self.entered.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = self.proceed.lock().unwrap().take() {
                        rx.recv_timeout(Duration::from_secs(5))
                            .expect("observer released during provisional rollback window");
                    }
                }
                let state = self.worker.routing_state();
                self.last_stalled.store(state.stalled, Ordering::Release);
                self.last_eligible
                    .store(state.eligible_ignoring_overload(), Ordering::Release);
                self.calls.fetch_add(1, Ordering::AcqRel);
                if let Some(tx) = self.done.lock().unwrap().take() {
                    let _ = tx.send(());
                }
            }
        }

        let stall = Duration::from_secs(1);
        let elapsed = Duration::from_millis(now_ms());
        thread::sleep((stall + Duration::from_millis(10)).saturating_sub(elapsed));

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-overloaded-observer-rollback:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    success_threshold: 1,
                    timeout_duration: Duration::from_secs(60),
                    window_duration: Duration::from_secs(60),
                })
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        assert!(w.set_overloaded(true));
        w.record_circuit_breaker_outcome(false);
        assert!(
            !w.routing_state().can_execute,
            "breaker must be open before recovery notification"
        );

        let rt = w.runtime_state().unwrap();
        let (entered_tx, entered_rx) = sync_mpsc::channel();
        let (proceed_tx, proceed_rx) = sync_mpsc::channel();
        let (done_tx, done_rx) = sync_mpsc::channel();
        let observer = Arc::new(PausedObserver {
            worker: Arc::clone(&w),
            armed: AtomicBool::new(true),
            entered: Mutex::new(Some(entered_tx)),
            proceed: Mutex::new(Some(proceed_rx)),
            done: Mutex::new(Some(done_tx)),
            last_stalled: AtomicBool::new(false),
            last_eligible: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
        });
        let _guard = rt
            .register_readiness_observer(Arc::clone(&observer) as Arc<dyn WorkerReadinessObserver>);

        // Breaker recovery publishes OVERLOADED_CODE (not AVAILABLE_CODE) and invokes the observer
        // outside publish_lock, pausing right before the observer calls routing_state().
        let w_recover = Arc::clone(&w);
        let recovery_thread = thread::spawn(move || {
            w_recover.reset_circuit_breaker();
        });
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("observer entered breaker-recovery callback");

        rt.set_last_contact_for_test(1);
        let w_fail = Arc::clone(&w);
        let rt_fail = Arc::clone(&rt);
        let fail_thread = thread::spawn(move || {
            let mut proceed_tx = Some(proceed_tx);
            let mut done_rx = Some(done_rx);
            PROVISIONAL_STALL_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |point| {
                    if point == ProvisionalStallPoint::BeforeEpochCheck {
                        rt_fail.note_contact();
                        proceed_tx
                            .take()
                            .unwrap()
                            .send(())
                            .expect("release paused observer");
                        done_rx
                            .take()
                            .unwrap()
                            .recv_timeout(Duration::from_secs(5))
                            .expect("observer read routing_state during provisional window");
                    }
                }));
            });
            on_contact_failed_with(&w_fail, "load poll", stall);
            PROVISIONAL_STALL_HOOK.with(|slot| {
                *slot.borrow_mut() = None;
            });
        });

        fail_thread.join().unwrap();
        recovery_thread.join().unwrap();

        assert_eq!(w.stall_reason(), None);
        assert!(w.routing_state().eligible_ignoring_overload());
        assert!(
            !observer.last_stalled.load(Ordering::Acquire),
            "readiness observer on overloaded worker must not retain uncommitted provisional Unreachable"
        );
        assert!(
            observer.last_eligible.load(Ordering::Acquire),
            "readiness observer must see eligible_ignoring_overload() == true after rollback"
        );
        assert_eq!(observer.calls.load(Ordering::Acquire), 1);
    }

    #[test]
    fn provisional_unreachable_preserves_dekker_recovery_for_contact_probe_and_token() {
        use std::sync::{mpsc as std_mpsc, Mutex};

        use crate::runtime::tests::{ProvisionalStallPoint, PROVISIONAL_STALL_HOOK};

        let stall = Duration::from_secs(1);
        let elapsed = Duration::from_millis(now_ms());
        thread::sleep((stall + Duration::from_millis(10)).saturating_sub(elapsed));

        type RecoveryFn = fn(&Arc<dyn Worker>, &Arc<WorkerRuntime>);

        let cases: [(&str, LivenessHook, RecoveryFn); 3] = [
            (
                "contact",
                LivenessHook::ContactBeforeLivenessLock,
                |w, _| {
                    on_contact(w);
                },
            ),
            ("probe", LivenessHook::ProbeBeforeLivenessLock, |w, _| {
                on_probe_passed(w);
            }),
            ("token", LivenessHook::TokenBeforeLivenessLock, |w, rt| {
                on_token_contact_on(rt, w, now_ms());
            }),
        ];

        for (name, expected_hook, recover) in cases {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("grpc://w-provisional-dekker-{name}:8000"))
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            let rt = w.runtime_state().unwrap();
            rt.set_last_contact_for_test(1);

            let recovery_handle: Arc<Mutex<Option<thread::JoinHandle<()>>>> =
                Arc::new(Mutex::new(None));
            let w_fail = Arc::clone(&w);
            let rt_fail = Arc::clone(&rt);
            let handle_slot = Arc::clone(&recovery_handle);
            let fail_thread = thread::spawn(move || {
                let w_hook = Arc::clone(&w_fail);
                PROVISIONAL_STALL_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move |point| {
                        if point == ProvisionalStallPoint::BeforeCommit {
                            assert_eq!(
                                rt_fail.stall_reason(),
                                None,
                                "{name}: provisional bit must stay private from stall_reason()"
                            );
                            assert!(rt_fail.unreachable_or_provisional());
                            assert!(rt_fail.has_stall_or_provisional());
                            let (at_lock_tx, at_lock_rx) = std_mpsc::channel();
                            let w_rec = Arc::clone(&w_hook);
                            let rt_rec = Arc::clone(&rt_fail);
                            let rec = thread::spawn(move || {
                                LIVENESS_HOOK.with(|slot| {
                                    *slot.borrow_mut() = Some(Box::new(move |point| {
                                        if point == expected_hook {
                                            let _ = at_lock_tx.send(());
                                        }
                                    }));
                                });
                                recover(&w_rec, &rt_rec);
                                LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
                            });
                            at_lock_rx
                                .recv_timeout(Duration::from_secs(5))
                                .unwrap_or_else(|err| {
                                    panic!(
                                        "{name}: recovery did not pass provisional check before commit ({err})"
                                    )
                                });
                            assert!(
                                !rt_fail.contact_failure_active(),
                                "{name}: recovery must advance contact epoch before provisional check"
                            );
                            assert_eq!(
                                rt_fail.stall_reason(),
                                None,
                                "{name}: stall must stay uncommitted while recovery checks provisional bit"
                            );
                            *handle_slot.lock().unwrap() = Some(rec);
                        }
                    }));
                });
                on_contact_failed_with(&w_fail, "load poll", stall);
                PROVISIONAL_STALL_HOOK.with(|slot| {
                    *slot.borrow_mut() = None;
                });
            });

            fail_thread.join().unwrap();
            recovery_handle
                .lock()
                .unwrap()
                .take()
                .expect("BeforeCommit hook spawned recovery thread")
                .join()
                .unwrap();

            assert_eq!(
                w.stall_reason(),
                None,
                "{name}: concurrent recovery seeing provisional bit must clear committed Unreachable"
            );
            assert!(!rt.transport_failure_pending());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn paused_clock_drives_liveness_now_ms_and_veto_thresholds() {
        let t0 = now_ms();
        tokio::time::advance(Duration::from_millis(250)).await;
        assert_eq!(now_ms() - t0, 250);

        let stale_worker = worker();
        stale_worker.runtime_state().unwrap().note_load_record();
        on_contact(&stale_worker);
        tokio::time::advance(DEFAULT_STALE - Duration::from_millis(1)).await;
        sweep_with(&stale_worker, DEFAULT_STALL, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(stale_worker.stall_reason(), None);
        tokio::time::advance(Duration::from_millis(1)).await;
        sweep_with(&stale_worker, DEFAULT_STALL, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(stale_worker.stall_reason(), Some(StallReason::Unreachable));
        on_contact(&stale_worker);
        assert_eq!(stale_worker.stall_reason(), None);

        on_contact_failed_with(&stale_worker, "kv stream", DEFAULT_STALL);
        assert_eq!(stale_worker.stall_reason(), None);
        tokio::time::advance(DEFAULT_STALL - Duration::from_millis(1)).await;
        sweep_with(&stale_worker, DEFAULT_STALL, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(stale_worker.stall_reason(), None);
        tokio::time::advance(Duration::from_millis(1)).await;
        sweep_with(&stale_worker, DEFAULT_STALL, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(stale_worker.stall_reason(), Some(StallReason::Unreachable));
        on_contact(&stale_worker);
        assert_eq!(stale_worker.stall_reason(), None);

        let wedge_worker = worker();
        tracked_pile(&wedge_worker, WEDGE_PILE);
        tokio::time::advance(DEFAULT_WEDGE - Duration::from_millis(1)).await;
        sweep_with(&wedge_worker, DEFAULT_STALL, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(wedge_worker.stall_reason(), None);
        tokio::time::advance(Duration::from_millis(1)).await;
        sweep_with(&wedge_worker, DEFAULT_STALL, DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(wedge_worker.stall_reason(), Some(StallReason::Wedged));
    }

    #[test]
    fn now_ms_outside_tokio_runtime_and_ms_at_stay_monotonic() {
        let before = now_ms();
        let paused_delta = thread::spawn(|| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .start_paused(true)
                .build()
                .expect("build paused runtime");
            rt.block_on(async {
                let start = now_ms();
                tokio::time::advance(Duration::from_secs(10_000)).await;
                now_ms() - start
            })
        })
        .join()
        .expect("paused thread");
        assert_eq!(paused_delta, 10_000_000);

        let after = now_ms();
        assert!(after >= before);
        assert!(after - before < 60_000);

        let base = Instant::now();
        assert!(ms_at(base) >= EPOCH_ORIGIN_MS);
        assert_eq!(ms_at(base + Duration::from_millis(250)) - ms_at(base), 250);
    }

    #[test]
    fn epoch_for_and_ms_since_stay_exact_across_epoch_regardless_of_order() {
        let origin = Instant::now();
        assert_eq!(
            epoch_for(origin + Duration::from_secs(10_000), origin),
            origin
        );
        let later = origin + Duration::from_secs(5);
        assert_eq!(epoch_for(origin, later), origin);
        assert_eq!(epoch_for(origin, origin), origin);

        let epoch = origin + Duration::from_secs(7_200);
        assert_eq!(ms_since(epoch, epoch), EPOCH_ORIGIN_MS);
        assert_eq!(
            ms_since(epoch, epoch + Duration::from_millis(250)),
            EPOCH_ORIGIN_MS + 250
        );

        let five_before = epoch - Duration::from_secs(5);
        assert_eq!(ms_since(epoch, five_before), EPOCH_ORIGIN_MS - 5_000);
        assert_eq!(
            ms_since(epoch, five_before + Duration::from_millis(10)) - ms_since(epoch, five_before),
            10
        );
        assert_eq!(
            ms_since(epoch, five_before + Duration::from_secs(10)) - ms_since(epoch, five_before),
            10_000
        );

        assert_eq!(ms_since(epoch, epoch - Duration::from_secs(3_600)), 0);
        assert_eq!(ms_since(epoch, epoch - Duration::from_secs(3_599)), 1_000);
        assert_eq!(ms_since(epoch, origin), 0);

        let sub_before = epoch - Duration::from_micros(500);
        let sub_after = epoch + Duration::from_micros(500);
        assert_eq!(ms_since(epoch, sub_before), EPOCH_ORIGIN_MS - 1);
        assert_eq!(ms_since(epoch, sub_after), EPOCH_ORIGIN_MS);
        assert_eq!(ms_since(epoch, sub_after) - ms_since(epoch, sub_before), 1);
        assert_eq!(
            ms_since(epoch, sub_before + Duration::from_secs(1_000)) - ms_since(epoch, sub_before),
            1_000_000
        );
        assert_eq!(
            ms_since(epoch, epoch - Duration::from_nanos(1)),
            EPOCH_ORIGIN_MS - 1
        );
        assert_eq!(
            ms_since(epoch, epoch - Duration::from_millis(1)),
            EPOCH_ORIGIN_MS - 1
        );
        assert_eq!(
            ms_since(epoch, epoch - Duration::from_nanos(1_000_001)),
            EPOCH_ORIGIN_MS - 2
        );

        let fresh_epoch = OnceLock::new();
        let ms_at_fresh = |at: Instant| {
            ms_since(
                *fresh_epoch.get_or_init(|| epoch_for(at, Instant::now())),
                at,
            )
        };
        let (paused_a, paused_b) = thread::spawn(|| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .start_paused(true)
                .build()
                .expect("build paused runtime");
            rt.block_on(async {
                tokio::time::advance(Duration::from_secs(10_000)).await;
                let a = tokio::time::Instant::now().into_std();
                tokio::time::advance(Duration::from_secs(5)).await;
                let b = tokio::time::Instant::now().into_std();
                (a, b)
            })
        })
        .join()
        .expect("paused thread");
        assert_eq!(ms_at_fresh(paused_b) - ms_at_fresh(paused_a), 5_000);

        let unpaused = Instant::now();
        assert_eq!(
            ms_at_fresh(unpaused + Duration::from_millis(50)) - ms_at_fresh(unpaused),
            50
        );
        assert!(ms_at_fresh(unpaused) >= EPOCH_ORIGIN_MS);
    }

    #[test]
    fn late_contact_paused_after_target_check_does_not_drop_replacements_queued_failure() {
        use std::sync::mpsc as std_mpsc;

        use crate::{identity::basic::tests::LIVENESS_GUARD_HOOK, worker::RuntimeType};

        let stall = Duration::from_secs(1);
        let build = |url: &str, engine: &str| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            )
        };

        for (mode, replacement_engine) in [
            ("incompatible", "grpc://eng-b:8000"),
            ("compatible", "grpc://eng-a:8000"),
        ] {
            for (name, _, recover) in RECOVERIES {
                let url = format!("grpc://w-late-contact-{mode}-{name}:8000");
                let old = build(&url, "grpc://eng-a:8000");
                let new = build(&url, replacement_engine);
                let rt = old.runtime_state().unwrap();
                rt.set_last_contact_for_test(1);

                let (paused_tx, paused_rx) = std_mpsc::channel();
                let (resume_tx, resume_rx) = std_mpsc::channel();
                let (w_old, rt_old) = (Arc::clone(&old), Arc::clone(&rt));
                let contact_thread = thread::spawn(move || {
                    LIVENESS_GUARD_HOOK.with(|slot| {
                        *slot.borrow_mut() = Some(Box::new(move || {
                            paused_tx.send(()).unwrap();
                            resume_rx
                                .recv_timeout(Duration::from_secs(5))
                                .expect("contact thread resumed");
                        }));
                    });
                    recover(&w_old, &rt_old);
                    LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
                });

                paused_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("old callback paused after target check");

                assert!(new.inherit_shared_state_from(old.as_ref()));
                old.abort_background_tasks();

                let (locked_tx, locked_rx) = std_mpsc::channel();
                let (unlock_tx, unlock_rx) = std_mpsc::channel();
                let rt_hold = Arc::clone(&rt);
                let hold_thread = thread::spawn(move || {
                    let _liveness = rt_hold.liveness_lock();
                    locked_tx.send(()).unwrap();
                    unlock_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("liveness lock released");
                });
                locked_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("liveness lock acquired");

                let w_fail = Arc::clone(&new);
                let fail_thread = thread::spawn(move || {
                    on_contact_failed_with(&w_fail, "primary transport", stall);
                });
                let deadline = Instant::now() + Duration::from_secs(5);
                while !rt.failure_queued_for_test() {
                    assert!(
                        Instant::now() < deadline,
                        "{mode}/{name}: replacement failure did not queue"
                    );
                    thread::yield_now();
                }

                resume_tx.send(()).unwrap();
                contact_thread.join().unwrap();

                unlock_tx.send(()).unwrap();
                hold_thread.join().unwrap();
                fail_thread.join().unwrap();

                assert!(
                    rt.transport_failure_pending(),
                    "{mode}/{name}: late contact must not drop replacement's queued failure"
                );
                assert_eq!(
                    new.stall_reason(),
                    Some(StallReason::Unreachable),
                    "{mode}/{name}: replacement must still become Unreachable"
                );

                // The replacement's own reconnect clears Unreachable across repeated cycles.
                let new_hook = transport_hook_of(new.as_ref());
                new_hook(TransportState::Connected);
                assert_eq!(new.stall_reason(), None, "{mode}/{name}: first reconnect");
                assert!(!rt.transport_failure_pending());

                rt.set_last_contact_for_test(1);
                on_contact_failed_with(&new, "primary transport", stall);
                assert_eq!(
                    new.stall_reason(),
                    Some(StallReason::Unreachable),
                    "{mode}/{name}: second failure"
                );
                new_hook(TransportState::Connected);
                assert_eq!(
                    new.stall_reason(),
                    None,
                    "{mode}/{name}: repeated reconnect on same transport hook must work"
                );
                assert!(!rt.transport_failure_pending());
            }
        }
    }

    #[test]
    fn shared_transport_hook_failed_callback_does_not_swap_replacements_breaker_into_pending_connected(
    ) {
        use std::sync::{atomic::AtomicBool, mpsc as std_mpsc, Mutex};

        use crate::{
            health::circuit_breaker::CircuitState, identity::basic::tests::LIVENESS_GUARD_HOOK,
        };

        let build = |threshold| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new("grpc://w-hook-shared-view:8000")
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold: threshold,
                        ..CircuitBreakerConfig::default()
                    })
                    .build(),
            )
        };

        let old = build(3);
        old.set_stall(Some(StallReason::Unreachable));
        let hook = transport_hook_of(old.as_ref());
        let replacement = build(1);
        let rt = old.runtime_state().unwrap();

        let (resume_failed_tx, resume_failed_rx) = std_mpsc::channel();
        let failed_handle: Arc<Mutex<Option<thread::JoinHandle<()>>>> = Arc::new(Mutex::new(None));
        let reached = Arc::new(AtomicBool::new(false));
        let (old_hook, repl_hook, hook_for_fail, handle_slot, seen) = (
            Arc::clone(&old),
            Arc::clone(&replacement),
            Arc::clone(&hook),
            Arc::clone(&failed_handle),
            Arc::clone(&reached),
        );
        let resume_failed_rx = Mutex::new(Some(resume_failed_rx));

        LIVENESS_HOOK.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move |at| {
                if at == LivenessHook::ContactBeforeLivenessLock
                    && !seen.swap(true, Ordering::AcqRel)
                {
                    assert!(repl_hook.inherit_shared_state_from(old_hook.as_ref()));
                    repl_hook.record_circuit_breaker_outcome(false);
                    assert_eq!(repl_hook.circuit_breaker_state(), CircuitState::Open);

                    let (failed_paused_tx, failed_paused_rx) = std_mpsc::channel();
                    let rx = resume_failed_rx.lock().unwrap().take().unwrap();
                    let fail_cb = Arc::clone(&hook_for_fail);
                    let handle = thread::spawn(move || {
                        LIVENESS_GUARD_HOOK.with(|slot| {
                            *slot.borrow_mut() = Some(Box::new(move || {
                                failed_paused_tx.send(()).unwrap();
                                rx.recv_timeout(Duration::from_secs(5))
                                    .expect("failed callback resumed");
                            }));
                        });
                        fail_cb(TransportState::Failed);
                        LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
                    });
                    failed_paused_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("failed callback paused after target check");
                    *handle_slot.lock().unwrap() = Some(handle);
                }
            }));
        });
        hook(TransportState::Connected);
        LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        assert!(reached.load(Ordering::Acquire));

        assert_eq!(
            replacement.circuit_breaker_state(),
            CircuitState::Open,
            "concurrent Failed on shared hook must not swap replacement breaker into older Connected"
        );
        assert!(!replacement.is_available());
        assert!(!replacement.published_available());
        assert!(!replacement.routing_state().can_execute);

        resume_failed_tx.send(()).unwrap();
        failed_handle
            .lock()
            .unwrap()
            .take()
            .expect("failed callback spawned")
            .join()
            .unwrap();

        assert_eq!(replacement.circuit_breaker_state(), CircuitState::Open);
        assert!(rt.transport_failure_pending());

        // Active replacement's own reconnect after an outage still resets its own breaker.
        rt.set_last_contact_for_test(1);
        on_contact_failed_with(&replacement, "primary transport", Duration::from_secs(1));
        assert_eq!(replacement.stall_reason(), Some(StallReason::Unreachable));
        hook(TransportState::Connected);
        assert_eq!(replacement.stall_reason(), None);
        assert_eq!(replacement.circuit_breaker_state(), CircuitState::Closed);
        assert!(replacement.is_available());
    }

    #[test]
    fn late_disconnect_callback_racing_replacement_never_marks_replacement_unreachable() {
        use std::sync::mpsc as std_mpsc;

        use crate::{
            health::circuit_breaker::CircuitState, identity::basic::tests::LIVENESS_GUARD_HOOK,
            worker::RuntimeType,
        };

        let stall = Duration::from_secs(1);
        let build = |url: &str, engine: &str, key: &str, threshold: u32| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            spec.api_key = Some(key.to_string());
            Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold: threshold,
                        ..CircuitBreakerConfig::default()
                    })
                    .build(),
            )
        };

        type FailCall = fn(&Arc<dyn Worker>, Duration);
        let fail_paths: [(&str, FailCall); 2] = [
            ("on_contact_failed", |w, s| {
                on_contact_failed_with(w, "load poll", s);
            }),
            ("transport_hook", |w, _| {
                transport_hook_of(w.as_ref())(TransportState::Failed);
            }),
        ];

        // 1. Paused at LIVENESS_GUARD_HOOK (before queue_contact_failure) across replacement.
        for (name, fail_fn) in fail_paths {
            let url = format!("grpc://w-late-fail-before-queue-{name}:8000");
            let old = build(&url, "grpc://eng-a:8000", "k1", 3);
            let new = build(&url, "grpc://eng-b:8000", "k1", 3);
            let rt = old.runtime_state().unwrap();
            rt.set_last_contact_for_test(1);
            let seq_before = rt.contact_failure_seq();

            let (paused_tx, paused_rx) = std_mpsc::channel();
            let (resume_tx, resume_rx) = std_mpsc::channel();
            let w_old = Arc::clone(&old);
            let handle = thread::spawn(move || {
                LIVENESS_GUARD_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move || {
                        paused_tx.send(()).unwrap();
                        resume_rx
                            .recv_timeout(Duration::from_secs(5))
                            .expect("failed thread resumed");
                    }));
                });
                fail_fn(&w_old, stall);
                LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
            });

            paused_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("old failure paused before queue");
            assert!(new.inherit_shared_state_from(old.as_ref()));
            old.abort_background_tasks();
            resume_tx.send(()).unwrap();
            handle.join().unwrap();

            assert_eq!(
                new.stall_reason(),
                None,
                "{name}: late failure before queue must not mark replacement Unreachable"
            );
            assert!(!rt.transport_failure_pending());
            assert!(!rt.contact_failure_active());
            assert_eq!(rt.contact_failure_seq(), seq_before);
        }

        // 2. Paused at FailureBeforeLivenessLock (after queue_contact_failure, before lock).
        for (name, fail_fn) in fail_paths {
            for (case, key_b, engine_b) in [
                ("diff-engine", "k1", "grpc://eng-b:8000"),
                ("diff-key", "k2", "grpc://eng-a:8000"),
            ] {
                let url = format!("grpc://w-late-fail-before-lock-{name}-{case}:8000");
                let old = build(&url, "grpc://eng-a:8000", "k1", 3);
                let new = build(&url, engine_b, key_b, 3);
                let rt = old.runtime_state().unwrap();
                rt.set_last_contact_for_test(1);

                let (paused_tx, paused_rx) = std_mpsc::channel();
                let (resume_tx, resume_rx) = std_mpsc::channel();
                let w_old = Arc::clone(&old);
                let handle = thread::spawn(move || {
                    LIVENESS_HOOK.with(|slot| {
                        *slot.borrow_mut() = Some(Box::new(move |at| {
                            if at == LivenessHook::FailureBeforeLivenessLock {
                                paused_tx.send(()).unwrap();
                                resume_rx
                                    .recv_timeout(Duration::from_secs(5))
                                    .expect("failed thread resumed");
                            }
                        }));
                    });
                    fail_fn(&w_old, stall);
                    LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
                });

                paused_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("old failure paused before liveness lock");
                assert!(new.inherit_shared_state_from(old.as_ref()));
                old.abort_background_tasks();
                resume_tx.send(()).unwrap();
                handle.join().unwrap();

                assert_eq!(
                    new.stall_reason(),
                    None,
                    "{name}/{case}: late failure after queue must not mark replacement Unreachable"
                );
                assert!(!rt.transport_failure_pending());
                assert!(
                    !rt.contact_failure_active(),
                    "{name}/{case}: stale queued failure count must be cleared"
                );
            }
        }

        // 3. Stale cancel must not erase a newer failure queued by the replacement.
        {
            let url = "grpc://w-late-fail-keeps-newer-failure:8000";
            let old = build(url, "grpc://eng-a:8000", "k1", 3);
            let new = build(url, "grpc://eng-b:8000", "k1", 3);
            let rt = old.runtime_state().unwrap();
            rt.set_last_contact_for_test(1);

            let (paused_tx, paused_rx) = std_mpsc::channel();
            let (resume_tx, resume_rx) = std_mpsc::channel();
            let w_old = Arc::clone(&old);
            let handle = thread::spawn(move || {
                LIVENESS_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move |at| {
                        if at == LivenessHook::FailureBeforeLivenessLock {
                            paused_tx.send(()).unwrap();
                            resume_rx
                                .recv_timeout(Duration::from_secs(5))
                                .expect("old failure resumed");
                        }
                    }));
                });
                on_contact_failed_with(&w_old, "primary transport", stall);
                LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
            });

            paused_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("old failure paused");
            assert!(new.inherit_shared_state_from(old.as_ref()));
            old.abort_background_tasks();

            let seq_after_old = rt.contact_failure_seq();
            let (new_paused_tx, new_paused_rx) = std_mpsc::channel();
            let (new_resume_tx, new_resume_rx) = std_mpsc::channel();
            let w_new = Arc::clone(&new);
            let new_fail = thread::spawn(move || {
                LIVENESS_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move |at| {
                        if at == LivenessHook::FailureBeforeLivenessLock {
                            new_paused_tx.send(()).unwrap();
                            new_resume_rx
                                .recv_timeout(Duration::from_secs(5))
                                .expect("new failure resumed");
                        }
                    }));
                });
                on_contact_failed_with(&w_new, "primary transport", stall);
                LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
            });
            new_paused_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("new failure queued before liveness lock");
            assert_ne!(rt.contact_failure_seq(), seq_after_old);

            resume_tx.send(()).unwrap();
            handle.join().unwrap();
            assert!(
                rt.contact_failure_active(),
                "stale cancel must keep newer queued replacement failure active"
            );
            assert!(rt.failure_queued_for_test());

            new_resume_tx.send(()).unwrap();
            new_fail.join().unwrap();

            assert!(rt.transport_failure_pending());
            assert!(!rt.failure_queued_for_test());
            assert_eq!(new.stall_reason(), Some(StallReason::Unreachable));
        }

        // 4. Rapid replace gen 0 -> gen 1 -> gen 2: late gen 0 and gen 1 callbacks ignored, gen 2 works.
        {
            let url = "grpc://w-rapid-gen-chain:8000";
            let g0 = build(url, "grpc://eng-a:8000", "k0", 3);
            let g1 = build(url, "grpc://eng-b:8000", "k1", 2);
            let g2 = build(url, "grpc://eng-c:8000", "k2", 1);
            let h0 = transport_hook_of(g0.as_ref());
            assert!(g1.inherit_shared_state_from(g0.as_ref()));
            g0.abort_background_tasks();
            let h1 = transport_hook_of(g1.as_ref());
            assert!(g2.inherit_shared_state_from(g1.as_ref()));
            g1.abort_background_tasks();
            let h2 = transport_hook_of(g2.as_ref());

            let rt = g2.runtime_state().unwrap();
            rt.set_last_contact_for_test(1);

            h0(TransportState::Failed);
            h1(TransportState::Failed);
            on_contact_failed_with(&g0, "primary transport", stall);
            on_contact_failed_with(&g1, "primary transport", stall);
            assert_eq!(g2.stall_reason(), None);
            assert!(!rt.transport_failure_pending());

            h2(TransportState::Failed);
            assert_eq!(g2.stall_reason(), Some(StallReason::Unreachable));
            assert!(rt.transport_failure_pending());

            h0(TransportState::Connected);
            h1(TransportState::Connected);
            on_contact(&g0);
            on_contact(&g1);
            assert_eq!(g2.stall_reason(), Some(StallReason::Unreachable));
            assert!(rt.transport_failure_pending());

            g2.record_circuit_breaker_outcome(false);
            assert_eq!(g2.circuit_breaker_state(), CircuitState::Open);
            h2(TransportState::Connected);
            assert_eq!(g2.stall_reason(), None);
            assert!(!rt.transport_failure_pending());
            assert_eq!(g2.circuit_breaker_state(), CircuitState::Closed);
        }
    }

    #[test]
    fn late_contact_paused_before_liveness_lock_after_key_rotation_or_removal_keeps_unreachable() {
        use crate::worker::RuntimeType;

        let build = |url: &str, key: &str| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some("grpc://eng-a:8000".to_string());
            spec.api_key = Some(key.to_string());
            Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            )
        };

        for (name, point, recover) in RECOVERIES {
            let url = format!("grpc://w-key-rotate-lock-{name}:8000");
            let old = build(&url, "k1");
            old.set_stall(Some(StallReason::Unreachable));
            let new = build(&url, "k2");
            let (next, prev) = (Arc::clone(&new), Arc::clone(&old));
            recover_around((point, recover), &old, move || {
                assert!(next.inherit_shared_state_from(prev.as_ref()));
                prev.abort_background_tasks();
            });
            assert_eq!(
                new.stall_reason(),
                Some(StallReason::Unreachable),
                "{name}: key-rotated replacement with distinct slot must keep Unreachable"
            );

            let rem_url = format!("grpc://w-removed-lock-{name}:8000");
            let doomed = build(&rem_url, "k1");
            doomed.set_stall(Some(StallReason::Unreachable));
            let prev = Arc::clone(&doomed);
            recover_around((point, recover), &doomed, move || {
                prev.abort_background_tasks();
            });
            assert_eq!(
                doomed.stall_reason(),
                Some(StallReason::Unreachable),
                "{name}: retired worker must not clear Unreachable"
            );
        }
    }

    #[test]
    fn stale_failure_paused_before_queue_preserves_replacements_queued_failure_against_reconnect() {
        use std::sync::mpsc as std_mpsc;

        use crate::{health::circuit_breaker::CircuitState, worker::RuntimeType};

        let stall = Duration::from_secs(1);
        let build = |url: &str, engine: &str, threshold: u32| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold: threshold,
                        ..CircuitBreakerConfig::default()
                    })
                    .build(),
            )
        };

        type FailCall = fn(&Arc<dyn Worker>, Duration);
        let fail_paths: [(&str, FailCall); 2] = [
            ("on_contact_failed", |w, s| {
                on_contact_failed_with(w, "load poll", s);
            }),
            ("transport_hook", |w, _| {
                transport_hook_of(w.as_ref())(TransportState::Failed);
            }),
        ];

        for (name, fail_fn) in fail_paths {
            let url = format!("grpc://w-cancel-preserves-queued-{name}:8000");
            let old = build(&url, "grpc://eng-a:8000", 3);
            let new = build(&url, "grpc://eng-b:8000", 1);
            let rt = old.runtime_state().unwrap();
            old.set_stall(Some(StallReason::Unreachable));

            // 1. Stale failure passes its initial slot check and pauses right before queueing.
            let (old_paused_tx, old_paused_rx) = std_mpsc::channel();
            let (old_resume_tx, old_resume_rx) = std_mpsc::channel();
            let w_old = Arc::clone(&old);
            let old_fail = thread::spawn(move || {
                LIVENESS_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move |at| {
                        if at == LivenessHook::FailureBeforeQueue {
                            old_paused_tx.send(()).unwrap();
                            old_resume_rx
                                .recv_timeout(Duration::from_secs(5))
                                .expect("old failure resumed");
                        }
                    }));
                });
                fail_fn(&w_old, stall);
                LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
            });
            old_paused_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("old failure paused before queue");

            // 2. Incompatible replacement takes over with an open breaker.
            assert!(new.inherit_shared_state_from(old.as_ref()));
            old.abort_background_tasks();
            new.record_circuit_breaker_outcome(false);
            assert_eq!(new.circuit_breaker_state(), CircuitState::Open);

            // 3. Replacement reconnect advances epoch and pauses before liveness_lock.
            let (c_paused_tx, c_paused_rx) = std_mpsc::channel();
            let (c_resume_tx, c_resume_rx) = std_mpsc::channel();
            let w_conn = Arc::clone(&new);
            let c_new = thread::spawn(move || {
                LIVENESS_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move |at| {
                        if at == LivenessHook::ContactBeforeLivenessLock {
                            c_paused_tx.send(()).unwrap();
                            c_resume_rx
                                .recv_timeout(Duration::from_secs(5))
                                .expect("reconnect resumed");
                        }
                    }));
                });
                on_contact(&w_conn);
                LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
            });
            c_paused_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("replacement reconnect paused before liveness lock");

            // 4. Replacement's own failure queues in the new epoch and pauses before liveness_lock.
            let (f_paused_tx, f_paused_rx) = std_mpsc::channel();
            let (f_resume_tx, f_resume_rx) = std_mpsc::channel();
            let w_new = Arc::clone(&new);
            let f_new = thread::spawn(move || {
                LIVENESS_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move |at| {
                        if at == LivenessHook::FailureBeforeLivenessLock {
                            f_paused_tx.send(()).unwrap();
                            f_resume_rx
                                .recv_timeout(Duration::from_secs(5))
                                .expect("replacement failure resumed");
                        }
                    }));
                });
                on_contact_failed_with(&w_new, "primary transport", stall);
                LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
            });
            f_paused_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("replacement failure queued before liveness lock");

            // 5. Stale failure resumes after F_new queued and must leave F_new's queued state active.
            old_resume_tx.send(()).unwrap();
            old_fail.join().unwrap();
            assert!(
                rt.contact_failure_active(),
                "{name}: stale failure must not disturb replacement's queued failure"
            );

            // 6. C_new acquires liveness_lock before F_new and must keep Unreachable and open cb.
            c_resume_tx.send(()).unwrap();
            c_new.join().unwrap();
            assert_eq!(
                new.stall_reason(),
                Some(StallReason::Unreachable),
                "{name}: reconnect must not clear Unreachable while replacement failure is queued"
            );
            assert_eq!(
                new.circuit_breaker_state(),
                CircuitState::Open,
                "{name}: reconnect must not reset replacement's open circuit breaker"
            );

            // 7. F_new commits TRANSPORT_FAILED_BIT and drains the queued counter to zero.
            f_resume_tx.send(()).unwrap();
            f_new.join().unwrap();
            assert_eq!(new.stall_reason(), Some(StallReason::Unreachable));
            assert_eq!(new.circuit_breaker_state(), CircuitState::Open);
            assert!(rt.transport_failure_pending());
            assert!(!rt.failure_queued_for_test());

            // 8. A fresh reconnect on the active replacement still recovers cleanly.
            on_contact(&new);
            assert_eq!(new.stall_reason(), None, "{name}: fresh reconnect recovers");
            assert_eq!(new.circuit_breaker_state(), CircuitState::Closed);
            assert!(!rt.transport_failure_pending());
        }
    }

    #[test]
    fn stale_disconnect_paused_before_queue_does_not_invalidate_replacements_reconnect() {
        use std::sync::mpsc as std_mpsc;

        use crate::{identity::basic::tests::LIVENESS_GUARD_HOOK, worker::RuntimeType};

        let stall = Duration::from_secs(1);
        let build = |url: &str, engine: &str| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            )
        };

        type FailCall = fn(&Arc<dyn Worker>, Duration);
        let fail_paths: [(&str, FailCall); 2] = [
            ("on_contact_failed", |w, s| {
                on_contact_failed_with(w, "load poll", s);
            }),
            ("transport_hook", |w, _| {
                transport_hook_of(w.as_ref())(TransportState::Failed);
            }),
        ];

        for (name, fail_fn) in fail_paths {
            let url = format!("grpc://w-stale-fail-vs-reconnect-{name}:8000");
            let old = build(&url, "grpc://eng-a:8000");
            let new = build(&url, "grpc://eng-b:8000");
            let rt = old.runtime_state().unwrap();
            old.set_stall(Some(StallReason::Unreachable));

            let (old_paused_tx, old_paused_rx) = std_mpsc::channel();
            let (old_resume_tx, old_resume_rx) = std_mpsc::channel();
            let w_old = Arc::clone(&old);
            let old_fail = thread::spawn(move || {
                LIVENESS_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move |at| {
                        if at == LivenessHook::FailureBeforeQueue {
                            old_paused_tx.send(()).unwrap();
                            old_resume_rx
                                .recv_timeout(Duration::from_secs(5))
                                .expect("old failure resumed");
                        }
                    }));
                });
                fail_fn(&w_old, stall);
                LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
            });
            old_paused_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("old failure paused before queue");

            assert!(new.inherit_shared_state_from(old.as_ref()));
            old.abort_background_tasks();

            let (conn_paused_tx, conn_paused_rx) = std_mpsc::channel();
            let (conn_resume_tx, conn_resume_rx) = std_mpsc::channel();
            let w_conn = Arc::clone(&new);
            let reconnect = thread::spawn(move || {
                LIVENESS_GUARD_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move || {
                        conn_paused_tx.send(()).unwrap();
                        conn_resume_rx
                            .recv_timeout(Duration::from_secs(5))
                            .expect("reconnect resumed");
                    }));
                });
                on_contact(&w_conn);
                LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
            });
            conn_paused_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("replacement reconnect captured sequence");

            old_resume_tx.send(()).unwrap();
            old_fail.join().unwrap();

            conn_resume_tx.send(()).unwrap();
            reconnect.join().unwrap();

            assert_eq!(
                new.stall_reason(),
                None,
                "{name}: canceled stale disconnect must not invalidate replacement reconnect"
            );
            assert!(!rt.contact_failure_active());
            assert!(!rt.transport_failure_pending());
        }
    }

    #[test]
    fn rejected_stale_contact_does_not_refresh_replacements_contact_clock() {
        use std::sync::mpsc as std_mpsc;

        use crate::{identity::basic::tests::LIVENESS_GUARD_HOOK, worker::RuntimeType};

        let stall = Duration::from_secs(1);
        let build = |url: &str, engine: &str| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            )
        };

        for (name, _, recover) in RECOVERIES {
            let url = format!("grpc://w-stale-clock-{name}:8000");
            let old = build(&url, "grpc://eng-a:8000");
            let new = build(&url, "grpc://eng-b:8000");
            let rt = old.runtime_state().unwrap();
            rt.set_last_contact_for_test(1);

            let (paused_tx, paused_rx) = std_mpsc::channel();
            let (resume_tx, resume_rx) = std_mpsc::channel();
            let (w_old, rt_old) = (Arc::clone(&old), Arc::clone(&rt));
            let stale_contact = thread::spawn(move || {
                LIVENESS_GUARD_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move || {
                        paused_tx.send(()).unwrap();
                        resume_rx
                            .recv_timeout(Duration::from_secs(5))
                            .expect("stale contact resumed");
                    }));
                });
                recover(&w_old, &rt_old);
                LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
            });
            paused_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("stale contact paused after guard");

            assert!(new.inherit_shared_state_from(old.as_ref()));
            old.abort_background_tasks();

            resume_tx.send(()).unwrap();
            stale_contact.join().unwrap();

            assert!(
                rt.contact_age() >= stall,
                "{name}: rejected stale contact must not refresh replacement contact_age"
            );
            on_contact_failed_with(&new, "primary transport", stall);
            assert_eq!(
                new.stall_reason(),
                Some(StallReason::Unreachable),
                "{name}: replacement failure must still mark Unreachable immediately"
            );
        }

        let live = build("grpc://w-seq-vs-stamp:8000", "grpc://eng-a:8000");
        let rt = live.runtime_state().unwrap();
        for _ in 0..200 {
            on_contact(&live);
            rt.set_last_contact_for_test(1);
            let seq = rt.contact_failure_seq();
            let ms = now_ms();
            let start = Arc::new(std::sync::Barrier::new(2));
            let (b1, rt1) = (Arc::clone(&start), Arc::clone(&rt));
            let t_contact = thread::spawn(move || {
                b1.wait();
                rt1.note_contact_if_failure_seq(seq, ms, || true)
            });
            let (b2, w2) = (Arc::clone(&start), Arc::clone(&live));
            let t_fail = thread::spawn(move || {
                b2.wait();
                on_contact_failed_with(&w2, "primary transport", stall);
            });
            let recorded = t_contact.join().unwrap();
            t_fail.join().unwrap();
            assert!(
                rt.transport_failure_pending(),
                "both valid orderings must leave transport failure pending"
            );
            if !recorded {
                assert!(
                    rt.contact_age() >= stall,
                    "rejected note_contact_if_failure_seq must never stamp last_contact_ms"
                );
                assert_eq!(
                    live.stall_reason(),
                    Some(StallReason::Unreachable),
                    "failure winning against rejected contact must mark Unreachable immediately"
                );
            }
        }
    }

    #[test]
    fn token_progress_clears_wedged_despite_concurrent_recent_contact_failure() {
        use std::sync::mpsc as std_mpsc;

        use crate::identity::basic::tests::LIVENESS_GUARD_HOOK;

        let stall = Duration::from_secs(60);
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-token-wedged-seq:8000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        let rt = w.runtime_state().unwrap();
        on_contact(&w);
        w.set_stall(Some(StallReason::Wedged));

        let (paused_tx, paused_rx) = std_mpsc::channel();
        let (resume_tx, resume_rx) = std_mpsc::channel();
        let (w_tok, rt_tok) = (Arc::clone(&w), Arc::clone(&rt));
        let token_thread = thread::spawn(move || {
            LIVENESS_GUARD_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    paused_tx.send(()).unwrap();
                    resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("token thread resumed");
                }));
            });
            on_token_progress_on(&rt_tok, &w_tok, now_ms());
            LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("token paused after capturing failure seq");

        on_contact_failed_with(&w, "load poll", stall);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.transport_failure_pending());

        resume_tx.send(()).unwrap();
        token_thread.join().unwrap();

        assert_eq!(
            w.stall_reason(),
            None,
            "token progress must still clear Wedged when a concurrent failure left contact recent"
        );
        assert!(
            rt.transport_failure_pending(),
            "concurrent failure must stay pending when token sequence was stale"
        );

        let short_stall = Duration::from_secs(1);
        rt.set_last_contact_for_test(1);
        w.set_stall(Some(StallReason::Wedged));
        let (paused_tx, paused_rx) = std_mpsc::channel();
        let (resume_tx, resume_rx) = std_mpsc::channel();
        let (w_tok, rt_tok) = (Arc::clone(&w), Arc::clone(&rt));
        let token_thread = thread::spawn(move || {
            LIVENESS_GUARD_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    paused_tx.send(()).unwrap();
                    resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("token thread resumed");
                }));
            });
            on_token_progress_on(&rt_tok, &w_tok, now_ms());
            LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("second token paused");

        on_contact_failed_with(&w, "load poll", short_stall);
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));

        resume_tx.send(()).unwrap();
        token_thread.join().unwrap();

        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "stale token sequence must still not clear Unreachable"
        );
    }

    #[test]
    fn rejected_token_keeps_wedged_while_own_disconnect_behind_stale_contact_is_queued() {
        use std::sync::mpsc as std_mpsc;

        use crate::identity::basic::tests::LIVENESS_GUARD_HOOK;

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-token-wedged-queued-fail:8000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let rt = w.runtime_state().unwrap();
        rt.set_last_contact_for_test(1);
        assert!(rt.contact_age() >= thresholds().0);
        w.set_stall(Some(StallReason::Wedged));
        assert!(!w.is_available());
        assert!(!w.published_available());

        let (tok_paused_tx, tok_paused_rx) = std_mpsc::channel();
        let (tok_resume_tx, tok_resume_rx) = std_mpsc::channel();
        let (w_tok, rt_tok) = (Arc::clone(&w), Arc::clone(&rt));
        let token_thread = thread::spawn(move || {
            LIVENESS_GUARD_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    tok_paused_tx.send(()).unwrap();
                    tok_resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("token resumed");
                }));
            });
            on_token_progress_on(&rt_tok, &w_tok, now_ms());
            LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        tok_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("token paused after sequence capture");

        let (fail_paused_tx, fail_paused_rx) = std_mpsc::channel();
        let (fail_resume_tx, fail_resume_rx) = std_mpsc::channel();
        let w_fail = Arc::clone(&w);
        let fail_thread = thread::spawn(move || {
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |at| {
                    if at == LivenessHook::FailureBeforeLivenessLock {
                        fail_paused_tx.send(()).unwrap();
                        fail_resume_rx
                            .recv_timeout(Duration::from_secs(5))
                            .expect("disconnect resumed");
                    }
                }));
            });
            on_contact_failed(&w_fail, "primary transport");
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        fail_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("disconnect queued before liveness lock");

        tok_resume_tx.send(()).unwrap();
        token_thread.join().unwrap();

        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "rejected token must retain Wedged while the worker's own disconnect is queued"
        );
        assert!(
            !w.published_available(),
            "rejected token must not publish availability while the worker's own disconnect is queued"
        );
        assert!(
            !w.is_available(),
            "rejected token must not readmit worker while the worker's own disconnect is queued"
        );
        assert!(!w.routing_state().eligible());

        fail_resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();

        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(!w.published_available());
        assert!(!w.is_available());
        assert!(rt.transport_failure_pending());
    }

    pub(crate) fn defer_token_behind_queued_disconnect(
        w: &Arc<dyn Worker>,
    ) -> (std_mpsc::Sender<()>, thread::JoinHandle<()>) {
        use crate::identity::basic::tests::LIVENESS_GUARD_HOOK;

        let rt = w.runtime_state().unwrap();
        rt.set_last_contact_for_test(1);
        rt.note_engine_stall(true);
        w.set_stall(Some(StallReason::Wedged));

        let (tok_paused_tx, tok_paused_rx) = std_mpsc::channel();
        let (tok_resume_tx, tok_resume_rx) = std_mpsc::channel();
        let (w_tok, rt_tok) = (Arc::clone(w), Arc::clone(&rt));
        let token_thread = thread::spawn(move || {
            LIVENESS_GUARD_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    tok_paused_tx.send(()).unwrap();
                    tok_resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("token resumed");
                }));
            });
            on_token_progress_on(&rt_tok, &w_tok, now_ms());
            LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        tok_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("token paused");

        let (fail_paused_tx, fail_paused_rx) = std_mpsc::channel();
        let (fail_resume_tx, fail_resume_rx) = std_mpsc::channel();
        let w_fail = Arc::clone(w);
        let fail_thread = thread::spawn(move || {
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |at| {
                    if at == LivenessHook::FailureBeforeLivenessLock {
                        fail_paused_tx.send(()).unwrap();
                        fail_resume_rx
                            .recv_timeout(Duration::from_secs(5))
                            .expect("disconnect resumed");
                    }
                }));
            });
            on_contact_failed(&w_fail, "primary transport");
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        fail_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("disconnect queued");

        tok_resume_tx.send(()).unwrap();
        token_thread.join().unwrap();
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        assert!(!w.published_available());
        assert!(!w.is_available());
        (fail_resume_tx, fail_thread)
    }

    #[test]
    fn reconnect_superseding_queued_disconnect_applies_deferred_token_wedged_clear() {
        use crate::worker::RuntimeType;

        let build = |url: &str, engine: &str| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let w = build(
            "grpc://w-deferred-wedged-reconnect:8000",
            "grpc://eng-a:8000",
        );
        let rt = w.runtime_state().unwrap();
        let (fail_resume_tx, fail_thread) = defer_token_behind_queued_disconnect(&w);

        on_contact(&w);
        assert_eq!(
            w.stall_reason(),
            None,
            "reconnect superseding queued disconnect must apply deferred token progress clear"
        );
        assert!(!rt.engine_stalled());
        assert!(w.published_available());
        assert!(w.is_available());

        fail_resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();
        assert_eq!(w.stall_reason(), None);
        assert!(!rt.transport_failure_pending());
        assert!(!rt.engine_stalled());

        let old = build("grpc://w-deferred-wedged-replace:8000", "grpc://eng-a:8000");
        let new = build("grpc://w-deferred-wedged-replace:8000", "grpc://eng-b:8000");
        let (fail_resume_tx, fail_thread) = defer_token_behind_queued_disconnect(&old);
        assert!(new.inherit_shared_state_from(old.as_ref()));
        old.abort_background_tasks();
        assert_eq!(new.stall_reason(), Some(StallReason::Wedged));
        on_contact(&new);
        assert_eq!(
            new.stall_reason(),
            Some(StallReason::Wedged),
            "incompatible replacement must not inherit prior slot's deferred token progress"
        );
        fail_resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();
        assert_eq!(new.stall_reason(), Some(StallReason::Wedged));

        let probed = build("grpc://w-deferred-wedged-probe:8000", "grpc://eng-a:8000");
        let probed_rt = probed.runtime_state().unwrap();
        let (fail_resume_tx, fail_thread) = defer_token_behind_queued_disconnect(&probed);
        on_probe_passed(&probed);
        assert_eq!(probed.stall_reason(), None);
        assert!(!probed_rt.engine_stalled());
        fail_resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();
        assert_eq!(probed.stall_reason(), None);

        let plain = build("grpc://w-wedged-contact-only:8000", "grpc://eng-a:8000");
        let plain_rt = plain.runtime_state().unwrap();
        plain_rt.note_engine_stall(true);
        plain.set_stall(Some(StallReason::Wedged));
        on_contact(&plain);
        assert_eq!(
            plain.stall_reason(),
            Some(StallReason::Wedged),
            "reconnect without deferred token progress must leave Wedged standing"
        );
    }

    #[test]
    fn pushed_engine_stall_report_clears_deferred_token_wedged_clear() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-pushed-stall-clears-deferred:8000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let rt = w.runtime_state().unwrap();
        let (fail_resume_tx, fail_thread) = defer_token_behind_queued_disconnect(&w);

        on_load_report_with(
            &w,
            0,
            Some(Duration::from_secs(10)),
            true,
            None,
            thresholds().1,
        );
        on_contact(&w);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "pushed stall report must clear deferred token progress before reconnect"
        );
        assert!(rt.engine_stalled());
        assert!(!w.published_available());
        assert!(!w.is_available());

        fail_resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());
        assert!(!w.published_available());
        assert!(!w.is_available());
    }

    #[test]
    fn delayed_token_does_not_clear_or_defer_wedged_set_by_newer_engine_stall_report() {
        use std::sync::mpsc as std_mpsc;

        use crate::identity::basic::tests::LIVENESS_GUARD_HOOK;

        let build = |url: &str| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let w = build("grpc://w-delayed-token-defer-gen:8000");
        let rt = w.runtime_state().unwrap();
        rt.set_last_contact_for_test(1);
        assert!(rt.contact_age() >= thresholds().0);

        let (tok_paused_tx, tok_paused_rx) = std_mpsc::channel();
        let (tok_resume_tx, tok_resume_rx) = std_mpsc::channel();
        let (w_tok, rt_tok) = (Arc::clone(&w), Arc::clone(&rt));
        let token_thread = thread::spawn(move || {
            LIVENESS_GUARD_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    tok_paused_tx.send(()).unwrap();
                    tok_resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("token resumed");
                }));
            });
            on_token_progress_on(&rt_tok, &w_tok, now_ms());
            LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        tok_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("token paused after capture");

        let (fail_paused_tx, fail_paused_rx) = std_mpsc::channel();
        let (fail_resume_tx, fail_resume_rx) = std_mpsc::channel();
        let w_fail = Arc::clone(&w);
        let fail_thread = thread::spawn(move || {
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |at| {
                    if at == LivenessHook::FailureBeforeLivenessLock {
                        fail_paused_tx.send(()).unwrap();
                        fail_resume_rx
                            .recv_timeout(Duration::from_secs(5))
                            .expect("disconnect resumed");
                    }
                }));
            });
            on_contact_failed(&w_fail, "primary transport");
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        fail_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("disconnect queued");

        on_load_report_with(
            &w,
            0,
            Some(Duration::from_secs(10)),
            true,
            None,
            thresholds().1,
        );
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());
        assert!(!w.published_available());

        tok_resume_tx.send(()).unwrap();
        token_thread.join().unwrap();
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());
        assert!(!w.published_available());
        assert!(!w.is_available());

        on_probe_passed(&w);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "passing probe must not erase Wedged established after the delayed token"
        );
        assert!(rt.engine_stalled());
        assert!(!w.published_available());
        assert!(!w.is_available());

        fail_resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());
        assert!(!w.published_available());
        assert!(!w.is_available());

        let w_ok = build("grpc://w-delayed-token-ok-gen:8000");
        let rt_ok = w_ok.runtime_state().unwrap();
        let (tok_paused_tx, tok_paused_rx) = std_mpsc::channel();
        let (tok_resume_tx, tok_resume_rx) = std_mpsc::channel();
        let (w_tok, rt_tok) = (Arc::clone(&w_ok), Arc::clone(&rt_ok));
        let token_thread = thread::spawn(move || {
            LIVENESS_GUARD_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    tok_paused_tx.send(()).unwrap();
                    tok_resume_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("token resumed");
                }));
            });
            on_token_progress_on(&rt_tok, &w_tok, now_ms());
            LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        tok_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("token paused after capture");

        on_load_report_with(
            &w_ok,
            0,
            Some(Duration::from_secs(10)),
            true,
            None,
            thresholds().1,
        );
        assert_eq!(w_ok.stall_reason(), Some(StallReason::Wedged));
        assert!(rt_ok.engine_stalled());

        tok_resume_tx.send(()).unwrap();
        token_thread.join().unwrap();
        assert_eq!(
            w_ok.stall_reason(),
            Some(StallReason::Wedged),
            "delayed token with matching seq must not clear newer engine-stall Wedged"
        );
        assert!(rt_ok.engine_stalled());
        assert!(!w_ok.published_available());
        assert!(!w_ok.is_available());

        on_token_progress_on(&rt_ok, &w_ok, now_ms());
        assert_eq!(w_ok.stall_reason(), None);
        assert!(!rt_ok.engine_stalled());
        assert!(w_ok.published_available());
        assert!(w_ok.is_available());
    }

    #[test]
    fn clear_deferred_wedged_logs_readmission_via_set() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use tracing::{
            field::{Field, Visit},
            span::{Attributes, Id, Record},
            Event, Level, Metadata, Subscriber,
        };

        struct Capture(Arc<AtomicUsize>);
        struct Seen {
            msg: String,
            cause: String,
        }
        impl Visit for Seen {
            fn record_str(&mut self, field: &Field, value: &str) {
                if field.name() == "cause" {
                    self.cause = value.to_string();
                }
            }
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" {
                    self.msg = format!("{value:?}");
                }
            }
        }
        impl Subscriber for Capture {
            fn enabled(&self, meta: &Metadata<'_>) -> bool {
                *meta.level() <= Level::INFO
            }
            fn new_span(&self, _: &Attributes<'_>) -> Id {
                Id::from_u64(1)
            }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn event(&self, event: &Event<'_>) {
                let mut seen = Seen {
                    msg: String::new(),
                    cause: String::new(),
                };
                event.record(&mut seen);
                if seen.msg == "Worker re-admitted by liveness" && seen.cause == "progress" {
                    self.0.fetch_add(1, Ordering::Relaxed);
                }
            }
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-clear-deferred-log:8000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let rt = w.runtime_state().unwrap();
        let (fail_resume_tx, fail_thread) = defer_token_behind_queued_disconnect(&w);

        let logged = Arc::new(AtomicUsize::new(0));
        tracing::subscriber::with_default(Capture(Arc::clone(&logged)), || {
            on_contact(&w);
        });

        fail_resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();

        assert_eq!(w.stall_reason(), None);
        assert!(!rt.engine_stalled());
        assert!(w.published_available());
        assert_eq!(
            logged.load(Ordering::Relaxed),
            1,
            "clear_deferred_wedged must log \"Worker re-admitted by liveness\" via set"
        );
    }

    #[test]
    fn canceled_old_slot_disconnect_preserves_and_retries_accepted_token_progress_across_key_rotation(
    ) {
        use crate::worker::RuntimeType;

        let build = |url: &str, engine: &str, key: &str| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            spec.api_key = Some(key.to_string());
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let defer_accepted_token_then_queue_old_disconnect =
            |old: &Arc<dyn Worker>| -> (std_mpsc::Sender<()>, thread::JoinHandle<()>) {
                let rt = old.runtime_state().unwrap();
                let hook_old = transport_hook_of(old.as_ref());
                rt.note_load_record();
                rt.note_engine_stall(true);
                old.set_stall(Some(StallReason::Wedged));

                let (tok_paused_tx, tok_paused_rx) = std_mpsc::channel();
                let (tok_resume_tx, tok_resume_rx) = std_mpsc::channel();
                let (old_tok, rt_tok) = (Arc::clone(old), Arc::clone(&rt));
                let token_thread = thread::spawn(move || {
                    LIVENESS_HOOK.with(|slot| {
                        *slot.borrow_mut() = Some(Box::new(move |at| {
                            if at == LivenessHook::TokenBeforeLivenessLock {
                                tok_paused_tx.send(()).unwrap();
                                tok_resume_rx
                                    .recv_timeout(Duration::from_secs(5))
                                    .expect("token resumed");
                            }
                        }));
                    });
                    on_token_progress_on(&rt_tok, &old_tok, now_ms());
                    LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
                });
                tok_paused_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("accepted token paused at TokenBeforeLivenessLock");

                // Mirror `--worker-stall-secs 0` (where `contact_age() < stall` is always false)
                // without mutating process-wide `THRESHOLDS`.
                rt.set_last_contact_for_test(1);

                let (fail_paused_tx, fail_paused_rx) = std_mpsc::channel();
                let (fail_resume_tx, fail_resume_rx) = std_mpsc::channel();
                let fail_thread = thread::spawn(move || {
                    LIVENESS_HOOK.with(|slot| {
                        *slot.borrow_mut() = Some(Box::new(move |at| {
                            if at == LivenessHook::FailureBeforeLivenessLock {
                                fail_paused_tx.send(()).unwrap();
                                fail_resume_rx
                                    .recv_timeout(Duration::from_secs(5))
                                    .expect("old disconnect resumed");
                            }
                        }));
                    });
                    hook_old(TransportState::Failed);
                    LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
                });
                fail_paused_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("old disconnect queued before liveness lock");

                tok_resume_tx.send(()).unwrap();
                token_thread.join().unwrap();
                assert_eq!(old.stall_reason(), Some(StallReason::Wedged));
                (fail_resume_tx, fail_thread)
            };

        let url1 = "grpc://w-cancel-rot-retry:9000";
        let old1 = build(url1, "grpc://eng-cancel-rot-retry:9000", "k1");
        let new1 = build(url1, "grpc://eng-cancel-rot-retry:9000", "k2");
        let rt1 = old1.runtime_state().unwrap();
        let (fail1_resume_tx, fail1_thread) = defer_accepted_token_then_queue_old_disconnect(&old1);

        assert!(new1.inherit_shared_state_from(old1.as_ref()));
        old1.abort_background_tasks();
        assert_eq!(new1.stall_reason(), Some(StallReason::Wedged));
        assert!(rt1.engine_stalled());

        fail1_resume_tx.send(()).unwrap();
        fail1_thread.join().unwrap();

        assert_eq!(
            new1.stall_reason(),
            None,
            "canceling old slot disconnect must retry preserved same-engine token progress"
        );
        assert!(!rt1.engine_stalled());
        assert!(new1.published_available());
        assert!(new1.is_available());

        on_contact(&new1);
        sweep(&new1);
        assert_eq!(new1.stall_reason(), None);
        assert!(!rt1.engine_stalled());
        assert!(new1.published_available());
        assert!(new1.is_available());

        let url2 = "grpc://w-cancel-rot-reconn:9000";
        let old2 = build(url2, "grpc://eng-cancel-rot-reconn:9000", "k1");
        let new2 = build(url2, "grpc://eng-cancel-rot-reconn:9000", "k2");
        let rt2 = old2.runtime_state().unwrap();
        let (fail2_old_tx, fail2_old_thread) =
            defer_accepted_token_then_queue_old_disconnect(&old2);

        assert!(new2.inherit_shared_state_from(old2.as_ref()));
        old2.abort_background_tasks();
        let hook_new2 = transport_hook_of(new2.as_ref());

        let (new2_paused_tx, new2_paused_rx) = std_mpsc::channel();
        let (new2_resume_tx, new2_resume_rx) = std_mpsc::channel();
        let hook_new2_fail = Arc::clone(&hook_new2);
        let fail2_new_thread = thread::spawn(move || {
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |at| {
                    if at == LivenessHook::FailureBeforeLivenessLock {
                        new2_paused_tx.send(()).unwrap();
                        new2_resume_rx
                            .recv_timeout(Duration::from_secs(5))
                            .expect("new2 disconnect resumed");
                    }
                }));
            });
            hook_new2_fail(TransportState::Failed);
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        new2_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("new2 disconnect queued before liveness lock");

        fail2_old_tx.send(()).unwrap();
        fail2_old_thread.join().unwrap();

        assert_eq!(
            new2.stall_reason(),
            Some(StallReason::Wedged),
            "old cancel must not readmit while replacement's own disconnect is queued"
        );
        assert!(rt2.engine_stalled());

        hook_new2(TransportState::Connected);
        assert_eq!(
            new2.stall_reason(),
            None,
            "replacement reconnect must clear preserved same-engine token progress once contact is eligible"
        );
        assert!(!rt2.engine_stalled());
        assert!(new2.published_available());
        assert!(new2.is_available());

        new2_resume_tx.send(()).unwrap();
        fail2_new_thread.join().unwrap();
        assert_eq!(new2.stall_reason(), None);
        assert!(new2.published_available());

        let url3 = "grpc://w-cancel-diff-eng:9000";
        let old3 = build(url3, "grpc://eng-old-3:9000", "k1");
        let new3 = build(url3, "grpc://eng-new-3:9000", "k1");
        let (fail3_tx, fail3_thread) = defer_accepted_token_then_queue_old_disconnect(&old3);
        assert!(new3.inherit_shared_state_from(old3.as_ref()));
        old3.abort_background_tasks();
        new3.set_stall(Some(StallReason::Wedged));
        fail3_tx.send(()).unwrap();
        fail3_thread.join().unwrap();
        assert_eq!(
            new3.stall_reason(),
            Some(StallReason::Wedged),
            "old cancel must not clear a different engine's Wedged veto"
        );

        let url4 = "grpc://w-cancel-dereg:9000";
        let old4 = build(url4, "grpc://eng-dereg-4:9000", "k1");
        let (fail4_tx, fail4_thread) = defer_accepted_token_then_queue_old_disconnect(&old4);
        old4.abort_background_tasks();
        fail4_tx.send(()).unwrap();
        fail4_thread.join().unwrap();
        assert_eq!(
            old4.stall_reason(),
            Some(StallReason::Wedged),
            "canceled disconnect on a deregistered worker must not clear Wedged"
        );

        let zero_rt = WorkerRuntime::new("grpc://w-zero-stall:9000", WorkerStatus::Ready);
        zero_rt.note_engine_stall(true);
        zero_rt.set_stall(Some(StallReason::Wedged));
        let epoch = zero_rt.queue_contact_failure();
        let gen = zero_rt.load_report_seq.load(Ordering::Acquire);
        assert!(
            !zero_rt.defer_wedged(Some((gen, now_ms())), Duration::ZERO),
            "zero stall budget must defer token clear while disconnect is queued even at contact_age=0"
        );
        assert!(!zero_rt.take_deferred_wedged(Duration::ZERO, true));
        zero_rt.discard_deferred_wedged(true);
        zero_rt.cancel_queued_contact_failure(epoch);
        assert!(
            zero_rt.take_deferred_wedged(Duration::ZERO, false),
            "same-engine slot retirement must preserve valid token progress for retry under zero stall budget"
        );
    }

    #[test]
    fn polled_queue_and_pile_wedged_vetoes_record_stall_gen_without_engine_stalled() {
        use crate::identity::basic::tests::LIVENESS_GUARD_HOOK;

        let build = |url: &str| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let w_poll = build("grpc://w-polled-queue-gen:9000");
        let rt_poll = w_poll.runtime_state().unwrap();
        let (p_tx, p_rx) = std_mpsc::channel();
        let (r_tx, r_rx) = std_mpsc::channel();
        let (wp, rtp) = (Arc::clone(&w_poll), Arc::clone(&rt_poll));
        let tok_poll = thread::spawn(move || {
            LIVENESS_GUARD_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    p_tx.send(()).unwrap();
                    r_rx.recv_timeout(Duration::from_secs(5))
                        .expect("polled token resumed");
                }));
            });
            on_token_progress_on(&rtp, &wp, now_ms());
            LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        p_rx.recv_timeout(Duration::from_secs(5))
            .expect("polled token paused");
        rt_poll.note_tracked_started_at(1);
        rt_poll.set_progress_stamps_for_test(1);
        on_load_poll(&w_poll, Some(&rt_poll), 1);
        assert_eq!(w_poll.stall_reason(), Some(StallReason::Wedged));
        assert!(!rt_poll.engine_stalled());
        r_tx.send(()).unwrap();
        tok_poll.join().unwrap();
        assert_eq!(
            w_poll.stall_reason(),
            Some(StallReason::Wedged),
            "older token must not clear newer polled queue-based Wedged veto"
        );
        assert!(!rt_poll.engine_stalled());
        on_token_progress_on(&rt_poll, &w_poll, now_ms());
        assert_eq!(w_poll.stall_reason(), None);

        let w_pile = build("grpc://w-pile-gen:9000");
        let rt_pile = w_pile.runtime_state().unwrap();
        let (p2_tx, p2_rx) = std_mpsc::channel();
        let (r2_tx, r2_rx) = std_mpsc::channel();
        let (wpi, rtpi) = (Arc::clone(&w_pile), Arc::clone(&rt_pile));
        let tok_pile = thread::spawn(move || {
            LIVENESS_GUARD_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    p2_tx.send(()).unwrap();
                    r2_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("pile token resumed");
                }));
            });
            on_token_progress_on(&rtpi, &wpi, now_ms());
            LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        p2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("pile token paused");
        for _ in 0..WEDGE_PILE {
            rt_pile.note_tracked_started_at(1);
        }
        rt_pile.set_progress_stamps_for_test(1);
        sweep(&w_pile);
        assert_eq!(w_pile.stall_reason(), Some(StallReason::Wedged));
        assert!(!rt_pile.engine_stalled());
        r2_tx.send(()).unwrap();
        tok_pile.join().unwrap();
        assert_eq!(
            w_pile.stall_reason(),
            Some(StallReason::Wedged),
            "older token must not clear newer pile-up Wedged veto"
        );
        assert!(!rt_pile.engine_stalled());
        on_token_progress_on(&rt_pile, &w_pile, now_ms());
        assert_eq!(w_pile.stall_reason(), None);
    }

    #[test]
    fn different_engine_replacement_holds_liveness_lock_before_publishing_guard_so_canceled_disconnect_cannot_clear_wedged(
    ) {
        use crate::{runtime::tests::LIVENESS_LOCK_HOOK, worker::RuntimeType};

        let build = |url: &str, engine: &str, rt_type: RuntimeType| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = rt_type;
            spec.dp_base_url = Some(engine.to_string());
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let url = "grpc://w-diff-eng-lock-guard:9000";
        let old = build(url, "grpc://eng-old-lock:9000", RuntimeType::Sglang);
        let new = build(url, "grpc://eng-new-lock:9000", RuntimeType::Vllm);
        let rt = old.runtime_state().unwrap();
        let hook_old = transport_hook_of(old.as_ref());
        rt.note_load_record();
        rt.note_engine_stall(true);
        old.set_stall(Some(StallReason::Wedged));

        let (tok_paused_tx, tok_paused_rx) = std_mpsc::channel();
        let (tok_resume_tx, tok_resume_rx) = std_mpsc::channel();
        let (old_tok, rt_tok) = (Arc::clone(&old), Arc::clone(&rt));
        let token_thread = thread::spawn(move || {
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |at| {
                    if at == LivenessHook::TokenBeforeLivenessLock {
                        tok_paused_tx.send(()).unwrap();
                        tok_resume_rx
                            .recv_timeout(Duration::from_secs(5))
                            .expect("token resumed");
                    }
                }));
            });
            on_token_progress_on(&rt_tok, &old_tok, now_ms());
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        tok_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("accepted token paused before liveness lock");

        rt.set_last_contact_for_test(1);

        let (fail_paused_tx, fail_paused_rx) = std_mpsc::channel();
        let (fail_resume_tx, fail_resume_rx) = std_mpsc::channel();
        let fail_thread = thread::spawn(move || {
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |at| {
                    if at == LivenessHook::FailureBeforeLivenessLock {
                        fail_paused_tx.send(()).unwrap();
                        fail_resume_rx
                            .recv_timeout(Duration::from_secs(5))
                            .expect("old disconnect resumed");
                    }
                }));
            });
            hook_old(TransportState::Failed);
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        fail_paused_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("old disconnect queued before liveness lock");

        tok_resume_tx.send(()).unwrap();
        token_thread.join().unwrap();
        assert_eq!(old.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.has_deferred_wedged_clear());

        let rev_before = rt.revision();
        let hold = rt.liveness_lock();
        let (at_lock_tx, at_lock_rx) = std_mpsc::channel();
        let (old_rep, new_rep) = (Arc::clone(&old), Arc::clone(&new));
        let rep_thread = thread::spawn(move || {
            LIVENESS_LOCK_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    let _ = at_lock_tx.send(());
                }));
            });
            assert!(new_rep.inherit_shared_state_from(old_rep.as_ref()));
            LIVENESS_LOCK_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        at_lock_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("replacement did not reach liveness_lock");
        assert!(
            BasicWorker::slot_live(&old, &rt),
            "different-engine replacement must not publish new liveness guard before acquiring liveness_lock"
        );
        assert_eq!(
            rt.revision(),
            rev_before,
            "replacement must not bump shared revision before acquiring liveness_lock"
        );
        drop(hold);
        rep_thread.join().unwrap();
        old.abort_background_tasks();

        assert_eq!(new.stall_reason(), Some(StallReason::Wedged));
        assert!(!rt.has_deferred_wedged_clear());

        fail_resume_tx.send(()).unwrap();
        fail_thread.join().unwrap();
        assert_eq!(
            new.stall_reason(),
            Some(StallReason::Wedged),
            "canceled old-engine disconnect must not clear different-engine replacement Wedged veto"
        );
        assert!(!rt.contact_failure_active());
        assert!(!new.published_available());
        assert!(!new.is_available());
    }

    #[test]
    fn fresh_token_after_sweep_or_poll_silence_sample_is_not_invalidated_by_late_generation_commit()
    {
        use crate::identity::basic::tests::LIVENESS_GUARD_HOOK;

        let build = |url: &str| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let run_case =
            |url: &str,
             pre_wedged: bool,
             pile_count: usize,
             run_check: fn(&Arc<dyn Worker>, &Arc<WorkerRuntime>)| {
                let w = build(url);
                let rt = w.runtime_state().unwrap();
                if pre_wedged {
                    rt.note_engine_stall(true);
                    w.set_stall(Some(StallReason::Wedged));
                }
                for _ in 0..pile_count {
                    rt.note_tracked_started_at(1);
                }
                rt.set_progress_stamps_for_test(1);

                let (sampled_tx, sampled_rx) = std_mpsc::channel();
                let (check_resume_tx, check_resume_rx) = std_mpsc::channel();
                let (w_chk, rt_chk) = (Arc::clone(&w), Arc::clone(&rt));
                let check_thread = thread::spawn(move || {
                    let mut paused = false;
                    LIVENESS_HOOK.with(|slot| {
                        *slot.borrow_mut() = Some(Box::new(move |at| {
                            if at == LivenessHook::AfterSilenceSample && !paused {
                                paused = true;
                                sampled_tx.send(()).unwrap();
                                check_resume_rx
                                    .recv_timeout(Duration::from_secs(5))
                                    .expect("check resumed");
                            }
                        }));
                    });
                    run_check(&w_chk, &rt_chk);
                    LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
                });
                sampled_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("check sampled stale token age");

                let (tok_paused_tx, tok_paused_rx) = std_mpsc::channel();
                let (tok_resume_tx, tok_resume_rx) = std_mpsc::channel();
                let (w_tok, rt_tok) = (Arc::clone(&w), Arc::clone(&rt));
                let tok_thread = thread::spawn(move || {
                    LIVENESS_GUARD_HOOK.with(|slot| {
                        *slot.borrow_mut() = Some(Box::new(move || {
                            tok_paused_tx.send(()).unwrap();
                            tok_resume_rx
                                .recv_timeout(Duration::from_secs(5))
                                .expect("token resumed");
                        }));
                    });
                    on_token_progress_on(&rt_tok, &w_tok, now_ms());
                    LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
                });
                tok_paused_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("fresh token stamped progress and captured generation");

                check_resume_tx.send(()).unwrap();
                check_thread.join().unwrap();
                assert_eq!(
                    w.stall_reason(),
                    pre_wedged.then_some(StallReason::Wedged),
                    "{url}: fresh token prevents a new local veto while pre-wedged stays Wedged until token resumes"
                );

                tok_resume_tx.send(()).unwrap();
                tok_thread.join().unwrap();
                assert_eq!(
                    w.stall_reason(),
                    None,
                    "{url}: late generation commit must not invalidate fresh token newer than silence sample"
                );
                assert!(!rt.engine_stalled());
                assert!(w.published_available());
                assert!(w.is_available());
            };

        run_case("grpc://w-sweep-gen-race:9000", false, WEDGE_PILE, |w, _| {
            sweep(w);
        });
        run_case("grpc://w-poll-gen-race:9000", false, 1, |w, rt| {
            on_load_poll(w, Some(rt), 1);
        });
        run_case("grpc://w-poll-wedged-gen-race:9000", true, 1, |w, rt| {
            on_load_poll(w, Some(rt), 1);
        });
    }

    #[test]
    fn predecessor_reconnect_does_not_carry_replacements_revision_and_promote_unprobed_replacement()
    {
        use std::sync::atomic::AtomicBool;

        use crate::{
            runtime::{tests::LIVENESS_LOCK_HOOK, WorkerReadinessObserver},
            test_support::WorkerRegistry,
            worker::RuntimeType,
        };

        let build = |url: &str,
                     engine: &str,
                     key: &str,
                     tx: mpsc::UnboundedSender<WorkerSignal>|
         -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.runtime_type = RuntimeType::Sglang;
            spec.dp_base_url = Some(engine.to_string());
            spec.api_key = Some(key.to_string());
            Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .connect_signal_tx(tx)
                    .build(),
            )
        };

        let next_connected = |rx: &mut mpsc::UnboundedReceiver<WorkerSignal>| -> WorkerConnected {
            while let Ok(sig) = rx.try_recv() {
                if let WorkerSignal::Connected(c) = sig {
                    return c;
                }
            }
            panic!("expected WorkerSignal::Connected");
        };

        // 1. Pre-lock revision bump race across transport hook, on_contact, and token recovery.
        for (name, recover) in [
            (
                "transport",
                (|w: &Arc<dyn Worker>, _rt: &Arc<WorkerRuntime>| {
                    transport_hook_of(w.as_ref())(TransportState::Connected);
                }) as fn(&Arc<dyn Worker>, &Arc<WorkerRuntime>),
            ),
            ("contact", |w, _| on_contact(w)),
            ("token", |w, rt| on_token_contact_on(rt, w, now_ms())),
        ] {
            let url = format!("grpc://w-prelock-rev-{name}:9000");
            let engine = format!("grpc://eng-prelock-rev-{name}:9000");
            let (tx, mut rx) = mpsc::unbounded_channel();
            let old = build(&url, &engine, "k1", tx.clone());
            let new = build(&url, &engine, "k2", tx.clone());
            let registry = Arc::new(WorkerRegistry::new());
            let worker_id = registry.register(Arc::clone(&old)).expect("register old");
            old.set_status(WorkerStatus::NotReady);
            let rt = old.runtime_state().unwrap();
            let _hook_old = transport_hook_of(old.as_ref());
            old.set_stall(Some(StallReason::Unreachable));
            let old_rev = rt.revision();
            while rx.try_recv().is_ok() {}

            let (at_lock_tx, at_lock_rx) = std_mpsc::channel();
            let (resume_tx, resume_rx) = std_mpsc::channel();
            let (reg_rep, id_rep, new_rep) =
                (Arc::clone(&registry), worker_id.clone(), Arc::clone(&new));
            let rep_thread = thread::spawn(move || {
                LIVENESS_LOCK_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move || {
                        at_lock_tx.send(()).unwrap();
                        resume_rx
                            .recv_timeout(Duration::from_secs(5))
                            .expect("replacement resumed");
                    }));
                });
                assert!(reg_rep.replace(&id_rep, new_rep));
                LIVENESS_LOCK_HOOK.with(|slot| *slot.borrow_mut() = None);
            });
            at_lock_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("replacement reached liveness_lock");

            let rev_at_lock = rt.revision();
            recover(&old, &rt);

            resume_tx.send(()).unwrap();
            rep_thread.join().unwrap();
            let new_rev = new.revision();
            assert!(new_rev > old_rev);

            let sig = next_connected(&mut rx);
            assert_eq!(
                sig.revision, old_rev,
                "{name}: predecessor reconnect must emit its own revision, not replacement's"
            );
            assert_ne!(sig.revision, new_rev);
            assert_eq!(
                rev_at_lock, old_rev,
                "{name}: replacement must not bump shared revision before acquiring liveness_lock"
            );

            // End-to-end promotion guard matching health/manager.rs:2122.
            assert_eq!(
                registry.apply_if_revision(&worker_id, sig.revision, |w| {
                    let leaving = w.status() == WorkerStatus::Draining;
                    ((), (!leaving).then_some(WorkerStatus::Ready))
                }),
                None,
                "{name}: stale predecessor Connected signal must not promote unprobed replacement"
            );
            assert_eq!(new.status(), WorkerStatus::NotReady);

            // A second stale predecessor contact must not consume pending recovery for new.
            recover(&old, &rt);
            assert!(
                connected(&mut rx).is_none(),
                "{name}: stale predecessor contact must not signal for replacement"
            );

            // Replacement's own contact carries new_rev and promotes the unprobed worker.
            recover(&new, &rt);
            let new_sig = connected(&mut rx).unwrap_or_else(|| {
                panic!("{name}: replacement contact must emit Connected signal")
            });
            assert_eq!(new_sig.revision, new_rev);
            assert_eq!(
                registry.apply_if_revision(&worker_id, new_sig.revision, |w| {
                    let leaving = w.status() == WorkerStatus::Draining;
                    ((), (!leaving).then_some(WorkerStatus::Ready))
                }),
                Some(((), Some((WorkerStatus::NotReady, WorkerStatus::Ready)))),
                "{name}: replacement Connected signal must promote unprobed replacement"
            );
            assert_eq!(new.status(), WorkerStatus::Ready);

            // After promotion, a later health demotion without an outage must not signal across replacement.
            new.set_status(WorkerStatus::NotReady);
            let new2 = build(&url, &engine, "k3", tx);
            assert!(registry.replace(&worker_id, Arc::clone(&new2)));
            assert_eq!(new2.status(), WorkerStatus::NotReady);
            recover(&new2, &rt);
            assert!(
                connected(&mut rx).is_none(),
                "{name}: health demotion without outage must not signal across replacement"
            );
            assert_eq!(new2.status(), WorkerStatus::NotReady);
        }

        // 2. Post-unlock race: replacement runs between drop(liveness) and signal_if_demoted.
        #[derive(Debug)]
        struct ReplaceOnUnlock {
            fired: AtomicBool,
            old: Arc<dyn Worker>,
            new: Arc<dyn Worker>,
        }

        impl WorkerReadinessObserver for ReplaceOnUnlock {
            fn on_readiness_changed(&self) {
                if !self.fired.swap(true, Ordering::AcqRel) {
                    self.old.set_status(WorkerStatus::NotReady);
                    assert!(self.new.inherit_shared_state_from(self.old.as_ref()));
                }
            }
        }

        for (name, recover) in [
            (
                "contact",
                (|w: &Arc<dyn Worker>, _rt: &Arc<WorkerRuntime>| on_contact(w))
                    as fn(&Arc<dyn Worker>, &Arc<WorkerRuntime>),
            ),
            ("token", |w, rt| on_token_contact_on(rt, w, now_ms())),
        ] {
            let url = format!("grpc://w-postunlock-rev-{name}:9000");
            let engine = format!("grpc://eng-postunlock-rev-{name}:9000");
            let (tx, mut rx) = mpsc::unbounded_channel();
            let old = build(&url, &engine, "k1", tx.clone());
            let new = build(&url, &engine, "k2", tx);
            old.set_status(WorkerStatus::Ready);
            let rt = old.runtime_state().unwrap();
            let _hook_old = transport_hook_of(old.as_ref());
            old.set_stall(Some(StallReason::Unreachable));
            let old_rev = rt.revision();
            while rx.try_recv().is_ok() {}

            let obs = Arc::new(ReplaceOnUnlock {
                fired: AtomicBool::new(false),
                old: Arc::clone(&old),
                new: Arc::clone(&new),
            });
            let _guard = rt.register_readiness_observer(obs as Arc<dyn WorkerReadinessObserver>);

            recover(&old, &rt);

            let new_rev = new.revision();
            assert!(
                new_rev > old_rev,
                "{name}: observer must have run replacement between unlock and signal"
            );
            let connected = next_connected(&mut rx);
            assert_eq!(
                connected.revision, old_rev,
                "{name}: signal_if_demoted must emit revision captured under liveness_lock"
            );
            assert_ne!(connected.revision, new_rev);
        }
    }

    #[test]
    fn old_token_paused_after_stamping_progress_does_not_clear_local_queue_or_pile_veto() {
        use crate::identity::basic::tests::LIVENESS_GUARD_HOOK;

        let build = |url: &str| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let run_case =
            |url: &str,
             pre_wedged: bool,
             pile_count: usize,
             run_check: fn(&Arc<dyn Worker>, &Arc<WorkerRuntime>)| {
                let w = build(url);
                let rt = w.runtime_state().unwrap();
                if pre_wedged {
                    rt.note_engine_stall(true);
                    w.set_stall(Some(StallReason::Wedged));
                }
                let old_ms = now_ms().saturating_sub(10_000).max(1);
                for _ in 0..pile_count {
                    rt.note_tracked_started_at(old_ms);
                }
                // Stream stamps progress (proto_wrapper.rs:1186) then pauses before on_token_contact_on.
                rt.set_progress_stamps_for_test(old_ms);
                w.engine_activity().unwrap().note_engine_progress_at(old_ms);

                let (sampled_tx, sampled_rx) = std_mpsc::channel();
                let (check_resume_tx, check_resume_rx) = std_mpsc::channel();
                let (w_chk, rt_chk) = (Arc::clone(&w), Arc::clone(&rt));
                let check_thread = thread::spawn(move || {
                    let mut paused = false;
                    LIVENESS_HOOK.with(|slot| {
                        *slot.borrow_mut() = Some(Box::new(move |at| {
                            if at == LivenessHook::AfterSilenceSample && !paused {
                                paused = true;
                                sampled_tx.send(()).unwrap();
                                check_resume_rx
                                    .recv_timeout(Duration::from_secs(5))
                                    .expect("check resumed");
                            }
                        }));
                    });
                    run_check(&w_chk, &rt_chk);
                    LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
                });
                sampled_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("check reserved generation and sampled old_ms as stale");

                let (tok_paused_tx, tok_paused_rx) = std_mpsc::channel();
                let (tok_resume_tx, tok_resume_rx) = std_mpsc::channel();
                let (w_tok, rt_tok) = (Arc::clone(&w), Arc::clone(&rt));
                let tok_thread = thread::spawn(move || {
                    LIVENESS_GUARD_HOOK.with(|slot| {
                        *slot.borrow_mut() = Some(Box::new(move || {
                            tok_paused_tx.send(()).unwrap();
                            tok_resume_rx
                                .recv_timeout(Duration::from_secs(5))
                                .expect("delayed token resumed");
                        }));
                    });
                    on_token_contact_on(&rt_tok, &w_tok, old_ms);
                    LIVENESS_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
                });
                tok_paused_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("delayed token captured reserved generation");

                check_resume_tx.send(()).unwrap();
                check_thread.join().unwrap();
                assert_eq!(w.stall_reason(), Some(StallReason::Wedged));

                tok_resume_tx.send(()).unwrap();
                tok_thread.join().unwrap();
                assert_eq!(
                    w.stall_reason(),
                    Some(StallReason::Wedged),
                    "{url}: old token paused after stamping progress must not clear local veto based on its own silence"
                );
                assert!(!w.published_available());
                assert!(!w.is_available());

                // A genuinely fresh token newer than the sampled silence still recovers.
                on_token_progress_on(&rt, &w, now_ms());
                assert_eq!(w.stall_reason(), None);
                assert!(w.published_available());
                assert!(w.is_available());
            };

        run_case("grpc://w-old-tok-sweep:9000", false, WEDGE_PILE, |w, _| {
            sweep(w);
        });
        run_case(
            "grpc://w-old-tok-sweep-confirm:9000",
            true,
            WEDGE_PILE,
            |w, _| {
                sweep(w);
            },
        );
        run_case("grpc://w-old-tok-poll:9000", false, 1, |w, rt| {
            on_load_poll(w, Some(rt), 1);
        });
        run_case("grpc://w-old-tok-poll-confirm:9000", true, 1, |w, rt| {
            on_load_poll(w, Some(rt), 1);
        });
        run_case("grpc://w-old-tok-push-queue:9000", false, 1, |w, rt| {
            on_load_report(w, Some(rt), 1, None, false, None);
        });
    }

    #[test]
    fn fresh_token_at_summary_hook_prevents_or_clears_local_wedge_veto() {
        use std::cell::RefCell;

        use crate::runtime::{tests::LIVENESS_LOCK_HOOK, SUMMARY_HOOK};

        struct HookPause {
            target: usize,
            seen: usize,
            hit: Option<std_mpsc::Sender<()>>,
            resume: Option<std_mpsc::Receiver<()>>,
        }

        std::thread_local! {
            static PAUSE: RefCell<Option<HookPause>> = const { RefCell::new(None) };
        }

        fn summary_pause_hook(point: u8) {
            if point != 18 {
                return;
            }
            let wait = PAUSE.with(|cell| {
                let mut borrow = cell.borrow_mut();
                let state = borrow.as_mut()?;
                state.seen += 1;
                if state.seen == state.target {
                    if let Some(tx) = state.hit.take() {
                        tx.send(()).unwrap();
                    }
                    return state.resume.take();
                }
                None
            });
            if let Some(rx) = wait {
                rx.recv_timeout(Duration::from_secs(5))
                    .expect("hook resumed");
            }
        }

        let build = |url: &str, count: usize| -> (Arc<dyn Worker>, Arc<WorkerRuntime>) {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            let rt = w.runtime_state().unwrap();
            let old_ms = now_ms().saturating_sub(10_000).max(1);
            for _ in 0..count {
                rt.note_tracked_started_at(old_ms);
            }
            rt.set_progress_stamps_for_test(old_ms);
            (w, rt)
        };

        type CheckFn = fn(&Arc<dyn Worker>, &Arc<WorkerRuntime>);
        let cases: [(&str, usize, CheckFn); 2] = [
            ("sweep", WEDGE_PILE, |w, _| sweep(w)),
            ("poll", 1, |w, rt| on_load_poll(w, Some(rt), 1)),
        ];

        // 1. Fresh token arrives at first SUMMARY_HOOK(18) (between ref_ms sample and provisional
        //    check), returns on the fast path, and prevents the local Wedged commit.
        for (name, count, run_check) in cases {
            let (w, rt) = build(&format!("grpc://w-hook1-{name}:9000"), count);
            let (hit_tx, hit_rx) = std_mpsc::channel();
            let (resume_tx, resume_rx) = std_mpsc::channel();
            let (w_chk, rt_chk) = (Arc::clone(&w), Arc::clone(&rt));
            let chk = thread::spawn(move || {
                PAUSE.with(|c| {
                    *c.borrow_mut() = Some(HookPause {
                        target: 1,
                        seen: 0,
                        hit: Some(hit_tx),
                        resume: Some(resume_rx),
                    });
                });
                SUMMARY_HOOK.set(Some(summary_pause_hook));
                run_check(&w_chk, &rt_chk);
                SUMMARY_HOOK.set(None);
                PAUSE.with(|c| *c.borrow_mut() = None);
            });
            hit_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("check paused at first SUMMARY_HOOK(18)");

            on_token_progress_on(&rt, &w, now_ms());

            resume_tx.send(()).unwrap();
            chk.join().unwrap();
            assert_eq!(
                w.stall_reason(),
                None,
                "{name}: fresh token at first SUMMARY_HOOK(18) must prevent local Wedged veto"
            );
            assert!(w.published_available());
            assert!(w.is_available());
        }

        // 2. Fresh token arrives after provisional Wedged is marked (at set()'s SUMMARY_HOOK(18)),
        //    sees has_stall_or_provisional(), waits on liveness_lock, and clears the veto.
        for (name, count, run_check) in cases {
            let (w, rt) = build(&format!("grpc://w-hook2-{name}:9000"), count);
            let (hit_tx, hit_rx) = std_mpsc::channel();
            let (resume_tx, resume_rx) = std_mpsc::channel();
            let (w_chk, rt_chk) = (Arc::clone(&w), Arc::clone(&rt));
            let chk = thread::spawn(move || {
                PAUSE.with(|c| {
                    *c.borrow_mut() = Some(HookPause {
                        target: 2,
                        seen: 0,
                        hit: Some(hit_tx),
                        resume: Some(resume_rx),
                    });
                });
                SUMMARY_HOOK.set(Some(summary_pause_hook));
                run_check(&w_chk, &rt_chk);
                SUMMARY_HOOK.set(None);
                PAUSE.with(|c| *c.borrow_mut() = None);
            });
            hit_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("check paused at set() SUMMARY_HOOK(18) with provisional Wedged");

            assert!(
                rt.has_stall_or_provisional(),
                "{name}: provisional Wedged bit must be visible to token fast path"
            );
            assert_eq!(
                w.stall_reason(),
                None,
                "{name}: provisional Wedged bit must stay private from stall_reason readers"
            );

            let (tok_lock_tx, tok_lock_rx) = std_mpsc::channel();
            let (w_tok, rt_tok) = (Arc::clone(&w), Arc::clone(&rt));
            let tok = thread::spawn(move || {
                let mut tx = Some(tok_lock_tx);
                LIVENESS_LOCK_HOOK.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move || {
                        if let Some(tx) = tx.take() {
                            tx.send(()).unwrap();
                        }
                    }));
                });
                on_token_progress_on(&rt_tok, &w_tok, now_ms());
                LIVENESS_LOCK_HOOK.with(|slot| *slot.borrow_mut() = None);
            });
            tok_lock_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("token must leave fast path and block on liveness_lock");

            resume_tx.send(()).unwrap();
            chk.join().unwrap();
            tok.join().unwrap();
            assert_eq!(
                w.stall_reason(),
                None,
                "{name}: fresh token synchronized via provisional Wedged must clear veto"
            );
            assert!(w.published_available());
            assert!(w.is_available());
        }
    }
}
