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
//! Two vetoes, both read by routing through [`Worker::stall_reason`]
//! (the second reached by two rules):
//!
//! - **unreachable**: a connection failure (load poll, KV event stream) after the stall threshold,
//!   or an immediate request-path transport failure. Any contact clears it; a request-only veto on
//!   a health-disabled, non-ZMQ worker expires after the stall bound unless pushed load records
//!   went stale, and neither request-only clears nor HTTP response heads reset the breaker. Passing
//!   health probes count as contact; failed probes stay with the health state machine.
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
//!   KV-event stream has pushed load records is heard from every few
//!   seconds while it is reachable (a record rides every event batch and a
//!   heartbeat fills every silence), so no contact at all for the stale
//!   threshold is a dead or one-way link that the transport has not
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

use tracing::{info, warn};

use crate::{
    identity::basic::{BasicWorker, StallReason, Worker, COLD_PREFILL_TOKENS_PER_SEC},
    metrics::writers::Metrics,
    runtime::{EngineActivity, LivenessGuard, WorkerRuntime},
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

/// [`prefill_side_bound`] for a side whose prompt's embeddings come from an
/// encode worker (an encode-prefill-decode dispatch on the rendezvous
/// handoff): its first response waits on the encode worker's forward and
/// the embedding transfer before the prefill worker's own forward, work the
/// worker's books never see (the encode call is acknowledged once the
/// request is on the encoder's wire; the embeddings travel worker to
/// worker). A worker that has answered nothing takes the cold-shape grace
/// here, where [`prefill_side_bound`] judges it at the threshold: its first
/// prompt is the encoder's first as well, and an encoder meeting its first
/// shape builds its kernels in the same silence the grace exists for (a
/// fresh three-role deployment answered its first image and its first video
/// request with the silence verdict at the 3 s threshold, and both in about
/// a second once warm). The grace is what is left of it against the time
/// the worker's prompts have gone unanswered
/// ([`WorkerRuntime::prefill_unanswered_total`]), as a side on a cold shape gets
/// what is left of the grace since its dispatch
/// ([`prefill_side_reprieve`]): the sides of a cold burst share one deadline
/// about the grace after the run began, and a worker given up on without an
/// answer is back at the threshold until it answers, so a real freeze met
/// there costs the grace once. A worker that has answered is judged as a
/// plain side is, the cold-shape grace for a longer prompt included.
pub fn prefill_side_bound_behind_encode(
    worker: &Arc<dyn Worker>,
    prompt_tokens: u64,
) -> Option<Duration> {
    let (_, wedge, _) = thresholds();
    prefill_side_bound_behind_encode_with(worker, prompt_tokens, wedge)
}

/// [`prefill_side_bound_behind_encode`] at the given wedge threshold.
fn prefill_side_bound_behind_encode_with(
    worker: &Arc<dyn Worker>,
    prompt_tokens: u64,
    wedge: Duration,
) -> Option<Duration> {
    let state = worker.runtime_state();
    let state = state.as_deref();
    let grace = match worker.prefill_answered_ago() {
        None => COLD_SHAPE_GRACE
            .saturating_sub(state.map_or(Duration::ZERO, WorkerRuntime::prefill_unanswered_total)),
        Some(_) => cold_shape_grace(state, prompt_tokens),
    };
    side_bound_given(state, prompt_tokens, wedge, 2, grace)
}

fn side_bound_with(
    worker: &Arc<dyn Worker>,
    prompt_tokens: u64,
    wedge: Duration,
    times: u32,
) -> Option<Duration> {
    let state = worker.runtime_state();
    let state = state.as_deref();
    side_bound_given(
        state,
        prompt_tokens,
        wedge,
        times,
        cold_shape_grace(state, prompt_tokens),
    )
}

fn side_bound_given(
    state: Option<&WorkerRuntime>,
    prompt_tokens: u64,
    wedge: Duration,
    times: u32,
    grace: Duration,
) -> Option<Duration> {
    (!wedge.is_zero()).then(|| {
        let eta = state
            .map_or(Duration::ZERO, |state| state.prefill_eta(prompt_tokens))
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
    let state = worker.runtime_state();
    let state = state.as_deref();
    side_reprieve(
        cold_shape_grace(state, 0),
        answered_or_handed_off(
            worker.prefill_answered_ago(),
            worker.prefill_handed_off_ago(),
            bound,
            dispatched_ago,
        ),
        state.and_then(WorkerRuntime::prefill_unanswered_run),
        bound,
        || *backlog.get_or_init(|| backlog_bound(state)),
        dispatched_ago,
    )
}

/// `answered` is `None` when the worker never answered, whatever was handed off.
fn answered_or_handed_off(
    answered: Option<Duration>,
    handed_off: Option<Duration>,
    bound: Duration,
    dispatched_ago: Duration,
) -> Option<Duration> {
    let answered = answered?;
    let past = answered.min(dispatched_ago).saturating_sub(bound);
    Some(match handed_off {
        Some(handed_off) if handed_off < answered && handed_off < bound && past < bound => {
            handed_off.max(past)
        }
        _ => answered,
    })
}

fn backlog_bound(state: Option<&WorkerRuntime>) -> Duration {
    state
        .map_or(Duration::ZERO, WorkerRuntime::prefill_backlog)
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
    state.map_or_else(|| worker.stall_reason(), WorkerRuntime::stall_reason)
}

fn is_superseded(worker: &Arc<dyn Worker>) -> bool {
    worker
        .as_any()
        .downcast_ref::<BasicWorker>()
        .is_some_and(|worker| worker.superseded.load(Ordering::Acquire))
}

/// A reachable transport is not health: a draining engine answering 503 on `/health` still relays
/// KV batches and answers `GetLoads`, so only an outage demotion is signalled for promotion.
pub fn on_contact(worker: &Arc<dyn Worker>) {
    match worker.runtime_state() {
        Some(rt) => {
            with_live_worker(&rt, worker, true, |target| {
                on_contact_on(target, Some(&rt));
            });
        }
        None => on_contact_on(worker, None),
    }
}

pub(crate) fn on_primary_transport_connected(worker: &Arc<dyn Worker>) {
    let state = worker.runtime_state();
    on_contact_on(worker, state.as_ref());
}

fn on_contact_on(worker: &Arc<dyn Worker>, state: Option<&Arc<WorkerRuntime>>) {
    if let Some(state) = state {
        state.note_contact();
    }
    clear_unreachable_on_contact(worker, state);
}

fn signal_if_demoted(worker: &Arc<dyn Worker>) {
    if matches!(
        worker.status(),
        WorkerStatus::NotReady | WorkerStatus::Failed
    ) {
        worker.signal_connected();
    }
}

fn clear_unreachable_on_contact(worker: &Arc<dyn Worker>, state: Option<&Arc<WorkerRuntime>>) {
    let state_ref = state.map(Arc::as_ref);
    if !state_ref.map_or_else(
        || worker.stall_reason() == Some(StallReason::Unreachable),
        WorkerRuntime::unreachable_or_provisional,
    ) {
        return;
    }
    #[cfg(test)]
    tests::fire_liveness_hook(tests::LivenessHook::ContactBeforeLivenessLock);
    let liveness = state_ref.map(WorkerRuntime::liveness_lock);
    if stall_reason_of(worker, state_ref) != Some(StallReason::Unreachable)
        || state_ref.is_some_and(WorkerRuntime::contact_failure_active)
    {
        return;
    }
    if clear_unreachable(worker, state, "contact", true) {
        drop(liveness);
        signal_if_demoted(worker);
    }
}

/// Record freshness from a sibling transport without clearing primary transport failures or vetoes.
pub fn on_sibling_contact(worker: &Arc<dyn Worker>) {
    if let Some(state) = worker.runtime_state() {
        state.note_sibling_contact();
    }
}

fn with_live_worker(
    runtime: &WorkerRuntime,
    worker: &Arc<dyn Worker>,
    need_target: bool,
    f: impl FnOnce(&Arc<dyn Worker>),
) -> bool {
    match worker.as_any().downcast_ref::<BasicWorker>() {
        Some(basic) => basic.with_liveness_target(runtime, worker, need_target, f),
        None => {
            f(worker);
            true
        }
    }
}

/// Confirm primary-transport contact for a decoded reply, honoring any active liveness guard.
pub fn on_decoded_contact(worker: &Arc<dyn Worker>) {
    on_contact(worker);
}

pub(crate) fn contact_failure_seq(worker: &Arc<dyn Worker>) -> Option<u64> {
    worker
        .runtime_state()
        .map(|state| state.contact_failure_seq())
        .or_else(|| worker.transport_failure_generation())
}

/// A health probe passed: contact, and the end of an unreachable veto, but
/// no promotion. The health state machine promotes a pending worker on its
/// first passing probe and a demoted worker on its success threshold (reads a
/// probe timeout apart, or an interval if that is shorter, once one passes); a
/// probe that short-circuited it would make one passing probe out of a
/// flapping engine's run a return to service.
#[cfg(test)]
pub(crate) fn on_probe_passed(worker: &Arc<dyn Worker>) {
    let expected = worker
        .runtime_state()
        .is_none()
        .then(|| {
            worker
                .transport_failure_generation()
                .map(|seq| (seq, now_ms()))
        })
        .flatten();
    on_probe_passed_if_seq(worker, expected);
}

pub(crate) fn on_probe_passed_if_seq(worker: &Arc<dyn Worker>, expected: Option<(u64, u64)>) {
    let state = worker.runtime_state();
    let Some(state_ref) = state.as_deref() else {
        if let Some((seq, _)) = expected {
            if worker.clear_unreachable_if_generation(seq) {
                apply_stall(
                    worker,
                    None,
                    (Some(StallReason::Unreachable), None),
                    "probe",
                    true,
                );
            }
        }
        return;
    };
    let recorded = match expected {
        Some((seq, contact_ms)) => state_ref.note_contact_if_failure_seq(seq, contact_ms),
        None => {
            state_ref.note_contact();
            true
        }
    };
    if !recorded {
        return;
    }
    if state_ref.unreachable_or_provisional() {
        #[cfg(test)]
        tests::fire_liveness_hook(tests::LivenessHook::ProbeBeforeLivenessLock);
        let _liveness = state_ref.liveness_lock();
        if stall_reason_of(worker, Some(state_ref)) != Some(StallReason::Unreachable)
            || state_ref.contact_failure_active()
        {
            return;
        }
        clear_unreachable(worker, state.as_ref(), "probe", true);
    }
}

/// Once nothing is heard for the stall threshold, a wedged veto becomes `Unreachable` here: the
/// failure took the connection its pile was on, so only a contact can say the worker is back.
pub fn on_contact_failed(worker: &Arc<dyn Worker>, what: &'static str) {
    on_contact_failed_with(worker, what, thresholds().0);
}

pub(crate) fn on_primary_transport_failed(worker: &Arc<dyn Worker>, what: &'static str) {
    let state = worker.runtime_state();
    on_contact_failed_on(worker, state.as_ref(), what, thresholds().0);
}

fn on_contact_failed_with(worker: &Arc<dyn Worker>, what: &'static str, stall: Duration) {
    match worker.runtime_state() {
        Some(rt) => {
            with_live_worker(&rt, worker, true, |target| {
                on_contact_failed_on(target, Some(&rt), what, stall);
            });
        }
        None => on_contact_failed_on(worker, None, what, stall),
    }
}

fn on_contact_failed_on(
    worker: &Arc<dyn Worker>,
    state: Option<&Arc<WorkerRuntime>>,
    what: &'static str,
    stall: Duration,
) {
    if let Some(state) = state {
        let observed = state.queue_contact_failure();
        let _liveness = state.liveness_lock();
        if let Some(prev) = state.note_contact_failure(stall, observed) {
            let u = Some(StallReason::Unreachable);
            publish_liveness(worker, state);
            apply_stall(worker, Some(state.as_ref()), (prev, u), what, false);
        }
        return;
    }
    if stalled(Duration::ZERO, stall) {
        set(worker, None, Some(StallReason::Unreachable), what);
    }
}

/// Request-path transport failure: vetoes `worker` at once until its next contact.
pub fn on_transport_failure(worker: &Arc<dyn Worker>, what: &'static str) {
    on_transport_failure_with(worker, what, None, || {});
}

#[inline(always)]
fn on_transport_failure_with(
    worker: &Arc<dyn Worker>,
    what: &'static str,
    now: Option<u64>,
    before_lock: impl FnOnce(),
) {
    let u = Some(StallReason::Unreachable);
    let state = worker.runtime_state();
    let Some(s) = state.as_ref() else {
        return set(worker, None, u, what);
    };
    let (_queued, contact_epoch) = s.begin_request_failure();
    let now = now.unwrap_or_else(now_ms);
    before_lock();
    let liveness = s.liveness_lock();
    if s.contact_epoch() != contact_epoch {
        return;
    }
    let prev = s.note_request_transport_failure(now, contact_epoch, &liveness);
    if prev.is_none() && s.contact_epoch() != contact_epoch {
        return;
    }
    publish_liveness(worker, s);
    if let Some(prev) = prev {
        apply_stall(worker, Some(s.as_ref()), (prev, u), what, false);
    }
}

/// Clears an `Unreachable` veto on an HTTP response head without resetting a breaker streak.
pub fn on_response_head(worker: &Arc<dyn Worker>) {
    let state = worker.runtime_state();
    let state_ref = state.as_deref();
    if let Some(s) = state_ref {
        s.note_contact();
    }
    if !state_ref.map_or_else(
        || worker.stall_reason() == Some(StallReason::Unreachable),
        WorkerRuntime::unreachable_or_provisional,
    ) {
        return;
    }
    let _liveness = state_ref.map(WorkerRuntime::liveness_lock);
    clear_unreachable(worker, state.as_ref(), "response head", false);
}

pub(crate) fn expire_unreachable(
    w: &BasicWorker,
    rt: &Arc<WorkerRuntime>,
    bounds: Option<(Duration, Duration)>,
    held: Option<&LivenessGuard<'_>>,
) -> bool {
    use crate::identity::basic::ConnectionMode;
    let (stall, stale) = bounds.unwrap_or_else(|| {
        let (s, _, st) = thresholds();
        (s, st)
    });
    let max = (w.metadata.spec.connection_mode != ConnectionMode::Zmq
        && w.metadata.health_config.disable_health_check)
        .then_some(if stall.is_zero() {
            DEFAULT_STALL
        } else {
            stall
        });
    let own = if held.is_none() && rt.veto_ready(max, stale, now_ms()) {
        rt.try_liveness_lock()
    } else {
        None
    };
    let Some(g) = held.or(own.as_ref()) else {
        return false;
    };
    let expired = rt.try_expire_request_veto(max, stale, now_ms(), g);
    if expired {
        info!(worker_url = %w.redacted_url(), cause = "re-entry", "Worker re-admitted by liveness");
        rt.note_admitted();
        clear_stall_gauge(w.url(), Some(rt.as_ref()), StallReason::Unreachable);
        w.publish_liveness_state(rt);
    }
    expired
}

fn promote_unreachable(
    w: &Arc<dyn Worker>,
    state: Option<&Arc<WorkerRuntime>>,
    cause: &'static str,
) {
    let u = Some(StallReason::Unreachable);
    let Some(s) = state else {
        return set(w, None, u, cause);
    };
    if let Some(prev) = s.promote_monitor_failure() {
        publish_liveness(w, s);
        apply_stall(w, Some(s.as_ref()), (prev, u), cause, false);
    }
}

fn clear_stall_gauge(url: &str, state: Option<&WorkerRuntime>, prev: StallReason) {
    let _guard = state.map(WorkerRuntime::stall_gauge_lock);
    if state.is_none_or(|s| s.stall_reason() != Some(prev)) {
        Metrics::set_worker_stalled(url, prev.as_str(), false);
    }
}

fn publish_liveness(worker: &Arc<dyn Worker>, state: &Arc<WorkerRuntime>) {
    if let Some(basic) = worker.as_any().downcast_ref::<BasicWorker>() {
        return basic.publish_liveness_state(state);
    }
    let _guard = state.publish_lock();
    state.mark_published_stale();
}

fn clear_unreachable(
    w: &Arc<dyn Worker>,
    s: Option<&Arc<WorkerRuntime>>,
    cause: &str,
    reset: bool,
) -> bool {
    clear_veto(w, s, true, cause, reset)
}

/// Callers must call `note_contact` or `note_token_progress_at` first so an `Unreachable` clear
/// never erases a fresher failure timestamp.
fn clear_veto(
    w: &Arc<dyn Worker>,
    s: Option<&Arc<WorkerRuntime>>,
    unreachable_only: bool,
    cause: &str,
    reset_breaker: bool,
) -> bool {
    if let Some(s) = s {
        if let Some((prev, req)) = s.clear_stall_for_contact(unreachable_only) {
            apply_stall(
                w,
                Some(s.as_ref()),
                (Some(prev), None),
                cause,
                reset_breaker && !req,
            );
            publish_liveness(w, s);
            return true;
        }
        return false;
    }
    let prev = w.stall_reason();
    if prev.is_some_and(|x| !unreachable_only || x == StallReason::Unreachable) && w.set_stall(None)
    {
        apply_stall(w, None, (prev, None), cause, reset_breaker);
        return true;
    }
    false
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
    let state_arc = worker.runtime_state();
    let state = state_arc.as_deref();
    let liveness = state.map(WorkerRuntime::liveness_lock);
    let load = state.map_or(0, WorkerRuntime::tracked_load);
    let previous_load = state.map_or(0, |state| state.swap_load_sample(load));
    let contact_age = state.map_or(Duration::ZERO, WorkerRuntime::contact_age);
    let silent_after_failure =
        state.is_some_and(WorkerRuntime::monitor_failure_pending) && stalled(contact_age, stall);
    let records_stopped = records_stopped(
        state.is_some_and(WorkerRuntime::pushes_load_records),
        state.map_or(Duration::ZERO, WorkerRuntime::latest_contact_age),
        stale,
    );
    match worker.stall_reason() {
        Some(u @ StallReason::Unreachable) => {
            if silent_after_failure {
                if let Some(s) = state {
                    let _ = s.promote_monitor_failure();
                }
            }
            if let Some((b, s)) = worker
                .as_any()
                .downcast_ref::<BasicWorker>()
                .zip(state_arc.as_ref())
            {
                if expire_unreachable(b, s, Some((stall, stale)), liveness.as_ref()) {
                    return;
                }
            } else if let Some((s, g)) = state.filter(|_| records_stopped).zip(liveness.as_ref()) {
                s.try_expire_request_veto(None, stale, now_ms(), g);
            }
            if let Some(s) = state_arc.as_ref().filter(|s| {
                worker.metadata().health_config.disable_health_check
                    && !records_stopped
                    && s.try_release_unreachable_trial(trial)
            }) {
                publish_liveness(worker, s);
                apply_stall(
                    worker,
                    Some(s.as_ref()),
                    (Some(u), None),
                    TRIAL_CAUSE,
                    false,
                );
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
            } else if load == 0 && !state.is_some_and(WorkerRuntime::engine_stalled) {
                set(worker, state, None, "drained");
            }
            return;
        }
        None => {}
    }
    if silent_after_failure {
        promote_unreachable(
            worker,
            state_arc.as_ref(),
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
            state.map_or(Duration::ZERO, WorkerRuntime::token_progress_age),
            wedge_bound(state, wedge),
        )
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
    let state = worker.runtime_state();
    let state_ref = state.as_deref();
    if let Some(activity) = worker.engine_activity() {
        activity.note_engine_progress_at(now_ms);
    }
    if let Some(state) = state_ref {
        state.note_token_contact_at(now_ms);
    }
    if state_ref.map_or_else(
        || worker.stall_reason().is_some(),
        WorkerRuntime::has_stall_or_provisional,
    ) {
        let _liveness = state_ref.map(WorkerRuntime::liveness_lock);
        clear_veto(worker, state.as_ref(), false, "progress", true);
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
    if !with_live_worker(runtime, worker, false, |_| {
        runtime.note_token_contact_at(now_ms);
    }) {
        return;
    }
    if !runtime.has_stall_or_provisional() {
        return;
    }
    with_live_worker(runtime, worker, true, |target| {
        #[cfg(test)]
        tests::fire_liveness_hook(tests::LivenessHook::TokenBeforeLivenessLock);
        let state = target.runtime_state();
        let matched = state.as_ref().filter(|s| std::ptr::eq(s.as_ref(), runtime));
        let liveness = runtime.liveness_lock();
        match runtime.stall_reason() {
            Some(StallReason::Unreachable) if !runtime.contact_failure_active() => {
                if clear_unreachable(target, matched, "contact", true) {
                    drop(liveness);
                    signal_if_demoted(target);
                }
            }
            Some(StallReason::Wedged) => {
                clear_veto(target, matched, false, "progress", true);
            }
            Some(StallReason::Unreachable) | None => {}
        }
    });
}

pub(crate) fn note_load_record(worker: &Arc<dyn Worker>, state: &WorkerRuntime) {
    if is_superseded(worker) || state.pushes_load_records() {
        return;
    }
    let _liveness = state.liveness_lock();
    if !is_superseded(worker) {
        state.note_load_record();
    }
}

fn clear_engine_stall_locked(worker: &Arc<dyn Worker>, state: &WorkerRuntime, cause: &'static str) {
    if !state.engine_stalled() {
        return;
    }
    state.note_engine_stall(false);
    if state.stall_reason() == Some(StallReason::Wedged) && state.tracked_load() == 0 {
        set(worker, Some(state), None, cause);
    }
}

pub(crate) fn retire_engine_load_records(worker: &Arc<dyn Worker>) -> bool {
    let Some(state) = worker.runtime_state() else {
        return false;
    };
    let liveness = state.liveness_lock();
    if is_superseded(worker) {
        return false;
    }
    state.forget_load_records();
    state.set_engine_stall_reported(false, &liveness);
    state.engine_stalled()
}

pub(crate) fn clear_retired_engine_stall(worker: &Arc<dyn Worker>, cause: &'static str) {
    let Some(state) = worker.runtime_state() else {
        return;
    };
    let liveness = state.liveness_lock();
    if is_superseded(worker) || state.engine_stall_reported(&liveness) {
        return;
    }
    clear_engine_stall_locked(worker, &state, cause);
}

pub(crate) fn retire_engine_stall(worker: &Arc<dyn Worker>, cause: &'static str) {
    retire_engine_stall_if(worker, None, true, cause);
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
    let liveness = state.liveness_lock();
    if is_superseded(worker) {
        return false;
    }
    if expected_seq.is_some_and(|seq| state.load_record_seq() != seq) {
        return false;
    }
    if clear_pushed {
        state.forget_load_records();
    }
    state.set_engine_stall_reported(false, &liveness);
    clear_engine_stall_locked(worker, &state, cause);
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
    let liveness = state.map(WorkerRuntime::liveness_lock);
    if is_superseded(worker) {
        return;
    }
    let activity = worker.engine_activity();
    if let (Some(state), Some(activity)) = (state, activity.as_ref()) {
        if !Arc::ptr_eq(activity, &state.engine_activity()) {
            return;
        }
    }
    let tracked_load = activity.as_deref().map_or(0, EngineActivity::tracked_load);
    let token_age = activity
        .as_deref()
        .map_or(Duration::ZERO, EngineActivity::token_progress_age);
    let previous = state.map_or(0, |state| state.swap_waiting_reqs(waiting));
    // The cold-shape grace arms no veto and lifts none: a worker vetoed before the longer prompt
    // reached it is judged as before until it produces.
    let standing = stall_reason_of(worker, state).is_some();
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
    if pushed {
        if let Some((state, liveness)) = state.zip(liveness.as_ref()) {
            state.note_pushed_load_report();
            if stall_reason_of(worker, Some(state)) != Some(StallReason::Unreachable) {
                state.note_engine_stall(engine_stalled);
                state.set_engine_stall_reported(true, liveness);
            }
        }
    }
    match stall_reason_of(worker, state) {
        Some(StallReason::Wedged) => {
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
            if pushed && engine_stalled {
                set(
                    worker,
                    state,
                    Some(StallReason::Wedged),
                    "the engine reports no output for its in-flight requests",
                );
            } else if !wedge.is_zero()
                && wedged_by_queue(tracked_load, waiting, previous, token_age, bound)
            {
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
    let previous = worker.stall_reason();
    if !worker.set_stall(reason) {
        return;
    }
    apply_stall(worker, state, (previous, reason), cause, true);
}

fn apply_stall(
    worker: &Arc<dyn Worker>,
    state: Option<&WorkerRuntime>,
    (previous, reason): (Option<StallReason>, Option<StallReason>),
    cause: &str,
    reset_breaker: bool,
) {
    match reason {
        Some(reason) => {
            warn!(
                worker_url = %worker.redacted_url(),
                reason = reason.as_str(),
                cause,
                contact_age_ms = u64::try_from(state.map_or(Duration::ZERO, WorkerRuntime::contact_age).as_millis()).unwrap_or(u64::MAX),
                "Worker vetoed by liveness"
            );
            let _guard = state.map(WorkerRuntime::stall_gauge_lock);
            let cur = state.map_or(Some(reason), WorkerRuntime::stall_reason);
            if let Some(previous) = previous.filter(|previous| Some(*previous) != cur) {
                Metrics::set_worker_stalled(worker.url(), previous.as_str(), false);
            }
            Metrics::record_worker_stall(worker.url(), reason.as_str(), cur == Some(reason));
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
                if reset_breaker && previous == StallReason::Unreachable {
                    worker.reset_circuit_breaker();
                }
                clear_stall_gauge(worker.url(), state, previous);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use tokio::sync::mpsc;

    use super::*;
    use crate::{
        health::circuit_breaker::CircuitBreakerConfig,
        registry::event::{WorkerConnected, WorkerSignal},
        test_support::{no_health_check, BasicWorkerBuilder},
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum LivenessHook {
        SweepSelectedUnreachable,
        ContactBeforeLivenessLock,
        ProbeBeforeLivenessLock,
        TokenBeforeLivenessLock,
    }

    type LivenessHookFn = Box<dyn FnMut(LivenessHook)>;

    std::thread_local! {
        static LIVENESS_HOOK: std::cell::RefCell<Option<LivenessHookFn>> =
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
                    waited,
                ),
                runtime.prefill_unanswered_run_at(at),
                bound,
                || backlog_bound(w.runtime_state().as_deref()),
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
            let seen =
                answered_or_handed_off(opt(answered), opt(handed_off), bound, ms(dispatched));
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
    /// first response, work the worker's books never see; on a worker that
    /// has answered nothing its prompt is the encoder's first shape as well
    /// (the first image prompt of a fresh deployment, 95 tokens), so the
    /// side gets the grace a plain side is refused, once: a worker that has
    /// answered is judged as a plain side is, the cold-shape grace for a
    /// longer prompt (the first video prompt, 1,162 tokens) included.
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
            Some(DEFAULT_WEDGE),
            "the worker has answered: the threshold, as a plain side"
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
                "a worker that has answered is judged as a plain side is ({prompt_tokens} tokens)"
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
    fn a_request_transport_failure_vetoes_at_once_and_contact_clears_it() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .health_config(no_health_check())
                .build(),
        );
        on_contact(&w);
        assert!(w.routing_state().eligible());
        on_transport_failure(&w, "request stream");
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(!w.routing_state().eligible());
        assert!(w.runtime_state().unwrap().transport_failure_pending());
        on_contact(&w);
        assert!(w.stall_reason().is_none());
        assert!(w.routing_state().eligible());
        assert!(!w.runtime_state().unwrap().transport_failure_pending());
    }

    #[test]
    fn on_response_head_clears_unreachable_without_resetting_breaker_or_clearing_wedged() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 2,
                    ..CircuitBreakerConfig::DEFAULT
                })
                .build(),
        );
        w.record_outcome(502);
        on_transport_failure(&w, "http body cut");
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        on_response_head(&w);
        assert_eq!(w.stall_reason(), None);
        assert!(!w.runtime_state().unwrap().transport_failure_pending());
        assert!(w.routing_state().eligible());

        w.record_outcome(502);
        assert!(
            !w.circuit_breaker_can_execute(),
            "on_response_head must not reset a closed breaker failure streak"
        );

        on_contact_failed_with(&w, "load poll", Duration::ZERO);
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        on_response_head(&w);
        assert_eq!(w.stall_reason(), None);
        assert!(
            !w.circuit_breaker_can_execute(),
            "on_response_head must not reset an open breaker even after a monitor failure"
        );

        w.reset_circuit_breaker();
        set(
            &w,
            w.runtime_state().as_deref(),
            Some(StallReason::Wedged),
            "pile",
        );
        on_response_head(&w);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "on_response_head must not clear a Wedged veto"
        );
    }

    #[test]
    fn unreachable_without_health_check_reenters_after_stall_without_resetting_breaker() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 2,
                    ..CircuitBreakerConfig::DEFAULT
                })
                .build(),
        );
        w.record_outcome(502);
        on_transport_failure(&w, "http request");
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        sweep_with(&w, Duration::from_secs(600), DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        thread::sleep(Duration::from_millis(5));
        sweep_with(&w, Duration::from_millis(1), DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(w.stall_reason(), None, "bounded re-entry clears veto");
        assert!(w.routing_state().eligible());
        w.record_outcome(502);
        assert!(
            !w.circuit_breaker_can_execute(),
            "re-entry must not reset a closed breaker's failure streak"
        );

        let probed = worker();
        on_transport_failure(&probed, "http request");
        thread::sleep(Duration::from_millis(5));
        sweep_with(
            &probed,
            Duration::from_millis(1),
            DEFAULT_WEDGE,
            DEFAULT_STALE,
        );
        assert_eq!(
            probed.stall_reason(),
            Some(StallReason::Unreachable),
            "probed worker waits for its health check"
        );
    }

    #[test]
    fn probe_and_load_contact_after_request_veto_preserve_breaker_streak_and_open_state() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 2,
                    ..CircuitBreakerConfig::DEFAULT
                })
                .build(),
        );
        w.record_outcome(502);
        on_transport_failure(&w, "http request");
        on_probe_passed(&w);
        assert_eq!(w.stall_reason(), None);
        w.record_outcome(502);
        assert!(
            !w.circuit_breaker_can_execute(),
            "passing probe after request veto must not erase closed breaker streak"
        );

        on_transport_failure(&w, "http request");
        on_contact(&w);
        assert_eq!(w.stall_reason(), None);
        assert!(
            !w.circuit_breaker_can_execute(),
            "load poll contact after request veto must not force-close an open breaker"
        );
    }

    #[test]
    fn grpc_worker_with_health_check_disabled_does_not_time_expire_monitor_failure() {
        use crate::identity::basic::ConnectionMode;

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w1:8000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        );
        on_contact_failed_with(&w, "load poll", Duration::ZERO);
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        thread::sleep(Duration::from_millis(5));
        sweep_with(&w, Duration::from_millis(1), DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "health-disabled gRPC worker failing GetLoads must not re-enter before monitor contact"
        );
        assert!(
            w.routing_state().stalled,
            "routing_state must not expire a monitored gRPC worker"
        );
    }

    #[test]
    fn routing_state_reentry_restarts_warmup_without_sweep() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .health_config(no_health_check())
                .build(),
        );
        thread::sleep(Duration::from_millis(20));
        on_transport_failure(&w, "http request");
        assert!(w.routing_state().stalled);
        thread::sleep(DEFAULT_STALL + Duration::from_millis(50));
        let before_reentry = now_ms();
        let state = w.routing_state();
        assert!(!state.stalled, "routing_state re-admits after stall bound");
        assert!(
            noted_since(before_reentry, w.admitted_age()),
            "read-path re-entry must restart warm-up via note_admitted"
        );
    }

    #[test]
    fn a_later_transport_failure_restarts_the_reentry_window() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .health_config(no_health_check())
                .build(),
        );
        let rt = w.runtime_state().expect("runtime");
        on_transport_failure(&w, "http request");
        thread::sleep(Duration::from_millis(300));
        on_transport_failure(&w, "http request");
        assert!(
            !rt.try_expire_request_veto(
                Some(Duration::from_millis(200)),
                DEFAULT_STALE,
                now_ms(),
                &rt.liveness_lock(),
            ),
            "fresh failure stamp must reject expiry against a bound that would expire the first"
        );
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
    }

    #[test]
    fn concurrent_transport_failure_publishes_state_even_when_stall_was_already_set() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        assert!(w.published_available());
        let rt = w.runtime_state().expect("runtime");
        assert_eq!(
            rt.note_request_transport_failure(now_ms(), rt.contact_epoch(), &rt.liveness_lock()),
            Some(None)
        );
        assert!(
            w.published_available(),
            "first failure has not published yet"
        );
        on_transport_failure(&w, "request stream");
        assert!(
            !w.published_available(),
            "second failing caller must publish or invalidate AVAILABLE_CODE before returning"
        );
        assert!(w.routing_state().stalled);
    }

    #[test]
    fn earlier_contact_does_not_clear_fresher_transport_failure() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .health_config(no_health_check())
                .build(),
        );
        let rt = w.runtime_state().expect("runtime");
        on_transport_failure(&w, "request stream");
        rt.note_contact();
        on_transport_failure(&w, "request stream");
        assert_eq!(
            rt.clear_stall_for_contact(true),
            None,
            "earlier contact must reject clear once a fresher failure timestamp appeared"
        );
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(rt.transport_failure_pending());
    }

    #[test]
    fn health_disabled_unmonitored_grpc_worker_reenters_after_request_only_veto() {
        use crate::identity::basic::{ConnectionMode, RuntimeType};

        for runtime in [RuntimeType::Mlx, RuntimeType::Vllm, RuntimeType::Sglang] {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://w1:8000")
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(runtime)
                    .health_config(no_health_check())
                    .build(),
            );
            on_transport_failure(&w, "grpc request");
            assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
            thread::sleep(Duration::from_millis(5));
            sweep_with(&w, Duration::from_millis(1), DEFAULT_WEDGE, DEFAULT_STALE);
            assert_eq!(
                w.stall_reason(),
                None,
                "health-disabled unmonitored {runtime:?} gRPC worker must re-enter after request-only veto"
            );
        }
    }

    #[test]
    fn pending_monitor_failure_is_not_reclassified_as_request_only_by_subsequent_request_failure() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..CircuitBreakerConfig::DEFAULT
                })
                .build(),
        );
        on_contact(&w);
        on_contact_failed(&w, "load poll");
        assert_eq!(
            w.stall_reason(),
            None,
            "contact_age < stall leaves pending stamp"
        );
        assert!(w.runtime_state().unwrap().transport_failure_pending());

        w.record_outcome(502);
        assert!(!w.circuit_breaker_can_execute());
        on_transport_failure(&w, "request stream");
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));

        thread::sleep(Duration::from_millis(5));
        sweep_with(&w, Duration::from_millis(1), DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "pending monitor failure must stay non-expiring after a subsequent request reset"
        );

        on_contact(&w);
        assert_eq!(w.stall_reason(), None);
        assert!(
            w.circuit_breaker_can_execute(),
            "monitor recovery still resets the breaker when a monitor failure preceded the veto"
        );
    }

    #[test]
    fn zmq_worker_does_not_time_expire_request_veto() {
        use crate::identity::basic::{ConnectionMode, RuntimeType};

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("ipc:///tmp/vllm-zmq-test")
                .connection_mode(ConnectionMode::Zmq)
                .runtime_type(RuntimeType::Vllm)
                .health_config(no_health_check())
                .build(),
        );
        on_transport_failure(&w, "request stream");
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        thread::sleep(Duration::from_millis(5));
        sweep_with(&w, Duration::from_millis(1), DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "ZMQ worker must not time-expire a request veto"
        );
        assert!(w.routing_state().stalled);
    }

    #[test]
    fn delayed_apply_stall_after_recovery_does_not_leave_stalled_gauge_at_one() {
        use metrics_exporter_prometheus::PrometheusBuilder;

        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let url = "http://gauge-race-test:8000";
        metrics::with_local_recorder(&recorder, || {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .health_config(no_health_check())
                    .build(),
            );
            let rt = w.runtime_state();
            on_transport_failure(&w, "request stream");
            on_probe_passed(&w);
            assert_eq!(w.stall_reason(), None);
            apply_stall(
                &w,
                rt.as_deref(),
                (None, Some(StallReason::Unreachable)),
                "request stream",
                false,
            );
        });
        let rendered = handle.render();
        let line = rendered
            .lines()
            .find(|l| l.starts_with("smg_worker_stalled{") && l.contains(url))
            .expect("smg_worker_stalled series present");
        assert!(
            line.ends_with(" 0"),
            "delayed apply_stall after recovery must not leave stalled gauge at 1: {line}"
        );
    }

    #[test]
    fn routing_state_never_reports_eligible_across_overload_to_unreachable_transition() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Barrier,
        };

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://race-overload:8000")
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let rt = w.runtime_state().unwrap();
        rt.set_overloaded(true);
        let basic = w.as_any().downcast_ref::<BasicWorker>().unwrap();
        basic.publish_liveness_state(&rt);

        let done = Arc::new(AtomicBool::new(false));
        let start = Arc::new(Barrier::new(2));
        let w_reader = Arc::clone(&w);
        let done_reader = Arc::clone(&done);
        let start_reader = Arc::clone(&start);
        let reader = thread::spawn(move || {
            start_reader.wait();
            while !done_reader.load(Ordering::Relaxed) {
                let s = w_reader.routing_state();
                assert!(
                    s.overloaded || s.stalled,
                    "worker must never look eligible across overload-to-unreachable handoff: {s:?}"
                );
            }
        });

        start.wait();
        for _ in 0..40_000 {
            on_contact_failed_with(&w, "load poll", Duration::ZERO);
            rt.set_overloaded(false);
            basic.publish_liveness_state(&rt);

            rt.set_overloaded(true);
            basic.publish_liveness_state(&rt);
            on_contact(&w);
        }
        done.store(true, Ordering::Relaxed);
        reader.join().expect("reader never observed eligible");
    }

    #[test]
    fn routing_state_never_reports_eligible_across_wedged_to_overload_transition() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Barrier,
        };

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://race-wedged-overload:8000")
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let rt = w.runtime_state().unwrap();
        let basic = w.as_any().downcast_ref::<BasicWorker>().unwrap();
        set(&w, Some(&rt), Some(StallReason::Wedged), "test");

        let done = Arc::new(AtomicBool::new(false));
        let start = Arc::new(Barrier::new(2));
        let w_reader = Arc::clone(&w);
        let done_reader = Arc::clone(&done);
        let start_reader = Arc::clone(&start);
        let reader = thread::spawn(move || {
            start_reader.wait();
            while !done_reader.load(Ordering::Relaxed) {
                let s = w_reader.routing_state();
                assert!(
                    s.overloaded || s.stalled,
                    "worker must never look eligible across wedged-to-overload handoff: {s:?}"
                );
            }
        });

        start.wait();
        for _ in 0..80_000 {
            rt.set_overloaded(true);
            rt.note_token_progress();
            let _ = rt.clear_stall_for_contact(false);
            basic.publish_liveness_state(&rt);

            rt.set_stall(Some(StallReason::Wedged));
            rt.set_overloaded(false);
            basic.publish_liveness_state(&rt);
        }
        done.store(true, Ordering::Relaxed);
        reader.join().expect("reader never observed eligible");
    }

    #[test]
    fn delayed_unreachable_apply_stall_does_not_clear_fresh_engine_stall() {
        let w = worker();
        let rt = w.runtime_state().unwrap();
        on_transport_failure(&w, "request stream");
        on_contact(&w);
        let wedge = Duration::from_millis(1);
        on_load_report_with(&w, 0, Some(Duration::from_secs(4)), true, None, wedge);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());

        apply_stall(
            &w,
            Some(&rt),
            (None, Some(StallReason::Unreachable)),
            "request stream",
            false,
        );
        assert!(
            rt.engine_stalled(),
            "delayed Unreachable apply_stall must not erase newer engine_stalled"
        );
        sweep_with(&w, DEFAULT_STALL, wedge, DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "empty-load sweep must not re-admit an engine-stalled worker"
        );
    }

    #[test]
    fn delayed_apply_stall_after_recovery_still_counts_stall_transition() {
        use metrics_exporter_prometheus::PrometheusBuilder;

        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let url = "http://transition-race-test:8000";
        metrics::with_local_recorder(&recorder, || {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .health_config(no_health_check())
                    .build(),
            );
            let rt = w.runtime_state().unwrap();
            assert_eq!(
                rt.note_request_transport_failure(
                    now_ms(),
                    rt.contact_epoch(),
                    &rt.liveness_lock()
                ),
                Some(None)
            );
            publish_liveness(&w, &rt);
            on_probe_passed(&w);
            assert_eq!(w.stall_reason(), None);
            apply_stall(
                &w,
                Some(&rt),
                (None, Some(StallReason::Unreachable)),
                "request stream",
                false,
            );
        });
        let rendered = handle.render();
        let gauge = rendered
            .lines()
            .find(|l| l.starts_with("smg_worker_stalled{") && l.contains(url))
            .expect("smg_worker_stalled series present");
        assert!(
            gauge.ends_with(" 0"),
            "delayed apply_stall after recovery must keep gauge at 0: {gauge}"
        );
        let counter = rendered
            .lines()
            .find(|l| l.starts_with("smg_worker_stall_transitions_total{") && l.contains(url))
            .expect("smg_worker_stall_transitions_total series present");
        assert!(
            counter.ends_with(" 1"),
            "delayed apply_stall after recovery must still count the transition: {counter}"
        );
    }

    #[test]
    fn recovery_before_delayed_unreachable_apply_stall_still_clears_prior_engine_stall() {
        let w = worker();
        let rt = w.runtime_state().unwrap();
        let wedge = Duration::from_millis(1);
        on_load_report_with(&w, 0, Some(Duration::from_secs(4)), true, None, wedge);
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());

        assert_eq!(
            rt.note_request_transport_failure(now_ms(), rt.contact_epoch(), &rt.liveness_lock()),
            Some(Some(StallReason::Wedged))
        );
        publish_liveness(&w, &rt);
        on_probe_passed(&w);
        assert_eq!(w.stall_reason(), None);
        apply_stall(
            &w,
            Some(&rt),
            (Some(StallReason::Wedged), Some(StallReason::Unreachable)),
            "request stream",
            false,
        );
        assert!(
            !rt.engine_stalled(),
            "entering Unreachable must clear prior engine_stalled even if recovery precedes apply_stall"
        );
        set(&w, Some(&rt), Some(StallReason::Wedged), "pile");
        sweep_with(&w, DEFAULT_STALL, wedge, DEFAULT_STALE);
        assert_eq!(
            w.stall_reason(),
            None,
            "subsequent pile-only wedge must drain on empty-load sweep"
        );
    }

    #[test]
    fn concurrent_probe_and_report_after_unreachable_keeps_fresh_engine_stall() {
        use std::sync::Barrier;

        use metrics_exporter_prometheus::PrometheusBuilder;

        let recorder = Arc::new(PrometheusBuilder::new().build_recorder());
        let w = worker();
        let rt = w.runtime_state().unwrap();
        let wedge = Duration::from_millis(1);
        let rounds = 4_000;
        let go = Arc::new(Barrier::new(2));
        let end = Arc::new(Barrier::new(2));

        let w_bg = Arc::clone(&w);
        let rt_bg = Arc::clone(&rt);
        let go_bg = Arc::clone(&go);
        let end_bg = Arc::clone(&end);
        let rec_bg = Arc::clone(&recorder);
        let t = thread::spawn(move || {
            metrics::with_local_recorder(rec_bg.as_ref(), || {
                for _ in 0..rounds {
                    go_bg.wait();
                    apply_stall(
                        &w_bg,
                        Some(&rt_bg),
                        (Some(StallReason::Wedged), Some(StallReason::Unreachable)),
                        "request stream",
                        false,
                    );
                    end_bg.wait();
                }
            });
        });

        for _ in 0..rounds {
            rt.note_engine_stall(false);
            let _ = rt.note_request_transport_failure(
                now_ms(),
                rt.contact_epoch(),
                &rt.liveness_lock(),
            );
            go.wait();
            rt.note_contact();
            let _ = rt.clear_stall_for_contact(true);
            on_load_report_with(&w, 0, Some(Duration::from_secs(4)), true, None, wedge);
            end.wait();
            assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
            assert!(
                rt.engine_stalled(),
                "delayed apply_stall must not erase fresh engine_stalled set after probe recovery"
            );
        }
        t.join().expect("worker thread finished");
    }

    #[test]
    fn routing_state_never_reports_eligible_across_breaker_to_unreachable_transition() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Barrier,
        };

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://race-breaker-unreachable:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..CircuitBreakerConfig::DEFAULT
                })
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w.record_outcome(502);
        assert!(!w.circuit_breaker_can_execute());

        let done = Arc::new(AtomicBool::new(false));
        let start = Arc::new(Barrier::new(2));
        let w_reader = Arc::clone(&w);
        let done_reader = Arc::clone(&done);
        let start_reader = Arc::clone(&start);
        let reader = thread::spawn(move || {
            start_reader.wait();
            while !done_reader.load(Ordering::Relaxed) {
                let s = w_reader.routing_state();
                assert!(
                    !s.eligible(),
                    "worker must never look eligible across breaker/unreachable handoff: {s:?}"
                );
                assert!(
                    !w_reader.is_available(),
                    "is_available must never return true across breaker/unreachable handoff"
                );
            }
        });

        start.wait();
        for _ in 0..40_000 {
            on_transport_failure(&w, "request stream");
            w.reset_circuit_breaker();
            w.record_outcome(502);
            on_contact(&w);
        }
        done.store(true, Ordering::Relaxed);
        reader.join().expect("reader never observed eligible");
        assert!(!w.circuit_breaker_can_execute());
    }

    #[test]
    fn liveness_word_preserves_overload_and_drops_request_only_on_monitor_failure() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let rt = w.runtime_state().unwrap();
        rt.set_overloaded(true);
        assert!(rt.is_overloaded());

        on_transport_failure(&w, "http request");
        assert!(
            rt.is_overloaded(),
            "request failure must keep OVERLOADED_BIT"
        );
        assert!(w.routing_state().overloaded);

        thread::sleep(Duration::from_millis(5));
        assert!(rt.try_expire_request_veto(
            Some(Duration::from_millis(1)),
            DEFAULT_STALE,
            now_ms(),
            &rt.liveness_lock(),
        ));
        assert!(
            rt.is_overloaded(),
            "request veto expiry must keep OVERLOADED_BIT"
        );
        assert!(w.routing_state().overloaded);

        assert!(rt.set_stall(Some(StallReason::Wedged)));
        assert!(
            rt.is_overloaded(),
            "set_stall(Some) must keep OVERLOADED_BIT"
        );
        assert!(rt.set_stall(None));
        assert!(
            rt.is_overloaded(),
            "set_stall(None) must keep OVERLOADED_BIT"
        );
        assert!(w.routing_state().overloaded);

        on_transport_failure(&w, "http request");
        on_contact(&w);
        assert_eq!(w.stall_reason(), None);
        assert!(
            rt.is_overloaded(),
            "clear_stall_for_contact must keep OVERLOADED_BIT"
        );
        assert!(w.routing_state().overloaded);

        rt.note_engine_stall(true);
        assert!(rt.set_stall(Some(StallReason::Wedged)));
        assert!(rt.engine_stalled(), "Wedged must keep ENGINE_STALLED_BIT");
        assert!(rt.set_stall(Some(StallReason::Unreachable)));
        assert!(
            !rt.engine_stalled(),
            "set_stall(Unreachable) must clear ENGINE_STALLED_BIT atomically"
        );
        assert!(rt.is_overloaded());

        let w2: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w2:8000")
                .health_config(no_health_check())
                .build(),
        );
        on_transport_failure(&w2, "http request");
        on_contact_failed_with(&w2, "load poll", Duration::ZERO);
        thread::sleep(Duration::from_millis(5));
        sweep_with(&w2, Duration::from_millis(1), DEFAULT_WEDGE, DEFAULT_STALE);
        assert_eq!(
            w2.stall_reason(),
            Some(StallReason::Unreachable),
            "monitor failure after request failure must drop REQUEST_ONLY_BIT so veto does not expire"
        );
    }

    #[test]
    fn routing_state_never_reports_eligible_across_unpublished_unreachable_to_breaker_handoff() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Barrier,
        };

        use crate::health::circuit_breaker::CircuitState;

        let basic = Arc::new(
            BasicWorkerBuilder::new("http://race-unpublished-handoff:8000")
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    timeout_duration: Duration::from_secs(30),
                    ..CircuitBreakerConfig::DEFAULT
                })
                .build(),
        );
        let cb = basic.circuit_breaker.load_full();
        let w: Arc<dyn Worker> = basic;
        w.set_status(WorkerStatus::Ready);
        on_transport_failure(&w, "request stream");
        let rt = w.runtime_state().unwrap();

        let done = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let failed = Arc::new(AtomicBool::new(false));
        let b_start = Arc::new(Barrier::new(3));
        let b_end = Arc::new(Barrier::new(3));

        let readers: Vec<_> = (0..4)
            .map(|_| {
                let w_r = Arc::clone(&w);
                let done_r = Arc::clone(&done);
                let failed_r = Arc::clone(&failed);
                thread::spawn(move || {
                    while !done_r.load(Ordering::Relaxed) {
                        let s = w_r.routing_state();
                        if s.eligible() {
                            failed_r.store(true, Ordering::Release);
                            panic!(
                                "worker must never look eligible across unpublished unreachable->breaker handoff: {s:?}"
                            );
                        }
                        if w_r.is_available() {
                            failed_r.store(true, Ordering::Release);
                            panic!(
                                "is_available must never return true across unpublished unreachable->breaker handoff"
                            );
                        }
                    }
                })
            })
            .collect();

        let (w1, s1, e1, st1) = (
            Arc::clone(&w),
            Arc::clone(&b_start),
            Arc::clone(&b_end),
            Arc::clone(&stop),
        );
        let t_breaker = thread::spawn(move || loop {
            s1.wait();
            if st1.load(Ordering::Acquire) {
                break;
            }
            w1.record_outcome(502);
            e1.wait();
        });

        let (w2, rt2, cb2, s2, e2, st2) = (
            Arc::clone(&w),
            Arc::clone(&rt),
            Arc::clone(&cb),
            Arc::clone(&b_start),
            Arc::clone(&b_end),
            Arc::clone(&stop),
        );
        let t_contact = thread::spawn(move || loop {
            s2.wait();
            if st2.load(Ordering::Acquire) {
                break;
            }
            while cb2.peek_state() != CircuitState::Open {
                std::hint::spin_loop();
            }
            clear_veto(&w2, Some(&rt2), false, "probe", false);
            e2.wait();
        });

        for _ in 0..8_000 {
            if failed.load(Ordering::Acquire) {
                break;
            }
            rt.note_contact();
            let hold = rt.publish_lock();
            b_start.wait();
            while w.stall_reason().is_some() {
                std::hint::spin_loop();
            }
            drop(hold);
            b_end.wait();
            on_transport_failure(&w, "request stream");
            w.reset_circuit_breaker();
        }
        stop.store(true, Ordering::Release);
        b_start.wait();
        done.store(true, Ordering::Relaxed);
        t_breaker.join().expect("breaker thread finished");
        t_contact.join().expect("contact thread finished");
        for reader in readers {
            reader.join().expect("reader never observed eligible");
        }
    }

    #[test]
    fn concurrent_sweep_cannot_turn_expired_request_veto_into_permanent_unreachable() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Barrier,
        };

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://race-sweep-expire:8000")
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let rt = w.runtime_state().expect("runtime");

        let done = Arc::new(AtomicBool::new(false));
        let start = Arc::new(Barrier::new(3));
        let sweepers: Vec<_> = (0..2)
            .map(|_| {
                let w_s = Arc::clone(&w);
                let done_s = Arc::clone(&done);
                let start_s = Arc::clone(&start);
                thread::spawn(move || {
                    start_s.wait();
                    while !done_s.load(Ordering::Relaxed) {
                        sweep_with(&w_s, Duration::ZERO, DEFAULT_WEDGE, DEFAULT_STALE);
                    }
                })
            })
            .collect();

        start.wait();
        for _ in 0..40_000 {
            on_transport_failure(&w, "http request");
            let _ = rt.try_expire_request_veto(
                Some(Duration::ZERO),
                DEFAULT_STALE,
                now_ms(),
                &rt.liveness_lock(),
            );
            if w.stall_reason() == Some(StallReason::Unreachable)
                && !rt.try_expire_request_veto(
                    Some(Duration::ZERO),
                    DEFAULT_STALE,
                    now_ms(),
                    &rt.liveness_lock(),
                )
            {
                done.store(true, Ordering::Relaxed);
                for s in sweepers {
                    let _ = s.join();
                }
                panic!(
                    "concurrent sweep reinstated a non-expiring Unreachable veto from an expired request cooldown"
                );
            }
        }
        done.store(true, Ordering::Relaxed);
        for s in sweepers {
            s.join().expect("sweeper finished");
        }
    }

    #[test]
    fn token_progress_clears_wedged_and_preserves_pending_monitor_failure() {
        let w = worker();
        let rt = w.runtime_state().expect("runtime");
        set(&w, Some(&rt), Some(StallReason::Wedged), "pile");
        assert_eq!(w.stall_reason(), Some(StallReason::Wedged));

        rt.note_token_progress_at(now_ms());
        on_contact_failed(&w, "kv stream");
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "fresh contact keeps Wedged until stall threshold"
        );
        assert!(rt.transport_failure_pending());

        assert_eq!(
            rt.clear_stall_for_contact(false),
            Some((StallReason::Wedged, false)),
            "pending monitor failure must not block token progress from clearing Wedged"
        );
        assert_eq!(w.stall_reason(), None);
        assert!(
            rt.transport_failure_pending(),
            "clearing Wedged must preserve the pending monitor failure timestamp"
        );
    }

    #[test]
    fn health_disabled_request_veto_expiry_does_not_depend_on_load_report_arrival() {
        use crate::identity::basic::{ConnectionMode, RuntimeType};

        let make = |url: &str| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .health_config(no_health_check())
                    .build(),
            )
        };
        let before_report = make("grpc://w-before:8000");
        let after_report = make("grpc://w-after:8000");
        after_report
            .runtime_state()
            .expect("runtime")
            .note_load_record();

        on_transport_failure(&before_report, "grpc request");
        on_transport_failure(&after_report, "grpc request");
        thread::sleep(Duration::from_millis(5));
        sweep_with(
            &before_report,
            Duration::from_millis(1),
            DEFAULT_WEDGE,
            DEFAULT_STALE,
        );
        sweep_with(
            &after_report,
            Duration::from_millis(1),
            DEFAULT_WEDGE,
            DEFAULT_STALE,
        );
        assert_eq!(before_report.stall_reason(), None);
        assert_eq!(
            after_report.stall_reason(),
            None,
            "request-only cooldown expiry must not depend on whether a load report arrived"
        );

        for w in [&before_report, &after_report] {
            on_contact_failed_with(w, "kv stream", Duration::ZERO);
            thread::sleep(Duration::from_millis(5));
            sweep_with(w, Duration::from_millis(1), DEFAULT_WEDGE, DEFAULT_STALE);
            assert_eq!(
                w.stall_reason(),
                Some(StallReason::Unreachable),
                "monitor failure must still hold until contact"
            );
        }
    }

    #[test]
    fn routing_state_never_reports_eligible_ignoring_overload_across_overloaded_breaker_unreachable_handoff(
    ) {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Barrier,
        };

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://race-overloaded-breaker-unreachable:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..CircuitBreakerConfig::DEFAULT
                })
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w.set_overloaded(true);
        w.record_outcome(502);
        assert!(!w.circuit_breaker_can_execute());

        let done = Arc::new(AtomicBool::new(false));
        let start = Arc::new(Barrier::new(2));
        let w_reader = Arc::clone(&w);
        let done_reader = Arc::clone(&done);
        let start_reader = Arc::clone(&start);
        let reader = thread::spawn(move || {
            start_reader.wait();
            while !done_reader.load(Ordering::Relaxed) {
                let s = w_reader.routing_state();
                assert!(
                    !s.eligible_ignoring_overload(),
                    "overloaded worker must never pass eligible_ignoring_overload across breaker/unreachable handoff: {s:?}"
                );
            }
        });

        start.wait();
        for _ in 0..40_000 {
            on_transport_failure(&w, "request stream");
            w.reset_circuit_breaker();
            w.record_outcome(502);
            on_contact(&w);
        }
        done.store(true, Ordering::Relaxed);
        reader
            .join()
            .expect("reader never observed eligible_ignoring_overload");
    }

    #[test]
    fn delayed_older_failure_does_not_shorten_newer_cooldown() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://reversed-failure-order:8000")
                .health_config(no_health_check())
                .build(),
        );
        let rt = w.runtime_state().expect("runtime");
        assert_eq!(
            rt.note_request_transport_failure(500, rt.contact_epoch(), &rt.liveness_lock()),
            Some(None)
        );
        assert_eq!(
            rt.note_request_transport_failure(100, rt.contact_epoch(), &rt.liveness_lock()),
            None
        );
        assert!(
            !rt.try_expire_request_veto(
                Some(Duration::from_millis(200)),
                DEFAULT_STALE,
                600,
                &rt.liveness_lock(),
            ),
            "older delayed failure timestamp must not overwrite newer cooldown"
        );
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(
            rt.try_expire_request_veto(
                Some(Duration::from_millis(200)),
                DEFAULT_STALE,
                700,
                &rt.liveness_lock(),
            ),
            "cooldown expires once the newer failure timestamp ages past the bound"
        );
        assert_eq!(w.stall_reason(), None);
    }

    #[test]
    fn monitor_failure_promotion_rejects_request_only_and_cleared_stamps() {
        let w = worker();
        let rt = w.runtime_state().expect("runtime");

        on_transport_failure(&w, "http request");
        assert!(!rt.monitor_failure_pending());
        assert_eq!(rt.promote_monitor_failure(), None);

        on_contact(&w);
        assert_eq!(w.stall_reason(), None);
        assert!(!rt.monitor_failure_pending());
        assert_eq!(rt.promote_monitor_failure(), None);

        rt.note_engine_stall(true);
        set(&w, Some(&rt), Some(StallReason::Wedged), "pile");
        rt.note_transport_failure();
        assert!(rt.monitor_failure_pending());
        assert_eq!(
            rt.promote_monitor_failure(),
            Some(Some(StallReason::Wedged))
        );
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(!rt.engine_stalled());
        assert_eq!(rt.promote_monitor_failure(), None);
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
    fn stale_contact_preserves_unreachable_veto_across_request_cooldown_expiry() {
        use crate::identity::basic::{ConnectionMode, RuntimeType};

        let make = |url: &str| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .health_config(no_health_check())
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold: 1,
                        ..CircuitBreakerConfig::DEFAULT
                    })
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let w_sweep = make("grpc://w-overlap-sweep:8000");
        let w_read = make("grpc://w-overlap-read:8000");
        for w in [&w_sweep, &w_read] {
            w.runtime_state().expect("runtime").note_load_record();
            on_contact(w);
        }
        thread::sleep(Duration::from_millis(28));
        for w in [&w_sweep, &w_read] {
            on_transport_failure(w, "grpc request");
            w.record_outcome(502);
        }
        thread::sleep(Duration::from_millis(15));

        sweep_with(
            &w_sweep,
            Duration::from_millis(10),
            DEFAULT_WEDGE,
            Duration::from_millis(35),
        );
        let read_basic = w_read
            .as_any()
            .downcast_ref::<BasicWorker>()
            .expect("basic");
        let read_rt = w_read.runtime_state().expect("runtime");
        assert!(
            !expire_unreachable(
                read_basic,
                &read_rt,
                Some((Duration::from_millis(10), Duration::from_millis(35))),
                None,
            ),
            "read-path expiry must preserve contact-required Unreachable veto once stale-contact threshold passed"
        );

        for (label, w) in [("sweep", &w_sweep), ("read", &w_read)] {
            let rt = w.runtime_state().expect("runtime");
            assert_eq!(
                w.stall_reason(),
                Some(StallReason::Unreachable),
                "{label} must preserve contact-required Unreachable veto once stale-contact threshold passed"
            );
            assert!(
                !rt.try_expire_request_veto(
                    Some(Duration::ZERO),
                    Duration::ZERO,
                    now_ms(),
                    &rt.liveness_lock(),
                ),
                "{label} must have cleared REQUEST_ONLY_BIT so veto cannot later time-expire"
            );
            assert!(!w.routing_state().eligible());
            on_contact(w);
            assert_eq!(w.stall_reason(), None);
            assert!(
                w.circuit_breaker_can_execute(),
                "{label} clearing promoted stale-contact veto on contact must reset the breaker"
            );
        }

        let w_det = make("grpc://w-overlap-exact:8000");
        let rt_det = w_det.runtime_state().expect("runtime");
        let t0 = now_ms().max(1);
        rt_det.note_load_record();
        rt_det.note_token_progress_at(t0);
        assert_eq!(
            rt_det.note_request_transport_failure(
                t0 + 14_000,
                rt_det.contact_epoch(),
                &rt_det.liveness_lock()
            ),
            Some(None)
        );
        assert!(
            !rt_det.try_expire_request_veto(
                Some(Duration::from_secs(2)),
                Duration::from_secs(15),
                t0 + 16_000,
                &rt_det.liveness_lock(),
            ),
            "overlapping 0s contact / 14s failure / 15s stale / 16s expiry must preserve Unreachable"
        );
        assert_eq!(w_det.stall_reason(), Some(StallReason::Unreachable));
        assert!(
            !rt_det.try_expire_request_veto(
                Some(Duration::ZERO),
                Duration::ZERO,
                t0 + 20_000,
                &rt_det.liveness_lock(),
            ),
            "promoted stale veto must stay Unreachable until contact"
        );
        on_contact(&w_det);
        assert_eq!(w_det.stall_reason(), None);
    }

    #[test]
    fn on_transport_failure_serializes_with_liveness_lock_against_wedged_clear() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w-transport-lock:8000")
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..CircuitBreakerConfig::DEFAULT
                })
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let rt = w.runtime_state().expect("runtime");
        rt.note_engine_stall(true);
        set(&w, Some(&rt), Some(StallReason::Wedged), "test");
        w.record_outcome(502);
        assert!(!w.circuit_breaker_can_execute(), "breaker must be open");

        let guard = rt.liveness_lock();
        let entered = Arc::new(AtomicBool::new(false));
        let entered_bg = Arc::clone(&entered);
        let w_bg = Arc::clone(&w);
        let handle = thread::spawn(move || {
            entered_bg.store(true, Ordering::Release);
            on_transport_failure(&w_bg, "http request");
        });
        while !entered.load(Ordering::Acquire) {
            thread::yield_now();
        }
        thread::sleep(Duration::from_millis(25));
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Wedged),
            "on_transport_failure must block on liveness_lock instead of racing a Wedged clear"
        );
        set(&w, Some(&rt), None, "load stream disabled");
        drop(guard);
        handle.join().expect("transport failure thread");

        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "serialized request failure must stand after the earlier Wedged clear completes"
        );
        assert!(
            !w.circuit_breaker_can_execute(),
            "earlier Wedged clear must not observe Unreachable and reset the circuit breaker"
        );
        assert!(
            !rt.monitor_failure_pending(),
            "request failure must keep REQUEST_ONLY_BIT instead of leaving a monitor stamp"
        );
    }

    #[test]
    fn stale_promotion_preserves_failure_timestamp_against_paused_earlier_contact() {
        use crate::identity::basic::{ConnectionMode, RuntimeType};

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-stale-ts:8000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..CircuitBreakerConfig::DEFAULT
                })
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let rt = w.runtime_state().expect("runtime");
        rt.note_load_record();
        rt.note_contact();
        thread::sleep(Duration::from_millis(15));
        on_transport_failure(&w, "grpc request");
        w.record_outcome(502);
        assert!(!w.circuit_breaker_can_execute(), "breaker must be open");
        thread::sleep(Duration::from_millis(25));

        sweep_with(
            &w,
            Duration::from_millis(10),
            DEFAULT_WEDGE,
            Duration::from_millis(30),
        );
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));

        // Simulate the earlier on_contact resuming after note_contact() stamped the old contact.
        {
            let _liveness = rt.liveness_lock();
            clear_unreachable(&w, Some(&rt), "contact", true);
        }
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "stale promotion must preserve failure timestamp so an earlier paused on_contact cannot clear the newer veto"
        );
        assert!(
            !w.circuit_breaker_can_execute(),
            "earlier paused on_contact must not reset the circuit breaker"
        );

        on_contact(&w);
        assert_eq!(w.stall_reason(), None);
        assert!(
            w.circuit_breaker_can_execute(),
            "fresh contact must clear the promoted veto and reset the breaker"
        );
    }

    #[test]
    fn read_path_expire_unreachable_skips_when_liveness_lock_is_contended() {
        use crate::identity::basic::{ConnectionMode, RuntimeType};

        let make = |url: &str| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let w_stale = make("grpc://w-read-contended-stale:8000");
        let rt_stale = w_stale.runtime_state().expect("runtime");
        let basic_stale = w_stale
            .as_any()
            .downcast_ref::<BasicWorker>()
            .expect("basic");
        rt_stale.note_load_record();
        rt_stale.note_contact();
        thread::sleep(Duration::from_millis(20));
        on_transport_failure(&w_stale, "grpc request");
        thread::sleep(Duration::from_millis(20));
        {
            let _held = rt_stale.liveness_lock();
            assert!(
                !expire_unreachable(
                    basic_stale,
                    &rt_stale,
                    Some((Duration::from_millis(10), Duration::from_millis(30))),
                    None,
                ),
                "contended read-path expiry must not block or expire"
            );
        }
        assert!(
            expire_unreachable(
                basic_stale,
                &rt_stale,
                Some((Duration::from_millis(10), Duration::ZERO)),
                None,
            ),
            "contended read-path call must not have stripped REQUEST_ONLY_BIT while liveness_lock was held"
        );

        let w_exp = make("grpc://w-read-contended-exp:8000");
        let rt_exp = w_exp.runtime_state().expect("runtime");
        let basic_exp = w_exp.as_any().downcast_ref::<BasicWorker>().expect("basic");
        on_transport_failure(&w_exp, "grpc request");
        thread::sleep(Duration::from_millis(15));
        {
            let _held = rt_exp.liveness_lock();
            assert!(
                !expire_unreachable(
                    basic_exp,
                    &rt_exp,
                    Some((Duration::from_millis(10), Duration::ZERO)),
                    None,
                ),
                "contended read-path expiry must leave cooldown expiry for uncontended read or sweep"
            );
            assert_eq!(w_exp.stall_reason(), Some(StallReason::Unreachable));
        }
        assert!(expire_unreachable(
            basic_exp,
            &rt_exp,
            Some((Duration::from_millis(10), Duration::ZERO)),
            None,
        ));
        assert_eq!(w_exp.stall_reason(), None);
    }

    #[test]
    fn stale_promotion_aba_cannot_promote_fresh_request_failure() {
        use std::sync::atomic::{AtomicBool, Ordering};

        use crate::identity::basic::{ConnectionMode, RuntimeType};

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-aba-stale:8000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let rt = w.runtime_state().expect("runtime");
        let t0 = now_ms().max(1);
        let ts = t0 + 15_000;
        rt.note_load_record();
        rt.note_token_progress_at(t0);
        on_transport_failure_with(&w, "grpc request", Some(ts), || {});

        let mut calls = 0usize;
        let mut handle = None;
        let guard = rt.liveness_lock();
        let expired = rt.try_expire_request_veto_with(
            Some(Duration::from_secs(2)),
            Duration::from_secs(15),
            ts,
            &guard,
            || {
                calls += 1;
                if calls != 2 {
                    return;
                }
                rt.note_token_progress_at(ts);
                let entered = Arc::new(AtomicBool::new(false));
                let entered_bg = Arc::clone(&entered);
                let w_bg = Arc::clone(&w);
                handle = Some(thread::spawn(move || {
                    on_transport_failure_with(&w_bg, "grpc request", Some(ts), || {
                        entered_bg.store(true, Ordering::Release);
                    });
                }));
                while !entered.load(Ordering::Acquire) {
                    thread::yield_now();
                }
            },
        );
        drop(guard);
        handle
            .expect("stale hook must fire inside CAS attempt")
            .join()
            .expect("same-ms failure thread");

        assert!(!expired);
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(
            rt.try_expire_request_veto(
                Some(Duration::from_secs(2)),
                Duration::from_secs(15),
                ts + 2_000,
                &rt.liveness_lock(),
            ),
            "fresh same-ms failure after contact must keep REQUEST_ONLY_BIT and expire after cooldown"
        );
        assert_eq!(w.stall_reason(), None);
    }

    #[test]
    fn retire_engine_stall_forgets_pushed_loads_for_streamless_replacement() {
        use crate::identity::basic::{ConnectionMode, RuntimeType};

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-retire-push:8000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let rt = w.runtime_state().expect("runtime");
        let t0 = now_ms().max(1);
        rt.note_load_record();
        rt.note_token_progress_at(t0);
        assert!(rt.pushes_load_records());

        retire_engine_stall(&w, "load stream disabled");
        assert!(
            !rt.pushes_load_records(),
            "retire_engine_stall must clear pushed_loads even when engine_stalled is false"
        );

        on_transport_failure_with(&w, "grpc request", Some(t0 + 14_000), || {});
        assert!(
            rt.try_expire_request_veto(
                Some(Duration::from_secs(2)),
                Duration::from_secs(15),
                t0 + 16_000,
                &rt.liveness_lock(),
            ),
            "retired stream must not turn a streamless replacement's cooldown permanent at 15s"
        );
        assert_eq!(w.stall_reason(), None);
    }

    #[test]
    fn queued_request_failure_cannot_override_newer_contact_on_monitor_veto() {
        use std::sync::atomic::{AtomicBool, Ordering};

        use crate::identity::basic::{ConnectionMode, RuntimeType};

        let make = |url| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .health_config(no_health_check())
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold: 1,
                        timeout_duration: Duration::from_secs(30),
                        ..CircuitBreakerConfig::DEFAULT
                    })
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let w = make("grpc://w-queued-req-contact:8000");
        let rt = w.runtime_state().expect("runtime");
        w.record_circuit_breaker_outcome(false);
        assert!(!w.circuit_breaker_can_execute());
        on_contact_failed_with(&w, "load poll", Duration::ZERO);
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(rt.monitor_failure_pending());

        let guard = rt.liveness_lock();
        let captured = Arc::new(AtomicBool::new(false));
        let captured_bg = Arc::clone(&captured);
        let w_fail = Arc::clone(&w);
        let fail_handle = thread::spawn(move || {
            on_transport_failure_with(&w_fail, "grpc request", None, || {
                captured_bg.store(true, Ordering::Release);
            });
        });
        while !captured.load(Ordering::Acquire) {
            thread::yield_now();
        }

        // Newer contact clears the pending stamp while the queued request failure waits on
        // liveness_lock; the failure then wins the lock before contact's clear runs.
        rt.note_contact();
        assert!(!rt.transport_failure_pending());
        drop(guard);
        fail_handle.join().expect("queued request failure thread");

        {
            let _liveness = rt.liveness_lock();
            clear_unreachable(&w, Some(&rt), "contact", true);
        }
        assert_eq!(
            w.stall_reason(),
            None,
            "newer contact must clear monitor-origin Unreachable instead of being rejected by a queued older request failure"
        );
        assert!(
            w.circuit_breaker_can_execute(),
            "clearing the monitor-origin veto on newer contact must reset the circuit breaker"
        );

        // Same race when newer token progress lands in the same millisecond as a prior token.
        let w_tok = make("grpc://w-queued-req-token:8000");
        let rt_tok = w_tok.runtime_state().expect("runtime");
        let ts = now_ms().max(1);
        rt_tok.note_token_progress_at(ts);
        w_tok.record_circuit_breaker_outcome(false);
        on_contact_failed_with(&w_tok, "load poll", Duration::ZERO);
        let guard = rt_tok.liveness_lock();
        let captured = Arc::new(AtomicBool::new(false));
        let captured_bg = Arc::clone(&captured);
        let w_fail = Arc::clone(&w_tok);
        let fail_handle = thread::spawn(move || {
            on_transport_failure_with(&w_fail, "grpc request", None, || {
                captured_bg.store(true, Ordering::Release);
            });
        });
        while !captured.load(Ordering::Acquire) {
            thread::yield_now();
        }
        rt_tok.note_token_progress_at(ts);
        drop(guard);
        fail_handle.join().expect("queued failure vs token thread");
        {
            let _liveness = rt_tok.liveness_lock();
            clear_veto(&w_tok, Some(&rt_tok), false, "progress", true);
        }
        assert_eq!(w_tok.stall_reason(), None);
        assert!(w_tok.circuit_breaker_can_execute());

        // Healthy worker: a queued request failure superseded by contact must not install a veto.
        let w_ok = make("grpc://w-queued-req-healthy:8000");
        let rt_ok = w_ok.runtime_state().expect("runtime");
        let guard = rt_ok.liveness_lock();
        let captured = Arc::new(AtomicBool::new(false));
        let captured_bg = Arc::clone(&captured);
        let w_fail = Arc::clone(&w_ok);
        let fail_handle = thread::spawn(move || {
            on_transport_failure_with(&w_fail, "grpc request", None, || {
                captured_bg.store(true, Ordering::Release);
            });
        });
        while !captured.load(Ordering::Acquire) {
            thread::yield_now();
        }
        rt_ok.note_contact();
        drop(guard);
        fail_handle.join().expect("queued healthy failure thread");
        assert_eq!(
            w_ok.stall_reason(),
            None,
            "queued request failure superseded by newer contact must not veto a healthy worker"
        );

        // Converse: a fresh request failure after note_contact() must still reject the earlier
        // paused contact's clear.
        on_contact_failed_with(&w_ok, "load poll", Duration::ZERO);
        rt_ok.note_contact();
        on_transport_failure(&w_ok, "grpc request");
        {
            let _liveness = rt_ok.liveness_lock();
            clear_unreachable(&w_ok, Some(&rt_ok), "contact", true);
        }
        assert_eq!(
            w_ok.stall_reason(),
            Some(StallReason::Unreachable),
            "fresh request failure after note_contact must still block the earlier contact from clearing"
        );
    }

    #[test]
    fn single_contact_cannot_cancel_failures_across_its_generation_boundary() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Barrier,
        };

        use crate::identity::basic::{ConnectionMode, RuntimeType};

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-single-contact-two-failures:8000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let rt = w.runtime_state().expect("runtime");

        let rounds = 2_000;
        let start = Arc::new(Barrier::new(2));
        let done = Arc::new(Barrier::new(2));
        let start_bg = Arc::clone(&start);
        let done_bg = Arc::clone(&done);
        let rt_bg = Arc::clone(&rt);
        let contact_handle = thread::spawn(move || {
            for _ in 0..rounds {
                start_bg.wait();
                rt_bg.note_contact();
                done_bg.wait();
            }
        });

        for _ in 0..rounds {
            let liveness = rt.liveness_lock();
            let g0 = rt.contact_epoch();
            let _ = rt.note_request_transport_failure(now_ms(), g0, &liveness);
            assert!(rt.transport_failure_pending());
            start.wait();
            while rt.contact_epoch() == g0 {
                std::hint::spin_loop();
            }
            let g1 = rt.contact_epoch();
            assert!(
                !rt.transport_failure_pending(),
                "contact generation advance must clear the prior failure timestamp in one atomic transition"
            );
            let _ = rt.note_request_transport_failure(now_ms(), g1, &liveness);
            done.wait();
            clear_unreachable(&w, Some(&rt), "contact", true);
            assert_eq!(
                w.stall_reason(),
                Some(StallReason::Unreachable),
                "contact that advanced generation must not erase a newer failure's timestamp and clear its veto"
            );
            assert!(rt.transport_failure_pending());
            drop(liveness);
        }
        contact_handle.join().expect("contact thread");

        // End-to-end A (before contact) + contact + B (after contact) sequence.
        on_contact(&w);
        assert_eq!(w.stall_reason(), None);
        let guard = rt.liveness_lock();
        let captured = Arc::new(AtomicBool::new(false));
        let captured_bg = Arc::clone(&captured);
        let w_fail_a = Arc::clone(&w);
        let fail_a = thread::spawn(move || {
            on_transport_failure_with(&w_fail_a, "grpc request", None, || {
                captured_bg.store(true, Ordering::Release);
            });
        });
        while !captured.load(Ordering::Acquire) {
            thread::yield_now();
        }
        rt.note_contact();
        drop(guard);
        fail_a.join().expect("failure A thread");
        assert_eq!(w.stall_reason(), None);
        on_transport_failure(&w, "grpc request");
        {
            let _liveness = rt.liveness_lock();
            clear_unreachable(&w, Some(&rt), "contact", true);
        }
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
    }

    #[test]
    fn same_ms_token_progress_on_healthy_worker_blocks_queued_request_failure() {
        use std::sync::atomic::{AtomicBool, Ordering};

        use crate::identity::basic::{ConnectionMode, RuntimeType};

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-healthy-same-ms-token:8000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        let rt = w.runtime_state().expect("runtime");

        let ts = now_ms().max(1);
        rt.note_token_progress_at(ts);
        assert_eq!(w.stall_reason(), None);
        assert!(!rt.transport_failure_pending());

        let guard = rt.liveness_lock();
        let captured = Arc::new(AtomicBool::new(false));
        let captured_bg = Arc::clone(&captured);
        let w_fail = Arc::clone(&w);
        let fail_handle = thread::spawn(move || {
            on_transport_failure_with(&w_fail, "grpc request", None, || {
                captured_bg.store(true, Ordering::Release);
            });
        });
        while !captured.load(Ordering::Acquire) {
            thread::yield_now();
        }

        // Same-ms token on a healthy worker must bypass coalescing while a failure is queued.
        rt.note_token_progress_at(ts);
        drop(guard);
        fail_handle.join().expect("queued failure thread");

        assert_eq!(
            w.stall_reason(),
            None,
            "same-ms token progress on a healthy worker must advance generation and block a queued older request failure"
        );

        let epoch_after = rt.contact_epoch();
        rt.note_token_progress_at(ts);
        assert_eq!(
            rt.contact_epoch(),
            epoch_after,
            "same-ms token coalescing must resume once no request failure is queued"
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

    #[test]
    fn sweep_promote_monitor_failure_aborts_when_contact_clears_pending_mid_cas() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            mpsc as std_mpsc,
        };

        use crate::runtime::tests::PROMOTE_MONITOR_HOOK;

        let stall = Duration::from_millis(10);
        let elapsed = Duration::from_millis(now_ms());
        thread::sleep((stall + Duration::from_millis(10)).saturating_sub(elapsed));

        for trigger_call in [1usize, 2] {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://w-promote-cas-race:8000")
                    .health_config(no_health_check())
                    .build(),
            );
            let rt = w.runtime_state().unwrap();
            rt.note_transport_failure();
            rt.set_last_contact_for_test(1);
            assert_eq!(w.stall_reason(), None);

            let w_contact = Arc::clone(&w);
            let fired = Arc::new(AtomicBool::new(false));
            let fired_hook = Arc::clone(&fired);
            let mut calls = 0usize;
            PROMOTE_MONITOR_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    calls += 1;
                    if calls == trigger_call {
                        fired_hook.store(true, Ordering::Release);
                        let (done_tx, done_rx) = std_mpsc::channel();
                        let w_bg = Arc::clone(&w_contact);
                        let handle = thread::spawn(move || {
                            on_contact(&w_bg);
                            done_tx.send(()).unwrap();
                        });
                        done_rx
                            .recv_timeout(Duration::from_secs(2))
                            .expect("on_contact must return without blocking when no veto exists");
                        handle.join().unwrap();
                    }
                }));
            });

            sweep_with(&w, stall, DEFAULT_WEDGE, DEFAULT_STALE);
            PROMOTE_MONITOR_HOOK.with(|slot| *slot.borrow_mut() = None);

            assert!(
                fired.load(Ordering::Acquire),
                "call {trigger_call}: promote_monitor_failure hook must fire"
            );
            assert_eq!(
                w.stall_reason(),
                None,
                "call {trigger_call}: sweep must not install Unreachable after on_contact cleared TRANSPORT_FAILED_BIT"
            );
            assert!(!rt.transport_failure_pending());
            assert!(!w.routing_state().stalled);
        }
    }

    #[test]
    fn monitor_failure_while_contact_fresh_prevents_request_cooldown_expiry() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w-fresh-mon-cooldown:8000")
                .health_config(no_health_check())
                .build(),
        );
        let rt = w.runtime_state().unwrap();

        on_contact(&w);
        on_transport_failure(&w, "http request");
        rt.note_engine_stall(true);
        on_contact_failed(&w, "load poll");
        assert!(rt.transport_failure_pending());

        thread::sleep(DEFAULT_STALL + Duration::from_millis(50));
        assert!(
            w.routing_state().stalled,
            "monitor failure while contact is fresh must drop REQUEST_ONLY_BIT so request cooldown cannot expire Unreachable"
        );
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert!(
            !rt.engine_stalled(),
            "accepted monitor failure on existing Unreachable must clear ENGINE_STALLED_BIT"
        );
    }

    #[test]
    fn request_failure_while_unreachable_refreshes_trial_release_clock() {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w-trial-refresh-req:8000")
                .health_config(no_health_check())
                .build(),
        );
        let rt = w.runtime_state().unwrap();
        let trial = Duration::from_millis(80);
        let stall = Duration::from_millis(10);

        on_contact_failed_with(&w, "primary transport", Duration::ZERO);
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
        assert_eq!(rt.request_failure_ms_for_test(), 0);

        thread::sleep(Duration::from_millis(60));
        on_transport_failure(&w, "http request");
        let failure_ms = rt.request_failure_ms_for_test();
        assert!(
            failure_ms > 0,
            "request failure must pack its failure timestamp"
        );

        thread::sleep(Duration::from_millis(30));
        sweep_trial(&w, (stall, DEFAULT_WEDGE, DEFAULT_STALE), trial);
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "newer request failure while already Unreachable must refresh the trial release clock"
        );
        assert_eq!(
            rt.request_failure_ms_for_test(),
            failure_ms,
            "trial release must not erase a fresh request failure timestamp"
        );

        thread::sleep(Duration::from_millis(65));
        sweep_trial(&w, (stall, DEFAULT_WEDGE, DEFAULT_STALE), trial);
        assert_eq!(
            w.stall_reason(),
            None,
            "trial release must still fire once the refreshed trial window elapses"
        );
        assert_eq!(rt.request_failure_ms_for_test(), 0);
    }

    #[test]
    fn one_contact_paused_between_epoch_updates_cannot_cancel_two_request_failures() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            mpsc as std_mpsc,
        };

        use crate::runtime::tests::CONTACT_BEFORE_LIVENESS_CLEAR_HOOK;

        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-one-contact-two-req:8000")
                .health_config(no_health_check())
                .build(),
        );
        let rt = w.runtime_state().unwrap();

        // Part 1: pausing ordinary contact between contact_state and liveness_word epoch updates
        // must not cancel queued failure A early and then erase subsequent failure B's veto.
        let guard = rt.liveness_lock();
        let captured = Arc::new(AtomicBool::new(false));
        let captured_bg = Arc::clone(&captured);
        let w_fail_a = Arc::clone(&w);
        let fail_a = thread::spawn(move || {
            on_transport_failure_with(&w_fail_a, "grpc request", None, || {
                captured_bg.store(true, Ordering::Release);
            });
        });
        while !captured.load(Ordering::Acquire) {
            thread::yield_now();
        }

        let (paused_tx, paused_rx) = std_mpsc::channel();
        let (resume_tx, resume_rx) = std_mpsc::channel();
        let w_contact = Arc::clone(&w);
        let contact_handle = thread::spawn(move || {
            CONTACT_BEFORE_LIVENESS_CLEAR_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    paused_tx.send(()).unwrap();
                    resume_rx.recv().unwrap();
                }));
            });
            on_contact(&w_contact);
        });
        paused_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("contact thread must pause before liveness_word clear");

        drop(guard);
        fail_a.join().expect("failure A thread");

        let a_cancelled = w.stall_reason().is_none();
        if a_cancelled {
            on_transport_failure(&w, "grpc request");
            assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
            let b_ms = rt.request_failure_ms_for_test();
            assert!(b_ms > 0);
            resume_tx.send(()).unwrap();
            contact_handle.join().expect("contact thread");
            assert_eq!(
                w.stall_reason(),
                Some(StallReason::Unreachable),
                "one contact must not cancel queued failure A and also erase subsequent failure B's veto"
            );
            assert_eq!(
                rt.request_failure_ms_for_test(),
                b_ms,
                "one contact must not erase subsequent failure B's packed timestamp after cancelling A"
            );
        } else {
            assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));
            assert!(rt.request_failure_ms_for_test() > 0);
            resume_tx.send(()).unwrap();
            contact_handle.join().expect("contact thread");
            assert_eq!(
                w.stall_reason(),
                None,
                "contact must still clear failure A once it crosses the liveness_word boundary"
            );
            assert_eq!(rt.request_failure_ms_for_test(), 0);
        }

        // Part 2: once contact crosses the single liveness_word CAS boundary, queued failure A is
        // cancelled and a subsequent failure B keeps both its timestamp and its Unreachable veto.
        on_transport_failure(&w, "grpc request");
        assert_eq!(w.stall_reason(), Some(StallReason::Unreachable));

        let guard2 = rt.liveness_lock();
        let captured2 = Arc::new(AtomicBool::new(false));
        let captured2_bg = Arc::clone(&captured2);
        let w_fail_a2 = Arc::clone(&w);
        let fail_a2 = thread::spawn(move || {
            on_transport_failure_with(&w_fail_a2, "grpc request", None, || {
                captured2_bg.store(true, Ordering::Release);
            });
        });
        while !captured2.load(Ordering::Acquire) {
            thread::yield_now();
        }

        let (paused2_tx, paused2_rx) = std_mpsc::channel();
        let (resume2_tx, resume2_rx) = std_mpsc::channel();
        let w_contact2 = Arc::clone(&w);
        let contact_handle2 = thread::spawn(move || {
            let paused2_tx = std::cell::RefCell::new(Some(paused2_tx));
            let resume2_rx = std::cell::RefCell::new(Some(resume2_rx));
            LIVENESS_HOOK.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move |point| {
                    if point == LivenessHook::ContactBeforeLivenessLock {
                        if let Some(tx) = paused2_tx.borrow_mut().take() {
                            tx.send(()).unwrap();
                        }
                        if let Some(rx) = resume2_rx.borrow_mut().take() {
                            rx.recv().unwrap();
                        }
                    }
                }));
            });
            on_contact(&w_contact2);
            LIVENESS_HOOK.with(|slot| *slot.borrow_mut() = None);
        });
        paused2_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("contact thread must pause after liveness_word CAS");

        drop(guard2);
        fail_a2.join().expect("failure A2 thread");
        assert_eq!(
            rt.request_failure_ms_for_test(),
            0,
            "queued failure A2 must be cancelled after contact crosses liveness_word CAS"
        );

        on_transport_failure(&w, "grpc request");
        let b2_ms = rt.request_failure_ms_for_test();
        assert!(b2_ms > 0);
        resume2_tx.send(()).unwrap();
        contact_handle2.join().expect("contact2 thread");
        assert_eq!(
            w.stall_reason(),
            Some(StallReason::Unreachable),
            "contact completing after failure B2 must not clear B2's Unreachable veto"
        );
        assert_eq!(
            rt.request_failure_ms_for_test(),
            b2_ms,
            "contact completing after failure B2 must preserve B2's packed timestamp"
        );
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
    fn passing_probe_does_not_clear_or_erase_wedged_on_runtimeless_worker_without_generation() {
        use std::{any::Any, sync::atomic::AtomicBool};

        use async_trait::async_trait;

        use crate::{
            connection::engine::EngineConnection,
            health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
            identity::{
                basic::{ConnectionMode, Worker},
                error::WorkerResult,
                metadata::WorkerMetadata,
            },
            worker::{WorkerStatus, WorkerType},
        };

        struct RuntimelessNoGenWorker {
            inner: Arc<BasicWorker>,
            stall: parking_lot::Mutex<Option<StallReason>>,
            install_wedged_on_read: AtomicBool,
        }

        impl std::fmt::Debug for RuntimelessNoGenWorker {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct("RuntimelessNoGenWorker").finish()
            }
        }

        #[async_trait]
        impl Worker for RuntimelessNoGenWorker {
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
            fn stall_reason(&self) -> Option<StallReason> {
                let mut slot = self.stall.lock();
                let seen = *slot;
                if seen == Some(StallReason::Unreachable)
                    && self.install_wedged_on_read.swap(false, Ordering::AcqRel)
                {
                    *slot = Some(StallReason::Wedged);
                }
                seen
            }
            fn set_stall(&self, reason: Option<StallReason>) -> bool {
                let mut slot = self.stall.lock();
                if *slot == reason {
                    return false;
                }
                *slot = reason;
                true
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
                Ok(())
            }
            async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
                Ok(None)
            }
        }

        let inner = Arc::new(
            BasicWorkerBuilder::new("http://runtimeless-no-gen:8000")
                .health_config(no_health_check())
                .build(),
        );
        inner.set_status(WorkerStatus::Ready);
        let double = Arc::new(RuntimelessNoGenWorker {
            inner,
            stall: parking_lot::Mutex::new(None),
            install_wedged_on_read: AtomicBool::new(false),
        });
        let worker: Arc<dyn Worker> = Arc::clone(&double) as Arc<dyn Worker>;
        assert!(worker.runtime_state().is_none());
        assert!(worker.transport_failure_generation().is_none());
        assert!(contact_failure_seq(&worker).is_none());

        // Interleaving: concurrent contact + silent load report installs Wedged after stall_reason() read.
        on_transport_failure(&worker, "test");
        assert_eq!(worker.stall_reason(), Some(StallReason::Unreachable));
        double.install_wedged_on_read.store(true, Ordering::Release);
        on_probe_passed(&worker);
        assert!(
            double.stall.lock().is_some(),
            "generation-less passing probe must not erase a concurrent Wedged veto or clear Unreachable without generation"
        );

        // Strict gating: without transport_failure_generation, passing probe leaves Unreachable and Wedged intact.
        double
            .install_wedged_on_read
            .store(false, Ordering::Release);
        assert!(
            worker.set_stall(Some(StallReason::Unreachable))
                || *double.stall.lock() == Some(StallReason::Unreachable)
        );
        on_probe_passed(&worker);
        assert_eq!(
            worker.stall_reason(),
            Some(StallReason::Unreachable),
            "runtime-less Worker keeping default transport_failure_generation() stays strictly gated on probe clear"
        );
        assert!(worker.set_stall(Some(StallReason::Wedged)));
        on_probe_passed(&worker);
        assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));
    }
}
