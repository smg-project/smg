//! Admission control for disaggregated (PD) dispatch, bounded by the decode
//! engine's running window.
//!
//! SGLang-lineage engines start a bootstrap deadline on the prefill side the
//! moment a request lands, and it clears only once the decode scheduler has
//! *admitted* that request and answered with its KV manifest. Decode admission
//! is bounded by the engine's running window (`--max-num-seqs` /
//! `--max-running-requests`), so a burst wider than that window leaves the
//! prefill deadline racing a queue the gateway itself created: prefill times
//! out rooms the decode has not reached yet, and the decode then pre-allocates
//! those same rooms and waits out its own transfer deadline for a peer that is
//! already gone.
//!
//! The gate below is the gateway's half of the fix — never post more rooms to
//! a pair than its decode can take. A plan that fits the window waits here
//! for enough rooms to free up. If that wait expires, it gets the same 503
//! selection returns when every worker is vetoed.
//!
//! Admission is a *claim*, not a look: it reserves its rooms on the worker
//! atomically ([`Worker::try_admit_pd`]) and hands back a guard that releases
//! them. Reading the in-flight count and then sending would let two dispatches
//! both take the last free room, which is the burst this exists to stop.
//!
//! The wait is first come, first served. A dispatch takes a place in the
//! decode worker's queue the moment it arrives ([`Worker::pd_enqueue`]) and
//! claims only while no older place needs as few rooms as it does, so a room
//! that frees goes to the request that has waited longest for one — not to
//! whichever attempt happens to run first, which under a steady arrival rate
//! is a newcomer's first try, made before any sleeping waiter wakes; a waiter
//! that lost that race once kept losing it until the budget shed it. A
//! request that needs more rooms than the ones behind it (a fan-out, a
//! batch) does not hold them back while its rooms free one at a time: they
//! pass it, and it claims when its rooms are free together, as before. The
//! place is given back on every way out of the wait: a claim, the shed, a
//! dispatch dropped mid-wait. The worker wakes the waits that may claim when
//! rooms are released or a place ahead of them leaves, so the right one
//! claims the moment it can; the queue and its notifiers live on the worker
//! with its rooms, not in a registry of their own, and a request that finds
//! nobody waiting still claims at once.
//!
//! With `--disable-pd-admission` the decode engine owns admission.
//! Nothing here runs when the engine does not report a window: admission is
//! not the gateway's to decide then, and dispatch behaves exactly as it did
//! before this module existed. That is said once, loudly, when such a decode
//! worker registers (`announce_decode_window`), and the window itself is
//! published per worker, so a gate that is off is a value an operator can
//! read rather than an absence of series.

use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Weak,
    },
    time::Duration,
};

use axum::response::Response;
use smg_worker::{
    identity::basic::{Worker, WorkerType},
    runtime::WorkerRuntime,
};
use tokio::{
    sync::{watch, Notify},
    task::AbortHandle,
    time::Instant,
};
use tracing::{debug, warn};

use crate::{observability::metrics::Metrics, routers::common::overload};

/// Default seconds a PD dispatch may wait for decode rooms. Well under the
/// engines' bootstrap deadline (120 s on one engine), so a request that does
/// wait still dispatches with the whole deadline ahead of it.
pub const DEFAULT_PD_ADMISSION_WAIT_SECS: u64 = 30;

/// How often the wait retries its claim when nothing wakes it.
///
/// The worker wakes the waits that may claim whenever rooms are released or
/// a place ahead of them leaves ([`Worker::pd_wake`]), so the right waiter
/// normally claims the moment it can and a freed room does not idle for a
/// retry interval under a full window. The retry stays as the backstop — a
/// worker without notifiers, and the deadline check: 50 ms is far finer than
/// both the engine step that actually frees a room and the wait deadline
/// below, and the sleep is asynchronous — a waiting request occupies no
/// thread. The notifiers live on the worker with its rooms; there is no
/// registry of them outside it, with the eviction problem that would bring.
const CLAIM_RETRY_INTERVAL: Duration = Duration::from_millis(50);

/// Seconds a PD dispatch waits for decode rooms before shedding.
///
/// Process-wide for the same reason as the overload shed's `Retry-After`: the
/// gate is a free function on a dispatch path every router reaches, and the
/// value is one operator knob rather than a per-request input. Latched once at
/// startup from `--pd-admission-wait-secs`.
static PD_ADMISSION_WAIT_SECS: AtomicU64 = AtomicU64::new(DEFAULT_PD_ADMISSION_WAIT_SECS);
static PD_ADMISSION_DISABLED: AtomicBool = AtomicBool::new(false);

pub(crate) fn configure(wait_secs: u64, disabled: bool) {
    set_pd_admission_wait_secs(wait_secs);
    PD_ADMISSION_DISABLED.store(disabled, Ordering::Relaxed);
}

pub(crate) fn admission_window(worker: &dyn Worker) -> Option<u16> {
    if PD_ADMISSION_DISABLED.load(Ordering::Relaxed)
        || !worker.connection_mode().uses_grpc_pipeline()
    {
        None
    } else {
        worker.pd_admission_window()
    }
}

fn window_now(worker: &dyn Worker, last: usize) -> usize {
    admission_window(worker).map_or(last, usize::from)
}

/// Latch the admission wait. Called once at startup from the router config.
pub fn set_pd_admission_wait_secs(secs: u64) {
    PD_ADMISSION_WAIT_SECS.store(secs, Ordering::Relaxed);
}

fn admission_wait() -> Duration {
    Duration::from_secs(PD_ADMISSION_WAIT_SECS.load(Ordering::Relaxed))
}

/// A claim on `rooms` slots in the decode engine's running window.
///
/// Rides in the dispatch's `LoadGuards`, so the rooms are released on every
/// path the dispatch can end on: an error before the sides go out, a failed
/// side, a client disconnect mid-stream, a retry that re-selects, or normal
/// completion.
pub(crate) struct PdAdmissionGuard {
    worker: Arc<dyn Worker>,
    rooms: usize,
}

impl Drop for PdAdmissionGuard {
    fn drop(&mut self) {
        self.worker.release_pd(self.rooms);
    }
}

impl std::fmt::Debug for PdAdmissionGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PdAdmissionGuard")
            .field("worker", &self.worker.url())
            .field("rooms", &self.rooms)
            .finish()
    }
}

/// A place in the decode worker's admission queue ([`Worker::pd_enqueue`]),
/// taken when the dispatch arrives and given back however its wait ends: a
/// claim, the shed at the deadline, or the dispatch dropped mid-wait (its
/// client gone). A place may claim only while no older one needs as few
/// rooms, which is what makes the wait first come, first served; giving the
/// place back promptly is what lets the next one through.
struct Place<'a> {
    worker: &'a dyn Worker,
    place: u64,
}

impl<'a> Place<'a> {
    fn take(worker: &'a dyn Worker, rooms: usize) -> Self {
        Self {
            worker,
            place: worker.pd_enqueue(rooms),
        }
    }

    /// Whether no older place still waiting needs as few rooms as this one:
    /// the gate lets it claim only then.
    fn may_claim(&self) -> bool {
        self.worker.pd_may_claim(self.place)
    }

    /// The notifier the worker fires when this place is worth a new try.
    fn wake(&self) -> Option<Arc<Notify>> {
        self.worker.pd_wake(self.place)
    }

    /// One try for `rooms`, under the window `read` gives, and the reading
    /// that decided it. A record may narrow the window meanwhile, so a claim
    /// holds only if the window read after it is no narrower. A narrower
    /// reading gives the claim back and decides the try again.
    fn claim(&self, rooms: usize, mut read: impl FnMut() -> usize) -> (Try, usize) {
        let mut window = read();
        loop {
            if rooms > window {
                return (Try::Wider, window);
            }
            if !(self.may_claim() && self.worker.try_admit_pd(rooms, window)) {
                return (Try::Full, window);
            }
            let after = read();
            if after >= window {
                return (Try::Claimed, window);
            }
            self.worker.release_pd(rooms);
            window = after;
        }
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.worker.pd_dequeue(self.place);
    }
}

/// What one try inside the wait came to.
#[derive(Debug, PartialEq, Eq)]
enum Try {
    Claimed,
    /// The window is full, or an older place is in line for the rooms.
    Full,
    /// The plan is wider than the window: no release makes it fit.
    Wider,
}

/// How a claim was obtained, or why none was.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Claim {
    /// The rooms were free on the first try.
    Immediate,
    /// The rooms freed during the wait.
    Waited,
    /// The wait deadline passed with the window still full.
    Refused,
    /// The plan is wider than the window, on arrival or at a try.
    Wider,
}

/// Retry `try_claim` until it claims, finds the plan wider than the window,
/// or `wait` elapses: again as soon as `wake` fires, and at least every
/// [`CLAIM_RETRY_INTERVAL`].
///
/// The claim itself is what makes admission safe under concurrency, so this
/// never reads a count: every attempt is the same all-or-nothing reservation,
/// and the first one to succeed owns the rooms.
async fn claim_within(
    wait: Duration,
    wake: Option<&Notify>,
    mut try_claim: impl FnMut() -> Try,
) -> Claim {
    let deadline = Instant::now() + wait;
    let mut first = true;
    loop {
        // Registered before the try, so a room released between this try and
        // the wait below still wakes it.
        let woken = wake.map(Notify::notified);
        match try_claim() {
            Try::Claimed if first => return Claim::Immediate,
            Try::Claimed => return Claim::Waited,
            Try::Wider => return Claim::Wider,
            Try::Full => {}
        }
        first = false;
        let now = Instant::now();
        if now >= deadline {
            return Claim::Refused;
        }
        let retry = tokio::time::sleep(CLAIM_RETRY_INTERVAL.min(deadline - now));
        match woken {
            Some(woken) => tokio::select! {
                () = woken => {}
                () = retry => {}
            },
            None => retry.await,
        }
    }
}

/// Claim `rooms` on the selected decode's window, waiting up to the admission
/// wait. `Ok(Some(guard))` holds the claim until it drops; `Ok(None)` leaves
/// admission to the engine. A plan wider than the window is a 400 when
/// `never_fits` names the widest window the request could ever reach and the
/// rooms it needs there, else a shed, as is a wait that runs out.
pub(crate) async fn admit_decode(
    decode: &Arc<dyn Worker>,
    never_fits: impl FnOnce() -> Option<(usize, usize)>,
    model_id: &str,
    rooms: usize,
) -> Result<Option<PdAdmissionGuard>, Response> {
    // `None` (unreported, or a nonsense zero) leaves admission to the engine.
    let Some(mut window) = admission_window(decode.as_ref()).map(usize::from) else {
        return Ok(None);
    };
    // Even a plan with no counted sub-requests posts one room.
    let rooms = rooms.max(1);

    let wait = admission_wait();
    // Refused before it takes a place, whose rooms placement counts as waiting.
    let claim = if rooms > window {
        Claim::Wider
    } else {
        // The place is taken before the first try, so a request that arrives
        // while others of its size (or narrower) wait joins behind them even
        // when a room happens to be free, and one that finds nobody it must
        // yield to claims without a wait, as before. The guard gives the
        // place back on every way out of the wait, the dispatch dropped
        // mid-wait included.
        let place = Place::take(decode.as_ref(), rooms);
        let wake = place.wake();
        // The reading that decided the last try names the answer.
        claim_within(wait, wake.as_deref(), || {
            let (tried, read) = place.claim(rooms, || window_now(decode.as_ref(), window));
            window = read;
            tried
        })
        .await
    };
    match claim {
        Claim::Immediate => Ok(Some(PdAdmissionGuard {
            worker: Arc::clone(decode),
            rooms,
        })),
        Claim::Waited => {
            Metrics::record_pd_admission_wait();
            debug!(
                worker = decode.redacted_url(),
                model_id, window, rooms, "PD admission waited for decode rooms"
            );
            Ok(Some(PdAdmissionGuard {
                worker: Arc::clone(decode),
                rooms,
            }))
        }
        Claim::Refused => {
            debug!(
                worker = decode.redacted_url(),
                model_id,
                window,
                rooms,
                admitted = decode.pd_admitted(),
                waited_secs = wait.as_secs(),
                "PD admission shed: no decode rooms freed"
            );
            Err(overload::shed_pd_admission(
                decode.redacted_url(),
                model_id,
                window,
                rooms,
            ))
        }
        Claim::Wider => {
            let limit = never_fits();
            debug!(
                worker = decode.redacted_url(),
                model_id,
                window,
                ?limit,
                rooms,
                "PD plan exceeds the selected decode window"
            );
            Err(match limit {
                Some((needed, widest)) => {
                    overload::refuse_wider_than_decode_window(model_id, widest, needed)
                }
                None => overload::shed_pd_admission(decode.redacted_url(), model_id, window, rooms),
            })
        }
    }
}

/// What one try at a decode's gate came to ([`try_admit_decode`]).
pub(crate) enum Tried {
    /// The engine reports no window: the gate abstains, as [`admit_decode`]
    /// does, and the dispatch holds no claim there.
    NoWindow,
    /// The rooms are claimed.
    Claimed(PdAdmissionGuard),
    /// The window is full, or an older place is in line for the rooms.
    /// Nothing is held.
    Full,
}

/// One try at `decode`'s gate for `rooms`, with no wait: for a dispatch
/// that holds its claim at another decode's gate and would move to this
/// one. The try runs under the gate's own order. It takes a place, claims
/// while no older place needs as few rooms and the rooms are free, and gives
/// the place back whatever it came to. So a move passes no request that
/// waits at `decode`, and a try that fails holds nothing.
pub(crate) fn try_admit_decode(decode: &Arc<dyn Worker>, rooms: usize) -> Tried {
    let Some(window) = admission_window(decode.as_ref()).map(usize::from) else {
        return Tried::NoWindow;
    };
    let rooms = rooms.max(1);
    let place = Place::take(decode.as_ref(), rooms);
    let (tried, _) = place.claim(rooms, || window_now(decode.as_ref(), window));
    drop(place);
    if matches!(tried, Try::Claimed) {
        Tried::Claimed(PdAdmissionGuard {
            worker: Arc::clone(decode),
            rooms,
        })
    } else {
        Tried::Full
    }
}

/// Whether `decode`'s gate would seat one more room now: its running window
/// has a room that none of the places already waiting at the gate is in line
/// for. A worker that reports no window always would, as the gate abstains
/// there. Two atomic reads, so a selection can ask it of every partner of a
/// pick.
///
/// A wider place ahead (a batched plan) counts every room it needs, though
/// the gate itself lets a narrower newcomer pass it: the answer is "no" more
/// often than the gate waits, never "yes" where it would.
pub(crate) fn has_free_room(decode: &dyn Worker) -> bool {
    admission_window(decode)
        .is_none_or(|window| decode.pd_admitted() + decode.pd_waiting_rooms() < usize::from(window))
}

enum PublishedWindow {
    Active(u16),
    Off,
    Superseded,
}

/// Announce a decode worker's admission bound as it registers.
///
/// `admit_decode` abstains for a worker that reports no window, which used to
/// be invisible: the admission families only appear once the gate acts, so an
/// operator who turned on PD in front of such engines saw no series and
/// believed the bound existed (the vLLM servicer reported no window at all
/// until it advertised `max_num_seqs`). Say it once where the worker joins,
/// and publish the window (`smg_pd_admission_window`, 0 for none) so "off" is
/// a number on the scrape. Workers of any other type are not the gate's.
pub(crate) fn announce_decode_window(worker: &dyn Worker) {
    announce_decode_window_with(worker, false);
}

/// Announce a controller-followed decode worker's admission bound. Remote
/// gateways poll no engine loads, so a windowless decode worker warns with
/// controller-row remediation instead of standalone load-monitoring advice.
pub(crate) fn announce_followed_decode_window(worker: &dyn Worker) {
    announce_decode_window_with(worker, true);
}

fn announce_decode_window_with(worker: &dyn Worker, follows_controller: bool) {
    if !matches!(worker.worker_type(), WorkerType::Decode) {
        return;
    }
    match publish_decode_window(worker) {
        PublishedWindow::Active(window) => debug!(
            worker = worker.redacted_url(),
            window, "PD admission bounds dispatch to this decode worker by its running window"
        ),
        PublishedWindow::Superseded => {}
        PublishedWindow::Off
            if PD_ADMISSION_DISABLED.load(Ordering::Relaxed)
                || !worker.connection_mode().uses_grpc_pipeline() => {}
        PublishedWindow::Off if follows_controller => warn!(
            worker = worker.redacted_url(),
            "PD admission is off for this decode worker (it has no `max_running` or \
             `max_num_seqs`/`max_running_requests` label on its controller row, and a gateway \
             following a controller polls no engine loads): until the controller row carries a \
             running window, a burst wider than its scheduler runs at once queues at the engine, \
             not at the gateway"
        ),
        PublishedWindow::Off => warn!(
            worker = worker.redacted_url(),
            "PD admission is off for this decode worker until a load record states its running \
             window (it has no `max_num_seqs` or `max_running_requests` label; under \
             `--disable-load-monitoring` a record comes only if a policy, `--engine-metrics` or \
             overload protection asks for loads): until then a burst wider than its scheduler \
             runs at once queues at the engine, not at the gateway"
        ),
    }
}

/// Publish the window of a decode worker that an update rebuilt, as
/// `announce_decode_window` did for the object it replaced, which the gate
/// no longer reads; the announcement is not made again. When a same-URL
/// rebuild changes the worker away from a decode role, remove the stale gauge.
pub(crate) fn follow_rebuilt_decode_window(worker: &dyn Worker) {
    if matches!(worker.worker_type(), WorkerType::Decode) {
        let _ = publish_decode_window(worker);
    } else {
        clear_decode_window(worker);
    }
}

/// Drop `smg_pd_admission_window` for a worker whose URL remains registered in
/// a non-decode role, fenced by its runtime ownership generation.
pub(crate) fn clear_decode_window(worker: &dyn Worker) {
    match worker.pd_window_fence() {
        Some((runtime, generation)) => {
            let _ = runtime.publish_pd_window(generation, || {
                Metrics::remove_pd_admission_window(worker.url());
                ((), None)
            });
        }
        None => Metrics::remove_pd_admission_window(worker.url()),
    }
}

/// Publish the window the gate reads for `worker`, and each move a load
/// record makes to it while `worker` lives and remains the incumbent at its URL.
fn publish_decode_window(worker: &dyn Worker) -> PublishedWindow {
    let active = !PD_ADMISSION_DISABLED.load(Ordering::Relaxed)
        && worker.connection_mode().uses_grpc_pipeline();
    let write = |fence: Option<(Weak<WorkerRuntime>, u64)>| {
        // Subscribed before the read, so a move made after it is still published.
        let moves = active.then(|| worker.running_window_moves()).flatten();
        let window = active.then(|| worker.pd_admission_window()).flatten();
        Metrics::set_pd_admission_window(worker.url(), window);
        let task = moves.map(|moves| publish_window_moves(worker.url(), moves, fence));
        let outcome = match window {
            Some(window) => PublishedWindow::Active(window),
            None => PublishedWindow::Off,
        };
        (outcome, task)
    };
    match worker.pd_window_fence() {
        Some((runtime, generation)) => runtime
            .publish_pd_window(generation, || {
                write(Some((Arc::downgrade(&runtime), generation)))
            })
            .unwrap_or(PublishedWindow::Superseded),
        None => write(None).0,
    }
}

/// Publish each window a load record moves the worker at `url` to, as the
/// gate reads it, until the worker is replaced, removed, or dropped.
fn publish_window_moves(
    url: &str,
    mut moves: watch::Receiver<u16>,
    fence: Option<(Weak<WorkerRuntime>, u64)>,
) -> AbortHandle {
    let url = url.to_owned();
    #[expect(
        clippy::disallowed_methods,
        reason = "aborted on replacement or removal, and ends when the worker drops"
    )]
    tokio::spawn(async move {
        while moves.changed().await.is_ok() {
            let window = *moves.borrow_and_update();
            match &fence {
                Some((runtime, generation)) => {
                    let Some(runtime) = runtime.upgrade() else {
                        break;
                    };
                    if !runtime.publish_pd_window_move(*generation, || {
                        Metrics::set_pd_admission_window(&url, Some(window));
                    }) {
                        break;
                    }
                }
                None => Metrics::set_pd_admission_window(&url, Some(window)),
            }
        }
    })
    .abort_handle()
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/pd_admission/tests.rs"]
mod tests;
