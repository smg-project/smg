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
//! A decode that reports no window has no bound here: its dispatches never
//! wait or shed, but their rooms are still claimed, so a window published
//! later counts the dispatches already out. That such a decode has no bound
//! is said once, loudly, when it registers (`announce_decode_window`), and
//! the window itself is published per worker (zero for none), so a missing
//! bound is a value an operator can read rather than an absence of series.

use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::response::Response;
use smg_worker::identity::basic::{RunningWindow, Worker, WorkerType};
use tokio::{sync::Notify, time::Instant};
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
    if PD_ADMISSION_DISABLED.load(Ordering::Relaxed) {
        None
    } else {
        worker.running_window().slots()
    }
}

/// The window a refusal may rest on: only a confirmed one. A count that a
/// later rank can still correct may grow, so a plan wider than it waits for
/// the count to settle (a shed with a retry hint), never a 400.
/// One read gives both the state and the count.
pub(crate) fn confirmed_admission_window(worker: &dyn Worker) -> Option<u16> {
    if PD_ADMISSION_DISABLED.load(Ordering::Relaxed) {
        return None;
    }
    match worker.running_window() {
        window @ RunningWindow::Reported(_) => window.slots(),
        RunningWindow::Provisional(_) | RunningWindow::Unreported => None,
    }
}

/// The window a follower's refusal may rest on: the registration label of
/// the worker the routing snapshot holds, never the shared live window. A
/// told count may still grow, and the live window is shared with any
/// replacement registered under the same address, so it can already carry
/// that replacement's count. A live window that differs from the label is
/// such a replacement in flight, whose count may be wider: `None` then, so
/// the plan sheds with a retry hint. `None` too without a label or when
/// admission is off.
pub(crate) fn labelled_admission_window(worker: &dyn Worker) -> Option<u16> {
    if PD_ADMISSION_DISABLED.load(Ordering::Relaxed) {
        return None;
    }
    let label = RunningWindow::from(worker.metadata().running_window).slots()?;
    (worker.running_window().slots() == Some(label)).then_some(label)
}

/// The rooms a dispatch may hold: the window, or no bound where none is
/// stated. Rooms count either way, so a window that arrives later sees the
/// dispatches already out. `None` when admission is off.
fn admission_limit(worker: &dyn Worker) -> Option<usize> {
    (!PD_ADMISSION_DISABLED.load(Ordering::Relaxed)).then(|| {
        worker
            .running_window()
            .slots()
            .map_or(usize::MAX, usize::from)
    })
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
    /// the gate lets it claim only then. Without a bound there is no line.
    fn may_claim(&self, limit: usize) -> bool {
        limit == usize::MAX || self.worker.pd_may_claim(self.place)
    }

    /// The notifier the worker fires when this place is worth a new try.
    fn wake(&self) -> Option<Arc<Notify>> {
        self.worker.pd_wake(self.place)
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.worker.pd_dequeue(self.place);
    }
}

/// How a claim was obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Claim {
    /// The rooms were free on the first try.
    Immediate,
    /// The rooms freed during the wait.
    Waited,
    /// The wait deadline passed with the window still full.
    Refused,
}

/// Retry on a wake or every `CLAIM_RETRY_INTERVAL` until the deadline.
/// A try finishes when it claims the rooms or the window changes enough
/// to let the caller pass or reject the batch without a claim.
async fn claim_within(
    wait: Duration,
    wake: Option<&Notify>,
    mut try_claim: impl FnMut() -> bool,
) -> Claim {
    let deadline = Instant::now() + wait;
    let mut first = true;
    loop {
        // Registered before the try, so a room released between this try and
        // the wait below still wakes it.
        let woken = wake.map(Notify::notified);
        if try_claim() {
            return if first {
                Claim::Immediate
            } else {
                Claim::Waited
            };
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
    let Some(window) = admission_limit(decode.as_ref()) else {
        return Ok(None);
    };
    // Even a plan with no counted sub-requests posts one room.
    let rooms = rooms.max(1);

    if rooms > window {
        let limit = never_fits();
        debug!(
            worker = decode.redacted_url(),
            model_id,
            window,
            ?limit,
            rooms,
            "PD plan exceeds the selected decode window"
        );
        return Err(match limit {
            Some((needed, widest)) => {
                overload::refuse_wider_than_decode_window(model_id, widest, needed)
            }
            None => overload::shed_pd_admission(decode.redacted_url(), model_id, window, rooms),
        });
    }

    let wait = admission_wait();
    // The place is taken before the first try, so a request that arrives
    // while others of its size (or narrower) wait joins behind them even
    // when a room happens to be free, and one that finds nobody it must
    // yield to claims without a wait, as before. The guard gives the place
    // back on every way out of the wait, the dispatch dropped mid-wait
    // included.
    let place = Place::take(decode.as_ref(), rooms);
    let wake = place.wake();
    let mut current = Some(window);
    let claim = claim_within(wait, wake.as_deref(), || {
        current = admission_limit(decode.as_ref());
        current.is_none_or(|limit| {
            rooms > limit || (place.may_claim(limit) && decode.try_admit_pd(rooms, limit))
        })
    })
    .await;
    drop(place);
    let Some(window) = current else {
        return Ok(None);
    };
    // The window shrank below the batch during the wait: it may grow
    // back, so this is a shed, not a refusal.
    if rooms > window {
        debug!(
            worker = decode.redacted_url(),
            model_id, window, rooms, "PD admission shed: the decode window shrank below the plan"
        );
        return Err(overload::shed_pd_admission(
            decode.redacted_url(),
            model_id,
            window,
            rooms,
        ));
    }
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
    }
}

/// What one try at a decode's gate came to ([`try_admit_decode`]).
pub(crate) enum Tried {
    /// Admission is off: the dispatch holds no claim there.
    Off,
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
    let Some(window) = admission_limit(decode.as_ref()) else {
        return Tried::Off;
    };
    let rooms = rooms.max(1);
    let place = Place::take(decode.as_ref(), rooms);
    let claimed = place.may_claim(window) && decode.try_admit_pd(rooms, window);
    drop(place);
    if claimed {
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
/// for. A worker that reports no window always would, as the gate has no bound
/// there. Selection needs no queue lock to check each partner.
///
/// A wider place ahead (a batched plan) counts every room it needs, though
/// the gate itself lets a narrower newcomer pass it: the answer is "no" more
/// often than the gate waits, never "yes" where it would.
pub(crate) fn has_free_room(decode: &dyn Worker) -> bool {
    admission_window(decode)
        .is_none_or(|window| decode.pd_admitted() + decode.pd_waiting_rooms() < usize::from(window))
}

/// A decode worker without a bound never trips the gate. Publish zero
/// for it so the gauge names that worker even before the first dispatch.
pub(crate) fn announce_decode_window(worker: &dyn Worker) {
    if !matches!(worker.worker_type(), WorkerType::Decode) {
        return;
    }
    let window = admission_window(worker);
    Metrics::set_pd_admission_window(worker.redacted_url(), window);
    match window {
        Some(window) => debug!(
            worker = worker.redacted_url(),
            window, "PD admission bounds dispatch to this decode worker by its running window"
        ),
        None if PD_ADMISSION_DISABLED.load(Ordering::Relaxed) => {}
        None => warn!(
            worker = worker.redacted_url(),
            "PD admission is off for this decode worker. It reports no running window, so bursts can queue at the engine"
        ),
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/pd_admission/tests.rs"]
mod tests;
