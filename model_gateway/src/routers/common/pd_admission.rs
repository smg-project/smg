//! Admission control for PD dispatch, bounded by the decode engine's running window so prefill
//! bootstrap deadlines do not race a queue the gateway created.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Weak,
    },
    time::Duration,
};

use axum::response::Response;
use parking_lot::Mutex;
use smg_worker::{
    identity::basic::{PdTry, Worker, WorkerType},
    registry::WorkerId,
};
use tokio::{
    sync::{watch, Notify},
    time::Instant,
};
use tracing::{debug, warn};

use crate::{
    observability::metrics::Metrics,
    routers::common::{overload, snapshot::WorkerRegistry},
};

/// Well under the engines' bootstrap deadline (120 s on one engine), so a request that waits still
/// dispatches with the whole deadline ahead of it.
pub const DEFAULT_PD_ADMISSION_WAIT_SECS: u64 = 30;

const CLAIM_RETRY_INTERVAL: Duration = Duration::from_millis(50);

static PD_ADMISSION_WAIT_SECS: AtomicU64 = AtomicU64::new(DEFAULT_PD_ADMISSION_WAIT_SECS);
static PD_ADMISSION_DISABLED: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    static DISABLED_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
#[must_use = "the override ends when the guard drops"]
pub(crate) struct TestDisableGuard(Option<bool>);

#[cfg(test)]
impl Drop for TestDisableGuard {
    fn drop(&mut self) {
        DISABLED_FOR_TEST.with(|cell| cell.set(self.0));
    }
}

#[cfg(test)]
pub(crate) fn disable_for_thread(disabled: bool) -> TestDisableGuard {
    let prev = DISABLED_FOR_TEST.with(|cell| cell.replace(Some(disabled)));
    TestDisableGuard(prev)
}

pub(crate) fn configure(wait_secs: u64, disabled: bool) {
    set_pd_admission_wait_secs(wait_secs);
    PD_ADMISSION_DISABLED.store(disabled, Ordering::Relaxed);
}

pub(crate) fn is_disabled() -> bool {
    #[cfg(test)]
    if let Some(disabled) = DISABLED_FOR_TEST.with(std::cell::Cell::get) {
        return disabled;
    }
    PD_ADMISSION_DISABLED.load(Ordering::Relaxed)
}

pub(crate) fn admission_window(worker: &dyn Worker) -> Option<u16> {
    if is_disabled() || !worker.connection_mode().uses_grpc_pipeline() {
        None
    } else {
        worker.max_running_requests()
    }
}

fn window_now(worker: &dyn Worker, last: usize) -> usize {
    admission_window(worker).map_or(last, usize::from)
}

pub fn set_pd_admission_wait_secs(secs: u64) {
    PD_ADMISSION_WAIT_SECS.store(secs, Ordering::Relaxed);
}

fn admission_wait() -> Duration {
    Duration::from_secs(PD_ADMISSION_WAIT_SECS.load(Ordering::Relaxed))
}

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

/// A record may narrow the window meanwhile, so a claim holds only if the window read after it is
/// no narrower; otherwise it is given back and retried.
fn claim_under_window(
    worker: &dyn Worker,
    rooms: usize,
    mut read: impl FnMut() -> usize,
    mut try_claim: impl FnMut(usize) -> bool,
) -> (Try, usize) {
    let mut window = read();
    loop {
        if rooms > window {
            return (Try::Wider, window);
        }
        if !try_claim(window) {
            return (Try::Full, window);
        }
        let after = read();
        if after >= window {
            return (Try::Claimed, window);
        }
        worker.release_pd(rooms);
        window = after;
    }
}

struct Place<'a> {
    worker: &'a dyn Worker,
    place: u64,
    queued_at: Instant,
}

impl<'a> Place<'a> {
    fn from_queued(worker: &'a dyn Worker, place: u64, queued_at: Instant) -> Self {
        Metrics::record_pd_admission_queue_entered();
        Self {
            worker,
            place,
            queued_at,
        }
    }

    #[cfg(test)]
    fn take(worker: &'a dyn Worker, rooms: usize) -> Self {
        Self::from_queued(worker, worker.pd_enqueue(rooms), Instant::now())
    }

    fn may_claim(&self) -> bool {
        self.worker.pd_may_claim(self.place)
    }

    fn claim(&self, rooms: usize, read: impl FnMut() -> usize) -> (Try, usize) {
        claim_under_window(self.worker, rooms, read, |window| {
            self.may_claim() && self.worker.try_admit_pd(rooms, window)
        })
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.worker.pd_dequeue(self.place);
        Metrics::record_pd_admission_queue_exited();
        Metrics::record_pd_admission_wait_duration(self.queued_at.elapsed());
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Try {
    Claimed,
    Full,
    Wider,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Claim {
    Immediate,
    Waited,
    Refused,
    Wider,
}

async fn claim_within(
    wait: Duration,
    wake: Option<&Notify>,
    mut try_claim: impl FnMut() -> Try,
) -> Claim {
    let deadline = Instant::now() + wait;
    loop {
        // Registered before the try, so a room released between this try and
        // the wait below still wakes it.
        let woken = wake.map(Notify::notified);
        match try_claim() {
            Try::Claimed => return Claim::Waited,
            Try::Wider => return Claim::Wider,
            Try::Full => {}
        }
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

/// `Ok(None)` leaves admission to the engine; a plan wider than the window is a 400 when
/// `never_fits` gives `(rooms needed there, widest window)`, else a shed.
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
    let mut queued = None;
    let (tried, read) = claim_under_window(
        decode.as_ref(),
        rooms,
        || window_now(decode.as_ref(), window),
        |w| {
            if wait.is_zero() {
                decode.pd_try_claim_immediate(rooms, w)
            } else {
                match decode.pd_try_admit_or_enqueue(rooms, w) {
                    PdTry::Claimed => true,
                    PdTry::Queued { place, wake } => {
                        queued = Some((place, wake));
                        false
                    }
                }
            }
        },
    );
    window = read;
    let claim = match tried {
        Try::Claimed => Claim::Immediate,
        Try::Wider => Claim::Wider,
        Try::Full => match queued {
            None => Claim::Refused,
            Some((place, wake)) => {
                let place = Place::from_queued(decode.as_ref(), place, Instant::now());
                claim_within(wait, wake.as_deref(), || {
                    let (tried, read) = place.claim(rooms, || window_now(decode.as_ref(), window));
                    window = read;
                    tried
                })
                .await
            }
        },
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

pub(crate) enum Tried {
    /// The engine reports no window: the gate abstains, as [`admit_decode`]
    /// does, and the dispatch holds no claim there.
    NoWindow,
    Claimed(PdAdmissionGuard),
    Full,
}

pub(crate) fn try_admit_decode(decode: &Arc<dyn Worker>, rooms: usize) -> Tried {
    let Some(window) = admission_window(decode.as_ref()).map(usize::from) else {
        return Tried::NoWindow;
    };
    let rooms = rooms.max(1);
    let (tried, _) = claim_under_window(
        decode.as_ref(),
        rooms,
        || window_now(decode.as_ref(), window),
        |w| decode.pd_try_claim_immediate(rooms, w),
    );
    if matches!(tried, Try::Claimed) {
        Tried::Claimed(PdAdmissionGuard {
            worker: Arc::clone(decode),
            rooms,
        })
    } else {
        Tried::Full
    }
}

/// A wider place ahead counts every room it needs, though the gate lets a narrower newcomer pass
/// it: the answer is "no" more often than the gate waits, never "yes" where it would.
pub(crate) fn has_free_room(decode: &dyn Worker) -> bool {
    admission_window(decode)
        .is_none_or(|window| decode.pd_admitted() + decode.pd_waiting_rooms() < usize::from(window))
}

pub(crate) fn announce_decode_window(worker: &dyn Worker) {
    if !matches!(worker.worker_type(), WorkerType::Decode) {
        return;
    }
    match publish_decode_window(worker) {
        Some(window) => debug!(
            worker = worker.redacted_url(),
            window, "PD admission bounds dispatch to this decode worker by its running window"
        ),
        None if is_disabled() || !worker.connection_mode().uses_grpc_pipeline() => {}
        None => warn!(
            worker = worker.redacted_url(),
            "PD admission is off for this decode worker until a load record states its running \
             window (it has no `max_num_seqs` or `max_running_requests` label; under \
             `--disable-load-monitoring` a record comes only if a policy, `--engine-metrics` or \
             overload protection asks for loads): until then a burst wider than its scheduler \
             runs at once queues at the engine, not at the gateway"
        ),
    }
}

pub(crate) fn follow_rebuilt_decode_window(worker: &dyn Worker) {
    if matches!(worker.worker_type(), WorkerType::Decode) {
        publish_decode_window(worker);
    } else {
        Metrics::remove_pd_admission_window(worker.url());
    }
}

fn publish_decode_window(worker: &dyn Worker) -> Option<u16> {
    // Subscribed before the read, so a move made after it is still published.
    let moves = worker.running_window_moves();
    let window = admission_window(worker);
    Metrics::set_pd_admission_window(worker.url(), window);
    if let Some(moves) =
        moves.filter(|_| !is_disabled() && worker.connection_mode().uses_grpc_pipeline())
    {
        publish_window_moves(worker.url(), moves);
    }
    window
}

fn publish_window_moves(url: &str, mut moves: watch::Receiver<u16>) {
    let url = url.to_owned();
    #[expect(
        clippy::disallowed_methods,
        reason = "ends when the worker, which holds the sender, is dropped"
    )]
    tokio::spawn(async move {
        while moves.changed().await.is_ok() {
            let window = *moves.borrow_and_update();
            Metrics::set_pd_admission_window(&url, Some(window));
        }
    });
}

struct PublishedDecode {
    worker_id: WorkerId,
    worker: Weak<dyn Worker>,
    window: Option<u16>,
    warned: bool,
}

/// Keeps `smg_pd_admission_window` and the unbounded-decode warning in sync with a remote
/// controller's followed worker list.
pub(crate) struct FollowedDecodeWindows {
    disabled: bool,
    published: Mutex<HashMap<String, PublishedDecode>>,
}

impl FollowedDecodeWindows {
    pub(crate) fn new(disabled: bool) -> Self {
        Self {
            disabled,
            published: Mutex::new(HashMap::new()),
        }
    }

    pub(crate) fn sync(&self, registry: &WorkerRegistry) {
        let mut published = self.published.lock();
        let mut previous = std::mem::take(&mut *published);
        let mut next = HashMap::with_capacity(previous.len());
        for worker in registry.get_decode_workers().iter() {
            let url = worker.url();
            let Some(worker_id) = registry.get_id_by_url(url) else {
                continue;
            };
            let grpc_pipeline = worker.connection_mode().uses_grpc_pipeline();
            let window = if self.disabled || !grpc_pipeline {
                None
            } else {
                worker.max_running_requests()
            };
            let (key, prev) = match previous.remove_entry(url) {
                Some((key, entry))
                    if entry.worker_id == worker_id
                        && entry.window == window
                        && entry
                            .worker
                            .upgrade()
                            .is_some_and(|standing| Arc::ptr_eq(&standing, worker)) =>
                {
                    next.insert(key, entry);
                    continue;
                }
                Some((key, entry)) => (key, Some(entry)),
                None => (url.to_owned(), None),
            };
            Metrics::set_pd_admission_window(url, window);
            let already_warned = prev
                .as_ref()
                .is_some_and(|entry| entry.worker_id == worker_id && entry.warned);
            let warned = match window {
                Some(window) => {
                    debug!(
                        worker = worker.redacted_url(),
                        window,
                        "PD admission bounds dispatch to this decode worker by its running window"
                    );
                    already_warned
                }
                None if self.disabled || !grpc_pipeline || already_warned => already_warned,
                None => {
                    warn!(
                        worker = worker.redacted_url(),
                        "PD admission is off for this decode worker on a controller-following \
                         gateway (it has no `max_num_seqs` or `max_running_requests` label on \
                         its controller row, and following gateways do not poll engine loads): \
                         until a window label is set, a burst wider than its scheduler runs at \
                         once queues at the engine, not at the gateway"
                    );
                    true
                }
            };
            next.insert(
                key,
                PublishedDecode {
                    worker_id,
                    worker: Arc::downgrade(worker),
                    window,
                    warned,
                },
            );
        }
        for url in previous.keys() {
            Metrics::remove_pd_admission_window(url);
        }
        *published = next;
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/pd_admission/tests.rs"]
mod tests;
