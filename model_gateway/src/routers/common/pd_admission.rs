//! Admission control for PD dispatch, bounded by the decode engine's running window so prefill
//! bootstrap deadlines do not race a queue the gateway created.

use std::{
    collections::HashSet,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Weak,
    },
    time::Duration,
};

use axum::response::Response;
use parking_lot::Mutex;
use smg_grand_central::{engine::WorkerId as RowId, worker_host::Objects};
use smg_worker::{
    identity::basic::{PdTry, Worker, WorkerType},
    load::capacity::effective_running_window,
    metrics::writers::Metrics as WorkerMetrics,
    registry::{event::WorkerEvent, WorkerId},
};
use tokio::{
    sync::{
        broadcast::{self, error::TryRecvError},
        watch, Notify,
    },
    time::Instant,
};
use tracing::{debug, warn};

use crate::{
    observability::metrics::Metrics,
    routers::common::{
        overload,
        snapshot::{ModelWorkerSnapshot, WorkerRegistry},
    },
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
    static WAIT_FOR_TEST: std::cell::Cell<Option<Duration>> = const { std::cell::Cell::new(None) };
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

#[cfg(test)]
#[must_use = "the override ends when the guard drops"]
pub(crate) struct TestWaitGuard(Option<Duration>);

#[cfg(test)]
impl Drop for TestWaitGuard {
    fn drop(&mut self) {
        WAIT_FOR_TEST.with(|cell| cell.set(self.0));
    }
}

#[cfg(test)]
pub(crate) fn wait_for_thread(wait: Duration) -> TestWaitGuard {
    let prev = WAIT_FOR_TEST.with(|cell| cell.replace(Some(wait)));
    TestWaitGuard(prev)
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

fn accepts_admission(worker: &dyn Worker, disabled: bool) -> bool {
    !disabled && worker.connection_mode().uses_grpc_pipeline()
}

fn window_under(worker: &dyn Worker, disabled: bool) -> Option<u16> {
    accepts_admission(worker, disabled)
        .then(|| effective_running_window(worker))
        .flatten()
        .map(|window| u16::try_from(window).unwrap_or(u16::MAX))
}

pub(crate) fn admission_window(worker: &dyn Worker) -> Option<u16> {
    window_under(worker, is_disabled())
}

fn window_now(worker: &dyn Worker, last: usize) -> usize {
    admission_window(worker).map_or(last, usize::from)
}

pub fn set_pd_admission_wait_secs(secs: u64) {
    PD_ADMISSION_WAIT_SECS.store(secs, Ordering::Relaxed);
}

pub(crate) fn admission_wait() -> Duration {
    #[cfg(test)]
    if let Some(wait) = WAIT_FOR_TEST.with(std::cell::Cell::get) {
        return wait;
    }
    Duration::from_secs(PD_ADMISSION_WAIT_SECS.load(Ordering::Relaxed))
}

pub(crate) struct PdAdmissionGuard {
    worker: Arc<dyn Worker>,
    rooms: usize,
    pub(crate) waited: bool,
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
            waited: false,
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
                waited: true,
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
            waited: false,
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

pub(crate) fn announce_decode_window(registry: &Arc<WorkerRegistry>, worker: &Arc<dyn Worker>) {
    if !matches!(worker.worker_type(), WorkerType::Decode) {
        return;
    }
    let Some(window) = publish_decode_window(registry, worker) else {
        return;
    };
    match window {
        Some(window) => debug!(
            worker = worker.redacted_url(),
            window, "PD admission bounds dispatch to this decode worker by its running window"
        ),
        None if !accepts_admission(worker.as_ref(), is_disabled()) => {}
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

pub(crate) fn follow_rebuilt_decode_window(
    registry: &Arc<WorkerRegistry>,
    worker: &Arc<dyn Worker>,
) {
    if matches!(worker.worker_type(), WorkerType::Decode) {
        publish_decode_window(registry, worker);
    }
}

fn publish_decode_window(
    registry: &Arc<WorkerRegistry>,
    worker: &Arc<dyn Worker>,
) -> Option<Option<u16>> {
    // Subscribed before the read, so a move made after it is still published.
    let moves = worker.running_window_moves();
    let window = registry.with_current_worker(worker, || {
        let window = admission_window(worker.as_ref());
        WorkerMetrics::set_pd_admission_window(worker.as_ref(), window);
        window
    })?;
    if let Some(moves) = moves.filter(|_| accepts_admission(worker.as_ref(), is_disabled())) {
        publish_window_moves(Arc::downgrade(registry), Arc::downgrade(worker), moves);
    }
    Some(window)
}

fn publish_window_moves(
    registry: Weak<WorkerRegistry>,
    worker: Weak<dyn Worker>,
    mut moves: watch::Receiver<u16>,
) {
    #[expect(
        clippy::disallowed_methods,
        reason = "ends when the worker leaves the registry or is dropped"
    )]
    tokio::spawn(async move {
        while moves.changed().await.is_ok() {
            let (Some(registry), Some(worker)) = (registry.upgrade(), worker.upgrade()) else {
                break;
            };
            let window = *moves.borrow_and_update();
            let current = registry.with_current_worker(&worker, || {
                WorkerMetrics::set_pd_admission_window(worker.as_ref(), Some(window));
            });
            if current.is_none() {
                break;
            }
        }
    });
}

/// Publishes `smg_pd_admission_window` and the one-time unbounded warning for remote
/// controller-followed decode workers from registry events, retaining only warned row IDs.
pub(crate) struct FollowedDecodeWindows {
    disabled: bool,
    events: Mutex<broadcast::Receiver<WorkerEvent>>,
    warned_rows: Mutex<HashSet<RowId>>,
}

impl FollowedDecodeWindows {
    pub(crate) fn new(registry: &WorkerRegistry, disabled: bool) -> Self {
        Self {
            disabled,
            events: Mutex::new(registry.subscribe_events()),
            warned_rows: Mutex::new(HashSet::new()),
        }
    }

    pub(crate) fn drain(&self, registry: &WorkerRegistry, objects: &Objects<ModelWorkerSnapshot>) {
        let mut events = self.events.lock();
        let mut lagged = false;
        let mut pruned = false;
        loop {
            match events.try_recv() {
                Ok(WorkerEvent::Registered { worker_id, worker }) => {
                    self.publish_if_standing(registry, objects, &worker_id, &worker);
                }
                Ok(WorkerEvent::Replaced {
                    worker_id,
                    old,
                    new,
                }) => {
                    if matches!(old.worker_type(), WorkerType::Decode) {
                        pruned = true;
                    }
                    self.publish_if_standing(registry, objects, &worker_id, &new);
                }
                Ok(WorkerEvent::Removed { worker, .. }) => {
                    if matches!(worker.worker_type(), WorkerType::Decode) {
                        pruned = true;
                    }
                }
                Ok(WorkerEvent::StatusChanged { .. }) => {}
                Err(TryRecvError::Lagged(_)) => {
                    lagged = true;
                    pruned = true;
                }
                Err(TryRecvError::Empty | TryRecvError::Closed) => break,
            }
        }
        drop(events);
        if lagged {
            for worker in registry.get_decode_workers().iter() {
                if let Some(worker_id) = registry.get_id_by_url(worker.url()) {
                    self.publish_if_standing(registry, objects, &worker_id, worker);
                }
            }
        }
        if pruned {
            let mut warned = self.warned_rows.lock();
            if !warned.is_empty() {
                warned.retain(|&row| objects.object(row).is_some());
            }
        }
    }

    fn publish_if_standing(
        &self,
        registry: &WorkerRegistry,
        objects: &Objects<ModelWorkerSnapshot>,
        worker_id: &WorkerId,
        worker: &Arc<dyn Worker>,
    ) {
        if !matches!(worker.worker_type(), WorkerType::Decode) {
            return;
        }
        let Some(standing) = objects.standing_of(worker_id, worker) else {
            return;
        };
        let window = window_under(worker.as_ref(), self.disabled);
        if registry
            .with_current_worker(worker, || {
                WorkerMetrics::set_pd_admission_window(worker.as_ref(), window);
            })
            .is_none()
        {
            return;
        }
        match window {
            Some(window) => debug!(
                worker = worker.redacted_url(),
                window, "PD admission bounds dispatch to this decode worker by its running window"
            ),
            None if !accepts_admission(worker.as_ref(), self.disabled) => {}
            None if self.warned_rows.lock().insert(standing.row) => warn!(
                worker = worker.redacted_url(),
                "PD admission is off for this decode worker on a controller-following gateway \
                 (it has no `max_num_seqs` or `max_running_requests` label on its controller row, \
                 and following gateways do not poll engine loads): until a window label is set, a \
                 burst wider than its scheduler runs at once queues at the engine, not at the \
                 gateway"
            ),
            None => {}
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/pd_admission/tests.rs"]
mod tests;
