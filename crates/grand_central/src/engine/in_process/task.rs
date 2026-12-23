//! Engine upkeep, deferred order wakes, registry events and load publications share one task, so a
//! slow wake or a stage that blocks on a report delays all four.

use std::{
    fmt,
    future::pending,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use arc_swap::{ArcSwapOption, Guard};
use parking_lot::Mutex;
use smg_worker::load::state::{LoadReceiver, LoadSnapshot};
use tokio::{
    runtime::Handle,
    sync::Notify,
    task::AbortHandle,
    time::{self, MissedTickBehavior},
};

use super::{
    membership::{self, Follow},
    InProcess, Loaded,
};
use crate::{
    engine::{
        decision_engine::{DecisionEngine, RequestMaker},
        framework::release,
    },
    load::SignalCells,
    stages::Lifecycle,
};

const UPKEEP: Duration = Duration::from_secs(1);

/// `Some((gen, list_rev))` when kept for one controller generation and worker-list revision;
/// `None` when shared across generations by the gateway's own task.
pub(super) struct KeptLoad(pub(super) Option<(u64, u64)>, pub(super) Arc<LoadSnapshot>);

impl KeptLoad {
    #[inline]
    pub(super) fn snapshot_for(
        &self,
        generation: u64,
        list_revision: Option<u64>,
    ) -> Option<&Arc<LoadSnapshot>> {
        match self.0 {
            None => Some(&self.1),
            Some((kept_gen, kept_rev)) => {
                (kept_gen == generation && list_revision == Some(kept_rev)).then_some(&self.1)
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Loads {
    feed: Mutex<(u64, Option<LoadReceiver>)>,
    newest: ArcSwapOption<KeptLoad>,
    has_loads: AtomicBool,
}

impl fmt::Debug for Loads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Loads")
            .field("hand_overs", &self.feed.lock().0)
            .field("at_hand", &self.newest.load().is_some())
            .finish()
    }
}

impl Loads {
    #[inline]
    pub(super) fn newest(&self) -> Guard<Option<Arc<KeptLoad>>> {
        self.newest.load()
    }

    #[inline]
    pub(super) fn newest_if(&self, reads: bool) -> Option<Guard<Option<Arc<KeptLoad>>>> {
        (reads && self.has_loads.load(Ordering::Acquire)).then(|| self.newest.load())
    }

    /// Owned, so the task holds no guard while stages hear it.
    fn kept(&self) -> Option<Arc<LoadSnapshot>> {
        self.newest.load_full().map(|kept| Arc::clone(&kept.1))
    }

    fn hand_over(&self, loads: LoadReceiver) {
        let mut feed = self.feed.lock();
        *feed = (feed.0 + 1, Some(loads));
    }

    pub(super) fn handed_again(&self) {
        self.feed.lock().0 += 1;
    }

    fn handed_past(&self, taken: u64) -> Option<(u64, Option<LoadReceiver>)> {
        let feed = self.feed.lock();
        (feed.0 != taken).then(|| feed.clone())
    }

    /// Finish `tell` before exposing the snapshot through `newest`.
    fn keep(&self, feed: Option<&mut LoadReceiver>, tell: impl FnOnce(&Arc<LoadSnapshot>)) {
        if let Some(feed) = feed {
            let newest = Arc::clone(&feed.borrow_and_update());
            tell(&newest);
            self.has_loads.store(true, Ordering::Release);
            self.newest.store(Some(Arc::new(KeptLoad(None, newest))));
        }
    }

    /// `InProcess::apply` stores the new document before `Applied::next` calls `clear_kept`, and
    /// `is_current` runs under `feed`, so a stale keep is either wiped or refused.
    #[cfg(feature = "controller")]
    pub(super) fn keep_for(
        &self,
        generation: u64,
        list_revision: u64,
        is_current: impl FnOnce() -> bool,
        newest: &Arc<LoadSnapshot>,
    ) {
        let _feed = self.feed.lock();
        if is_current() {
            self.has_loads.store(true, Ordering::Release);
            self.newest.store(Some(Arc::new(KeptLoad(
                Some((generation, list_revision)),
                Arc::clone(newest),
            ))));
        }
    }

    #[cfg(feature = "controller")]
    pub(super) fn clear_kept(&self) {
        let mut feed = self.feed.lock();
        feed.0 += 1;
        self.has_loads.store(false, Ordering::Release);
        self.newest.store(None);
    }
}

pub(super) enum LoadsRead<'a> {
    Given(&'a Arc<LoadSnapshot>),
    Kept(Option<Guard<Option<Arc<KeptLoad>>>>, u64, Option<u64>),
}

impl LoadsRead<'_> {
    #[inline]
    pub(super) fn snapshot(&self) -> Option<&Arc<LoadSnapshot>> {
        match self {
            Self::Given(given) => Some(given),
            Self::Kept(kept, generation, list_revision) => kept
                .as_ref()
                .and_then(|newest| newest.as_deref())
                .and_then(|kept| kept.snapshot_for(*generation, *list_revision)),
        }
    }
}

async fn published(feed: Option<&mut LoadReceiver>) -> bool {
    match feed {
        Some(feed) => feed.changed().await.is_ok(),
        None => pending().await,
    }
}

#[derive(Default)]
struct RelayState {
    drivers: usize,
    waiters: usize,
    next_gen: u64,
    engine: Option<&'static InProcess>,
    handle: Option<Handle>,
    relay: Option<(u64, AbortHandle)>,
}

impl RelayState {
    fn spawn_relay(&mut self) {
        if self.drivers != 0 || self.waiters == 0 || self.relay.is_some() {
            return;
        }
        let Some(engine) = self.engine else {
            return;
        };
        let Some(handle) = Handle::try_current().ok().or_else(|| self.handle.clone()) else {
            return;
        };
        self.next_gen = self.next_gen.wrapping_add(1);
        let generation = self.next_gen;
        let abort = handle
            .spawn(run_readiness_relay(engine, generation))
            .abort_handle();
        self.relay = Some((generation, abort));
    }
}

/// Coordinates the single engine-owned readiness listener between `InProcess::run` and
/// local ticket waiters on manually driven engines.
#[derive(Default)]
pub(super) struct ReadinessRelay {
    state: Mutex<RelayState>,
}

impl fmt::Debug for ReadinessRelay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReadinessRelay").finish_non_exhaustive()
    }
}

pub(super) struct ReadinessWaiter(&'static InProcess);

impl Drop for ReadinessWaiter {
    fn drop(&mut self) {
        self.0.readiness_relay.leave_waiter(&self.0.readiness_wake);
    }
}

struct ReadinessDriver<'a>(&'a ReadinessRelay);

impl Drop for ReadinessDriver<'_> {
    fn drop(&mut self) {
        self.0.leave_driver();
    }
}

impl ReadinessRelay {
    pub(super) fn enter_waiter(&self, engine: &'static InProcess) -> ReadinessWaiter {
        let mut state = self.state.lock();
        state.waiters += 1;
        state.engine = Some(engine);
        if let Ok(handle) = Handle::try_current() {
            state.handle = Some(handle);
        }
        state.spawn_relay();
        ReadinessWaiter(engine)
    }

    fn leave_waiter(&self, readiness_wake: &Notify) {
        let stop = {
            let mut state = self.state.lock();
            state.waiters = state.waiters.saturating_sub(1);
            if state.waiters == 0 {
                state.handle = None;
                state.relay.take().map(|(_, abort)| abort)
            } else {
                None
            }
        };
        if let Some(abort) = stop {
            abort.abort();
            readiness_wake.notify_waiters();
        }
    }

    fn enter_driver(&self, readiness_wake: &Notify) -> ReadinessDriver<'_> {
        let (was_zero, stop) = {
            let mut state = self.state.lock();
            let was_zero = state.drivers == 0;
            state.drivers += 1;
            (was_zero, state.relay.take().map(|(_, abort)| abort))
        };
        if let Some(abort) = stop {
            abort.abort();
        }
        if was_zero {
            readiness_wake.notify_waiters();
        }
        ReadinessDriver(self)
    }

    fn leave_driver(&self) {
        let mut state = self.state.lock();
        state.drivers = state.drivers.saturating_sub(1);
        state.spawn_relay();
    }

    fn keep_running(&self, generation: u64) -> bool {
        let state = self.state.lock();
        state.drivers == 0
            && state.waiters > 0
            && state.relay.as_ref().is_some_and(|(g, _)| *g == generation)
    }

    fn clear_relay(&self, generation: u64) {
        let mut state = self.state.lock();
        if state.relay.as_ref().is_some_and(|(g, _)| *g == generation) {
            state.relay = None;
        }
    }
}

async fn run_readiness_relay(engine: &'static InProcess, generation: u64) {
    struct RelayGuard {
        engine: &'static InProcess,
        generation: u64,
    }

    impl Drop for RelayGuard {
        fn drop(&mut self) {
            self.engine.readiness_relay.clear_relay(self.generation);
        }
    }

    let _guard = RelayGuard { engine, generation };
    loop {
        if !engine.readiness_relay.keep_running(generation) {
            return;
        }
        let notified = engine.readiness_wake.notified();
        tokio::pin!(notified);
        if !notified.as_mut().enable() {
            if !engine.readiness_relay.keep_running(generation) {
                return;
            }
            notified.await;
        }
        engine.wake_readiness(time::Instant::now().into_std());
    }
}

impl InProcess {
    /// Pass the load monitor's subscription at startup and whenever the host replaces the monitor;
    /// the latest handover wins.
    pub fn set_loads(&self, loads: LoadReceiver) {
        self.loads.hand_over(loads);
    }

    /// Spawn once on a runtime with timers enabled; the first poll runs upkeep and takes any
    /// registry and load channel supplied before spawn.
    pub async fn run(&self) {
        self.run_with(|now| self.sweep(now)).await;
    }

    /// Counts caught panics in [`Self::run`], a host's own upkeep or load reads, and worker
    /// reads isolated during admission restates (decisions, request ends, and send events).
    ///
    /// - An incomplete sweep can leave expired session keys while requests still get answers.
    /// - If host code panics on a registry event or read, the next upkeep retries a full read.
    ///   A missed join is lost until one succeeds. A worker that always triggers a host panic
    ///   defeats every full read. Removal needs no host lookup and is still reported.
    /// - A stage that panics on a load report keeps what it wrote before the panic.
    ///   If conversion panics, no stage hears that report. The report counts as told to
    ///   the affected stage or, for conversion, to all stages.
    /// - After a fill panic the task continues with the next list. An unfilled list falls
    ///   back to first use, including lists a panic prevented the program from supplying.
    #[must_use]
    pub fn upkeep_faults(&self) -> u64 {
        self.held.upkeep.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub(super) fn note_upkeep(&self, faults: u64) {
        if faults != 0 {
            self.held.upkeep.fetch_add(faults, Ordering::Relaxed);
        }
    }

    pub(super) fn held<R>(&self, step: impl FnOnce() -> R) -> Option<R> {
        match catch_unwind(AssertUnwindSafe(step)) {
            Ok(done) => Some(done),
            Err(payload) => {
                release(payload);
                self.held.upkeep.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    pub(crate) fn upkeep(&self, now: Instant) {
        let _swept = self.held(|| self.sweep(now));
    }

    pub(crate) fn reported(&self, loads: &Arc<LoadSnapshot>, now: Instant) {
        let _restated = self.held(|| self.admitted_loads(loads, now));
    }

    pub(crate) fn status_changed(&self, url: Option<&str>, now: Instant) {
        let _restated = self.held(|| self.admitted_status_changed(url, now));
    }

    pub(crate) fn wake_readiness(&self, now: Instant) {
        let _woken = self.held(|| self.admitted_readiness_wake(now));
    }

    pub(crate) fn ticket_wake(&self) -> Arc<Notify> {
        self.tickets.orders_wake()
    }

    pub(crate) fn wake_tickets(&self, now: Instant) {
        let _woken = self.held(|| self.tickets.wake_deferred_orders(&*self.in_force(), now));
    }

    async fn run_with(&self, upkeep: impl Fn(Instant)) {
        let _driver = self.readiness_relay.enter_driver(&self.readiness_wake);
        // Run the first step directly. Even an immediately due tick can wait on the timer
        // and let a host decide first after yielding once.
        let mut tick = time::interval_at(time::Instant::now() + UPKEEP, UPKEEP);
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let (mut taken, mut feed) = (0, None);
        let mut members = None;
        let mut told = SignalCells::default();
        let wake_orders = self.ticket_wake();
        self.step(&upkeep, &mut members, &mut told, &mut taken, &mut feed);
        loop {
            tokio::select! {
                _ = tick.tick() => {
                    self.step(&upkeep, &mut members, &mut told, &mut taken, &mut feed);
                }
                () = wake_orders.notified() => {
                    let now = time::Instant::now().into_std();
                    self.wake_tickets(now);
                }
                went_on = published(feed.as_mut()) => {
                    if went_on {
                        self.keep_loads(&mut members, &mut told, feed.as_mut());
                    } else {
                        feed = None;
                    }
                }
                word = membership::next(members.as_mut()) => self.heard(members.as_mut(), word),
                () = self.readiness_wake.notified() => {
                    self.wake_readiness(time::Instant::now().into_std());
                }
            }
        }
    }

    fn keep_loads(
        &self,
        members: &mut Option<Follow>,
        told: &mut SignalCells,
        feed: Option<&mut LoadReceiver>,
    ) {
        let uses = self.uses_loads();
        let tell = |newest: &_| {
            if uses {
                self.tell_loads(members, told, newest);
            }
        };
        self.loads.keep(feed, tell);
    }

    fn uses_loads(&self) -> bool {
        let document = self.document.load();
        document.reads_loads || document.spec.engine().keeps_loads()
    }

    /// Read the handover before following the registry, but deliver reports afterward; `apply`
    /// schedules a full read before renewing the handover.
    fn step(
        &self,
        upkeep: &impl Fn(Instant),
        members: &mut Option<Follow>,
        told: &mut SignalCells,
        taken: &mut u64,
        feed: &mut Option<LoadReceiver>,
    ) {
        let now = time::Instant::now().into_std();
        let _swept = self.held(|| upkeep(now));
        let handed = self.loads.handed_past(*taken);
        let again = self.follow_registry(members);
        if let Some(handed) = handed {
            (*taken, *feed) = handed;
            self.keep_loads(members, told, feed.as_mut());
        } else if again && self.uses_loads() {
            if let Some(newest) = self.loads.kept() {
                self.tell_loads(members, told, &newest);
            }
        }
    }
}

impl Loaded<'_, '_> {
    #[inline]
    pub(super) fn loads_read<'a>(self, maker: &'a impl RequestMaker) -> LoadsRead<'a> {
        match maker.loads() {
            Some(given) => LoadsRead::Given(given),
            None => {
                #[cfg(feature = "controller")]
                let list_revision = self.list_revision;
                #[cfg(not(feature = "controller"))]
                let list_revision = None;
                LoadsRead::Kept(
                    self.document.reads_loads.then(|| self.loads.newest()),
                    self.document.spec.generation(),
                    list_revision,
                )
            }
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/task/tests.rs"]
pub(super) mod tests;
