//! Engine upkeep, registry events and load publications share one task ([`InProcess::run`]).
//! A stage that blocks on a report delays all three.
//!
//! Before notifying stages that keep reports ([`Lifecycle::keeps_loads`]), the task
//! processes ready registry events. Stages hear reports for joined workers under
//! the ID the host supplied at join. See [`super::told_loads`] for sample comparisons.
//! For a later join, stages normally hear the first report at the next snapshot.
//! A delayed registry read can trigger a replay ([`InProcess::step`]). The channel
//! holds one snapshot, so stages can miss intermediate reports from the same worker.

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
use tokio::time::{self, MissedTickBehavior};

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

#[derive(Default)]
pub(super) struct Loads {
    /// Latest handover number and channel. The task checks once per upkeep.
    /// Decisions never take this lock.
    feed: Mutex<(u64, Option<LoadReceiver>)>,
    /// Only [`InProcess::run`] writes this, under every spec.
    newest: ArcSwapOption<LoadSnapshot>,
    /// Flips once when the task first reads a channel, even if that snapshot is empty.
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
    /// None until the task first reads a channel.
    #[inline]
    pub(super) fn newest(&self) -> Guard<Option<Arc<LoadSnapshot>>> {
        self.newest.load()
    }

    #[inline]
    pub(super) fn newest_if(&self, reads: bool) -> Option<Guard<Option<Arc<LoadSnapshot>>>> {
        (reads && self.has_loads.load(Ordering::Acquire)).then(|| self.newest.load())
    }

    /// Owned, so the task holds no guard while stages hear it.
    fn kept(&self) -> Option<Arc<LoadSnapshot>> {
        self.newest.load_full()
    }

    fn hand_over(&self, loads: LoadReceiver) {
        let mut feed = self.feed.lock();
        *feed = (feed.0 + 1, Some(loads));
    }

    /// A spec change requires a fresh handover even if the channel is unchanged.
    pub(super) fn handed_again(&self) {
        self.feed.lock().0 += 1;
    }

    fn handed_past(&self, taken: u64) -> Option<(u64, Option<LoadReceiver>)> {
        let feed = self.feed.lock();
        (feed.0 != taken).then(|| feed.clone())
    }

    /// Finish `tell` before exposing the snapshot through `newest`.
    /// A list first requested between notification and storage reads the newer reports
    /// from admission's latest publication.
    fn keep(&self, feed: Option<&mut LoadReceiver>, tell: impl FnOnce(&Arc<LoadSnapshot>)) {
        if let Some(feed) = feed {
            let newest = Arc::clone(&feed.borrow_and_update());
            tell(&newest);
            self.has_loads.store(true, Ordering::Release);
            self.newest.store(Some(newest));
        }
    }
}

/// Hold the selected snapshot, if any, for the decision ([`Loaded::loads_read`]).
pub(super) enum LoadsRead<'a> {
    Given(&'a Arc<LoadSnapshot>),
    Kept(Option<Guard<Option<Arc<LoadSnapshot>>>>),
}

impl LoadsRead<'_> {
    #[inline]
    pub(super) fn snapshot(&self) -> Option<&Arc<LoadSnapshot>> {
        match self {
            Self::Given(given) => Some(given),
            Self::Kept(kept) => kept.as_ref().and_then(|newest| newest.as_ref()),
        }
    }
}

/// Channel closure returns false. Without a channel this branch stays pending.
async fn published(feed: Option<&mut LoadReceiver>) -> bool {
    match feed {
        Some(feed) => feed.changed().await.is_ok(),
        None => pending().await,
    }
}

impl InProcess {
    /// Pass the load monitor's subscription at startup and whenever the host replaces
    /// the monitor. The latest handover wins. [`Self::run`] takes it at the next upkeep
    /// and updates the snapshot on publication. The channel ends with its monitor.
    /// Its last snapshot remains available until the task takes another.
    ///
    /// Decisions use [`RequestMaker::loads`] first. Only specs that read load reports or
    /// named signals fall back to the engine's latest snapshot. Until the first channel
    /// read, that fallback supplies no report. This holds for single requests, a pair's
    /// first decision and any repeat decision on its decode.
    ///
    /// The task keeps the snapshot even under a spec that ignores it, so a new spec
    /// can use it from its first decision.
    pub fn set_loads(&self, loads: LoadReceiver) {
        self.loads.hand_over(loads);
    }

    /// Spawn once at startup on a runtime with timers enabled, for the engine's lifetime.
    /// The first poll runs upkeep and takes any registry and load channel supplied before
    /// spawn. Later upkeeps run once a second, taking new handovers. A delayed task runs
    /// one sweep for missed ticks, dated by the runtime clock at execution.
    ///
    /// - The first registry read reports current workers as joined ([`Self::set_registry`]).
    ///   See [`Self::set_lists`] for filling worker lists after membership changes.
    /// - The task finishes notifying stages of new reports for joined workers before storing
    ///   the snapshot. A request's own snapshot can expose a report sooner ([`Self::set_loads`]).
    /// - After [`Self::apply`], decisions can see the last snapshot before new stages hear its
    ///   reports at the next upkeep, which rereads the registry and retakes the channel.
    /// - The task continues after the panics counted by [`Self::upkeep_faults`].
    pub async fn run(&self) {
        self.run_with(|now| self.sweep(now)).await;
    }

    /// Counts caught panics in [`Self::run`] and in a host's own upkeep and admission
    /// load reads when it runs no engine task.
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
    /// - A worker read that panics as a sweep or a list's join restores a registration counts once.
    #[must_use]
    pub fn upkeep_faults(&self) -> u64 {
        self.held.upkeep.load(Ordering::Relaxed)
    }

    /// A caught panic returns `None` and increments [`Self::upkeep_faults`].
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

    /// For hosts that run their own tick instead of spawning [`Self::run`].
    /// [`Self::held`] lets the tick continue after an upkeep panic.
    pub(crate) fn upkeep(&self, now: Instant) {
        let _swept = self.held(|| self.sweep(now));
    }

    /// For hosts that read the monitor channel themselves instead of spawning [`Self::run`].
    /// [`Self::held`] lets the host continue if an active admission's load read panics.
    pub(crate) fn reported(&self, loads: &Arc<LoadSnapshot>, now: Instant) {
        let _restated = self.held(|| self.admitted_loads(loads, now));
    }

    async fn run_with(&self, upkeep: impl Fn(Instant)) {
        // Run the first step directly. Even an immediately due tick can wait on the timer
        // and let a host decide first after yielding once.
        let mut tick = time::interval_at(time::Instant::now() + UPKEEP, UPKEEP);
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let (mut taken, mut feed) = (0, None);
        let mut members = None;
        let mut told = SignalCells::default();
        self.step(&upkeep, &mut members, &mut told, &mut taken, &mut feed);
        loop {
            tokio::select! {
                _ = tick.tick() => {
                    self.step(&upkeep, &mut members, &mut told, &mut taken, &mut feed);
                }
                went_on = published(feed.as_mut()) => {
                    if went_on {
                        self.keep_loads(&mut members, &mut told, feed.as_mut());
                    } else {
                        feed = None;
                    }
                }
                word = membership::next(members.as_mut()) => self.heard(members.as_mut(), word),
            }
        }
    }

    /// Reuse `told` for one report's named values at a time.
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

    /// Named signals set `reads_loads` because their values come from load reports.
    fn uses_loads(&self) -> bool {
        let document = self.document.load();
        document.reads_loads || document.spec.engine().keeps_loads()
    }

    /// Read the handover before following the registry, but deliver reports afterward.
    /// `apply` schedules a full read before renewing the handover, so the follow sees
    /// the read owed for any renewal seen here. If the last upkeep missed an owed read
    /// and there is no new handover, replay any kept snapshot when [`Self::uses_loads`]
    /// holds. This covers newly joined workers without waiting for another publication.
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
    /// A supplied snapshot wins even when the spec skips the fallback ([`InProcess::set_loads`]).
    #[inline]
    pub(super) fn loads_read<'a>(self, maker: &'a impl RequestMaker) -> LoadsRead<'a> {
        match maker.loads() {
            Some(given) => LoadsRead::Given(given),
            None => LoadsRead::Kept(self.document.reads_loads.then(|| self.loads.newest())),
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/task/tests.rs"]
pub(super) mod tests;
