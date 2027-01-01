//! Engine upkeep, its early check, deferred order wakes, registry events and load publications share
//! one task, so a slow wake or a stage that blocks on a report delays all five.

use std::{
    fmt,
    future::pending,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use arc_swap::{ArcSwapOption, Guard};
use parking_lot::Mutex;
use smg_worker::load::state::{published_loads, LoadReceiver, LoadSnapshot};
use tokio::{
    sync::Notify,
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
const RECHECK: Duration = Duration::from_millis(100);
pub(super) const UNSEEN: u64 = u64::MAX;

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
    feed: Mutex<(u64, u64, Option<LoadReceiver>)>,
    newest: ArcSwapOption<KeptLoad>,
    has_loads: AtomicBool,
    /// Complete-rank sample high-water mark in microseconds on `InProcess::clock`.
    pub(super) latest_sample: AtomicU64,
    /// A `published_loads()` value read before the borrow and stored after `newest`, under `feed`;
    /// `UNSEEN` after a hand-over or a clear. Compare it for equality only.
    seen_published: AtomicU64,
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
        *feed = (feed.0 + 1, feed.1 + 1, Some(loads));
        self.seen_published.store(UNSEEN, Ordering::Release);
    }

    pub(super) fn handed_again(&self) {
        self.feed.lock().0 += 1;
    }

    fn handed_past(&self, taken: u64) -> Option<(u64, u64, Option<LoadReceiver>)> {
        let feed = self.feed.lock();
        (feed.0 != taken).then(|| feed.clone())
    }

    /// Finish `tell` before exposing the snapshot through `newest`, and publish `newest` before
    /// `seen_published` so readers never observe an older snapshot after acknowledgment.
    fn keep(
        &self,
        feed_gen: u64,
        feed: Option<&mut LoadReceiver>,
        tell: impl FnOnce(&Arc<LoadSnapshot>),
    ) {
        if let Some(feed) = feed {
            #[cfg(test)]
            tests::run_at_the_borrow();
            let published = published_loads();
            let newest = Arc::clone(&feed.borrow_and_update());
            // Checked after the borrow: a feed replaced before it may hold a report newer than its
            // replacement's, and `tell` would move the credit rows past that feed's reports.
            if self.feed.lock().1 != feed_gen {
                return;
            }
            tell(&newest);
            let current = self.feed.lock();
            if current.1 == feed_gen {
                self.has_loads.store(true, Ordering::Release);
                self.newest.store(Some(Arc::new(KeptLoad(None, newest))));
                self.seen_published.store(published, Ordering::Release);
            }
        }
    }

    pub(super) fn seen_published(&self) -> u64 {
        self.seen_published.load(Ordering::Acquire)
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
        feed.1 += 1;
        self.has_loads.store(false, Ordering::Release);
        self.newest.store(None);
        self.seen_published.store(UNSEEN, Ordering::Release);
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

impl InProcess {
    /// Pass the load monitor's subscription at startup and whenever the host replaces the monitor;
    /// the latest handover wins.
    pub fn set_loads(&self, loads: LoadReceiver) {
        self.loads.hand_over(loads);
        self.found_seen.store(UNSEEN, Ordering::Relaxed);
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

    /// Each loop that drives an engine calls [`Self::recheck`] at this tick.
    pub(crate) fn recheck_tick() -> time::Interval {
        let mut tick = time::interval_at(time::Instant::now() + RECHECK, RECHECK);
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        tick
    }

    /// While a request waits, the admission's sweep and the tickets' sweep behind it run ahead of
    /// the upkeep, which keeps the rate limits' counters and the host count.
    pub(crate) fn recheck(&self) {
        if self.tickets.any_waits() {
            let now = time::Instant::now().into_std();
            let _checked = self.held(|| {
                let document = self.in_force();
                let (_lists, _joined, asked) = self.join_lists(&document, now);
                let admitted = document.spec.engine().admitted();
                let swept = admitted
                    .map(|admitted| admitted.swept_as(true, asked.as_ref(), &self.clock, now));
                self.note_upkeep(swept.as_ref().map_or(0, |(_, faults)| *faults));
                self.tickets.sweep(&*document, now);
            });
        }
    }

    pub(crate) fn reported(&self, loads: &Arc<LoadSnapshot>, now: Instant) {
        let _restated = self.held(|| self.admitted_loads(loads, now));
    }

    pub(crate) fn ticket_wake(&self) -> Arc<Notify> {
        self.tickets.orders_wake()
    }

    pub(crate) fn wake_tickets(&self, now: Instant) {
        let _woken = self.held(|| self.tickets.wake_deferred_orders(&*self.in_force(), now));
    }

    pub(crate) fn expire_batch(&self, now: Instant) -> Option<bool> {
        self.held(|| {
            let doc = self.in_force();
            let a = doc.spec.engine().admitted()?;
            let (reopened, faults) = a.refresh(&self.clock, now);
            self.note_upkeep(faults);
            reopened.then(|| self.tickets.reported(&*doc, now));
            Some(a.is_due(&self.clock, now))
        })
        .map(Option::unwrap_or_default)
    }

    pub(crate) async fn expire_next(&self, backoff: &mut Option<time::Instant>) {
        if let Some(until) = *backoff {
            time::sleep_until(until).await;
            *backoff = None;
        }
        loop {
            let changed = self.expiry_wake.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let d = self.document.load();
            let t = d
                .spec
                .engine()
                .admitted()
                .map_or(u64::MAX, |a| a.valid_through.load(Ordering::Acquire));
            drop(d);
            let dur = |u| self.clock.origin.checked_add(Duration::from_micros(u));
            match (t, t.checked_add(1).and_then(dur)) {
                (0, _) => break,
                (_, Some(at)) => tokio::select! {
                    () = time::sleep_until(time::Instant::from_std(at)) => break,
                    () = &mut changed => {}
                },
                _ => changed.await,
            }
        }
        match self.expire_batch(time::Instant::now().into_std()) {
            Some(true) => tokio::task::yield_now().await,
            Some(false) => {}
            None => *backoff = Some(time::Instant::now() + RECHECK),
        }
    }

    async fn run_with(&self, upkeep: impl Fn(Instant)) {
        // Run the first step directly. Even an immediately due tick can wait on the timer
        // and let a host decide first after yielding once.
        let mut tick = time::interval_at(time::Instant::now() + UPKEEP, UPKEEP);
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let mut recheck = Self::recheck_tick();
        let (mut taken, mut feed_gen, mut feed) = (0, 0, None);
        let mut members = None;
        let mut told = SignalCells::default();
        let wake_orders = self.ticket_wake();
        let mut expiry_backoff = None;
        self.step(
            &upkeep,
            &mut members,
            &mut told,
            (&mut taken, &mut feed_gen),
            &mut feed,
        );
        loop {
            tokio::select! {
                _ = tick.tick() => {
                    self.step(&upkeep, &mut members, &mut told, (&mut taken, &mut feed_gen), &mut feed);
                }
                _ = recheck.tick() => self.recheck(),
                () = self.expire_next(&mut expiry_backoff) => {}
                () = wake_orders.notified() => {
                    let now = time::Instant::now().into_std();
                    self.wake_tickets(now);
                }
                went_on = published(feed.as_mut()) => {
                    if went_on {
                        self.keep_loads(&mut members, &mut told, feed_gen, feed.as_mut());
                    } else {
                        feed = None;
                    }
                }
                word = membership::next(members.as_mut()) => self.heard(members.as_mut(), word),
            }
        }
    }

    fn keep_loads(
        &self,
        members: &mut Option<Follow>,
        told: &mut SignalCells,
        feed_gen: u64,
        feed: Option<&mut LoadReceiver>,
    ) {
        let uses = self.uses_loads();
        let tell = |newest: &Arc<LoadSnapshot>| {
            if uses {
                self.tell_loads(members, told, newest);
            }
            if let Some(at) = newest.latest_complete_at() {
                self.advance_latest_sample(self.clock.micros(at));
            }
        };
        self.loads.keep(feed_gen, feed, tell);
    }

    fn uses_loads(&self) -> bool {
        let document = self.document.load();
        document.reads_loads || document.counts_ended || document.spec.engine().keeps_loads()
    }

    /// Read the handover before following the registry, but deliver reports afterward; `apply`
    /// schedules a full read before renewing the handover.
    fn step(
        &self,
        upkeep: &impl Fn(Instant),
        members: &mut Option<Follow>,
        told: &mut SignalCells,
        (taken, feed_gen): (&mut u64, &mut u64),
        feed: &mut Option<LoadReceiver>,
    ) {
        let now = time::Instant::now().into_std();
        let _swept = self.held(|| upkeep(now));
        let handed = self.loads.handed_past(*taken);
        let again = self.follow_registry(members);
        if let Some(handed) = handed {
            (*taken, *feed_gen, *feed) = handed;
            self.keep_loads(members, told, *feed_gen, feed.as_mut());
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
