//! The engine's own task: what a host of the engine no longer does by hand.
//!
//! A host hands the engine its load monitor's channel
//! ([`InProcess::set_loads`]) and its worker registry
//! ([`InProcess::set_registry`]), and spawns [`InProcess::run`] once.
//! The task runs the engine's upkeep once a second and keeps the newest
//! load snapshot at hand, so a decision whose request gives none reads the
//! engine's and never touches the channel. It tells the document's stages
//! a worker that joined or was removed, by the registry's events and under
//! the id the host states of the worker. And it tells the stages that keep
//! load reports ([`Lifecycle::keeps_loads`]) each worker's new report,
//! ahead of keeping the snapshot that holds it.

use std::{
    fmt,
    future::pending,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{atomic::Ordering, Arc},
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

/// How often the task runs the engine's upkeep.
const UPKEEP: Duration = Duration::from_secs(1);

/// What the lock of [`Loads`] guards: the channel a host handed, and
/// whether the engine's task follows it.
#[derive(Default)]
struct Handed {
    /// The count of the hand-overs: the host's ([`InProcess::set_loads`]),
    /// and one for each document that has the task take the channel again
    /// ([`Loads::handed_again`]).
    count: u64,
    /// The channel the host handed last.
    channel: Option<LoadReceiver>,
    /// Whether the engine's task took `channel`: it follows that load
    /// monitor. `false` from a host's hand-over until the task takes it,
    /// and for an engine whose task is never spawned.
    followed: bool,
    /// Whether the task is inside a step on `channel`: from its borrow of
    /// a snapshot ([`Loads::keep`]), or its taking of a channel it did not
    /// follow before ([`Loads::handed_past`]), until it has kept that
    /// snapshot at hand or let the kept one go ([`Loads::let_go`]). A
    /// document that comes in force meanwhile is handed none
    /// ([`Loads::put_in_force`]): the step's own word on the cell follows.
    in_step: bool,
    /// Whether a document that reads load reports came in force inside
    /// the step and was handed none: ahead of the task's borrow, on a
    /// channel it just took, or behind it. The task tells its snapshot
    /// once more behind its store, to the load limits, where that snapshot
    /// is still the channel's newest ([`Loads::keep`]): a request of that
    /// document read the cell as it stood up to the store, an earlier
    /// snapshot or none. Where a later snapshot stands on the channel that
    /// telling is not made, and the flag stands for the task's next step.
    passed_over: bool,
}

impl Handed {
    /// The newest snapshot of the channel, where the engine's task follows
    /// that channel.
    fn newest(&self) -> Option<Arc<LoadSnapshot>> {
        let channel = self.channel.as_ref().filter(|_| self.followed)?;
        Some(Arc::clone(&channel.borrow()))
    }
}

/// The engine's own view of its host's load channel.
#[derive(Default)]
pub(super) struct Loads {
    /// The channel the host handed last ([`InProcess::set_loads`]). The
    /// task takes the lock once a second and at each publication, and a
    /// document takes it where it comes in force
    /// ([`Self::put_in_force`]). No decision takes it.
    feed: Mutex<Handed>,
    /// The newest snapshot kept at hand. The task writes it, behind its
    /// telling to the stages that keep reports ([`InProcess::run`]). A
    /// document that reads load reports writes it once, untold, where it
    /// comes in force and the cell is empty ([`Self::put_in_force`]).
    newest: ArcSwapOption<LoadSnapshot>,
}

impl fmt::Debug for Loads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Loads")
            .field("hand_overs", &self.feed.lock().count)
            .field("at_hand", &self.newest.load().is_some())
            .finish()
    }
}

impl Loads {
    /// The newest snapshot the task has at hand: none where the host handed
    /// no channel, the document in force has no use for one, or the task
    /// has not read it yet.
    #[inline]
    pub(super) fn newest(&self) -> Guard<Option<Arc<LoadSnapshot>>> {
        self.newest.load()
    }

    /// Counts one more hand-over of the channel that stands: the task
    /// takes it again at its next step, as behind a new document.
    pub(super) fn handed_again(&self) {
        self.feed.lock().count += 1;
    }

    /// The channel the host handed last and its count, where the task took
    /// the hand-over of another count: `taken`. The task alone asks, so a
    /// hand-over answered here says that the task follows the channel.
    /// Where it did not follow that channel before, its step on it begins
    /// here: no document was handed a snapshot of it yet, and none is until
    /// the task has kept its first or let its own go. A channel it follows
    /// already, taken again behind a new document, begins no step: the
    /// cell stands as the task left it.
    fn handed_past(&self, taken: u64) -> Option<(u64, Option<LoadReceiver>)> {
        let mut feed = self.feed.lock();
        (feed.count != taken).then(|| {
            feed.in_step |= !feed.followed;
            feed.followed = true;
            (feed.count, feed.channel.clone())
        })
    }

    /// Runs `store`, which puts a document in force, under the channel's
    /// lock. The task lets a kept snapshot go under the same lock
    /// ([`Self::let_go`]), so it lets none go between this call's two
    /// steps. Where the document reads load reports (`reads`) and the cell
    /// is empty, the call first puts the channel's newest at hand, untold
    /// to any stage, where the engine's task follows that channel and is
    /// inside no step on it. So the document's first decision reads the
    /// report its host published last, not none until the task's next
    /// upkeep. The cell is empty there because the task let its own go: no
    /// decision of the document that stood reads the cell, so none reads
    /// the handed snapshot ahead of its stages. A cell that holds a
    /// snapshot stands: the task told that one, and the document reads the
    /// next one behind its telling, as every decision does. Inside a step
    /// of the task nothing is handed: the task may tell a snapshot it
    /// borrowed earlier, and a newer one at hand would be read ahead of
    /// that telling. Such a document reads the task's snapshot from the
    /// step's end, where the task tells it once more: a request of the
    /// document read the cell as it stood meanwhile, and its load limits
    /// read the task's snapshot there for every worker, where no later
    /// one stands on the channel ([`Self::keep`]). The engine calls it
    /// once a document ([`InProcess::apply`]), and no decision calls it.
    pub(super) fn put_in_force(&self, reads: bool, store: impl FnOnce()) {
        let mut feed = self.feed.lock();
        if reads && feed.in_step {
            feed.passed_over = true;
        } else if reads && self.newest.load().is_none() {
            if let Some(newest) = feed.newest() {
                self.newest.store(Some(newest));
            }
        }
        store();
    }

    /// Lets the kept snapshot go where the document in force has no use
    /// for one: `unused` reads that document, and the call answers what it
    /// read. The read and the store stand under the channel's lock, as a
    /// document's coming in force does ([`Self::put_in_force`]): the task
    /// lets go no snapshot that such a document found at hand, or was
    /// handed, for its first decision. A store waits for the cell's
    /// readers whatever the cell holds, at many times the cost of a read.
    /// So none is made where the cell is empty already: that is every
    /// publication under such a document but the first. Where the
    /// snapshot is let go, the task's step on the channel ends here.
    fn let_go(&self, unused: impl FnOnce() -> bool) -> bool {
        let mut feed = self.feed.lock();
        let unused = unused();
        if unused {
            if self.newest.load().is_some() {
                self.newest.store(None);
            }
            feed.in_step = false;
            feed.passed_over = false;
        }
        unused
    }

    /// Keeps the newest snapshot of `feed` at hand, behind `tell`, which
    /// is handed it first: a decision reads no report of it in the
    /// engine's snapshot until `tell` has ended. The borrow and the store
    /// each stand under the channel's lock, and the telling between them
    /// stands outside it: a telling may wait for a document that comes in
    /// force ([`InProcess::apply`]), which takes that lock itself. The
    /// task's step on the channel lasts from the borrow to the store, or
    /// from its taking of a channel it did not follow before
    /// ([`Self::handed_past`]) to that store. A document that comes in
    /// force inside it is handed no snapshot
    /// ([`Self::put_in_force`]): it reads the cell as it stands, and this
    /// call's snapshot from the store on. So the cell never holds a newer
    /// snapshot than the one the task tells. A request of such a document
    /// may have read no report inside the step, and the telling may have
    /// read the document that stood. So the task tells the snapshot once
    /// more behind its store, by `again`, which is also handed a question:
    /// whether that snapshot is still the channel's newest. `again` asks
    /// it under the lock that a request's read of a snapshot takes, and
    /// answers whether it told. Where the snapshot is the newest, no
    /// report that the load limits of the document in force hold was
    /// published behind it: every worker of theirs takes its report of the
    /// task's snapshot, whatever report it holds, and their waiting
    /// tickets are woken. Where a later snapshot stands on the channel
    /// nothing is told once more: a request may have given that one
    /// already. The telling stays owed. The task's next step, which that
    /// publication calls, keeps the later snapshot and tells it once more
    /// in its turn: a load limit's own read at a publication passes over
    /// a report whose sample instant it holds, and this telling does not.
    /// No stage is told again. Where the task has no channel the step
    /// ends with nothing kept.
    fn keep(
        &self,
        feed: Option<&mut LoadReceiver>,
        tell: impl FnOnce(&LoadSnapshot),
        again: impl FnOnce(&LoadSnapshot, &dyn Fn() -> bool) -> bool,
    ) {
        let Some(feed) = feed else {
            let mut handed = self.feed.lock();
            handed.in_step = false;
            handed.passed_over = false;
            return;
        };
        let newest = {
            let mut handed = self.feed.lock();
            handed.in_step = true;
            Arc::clone(&feed.borrow_and_update())
        };
        tell(&newest);
        let passed_over = {
            let mut handed = self.feed.lock();
            handed.in_step = false;
            self.newest.store(Some(Arc::clone(&newest)));
            let passed_over = handed.passed_over;
            handed.passed_over = false;
            passed_over
        };
        if passed_over && !again(&newest, &|| Arc::ptr_eq(&feed.borrow(), &newest)) {
            // A later snapshot stands on the channel: the telling is owed
            // at the step that keeps it.
            self.feed.lock().passed_over = true;
        }
    }
}

/// The snapshot one decision reads, held for as long as the decision reads
/// it ([`Loaded::loads_read`]).
pub(super) enum LoadsRead<'a> {
    /// The snapshot the request gives.
    Given(&'a Arc<LoadSnapshot>),
    /// The engine's newest, read where the request gives none.
    Kept(Option<Guard<Option<Arc<LoadSnapshot>>>>),
}

impl LoadsRead<'_> {
    /// The snapshot: none where the request gives none and the engine
    /// keeps none at hand.
    #[inline]
    pub(super) fn snapshot(&self) -> Option<&Arc<LoadSnapshot>> {
        match self {
            Self::Given(given) => Some(given),
            Self::Kept(kept) => kept.as_ref().and_then(|newest| newest.as_ref()),
        }
    }
}

/// The load monitor's next publication on `feed`: `false` where the monitor
/// ended. Never ready with no channel.
async fn published(feed: Option<&mut LoadReceiver>) -> bool {
    match feed {
        Some(feed) => feed.changed().await.is_ok(),
        None => pending().await,
    }
}

impl InProcess {
    /// Hands the engine its host's load channel: its load monitor's
    /// subscription. A host hands it at its start, and again where it
    /// builds another monitor: a channel ends with its monitor. Of two
    /// hand-overs the newest stands: a later one replaces the one before.
    /// The engine keeps the channel whatever its document, so a document
    /// put in force later reads it ([`Self::apply`]). What the task does
    /// with it is read of the document in force. Under a document that
    /// reads no load report
    /// ([`Needs::loads`](crate::document::spec::Needs::loads)) and no named
    /// signal
    /// ([`Needs::signal_cells`](crate::document::spec::Needs::signal_cells))
    /// the task keeps a snapshot only for the stages that keep reports
    /// ([`Lifecycle::keeps_loads`]), which it tells them ([`Self::run`]),
    /// and none where the document has no such stage. No decision under
    /// such a document reads a report. A document that reads load
    /// reports, put in force behind it, finds a snapshot at hand from its
    /// first decision: the one the task kept, or the channel's newest
    /// where the task kept none ([`Self::apply`]). A named
    /// signal's values stand in the same reports, so a document that reads
    /// one reads the channel as one that reads a report does.
    ///
    /// The engine's task reads the channel ([`Self::run`]). A decision
    /// reads the snapshot its request gives where it gives one
    /// ([`RequestMaker::loads`]), and
    /// the newest the task keeps at hand otherwise: a single request's, a
    /// pair's first, and a pair's decode decided again.
    pub fn set_loads(&self, loads: LoadReceiver) {
        let mut feed = self.loads.feed.lock();
        feed.count += 1;
        feed.channel = Some(loads);
        // The task follows the channel from its next upkeep on: until
        // then no document is handed a snapshot of it. A step of the task
        // on the channel before ends by itself, so `in_step` stays.
        feed.followed = false;
    }

    /// The engine's own task: what its host no longer does by hand. The
    /// host spawns it once, at its start, on a runtime whose timer is
    /// enabled, and it runs for as long as the engine stands.
    ///
    /// Its first upkeep runs at its first poll, and each later one a
    /// second behind the one before. So what a host handed ahead of the
    /// spawn is taken at that poll: a host relies on the registry it
    /// handed and on its load channel once the task has been polled once.
    ///
    /// - The upkeep once a second ([`DecisionEngine::sweep`]), dated at its
    ///   run by the runtime's clock. A task that was not run for a while
    ///   runs it once for the seconds it missed. A panic in it is held and
    ///   counted ([`Self::upkeep_faults`]): the task goes on.
    /// - The newest load snapshot kept at hand: read from the host's
    ///   channel at the first upkeep behind its hand-over, so within a
    ///   second of it, and swapped when the load monitor publishes one.
    ///   Until that upkeep, and for an engine handed no channel, a
    ///   decision whose request gives no snapshot reads no report. The
    ///   channel is taken again at the first upkeep behind a new document
    ///   ([`Self::apply`]). A decision ahead of that upkeep reads the
    ///   snapshot the task kept last. Where the task kept none, the
    ///   document's call put the channel's newest at hand.
    ///   A monitor that ended leaves its last snapshot standing until
    ///   another is handed.
    /// - Each worker's new load report told to the stages that keep them
    ///   ([`Lifecycle::keeps_loads`]), ahead of the snapshot that holds it
    ///   being kept at hand: for the workers the task told them as joined,
    ///   under the id of the join, where the report's sample instant is
    ///   not the one last told of the worker. A telling hears the
    ///   registry's words that stand ready first. A worker told as joined
    ///   behind a snapshot is told its report at the next one. A whole read
    ///   that a panic of the host's own code put off to a later upkeep
    ///   tells its workers the snapshot at hand at that upkeep. The channel
    ///   keeps one snapshot, so of two reports of one worker the task took
    ///   no snapshot between, the earlier is told to no stage. A request
    ///   that gives a snapshot of its own can show its decision a report
    ///   ahead of the telling. So can a document that reads load reports
    ///   and comes in force where the task keeps no snapshot: its call puts
    ///   the channel's newest at hand untold, and its stages that keep
    ///   reports hear it at the task's next upkeep. A stage's panic at a
    ///   report, and a report's
    ///   conversion that panics, are held and counted
    ///   ([`Self::upkeep_faults`]): that report counts as told, for that
    ///   stage or for all, and the task goes on. A stage that waits at a
    ///   report holds back the task's other work.
    /// - A worker that joined or was removed told to the document's
    ///   stages, by the events of the registry the host handed
    ///   ([`Self::set_registry`]) and under the id the host states of the
    ///   worker: followed from the first upkeep behind the hand-over, so
    ///   within a second of it, with the workers that stand then told as
    ///   joined. The registry is read whole again where its channel
    ///   dropped events or closed, and at the first upkeep behind a new
    ///   document. A panic of the host's own code in the
    ///   follow is held and counted ([`Self::upkeep_faults`]): the task
    ///   goes on, and reads the registry whole again at its next upkeep.
    /// - The cells of a model's worker lists filled ahead of the model's
    ///   requests, for an engine handed its program's lists
    ///   ([`Self::set_lists`]): behind the registry's words of membership,
    ///   and behind each whole read of the registry. A panic in a fill is
    ///   held and counted ([`Self::upkeep_faults`]): the task goes on to
    ///   the next list, and a list it did not fill is filled at its first
    ///   ask.
    pub async fn run(&self) {
        self.run_with(|now| self.sweep(now)).await;
    }

    /// How many steps of the engine's own task panicked ([`Self::run`]): a
    /// run of the upkeep, a step of the registry's follow in the host's own
    /// code, a stage's hearing of a load report, a report's conversion for
    /// the stages, or a fill of worker lists' cells ahead of their
    /// requests. Each was held, and the task went on. A run of the upkeep
    /// at the tick of a host that spawns no task of the engine is held
    /// and counted with them, and so is that host's read of a load
    /// snapshot for an admission's load limits. While the upkeep's
    /// panics raise the count it does not run whole: session keys past
    /// their end can stay on file, though every request is still answered.
    /// While the follow's raise it, a join whose answer of the host
    /// panicked is lost until a whole read of the registry succeeds. A
    /// removal asks the host nothing ahead of its telling and is still
    /// told. A host whose code panics at one worker every time fails every
    /// whole read. A stage that panics at a load report keeps of it what it
    /// wrote ahead of the panic, and a report whose conversion panics is
    /// told to no stage. A list whose fill panics is left to its first ask,
    /// and a panic of the program's own code where it hands a model's lists
    /// leaves the lists it had not handed to theirs.
    #[must_use]
    pub fn upkeep_faults(&self) -> u64 {
        self.held.upkeep.load(Ordering::Relaxed)
    }

    /// One step of the engine's task under the task's catch: `None` where
    /// it panicked. The panic is held and counted
    /// ([`Self::upkeep_faults`]), and the task goes on.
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

    /// The engine's upkeep at `now` under the task's catch
    /// ([`Self::held`]), for a host that spawns no task of the engine and
    /// runs the upkeep at a tick of its own. A panic in it is held and
    /// counted ([`Self::upkeep_faults`]): the host's tick goes on.
    pub(crate) fn upkeep(&self, now: Instant) {
        let _swept = self.held(|| self.sweep(now));
    }

    /// A load snapshot at `now` under the task's catch ([`Self::held`]):
    /// what an admission that is on reads of `loads`
    /// ([`Self::admitted_loads`]). It is for a host that spawns no task of
    /// the engine and reads its load monitor's channel itself. A panic in
    /// it is held and counted ([`Self::upkeep_faults`]): the host's read
    /// goes on.
    pub(crate) fn reported(&self, loads: &LoadSnapshot, now: Instant) {
        let _restated = self.held(|| self.admitted_loads(loads, now));
    }

    /// The task's loop. `upkeep` is the step it runs once a second under
    /// a catch of its own: [`Self::run`] hands the engine's own.
    async fn run_with(&self, upkeep: impl Fn(Instant)) {
        // The first upkeep runs at this poll, below, and the first tick is
        // due a second behind it. A tick due at once still waits on the
        // runtime's timer: a host that spawned the task and yielded once
        // would decide ahead of it.
        let mut tick = time::interval_at(time::Instant::now() + UPKEEP, UPKEEP);
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        // The host's channel while its monitor publishes, and the count of
        // the hand-over it came with.
        let (mut taken, mut feed) = (0, None);
        // The follow of the host's registry, once it is handed.
        let mut members = None;
        // The named values of the report a telling tells, one row.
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

    /// Keeps the channel's newest snapshot and tells it to the stages that
    /// keep reports, where the document in force has a use for it
    /// ([`Self::uses_loads`]). Under any other document the task keeps no
    /// snapshot: it lets the one it kept before go. It reads the document
    /// for that under the lock a document comes in force under
    /// ([`Loads::let_go`]), so a document that reads load reports and
    /// comes in force beside this call keeps the snapshot it found or was
    /// handed.
    /// `told` is the row a telling states a report's named values in.
    fn keep_loads(
        &self,
        members: &mut Option<Follow>,
        told: &mut SignalCells,
        feed: Option<&mut LoadReceiver>,
    ) {
        if self.loads.let_go(|| !self.uses_loads()) {
            return;
        }
        let tell = |newest: &_| self.tell_loads(members, told, newest);
        let again =
            |newest: &_, standing: &dyn Fn() -> bool| self.tell_loads_again(newest, standing);
        self.loads.keep(feed, tell, again);
    }

    /// Whether the document in force has a use for a load snapshot: it
    /// reads a load report or a named signal, or a stage of it keeps
    /// reports.
    fn uses_loads(&self) -> bool {
        let document = self.document.load();
        document.reads_loads || document.spec.engine().keeps_loads()
    }

    /// One upkeep of the task, at its first poll and then once a second:
    /// `upkeep` under a catch of its own, then what the host handed since
    /// the upkeep before. That is the follow of the registry the host
    /// handed ([`Self::follow_registry`]), then the host's load channel,
    /// where it handed one the task has not taken: `taken` counts the
    /// hand-over `feed` came with. The hand-over is read ahead of the
    /// follow and told behind it: a new document owes its whole read of
    /// the registry ahead of its hand-over ([`Self::apply`]), so a
    /// hand-over the step reads finds that read made by its telling,
    /// whenever the document came in. Where a program's own code panicked
    /// in that read, the hand-over was told ahead of it: an upkeep behind
    /// one that owed the read and did not make it tells the snapshot at
    /// hand, so the workers the read tells as joined hear their reports at
    /// its upkeep and not at the monitor's next publication. `told` is the
    /// row the task keeps for the named values of the report a telling
    /// tells.
    fn step(
        &self,
        upkeep: &impl Fn(Instant),
        members: &mut Option<Follow>,
        told: &mut SignalCells,
        taken: &mut u64,
        feed: &mut Option<LoadReceiver>,
    ) {
        // Dated at this run, not at the second its tick was due.
        let now = time::Instant::now().into_std();
        let _swept = self.held(|| upkeep(now));
        let handed = self.loads.handed_past(*taken);
        // Ahead of a hand-over's telling: it tells the reports of the
        // workers the follow told as joined.
        let again = self.follow_registry(members);
        if let Some(handed) = handed {
            (*taken, *feed) = handed;
            self.keep_loads(members, told, feed.as_mut());
        } else if again {
            if let Some(newest) = self.loads.newest.load_full() {
                self.tell_loads(members, told, &newest);
            }
        }
    }
}

impl Loaded<'_, '_> {
    /// The snapshot a made request's decision reads, held for the
    /// decision ([`LoadsRead`]): the one the request gives where it gives
    /// one. Otherwise the newest the task keeps at hand, where the
    /// decision's document reads a load report or a named signal, and none
    /// under any other document. A single request's decision, a pair's
    /// first and a pair's decode decided again all read theirs here.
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
