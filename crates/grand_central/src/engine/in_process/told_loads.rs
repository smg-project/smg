//! Tells the stages that keep load reports each joined worker's new report. Of two reports with no
//! snapshot taken between, the earlier is told to no stage.

#[cfg(feature = "controller")]
use std::{collections::VecDeque, fmt, sync::atomic::AtomicU64, thread::ThreadId};
use std::{
    mem,
    sync::{atomic::Ordering, Arc},
    time::Instant,
};

#[cfg(feature = "controller")]
use parking_lot::{Condvar, Mutex, MutexGuard};
#[cfg(feature = "controller")]
use rustc_hash::FxHashMap;
use smg_worker::{identity::basic::Worker, load::state::LoadSnapshot, worker::WorkerLoadResponse};
#[cfg(feature = "controller")]
use tokio::sync::watch;

#[cfg(feature = "controller")]
use super::Loaded;
use super::{
    document::InForce,
    membership::{Follow, Joined},
    InProcess,
};
use crate::{
    engine::{
        records::{stated_rank, stated_ranks, stated_report, stated_role, stated_signals},
        view::WorkerId,
    },
    load::{load_report::report_samples, ReportSignals, SignalCells},
    stages::Lifecycle,
    tracking::lease::Signal,
};
#[cfg(feature = "controller")]
use crate::{load::load_report::ReportSample, tracking::lease::Membership};

impl InProcess {
    /// Tells the stages each joined worker's new report before keeping `newest`.
    pub(super) fn tell_loads(
        &self,
        members: &mut Option<Follow>,
        cells: &mut SignalCells,
        newest: &Arc<LoadSnapshot>,
    ) {
        let document = self.document.load();
        let engine = document.spec.engine();
        // The load limits of an admission that is on read the snapshot first, under the task's
        // catch: each worker's new report restates its part ([`Self::admitted_loads`]).
        if engine.admitted().is_some() {
            let now = tokio::time::Instant::now().into_std();
            let _restated = self.held(|| self.admitted_loads(newest, now));
        }
        if self.has_overflow_pools.load(Ordering::Acquire) {
            self.sync_overflow_pools(newest);
        }
        let (keeps, counts) = (engine.keeps_loads(), document.counts_ended);
        if !keeps && !counts {
            return;
        }
        self.follow_so_far(members);
        let Some(follow) = members.as_mut() else {
            return;
        };
        let mut standing = None;
        let cursor = newest.cursor();
        let generation = document.spec.generation();
        if !follow.tell_all && (!counts || follow.told_gen == Some(generation)) {
            let delta = newest.changed_since(follow.told_cursor);
            if let Some(urls) = delta.and_then(|c| self.delta_objects(follow, c)) {
                let pending = mem::take(&mut follow.untold);
                for object in pending.iter().chain(&urls) {
                    if !follow.untold.contains(object) {
                        if let Some((id, w)) =
                            self.joined_object(follow, object, &mut standing, !counts)
                        {
                            self.tell_one(&document, id, w, newest, cells, (counts, keeps));
                        }
                    }
                }
                if !follow.tell_all {
                    follow.told_cursor = cursor;
                    follow.told_gen = counts.then_some(generation);
                    return;
                }
            }
        }
        follow.tell_all = false;
        follow.untold.clear();
        self.for_each_joined(follow, &mut standing, !counts, |id, worker| {
            self.tell_one(&document, id, worker, newest, cells, (counts, keeps));
        });
        follow.told_cursor = cursor;
        follow.told_gen = counts.then_some(generation);
    }

    fn tell_one(
        &self,
        document: &InForce,
        id: WorkerId,
        worker: Joined<'_>,
        newest: &LoadSnapshot,
        cells: &mut SignalCells,
        (counts, keeps): (bool, bool),
    ) {
        if counts {
            let _ = self.held(|| {
                self.tell_ended_one(document, id, worker.0.as_ref(), worker.1.as_ref(), newest);
            });
        }
        if !keeps {
            return;
        }
        let Some(report) = self.new_report(document, id, worker, newest, cells) else {
            return;
        };
        document.spec.engine().tell_loads(|tell| {
            self.held(|| tell(&report));
        });
    }

    /// A panic in conversion counts as a fault and the report counts as told, though no stage hears
    /// it.
    fn new_report<'c>(
        &self,
        document: &InForce,
        id: WorkerId,
        worker: Joined<'_>,
        newest: &LoadSnapshot,
        cells: &'c mut SignalCells,
    ) -> Option<Signal<'c>> {
        let told = worker.2?;
        let (report, sampled_at, revision, rank_fresh_at) = self.held(|| {
            let (r, at, _, fresh) = newest.report_fresh_for_worker(&worker.1)?;
            Some((r, at, newest.update_with_revision_for(&worker.1)?.1, fresh))
        })??;
        if !report_samples(report, sampled_at, revision, &mut told.borrow_mut()) {
            return None;
        }
        self.build_report(
            document,
            id,
            worker.0.as_ref(),
            (report, sampled_at, rank_fresh_at),
            cells,
        )
    }

    fn build_report<'c>(
        &self,
        document: &InForce,
        id: WorkerId,
        worker: &dyn Worker,
        (report, sampled_at, rank_fresh_at): (
            &WorkerLoadResponse,
            Instant,
            Option<&[Option<Instant>]>,
        ),
        cells: &'c mut SignalCells,
    ) -> Option<Signal<'c>> {
        self.held(move || {
            let spec = &worker.metadata().spec;
            let clock = &self.clock;
            let (row, at) = stated_report(report, sampled_at, stated_role(spec), clock);
            let signals = if document.keepers_read_signals {
                let columns = document.spec.signal_columns();
                stated_signals(
                    report,
                    (sampled_at, rank_fresh_at),
                    stated_ranks(spec),
                    columns,
                    clock,
                    cells,
                )
            } else {
                ReportSignals::NONE
            };
            Signal::load(id, stated_rank(spec), row, at).with_signals(signals)
        })
    }

    pub(super) fn advance_latest_sample(&self, sample_micros: u64) {
        if sample_micros > self.loads.latest_sample.load(Ordering::Relaxed) {
            self.loads
                .latest_sample
                .fetch_max(sample_micros, Ordering::Release);
        }
    }

    fn sample_at(&self, min_ranks: usize, coverage: Option<(usize, Instant)>) -> u64 {
        let Some((ranks, at)) = coverage else {
            return 0;
        };
        if ranks < min_ranks {
            return 0;
        }
        let sample_micros = self.clock.micros(at);
        self.advance_latest_sample(sample_micros);
        sample_micros
    }

    fn tell_ended_one(
        &self,
        document: &InForce,
        id: WorkerId,
        worker: &dyn Worker,
        source: &dyn Worker,
        snapshot: &LoadSnapshot,
    ) {
        if let Some((publication, published_at, coverage)) = snapshot.scored_coverage_for(source) {
            let spec = &worker.metadata().spec;
            let generation = document.spec.generation();
            let sampled = self.sample_at(stated_ranks(spec), coverage);
            let told_micros = self.clock.micros(published_at);
            for (count, delay) in document.spec.engine().counting_ended() {
                count.reported(
                    (id, stated_rank(spec)),
                    publication,
                    || sampled,
                    (generation, delay),
                    told_micros,
                );
            }
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn clear_kept_loads(&self) {
        self.loads.clear_kept();
    }

    /// Permanently retires an engine that has left the world and will never be applied again,
    /// invalidating every [`Loaded`] handle (`still_in_force` stays false) and clearing kept loads.
    #[cfg(feature = "controller")]
    pub(crate) fn retire(&self) {
        self.applied.store(0, Ordering::Release);
        self.loads.clear_kept();
    }
}

#[cfg(feature = "controller")]
#[derive(Clone)]
pub(crate) enum RevisionChange {
    Set(WorkerId, u64),
    Replace {
        old: WorkerId,
        new: WorkerId,
        rev: u64,
    },
    Remove(WorkerId),
    Snapshot(Vec<(WorkerId, u64)>),
    None,
}

#[cfg(feature = "controller")]
#[derive(Clone)]
pub(crate) struct GenNotify(Arc<watch::Sender<u64>>, Option<Arc<AtomicU64>>);

#[cfg(feature = "controller")]
impl GenNotify {
    pub(crate) fn new(tx: Arc<watch::Sender<u64>>, n: u64) -> Self {
        Self(tx, (n > 1).then(|| Arc::new(AtomicU64::new(n))))
    }

    pub(crate) fn finish(self, g: u64) {
        if self.1.is_none_or(|n| n.fetch_sub(1, Ordering::AcqRel) == 1) {
            self.0
                .send_if_modified(|c| (g > *c).then(|| *c = g).is_some());
        }
    }
}

#[cfg(feature = "controller")]
enum OwnedMembership {
    Added(WorkerId),
    Removed(WorkerId),
    Replaced { old: WorkerId, new: WorkerId },
    Relabelled(WorkerId),
    Resized(WorkerId),
    Left { id: WorkerId, models: Vec<String> },
    Snapshot(Vec<WorkerId>),
}

#[cfg(feature = "controller")]
impl OwnedMembership {
    fn from_ref(change: &Membership<'_>) -> Self {
        match *change {
            Membership::Added(id) => Self::Added(id),
            Membership::Removed(id) => Self::Removed(id),
            Membership::Replaced { old, new } => Self::Replaced { old, new },
            Membership::Relabelled(id) => Self::Relabelled(id),
            Membership::Resized(id) => Self::Resized(id),
            Membership::Left { id, models } => Self::Left {
                id,
                models: models.to_vec(),
            },
            Membership::Snapshot(ids) => Self::Snapshot(ids.to_vec()),
        }
    }

    fn as_ref(&self) -> Membership<'_> {
        match self {
            Self::Added(id) => Membership::Added(*id),
            Self::Removed(id) => Membership::Removed(*id),
            Self::Replaced { old, new } => Membership::replaced(*old, *new),
            Self::Relabelled(id) => Membership::Relabelled(*id),
            Self::Resized(id) => Membership::Resized(*id),
            Self::Left { id, models } => Membership::left(*id, models),
            Self::Snapshot(ids) => Membership::Snapshot(ids),
        }
    }
}

#[cfg(feature = "controller")]
enum KeeperWork {
    Membership {
        document: Arc<InForce>,
        change: OwnedMembership,
    },
    BuiltNew {
        document: Arc<InForce>,
        members: Vec<WorkerId>,
        generation: u64,
        notify: Option<GenNotify>,
    },
}

#[cfg(feature = "controller")]
#[derive(Default)]
struct KeeperState {
    queue: VecDeque<KeeperWork>,
    revisions: FxHashMap<WorkerId, u64>,
    draining: Option<ThreadId>,
    enqueued: u64,
    completed: u64,
}

#[cfg(feature = "controller")]
#[derive(Default)]
pub(super) struct KeeperDispatch {
    state: Mutex<KeeperState>,
    wake: Condvar,
    enqueued: AtomicU64,
    completed: AtomicU64,
}

#[cfg(feature = "controller")]
impl fmt::Debug for KeeperDispatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeeperDispatch")
            .field("enqueued", &self.enqueued.load(Ordering::Relaxed))
            .field("completed", &self.completed.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "controller")]
struct DrainSlot<'a> {
    dispatch: &'a KeeperDispatch,
    counted: bool,
}

#[cfg(feature = "controller")]
impl Drop for DrainSlot<'_> {
    fn drop(&mut self) {
        let mut state = self.dispatch.state.lock();
        if self.counted {
            state.completed += 1;
            self.dispatch
                .completed
                .store(state.completed, Ordering::Release);
        }
        state.draining = None;
        self.dispatch.wake.notify_all();
    }
}

#[cfg(feature = "controller")]
fn apply_revision_change(revisions: &mut FxHashMap<WorkerId, u64>, change: RevisionChange) {
    match change {
        RevisionChange::Set(id, rev) => {
            revisions.insert(id, rev);
        }
        RevisionChange::Replace { old, new, rev } => {
            revisions.remove(&old);
            revisions.insert(new, rev);
        }
        RevisionChange::Remove(id) => {
            revisions.remove(&id);
            shrink_revisions(revisions);
        }
        RevisionChange::Snapshot(rows) => {
            revisions.clear();
            revisions.extend(rows);
            shrink_revisions(revisions);
        }
        RevisionChange::None => {}
    }
}

#[cfg(feature = "controller")]
fn shrink_revisions(revisions: &mut FxHashMap<WorkerId, u64>) {
    let len = revisions.len();
    if revisions.capacity() > len.saturating_mul(4).saturating_add(64) {
        revisions.shrink_to(len.saturating_mul(2));
    }
}

#[cfg(feature = "controller")]
fn run_keeper_work(engine: &InProcess, work: KeeperWork) {
    match work {
        KeeperWork::Membership { document, change } => {
            let word = change.as_ref();
            engine.word_caught(|| document.spec.engine().membership_keepers(&word));
        }
        KeeperWork::BuiltNew {
            document,
            members,
            generation,
            notify,
        } => {
            let own = document.spec.generation();
            let new = document.spec.engine().hearing(|made| made == own);
            let word = Membership::Snapshot(&members);
            engine.word_caught(|| new.membership_keepers(&word));
            if let Some(notify) = notify {
                notify.finish(generation);
            }
        }
    }
}

#[cfg(feature = "controller")]
impl KeeperDispatch {
    pub(super) fn enqueue_membership(
        &self,
        document: Arc<InForce>,
        change: &Membership<'_>,
        rev: RevisionChange,
    ) {
        let mut state = self.state.lock();
        apply_revision_change(&mut state.revisions, rev);
        state.queue.push_back(KeeperWork::Membership {
            document,
            change: OwnedMembership::from_ref(change),
        });
        state.enqueued += 1;
        self.enqueued.store(state.enqueued, Ordering::Release);
    }

    pub(super) fn enqueue_built_new(
        &self,
        document: Arc<InForce>,
        members: Vec<WorkerId>,
        revisions: Vec<(WorkerId, u64)>,
        generation: u64,
        notify: Option<GenNotify>,
    ) {
        let mut state = self.state.lock();
        apply_revision_change(&mut state.revisions, RevisionChange::Snapshot(revisions));
        state.queue.push_back(KeeperWork::BuiltNew {
            document,
            members,
            generation,
            notify,
        });
        state.enqueued += 1;
        self.enqueued.store(state.enqueued, Ordering::Release);
    }

    pub(super) fn clear_revisions(&self) {
        let mut state = self.state.lock();
        state.revisions.clear();
        state.revisions.shrink_to_fit();
    }

    fn run_queued<'a>(
        &'a self,
        engine: &InProcess,
        mut state: MutexGuard<'a, KeeperState>,
        me: ThreadId,
    ) -> (MutexGuard<'a, KeeperState>, bool) {
        let Some(work) = state.queue.pop_front() else {
            return (state, false);
        };
        state.draining = Some(me);
        drop(state);
        let _slot = DrainSlot {
            dispatch: self,
            counted: true,
        };
        run_keeper_work(engine, work);
        drop(_slot);
        (self.state.lock(), true)
    }

    /// Runs queued keeper membership callbacks outside writer locks until work enqueued prior to
    /// entry has completed. Re-entrant calls on the draining thread return immediately so the
    /// outer loop drains the new work on unwind.
    pub(super) fn drain(&self, engine: &InProcess) {
        let target = self.enqueued.load(Ordering::Acquire);
        if self.completed.load(Ordering::Acquire) >= target {
            return;
        }
        let me = std::thread::current().id();
        let mut state = self.state.lock();
        let target = state.enqueued;
        let mut owned_pass = false;
        loop {
            if state.completed >= target && (!owned_pass || state.queue.is_empty()) {
                return;
            }
            if state.draining == Some(me) {
                return;
            }
            if state.draining.is_some() {
                self.wake.wait(&mut state);
                continue;
            }
            let ran;
            (state, ran) = self.run_queued(engine, state, me);
            if !ran {
                return;
            }
            owned_pass = true;
        }
    }

    pub(super) fn dispatch_load(
        &self,
        engine: &InProcess,
        still_live: impl FnOnce(&FxHashMap<WorkerId, u64>) -> bool,
        deliver: impl FnOnce(),
    ) -> bool {
        let me = std::thread::current().id();
        let mut state = self.state.lock();
        loop {
            if state.draining == Some(me) {
                return false;
            }
            if state.draining.is_some() {
                self.wake.wait(&mut state);
                continue;
            }
            if !state.queue.is_empty() {
                (state, _) = self.run_queued(engine, state, me);
                continue;
            }
            if !still_live(&state.revisions) {
                return false;
            }
            state.draining = Some(me);
            drop(state);
            let _slot = DrainSlot {
                dispatch: self,
                counted: false,
            };
            deliver();
            drop(_slot);
            state = self.state.lock();
            while state.draining.is_none() && !state.queue.is_empty() {
                (state, _) = self.run_queued(engine, state, me);
            }
            return true;
        }
    }
}

#[cfg(feature = "controller")]
impl Loaded<'_, '_> {
    /// Checks worker incarnation before deduplication, then serializes delivery with keeper
    /// membership notifications outside writer locks and revalidates via `still_live`.
    pub(crate) fn tell_load(
        self,
        (id, worker, newest): (WorkerId, &Arc<dyn Worker>, &LoadSnapshot),
        (told, cells): (&mut Vec<ReportSample>, &mut SignalCells),
        still_live: impl FnOnce(&FxHashMap<WorkerId, u64>) -> bool,
    ) -> bool {
        let Some((report, sampled_at, rank_fresh_at)) =
            newest.report_or_kept_fresh_for_worker(worker)
        else {
            return true;
        };
        let revision = newest
            .update_with_revision_for(worker)
            .map_or(0, |(_, rev, _)| rev);
        if !report_samples(report, sampled_at, revision, told) {
            return true;
        }
        self.object
            .keeper_dispatch
            .dispatch_load(self.object, still_live, || {
                if let Some(signal) = self.object.build_report(
                    self.document,
                    id,
                    worker.as_ref(),
                    (report, sampled_at, rank_fresh_at),
                    cells,
                ) {
                    self.document.spec.engine().tell_loads(|tell| {
                        self.object.held(|| tell(&signal));
                    });
                }
            })
    }

    pub(crate) fn keep_loads_if_reads(self, newest: &Arc<LoadSnapshot>, list_revision: u64) {
        if self.document.reads_loads {
            let generation = self.document.spec.generation();
            let current = || self.still_in_force();
            self.object
                .loads
                .keep_for(generation, list_revision, current, newest);
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/told_loads/tests.rs"]
mod tests;
