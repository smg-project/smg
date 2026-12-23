//! Tells the stages that keep load reports each joined worker's new report. Of two reports with no
//! snapshot taken between, the earlier is told to no stage.

#[cfg(feature = "controller")]
use std::{collections::VecDeque, fmt, sync::atomic::AtomicU64, thread::ThreadId};
use std::{
    mem, ptr,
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
    membership::{Follow, Joined, Samples, StandingCache},
    InProcess,
};
use crate::{
    engine::{
        decision_engine::HeldDecision,
        lease_events,
        records::{
            stated_rank, stated_ranks, stated_report, stated_role, stated_signals, worker_id,
        },
        view::WorkerId,
    },
    load::{load_report::report_samples, ReportSignals, SignalCells},
    stages::Lifecycle,
    tracking::lease::{Outcome, Side, Signal},
};
#[cfg(feature = "controller")]
use crate::{load::load_report::ReportSample, tracking::lease::Membership};

type RankEnd = ((WorkerId, u16), u64, u64);

#[inline(always)]
fn publisher_key(worker: &dyn Worker) -> u64 {
    ptr::from_ref(worker).cast::<()>().addr() as u64
}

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
            let now = super::clock_now();
            let _restated = self.held(|| self.admitted_loads(newest, now));
        }
        let (keeps, counts) = (engine.keeps_loads(), document.counts_ended);
        if !keeps && !counts {
            return;
        }
        self.follow_so_far(members);
        let Some(follow) = members.as_mut() else {
            if counts {
                let _told = self.held(|| self.tell_ended(&document, newest));
            }
            return;
        };
        let mut standing = StandingCache::new(self);
        let (cursor, generation) = (newest.cursor(), document.spec.generation());
        let full = follow.tell_all || (counts && follow.told_gen != generation);
        if !full {
            let delta = newest.changed_since(follow.told_cursor);
            if let Some(urls) = delta.and_then(|c| self.delta_objects(follow, c)) {
                let pending = mem::take(&mut follow.untold);
                for object in pending.iter().chain(&urls) {
                    if !follow.untold.contains(object) {
                        if let Some((id, w)) =
                            self.joined_object(follow, object, &mut standing, !counts)
                        {
                            self.tell_joined(&document, id, w, newest, cells, (counts, keeps));
                        }
                    }
                }
                if !follow.tell_all {
                    follow.told_cursor = cursor;
                    follow.told_gen = generation;
                    return;
                }
            }
        }
        follow.tell_all = false;
        follow.untold.clear();
        self.for_each_joined(follow, &mut standing, !counts, |id, worker| {
            self.tell_joined(&document, id, worker, newest, cells, (counts, keeps));
        });
        follow.told_cursor = cursor;
        follow.told_gen = generation;
    }

    fn tell_joined(
        &self,
        document: &InForce,
        id: WorkerId,
        (worker, source, told): Joined<'_>,
        newest: &LoadSnapshot,
        cells: &mut SignalCells,
        (counts, keeps): (bool, bool),
    ) {
        if counts {
            let _ = self.held(|| {
                self.tell_ended_one(document, id, worker.as_ref(), source.as_ref(), newest);
            });
        }
        let report = keeps
            .then(|| {
                self.new_report(
                    document,
                    id,
                    (worker.as_ref(), &source, told),
                    newest,
                    cells,
                )
            })
            .flatten();
        self.drop_worker(worker);
        self.drop_worker(source);
        if let Some(report) = report {
            document.spec.engine().tell_loads(|tell| {
                self.held(|| tell(&report));
            });
        }
    }

    /// A panic in conversion counts as a fault and the report counts as told, though no stage hears
    /// it.
    fn new_report<'c>(
        &self,
        document: &InForce,
        id: WorkerId,
        (worker, source, told): (&dyn Worker, &Arc<dyn Worker>, Option<&Samples>),
        newest: &LoadSnapshot,
        cells: &'c mut SignalCells,
    ) -> Option<Signal<'c>> {
        let told = told?;
        let (report, sampled_at, revision, rank_fresh_at) = self.held(|| {
            let (r, at, _, fresh) = newest.report_fresh_for_worker(source)?;
            Some((r, at, newest.update_with_revision_for(source)?.1, fresh))
        })??;
        if !report_samples(report, sampled_at, revision, &mut told.borrow_mut()) {
            return None;
        }
        self.build_report(
            document,
            id,
            worker,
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

    pub(super) fn advance_latest_sample(&self, s: u64) {
        if s > self.loads.latest_sample.load(Ordering::Relaxed) {
            self.loads.latest_sample.fetch_max(s, Ordering::Release);
        }
    }

    fn sample_at(&self, min: usize, c: Option<(usize, Instant)>) -> u64 {
        c.filter(|&(n, _)| n >= min).map_or(0, |(_, t)| {
            let s = self.clock.micros(t);
            self.advance_latest_sample(s);
            s
        })
    }

    fn tell_ended_one(
        &self,
        doc: &InForce,
        id: WorkerId,
        w: &dyn Worker,
        source: &dyn Worker,
        snap: &LoadSnapshot,
    ) {
        if let Some((p, at, c)) = snap.scored_coverage_for(source) {
            let (sp, g) = (&w.metadata().spec, doc.spec.generation());
            let (s, told) = (self.sample_at(stated_ranks(sp), c), self.clock.micros(at));
            let publisher = publisher_key(source);
            for (count, delay) in doc.spec.engine().counting_ended() {
                count.reported_by(
                    (id, stated_rank(sp)),
                    (p, publisher),
                    || s,
                    (g, delay),
                    told,
                );
            }
        }
    }

    pub(super) fn tell_ended(&self, doc: &InForce, snap: &LoadSnapshot) {
        if let Some(reg) = self.members.get() {
            for (obj, w) in reg.standing() {
                let id = reg.facts_of(&w).id_or(worker_id(w.as_ref()));
                let src = match reg.load_source(&obj, &w) {
                    Some(src) => {
                        self.members.note_load_source();
                        src
                    }
                    None => Some(Arc::clone(&w)),
                };
                if let Some(src) = src {
                    self.tell_ended_one(doc, id, w.as_ref(), src.as_ref(), snap);
                }
            }
        } else if let Some(at) = snap.latest_complete_at() {
            self.advance_latest_sample(self.clock.micros(at));
        }
    }

    pub(super) fn leased_completed(
        &self,
        doc: &InForce,
        worker: Option<&Arc<dyn Worker>>,
        fallback: bool,
        h: &HeldDecision<'_>,
        o: &Outcome,
        t: (u64, Instant),
    ) {
        let (side, rank) = match (h.lease.side, o.side, h.target.pair) {
            (Side::Single, Side::Single | Side::Decode, _) => {
                (Side::Single, (h.target.id, h.target.dp_rank))
            }
            (Side::Prefill, Side::Decode, Some(p)) => {
                (Side::Decode, (p.decode_id, p.decode_dp_rank))
            }
            _ => return,
        };
        if (o.served == WorkerId(0) || o.served == rank.0)
            && lease_events::stages_hear(h.decision, side)
        {
            self.record_ended_under(doc, worker, fallback, (rank, t.0, self.clock.micros(t.1)));
        }
    }

    #[cold]
    pub(crate) fn record_ended(&self, w: Option<&Arc<dyn Worker>>, end: RankEnd) {
        let doc = self.in_force();
        self.record_ended_under(&doc, w, true, end);
    }

    fn load_source_for(
        &self,
        id: WorkerId,
        w: &Arc<dyn Worker>,
    ) -> Option<Option<Arc<dyn Worker>>> {
        let reg = self.members.get()?;
        let obj = self
            .members
            .object_id_of(id)
            .or_else(|| reg.id_by_url(w.url()).flatten())?;
        let src = reg.load_source(&obj, w)?;
        self.members.note_load_source();
        Some(src)
    }

    #[cold]
    fn record_ended_under(
        &self,
        doc: &InForce,
        w: Option<&Arc<dyn Worker>>,
        fallback: bool,
        (rank, sent, ended): RankEnd,
    ) {
        if !doc.counts_ended {
            return;
        }
        self.word_caught(|| {
            let owned = if let Some(worker) = w {
                if self.members.has_load_source() {
                    match self.load_source_for(rank.0, worker) {
                        Some(Some(src)) => Some(src),
                        Some(None) => return,
                        None => None,
                    }
                } else {
                    None
                }
            } else if fallback {
                let Some(src) = self.members.object_of(rank.0) else {
                    return;
                };
                Some(src)
            } else {
                return;
            };
            let mut late_source: Option<Arc<dyn Worker>> = None;
            let mut dead_source = false;
            let row = self.loads.with_latest(|snap| {
                let source = owned.as_deref().or_else(|| w.map(Arc::as_ref))?;
                let cov = match snap.scored_coverage_for(source) {
                    Some(cov) => Some(cov),
                    None if !self.members.has_load_source() => {
                        match w.and_then(|worker| self.load_source_for(rank.0, worker)) {
                            Some(Some(src)) => {
                                let cov = snap.scored_coverage_for(src.as_ref());
                                late_source = Some(src);
                                cov
                            }
                            Some(None) => {
                                dead_source = true;
                                None
                            }
                            None => None,
                        }
                    }
                    None => None,
                }?;
                let spec_worker = w
                    .map(Arc::as_ref)
                    .or(late_source.as_deref())
                    .unwrap_or(source);
                let sp = &spec_worker.metadata().spec;
                let s = self.sample_at(stated_ranks(sp), cov.2);
                (stated_rank(sp) == rank.1).then(|| ((cov.0, self.clock.micros(cov.1)), s))
            });
            if dead_source {
                return;
            }
            let Some(source) = late_source
                .as_deref()
                .or(owned.as_deref())
                .or_else(|| w.map(Arc::as_ref))
            else {
                return;
            };
            let publisher = publisher_key(source);
            let g = doc.spec.generation();
            let (latest, s) = row.map_or((None, 0), |(l, s)| (Some(l), s));
            for (count, delay) in doc.spec.engine().counting_ended() {
                count.completed_by(rank, (sent, ended), (g, delay), latest, || s, publisher);
            }
        });
    }

    #[cfg(feature = "controller")]
    pub(crate) fn clear_kept_loads(&self) {
        self.loads.clear_kept();
    }
}

#[cfg(feature = "controller")]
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
        notify: Arc<watch::Sender<u64>>,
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
            notify.send_if_modified(|cur| {
                if generation > *cur {
                    *cur = generation;
                    true
                } else {
                    false
                }
            });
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
        notify: Arc<watch::Sender<u64>>,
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
            let current = || self.object.document.load().spec.generation() == generation;
            self.object
                .loads
                .keep_for(generation, list_revision, current, newest);
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/told_loads/tests.rs"]
mod tests;
