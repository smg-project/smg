//! Tells the stages that keep load reports each joined worker's new report. Of two reports with no
//! snapshot taken between, the earlier is told to no stage.

use std::{
    mem,
    sync::{atomic::Ordering, Arc},
    time::Instant,
};

use smg_worker::{identity::basic::Worker, load::state::LoadSnapshot};

use super::{
    document::InForce,
    membership::{Follow, Joined},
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

type RankEnd = ((WorkerId, u16), u64, u64);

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
        let mut standing = None;
        let (cursor, generation) = (newest.cursor(), document.spec.generation());
        let full =
            follow.tell_all || (counts && follow.told_gen != generation) || follow.needs_index();
        if !full {
            let delta = newest.changed_since(follow.told_cursor);
            if let Some(urls) = delta.and_then(|c| self.delta_objects(follow, c)) {
                let pending = mem::take(&mut follow.untold);
                for object in pending.iter().chain(&urls) {
                    if !follow.untold.contains(object) {
                        if let Some((id, w)) =
                            self.joined_object(follow, object, &mut standing, !counts)
                        {
                            if counts {
                                let _ = self.held(|| {
                                    self.tell_ended_one(
                                        &document,
                                        id,
                                        w.0.as_ref(),
                                        w.1.as_ref(),
                                        newest,
                                    );
                                });
                            }
                            if keeps {
                                self.tell_one(&document, id, w, newest, cells);
                            }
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
            if counts {
                let _ = self.held(|| {
                    self.tell_ended_one(
                        &document,
                        id,
                        worker.0.as_ref(),
                        worker.1.as_ref(),
                        newest,
                    );
                });
            }
            if keeps {
                self.tell_one(&document, id, worker, newest, cells);
            }
        });
        follow.told_cursor = cursor;
        follow.told_gen = generation;
    }

    fn tell_one(
        &self,
        document: &InForce,
        id: WorkerId,
        worker: Joined<'_>,
        newest: &LoadSnapshot,
        cells: &mut SignalCells,
    ) {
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
        self.held(move || {
            let spec = &worker.0.metadata().spec;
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
            for (count, delay) in doc.spec.engine().counting_ended() {
                count.reported((id, stated_rank(sp)), p, || s, (g, delay), told);
            }
        }
    }

    pub(super) fn tell_ended(&self, doc: &InForce, snap: &LoadSnapshot) {
        if let Some(reg) = self.members.get() {
            for (obj, w) in reg.standing() {
                let id = reg.facts_of(&w).id_or(worker_id(w.as_ref()));
                let src = reg
                    .load_source(&obj, &w)
                    .unwrap_or_else(|| Some(Arc::clone(&w)));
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
        worker: Option<&dyn Worker>,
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
    pub(crate) fn record_ended(&self, w: Option<&dyn Worker>, end: RankEnd) {
        let doc = self.in_force();
        self.record_ended_under(&doc, w, true, end);
    }

    #[cold]
    fn record_ended_under(
        &self,
        doc: &InForce,
        w: Option<&dyn Worker>,
        fallback: bool,
        (rank, sent, ended): RankEnd,
    ) {
        if !doc.counts_ended {
            return;
        }
        self.word_caught(|| {
            let owned = (w.is_none() && fallback)
                .then(|| self.members.object_of(rank.0))
                .flatten();
            let worker = w.or(owned.as_deref());
            let row = worker.and_then(|w| {
                self.loads.with_latest(|snap| {
                    let (p, t, c) = snap.scored_coverage_for(w)?;
                    let sp = &w.metadata().spec;
                    let s = self.sample_at(stated_ranks(sp), c);
                    (stated_rank(sp) == rank.1).then(|| ((p, self.clock.micros(t)), s))
                })
            });
            let g = doc.spec.generation();
            let (latest, s) = row.map_or((None, 0), |(l, s)| (Some(l), s));
            for (count, delay) in doc.spec.engine().counting_ended() {
                count.completed(rank, (sent, ended), (g, delay), latest, || s);
            }
        });
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/told_loads/tests.rs"]
mod tests;
