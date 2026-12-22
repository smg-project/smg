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
        records::{stated_rank, stated_ranks, stated_report, stated_signals, worker_id},
        view::WorkerId,
    },
    load::{load_report::report_samples, ReportSignals, SignalCells},
    stages::Lifecycle,
    tracking::lease::{Outcome, Side, Signal},
};

type RankEnd = ((WorkerId, u16), u64, Instant);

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
        if document.counts_ended {
            self.follow_so_far(members);
            let _told = self.held(|| self.tell_ended(&document, members.as_ref(), newest));
        }
        if !engine.keeps_loads() {
            return;
        }
        self.follow_so_far(members);
        let Some(follow) = members.as_mut() else {
            return;
        };
        let cursor = newest.cursor();
        if !follow.tell_all {
            if let Some(changed) = newest.changed_since(follow.told_cursor) {
                let pending = mem::take(&mut follow.untold);
                for object in &pending {
                    if let Some((id, worker)) = follow.joined_object(object) {
                        self.tell_one(&document, id, worker, newest, cells);
                    }
                }
                for url in changed {
                    for (id, worker) in follow.joined_at(url) {
                        self.tell_one(&document, id, worker, newest, cells);
                    }
                }
                follow.told_cursor = cursor;
                return;
            }
        }
        follow.tell_all = false;
        follow.untold.clear();
        for (id, worker) in follow.joined() {
            self.tell_one(&document, id, worker, newest, cells);
        }
        follow.told_cursor = cursor;
    }

    fn tell_one(
        &self,
        document: &InForce,
        id: WorkerId,
        worker: &Joined,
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
        worker: &Joined,
        newest: &LoadSnapshot,
        cells: &'c mut SignalCells,
    ) -> Option<Signal<'c>> {
        let (report, sampled_at) = newest.report(&worker.address)?;
        if !report_samples(report, sampled_at, &mut worker.told.borrow_mut()) {
            return None;
        }
        self.held(move || {
            let clock = &self.clock;
            let (row, sampled_at_micros) = stated_report(report, sampled_at, worker.role, clock);
            let signals = if document.keepers_read_signals {
                let columns = document.spec.signal_columns();
                stated_signals(report, sampled_at, worker.ranks, columns, clock, cells)
            } else {
                ReportSignals::NONE
            };
            Signal::load(id, worker.dp_rank, row, sampled_at_micros).with_signals(signals)
        })
    }

    fn sample_at(&self, min: usize, c: Option<(usize, Instant)>) -> u64 {
        c.filter(|&(n, _)| n >= min).map_or(0, |(_, t)| {
            let s = self.clock.micros(t);
            self.loads.latest_sample.fetch_max(s, Ordering::Release);
            s
        })
    }

    pub(super) fn tell_ended(&self, doc: &InForce, members: Option<&Follow>, snap: &LoadSnapshot) {
        let g = doc.spec.generation();
        let one = |id, w: &dyn Worker| {
            if let Some((p, at, c)) = snap.scored_coverage_for(w) {
                let sp = &w.metadata().spec;
                let (s, told) = (self.sample_at(stated_ranks(sp), c), self.clock.micros(at));
                for (count, delay) in doc.spec.engine().counting_ended() {
                    count.reported((id, stated_rank(sp)), p, || s, (g, delay), told);
                }
            }
        };
        if let Some(f) = members {
            f.each_object(|id, w| one(id, w.as_ref()));
        } else if let Some(reg) = self.members.get() {
            for (_, w) in reg.standing() {
                one(reg.facts_of(&w).id_or(worker_id(w.as_ref())), w.as_ref());
            }
        }
    }

    pub(super) fn leased_completed(&self, h: &HeldDecision<'_>, o: &Outcome, t: (u64, Instant)) {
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
            self.record_ended(None, (rank, t.0, t.1));
        }
    }

    #[cold]
    pub(crate) fn record_ended(&self, w: Option<&dyn Worker>, (rank, sent, at): RankEnd) {
        let doc = self.in_force();
        if !doc.counts_ended {
            return;
        }
        self.word_caught(|| {
            let (snap, unseen) = self.loads.latest_snapshot();
            let row = match (w, snap.as_deref()) {
                (Some(w), Some(snap)) => snap.scored_coverage_for(w).and_then(|(p, t, c)| {
                    let sp = &w.metadata().spec;
                    let s = self.sample_at(stated_ranks(sp), c);
                    (stated_rank(sp) == rank.1).then(|| ((p, self.clock.micros(t)), s))
                }),
                (None, Some(snap)) if unseen => {
                    self.tell_ended(&doc, None, snap);
                    None
                }
                _ => None,
            };
            let (ended, g) = (self.clock.micros(at), doc.spec.generation());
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
