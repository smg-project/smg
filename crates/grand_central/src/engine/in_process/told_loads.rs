//! Tells the stages that keep load reports each joined worker's new report. Of two reports with no
//! snapshot taken between, the earlier is told to no stage.

use std::{mem, sync::Arc};

use smg_worker::load::state::LoadSnapshot;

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
        if !engine.keeps_loads() {
            return;
        }
        self.follow_so_far(members);
        let Some(follow) = members.as_mut() else {
            return;
        };
        let mut standing = None;
        let cursor = newest.cursor();
        if !follow.tell_all {
            let delta = newest.changed_since(follow.told_cursor);
            if let Some(urls) = delta.and_then(|c| self.delta_objects(follow, c)) {
                let pending = mem::take(&mut follow.untold);
                for object in pending.iter().chain(&urls) {
                    if !follow.untold.contains(object) {
                        if let Some((id, w)) = self.joined_object(follow, object, &mut standing) {
                            self.tell_one(&document, id, w, newest, cells);
                        }
                    }
                }
                if !follow.tell_all {
                    follow.told_cursor = cursor;
                    return;
                }
            }
        }
        follow.tell_all = false;
        follow.untold.clear();
        self.for_each_joined(follow, &mut standing, |id, worker| {
            self.tell_one(&document, id, worker, newest, cells);
        });
        follow.told_cursor = cursor;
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
        let (report, sampled_at, revision, rank_fresh_at, prefill) = self.held(|| {
            let (r, at, _, fresh) = newest.report_fresh_for_worker(&worker.1)?;
            let (u, rev, _) = newest.update_with_revision_for(&worker.1)?;
            Some((r, at, rev, fresh, u.sample()?.running_prefill))
        })??;
        if !report_samples(report, sampled_at, revision, &mut worker.2.borrow_mut()) {
            return None;
        }
        self.held(move || {
            let spec = &worker.0.metadata().spec;
            let clock = &self.clock;
            let p = prefill.map(|p| p.tokens_at(sampled_at));
            let (row, at) = stated_report(report, sampled_at, stated_role(spec), clock, p);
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
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/told_loads/tests.rs"]
mod tests;
