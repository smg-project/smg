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
            if let Some(changed) = newest.changed_since(follow.told_cursor) {
                let pending = mem::take(&mut follow.untold);
                for object in &pending {
                    if let Some((id, worker)) = self.joined_object(follow, object, &mut standing) {
                        self.tell_one(&document, id, worker, newest, cells);
                    }
                }
                'delta: {
                    for url in changed {
                        let Some(found) = self.held(|| follow.id_by_url(url)).flatten() else {
                            break 'delta;
                        };
                        if let Some((id, worker)) =
                            found.and_then(|obj| self.joined_object(follow, &obj, &mut standing))
                        {
                            self.tell_one(&document, id, worker, newest, cells);
                        }
                    }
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
        let (report, sampled_at, _) = self.held(|| newest.report_for_worker(&worker.0))??;
        if !report_samples(report, sampled_at, &mut worker.1.borrow_mut()) {
            return None;
        }
        self.held(move || {
            let spec = &worker.0.metadata().spec;
            let clock = &self.clock;
            let (row, sampled_at_micros) =
                stated_report(report, sampled_at, stated_role(spec), clock);
            let signals = if document.keepers_read_signals {
                let (columns, ranks) = (document.spec.signal_columns(), stated_ranks(spec));
                stated_signals(report, sampled_at, ranks, columns, clock, cells)
            } else {
                ReportSignals::NONE
            };
            Signal::load(id, stated_rank(spec), row, sampled_at_micros).with_signals(signals)
        })
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/told_loads/tests.rs"]
mod tests;
