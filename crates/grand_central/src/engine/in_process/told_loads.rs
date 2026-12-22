//! Tells the stages that keep load reports each joined worker's new report. Of two reports with no
//! snapshot taken between, the earlier is told to no stage.

use std::{mem, sync::Arc, time::Instant};

#[cfg(feature = "controller")]
use smg_worker::identity::basic::Worker;
use smg_worker::{load::state::LoadSnapshot, worker::WorkerLoadResponse};

#[cfg(feature = "controller")]
use super::Loaded;
use super::{
    document::InForce,
    membership::{Follow, Joined},
    InProcess,
};
#[cfg(feature = "controller")]
use crate::{
    engine::records::{stated_rank, stated_ranks, stated_role},
    load::load_report::ReportSample,
};
use crate::{
    engine::{
        records::{stated_report, stated_signals},
        view::{Role, WorkerId},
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
        let facts = (worker.role, worker.dp_rank, worker.ranks);
        self.build_report(document, id, facts, (report, sampled_at), cells)
    }

    fn build_report<'c>(
        &self,
        document: &InForce,
        id: WorkerId,
        (role, dp_rank, ranks): (Role, u16, usize),
        (report, sampled_at): (&WorkerLoadResponse, Instant),
        cells: &'c mut SignalCells,
    ) -> Option<Signal<'c>> {
        self.held(move || {
            let clock = &self.clock;
            let (row, sampled_at_micros) = stated_report(report, sampled_at, role, clock);
            let signals = if document.keepers_read_signals {
                let columns = document.spec.signal_columns();
                stated_signals(report, sampled_at, ranks, columns, clock, cells)
            } else {
                ReportSignals::NONE
            };
            Signal::load(id, dp_rank, row, sampled_at_micros).with_signals(signals)
        })
    }

    #[cfg(feature = "controller")]
    pub(crate) fn clear_kept_loads(&self) {
        self.loads.clear_kept();
    }
}

#[cfg(feature = "controller")]
impl Loaded<'_, '_> {
    /// Checks worker incarnation before deduplication, then serializes delivery with membership
    /// notifications under `telling` and revalidates via `still_live`.
    pub(crate) fn tell_load(
        self,
        (id, worker, newest): (WorkerId, &Arc<dyn Worker>, &LoadSnapshot),
        (told, cells): (&mut Vec<ReportSample>, &mut SignalCells),
        still_live: impl FnOnce() -> bool,
    ) -> bool {
        let Some((report, sampled_at)) = newest.report_or_kept_for_worker(worker) else {
            return true;
        };
        if !report_samples(report, sampled_at, told) {
            return true;
        }
        let _held = self.object.telling.lock();
        if !still_live() {
            return false;
        }
        let spec = &worker.metadata().spec;
        let facts = (stated_role(spec), stated_rank(spec), stated_ranks(spec));
        if let Some(signal) =
            self.object
                .build_report(self.document, id, facts, (report, sampled_at), cells)
        {
            self.document.spec.engine().tell_loads(|tell| {
                self.object.held(|| tell(&signal));
            });
        }
        true
    }

    pub(crate) fn keep_loads_if_reads(self, newest: &Arc<LoadSnapshot>) {
        if self.document.reads_loads {
            let generation = self.document.spec.generation();
            let current = || self.object.document.load().spec.generation() == generation;
            self.object.loads.keep_for(generation, current, newest);
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/told_loads/tests.rs"]
mod tests;
