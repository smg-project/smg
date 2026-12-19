//! Tells the stages that keep load reports ([`Lifecycle::keeps_loads`]) each joined worker's new
//! report ([`Signal::Load`]).
//!
//! The engine's task ([`InProcess::run`]) tells at each snapshot it takes from the channel set by
//! [`InProcess::set_loads`], and only then keeps the snapshot. So a report told at the first
//! snapshot that holds it is told before a decision can read it in the engine's snapshot. Outside
//! that order:
//! - a worker told as joined behind that snapshot: its report is told at the next snapshot, or at
//!   the upkeep of a whole read that was put off; a decision can read it first;
//! - a decision that runs during a telling: it reads the snapshot before, beside what the stages
//!   have kept of the new one so far;
//! - a request with a snapshot of its own
//!   ([`RequestMaker::loads`](crate::engine::RequestMaker::loads)): its decision reads what it was
//!   given;
//! - a document put in force behind a kept snapshot ([`InProcess::apply`]): its decisions read that
//!   snapshot, and its new stages hear the reports at the next upkeep.
//!
//! **Which workers.** Those the task told the stages as joined, by its follow of the registry
//! ([`InProcess::set_registry`]), each under the id of its join ([`Follow::joined`]). A stage that
//! missed a join, behind the panic of a stage told ahead of it, is told the worker's reports all
//! the same. With no registry or no channel, no report is told. A registry handed behind the
//! channel is followed from the next upkeep, and its workers are told at the first snapshot behind
//! it. A whole read that a panic of the host's code put off tells the snapshot at hand at its
//! upkeep: the channel's hand-over the earlier upkeep took was told ahead of the read.
//!
//! **Which reports.** The first, and each change of report time, rank count or rank samples, even
//! one that moves back (a poll can carry a push's time and change the ranks), against the last one
//! told for the worker ([`Joined::told`]). A change in counts alone, under the same rank samples
//! and report time, is passed over. A registration or a replacement the follow hears of, or a whole
//! read of the registry, reads the worker again and tells its report once more, by the role and
//! rank read there. A snapshot answers by
//! address: a worker registered at the address of one that left is told the report that stands
//! there until the monitor's next; one that takes another's address under another id has its
//! report told under the old id until the follow hears of it.
//!
//! **What is told.** The report as a list's record states it ([`stated_report`]), under the id of
//! its join. A worker object that stands for several ranks is told as one record: the ranks' sum,
//! under the rank its registration states. Its named values ([`ReportSignals`], from
//! [`stated_signals`]) are told only where a stage that keeps reports keeps a signal's column too;
//! under any other document a report states none and nothing is converted. A column held by a
//! stage that keeps no report is read at decisions alone. No age is tested: a telling has no
//! request's clock. The values stand in one row the task rewrites at each report:
//! lent for the stage's call, copied out by a stage that keeps them.
//!
//! **Passed over.** The channel keeps one snapshot, and a snapshot one report a worker. So of two
//! reports of one worker with no snapshot taken between, the earlier is told to no stage. The
//! sample instants told do not say whether a report was passed over, and nothing counts the
//! reports passed over. A worker told as joined behind the last snapshot of a channel that
//! publishes no more is told no report, unless an upkeep behind a put-off whole read tells the
//! snapshot at hand. Of two workers held under one id, the one that stays when the other goes is
//! told from its next new sample on: a report told ahead of the other's join is not told again.
//!
//! **A panic.** Each report's conversion, and each stage's hearing of it, stands under a catch of
//! its own. A conversion that panics is counted ([`InProcess::upkeep_faults`]) and told to no
//! stage; a stage that panics is counted and keeps what it wrote of the report before. Either
//! report counts as told. The other reports, the other stages and the task go on, and the snapshot
//! is kept.
//!
//! **Cost.** The task keeps the snapshot under every document, told or not: one store at a
//! publication. While it holds a snapshot, the host's load monitor publishes its next as a copy and
//! edits none in place, under every document. Under a document that reads no load report and no
//! named signal, no decision reads the engine's snapshot. The row of named values is allocated at
//! the first report and grows only for a document with more signals.

use std::{mem, sync::Arc};

use smg_worker::load::state::LoadSnapshot;

use super::{
    document::InForce,
    membership::{Follow, Joined},
    InProcess,
};
use crate::{
    engine::{
        records::{stated_report, stated_signals},
        view::WorkerId,
    },
    load::{load_report::report_samples, ReportSignals, SignalCells},
    stages::Lifecycle,
    tracking::lease::Signal,
};

impl InProcess {
    /// Tells the stages each joined worker's new report before keeping `newest`. An upkeep repeats
    /// the snapshot at hand if the previous upkeep owed a whole read of the registry and did not
    /// make it.
    ///
    /// With no such stage it returns at once; nothing is told while the task follows no registry.
    /// Each new report is told to every such stage ahead of the next, its named values in `cells`.
    /// A stage's panic at a report is held and counted ([`Self::upkeep_faults`]), each report under
    /// a catch of its own: the stage hears the ones behind it.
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

    /// The new report of `worker`, known to the stages as `id`. Only a stage that keeps a signal's
    /// column needs the named values in `cells` ([`InForce::keepers_read_signals`]). A panic in
    /// conversion counts as a fault ([`Self::upkeep_faults`]) and the report counts as told, though
    /// no stage hears it.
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
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/told_loads/tests.rs"]
mod tests;
