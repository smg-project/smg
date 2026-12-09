//! A found row's event signal, stated again behind a generation.
//!
//! The door states a row's event signal in the write that makes the row, by
//! the generation in force then. The signal says whether a decision reads
//! the index for the row's first model. A spec applied later can read the
//! index where the last one did not, or stop reading it, and an apply
//! writes no row. So while this replica leads, its discovery states the
//! signal of the rows it made again ([`EventSignals::run`]). It does so at
//! each start of its provider under a term, and behind each generation the
//! document door tells. Each of those passes is followed by one more, the
//! provider's check interval later. The apply is answered ahead of the
//! pass.
//!
//! A pass reads each row off the replica's worker objects, outside the
//! door, and asks what the generation in force gives it
//! ([`asks_events_under`]). A row whose signal stands takes no turn of the
//! door. A row whose signal differs is laid over itself at the replica's
//! door, under the row's own maker ([`MembershipWriter::found`]): one
//! write of the row in place, under the term. The row keeps its id and its
//! life, and what a later writer laid on the row stays. The pass itself
//! dials no worker.
//!
//! # The ranks of an engine
//!
//! A data-parallel engine stands as one row a rank. Its rank 0 row's
//! object alone opens the engine's one events stream, and a rank's row
//! holds a lane for that rank's batches only while it holds the signal. A
//! stream that starts ahead of a rank's lane states its snapshot of that
//! rank to no row. So a pass writes in two halves ([`turns_first`]). It
//! gives a rank 0 row the signal only behind every row of its engine that
//! takes it, whatever order it meets the rows in. Every replica lays the
//! rows again in the order of the leader's log, which is the order of the
//! writes. A pass that ends between two rows of an engine leaves its rank
//! 0 row without the signal. The engine then has no events stream until
//! the next pass, which starts one over every lane.
//!
//! # Limits
//!
//! A registration whose turn stands astride a generation's entry states
//! the earlier generation's signal. A pass that listed the worker objects
//! ahead of that row's object does not read the row. That pass is the
//! generation's first, so the row keeps that signal for one check
//! interval: the second pass reads it.
//!
//! A door that refuses for an instant under a lead that goes on ends the
//! pass as a lost lead does, and no next lead comes. The rows it left keep
//! their signal until the next pass. That is one check interval where the
//! door ended a wake's first pass, and the next wake where it ended the
//! second.
//!
//! An engine whose rank 0 row holds the signal while a row above it waits
//! for it was left so by another writer. A registration whose turn stands
//! astride a generation's entry states its rows by two generations. The
//! pass gives the higher rank's row the signal and starts no stream, so
//! that rank's index begins with the blocks stored from then on.

use std::{convert::Infallible, future, sync::Arc, time::Duration};

use smg_worker::{registry::WorkerId as ObjectId, worker::ConnectionMode};
use tokio::{sync::watch, task, time};
use tracing::info;

use crate::{
    engine::view::WireModes,
    store::{MemoryStore, Registrant, WorkerRow, WorkerStatus},
    worker_host::{
        asks_events_under, dial_address, Members, MembershipWriteOutcome, MembershipWriteRefused,
        MembershipWriter, Objects, Precondition, RowRevision, DISCOVERY,
    },
};

/// What states the event signal of a discovery's rows again. It holds the
/// replica's worker objects, where a pass reads the rows, and its store,
/// whose generation in force says what each row asks. It holds the
/// replica's own door, where a pass writes.
pub(super) struct EventSignals {
    objects: Arc<Objects<Members>>,
    store: Arc<MemoryStore>,
    door: Arc<dyn MembershipWriter>,
}

/// What one pass made of the rows whose signal the generation moved.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Passed {
    /// Written with the signal the generation asks.
    moved: usize,
    /// Left, or draining, by the door's turn.
    left: usize,
    /// Moved by another writer under both asks: the next pass's.
    moving: usize,
    /// Refused by the door for another reason.
    refused: usize,
    /// Held back behind a row of its engine that waits for the first
    /// half's write: the next pass's.
    held: usize,
}

impl EventSignals {
    pub(super) fn new(
        objects: &Arc<Objects<Members>>,
        store: &Arc<MemoryStore>,
        door: Arc<dyn MembershipWriter>,
    ) -> Self {
        Self {
            objects: Arc::clone(objects),
            store: Arc::clone(store),
            door,
        }
    }

    /// Passes for as long as it is polled, twice a wake. A wake is the
    /// start, or a generation `entered` tells. Its first pass runs at once.
    /// Its second runs `pause` behind the first: it states the rows the
    /// first left, and the rows the first did not read. A generation told
    /// ahead of the second pass takes its place, as a wake of its own.
    /// Behind a wake's second pass nothing passes until the next wake, so a
    /// row that never settles is asked twice a wake and no more.
    ///
    /// One pass runs at a time, and a generation told while it runs is the
    /// next wake. The caller polls this while the replica leads under one
    /// term, beside the term's provider, and drops it where that provider
    /// ends. A pass then stops between two rows, and a wait ends with no
    /// pass.
    pub(super) async fn run(
        &self,
        mut entered: watch::Receiver<u64>,
        pause: Duration,
    ) -> Infallible {
        loop {
            // Marked read ahead of the pass: a generation told while the
            // pass runs is another change of the watch.
            let generation = *entered.borrow_and_update();
            self.passed(generation, true).await;
            tokio::select! {
                biased;
                () = told(&mut entered) => continue,
                () = time::sleep(pause) => {}
            }
            self.passed(generation, false).await;
            told(&mut entered).await;
        }
    }

    /// One pass, and its line. A pass that wrote a row, that the door
    /// refused one or that held one back says one line: its counts, and
    /// nothing of a worker. Beside them stand `generation`, the one told
    /// ahead of the pass's wake, and `once_more`: whether one more pass
    /// follows this one, the check interval later. So a line that counts a
    /// row left says how long the row waits. A pass that a door which does
    /// not lead ended says none: the door's own audit line stands for each
    /// row it wrote.
    async fn passed(&self, generation: u64, once_more: bool) {
        // A door that does not lead ended the pass. Where the lead is
        // lost, the term's end stops this task and the next lead passes
        // again.
        match self.pass().await {
            Ok(passed) if passed != Passed::default() => info!(
                generation,
                moved = passed.moved,
                left = passed.left,
                moving = passed.moving,
                refused = passed.refused,
                held = passed.held,
                once_more,
                "found workers' rows state their cache-event signal again under the spec in force"
            ),
            Ok(_) | Err(_) => {}
        }
    }

    /// One pass over the worker objects this replica holds: each row whose
    /// signal the generation in force moved ([`Self::unsettled`]) is laid
    /// over itself at the door ([`Self::settle`]). Returns what the pass
    /// made of those rows, or the door's reason where it does not lead.
    /// Only a gRPC worker streams, so the row of no other object is read.
    /// The pass yields behind each row it reads: it keeps no thread of the
    /// runtime through a list.
    ///
    /// The first half writes the rows whose turn stands first
    /// ([`turns_first`]) and lists the others. The second half reads each
    /// listed row again, and writes it unless a row of its engine waits
    /// for the first half's write still ([`Self::awaited`]).
    async fn pass(&self) -> Result<Passed, String> {
        let mut passed = Passed::default();
        let mut second = Vec::new();
        for (object, worker) in self.objects.registry().get_all_with_ids() {
            if *worker.connection_mode() != ConnectionMode::Grpc {
                continue;
            }
            match self.unsettled(&object) {
                Some(row) if turns_first(&row) => self.settle(&object, &row, &mut passed)?,
                Some(_) => second.push(object),
                None => {}
            }
            task::yield_now().await;
        }
        for object in second {
            match self.unsettled(&object) {
                Some(row) if self.awaited(&row) => passed.held += 1,
                Some(row) => self.settle(&object, &row, &mut passed)?,
                None => {}
            }
            task::yield_now().await;
        }
        Ok(passed)
    }

    /// The row `object` stands for, where a pass states it again
    /// ([`Self::moves`]). Read off the worker objects and the store's
    /// generation, outside the door.
    fn unsettled(&self, object: &ObjectId) -> Option<WorkerRow> {
        self.objects.row_of(object).filter(|row| self.moves(row))
    }

    /// Whether a pass states `row` again: a discovery's row that can
    /// stream ([`stated_again`]) whose signal is not the one the generation
    /// in force gives it.
    fn moves(&self, row: &WorkerRow) -> bool {
        stated_again(row) && asks_events_under(&row.facts, &self.store) != row.facts.signals.events
    }

    /// Whether another row of `row`'s engine waits for the first half's
    /// write still: a row a pass states again ([`Self::moves`]) whose turn
    /// stands first ([`turns_first`]). The engine's rows are read off the
    /// worker objects in the holder's turn, by the address `row` dials. A
    /// row that is its engine whole has no other.
    fn awaited(&self, row: &WorkerRow) -> bool {
        let engine = self.objects.records_of(dial_address(&row.facts));
        engine
            .iter()
            .any(|other| other.id != row.id && self.moves(other) && turns_first(other))
    }

    /// Lays `row` over itself at the door, and counts the door's answer in
    /// `passed`. A row another writer moved between the pass's read and
    /// the door's turn is read and asked once more. A write of the row's
    /// status or of a label is ordinary, and leaves the signal as it was.
    /// The door's reason where it does not lead.
    fn settle(
        &self,
        object: &ObjectId,
        row: &WorkerRow,
        passed: &mut Passed,
    ) -> Result<(), String> {
        let asked = match self.again(row) {
            Err(MembershipWriteRefused::Moved) => match self.unsettled(object) {
                Some(standing) => self.again(&standing),
                // That writer stated the signal, or the row left with it.
                None => return Ok(()),
            },
            asked => asked,
        };
        match asked {
            // The generation moved between the read and the turn, and
            // gives the row the signal it holds.
            Ok(MembershipWriteOutcome::Unmoved(_)) => {}
            Ok(_) => passed.moved += 1,
            Err(MembershipWriteRefused::NotLeading(why)) => return Err(why),
            Err(MembershipWriteRefused::Absent | MembershipWriteRefused::Draining) => {
                passed.left += 1;
            }
            Err(MembershipWriteRefused::Moved) => passed.moving += 1,
            Err(_) => passed.refused += 1,
        }
        Ok(())
    }

    /// Asks the door to lay `row` over itself: under its own maker, at the
    /// revision the pass read, with the facts that stand under its key in
    /// the door's turn. The door states the event signal over them.
    fn again(&self, row: &WorkerRow) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
        let seen = RowRevision {
            row: row.id,
            revision: row.revision,
        };
        self.door.found(
            &row.maker,
            Precondition::AtRevision(seen),
            &row.facts.key,
            &|standing| standing.unwrap_or(&row.facts).clone(),
        )
    }
}

/// Waits for the next generation the document door tells: for ever where
/// that door is gone, since no generation is told again.
async fn told(entered: &mut watch::Receiver<u64>) {
    if entered.changed().await.is_err() {
        future::pending::<()>().await;
    }
}

/// Whether a pass states `row` again: the provider `discovery` made it, it
/// speaks gRPC, the one wire a worker streams its cache events on, and it
/// does not drain.
fn stated_again(row: &WorkerRow) -> bool {
    matches!(&row.maker, Registrant::Provider(by) if by.provider() == DISCOVERY)
        && row.facts.wire_modes.contains(WireModes::GRPC)
        && row.status != WorkerStatus::Draining
}

/// Whether the write of `row`, whose signal the generation moved, stands in
/// a pass's first half. That is a row above rank 0 that takes the signal,
/// or a rank 0 row that loses it. Only a rank 0 row's object opens its
/// engine's events stream: the rows above it take the signal ahead of it,
/// and lose it behind it. A row that is its engine whole stands at rank 0.
fn turns_first(row: &WorkerRow) -> bool {
    (row.facts.dp_rank == 0) == row.facts.signals.events
}

#[cfg(test)]
#[path = "../../../../../tests/unit/service/controller/workers/discovery/event_signal/tests.rs"]
mod tests;
