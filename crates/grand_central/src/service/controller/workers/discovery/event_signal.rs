//! Only rank 0 opens the engine's event stream, and opening it before every rank's lane is on loses
//! the initial snapshot for any missing lane.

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

pub(super) struct EventSignals {
    objects: Arc<Objects<Members>>,
    store: Arc<MemoryStore>,
    door: Arc<dyn MembershipWriter>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Passed {
    moved: usize,
    left: usize,
    moving: usize,
    refused: usize,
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

    /// Run one pass at a time; drop with the provider to stop between rows or cancel a wait.
    pub(super) async fn run(
        &self,
        mut entered: watch::Receiver<u64>,
        pause: Duration,
    ) -> Infallible {
        loop {
            // Mark the generation seen first so a change during the pass triggers another wake.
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

    async fn passed(&self, generation: u64, once_more: bool) {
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

    async fn pass(&self) -> Result<Passed, String> {
        let mut passed = Passed::default();
        let mut turns: [Vec<ObjectId>; 4] = Default::default();
        for (object, worker) in self.objects.registry().get_all_with_ids() {
            if *worker.connection_mode() != ConnectionMode::Grpc {
                continue;
            }
            if let Some(row) = self.unsettled(&object) {
                turns[turn(&row)].push(object);
            }
            task::yield_now().await;
        }
        for object in turns.into_iter().flatten() {
            match self.unsettled(&object) {
                Some(row) if self.awaited(&row) => passed.held += 1,
                Some(row) => self.settle(&object, &row, &mut passed)?,
                None => {}
            }
            task::yield_now().await;
        }
        Ok(passed)
    }

    fn unsettled(&self, object: &ObjectId) -> Option<WorkerRow> {
        self.objects.row_of(object).filter(|row| self.moves(row))
    }

    fn moves(&self, row: &WorkerRow) -> bool {
        stated_again(row) && asks_events_under(&row.facts, &self.store) != row.facts.signals.events
    }

    /// Whether a row of the same engine must change first. None does for the first row of a switch,
    /// which is rank 0 on the way off and the upper ranks on the way on.
    fn awaited(&self, row: &WorkerRow) -> bool {
        if (row.facts.dp_rank == 0) == row.facts.signals.events {
            return false;
        }
        let engine = self.objects.records_of(dial_address(&row.facts));
        engine
            .iter()
            .any(|other| turn(other) < turn(row) && self.moves(other))
    }

    /// Status and label writes can change the revision without updating the signal.
    /// On a revision conflict, retry once if the row still needs a change.
    fn settle(
        &self,
        object: &ObjectId,
        row: &WorkerRow,
        passed: &mut Passed,
    ) -> Result<(), String> {
        let asked = match self.again(row) {
            Err(MembershipWriteRefused::Moved) => match self.unsettled(object) {
                Some(standing) => self.again(&standing),
                None => return Ok(()),
            },
            asked => asked,
        };
        match asked {
            // A newer generation may call for the signal the row already has.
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

async fn told(entered: &mut watch::Receiver<u64>) {
    if entered.changed().await.is_err() {
        future::pending::<()>().await;
    }
}

fn stated_again(row: &WorkerRow) -> bool {
    matches!(&row.maker, Registrant::Provider(by) if by.provider() == DISCOVERY)
        && row.facts.wire_modes.contains(WireModes::GRPC)
        && row.status != WorkerStatus::Draining
}

/// Rank 0 gains the signal last and loses it first; a single-row engine counts as rank 0. Every
/// switch-off turns ahead of any switch-on: a row enabled at a full index holds no lane, and no
/// pass retries it.
fn turn(row: &WorkerRow) -> usize {
    match (row.facts.signals.events, row.facts.dp_rank) {
        (true, 0) => 0,
        (true, _) => 1,
        (false, 1..) => 2,
        (false, 0) => 3,
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/service/controller/workers/discovery/event_signal/tests.rs"]
mod tests;
