//! A discovered gRPC row's signal says whether decisions read the cache-event index
//! for its first model. The membership door sets it at registration using the active
//! generation. A spec change can reverse that choice. Applying the spec writes no
//! worker rows and does not wait for the leader's pass over discovery rows
//! ([`EventSignals::run`]). The pass itself never dials a worker.
//!
//! A data-parallel engine has one row per rank. Only rank 0 opens the engine's event
//! stream. Each rank has a lane for its batches only while its signal is on. Opening
//! the stream too early loses the initial snapshot for any missing lane. Replicas
//! replay the leader's writes in log order, so [`turns_first`] protects them too.
//! If a pass stops between writes to ranks of the same engine during a transition,
//! rank 0 stays off until a later pass can start the stream with all required lanes.
//!
//! Registration across a generation change can leave a row with the old signal
//! if the first pass listed objects before that row appeared. The second pass
//! checks again one interval later. Another writer can also leave rank 0 on with
//! a higher rank still off, for example by registering ranks under two generations.
//! Enabling the higher rank then starts no new stream. Its index begins with
//! blocks stored from then on.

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
    /// Left, or draining, by the door's turn.
    left: usize,
    /// Both attempts lost a revision race. Retry on the next pass.
    moving: usize,
    refused: usize,
    /// Rows deferred by [`EventSignals::awaited`] until a later pass.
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

    /// Poll alongside the provider during startup and operation under one leader term.
    /// Drop with the provider to stop between rows or cancel a wait.
    ///
    /// Run one pass at a time. At startup and on each change observed on `entered`,
    /// run immediately and again after `pause` (the provider's check interval) for
    /// missed or unsettled rows. A new generation seen before the second pass
    /// supersedes it. After two passes, wait for another change even if rows remain unsettled.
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

    /// Log one summary for nonzero counts, without worker details. `generation` is the
    /// value seen at wake-up and `once_more` indicates a scheduled second pass.
    /// `NotLeading` suppresses the summary, leaving the door's per-write audit.
    /// On loss of leadership the next leader runs its own pass.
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

    /// Only gRPC workers stream. Check rows against the active generation outside the
    /// door so matching signals take no turn. Yield between rows to share the runtime.
    /// Recheck deferred rows after the [`turns_first`] writes. Even a transient
    /// `NotLeading` ends the pass. If leadership continues, the remaining rows wait
    /// for the second pass or, if this was the second, the next wake.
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

    fn unsettled(&self, object: &ObjectId) -> Option<WorkerRow> {
        self.objects.row_of(object).filter(|row| self.moves(row))
    }

    fn moves(&self, row: &WorkerRow) -> bool {
        stated_again(row) && asks_events_under(&row.facts, &self.store) != row.facts.signals.events
    }

    /// Read the engine's rows by dial address in the holder's turn. Defer this write
    /// if another rank still needs a first-half write.
    fn awaited(&self, row: &WorkerRow) -> bool {
        let engine = self.objects.records_of(dial_address(&row.facts));
        engine
            .iter()
            .any(|other| other.id != row.id && self.moves(other) && turns_first(other))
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

    /// Ask [`MembershipWriter::found`] for an in-place update under the term. The revision
    /// check and the door's current facts preserve intervening edits, row id and life.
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

/// Once the watch reports closure, wait forever because no more generations can arrive.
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

/// Among rows changing signal, enable higher ranks and disable rank 0 first.
/// Rank 0 thus gains the signal last and loses it first regardless of registry
/// order. A single-row engine counts as rank 0.
fn turns_first(row: &WorkerRow) -> bool {
    (row.facts.dp_rank == 0) == row.facts.signals.events
}

#[cfg(test)]
#[path = "../../../../../tests/unit/service/controller/workers/discovery/event_signal/tests.rs"]
mod tests;
