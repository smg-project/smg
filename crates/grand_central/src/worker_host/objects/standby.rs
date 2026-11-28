//! The holder's side of a leader's stream: a standby lays the object of
//! each row its leader tells, and the store follows.
//!
//! A standby's applier hands the holder what it would have handed the
//! store: a membership event at its place in the leader's log, or the
//! leader's snapshot whole. The holder takes its turn,
//! as at a write of its own ([`mod@super::write`]). The leader
//! decided the change, so nothing is decided here. The holder builds the
//! object of the row the event tells, hands the store the event
//! ([`MemoryStore::follow_landed`]), and puts the object in the registry
//! where the store took it. So the object stands when the applier goes on
//! to its next event. With a change that takes a row out, a removal or a
//! key's next life, the holder hands the store that row as read back from
//! its object, as at a leader's write: the standby's own log is told from
//! it. Where no object stands under the row's id, the store tells its own.
//!
//! The order is the one of a leader's write. The store is told first: a
//! row's object is put in the registry behind the store's yes, and a
//! removal's object leaves the registry behind it. An event the store does
//! not take lays nothing: it does not fit the tables, and the applier
//! stops its batch there. A removal the store does not take leaves its
//! object as it stood. Where a step of a removal unwinds and the store
//! holds the row no more, the object's end runs, as at a leader's write.
//!
//! The wire tells a row's age, not the instant it was admitted at. A row
//! an event changes in place keeps the instant its entry holds, as the
//! store keeps its own row's. A row of a watch's snapshot whose object
//! stands keeps it too. The holder states it on the snapshot's row before
//! the store takes the snapshot, and the store keeps none there.
//!
//! A told status is the leader's word. A status event is handed to the
//! store by its own door ([`MemoryStore::status_followed`]), and the
//! holder lays the status on the object in the same turn. A store that
//! tells a journal is handed the models the row's object serves with it,
//! so this replica's own log entry of the status names no model read
//! from the table. A row with no object has the table's told.
//! So are the statuses of a cut laid whole, each on its row's object. A
//! told row lays its status too: an object laid in another's place takes
//! the standing object's, and a probe of a term that ended can have moved
//! that one ahead of the row's event. This is one of the two ways from
//! a table's status to an object's where the objects lead. The other is
//! a tell the store refuses ([`mod@super::status`]).
//!
//! A restore is the store's restore and the lay of the cut's own rows in
//! one turn of the holder. No row of the table is read back to lay an
//! object: each row's status alone is read off it. Nothing that takes the
//! turn finds the objects of one history beside the rows of another.
//!
//! A gateway's watcher hands the holder the same two: each change of its
//! watch's tail ([`Objects::follow_at`]), and the watch's snapshot at its
//! last page ([`Objects::watch_from`]). The snapshot is laid as a restore
//! is, by the store's own door for it.
//!
//! The locks, in their order: the applier's hold of its event's place in
//! the log, which is a mark and no lock, then the holder's turn, then the
//! store's membership lock inside the store's write. No lock of the store
//! is held over a write of the registry: the store's write has returned
//! when the object is put. A restore that carries a generation takes the
//! turn under the lock of the document's door, which its applier holds
//! from the generation's pass: nothing under the turn takes that door.

use std::sync::{atomic::Ordering::Release, Arc};

use smg_worker::registry::Generation;

use super::{leave_whole, status::served, Objects};
use crate::{
    engine::view::WorkerId,
    store::{MembershipChange, MemoryStore, Position, StoreCheckpoint, WorkerRow},
};

#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "a controller's standby and a gateway's watcher follow through the holder"
    )
)]
impl<G: Generation> Objects<G> {
    /// One membership event of the leader's stream, at its place `at` in
    /// the leader's log: the write of [`MemoryStore::follow`], laid here.
    /// `epoch`, `change` and `row` are the event's, as that write takes
    /// them. Whether the store took the event: a gateway's watcher reads
    /// it here, and a standby's applier off the log's guard of the
    /// event's place.
    pub(crate) fn follow_at(
        &self,
        store: &MemoryStore,
        at: Position,
        epoch: u64,
        change: MembershipChange,
        row: Option<WorkerRow>,
    ) -> bool {
        let _turn = self.turn.lock();
        match (change, row) {
            // The row is read back, the store is told and handed the row,
            // and the object leaves the registry behind its yes. A removal
            // the store refuses leaves the object as it stood. Where a step
            // unwinds and the row is gone, the object's end runs.
            (MembershipChange::Removed { id }, None) => {
                let mut left = self.row(id);
                let told = || store.follow_landed(at, epoch, change, None, left.as_mut());
                leave_whole(store, &self.leaving, id, told, || self.end(id))
            }
            (change, Some(mut row)) => {
                if matches!(
                    change,
                    MembershipChange::Relabelled { .. } | MembershipChange::Resized { .. }
                ) {
                    self.keep_admitted(&mut row);
                }
                // A key's next life takes the old life's row out: the store
                // is handed that row, read back from its object.
                let mut left = match change {
                    MembershipChange::Replaced { old, .. } => self.row(old),
                    _ => None,
                };
                let built = self.build(&row);
                let told = Some(row.clone());
                // The write that takes the old life's row out is counted
                // until the put has ended its object ([`Self::leaving`]).
                let next_life = matches!(change, MembershipChange::Replaced { .. });
                if next_life {
                    self.leaving.fetch_add(1, Release);
                }
                let landed = store.follow_landed(at, epoch, change, told, left.as_mut());
                if landed {
                    self.put(store, &row, built);
                }
                if next_life {
                    self.leaving.fetch_sub(1, Release);
                }
                if landed {
                    // The row's status is the leader's word too.
                    self.copy_status(store, row.id);
                }
                landed
            }
            // A told status: the table takes it, and the object behind it.
            // A store that tells a journal is handed the models the row's
            // object serves, read here in the holder's turn: the entry of
            // this replica's own log names them and no row.
            (MembershipChange::StatusChanged { id, from, to }, None) => {
                let models = store.journals().then(|| self.served_by(id)).flatten();
                let landed = store.status_followed(at, epoch, id, from, to, models);
                if landed {
                    self.copy_status(store, id);
                }
                landed
            }
            // A change that names a row and comes with none fits no table.
            (change, None) => store.follow_landed(at, epoch, change, None, None),
        }
    }

    /// The models the object under the row `id` serves, as the one shared
    /// list a status entry holds, and none where no object stands under
    /// the id. The holder's turn is the hold that reads them: on a replica
    /// that follows, the turn's holder alone lays an object. A second
    /// writer of an object's cards is not held out by it: a controller has
    /// none, and a gateway's watcher, which has one, reads no list here,
    /// because its store tells no journal.
    fn served_by(&self, id: WorkerId) -> Option<Arc<[String]>> {
        let object = self.registry.get(&self.object(id)?)?;
        Some(served(object.as_ref()))
    }

    /// `row` takes the instant its object's entry holds, where an object
    /// stands under its id. The wire tells a row's age, so a row told again
    /// comes with an instant of its own.
    fn keep_admitted(&self, row: &mut WorkerRow) {
        let stood = self.object(row.id);
        if let Some(stood) = stood.and_then(|object| self.remainder(&object)) {
            row.admitted_at = stood.admitted_at;
        }
    }

    /// The leader's snapshot whole: the write of
    /// [`MemoryStore::restore_from`], laid here. The store is restored and
    /// the cut's rows are laid in one turn, so their objects stand when
    /// this returns. `false`, with the store and the objects as they were,
    /// where the store refuses the cut's place.
    pub(crate) fn restore_from(&self, store: &MemoryStore, cut: StoreCheckpoint) -> bool {
        let _turn = self.turn.lock();
        self.laid_whole(store, cut, MemoryStore::restore_from)
    }

    /// A watch's snapshot whole, at its last page: the write of
    /// [`MemoryStore::watch_from`], laid here as a restore is. The objects
    /// of the snapshot's rows stand when this returns, and a row the
    /// snapshot drops has none. A row whose object stands keeps the instant
    /// it was admitted at ([`Self::keep_admitted`]): a restore keeps none.
    /// `false`, with the store and the objects as they were, where the
    /// store refuses the snapshot's place.
    #[cfg_attr(
        not(any(test, feature = "client")),
        expect(dead_code, reason = "a gateway's watcher lays its snapshot here")
    )]
    pub(crate) fn watch_from(&self, store: &MemoryStore, mut cut: StoreCheckpoint) -> bool {
        let _turn = self.turn.lock();
        for row in &mut cut.rows {
            self.keep_admitted(row);
        }
        self.laid_whole(store, cut, MemoryStore::watch_from)
    }

    /// One body for a cut the store takes whole, under the holder's turn
    /// its caller holds: `door` is the store's own entry for it. The
    /// holder lays the cut's own rows, copied ahead of that entry, which
    /// takes the cut whole: a cut the store refuses is copied too. The
    /// pass uses one thing of the table, a row's status where the row
    /// stands at its object's revision, and hands the store each row's
    /// count. Each row is held
    /// against the object that stands for it ([`Self::reconcile`]), and
    /// the registry takes new objects in the rows' order. The keeper
    /// forgets the rows that left behind the store's write.
    fn laid_whole(
        &self,
        store: &MemoryStore,
        cut: StoreCheckpoint,
        door: impl FnOnce(&MemoryStore, StoreCheckpoint) -> bool,
    ) -> bool {
        let rows = cut.rows.clone();
        // The store's entry takes out each row the cut drops, and the pass
        // over the cut's rows ends those rows' objects: the cut is counted
        // from the one to the other ([`Self::leaving`]).
        self.leaving.fetch_add(1, Release);
        if !door(store, cut) {
            self.leaving.fetch_sub(1, Release);
            return false;
        }
        let read = self.keeper_clock();
        self.reconcile(store, &rows);
        self.leaving.fetch_sub(1, Release);
        self.forget_left(read);
        // A cut's statuses are told ones, as a status event's is.
        for row in rows {
            self.copy_status(store, row.id);
        }
        true
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/standby/tests.rs"]
mod tests;
