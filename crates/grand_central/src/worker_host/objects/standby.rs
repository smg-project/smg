//! The holder's follower side: a standby's applier or a gateway's watcher
//! hands the holder a leader's membership event at its log position
//! ([`Objects::follow_at`]) or a snapshot whole ([`Objects::restore_from`],
//! [`Objects::watch_from`]). The leader decided, so nothing is decided here: in
//! its turn the holder builds the object, tells the store and puts the object,
//! in a leader's write's order ([`mod@super::write`]).
//!
//! - The store is told first. A row's object is put, and a removal's object
//!   leaves, only behind the store's yes; an event the store refuses lays nothing.
//! - The store is handed a change over a row that stands (in place, a removal, a
//!   key's next life) with the row before it ([`Objects::row_before`]): it keeps
//!   no row of a holder's member. With no object under the id none is handed: the
//!   store reads the row it kept, and the change does not fit where it kept none.
//! - The wire tells a row's age, not its admission instant: a row changed in
//!   place, or a snapshot's row whose object stands, keeps its entry's instant.
//! - A told status is the leader's word: a landed row or status event, and each
//!   row of a cut the store takes, has the table's status copied onto its object
//!   in the same turn: an object laid in another's place took that one's status,
//!   which a probe of an ended term can have moved. A refused tell is the other
//!   way from a table's status to an object's ([`mod@super::status`]).
//! - A restore lays the store and the cut's rows in one turn: nothing that takes
//!   the turn sees one history's objects beside another's rows.
//! - Locks: the applier's log position (a mark, not a lock), the holder's turn,
//!   the store's membership lock inside its write. A restore with a generation
//!   takes the turn under the document door's lock, which nothing under it takes.

use std::sync::{atomic::Ordering::Release, Arc};

use smg_worker::registry::Generation;

use super::{leave_whole, status::served, Objects, OldLife, Since};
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
            // The object leaves behind the store's yes; a refused removal
            // leaves it as it stood. Where a step unwinds and the store no
            // longer holds the row, the object's end runs.
            (MembershipChange::Removed { id }, None) => {
                let mut before = self.row_before(id);
                let told = || store.follow_landed(at, epoch, change, None, before.as_mut());
                leave_whole(store, &self.leaving, id, told, || self.end(id))
            }
            (change, Some(mut row)) => {
                let in_place = matches!(
                    change,
                    MembershipChange::Relabelled { .. } | MembershipChange::Resized { .. }
                );
                if in_place {
                    self.keep_admitted(&mut row);
                }
                // The row before, as its object states it: the old life a
                // key's next life takes out, or the row a change in place is
                // laid over.
                let mut before = match change {
                    MembershipChange::Replaced { old, .. } => self.row_before(old),
                    MembershipChange::Relabelled { id } | MembershipChange::Resized { id } => {
                        self.row_before(id)
                    }
                    _ => None,
                };
                // A row changed in place with no object under it was taken by
                // the store around the holder: the object takes the instant the
                // store kept for that row, as the store's change does.
                let around = in_place && before.is_none();
                if let Some(admitted) = around.then(|| store.admitted_at(row.id)).flatten() {
                    row.admitted_at = admitted;
                }
                let built = self.build(&row);
                let told = Some(row.clone());
                // The write that takes the old life's row out is counted in
                // `leaving` until the put lays the new object in the old one's
                // place, with its running state, as the leader's write does.
                let next_life = matches!(change, MembershipChange::Replaced { .. });
                let old = if next_life {
                    OldLife::HandsOn
                } else {
                    OldLife::Ends
                };
                if next_life {
                    self.leaving.fetch_add(1, Release);
                }
                let landed = store.follow_landed(at, epoch, change, told, before.as_mut());
                if landed {
                    self.put(&row, built, old);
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
            // The table takes a told status, then the object. A journaling
            // store is handed the models the object serves, read in the turn:
            // this replica's log entry names them and no row.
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

    /// The models the object under row `id` serves, as a status entry's shared
    /// list; none where no object stands. Read in the turn: on a following
    /// replica only the turn's holder lays an object. The turn does not hold
    /// out a second writer of an object's cards: a controller has none, and a
    /// gateway's watcher, which has one, reads no list (its store has no journal).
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
    /// [`MemoryStore::restore_from`], laid here and handed the rows the
    /// cut drops ([`MemoryStore::restore_handed`]). The store is restored and
    /// the cut's rows are laid in one turn, so their objects stand when
    /// this returns. `false`, with the store and the objects as they were,
    /// where the store refuses the cut's place.
    pub(crate) fn restore_from(&self, store: &MemoryStore, cut: StoreCheckpoint) -> bool {
        let _turn = self.turn.lock();
        self.laid_whole(store, cut, MemoryStore::restore_handed, OldLife::Ends)
    }

    /// A watch's snapshot whole, at its last page: [`MemoryStore::watch_from`]
    /// laid as a restore is ([`MemoryStore::watch_handed`]), but a row whose
    /// object stands keeps its admission instant ([`Self::keep_admitted`]).
    /// The snapshot's rows have objects when this returns, a dropped row none.
    /// `false`, store and objects as they were, where the store refuses it.
    ///
    /// A restarted controller renumbers its workers, so the snapshot can name a
    /// standing address, whose requests the host still counts, under another id.
    /// A dialed row's object takes the standing one's place and running state
    /// ([`OldLife::HandsOn`]); a restore ends that object first. A laid row that
    /// reads pending as built is admitted anew ([`OldLife::HandsOnAnew`]; drain
    /// marks: [`Self::put_beside`]). A row its object states is not laid; counts stand.
    #[cfg_attr(
        not(any(test, feature = "follower")),
        expect(dead_code, reason = "a gateway's watcher lays its snapshot here")
    )]
    pub(crate) fn watch_from(&self, store: &MemoryStore, mut cut: StoreCheckpoint) -> bool {
        let _turn = self.turn.lock();
        for row in &mut cut.rows {
            self.keep_admitted(row);
        }
        self.laid_whole(store, cut, MemoryStore::watch_handed, OldLife::HandsOn)
    }

    /// One body for a cut taken whole, in its caller's turn: `door` is the store's
    /// entry, handed the rows the cut drops ([`Self::dropped_by`]) as their objects
    /// state them. [`Self::reconcile`] holds each cut row, in order, against its
    /// object and ends the dropped rows' objects (`old`: one whose address a cut row
    /// takes). Of the table the pass reads only a row's status at its object's revision.
    fn laid_whole(
        &self,
        store: &MemoryStore,
        cut: StoreCheckpoint,
        door: impl FnOnce(&MemoryStore, StoreCheckpoint, Vec<WorkerRow>) -> bool,
        old: OldLife,
    ) -> bool {
        let rows = cut.rows.clone();
        let gone = self.dropped_by(&rows);
        let dropped = gone.iter().filter_map(|id| self.row_before(*id));
        let dropped = dropped.collect();
        // The store's entry takes out each row the cut drops, and the pass
        // over the cut's rows ends those rows' objects: the cut is counted
        // from the one to the other ([`Self::leaving`]).
        self.leaving.fetch_add(1, Release);
        if !door(store, cut, dropped) {
            self.leaving.fetch_sub(1, Release);
            return false;
        }
        self.reconcile(&rows, gone, old);
        self.leaving.fetch_sub(1, Release);
        // A cut's statuses are told ones, as a status event's is. A cut
        // tells no move its rows missed: each status stands from this lay.
        for row in rows {
            self.copy_status_dated(store, row.id, Since::anew);
        }
        true
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/standby/tests.rs"]
mod tests;
