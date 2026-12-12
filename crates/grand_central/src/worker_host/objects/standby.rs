//! A standby or gateway follows the leader's membership decisions by event
//! at its log position ([`Objects::follow_at`]) or by whole snapshot
//! ([`Objects::restore_from`], [`Objects::watch_from`]).
//!
//! - For a row event the holder builds the object before the store write,
//!   as in [`mod@super::write`]. It puts or removes an object in the same
//!   turn only if the store accepts the event, or as [`leave_whole`] unwinds.
//! - The store keeps no row for a holder's member, so the holder supplies
//!   the old row ([`Objects::row_before`]) for in-place changes, removals
//!   and replacements. With no entry under that id, the store uses its own
//!   row or refuses the change if it kept none.
//! - The wire gives the row's age, so in-place changes and watch snapshots
//!   keep the admission instant of a standing entry for that row id. A
//!   restore uses the cut's `admitted_at`.
//! - For accepted rows, status events and cuts, the holder copies the
//!   status and veto to each matching object in the same turn. A replacement
//!   can inherit a status changed by a probe from an ended term. A refused
//!   tell can also copy status back ([`mod@super::status`]).
//! - A restore updates the store and objects in one turn so other turns
//!   cannot see rows and objects from different histories.
//! - The applier marks the event's position and releases the log lock before
//!   the holder takes its turn. The store holds its membership lock inside
//!   its write. That write returns first, so no store lock spans a registry
//!   write. A restore applying a generation takes the turn under the document
//!   door's lock. Nothing under the turn takes that lock.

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
                let mut before = match change {
                    MembershipChange::Replaced { old, .. } => self.row_before(old),
                    MembershipChange::Relabelled { id } | MembershipChange::Resized { id } => {
                        self.row_before(id)
                    }
                    _ => None,
                };
                // An in-place change to a row written outside the holder
                // must preserve the store's admission time on the new object.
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
                    self.copy_status_dated(store, row.id, Since::follow, true);
                }
                landed
            }
            // A status journals model ids without a row. If no object is
            // registered, a journaling store needs the row it kept.
            (
                MembershipChange::StatusChanged {
                    id,
                    from,
                    to,
                    overloaded,
                },
                None,
            ) => {
                let models = store.journals().then(|| self.served_by(id)).flatten();
                let landed = store.status_followed(at, epoch, id, from, (to, overloaded), models);
                if landed {
                    self.copy_status_dated(store, id, Since::follow, true);
                }
                landed
            }
            // A change that names a row and comes with none fits no table.
            (change, None) => store.follow_landed(at, epoch, change, None, None),
        }
    }

    /// The registered object's models for [`MemoryStore::status_followed`],
    /// if any. The turn prevents replacement on a follower but permits
    /// concurrent edits to model cards. A controller has no second card
    /// writer. A gateway watcher has one but needs no list without a journal.
    fn served_by(&self, id: WorkerId) -> Option<Arc<[String]>> {
        let object = self.registry.get(&self.object(id)?)?;
        Some(served(object.as_ref()))
    }

    /// Use the admission instant from the entry under this row id, if any,
    /// even for rows the gateway does not dial ([`Self::follow_as`]).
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

    /// Apply the whole watch snapshot at its last page
    /// ([`MemoryStore::watch_from`], [`MemoryStore::watch_handed`]). Use the
    /// matching entry's admission instant, if any ([`Self::keep_admitted`]).
    /// On success each snapshot row has an entry and dropped rows have none.
    /// A refused position returns `false` with store and objects unchanged.
    ///
    /// A controller restart can renumber an address with requests in flight.
    /// A dialed replacement inherits running state ([`OldLife::HandsOn`]).
    /// A restore ends the other row's object first. Replacements built
    /// pending reset probe counts ([`OldLife::HandsOnAnew`], drain marks in
    /// [`Self::put_beside`]). A differing status follows the replacement.
    /// A matching registered object stays in place and keeps its counts.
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

    /// In the caller's turn, pass `door` the dropped rows as their objects
    /// state them ([`Self::dropped_by`]). [`Self::reconcile`] visits cut rows
    /// in order and ends dropped objects. `old` governs replacement of
    /// another row at the same address. The holder reads status and veto
    /// from the table only at the object's revision.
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
            self.copy_status_dated(store, row.id, Since::anew, true);
        }
        true
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/standby/tests.rs"]
mod tests;
