//! The store calls [`Journal`] inside each replicated write's critical section.
//! The replication log lets standbys and row watchers follow writes in application order.
//! A gateway deciding in process can omit the journal.

use std::sync::Arc;

use crate::{
    engine::view::WorkerId,
    store::workers::{MembershipChange, WorkerRow, WorkerStatus},
};

/// A replicated write's position. The default precedes all writes.
/// For rejoin, matching sequence and leader term imply a shared history up to that
/// position. Each term has one leader and followers reproduce its writes in place.
/// Outside the crate, assign known fields on the default and match with `..`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Position {
    /// Zero by default. Under a leader, take the next number. Without a term, advance
    /// past the head and all earlier writes made without a term, possibly skipping numbers.
    pub seq: u64,
    /// The term the write at `seq` was made under; `0` before any lease.
    pub term: u64,
}

/// Records membership, status, term starts and applied generations for replication.
/// Row watches receive no generation events. Write callbacks except [`Journal::released`]
/// hold the membership lock or a lease file's turn. Return immediately. Never call into
/// the store, wait for a standby or take a lock a reader might hold for long.
///
/// Accept membership and status writes that name no term. Journals that track no
/// terms accept any term. The replication log accepts a named term exactly when the
/// store leads it under the lock assigning the position. Return `true` to allow the write.
pub trait Journal: Send + Sync {
    /// `row` is the resulting row, or `None` on removal. `left` is the removed or replaced
    /// row, as supplied with the table's status and overload bit, or as kept if none was
    /// supplied. Send status changes to [`Journal::status`]. The log refuses them here.
    ///
    /// # Invariants
    /// - Reserve the leader's position (`at`) for the applier's write alone. Local writes
    ///   may name `term`. Never supply both.
    /// - If the reservation lapses, the log records the write as local if the store has
    ///   since taken a higher term and still leads it. Otherwise it records no event.
    /// - Only on `true` does the store advance to `epoch` and update its table with the change.
    #[must_use = "a write the journal refuses moves nothing in the store"]
    fn member(
        &self,
        at: Option<Position>,
        term: Option<u64>,
        epoch: u64,
        change: MembershipChange,
        row: Option<&WorkerRow>,
        left: Option<&WorkerRow>,
    ) -> bool;

    /// An overload veto change alone leaves `from` and `to` equal. Filtered watches need
    /// the models served at the write. Without a list from the writer or a retained row
    /// to supply it, the store cannot journal the status. Use `at` and `term` as in
    /// [`Journal::member`]. A followed status names no term. The store journals its own
    /// status before updating the table and proceeds only on `true`.
    #[must_use = "a write the journal refuses moves nothing in the store"]
    #[expect(
        clippy::too_many_arguments,
        reason = "a status entry's fields, with the write's place and term"
    )]
    fn status(
        &self,
        at: Option<Position>,
        term: Option<u64>,
        epoch: u64,
        id: WorkerId,
        from: WorkerStatus,
        to: WorkerStatus,
        overloaded: bool,
        models: Arc<[String]>,
    ) -> bool;

    /// After first publication, log the number under the membership lock in order with row
    /// writes (`at` as in [`Journal::member`]). The sender attaches only the source's current
    /// spec. An apply without a term takes no position. Standbys join at term start, so
    /// `set_term` repeats the current nonzero number without that lock. If a newer apply logs
    /// between read and repeat, the older number travels alone and changes no standby spec.
    fn generation(&self, at: Option<Position>, generation: u64);

    /// Once per rise. The store writes under `term` while it leads.
    fn term_rose(&self, term: u64);

    /// Keep the leader's term start at `at` while reserved. The store writes no row and
    /// takes no lead. A lapsed reservation discards the event even after a later take.
    fn term_followed(&self, at: Position);

    /// The last write told, with its term.
    fn head(&self) -> Position;

    /// The followed term, or `None` from a take that starts a term until the store
    /// follows another history. A take that starts no term changes nothing.
    fn followed(&self) -> Option<u64>;

    /// Highest term started here by [`Journal::term_rose`], or `None` if untracked.
    fn led(&self) -> Option<u64> {
        None
    }

    /// Called without store locks after each journaled write, possibly even after a call
    /// that wrote nothing. Defer wakes until here so writers and lease issues never wait
    /// for them. Forward this call with writes or the receiving journal misses its wake.
    /// The default wakes nobody.
    fn released(&self) {}

    /// Restart at snapshot position `at` under the restore locks. Defer wakes until
    /// [`Journal::released`]. Refusing the position (`false`) prevents the entire restore.
    fn restart(&self, at: Position) -> bool;
}
