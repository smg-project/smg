//! The holder's read side: a door reads the record that stands off the
//! worker objects.
//!
//! A door reads a record before it writes one: the row under a URL, the
//! row under an id, an engine's rows. The holder takes its turn
//! and reads the record back from the object that stands
//! ([`Objects::row_of`]). That is the record the holder's write decides
//! over ([`mod@super::write`]), so a door's test and the write behind it
//! read one record. The two lookups stand here once: the write side asks
//! them inside the turn it holds.
//!
//! The turn makes a door's read exact. A
//! writer of a row holds the turn from its read to its put, so a door that
//! waited behind it reads the object that writer left, and never the
//! registry one write behind the table.
//!
//! A worker object's status leads its row's ([`mod@super::status`]): a
//! record a door reads carries the status its object states, and no read
//! here asks the store's table for a row.
//!
//! An engine's rows are found by the holder's index of ranks. It lists a
//! row under the address it dials: every row that names the engine, and
//! the row under the engine's own URL that names none. The read keeps the
//! rows that name the engine, which is what a door asks.
//!
//! A first copy is cut here too: every row at one place of the journal,
//! for a watch's start, a standby's restore and an operator's read
//! ([`Objects::checkpoint`]), and the few rows of an operator's lone read
//! ([`Objects::rows_serving`]). A row's facts are read off its object in
//! the holder's turn. Its status is the one its last write left in the
//! store ([`MemoryStore::told`]), which a journaled store told its
//! journal, not its object's: an object stands in a status its log has
//! not told yet between a driver's move and the tell, and a copy holds
//! the log's word at the copy's place. A cut takes no
//! object's mutation lock. A row a writer left with no turn of the holder
//! is in no first copy until a cut laid whole lays it. A standby's applier
//! and a watcher also lay it at the next event that tells the row and that
//! the store takes.

#[cfg(any(test, feature = "controller"))]
use std::time::Instant;

use parking_lot::MutexGuard;
use smg_worker::registry::Generation;
#[cfg(any(test, feature = "controller"))]
use smg_worker::{identity::basic::Worker, worker::WorkerStatus as ObjectStatus};

use super::{Laid, Objects};
use crate::{
    engine::view::WorkerId,
    store::{memory::Told, MemoryStore, StoreCheckpoint, WorkerRow},
};

/// The row `laid` stands for, with its told status: the one its last
/// write left in the store. `None` where the store holds no entry of
/// the row: it left the store.
fn told_row(laid: &Laid, told: &Told) -> Option<WorkerRow> {
    let mut row = laid.remainder.row(laid.object.as_ref());
    row.status = told.status(row.id)?;
    Some(row)
}

#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(dead_code, reason = "a controller's doors read through the holder")
)]
impl<G: Generation> Objects<G> {
    /// The row under the id `id`, read back off the worker object that
    /// stands for it. It states the facts the object was laid from, with
    /// the models the object serves now and the status it states now.
    /// Models another writer of the registry set on the object since read
    /// back under the revision the object was laid at. An empty list set
    /// so reads back as the cards the object was built with. `None` where
    /// no object stands for the row.
    ///
    /// It takes the holder's turn: a writer of a row waits for the read,
    /// and no decision does. Each call builds the row again from the
    /// object and the facts the holder keeps beside it: a read costs a
    /// copy of the row's facts. Of a model its id is copied, and no card.
    /// The turn is taken once: code the holder runs inside a turn must
    /// not read here ([`Objects`], "A host's read calls").
    pub fn read_row(&self, id: WorkerId) -> Option<WorkerRow> {
        let _turn = self.turn.lock();
        self.row(id)
    }

    /// The row under the registration key `key`, whatever its
    /// incarnation, as [`Self::read_row`] reads one: in the holder's turn,
    /// built again for the call, with the status its object states. The
    /// key is matched whole: a row registered under an address with its
    /// scheme is not found under the bare address.
    pub fn read_row_under(&self, key: &str) -> Option<WorkerRow> {
        let _turn = self.turn.lock();
        self.row_under(key)
    }

    /// Every row whose facts name `engine`, as [`Self::read_row`] reads
    /// one: its plain row, or each rank that stands. In no order. Asked
    /// once a registration at a door, and once a row that a host's pass
    /// over its found rows' event signals reads in its second half: no
    /// decision reads it.
    pub(crate) fn records_of(&self, engine: &str) -> Vec<WorkerRow> {
        let _turn = self.turn.lock();
        let dialing: Vec<WorkerId> = {
            let held = self.held.read();
            let ranked = held.ranks.get(engine).into_iter().flatten();
            ranked.map(|&(_, row)| row).collect()
        };
        dialing
            .into_iter()
            .filter_map(|row| self.row(row))
            .filter(|row| row.facts.engine == engine)
            .collect()
    }

    /// The rows at one place of the journal, cut from the worker objects:
    /// what a watch starts from, what a standby is restored from and what
    /// an operator reads whole. The rows come by registration key.
    ///
    /// `store` is the store the holder's write calls tell: the place, the
    /// epoch and each row's status are read from it. The cut holds the
    /// rows that the holder and that store both hold. Nothing checks the
    /// pair: a cut over another store states the rows that store tells
    /// too, under its place and its statuses. A store that tells no
    /// journal states the default place.
    ///
    /// In the holder's turn. A row's status is the one the store holds,
    /// read with the place and the epoch in one hold of the store's
    /// membership lock.
    ///
    /// The store's lock is held for the place and the statuses, and the
    /// holder's turn for the rows. A door's write and a standby's applier
    /// wait for the copy there, and no decision does.
    ///
    /// A row's models are its object's, read as the cut visits the row
    /// ([`Self::read_row`]): the place does not date them. Another writer
    /// of the registry may set models on objects while a cut runs. The
    /// cut may then hold one object's new list beside another's old one,
    /// and a list the journal holds no word of yet.
    ///
    /// A row read alone ([`Self::read_row`]) carries the status its object
    /// states. A row of this cut carries the status the store holds. The
    /// cut builds every row again from its object and sorts them by key:
    /// it costs a copy of every row's facts.
    pub fn checkpoint(&self, store: &MemoryStore) -> StoreCheckpoint {
        let (turn, told) = self.told_turn(store);
        let mut rows: Vec<WorkerRow> = {
            let held = self.held.read();
            let laid = held.rows.values();
            laid.filter_map(|laid| told_row(laid, &told)).collect()
        };
        // Sorted after the turn: a writer waits for the copy alone.
        drop(turn);
        rows.sort_by(|a, b| a.facts.key.cmp(&b.facts.key));
        StoreCheckpoint {
            at: told.at,
            epoch: told.epoch,
            rows,
        }
    }

    /// The first `limit` rows in key order of the ones that serve one of
    /// `models`, with the count that serve one; no model asked is every
    /// row. What an operator's read that tells a few rows takes, where
    /// [`Self::checkpoint`] cuts every row. Read as that cut is: in the
    /// holder's turn, each row with its told status. Every object's
    /// models are asked, and only the rows told are built. A model matches
    /// by the rule a watch and a shared snapshot filter by, an equal id
    /// (`serves`, in the operators' snapshot rules): the two change
    /// together. The rows name no write of the journal: no reader starts
    /// a tail from them.
    pub(crate) fn rows_serving(
        &self,
        store: &MemoryStore,
        models: &[String],
        limit: usize,
    ) -> (Vec<WorkerRow>, usize) {
        let mut asked: Vec<&str> = models.iter().map(String::as_str).collect();
        asked.sort_unstable();
        let serves = |laid: &&Laid| {
            let serves = |id: &str| asked.binary_search(&id).is_ok();
            asked.is_empty() || laid.object.any_model(&mut |card| serves(&card.id))
        };
        let (turn, told) = self.told_turn(store);
        let held = self.held.read();
        let mut serving: Vec<&Laid> = held.rows.values().filter(serves).collect();
        let count = serving.len();
        if limit < count {
            if let Some(last) = limit.checked_sub(1) {
                serving.select_nth_unstable_by(last, |a, b| a.object.url().cmp(b.object.url()));
            }
            serving.truncate(limit);
        }
        let mut rows: Vec<WorkerRow> = serving
            .into_iter()
            .filter_map(|laid| told_row(laid, &told))
            .collect();
        // Sorted after the turn, as the cut's rows are.
        drop(held);
        drop(turn);
        rows.sort_by(|a, b| a.facts.key.cmp(&b.facts.key));
        (rows, count)
    }

    /// Hands `each` every worker object that stands, with the zone its row
    /// states: the pass of a read that sums the workers a model and zone.
    /// In the holder's turn, as a first copy is cut: a writer of a row
    /// waits for the pass, and no decision does. No row is built and
    /// nothing is copied: `each` reads the object as a decision reads it,
    /// and must not read the holder. The objects come in no order.
    #[cfg(feature = "controller")]
    pub(crate) fn each_zoned(&self, mut each: impl FnMut(&dyn Worker, Option<&str>)) {
        let _turn = self.turn.lock();
        let held = self.held.read();
        for laid in held.rows.values() {
            each(laid.object.as_ref(), laid.remainder.zone.as_deref());
        }
    }

    /// What `read` reads off the worker object that stands for the row
    /// `row`: an operator's read of what a decision reads of the object.
    /// `None` where no object stands for the row. Under the entries' lock
    /// and in no turn: no row is built, and `read` must not ask the
    /// holder.
    ///
    /// `read` is handed the status the object stands in at this read, with
    /// the instant that status has stood from at this replica, where the
    /// holder dated it ([`Self::date_status`]). It is handed none where
    /// the object stands in another status than the one last dated. A
    /// move is under way then, or a writer that tells the holder nothing
    /// made it. The status is read first, then its word, so the instant is
    /// that status's or none.
    ///
    /// The object can move behind this read, with no word to the holder
    /// yet. So `read` tells the instant only beside what that status
    /// states of the object, never beside what it reads of another.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn read_object<T>(
        &self,
        row: WorkerId,
        read: impl FnOnce(&dyn Worker, Option<(ObjectStatus, Instant)>) -> T,
    ) -> Option<T> {
        let held = self.held.read();
        let (_, laid) = held.objects.get(&row)?;
        let object = laid.object.as_ref();
        let status = object.status();
        let dated = laid.since.of(status).map(|since| (status, since));
        Some(read(object, dated))
    }

    /// The holder's turn for a first copy, with the statuses the journal
    /// told: one read of `store`, inside the turn. Every writer of a row's
    /// facts holds the turn, so the objects state each row the journal
    /// told at the place this read takes, and no row of the store's table
    /// is read. A status tell, a generation's apply and a term's start
    /// take no turn: none changes a row's facts, and the told read takes
    /// the place in the hold that takes the statuses. A change handed to
    /// the store around the holder ([`MemoryStore::follow`]) takes none
    /// either: no product code hands one so. A row written so is in no
    /// copy until a cut laid whole lays it, or a standby's applier or a
    /// watcher at the next event that carries the row and that the store
    /// takes.
    fn told_turn(&self, store: &MemoryStore) -> (MutexGuard<'_, ()>, Told) {
        let turn = self.turn.lock();
        let told = store.told();
        (turn, told)
    }

    /// The row `id` as its object and what stands beside it state it. It
    /// takes no turn: a door's read and the holder's write ask it inside
    /// theirs.
    pub(super) fn row(&self, id: WorkerId) -> Option<WorkerRow> {
        self.row_of(&self.object(id)?)
    }

    /// The row before a write over the row `id`, as the holder hands it
    /// to the store ([`Self::row_before_of`]). It takes no turn: the
    /// holder's write asks it inside its own.
    pub(super) fn row_before(&self, id: WorkerId) -> Option<WorkerRow> {
        self.row_before_of(&self.object(id)?)
    }

    /// The row under `key`, as [`Self::row`] reads one. Under the exact
    /// key, as the store's table finds a row: the registry's other lookup
    /// also finds a bare address under the form with its scheme, and that
    /// is another key.
    pub(super) fn row_under(&self, key: &str) -> Option<WorkerRow> {
        let object = self.registry.get_id_by_url_or_reservation(key)?;
        self.row_of(&object)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/worker_host/objects/read/tests.rs"]
mod tests;
