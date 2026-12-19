//! The holder's read side: a door reads the record that stands off the
//! worker objects.
//!
//! A door reads a record before it writes one: the row under a URL, the
//! row under an id, an engine's rows. The holder takes its turn and reads
//! the record back from the object that stands ([`Objects::row_of`]). That
//! is the record the holder's write decides over ([`mod@super::write`]),
//! so a door's test and the write behind it read one record. The record
//! carries the status its object states ([`mod@super::status`]): no read
//! here asks the store's table for a row.
//!
//! A first copy is cut here too: every row at one place of the journal
//! ([`Objects::checkpoint`]), or the few rows of an operator's lone read
//! ([`Objects::rows_serving`]). A copy's row carries the status its last
//! write left in the store ([`MemoryStore::told`]): the journal's word at
//! the copy's place, not the object's.

#[cfg(any(test, feature = "controller"))]
use std::time::Instant;

use parking_lot::MutexGuard;
use smg_worker::registry::Generation;
#[cfg(any(test, feature = "controller"))]
use smg_worker::{identity::basic::Worker, worker::WorkerStatus as ObjectStatus};

use super::{Laid, Objects};
#[cfg(feature = "controller")]
use crate::engine::records::stated_rank;
use crate::{
    engine::view::WorkerId,
    store::{memory::Told, MemoryStore, StoreCheckpoint, WorkerRow},
};

/// The row `laid` stands for, with its told status: the one its last
/// write left in the store. `None` where the store holds no entry of
/// the row: it left the store.
fn told_row(laid: &Laid, told: &Told) -> Option<WorkerRow> {
    let mut row = laid.remainder.row(laid.object.as_ref());
    (row.status, row.overloaded) = told.health(row.id)?;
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
    /// and no decision does. Each call copies the row's facts. Code the
    /// holder runs inside a turn must not read here ([`Objects`], "A
    /// host's read calls").
    pub fn read_row(&self, id: WorkerId) -> Option<WorkerRow> {
        let _turn = self.turn.lock();
        self.row(id)
    }

    /// The row under the registration key `key`, whatever its
    /// incarnation, as [`Self::read_row`] reads one. The key is matched
    /// whole: a row registered under an address with its scheme is not
    /// found under the bare address.
    pub fn read_row_under(&self, key: &str) -> Option<WorkerRow> {
        let _turn = self.turn.lock();
        self.row_under(key)
    }

    /// Every row whose facts name `engine`, as [`Self::read_row`] reads
    /// one: its plain row, or each rank that stands. In no order. No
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
    /// A snapshot carries the published status and overload veto.
    /// [`Self::read_row`] reads both from the object, which may already
    /// have a newer verdict. The snapshot reads each object's models
    /// as it visits that row. A concurrent registry update can leave
    /// one row with a new list beside another with an old one, or a
    /// list the journal has yet to record.
    ///
    /// In the holder's turn: a door's write and a standby's applier wait
    /// for the cut, and no decision does. It costs a copy of every row's
    /// facts.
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
    /// row. Read as [`Self::checkpoint`] cuts its rows: in the holder's
    /// turn, each row with its told status. Only the rows told are built.
    /// A model matches by the rule a watch and a shared snapshot filter
    /// by, an equal id (`serves`, in the operators' snapshot rules): the
    /// two change together. The rows name no write of the journal: no
    /// reader starts a tail from them.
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
    /// states, in no order. In the holder's turn: a writer of a row waits
    /// for the pass, and no decision does. Nothing is copied: `each` reads
    /// the object as a decision reads it, and must not read the holder.
    #[cfg(feature = "controller")]
    pub(crate) fn each_zoned(&self, mut each: impl FnMut(&dyn Worker, Option<&str>)) {
        let _turn = self.turn.lock();
        let held = self.held.read();
        for laid in held.rows.values() {
            each(laid.object.as_ref(), laid.remainder.zone.as_deref());
        }
    }

    /// Hands `each` the id, the stated rank and the address of every worker object that stands.
    #[cfg(feature = "controller")]
    pub(crate) fn each_rank(&self, mut each: impl FnMut(WorkerId, u16, &str)) {
        for (&id, (_, laid)) in &self.held.read().objects {
            let object = &laid.object;
            each(id, stated_rank(&object.metadata().spec), object.url());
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
    /// made it.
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
    /// told: one read of `store`, inside the turn.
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
    /// key, as the store's table finds a row. The registry's other lookup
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
